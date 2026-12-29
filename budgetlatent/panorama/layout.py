"""Token layouts for a 3200 x 1600 panorama: a quadtree of 16, 32, 64 and 128 px tokens.

The canvas has 100 rows x 202 columns of latent cells, one cell being 16 x 16 px, the token of the original model. 200
columns go around the horizon; the last two repeat the first two, so that the decoder can blend the seam.

A layout starts from the coarsest one (400 tokens) and splits the tokens with the most detail into 2 x 2 smaller ones
until the budget is used up. Every split adds three tokens, so a layout has 400 + 3k tokens, up to all 20,200.

Layouts are chosen on the CPU; the finished `Layout` lives on the model's device.
"""
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

ROWS, COLS = 100, 202
RING = 200                              # columns around the horizon, without the two repeated ones
PAD_ROWS, PAD_COLS = 104, 208           # the canvas rounded up to whole 128 px tokens; no token lies in the padding
CELL_PX = 16
SIDES = (1, 2, 4, 8)                    # a token's side in cells: 16, 32, 64, 128 px


def coarsest_layout():
    """{side: map of booleans}, True where a token of that side starts: 128 px tokens wherever they fit, 64 px tokens
    along the bottom edge, 32 px tokens in the two repeated columns."""
    tokens = {s: torch.zeros(PAD_ROWS // s, PAD_COLS // s, dtype=torch.bool) for s in SIDES}
    tokens[8][:12, :25] = True
    tokens[4][24, :50] = True
    tokens[2][:50, 100] = True
    return tokens


COARSEST = coarsest_layout()
MIN_TOKENS = sum(int(m.sum()) for m in COARSEST.values())       # 400
ALL_TOKENS = ROWS * COLS                                        # 20,200


def token_count(budget):
    """The possible token count closest to a share of all tokens."""
    n = min(max(round(budget * ALL_TOKENS), MIN_TOKENS), ALL_TOKENS)
    return MIN_TOKENS + 3 * round((n - MIN_TOKENS) / 3)


# ---- where the detail is: {side: map of scores in bits}, for the sides 2, 4 and 8 --------------------------------------

ENTROPY_BINS = 512

# A half-size preview has too few pixels per token to fill the histogram, so its entropy e is a little low.
# a + b e + c e^2 maps it to the entropy at full size.
HALF_SIZE_FIT = {
    2: (0.2921775665133432, 0.8795559720376974, 0.021836764036223987),
    4: (0.11890036781711143, 1.0102153872418782, -0.00020487658506194222),
    8: (0.17011610846310982, 1.0082094350657766, -0.002535108261552828),
}


def detail_of_picture(rgb, half_size=False):
    """Entropy of the brightness histogram under every token. rgb: (1, 3, height, width) in [-1, 1]."""
    px = CELL_PX // 2 if half_size else CELL_PX
    rgb = torch.floor((torch.nan_to_num(rgb[0].float(), nan=0.0).clamp(-1, 1) + 1) * 127.5)
    gray = 0.2989 * rgb[0] + 0.5870 * rgb[1] + 0.1140 * rgb[2]
    cells = gray.view(ROWS, px, COLS, px).transpose(1, 2).reshape(ROWS * COLS, px * px)
    bins = (cells * (ENTROPY_BINS / 256)).long().clamp(0, ENTROPY_BINS - 1)
    counts = torch.zeros(ROWS * COLS, ENTROPY_BINS, device=rgb.device)
    counts.scatter_add_(1, bins, torch.ones_like(bins, dtype=counts.dtype))
    counts = F.pad(counts.view(ROWS, COLS, ENTROPY_BINS), (0, 0, 0, PAD_COLS - COLS, 0, PAD_ROWS - ROWS))
    detail = {}
    for s in (2, 4, 8):
        counts = counts.view(PAD_ROWS // s, 2, PAD_COLS // s, 2, ENTROPY_BINS).sum(dim=(1, 3))
        p = counts / float((px * s) ** 2)
        entropy = -(p * torch.log2(p + 1e-10)).sum(dim=-1)
        if half_size:
            a, b, c = HALF_SIZE_FIT[s]
            entropy = a + b * entropy + c * entropy * entropy
        detail[s] = entropy.cpu()
    return detail


def detail_of_noise(z):
    """The same kind of map for the first step, when there is no picture yet: the spread of the noise under every token.
    z: (1, ROWS, COLS, 128), whose channels are 32 channels of 2 x 2 finer cells."""
    fine = z[0].float().reshape(ROWS, COLS, 32, 2, 2).permute(0, 3, 1, 4, 2).reshape(2 * ROWS, 2 * COLS, 32)
    detail = {}
    for s in (2, 4, 8):
        rows, cols, n = ROWS // s, COLS // s, 2 * s
        blocks = fine[:rows * n, :cols * n].reshape(rows, n, cols, n, 32).transpose(1, 2)
        spread = blocks.std(dim=(2, 3), correction=0).mean(dim=-1)
        spread = spread / (spread.mean() + 1e-5)
        bits = (4.8 + 2.2 * torch.log2(spread.clamp(min=1e-3))).clamp(0, 9)
        detail[s] = F.pad(bits, (0, PAD_COLS // s - cols, 0, PAD_ROWS // s - rows)).cpu()
    return detail


# ---- from detail to tokens ------------------------------------------------------------------------------------------

THRESHOLD = {8: 2.0, 4: 4.0, 2: 6.0}    # a token splits when its detail reaches this many bits, plus a common offset
SPLITS_INSIDE = {8: 21, 4: 5, 2: 1}     # how many splits it takes to open one token completely
SPLITS_ELSEWHERE = {8: 300, 4: 50, 2: 0}        # ... and to open the smaller tokens of the coarsest layout


def children(split):
    """The four tokens of half the side under every split one."""
    return split.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)


def split_by_threshold(detail, offset):
    tokens, alive = {}, COARSEST[8]
    for s in (8, 4, 2):
        split = alive & (detail[s] >= THRESHOLD[s] + offset)
        tokens[s] = alive & ~split
        alive = children(split) | COARSEST[s // 2]
    tokens[1] = alive
    return tokens


def choose_tokens(detail, n):
    """The layout with exactly n tokens (400 + 3k). First the common offset whose layout comes closest to n from below,
    then the splits still missing, coarse tokens first and in the order of their detail."""
    low, high = -16.0, 16.0
    for _ in range(24):
        middle = (low + high) / 2
        if sum(int(m.sum()) for m in split_by_threshold(detail, middle).values()) > n:
            low = middle
        else:
            high = middle

    left = (n - MIN_TOKENS) // 3                                 # splits still to hand out
    tokens, alive = {}, COARSEST[8]
    for s in (8, 4, 2):
        wanted = int((alive & (detail[s] >= THRESHOLD[s] + high)).sum())
        # split at least so many that the smaller tokens can still use up the rest
        needed = math.ceil(max(left - SPLITS_ELSEWHERE[s], 0) / SPLITS_INSIDE[s])
        k = min(max(wanted, needed), int(alive.sum()), left)
        order = torch.where(alive, detail[s], -1e30).flatten().argsort(descending=True, stable=True)
        split = torch.zeros_like(alive).flatten()
        split[order[:k]] = True
        split = split.view_as(alive)
        tokens[s] = alive & ~split
        alive = children(split) | COARSEST[s // 2]
        left -= k
    tokens[1] = alive
    return tokens


# ---- what the model reads -------------------------------------------------------------------------------------------

@dataclass
class Layout:
    """The tokens of one panorama, in one sequence: small ones first, row by row within a size."""
    groups: dict                        # {side: (first, rows, cols)}: where these tokens begin in the sequence, and
                                        # the top-left cell of each
    side: torch.Tensor                  # (N,) of every token, in cells
    center: torch.Tensor                # (N, 2) row and column of its centre, in cells
    slot: torch.Tensor                  # (ROWS, COLS) which token covers a cell
    place: torch.Tensor                 # (ROWS, COLS) which cell of a token of which size it is (0: a 16 px token)
    cell_side: torch.Tensor             # (ROWS, COLS) the side of that token
    kept: dict = field(default_factory=dict, repr=False)

    def __len__(self):
        return len(self.side)

    def once(self, name, compute):
        """Values that depend on the layout only are computed at its first step and kept for the others."""
        if name not in self.kept:
            self.kept[name] = compute()
        return self.kept[name]


def cells_under(rows, cols, s):
    """Row and column indices of the s x s cells of M tokens whose top-left cells are (rows, cols)."""
    o = torch.arange(s, device=rows.device)
    return (rows[:, None] + o)[:, :, None], (cols[:, None] + o)[:, None, :]


def make_layout(tokens, device="cpu"):
    groups, side, center, first = {}, [], [], 0
    slot, cell_side = torch.zeros(ROWS, COLS, dtype=torch.long), torch.zeros(ROWS, COLS, dtype=torch.long)
    for s in SIDES:
        rows, cols = (s * i for i in tokens[s].nonzero(as_tuple=True))
        m = len(rows)
        if m == 0:
            continue
        groups[s] = (first, rows.to(device), cols.to(device))
        side.append(torch.full((m,), s))
        center.append(torch.stack((rows, cols), dim=1).double() + (s - 1) / 2)
        slot[cells_under(rows, cols, s)] = torch.arange(first, first + m)[:, None, None]
        cell_side[cells_under(rows, cols, s)] = s
        first += m
    y, x = torch.arange(ROWS)[:, None], torch.arange(COLS)[None, :]
    place = (cell_side ** 2 - 1) // 3 + (y % cell_side) * cell_side + x % cell_side
    return Layout(groups, *(v.to(device) for v in (torch.cat(side), torch.cat(center), slot, place, cell_side)))


# ---- a look at it ---------------------------------------------------------------------------------------------------

COLORS = {1: (46, 160, 67), 2: (255, 179, 0), 4: (33, 150, 243), 8: (156, 39, 176)}     # green, yellow, blue, purple


def draw_layout(image, layout):
    """The tokens drawn over a panorama (a PIL image); layout None: all tokens at 16 px."""
    import numpy as np
    from PIL import Image
    side = np.ones((ROWS, RING), dtype=int) if layout is None else layout.cell_side[:, :RING].cpu().numpy()
    side = side.repeat(CELL_PX, axis=0).repeat(CELL_PX, axis=1)
    color = np.zeros((*side.shape, 3), dtype=np.float32)
    for s, rgb in COLORS.items():
        color[side == s] = rgb
    y, x = np.arange(side.shape[0])[:, None], np.arange(side.shape[1])[None, :]
    border = (y % (side * CELL_PX) < 2) | (x % (side * CELL_PX) < 2)
    share = np.where(border, 0.65, 0.3)[..., None]
    return Image.fromarray((np.asarray(image) * (1 - share) + color * share).round().astype(np.uint8))
