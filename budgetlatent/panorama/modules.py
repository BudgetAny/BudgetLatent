"""Tokens in and out, in steps of 2x: a small U-shaped network around the transformer.

    map of        16 px             32 px              64 px              128 px
    latents ---> refine -- 2x2 --> refine -- 2x2 ---> refine -- 2x2 ---> refine         tokens in
                   |                 | 32 px tokens     | 64 px tokens     | 128 px tokens
                 skip          [ the transformer: every token at its own size ]
                   |                 |                  |                  |
    prediction <- refine <-- 2x2 -- refine <-- 2x2 --- refine <-- 2x2 --- refine        tokens out

At every size a patch refiner works on the whole map before the next step of 2x: a patch aggregator (2 x 2 -> 1) on the
way in, a patch splitter (1 -> 2 x 2) on the way out. The way out also sees the noisy latents, so the detail inside a
large token is denoised instead of guessed, and both ways look across the borders of tokens and around the seam.

Only tokens larger than 16 px are changed. With all tokens at 16 px none of this runs.
"""
import functools
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.added_modules import RMSNorm, hf_skip_gain
from .layout import COLS, PAD_COLS, PAD_ROWS, RING, ROWS, SIDES, cells_under

WINDOW = 8
LEVELS = len(SIDES)                     # maps of 16, 32, 64 and 128 px
REFINERS_IN, REFINERS_OUT = (2, 1, 1, 1), (4, 2, 1, 1)          # refiner blocks per map
PLACES = sum(s * s for s in SIDES)      # Layout.place


# ---- index tables ---------------------------------------------------------------------------------------------------

def extended(rows, cols, ring, top, bottom, left, right, device):
    """Row and column indices that continue a map on every side: rows repeat the edge, columns go around the ring."""
    r = torch.arange(-top, rows + bottom, device=device).clamp(0, rows - 1)
    c = torch.arange(-left, cols + right, device=device)
    return r, torch.where((c < 0) | (c >= cols), c % ring, c)


@functools.lru_cache(maxsize=None)
def canvas_padding(device):
    return extended(ROWS, COLS, RING, 0, PAD_ROWS - ROWS, 0, PAD_COLS - COLS, device)


@functools.lru_cache(maxsize=None)
def block_tables(level, shift, head_dim, device):
    """What a refiner block needs to know of its map: the cells of all windows, those around the map for the 3 x 3
    convolution, and the rotary factors of the 8 x 8 places in a window."""
    rows, cols, ring = PAD_ROWS >> level, PAD_COLS >> level, RING >> level
    down, across = math.ceil((rows + shift) / WINDOW), math.ceil((cols + shift) / WINDOW)
    windows = extended(rows, cols, ring, shift, down * WINDOW - rows - shift, shift, across * WINDOW - cols - shift, device)
    border = extended(rows, cols, ring, 1, 1, 1, 1, device)
    freqs = 100.0 ** (-torch.arange(head_dim // 4, dtype=torch.float32, device=device) / (head_dim // 4))
    at = torch.arange(WINDOW, dtype=torch.float32, device=device)
    angle = torch.cat((at.repeat_interleave(WINDOW)[:, None] * freqs, at.repeat(WINDOW)[:, None] * freqs), dim=-1)
    return *windows, *border, torch.stack((torch.cos(angle), torch.sin(angle)))


def rotate(x, rotary):
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = rotary
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2).to(x.dtype)


# ---- building blocks ------------------------------------------------------------------------------------------------

class RefinerBlock(nn.Module):
    """Attention in windows of 8 x 8 map cells (shifted by half a window in every second block) and a gated MLP whose
    gate sees 3 x 3 map cells. The noise level modulates both."""

    def __init__(self, width, cond, heads, hidden, shift):
        super().__init__()
        self.heads, self.shift = heads, shift
        self.ada = nn.Linear(cond, 6 * width)
        self.n1, self.n2 = RMSNorm(width), RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.qn, self.kn = RMSNorm(width // heads), RMSNorm(width // heads)
        self.proj = nn.Linear(width, width)
        self.w12 = nn.Linear(width, 2 * hidden)
        self.dw = nn.Conv2d(hidden, hidden, 3, groups=hidden)
        self.w3 = nn.Linear(hidden, width)

    def attend(self, x, rows, cols, rotary):
        b, h, w, d = x.shape
        down, across, s = len(rows) // WINDOW, len(cols) // WINDOW, self.shift
        x = x.index_select(1, rows).index_select(2, cols)
        x = x.view(b, down, WINDOW, across, WINDOW, d).transpose(2, 3).reshape(-1, WINDOW ** 2, d)
        q, k, v = self.qkv(x).view(-1, WINDOW ** 2, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(rotate(self.qn(q), rotary), rotate(self.kn(k), rotary), v)
        x = self.proj(x.transpose(1, 2).reshape(-1, WINDOW ** 2, d))
        x = x.view(b, down, across, WINDOW, WINDOW, d).transpose(2, 3).reshape(b, down * WINDOW, across * WINDOW, d)
        return x[:, s:s + h, s:s + w]

    def mlp(self, x, rows, cols):
        gate, value = self.w12(x).chunk(2, dim=-1)
        gate = gate.index_select(1, rows).index_select(2, cols)
        gate = self.dw(gate.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.w3(F.silu(gate) * value)

    def forward(self, x, cond, tables):
        rows, cols, rows3, cols3, rotary = tables
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(cond)[:, None, None, :].chunk(6, dim=-1)
        x = x + (1 + gate1) * self.attend(self.n1(x) * (1 + scale1) + shift1, rows, cols, rotary)
        return x + (1 + gate2) * self.mlp(self.n2(x) * (1 + scale2) + shift2, rows3, cols3)


class PatchAggregator(nn.Module):
    """2 x 2 map cells -> 1."""

    def __init__(self, width):
        super().__init__()
        self.merge = nn.Linear(4 * width, width, bias=False)

    def forward(self, x):
        b, h, w, d = x.shape
        return self.merge(x.view(b, h // 2, 2, w // 2, 2, d).transpose(2, 3).reshape(b, h // 2, w // 2, 4 * d))


class PatchSplitter(nn.Module):
    """1 map cell -> 2 x 2."""

    def __init__(self, width):
        super().__init__()
        self.split = nn.Linear(width, 4 * width, bias=False)

    def forward(self, x):
        b, h, w, d = x.shape
        return self.split(x).view(b, h, w, 2, 2, d).transpose(2, 3).reshape(b, 2 * h, 2 * w, d)


def average_2x2(x):
    b, h, w, d = x.shape
    return x.view(b, h // 2, 2, w // 2, 2, d).mean(dim=(2, 4))


# ---- the network ----------------------------------------------------------------------------------------------------

@dataclass
class Encoded:
    tokens: dict                        # {side: (M, dim)}: what the tokens of that side get on top of their cells' mean
    skips: list                         # the four maps, for the way out
    cond: torch.Tensor                  # the noise level


class PatchPyramid(nn.Module):
    """channels: of a latent cell. dim: the transformer's width. width: of the maps."""

    def __init__(self, channels, dim, width=512, heads=8, hidden=1024, cond=256):
        super().__init__()

        def refiners(per_map):
            return nn.ModuleList([nn.ModuleList([RefinerBlock(width, cond, heads, hidden, shift=WINDOW // 2 * (i % 2))
                                                 for i in range(n)]) for n in per_map])

        larger = [str(s) for s in SIDES[1:]]
        self.head_dim = width // heads
        self.time = nn.Sequential(nn.Linear(66, cond), nn.SiLU(), nn.Linear(cond, cond), nn.SiLU())
        # tokens in
        self.embed, self.code_in = nn.Linear(channels, width), nn.Embedding(PLACES, width)
        self.enc = refiners(REFINERS_IN)
        self.merge = nn.ModuleList([PatchAggregator(width) for _ in range(LEVELS - 1)])
        self.norm_tokens = nn.ModuleDict({s: RMSNorm(width) for s in larger})
        self.to_tokens = nn.ModuleDict({s: nn.Linear(width, dim) for s in larger})
        # tokens out
        self.gain = nn.Linear(cond, (LEVELS - 1) * channels)
        self.norm_hidden, self.from_hidden = RMSNorm(dim), nn.Linear(dim, width)
        self.from_cells, self.code_out = nn.Linear(2 * channels, width), nn.Embedding(PLACES, width)
        self.fuse = nn.ModuleList([nn.Linear((3 if k < LEVELS - 1 else 2) * width, width) for k in range(LEVELS)])
        self.dec = refiners(REFINERS_OUT)
        self.split = nn.ModuleList([PatchSplitter(width) for _ in range(LEVELS - 1)])
        self.norm_out, self.out = RMSNorm(width), nn.Linear(width, channels)

    @property
    def dtype(self):
        return self.embed.weight.dtype

    def compile(self):
        """The maps never change their size, so each way is one compiled graph for all budgets."""
        self.maps_in = torch.compile(self.maps_in, dynamic=False)
        self.maps_out = torch.compile(self.maps_out, dynamic=False)

    def tables(self, refiners, device):
        return canvas_padding(device), [[block_tables(k, block.shift, self.head_dim, device) for block in blocks]
                                        for k, blocks in enumerate(refiners)]

    def noise_level(self, sigma):
        """sigma (1,) -> (1, cond), from the log ratio of noise to signal."""
        ratio = torch.log(sigma.clamp(1e-4, 1.0) / (1.0 - sigma).clamp(1e-4, 1.0)).clamp(-9.0, 9.0)
        freqs = torch.exp(torch.linspace(math.log(0.1), math.log(10.0), 32, device=sigma.device))
        angle = ratio[:, None] * freqs
        x = torch.cat((torch.sin(angle), torch.cos(angle), sigma[:, None], ratio[:, None] / 9.0), dim=-1)
        return self.time(x.to(self.dtype))

    # ---- tokens in ----

    def encode(self, z, sigma, layout):
        """z (1, ROWS, COLS, channels): the noisy latents. sigma (1,): the noise level."""
        cond = self.noise_level(sigma)
        skips = self.maps_in(z, layout.place[None], cond, *self.tables(self.enc, z.device))
        tokens = {}
        for s, (_, rows, cols) in layout.groups.items():
            if s > 1:
                x = skips[SIDES.index(s)][0, rows // s, cols // s]
                tokens[s] = self.to_tokens[str(s)](self.norm_tokens[str(s)](x))
        return Encoded(tokens, skips, cond)

    def maps_in(self, z, place, cond, padding, tables):
        x = self.embed(z.to(self.dtype))
        x = x + self.code_in(place).to(x.dtype)
        x = x.index_select(1, padding[0]).index_select(2, padding[1])
        skips = []
        for k in range(LEVELS):
            for block, t in zip(self.enc[k], tables[k]):
                x = block(x, cond, t)
            skips.append(x)
            if k < LEVELS - 1:
                x = self.merge[k](x)
        return skips

    # ---- tokens out ----

    def decode(self, encoded, hidden, base, z, sigma, layout):
        """hidden (1, N, dim) and base (1, N, channels): the transformer's last state and prediction of every token.
        Returns the prediction for every cell, (1, ROWS, COLS, channels) in fp32."""
        start = self.paint(base, z, sigma, layout, encoded.cond)
        states = self.from_hidden(self.norm_hidden(hidden))[0, layout.slot][None]
        return self.maps_out(states, start, z, sigma, layout.place[None], layout.cell_side[None], encoded.skips,
                             encoded.cond, *self.tables(self.dec, z.device))

    def paint(self, base, z, sigma, layout, cond):
        """Without the maps: every cell gets its token's prediction, plus a share of its own noise inside the token."""
        with torch.autocast(z.device.type, enabled=False):
            z, out = z.float(), base.float()[0, layout.slot][None]
            learned = self.gain(cond.to(self.dtype)).float().view(LEVELS - 1, -1)
            share = hf_skip_gain(sigma)
            for s, (_, rows, cols) in layout.groups.items():
                if s > 1:
                    y, x = cells_under(rows, cols, s)
                    own = z[0, y, x]
                    out[0, y, x] += (share + learned[SIDES.index(s) - 1]) * (own - own.mean(dim=(1, 2), keepdim=True))
        return out

    def maps_out(self, states, start, z, sigma, place, cell_side, skips, cond, padding, tables):
        clean = z.float() - sigma[:, None, None, None] * start                   # the picture this prediction would give
        seen = self.from_cells(torch.cat((start, clean), dim=-1).to(self.dtype)) + self.code_out(place)
        x = states + seen.to(states.dtype)
        maps = [x.index_select(1, padding[0]).index_select(2, padding[1])]
        for _ in range(LEVELS - 1):
            maps.append(average_2x2(maps[-1]))
        x = None
        for k in reversed(range(LEVELS)):
            parts = [skips[k], maps[k]] + ([] if x is None else [self.split[k](x)])
            x = self.fuse[k](torch.cat(parts, dim=-1))
            for block, t in zip(self.dec[k], tables[k]):
                x = block(x, cond, t)
        correction = self.out(self.norm_out(x[:, :ROWS, :COLS])).float()
        return start + (cell_side > 1)[..., None] * correction
