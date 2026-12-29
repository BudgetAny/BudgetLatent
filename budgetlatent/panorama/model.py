"""Iris-360 dev at any token budget: its transformer, unchanged, with mixed-size tokens in and out."""
import torch
import torch.nn as nn

from ..models.added_modules import MipNeRFIPE2DV3
from ..models.flux2_trunk import Flux2Trunk, TrunkConfig
from .layout import RING, SIDES, cells_under
from .modules import PatchPyramid

# Iris-360 is a fine-tuned FLUX.2 [klein] 9B Base: the blocks of FLUX.2 [klein] 4B, wider and more of them
IRIS360_DEV = TrunkConfig(context_in_dim=12288, hidden_size=4096, num_heads=32, depth=8, depth_single_blocks=24)


class BudgetLatentIris360(Flux2Trunk):
    family = "iris360"

    def __init__(self, cfg=IRIS360_DEV, **pyramid):
        super().__init__(cfg)
        # the size of a token (row 0, 16 px, is not used), and its position and extent
        self.scale_emb = nn.Parameter(torch.zeros(len(SIDES), cfg.hidden_size))
        self.ipe_2d = MipNeRFIPE2DV3(cfg.hidden_size, grid=RING)
        self.pyramid = PatchPyramid(cfg.in_channels, cfg.hidden_size, **pyramid)

    @classmethod
    def load(cls, path, device="cpu", dtype=torch.bfloat16, **config):
        """path: budgetlatent.safetensors, which holds the whole transformer."""
        from safetensors.torch import load_file
        with torch.device("meta"):
            model = cls(**config)
        weights = {k: v.to(device, dtype) for k, v in load_file(path).items()}
        model.load_state_dict(weights, strict=True, assign=True)
        return model.eval().requires_grad_(False)

    def tokens_in(self, z, layout, extra):
        """A token is the mean of its cells' embeddings; a large one also gets its size, its place and the maps' part."""
        cells = self.img_in(z)[0]                                    # (ROWS, COLS, dim)
        tokens = []
        for s, (first, rows, cols) in layout.groups.items():
            if s == 1:
                tokens.append(cells[rows, cols])
                continue
            x = cells[cells_under(rows, cols, s)].float().mean(dim=(1, 2)).to(cells.dtype)
            y_c, x_c = layout.center[first:first + len(rows)].unbind(1)
            x = x + self.scale_emb[SIDES.index(s)].to(x.dtype)
            x = x + layout.once(("place", s), lambda: self.ipe_2d(y_c, x_c, s)).to(x.dtype)
            tokens.append(x + extra[s].to(x.dtype))
        return torch.cat(tokens)[None]

    def rotary(self, layout):
        """Rotary tables at the tokens' centres; the wider a token, the more its high frequencies are damped."""
        y, x = layout.center.unbind(1)
        return self.image_pe(y[None], x[None], ((layout.side.double() ** 2 - 1) / 12)[None])

    def forward(self, z, t, text, layout=None):
        """z (1, 100, 202, 128): the noisy latents. t (1,): 0 = noise, 1 = clean. text: from project_text.
        layout None: all tokens at 16 px. Returns dz/dt for every cell, in fp32."""
        if layout is None:
            return self.forward_dense(z, t, text, ctx_projected=True)
        sigma = 1.0 - t.float()
        vec = self.time_vec(sigma)
        encoded = self.pyramid.encode(z, sigma, layout)
        tokens = self.tokens_in(z, layout, encoded.tokens)
        tokens = self.run_trunk(tokens, text, vec, layout.once("rotary", lambda: self.rotary(layout)),
                                self.text_pe(text.shape[1], z.device))
        hidden, base = self.final(tokens, vec)
        return -self.pyramid.decode(encoded, hidden, base, z, sigma, layout)
