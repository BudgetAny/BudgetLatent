"""BudgetPix s8 coarse-token modules added to the FLUX.2 [klein] 4B trunk (28,136,192 parameters).

Derived from BudgetAny/BudgetLatent (`budgetlatent/models/added_modules.py`, MIT License).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.scale.float()).to(x.dtype)


class CascadeMixer2D(nn.Module):
    """One stage of the token encoder: a 2 x 2 group of embeddings -> one embedding (mean + residual)."""

    def __init__(self, dim: int, bottleneck: int = 256):
        super().__init__()
        self.pos = nn.Parameter(torch.empty(1, 1, 2, 2, dim))
        self.down = nn.Linear(dim, bottleneck)
        self.dw = nn.Conv2d(bottleneck, bottleneck, kernel_size=2, groups=bottleneck)
        self.up = nn.Linear(4 * bottleneck, dim)

    def depthwise(self, h: torch.Tensor) -> torch.Tensor:
        w = self.dw.weight[:, 0].to(h.dtype)
        h00, h01, h10, h11 = h[:, 0, 0], h[:, 0, 1], h[:, 1, 0], h[:, 1, 1]
        top = torch.stack(
            (
                h00 * w[:, 0, 0] + h01 * w[:, 0, 1] + h10 * w[:, 1, 0] + h11 * w[:, 1, 1],
                h01 * w[:, 0, 0] + h11 * w[:, 1, 0],
            ),
            dim=1,
        )
        bottom = torch.stack((h10 * w[:, 0, 0] + h11 * w[:, 0, 1], h11 * w[:, 0, 0]), dim=1)
        return torch.stack((top, bottom), dim=1) + self.dw.bias.to(h.dtype)

    def forward(self, sub: torch.Tensor) -> torch.Tensor:
        mean = sub.float().mean(dim=(1, 2)).to(sub.dtype)
        h = F.gelu(self.down(sub + self.pos.view(1, 2, 2, -1).to(sub.dtype)))
        h = F.gelu(self.depthwise(h))
        return mean + self.up(h.flatten(1)).to(mean.dtype)


class MipNeRFIPE2DV3(nn.Module):
    """Integrated positional encoding of a token's box (position and extent)."""

    def __init__(self, dim: int, grid: int = 64, octaves: int = 8, hidden: int = 256):
        super().__init__()
        self.grid, self.octaves = grid, octaves
        self.mlp = nn.ModuleList([nn.Linear(8 * octaves, hidden), nn.Linear(hidden, dim)])

    def features(self, cy: torch.Tensor, cx: torch.Tensor, s: int) -> torch.Tensor:
        delta = 2.0 * math.pi / self.grid
        coords = torch.stack((cy, cx), dim=-1).double()
        mu = 2.0 * math.pi * ((coords + 0.5) / self.grid - 0.5)
        omega = (2.0 ** torch.arange(self.octaves, dtype=torch.float64, device=coords.device))[:, None]
        ang = mu[:, None, :] * omega
        d_full = torch.exp(-0.5 * omega ** 2 * (s * delta) ** 2 / 12.0)
        d_exc = torch.expm1(-0.5 * omega ** 2 * (s * s - 1.0) * delta ** 2 / 12.0)
        sin, cos = torch.sin(ang), torch.cos(ang)
        return torch.cat((d_full * sin, d_full * cos, d_exc * sin, d_exc * cos), dim=-1).flatten(1).float()

    def forward(self, cy: torch.Tensor, cx: torch.Tensor, s: int) -> torch.Tensor:
        return self.mlp[1](F.silu(self.mlp[0](self.features(cy, cx, s))))


def subgrid_pos_emb_2d(gh: int, gw: int, width: int, device=None) -> torch.Tensor:
    quarter = width // 4
    freqs = math.pi * torch.exp(-math.log(10000.0) * torch.arange(quarter, dtype=torch.float32, device=device) / quarter)

    def axis(n: int) -> torch.Tensor:
        coords = (torch.arange(n, dtype=torch.float32, device=device) + 0.5) / n * 2.0 - 1.0
        ang = coords[:, None] * freqs
        return torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1)

    e_h, e_w = axis(gh), axis(gw)
    return torch.cat((e_h[:, None, :].expand(gh, gw, -1), e_w[None, :, :].expand(gh, gw, -1)), dim=-1).reshape(
        gh * gw, width
    )


class RefineBlock2D(nn.Module):
    def __init__(self, width: int, cond_dim: int, heads: int = 4, mlp_hidden: int = 352):
        super().__init__()
        self.heads = heads
        self.ada = nn.Linear(cond_dim, 6 * width)
        self.n1, self.n2 = RMSNorm(width), RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.qn, self.kn = RMSNorm(width // heads), RMSNorm(width // heads)
        self.proj = nn.Linear(width, width)
        self.w12 = nn.Linear(width, 2 * mlp_hidden, bias=False)
        self.w3 = nn.Linear(mlp_hidden, width, bias=False)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(F.silu(cond))[:, None, :].chunk(6, dim=-1)
        m, p, w = x.shape
        q, k, v = self.qkv(self.n1(x) * (1 + sc1) + sh1).view(m, p, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(self.qn(q), self.kn(k), v)
        x = x + g1 * self.proj(a.transpose(1, 2).reshape(m, p, w))
        gate, val = self.w12(self.n2(x) * (1 + sc2) + sh2).chunk(2, dim=-1)
        return x + g2 * self.w3(F.silu(gate) * val)


class CascadeRefineStage2D(nn.Module):
    """One stage of the latent decoder: (g, g) patch -> (2g, 2g), bilinear upsample + residual (FP32)."""

    def __init__(
        self,
        channels: int,
        cond_dim: int,
        width: int = 128,
        depth: int = 2,
        heads: int = 4,
        mlp_hidden: int = 352,
    ):
        super().__init__()
        self.width = width
        self.embed = nn.Linear(channels, width)
        self.slots = nn.Parameter(torch.empty(2, 2, width))
        self.blocks = nn.ModuleList([RefineBlock2D(width, cond_dim, heads, mlp_hidden) for _ in range(depth)])
        self.norm = RMSNorm(width)
        self.out = nn.Linear(width, channels)

    def forward(self, lat: torch.Tensor, feat: torch.Tensor | None, cond: torch.Tensor):
        m, g, _, c = lat.shape
        n = 4 * g * g
        up = F.interpolate(lat.permute(0, 3, 1, 2), scale_factor=2, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        x = self.embed(up.reshape(m, n, c)) + self.slots.repeat(g, g, 1).reshape(1, n, self.width)
        if feat is not None:
            x = x + feat.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2).reshape(m, n, self.width)
        if n > 4:
            x = x + subgrid_pos_emb_2d(2 * g, 2 * g, self.width, lat.device)
        for blk in self.blocks:
            x = blk(x, cond)
        return up + self.out(self.norm(x)).reshape(m, 2 * g, 2 * g, c), x.reshape(m, 2 * g, 2 * g, self.width)


def _small_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exact softmax attention written out (FP32) for tiny per-token subtoken sets (n <= 64, d = 32); lets
    inductor fuse it instead of launching a generic memory-efficient attention kernel per call."""
    # broadcast-multiply-sum reductions keep true FP32 (no TF32) and fuse into a few inductor kernels
    s = (q[..., :, None, :] * k[..., None, :, :]).sum(-1) * (q.shape[-1] ** -0.5)
    p = torch.softmax(s, dim=-1)
    return (p[..., :, :, None] * v[..., None, :, :]).sum(-2)


def refine_block_fast(blk: RefineBlock2D, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    """RefineBlock2D.forward with the attention written out (same weights and math)."""
    sh1, sc1, g1, sh2, sc2, g2 = blk.ada(F.silu(cond))[:, None, :].chunk(6, dim=-1)
    m, p, w = x.shape
    q, k, v = blk.qkv(blk.n1(x) * (1 + sc1) + sh1).view(m, p, 3, blk.heads, w // blk.heads).permute(2, 0, 3, 1, 4)
    a = _small_attention(blk.qn(q), blk.kn(k), v)
    x = x + g1 * blk.proj(a.transpose(1, 2).reshape(m, p, w))
    gate, val = blk.w12(blk.n2(x) * (1 + sc2) + sh2).chunk(2, dim=-1)
    return x + g2 * blk.w3(F.silu(gate) * val)


def refine_stage_fast(st: CascadeRefineStage2D, lat: torch.Tensor, feat, cond: torch.Tensor):
    """CascadeRefineStage2D.forward using refine_block_fast (for the torch.compile'd static decode)."""
    m, g, _, c = lat.shape
    n = 4 * g * g
    up = F.interpolate(lat.permute(0, 3, 1, 2), scale_factor=2, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    x = st.embed(up.reshape(m, n, c)) + st.slots.repeat(g, g, 1).reshape(1, n, st.width)
    if feat is not None:
        x = x + feat.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2).reshape(m, n, st.width)
    if n > 4:
        x = x + subgrid_pos_emb_2d(2 * g, 2 * g, st.width, lat.device)
    for blk in st.blocks:
        x = refine_block_fast(blk, x, cond)
    return up + st.out(st.norm(x)).reshape(m, 2 * g, 2 * g, c), x.reshape(m, 2 * g, 2 * g, st.width)


def hf_skip_gain(sigma: torch.Tensor, rho: float = 0.25) -> torch.Tensor:
    r2 = rho * rho
    return (sigma - r2 * (1.0 - sigma)) / torch.clamp(sigma * sigma + r2 * (1.0 - sigma) ** 2, min=1e-6)
