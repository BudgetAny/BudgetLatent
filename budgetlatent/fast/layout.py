"""Quadtree token layouts, detail pyramids, schedules, and batch-pooled exact-budget allocation
for BudgetLatent FLUX.2 [klein] 4B at 1024x1024 (BP_GRID=64, 4,096 dense latent tokens).

Derived from BudgetAny/BudgetLatent (`budgetlatent/tokenization/layout.py`, MIT License).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch

GRID = int(os.environ.get("BP_GRID", "64"))
if GRID < 8 or GRID % 8:
    raise ValueError(f"BP_GRID={GRID}: must be a positive multiple of 8")
CELL_PX = 16
SCALES = (1, 2, 4, 8)
COARSE = (2, 4, 8)
THRESHOLDS = {8: 2.0, 4: 4.0, 2: 6.0}
N_DENSE, N_MIN = GRID * GRID, (GRID // 8) ** 2
MAX_SPLITS = (N_DENSE - N_MIN) // 3
ENTROPY_BINS = 512
MAX_BITS = math.log2(ENTROPY_BINS)


def compute_empirical_mu(image_seq_len: int = N_DENSE, num_steps: int = 50) -> float:
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def flux2_klein_timesteps(num_steps: int = 50, image_seq_len: int = N_DENSE) -> list[float]:
    e_mu = math.exp(compute_empirical_mu(image_seq_len, num_steps))
    ts = [0.0]
    for i in range(1, num_steps):
        sigma_raw = 1.0 - i / float(num_steps)
        sigma_shifted = e_mu / (e_mu + (1.0 / sigma_raw - 1.0))
        ts.append(1.0 - sigma_shifted)
    ts.append(1.0)
    return ts


def pixel_entropy_pyramid_s8(rgb_m1_p1: torch.Tensor) -> dict[int, torch.Tensor]:
    x = torch.nan_to_num(rgb_m1_p1.float(), nan=0.0, posinf=1.0, neginf=-1.0)
    img255 = torch.floor((x.clamp(-1.0, 1.0) + 1.0) * 127.5)
    gray = 0.2989 * img255[:, 0] + 0.5870 * img255[:, 1] + 0.1140 * img255[:, 2]
    bsz, h, w = gray.shape
    gh, gw = h // CELL_PX, w // CELL_PX
    cells = gray.view(bsz, gh, CELL_PX, gw, CELL_PX).permute(0, 1, 3, 2, 4).reshape(bsz * gh * gw, CELL_PX * CELL_PX)
    bins = (cells.clamp(0.0, 255.0) * (ENTROPY_BINS / 256.0)).long().clamp(0, ENTROPY_BINS - 1)
    hist = torch.zeros(bsz * gh * gw, ENTROPY_BINS, device=gray.device, dtype=torch.float32)
    hist.scatter_add_(1, bins, torch.ones_like(bins, dtype=torch.float32))
    hist = hist.view(bsz, gh, gw, ENTROPY_BINS)
    pyr: dict[int, torch.Tensor] = {}
    for s in COARSE:
        gh, gw = hist.shape[1] // 2, hist.shape[2] // 2
        hist = hist.view(bsz, gh, 2, gw, 2, ENTROPY_BINS).sum(dim=(2, 4))
        p = hist / float((CELL_PX * s) * (CELL_PX * s))
        pyr[s] = -(p * torch.log2(p + 1e-10)).sum(dim=-1)
    return pyr


def noise_latent_pyramid_s8(z_nhwc: torch.Tensor) -> dict[int, torch.Tensor]:
    bsz, g = z_nhwc.shape[0], z_nhwc.shape[1]
    c = z_nhwc.shape[-1] // 4
    z = z_nhwc.float().view(bsz, g, g, c, 2, 2).permute(0, 1, 4, 2, 5, 3).reshape(bsz, 2 * g, 2 * g, c)
    pyr: dict[int, torch.Tensor] = {}
    for s in COARSE:
        gs = g // s
        b = 2 * g // gs
        blk = z.view(bsz, gs, b, gs, b, c).permute(0, 1, 3, 2, 4, 5)
        sp_std = blk.std(dim=(3, 4), correction=0).mean(dim=-1)
        norm_std = sp_std / (sp_std.mean(dim=(1, 2), keepdim=True) + 1e-5)
        pyr[s] = (4.8 + 2.2 * torch.log2(norm_std.clamp(min=1e-3))).clamp(0.0, 9.0)
    return pyr


def snap_tokens(budget_ratio: float) -> int:
    raw = max(N_MIN, min(int(round(budget_ratio * N_DENSE)), N_DENSE))
    return N_MIN + 3 * max(0, min(int(round((raw - N_MIN) / 3.0)), MAX_SPLITS))


def _up2(mask: torch.Tensor) -> torch.Tensor:
    return mask.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)


def uniform_layout(bsz: int, s: int, device="cpu") -> dict[int, torch.Tensor]:
    return {k: torch.full((bsz, GRID // k, GRID // k), k == s, dtype=torch.bool, device=device) for k in SCALES}


def count_tokens(active: dict[int, torch.Tensor]) -> torch.Tensor:
    return sum(active[s].flatten(1).sum(1) for s in SCALES)


def threshold_layout(pyr: dict[int, torch.Tensor], offset) -> dict[int, torch.Tensor]:
    bsz, device = pyr[8].shape[0], pyr[8].device
    offset = torch.as_tensor(offset, dtype=torch.float32, device=device).expand(bsz)
    alive = torch.ones_like(pyr[8], dtype=torch.bool)
    active: dict[int, torch.Tensor] = {}
    for s in (8, 4, 2):
        sp = alive & (pyr[s] >= THRESHOLDS[s] + offset[:, None, None])
        active[s] = alive & ~sp
        alive = _up2(sp)
    active[1] = alive
    return active


def calibrate_offset(pyr: dict[int, torch.Tensor], n_target) -> torch.Tensor:
    bsz, device = pyr[8].shape[0], pyr[8].device
    n_target = torch.as_tensor(n_target, dtype=torch.long, device=device).expand(bsz)
    lo = torch.full((bsz,), -16.0, device=device)
    hi = torch.full((bsz,), 16.0, device=device)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        over = count_tokens(threshold_layout(pyr, mid)) > n_target
        lo = torch.where(over, mid, lo)
        hi = torch.where(over, hi, mid)
    return hi


EXACT_LAYOUT_FN = None


def _exact_layout(pyr: dict[int, torch.Tensor], n_exact: torch.Tensor) -> dict[int, torch.Tensor]:
    bsz, device = pyr[8].shape[0], pyr[8].device
    hi = calibrate_offset(pyr, n_exact)
    k_rem = (n_exact - N_MIN) // 3
    alive = torch.ones_like(pyr[8], dtype=torch.bool)
    active: dict[int, torch.Tensor] = {}
    for s in (8, 4, 2):
        sp_b = alive & (pyr[s] >= THRESHOLDS[s] + hi[:, None, None])
        k_init = sp_b.sum(dim=(1, 2))
        n_alive = alive.sum(dim=(1, 2))
        max_mult = (s * s - 1) // 3
        k_lo = (k_rem + max_mult - 1) // max_mult
        k_s = torch.minimum(torch.maximum(k_init, k_lo), torch.minimum(n_alive, k_rem))
        flat = alive.reshape(bsz, -1)
        masked = torch.where(flat, pyr[s].reshape(bsz, -1).float(), torch.tensor(-1e30, device=device))
        order = torch.argsort(-masked, dim=1, stable=True)
        rank = torch.argsort(order, dim=1)
        sp_s = ((rank < k_s[:, None]) & flat).reshape(alive.shape)
        active[s] = alive & ~sp_s
        alive = _up2(sp_s)
        k_rem = k_rem - k_s
    active[1] = alive
    return active


def build_exact_budget_layout_s8(pyr: dict[int, torch.Tensor], budget_ratio: float) -> dict[int, torch.Tensor]:
    bsz, device = pyr[8].shape[0], pyr[8].device
    n_exact = snap_tokens(budget_ratio)
    if n_exact == N_DENSE:
        return uniform_layout(bsz, 1, device)
    if n_exact == N_MIN:
        return uniform_layout(bsz, 8, device)
    return (EXACT_LAYOUT_FN or _exact_layout)(pyr, torch.full((bsz,), n_exact, dtype=torch.long, device=device))


def calibrate_pooled_offset(pyr: dict[int, torch.Tensor], total_target: int) -> torch.Tensor:
    device = pyr[8].device
    lo = torch.tensor(-16.0, dtype=torch.float32, device=device)
    hi = torch.tensor(16.0, dtype=torch.float32, device=device)
    target_t = torch.tensor(int(total_target), dtype=torch.long, device=device)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        over = count_tokens(threshold_layout(pyr, mid)).sum() > target_t
        lo = torch.where(over, mid, lo)
        hi = torch.where(over, hi, mid)
    return hi


def build_pooled_budget_layout_s8(pyr: dict[int, torch.Tensor], budget_ratio: float) -> dict[int, torch.Tensor]:
    bsz, device = pyr[8].shape[0], pyr[8].device
    n_per_img = snap_tokens(budget_ratio)
    if bsz == 1:
        return build_exact_budget_layout_s8(pyr, budget_ratio)
    if n_per_img == N_DENSE:
        return uniform_layout(bsz, 1, device)
    if n_per_img == N_MIN:
        return uniform_layout(bsz, 8, device)
    total_target = bsz * n_per_img
    hi = calibrate_pooled_offset(pyr, total_target)
    k_rem = torch.tensor((total_target - bsz * N_MIN) // 3, dtype=torch.long, device=device)
    alive = torch.ones_like(pyr[8], dtype=torch.bool)
    active: dict[int, torch.Tensor] = {}
    neg_inf = torch.tensor(-1e30, dtype=torch.float32, device=device)
    for s in (8, 4, 2):
        sp_b = alive & (pyr[s] >= THRESHOLDS[s] + hi)
        k_init = sp_b.sum()
        n_alive = alive.sum()
        max_mult = (s * s - 1) // 3
        k_lo = (k_rem + max_mult - 1) // max_mult
        k_s = torch.minimum(torch.maximum(k_init, k_lo), torch.minimum(n_alive, k_rem))
        flat = alive.reshape(-1)
        masked = torch.where(flat, pyr[s].reshape(-1).float(), neg_inf)
        order = torch.argsort(-masked, dim=0, stable=True)
        rank = torch.argsort(order, dim=0)
        sp_s = ((rank < k_s) & flat).reshape(alive.shape)
        active[s] = alive & ~sp_s
        alive = _up2(sp_s)
        k_rem = k_rem - k_s
    active[1] = alive
    return active


@dataclass
class Layout:
    scale: torch.Tensor
    gy: torch.Tensor
    gx: torch.Tensor
    valid: torch.Tensor
    n: torch.Tensor
    cell_scale: torch.Tensor
    groups: dict
    known_padded: bool | None = None

    @property
    def batch(self) -> int:
        return self.scale.shape[0]

    @property
    def length(self) -> int:
        return self.scale.shape[1]

    @property
    def padded(self) -> bool:
        if self.known_padded is not None:
            return self.known_padded
        return not bool(self.valid.all())

    @property
    def is_dense(self) -> bool:
        return set(self.groups) == {1}

    def centers(self):
        half = 0.5 * (self.scale.clamp(min=1) - 1).double()
        return self.gy.double() + half, self.gx.double() + half

    def box_var(self):
        s = self.scale.clamp(min=1).double()
        return (s * s - 1.0) / 12.0

    def repeat(self, k: int) -> "Layout":
        if k == 1:
            return self
        b = self.batch
        groups = {
            s: (torch.cat([g[0] + i * b for i in range(k)]), g[1].repeat(k), g[2].repeat(k), g[3].repeat(k))
            for s, g in self.groups.items()
        }
        return Layout(
            self.scale.repeat(k, 1),
            self.gy.repeat(k, 1),
            self.gx.repeat(k, 1),
            self.valid.repeat(k, 1),
            self.n.repeat(k),
            self.cell_scale.repeat(k, 1, 1),
            groups,
            self.known_padded,
        )


def pack(active: dict[int, torch.Tensor], check: bool = False) -> Layout:
    bsz, device = active[1].shape[0], active[1].device
    grid = active[1].shape[1]
    counts = {s: active[s].flatten(1).sum(1) for s in SCALES}
    n = sum(counts.values())
    host = torch.stack([counts[s] for s in SCALES] + [n]).tolist()
    length = max(host[-1])
    scale = torch.zeros(bsz, length, dtype=torch.long, device=device)
    gy, gx = torch.zeros_like(scale), torch.zeros_like(scale)
    cell = torch.zeros(bsz, grid, grid, dtype=torch.long, device=device)
    cover = torch.zeros_like(cell)
    offset = torch.zeros(bsz, dtype=torch.long, device=device)
    groups = {}
    for k, s in enumerate(SCALES):
        m = active[s]
        if sum(host[k]):
            b, i, j = m.nonzero(as_tuple=True)
            starts = torch.cumsum(counts[s], 0) - counts[s]
            t = offset[b] + torch.arange(len(b), device=device) - starts[b]
            scale[b, t], gy[b, t], gx[b, t] = s, i * s, j * s
            groups[s] = (b, t, i * s, j * s)
            up = m.repeat_interleave(s, dim=1).repeat_interleave(s, dim=2).long()
            cell, cover = cell + s * up, cover + up
        offset = offset + counts[s]
    if check and not bool((cover == 1).all()):
        raise ValueError("leaf masks do not tile the grid")
    valid = torch.arange(length, device=device)[None, :] < n[:, None]
    return Layout(scale, gy, gx, valid, n, cell, groups, min(host[-1]) != length)
