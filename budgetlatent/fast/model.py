"""FLUX.2 [klein] 4B MMDiT trunk + BudgetPix s8 adaptive-token wrapper.

Derived from BudgetAny/BudgetLatent (`budgetlatent/models/flux2_trunk.py` and `budgetpix.py`, MIT License).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .added_modules import CascadeMixer2D, CascadeRefineStage2D, MipNeRFIPE2DV3, hf_skip_gain, refine_stage_fast
from .layout import COARSE, GRID, Layout
from . import fused_ops as _fused
from . import quack_ops as _Q

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:
    SDPBackend = sdpa_kernel = None

SCALE_INDEX = {1: 0, 2: 1, 4: 2, 8: 3}
SCALES_ALL = (1, 2, 4, 8)
FP32_ONLY = ("refiners.",)

SDPA_BACKEND = None
VARLEN_ATTENTION = True
ROPE_COMPLEX = False
USE_FA4 = True
PACKED_VARLEN = True  # padded (pooled) layouts -> 1D packed varlen trunk
# torch.compile'd FP32 refiner cascades on the regular static path. The packed (pooled) path keeps the eager
# decode so its validated chaotic trajectory stays bit-identical.
COMPILE_REFINERS = True
# Compiled refiner decode: run the independent s=8/4/2 chains concurrently on side streams (bit-identical).
PARALLEL_DECODE = True
# Regular-path (unmasked FA4) attention uses the stack-free RoPE formulation; pooled/varlen keeps apply_rope.
FAST_ROPE = False
# Regular path: fused Triton QK-RMSNorm + RoPE (fused_ops) writing bf16 bshd q/k once (and the joint v).
FUSED_QK = True
# Regular path, last single block: skip linear1's q/MLP columns for the (discarded) text rows.
LAST_BLOCK_PRUNE = True
# Regular path, M = rows*L >= QUACK_MIN_M: quack SwiGLU-epilogue GEMM for the single-block MLP (pinned config).
QUACK_MLP = True
# Regular path double-block img/txt MLPs at M = rows*tokens >= QUACK_DOUBLE_MIN_M: same quack SwiGLU epilogue.
QUACK_DOUBLE = True
QUACK_DOUBLE_MIN_M = 400  # empirically chosen on GH200 for the double-block MLP
# Regular path, rows == 1 and Lt + N <= GROUPED_DOUBLE_MAX_TOK: each txt/img GEMM pair of a double block runs as ONE
# quack grouped (varlen-M) GEMM over the joint [txt; img] rows (bitwise equal; fills the GPU at small M).
GROUPED_DOUBLE = True
# Regular path single blocks (M < QUACK_MIN_M) and the last block: FA4 writes straight into the linear2 input
# buffer and a Triton SwiGLU fills the MLP columns (blopt::attn_mlp_cat; bitwise equal, no attention copy).
CAT_FUSED = True
# Base CFG: the first double block's img QKV projection is computed for the cond half only (rows are [x; x]).
CFG_DEDUP = True
# Regular compiled trunk: single-block boundaries via the single-pass blopt::res_ln_mod kernel (inductor's fusion
# re-read deferred residual terms in two looped passes).
RES_LN_FUSED = True
# Pooled packed path: single-block boundaries via the single-pass residual+LN+modulation kernel (row-indexed mods).
PACKED_RES_LN = True
# Pooled: last single block runs its MLP on the image rows only; final residual as one gather+residual kernel
# (both bitwise equal to the previous path).
PACKED_LAST_PRUNE = True
# Pooled double blocks: single-pass residual+LN+mod boundaries + Triton packed joint q/k/v kernel (numerics change).
PACKED_DOUBLE_FUSED = True
PACKED_FAST_RESIDUAL = True
PACKED_JOIN_FUSED = True  # double->single transition: residuals scattered straight into packed order (bit-exact)
# Layout builder: static_prepare's index/gather math (bitwise exact) as one torch.compile'd graph (was ~0.4 ms of
# small eager kernels per layout).
STATIC_PREPARE_COMPILED = True
RES_LN_DOUBLE = True  # same single-pass boundary kernels for the double blocks (non-grouped regular path)
# rows==1 grouped (dist_b10) variant on a joint [txt; img] stream with split modulation: correct but no measurable
# gain in A/B (-0.03%), so off.
RES_LN_GROUPED = False
GROUPED_DOUBLE_MAX_TOK = 1536
GROUPED_GATED = True  # grouped path MLP up-projection with the quack SwiGLU epilogue (varlen-M gated GEMM)
# Round to BF16 before the gated activation to match linear + SwiGLU; rounding only
# after the activation can change the pooled layout on a later step.
PACKED_QUACK = True
PACKED_QUACK_DOUBLE = True
PACKED_SPLIT_LINEAR2 = True  # pooled single blocks: split linear2 (no cat); not bit-exact (GEMM accumulation order)
# Single blocks additionally take the quack path for M in QUACK_MID_M (in-step A/B: M=2559 +0.64%,
# M=1842 -1.96%, M=4608 -0.33%).
QUACK_MID_M = (2000, 3500)


def _quack_single(m: int) -> bool:
    return m >= QUACK_MIN_M or QUACK_MID_M[0] <= m < QUACK_MID_M[1]


QUACK_MIN_M = 5000  # A/B: +0.8% M=5118, +0.6-0.9% M=9216, +2.2% M=20472, +1.6% M=40944; M=4608 not better

try:
    from quack.gemm_interface import gemm_gated as _quack_gemm_gated

    def _quack_gated(h2d: torch.Tensor, w_mlp: torch.Tensor) -> torch.Tensor:
        _, act = _quack_gemm_gated(
            h2d, w_mlp.t(), activation="swiglu", concat_layout=("B",), store_preact=False, tuned=False
        )
        return act

except Exception:  # pragma: no cover
    _quack_gated = None
# Pooled packed path upgrades (per-block compile kept; eager-like rounding):
PACKED_FUSED_QK = True  # fused Triton QK-RMSNorm(->bf16)+RoPE for packed single blocks
PACKED_COMPILED_EMBED = False  # torch.compile'd pyramid embed (+0.25%) drops eager bf16 intermediate roundings; off
PACKED_COMPILED_DECODE = True  # torch.compile'd FP32 refiner cascades
# Regular static path: time_vec + modulations + 25 blocks + final layer traced as ONE torch.compile graph so
# inductor fuses each block's residual add into the next block's LayerNorm/modulation (pooled path unaffected).
COMPILE_TRUNK = True
EMBED_IN_TRUNK = True  # static pyramid embed traced inside the same compiled trunk graph

try:  # Hopper FA4 (CuTe DSL) forward, native bshd layout
    from flash_attn.cute.interface import _flash_attn_fwd as _fa4_fwd
except Exception:  # pragma: no cover
    _fa4_fwd = None

if _fa4_fwd is not None:

    @torch.library.custom_op("blopt::fa4_attention", mutates_args=())
    def fa4_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return _fa4_fwd(q, k, v)[0]

    @fa4_attention.register_fake
    def _fa4_attention_fake(q, k, v):
        return q.new_empty(tuple(q.shape[:-1]) + (v.shape[-1],))

    @torch.library.custom_op("blopt::fa4_varlen", mutates_args=())
    def fa4_varlen(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_q: torch.Tensor, cu_k: torch.Tensor, max_q: int, max_k: int
    ) -> torch.Tensor:
        # SM90 varlen tile scheduler sizes its grid from total_q; max_seqlen is only an upper bound here.
        return _fa4_fwd(q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=max_q, max_seqlen_k=max_k)[0]

    @fa4_varlen.register_fake
    def _fa4_varlen_fake(q, k, v, cu_q, cu_k, max_q, max_k):
        return q.new_empty(tuple(q.shape[:-1]) + (v.shape[-1],))

else:
    fa4_attention = None
    fa4_varlen = None

# FA4 serves every unmasked attention (dense / exact layouts, CUDA-graph path where its host-side launch cost
# is free). Padded pooled batches (KeyLengths) keep the grouped SDPA path.
_FA4_ACTIVE = USE_FA4 and fa4_attention is not None


@dataclass
class TrunkConfig:
    in_channels: int = 128
    context_in_dim: int = 7680
    hidden_size: int = 3072
    num_heads: int = 24
    depth: int = 5
    depth_single_blocks: int = 20
    axes_dim: tuple = (32, 32, 32, 32)
    theta: int = 2000
    mlp_ratio: float = 3.0


@dataclass
class BPConfig:
    grid: int = GRID
    mix_bottleneck: int = 256
    use_ipe_2d: bool = True
    rope_box_damping: bool = True
    refine_width: int = 128
    refine_depth: int = 2
    refine_heads: int = 4
    refine_mlp_hidden: int = 352
    use_hf_skip: bool = True
    hf_rho: float = 0.25


def _packed_final_residual(x: torch.Tensor, g: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """x + g * out in fp32 with a single bf16 rounding (what the fused compiled block epilogue computed)."""
    return (x.float() + g.float() * out.float()).to(x.dtype)


class KeyLengths:
    __slots__ = ("lengths",)

    def __init__(self, lengths):
        self.lengths = tuple(int(n) for n in lengths)


def timestep_embedding(t: torch.Tensor, dim: int = 256, max_period: int = 10000, time_factor: float = 1000.0) -> torch.Tensor:
    t = time_factor * t.float()
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def rope_frequencies(axis_dim: int, theta: int, device=None) -> torch.Tensor:
    scale = torch.arange(0, axis_dim, 2, dtype=torch.float64, device=device) / axis_dim
    return 1.0 / (theta ** scale)


def rope_tables(pos: torch.Tensor, axes_dim: tuple, theta: int, var: torch.Tensor | None = None):
    cos, sin = [], []
    pos = pos.double()
    for a, d in enumerate(axes_dim):
        omega = rope_frequencies(d, theta, pos.device)
        ang = pos[..., a, None] * omega
        c, s = torch.cos(ang), torch.sin(ang)
        if var is not None:
            damp = torch.exp(-0.5 * omega ** 2 * var[..., a, None].double())
            c, s = c * damp, s * damp
        cos.append(c)
        sin.append(s)
    return torch.cat(cos, dim=-1).float(), torch.cat(sin, dim=-1).float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if ROPE_COMPLEX and not torch.compiler.is_compiling():
        xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)).contiguous())
        return torch.view_as_real(xc * torch.complex(cos, sin)).flatten(-2).to(x.dtype)
    x1, x2 = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((cos * x1 - sin * x2, sin * x1 + cos * x2), dim=-1).flatten(-2).to(x.dtype)


def apply_rope_fast(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Same FP32 rotation as apply_rope (pairs (x1, x2) -> (c*x1 - s*x2, s*x1 + c*x2)) without torch.stack:
    out = xp*c + swap(xp)*[-1, 1]*s. Under inductor this fuses with QK-RMSNorm into one bf16-output kernel
    (the stack form made inductor materialize the rotated k in FP32 and convert it in an extra pass)."""
    xp = x.float().unflatten(-1, (-1, 2))
    sign = torch.arange(2, device=x.device, dtype=torch.float32) * 2.0 - 1.0
    out = xp * cos[..., None] + xp.flip(-1) * sign * sin[..., None]
    return out.flatten(-2).to(x.dtype)


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    if SDPA_BACKEND == "fp32":  # diagnostic high-precision reference only
        with torch.autocast(device_type=q.device.type, enabled=False):
            return F.scaled_dot_product_attention(q.float(), k.float(), v.float()).to(q.dtype)
    if SDPA_BACKEND == "cudnn" and sdpa_kernel is not None:
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v)
    return F.scaled_dot_product_attention(q, k, v)


@torch.compiler.disable
def varlen_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, keys: KeyLengths) -> torch.Tensor:
    lengths = keys.lengths
    b, _, lq, _ = q.shape
    off = k.shape[2] - lq
    outs, i = [], 0
    while i < b:
        j, n = i + 1, lengths[i]
        while j < b and lengths[j] == n:
            j += 1
        o = _sdpa(q[i:j, :, : n - off], k[i:j, :, :n], v[i:j, :, :n])
        outs.append(F.pad(o, (0, 0, 0, lq - (n - off))) if n - off < lq else o)
        i = j
    return outs[0] if len(outs) == 1 else torch.cat(outs)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, pe_q, pe_k, mask=None) -> torch.Tensor:
    """q, k, v in bshd layout [b, L, H, D]; pe tables [b, 1, L, D/2] (broadcast over heads)."""
    if mask is None and _FA4_ACTIVE and fa4_attention is not None:
        rope = apply_rope_fast if FAST_ROPE else apply_rope
        q = rope(q, pe_q[0].transpose(1, 2), pe_q[1].transpose(1, 2))
        k = rope(k, pe_k[0].transpose(1, 2), pe_k[1].transpose(1, 2))
        return fa4_attention(q, k, v).flatten(2)
    q = apply_rope(q, pe_q[0].transpose(1, 2), pe_q[1].transpose(1, 2))
    k = apply_rope(k, pe_k[0].transpose(1, 2), pe_k[1].transpose(1, 2))
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if isinstance(mask, KeyLengths):
        out = varlen_attention(q, k, v, mask)
    elif mask is None and SDPA_BACKEND == "fp32":  # diagnostic high-precision reference only
        with torch.autocast(device_type=q.device.type, enabled=False):
            out = F.scaled_dot_product_attention(q.float(), k.float(), v.float()).to(q.dtype)
    elif mask is None and SDPA_BACKEND == "flash" and sdpa_kernel is not None:  # diagnostic
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = F.scaled_dot_product_attention(q, k, v)
    elif mask is None and SDPA_BACKEND == "cudnn" and sdpa_kernel is not None:
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            out = F.scaled_dot_product_attention(q, k, v)
    else:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out.transpose(1, 2).flatten(2)


# Host-side row segments of the packed sequence for the per-row cuDNN attention path. Set by the runner
# before each eager packed forward (layout-only data; not a graph input, so no dynamo guards/recompiles).
_ROW_SEGMENTS: dict = {}
# "rows": per-row cuDNN SDPA;
# "fa4": one FA4 varlen call (faster, CUDA-graphable, but numerically a different kernel).
PACKED_ATTENTION = "fa4"


@torch.library.custom_op("blopt::sdpa_rows", mutates_args=())
def sdpa_rows(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, img_q: bool) -> torch.Tensor:
    segs_k = _ROW_SEGMENTS["full"]
    segs_q = _ROW_SEGMENTS["img"] if img_q else segs_k
    out = q.new_empty(tuple(q.shape[:-1]) + (v.shape[-1],))
    for (qa, qb), (ka, kb) in zip(segs_q, segs_k):
        o = _sdpa(q[qa:qb][None].transpose(1, 2), k[ka:kb][None].transpose(1, 2), v[ka:kb][None].transpose(1, 2))
        out[qa:qb] = o[0].transpose(0, 1)
    return out


@sdpa_rows.register_fake
def _sdpa_rows_fake(q, k, v, img_q):
    return q.new_empty(tuple(q.shape[:-1]) + (v.shape[-1],))


@torch.library.custom_op("blopt::cudnn_varlen", mutates_args=())
def cudnn_varlen(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_q: torch.Tensor, cu_k: torch.Tensor, max_q: int, max_k: int
) -> torch.Tensor:
    # cuDNN SM90 flash fprop in ragged/varlen mode; graph-capturable.
    return torch.ops.aten._cudnn_attention_forward(q, k, v, None, cu_q, cu_k, max_q, max_k, False, 0.0, False, False)[0]


@cudnn_varlen.register_fake
def _cudnn_varlen_fake(q, k, v, cu_q, cu_k, max_q, max_k):
    return q.new_empty(tuple(q.shape[:-1]) + (v.shape[-1],))


def varlen_core(q, k, v, cu_q, cu_k, max_q: int, max_k: int) -> torch.Tensor:
    """Packed varlen attention on already-roped q/k ([T, H, D]); returns [Tq, H*D]."""
    if PACKED_ATTENTION == "cudnn":
        return cudnn_varlen(q, k, v, cu_q, cu_k, max_q, max_k).flatten(1)
    return fa4_varlen(q, k, v, cu_q, cu_k, max_q, max_k).flatten(1)


def attention_varlen(q, k, v, pe_q, pe_k, cu_q, cu_k, max_q: int, max_k: int) -> torch.Tensor:
    """Packed 1D varlen attention. q/k/v: [T, H, D]; pe tables [1, 1, T, D/2]; returns [Tq, H*D]."""
    q = apply_rope(q, pe_q[0][0, 0][:, None, :], pe_q[1][0, 0][:, None, :])
    k = apply_rope(k, pe_k[0][0, 0][:, None, :], pe_k[1][0, 0][:, None, :])
    if PACKED_ATTENTION == "rows":
        return sdpa_rows(q, k, v, q.shape[0] != k.shape[0]).flatten(1)
    if PACKED_ATTENTION == "cudnn":
        return cudnn_varlen(q, k, v, cu_q, cu_k, max_q, max_k).flatten(1)
    return fa4_varlen(q, k, v, cu_q, cu_k, max_q, max_k).flatten(1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.scale.float()).to(x.dtype)


class QKNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.query_norm = RMSNorm(dim)
        self.key_norm = RMSNorm(dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        return self.query_norm(q), self.key_norm(k)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.norm = QKNorm(dim // num_heads)
        self.proj = nn.Linear(dim, dim, bias=False)

    def qkv_heads(self, x: torch.Tensor):
        b, l, _ = x.shape
        q, k, v = self.qkv(x).view(b, l, 3, self.num_heads, -1).unbind(2)
        q, k = self.norm(q, k)
        return q, k, v


class SiLUActivation(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return F.silu(x1) * x2


class Modulation(nn.Module):
    def __init__(self, dim: int, double: bool):
        super().__init__()
        self.multiplier = 6 if double else 3
        self.lin = nn.Linear(dim, self.multiplier * dim, bias=False)

    def forward(self, vec: torch.Tensor):
        out = self.lin(F.silu(vec))[:, None, :].chunk(self.multiplier, dim=-1)
        return (out[:3], out[3:]) if self.multiplier == 6 else out


class MLPEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden_dim, bias=False)
        self.silu = nn.SiLU()
        self.out_layer = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(self.silu(self.in_layer(x)))


def _mlp_fwd(mlp: nn.Sequential, h: torch.Tensor, regular: bool, packed: bool = False) -> torch.Tensor:
    """Double-block SwiGLU MLP. At large M: up-projection + SwiGLU fused in one quack GEMM epilogue (the
    2*mlp_hidden pre-activation never hits HBM), then the down-projection. Regular path: SwiGLU on fp32
    accumulators; packed (pooled) path: bf16-rounded gate/up first (bit-identical to bf16 linear + SwiGLU)."""
    b, n, d = h.shape
    if (regular or packed) and QUACK_DOUBLE and _quack_gated is not None and b * n >= QUACK_DOUBLE_MIN_M:
        w_up, w_down = mlp[0].weight, mlp[2].weight
        h2d = h.to(w_up.dtype).reshape(b * n, d)
        act = _Q.gated_swiglu(h2d, w_up, True) if packed else _quack_gated(h2d, w_up)
        if regular and not packed:
            return _Q.lin(act, w_down).view(b, n, -1)
        return F.linear(act, w_down).view(b, n, -1)
    if regular and not packed:
        return _Q.lin(mlp[1](_Q.lin(h, mlp[0].weight)), mlp[2].weight)
    return mlp(h)


class DoubleStreamBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.img_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_attn = SelfAttention(hidden_size, num_heads)
        self.img_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden * 2, bias=False),
            SiLUActivation(),
            nn.Linear(mlp_hidden, hidden_size, bias=False),
        )
        self.txt_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.txt_attn = SelfAttention(hidden_size, num_heads)
        self.txt_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.txt_mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden * 2, bias=False),
            SiLUActivation(),
            nn.Linear(mlp_hidden, hidden_size, bias=False),
        )

    def stack_weights(self) -> None:
        """Re-home the txt/img Linear weights as views of stacked [2, N, K] buffers ([txt, img]) so one grouped
        varlen-M GEMM serves both streams. Values are unchanged; in-place family swaps write through the views."""
        pairs = {
            "qkv": (self.txt_attn.qkv, self.img_attn.qkv),
            "proj": (self.txt_attn.proj, self.img_attn.proj),
            "up": (self.txt_mlp[0], self.img_mlp[0]),
            "down": (self.txt_mlp[2], self.img_mlp[2]),
        }
        for name, (tlin, ilin) in pairs.items():
            w = torch.stack([tlin.weight.detach(), ilin.weight.detach()]).contiguous()
            tlin.weight = nn.Parameter(w[0], requires_grad=False)
            ilin.weight = nn.Parameter(w[1], requires_grad=False)
            self.register_buffer(f"_w2_{name}", w, persistent=False)

    def _grouped_ok(self, img, txt, mask) -> bool:
        return (
            GROUPED_DOUBLE
            and mask is None
            and FUSED_QK
            and _FA4_ACTIVE
            and fa4_attention is not None
            and _Q.grouped_available
            and img.shape[0] == 1
            and txt.shape[1] + img.shape[1] <= GROUPED_DOUBLE_MAX_TOK
            and getattr(self, "_w2_qkv", None) is not None
        )

    def _forward_grouped(self, img, txt, mod_img, mod_txt, pe):
        """rows == 1, small token counts: the joint sequence is [txt; img], so each txt/img GEMM pair runs as ONE
        grouped launch over the joint rows (same math, bitwise equal to the per-stream GEMMs)."""
        (i_sh1, i_sc1, i_g1), (i_sh2, i_sc2, i_g2) = mod_img
        (t_sh1, t_sc1, t_g1), (t_sh2, t_sc2, t_g2) = mod_txt
        lt = txt.shape[1]
        bf = self._w2_qkv.dtype
        h = torch.cat(
            (((1 + t_sc1) * self.txt_norm1(txt) + t_sh1).to(bf), ((1 + i_sc1) * self.img_norm1(img) + i_sh1).to(bf)), dim=1
        )[0]
        qkv = _Q.gemm_grouped2(h, self._w2_qkv, lt)
        ia, ta = self.img_attn.norm, self.txt_attn.norm
        q, k, v = _fused.joint_qkv_norm_rope(
            qkv[:lt][None], qkv[lt:][None], ta.query_norm.scale, ta.key_norm.scale, ia.query_norm.scale,
            ia.key_norm.scale, pe[0][:, 0], pe[1][:, 0], self.img_attn.num_heads, ia.query_norm.eps,
        )
        attn = fa4_attention(q, k, v).flatten(2)
        proj = _Q.gemm_grouped2(attn[0], self._w2_proj, lt)[None]
        img = img + i_g1 * proj[:, lt:]
        txt = txt + t_g1 * proj[:, :lt]
        h = torch.cat(
            (((1 + t_sc2) * self.txt_norm2(txt) + t_sh2).to(bf), ((1 + i_sc2) * self.img_norm2(img) + i_sh2).to(bf)), dim=1
        )[0]
        if GROUPED_GATED:
            act = _Q.gemm_grouped2_swiglu(h, self._w2_up, lt)
        else:
            act = self.img_mlp[1](_Q.gemm_grouped2(h, self._w2_up, lt))
        out = _Q.gemm_grouped2(act, self._w2_down, lt)[None]
        img = img + i_g2 * out[:, lt:]
        txt = txt + t_g2 * out[:, :lt]
        return img, txt

    def forward_grouped_fused(self, X, pend, mod_img, mod_txt, pe, lt: int):
        """rows == 1 grouped path on the joint residual stream X = [txt; img] ([1, lt+n, D]): split-modulation
        residual+LN kernels write the grouped GEMM inputs directly (no per-stream LN passes, no cats). pend is the
        previous block's joint MLP output (gated by g2 inside this block's LN1)."""
        (i_sh1, i_sc1, i_g1), (i_sh2, i_sc2, i_g2) = mod_img
        (t_sh1, t_sc1, t_g1), (t_sh2, t_sc2, t_g2) = mod_txt
        eps = float(self.img_norm1.eps)
        if pend is None:
            h = _fused.ln_mod_split(X, t_sc1, i_sc1, t_sh1, i_sh1, lt, eps)
        else:
            X, h = _fused.res_ln_mod_split(X, pend, t_g2, i_g2, t_sc1, i_sc1, t_sh1, i_sh1, lt, eps)
        qkv = _Q.gemm_grouped2(h[0], self._w2_qkv, lt)
        ia, ta = self.img_attn.norm, self.txt_attn.norm
        q, k, v = _fused.joint_qkv_norm_rope(
            qkv[:lt][None], qkv[lt:][None], ta.query_norm.scale, ta.key_norm.scale, ia.query_norm.scale,
            ia.key_norm.scale, pe[0][:, 0], pe[1][:, 0], self.img_attn.num_heads, ia.query_norm.eps,
        )
        attn = fa4_attention(q, k, v).flatten(2)
        proj = _Q.gemm_grouped2(attn[0], self._w2_proj, lt)[None]
        X, h2 = _fused.res_ln_mod_split(X, proj, t_g1, i_g1, t_sc2, i_sc2, t_sh2, i_sh2, lt, eps)
        act = self.img_mlp[1](_Q.gemm_grouped2(h2[0], self._w2_up, lt))
        return X, _Q.gemm_grouped2(act, self._w2_down, lt)[None]

    def forward_fused(self, img, txt, pend_img, pend_txt, mod_img, mod_txt, pe, cfg_dup: bool = False):
        """Regular path with single-pass residual+LayerNorm+modulation kernels. pend_* are the previous block's MLP
        outputs whose gated residual (g2) is applied inside this block's LN1 kernel; returns the updated residual
        streams and this block's MLP outputs (pending)."""
        (i_sh1, i_sc1, i_g1), (i_sh2, i_sc2, i_g2) = mod_img
        (t_sh1, t_sc1, t_g1), (t_sh2, t_sc2, t_g2) = mod_txt
        eps = float(self.img_norm1.eps)
        if pend_img is None:
            if cfg_dup:
                hb = img.shape[0] // 2
                hi = _fused.ln_mod(img[:hb], i_sc1[:hb], i_sh1[:hb], eps)
                iq = _Q.lin(hi, self.img_attn.qkv.weight)
                img_qkv = torch.cat((iq, iq), dim=0)
            else:
                img_qkv = _Q.lin(_fused.ln_mod(img, i_sc1, i_sh1, eps), self.img_attn.qkv.weight)
            ht = _fused.ln_mod(txt, t_sc1, t_sh1, eps)
        else:
            img, hi = _fused.res_ln_mod(img, pend_img, i_g2, i_sc1, i_sh1, eps)
            img_qkv = _Q.lin(hi, self.img_attn.qkv.weight)
            txt, ht = _fused.res_ln_mod(txt, pend_txt, t_g2, t_sc1, t_sh1, eps)
        txt_qkv = _Q.lin(ht, self.txt_attn.qkv.weight)
        ia, ta = self.img_attn.norm, self.txt_attn.norm
        q, k, v = _fused.joint_qkv_norm_rope(
            txt_qkv, img_qkv, ta.query_norm.scale, ta.key_norm.scale, ia.query_norm.scale, ia.key_norm.scale,
            pe[0][:, 0], pe[1][:, 0], self.img_attn.num_heads, ia.query_norm.eps,
        )
        attn = fa4_attention(q, k, v).flatten(2)
        lt = txt.shape[1]
        img, h2i = _fused.res_ln_mod(img, _Q.lin(attn[:, lt:], self.img_attn.proj.weight), i_g1, i_sc2, i_sh2, eps)
        txt, h2t = _fused.res_ln_mod(txt, _Q.lin(attn[:, :lt], self.txt_attn.proj.weight), t_g1, t_sc2, t_sh2, eps)
        return img, txt, _mlp_fwd(self.img_mlp, h2i, True), _mlp_fwd(self.txt_mlp, h2t, True)

    def forward(self, img, txt, mod_img, mod_txt, pe, mask=None, cfg_dup: bool = False):
        if self._grouped_ok(img, txt, mask):
            return self._forward_grouped(img, txt, mod_img, mod_txt, pe)
        (i_sh1, i_sc1, i_g1), (i_sh2, i_sc2, i_g2) = mod_img
        (t_sh1, t_sc1, t_g1), (t_sh2, t_sc2, t_g2) = mod_txt
        if mask is None and FUSED_QK and _FA4_ACTIVE and fa4_attention is not None:
            if cfg_dup:
                # first double block under CFG: img rows are [x; x] with identical modulation, so the img QKV
                # projection is computed once for the cond half and shared (bitwise identical rows).
                hb = img.shape[0] // 2
                iq = _Q.lin((1 + i_sc1[:hb]) * self.img_norm1(img[:hb]) + i_sh1[:hb], self.img_attn.qkv.weight)
                img_qkv = torch.cat((iq, iq), dim=0)
            else:
                img_qkv = _Q.lin((1 + i_sc1) * self.img_norm1(img) + i_sh1, self.img_attn.qkv.weight)
            txt_qkv = _Q.lin((1 + t_sc1) * self.txt_norm1(txt) + t_sh1, self.txt_attn.qkv.weight)
            ia, ta = self.img_attn.norm, self.txt_attn.norm
            q, k, v = _fused.joint_qkv_norm_rope(
                txt_qkv, img_qkv, ta.query_norm.scale, ta.key_norm.scale, ia.query_norm.scale, ia.key_norm.scale,
                pe[0][:, 0], pe[1][:, 0], self.img_attn.num_heads, ia.query_norm.eps,
            )
            attn = fa4_attention(q, k, v).flatten(2)
        else:
            img_q, img_k, img_v = self.img_attn.qkv_heads((1 + i_sc1) * self.img_norm1(img) + i_sh1)
            txt_q, txt_k, txt_v = self.txt_attn.qkv_heads((1 + t_sc1) * self.txt_norm1(txt) + t_sh1)
            q = torch.cat((txt_q, img_q), dim=1)
            k = torch.cat((txt_k, img_k), dim=1)
            v = torch.cat((txt_v, img_v), dim=1)
            attn = attention(q, k, v, pe, pe, mask)
        lt = txt.shape[1]
        if mask is None:
            img = img + i_g1 * _Q.lin(attn[:, lt:], self.img_attn.proj.weight)
        else:
            img = img + i_g1 * self.img_attn.proj(attn[:, lt:])
        img = img + i_g2 * _mlp_fwd(self.img_mlp, (1 + i_sc2) * self.img_norm2(img) + i_sh2, mask is None)
        if mask is None:
            txt = txt + t_g1 * _Q.lin(attn[:, :lt], self.txt_attn.proj.weight)
        else:
            txt = txt + t_g1 * self.txt_attn.proj(attn[:, :lt])
        txt = txt + t_g2 * _mlp_fwd(self.txt_mlp, (1 + t_sc2) * self.txt_norm2(txt) + t_sh2, mask is None)
        return img, txt

    def forward_packed_fused(self, img, txt, pend_img, pend_txt, mod_img, mod_txt, pe, img_row, join_idx, txt_pos,
                             img_pos, cu, max_len: int):
        """Packed double block with single-pass residual+LN+modulation kernels (img modulation rows via img_row) and
        one Triton kernel building the packed joint q/k (QK-RMSNorm -> bf16 -> RoPE) and v. pend_* are the previous
        block's MLP outputs (gated by g2 inside this block's LN1); returns (img, txt, mlp_img, mlp_txt)."""
        (i_sh1, i_sc1, i_g1), (i_sh2, i_sc2, i_g2) = mod_img
        (t_sh1, t_sc1, t_g1), (t_sh2, t_sc2, t_g2) = mod_txt
        eps = float(self.img_norm1.eps)
        if pend_img is None:
            hi = _fused.ln_mod_rows(img, i_sc1, i_sh1, img_row, eps)
            ht = _fused.ln_mod(txt, t_sc1, t_sh1, eps)
        else:
            img, hi = _fused.res_ln_mod_rows(img, pend_img, i_g2, i_sc1, i_sh1, img_row, eps)
            txt, ht = _fused.res_ln_mod(txt, pend_txt, t_g2, t_sc1, t_sh1, eps)
        ia, ta = self.img_attn.norm, self.txt_attn.norm
        q, k, v = _fused.packed_joint_qkv(
            F.linear(ht, self.txt_attn.qkv.weight), F.linear(hi, self.img_attn.qkv.weight), join_idx,
            ta.query_norm.scale, ta.key_norm.scale, ia.query_norm.scale, ia.key_norm.scale,
            pe[0][0, 0], pe[1][0, 0], self.img_attn.num_heads, ia.query_norm.eps,
        )
        attn = varlen_core(q, k, v, cu, cu, max_len, max_len)
        rows, lt = txt.shape[0], txt.shape[1]
        img, h2i = _fused.res_ln_mod_rows(
            img, F.linear(attn[img_pos], self.img_attn.proj.weight)[None], i_g1, i_sc2, i_sh2, img_row, eps
        )
        txt, h2t = _fused.res_ln_mod(
            txt, F.linear(attn[txt_pos].view(rows, lt, -1), self.txt_attn.proj.weight), t_g1, t_sc2, t_sh2, eps
        )
        mi = _mlp_fwd(self.img_mlp, h2i, False, PACKED_QUACK_DOUBLE)
        mt = _mlp_fwd(self.txt_mlp, h2t, False, PACKED_QUACK_DOUBLE)
        return img, txt, mi, mt

    def forward_packed(self, img, txt, mod_img, mod_txt, pe, img_row, join_idx, txt_pos, img_pos, cu, max_len: int):
        """img: packed [1, Ti, D] (row-major over rows); txt: [R, lt, D]. Per-token modulation via img_row."""
        (i_sh1, i_sc1, i_g1), (i_sh2, i_sc2, i_g2) = [[m[:, 0][img_row][None] for m in tr] for tr in mod_img]
        (t_sh1, t_sc1, t_g1), (t_sh2, t_sc2, t_g2) = mod_txt
        img_q, img_k, img_v = self.img_attn.qkv_heads((1 + i_sc1) * self.img_norm1(img) + i_sh1)
        txt_q, txt_k, txt_v = self.txt_attn.qkv_heads((1 + t_sc1) * self.txt_norm1(txt) + t_sh1)
        q = torch.cat((txt_q.flatten(0, 1), img_q[0]), dim=0)[join_idx]
        k = torch.cat((txt_k.flatten(0, 1), img_k[0]), dim=0)[join_idx]
        v = torch.cat((txt_v.flatten(0, 1), img_v[0]), dim=0)[join_idx]
        attn = attention_varlen(q, k, v, pe, pe, cu, cu, max_len, max_len)
        rows, lt = txt.shape[0], txt.shape[1]
        img = img + i_g1 * self.img_attn.proj(attn[img_pos][None])
        img = img + i_g2 * _mlp_fwd(self.img_mlp, (1 + i_sc2) * self.img_norm2(img) + i_sh2, False, PACKED_QUACK_DOUBLE)
        txt = txt + t_g1 * self.txt_attn.proj(attn[txt_pos].view(rows, lt, -1))
        txt = txt + t_g2 * _mlp_fwd(self.txt_mlp, (1 + t_sc2) * self.txt_norm2(txt) + t_sh2, False, PACKED_QUACK_DOUBLE)
        return img, txt


class SingleStreamBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        self.hidden_size, self.num_heads = hidden_size, num_heads
        self.mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.linear1 = nn.Linear(hidden_size, hidden_size * 3 + self.mlp_hidden_dim * 2, bias=False)
        self.linear2 = nn.Linear(hidden_size + self.mlp_hidden_dim, hidden_size, bias=False)
        self.norm = QKNorm(hidden_size // num_heads)
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp_act = SiLUActivation()

    def core(self, hmod, pe, skip: int = 0):
        """Regular path body given the modulated pre-norm input hmod (bf16 [b, l, D]); returns the linear2 output
        (rows skip.. only) WITHOUT the gated residual, which the caller fuses into the next LayerNorm."""
        b, l, _ = hmod.shape
        hs = self.hidden_size
        w1, w2 = self.linear1.weight, self.linear2.weight
        nrm = self.norm
        if skip and LAST_BLOCK_PRUNE:
            kv_txt = _Q.lin(hmod[:, :skip], w1[hs: 3 * hs])
            lin_img = _Q.lin(hmod[:, skip:], w1)
            q, k, v = _fused.last_block_qkv(
                kv_txt, lin_img, nrm.query_norm.scale, nrm.key_norm.scale, pe[0][:, 0], pe[1][:, 0],
                self.num_heads, nrm.query_norm.eps,
            )
            return _Q.lin(_fused.attn_mlp_cat(q, k, v, lin_img, 0), w2)
        if not skip and QUACK_MLP and _quack_single(b * l) and _quack_gated is not None:
            qkv = _Q.lin(hmod, w1[: 3 * hs])
            act = _quack_gated(hmod.reshape(b * l, -1), w1[3 * hs:])
            q, k = _fused.qk_norm_rope(
                qkv, nrm.query_norm.scale, nrm.key_norm.scale, pe[0][:, 0], pe[1][:, 0],
                0, hs, self.num_heads, 0, nrm.query_norm.eps,
            )
            v = qkv[..., 2 * hs: 3 * hs].view(b, l, self.num_heads, -1)
            attn = fa4_attention(q, k, v).reshape(b * l, hs)
            return _Q.qaddmm(_Q.lin(act, w2[:, hs:]), attn, w2[:, :hs]).view(b, l, hs)
        lin = _Q.lin(hmod, w1)
        q, k = _fused.qk_norm_rope(
            lin, nrm.query_norm.scale, nrm.key_norm.scale, pe[0][:, 0], pe[1][:, 0],
            0, hs, self.num_heads, int(skip), nrm.query_norm.eps,
        )
        v = lin[..., 2 * hs: 3 * hs].view(b, l, self.num_heads, -1)
        return _Q.lin(_fused.attn_mlp_cat(q, k, v, lin, int(skip)), w2)

    def forward(self, x, mod, pe, mask=None, skip: int = 0):
        shift, scale, gate = mod
        b, l, _ = x.shape
        if skip and mask is None and FUSED_QK and LAST_BLOCK_PRUNE and _FA4_ACTIVE and fa4_attention is not None:
            # Last block: only image rows are queried/returned, so text rows need just k|v (6144 of 27648 cols).
            hs = self.hidden_size
            h = (1 + scale) * self.pre_norm(x) + shift
            w1 = self.linear1.weight
            kv_txt = _Q.lin(h[:, :skip], w1[hs: 3 * hs])
            lin_img = _Q.lin(h[:, skip:], w1)
            nrm = self.norm
            q, k, v = _fused.last_block_qkv(
                kv_txt, lin_img, nrm.query_norm.scale, nrm.key_norm.scale, pe[0][:, 0], pe[1][:, 0],
                self.num_heads, nrm.query_norm.eps,
            )
            if CAT_FUSED:
                cat = _fused.attn_mlp_cat(q, k, v, lin_img, 0)
                return x[:, skip:] + gate * _Q.lin(cat, self.linear2.weight)
            attn = fa4_attention(q, k, v).flatten(2)
            mlp = lin_img[..., 3 * hs:]
            return x[:, skip:] + gate * _Q.lin(torch.cat((attn, self.mlp_act(mlp)), dim=2), self.linear2.weight)
        if (
            not skip and mask is None and FUSED_QK and QUACK_MLP and _FA4_ACTIVE and fa4_attention is not None
            and b * l >= QUACK_MIN_M and _quack_gated is not None
        ):
            # Very large M (B=8 Base): qkv via cuBLAS; MLP up-proj + SwiGLU in one quack Hopper GEMM epilogue
            # (the 18432-col pre-activation never hits HBM); linear2 split into two accumulating GEMMs (no cat).
            hs = self.hidden_size
            w1, w2 = self.linear1.weight, self.linear2.weight
            h = ((1 + scale) * self.pre_norm(x) + shift).to(w1.dtype)  # what autocast feeds linear1
            qkv = _Q.lin(h, w1[: 3 * hs])
            act = _quack_gated(h.reshape(b * l, -1), w1[3 * hs:])
            nrm = self.norm
            q, k = _fused.qk_norm_rope(
                qkv, nrm.query_norm.scale, nrm.key_norm.scale, pe[0][:, 0], pe[1][:, 0],
                0, hs, self.num_heads, 0, nrm.query_norm.eps,
            )
            v = qkv[..., 2 * hs: 3 * hs].view(b, l, self.num_heads, -1)
            attn = fa4_attention(q, k, v).reshape(b * l, hs)
            out = _Q.qaddmm(_Q.lin(act, w2[:, hs:]), attn, w2[:, :hs])
            return x + gate * out.view(b, l, hs)
        if mask is None and FUSED_QK and _FA4_ACTIVE and fa4_attention is not None:
            hs = self.hidden_size
            lin = _Q.lin((1 + scale) * self.pre_norm(x) + shift, self.linear1.weight)
            nrm = self.norm
            q, k = _fused.qk_norm_rope(
                lin, nrm.query_norm.scale, nrm.key_norm.scale, pe[0][:, 0], pe[1][:, 0],
                0, hs, self.num_heads, int(skip), nrm.query_norm.eps,
            )
            v = lin[..., 2 * hs: 3 * hs].view(b, l, self.num_heads, -1)
            if CAT_FUSED:
                cat = _fused.attn_mlp_cat(q, k, v, lin, int(skip))
                return x[:, skip:] + gate * _Q.lin(cat, self.linear2.weight)
            mlp = lin[..., 3 * hs:]
            if skip:
                mlp, x = mlp[:, skip:], x[:, skip:]
            attn = fa4_attention(q, k, v).flatten(2)
            return x + gate * _Q.lin(torch.cat((attn, self.mlp_act(mlp)), dim=2), self.linear2.weight)
        qkv, mlp = torch.split(
            self.linear1((1 + scale) * self.pre_norm(x) + shift),
            [3 * self.hidden_size, 2 * self.mlp_hidden_dim],
            dim=-1,
        )
        q, k, v = qkv.view(b, l, 3, self.num_heads, -1).unbind(2)
        q, k = self.norm(q, k)
        pe_q = pe
        if skip:
            q, mlp, x = q[:, skip:], mlp[:, skip:], x[:, skip:]
            pe_q = (pe[0][:, :, skip:], pe[1][:, :, skip:])
        attn = attention(q, k, v, pe_q, pe, mask)
        return x + gate * self.linear2(torch.cat((attn, self.mlp_act(mlp)), dim=2))

    def core_packed(self, hmod, pe, cu, max_len: int, last: bool, img_pos, cu_img, max_img: int):
        """Packed body given the modulated pre-norm input hmod (bf16 [1, T, D]); returns the linear2 output [T, D]
        (image rows only for the last block) WITHOUT the gated residual (fused into the next LayerNorm kernel)."""
        t = hmod.shape[1]
        hs = self.hidden_size
        w1, w2 = self.linear1.weight, self.linear2.weight
        nrm = self.norm
        if PACKED_QUACK and _Q.available and t >= QUACK_MIN_M:
            qkv = F.linear(hmod, w1[: 3 * hs])
            if last and PACKED_LAST_PRUNE:
                # last block: only image rows are kept, so the MLP runs on them alone (same per-row GEMM results)
                act = _Q.gated_swiglu(hmod[0][img_pos], w1[3 * hs:], True)
            else:
                act = _Q.gated_swiglu(hmod[0], w1[3 * hs:], True)
            q, k = _fused.qk_norm_rope(
                qkv, nrm.query_norm.scale, nrm.key_norm.scale, pe[0][:, 0], pe[1][:, 0],
                0, hs, self.num_heads, 0, nrm.query_norm.eps,
            )
            q, k = q[0], k[0]
            v = qkv[0, :, 2 * hs: 3 * hs].view(t, self.num_heads, -1)
            if last:
                q = q[img_pos]
                if not PACKED_LAST_PRUNE:
                    act = act[img_pos]
                attn = varlen_core(q, k, v, cu_img, cu, max_img, max_len)
            else:
                attn = varlen_core(q, k, v, cu, cu, max_len, max_len)
            if PACKED_SPLIT_LINEAR2:
                return torch.addmm(F.linear(act, w2[:, hs:]), attn, w2[:, :hs].t())
            return F.linear(torch.cat((attn, act), dim=1), w2)
        lin = F.linear(hmod, w1)
        q, k = _fused.qk_norm_rope(
            lin, nrm.query_norm.scale, nrm.key_norm.scale, pe[0][:, 0], pe[1][:, 0],
            0, hs, self.num_heads, 0, nrm.query_norm.eps,
        )
        q, k = q[0], k[0]
        v = lin[0, :, 2 * hs: 3 * hs].view(t, self.num_heads, -1)
        mlp = lin[0, :, 3 * hs:]
        if last:
            q, mlp = q[img_pos], mlp[img_pos]
            attn = varlen_core(q, k, v, cu_img, cu, max_img, max_len)
        else:
            attn = varlen_core(q, k, v, cu, cu, max_len, max_len)
        return F.linear(torch.cat((attn, self.mlp_act(mlp)), dim=1), w2)

    def forward_packed(self, x, mod, pe, tok_row, cu, max_len: int, last: bool, img_pos, img_row, pe_img, cu_img, max_img: int):
        """x: packed [1, T, D] in row-contiguous [txt_r; img_r] order; per-token modulation via tok_row."""
        shift, scale, gate = mod
        t = x.shape[1]
        sh, sc = shift[:, 0][tok_row][None], scale[:, 0][tok_row][None]
        if (
            PACKED_QUACK and PACKED_FUSED_QK and PACKED_ATTENTION in ("cudnn", "fa4")
            and _Q.available and t >= QUACK_MIN_M
        ):
            # packed large-M: qkv via cuBLAS (column subset of linear1); MLP up-proj + SwiGLU in one quack epilogue
            # with bf16-rounded gate/up (bit-identical to bf16 linear1 + SwiGLU); linear2 kept on the same cat input.
            hs = self.hidden_size
            w1 = self.linear1.weight
            h = ((1 + sc) * self.pre_norm(x) + sh).to(w1.dtype)
            qkv = F.linear(h, w1[: 3 * hs])
            act = _Q.gated_swiglu(h[0], w1[3 * hs:], True)
            nrm = self.norm
            q, k = _fused.qk_norm_rope(
                qkv, nrm.query_norm.scale, nrm.key_norm.scale, pe[0][:, 0], pe[1][:, 0],
                0, hs, self.num_heads, 0, nrm.query_norm.eps,
            )
            q, k = q[0], k[0]
            v = qkv[0, :, 2 * hs: 3 * hs].view(t, self.num_heads, -1)
            if last:
                q, act, x = q[img_pos], act[img_pos], x[0][img_pos][None]
                g = gate[:, 0][img_row][None]
                attn = varlen_core(q, k, v, cu_img, cu, max_img, max_len)
            else:
                g = gate[:, 0][tok_row][None]
                attn = varlen_core(q, k, v, cu, cu, max_len, max_len)
            if PACKED_SPLIT_LINEAR2:  # no 12288-col cat: act @ W2b^T + attn @ W2a^T (accumulation-order change only)
                w2 = self.linear2.weight
                out = torch.addmm(F.linear(act, w2[:, hs:]), attn, w2[:, :hs].t())
                return x + g * out[None]
            return x + g * self.linear2(torch.cat((attn[None], act[None]), dim=2))
        if PACKED_FUSED_QK and PACKED_ATTENTION in ("cudnn", "fa4"):
            # fused QK-RMSNorm(->bf16)+RoPE straight from linear1 (eager rounding semantics), no fp32 k round-trip
            hs = self.hidden_size
            lin = self.linear1((1 + sc) * self.pre_norm(x) + sh)
            nrm = self.norm
            q, k = _fused.qk_norm_rope(
                lin, nrm.query_norm.scale, nrm.key_norm.scale, pe[0][:, 0], pe[1][:, 0],
                0, hs, self.num_heads, 0, nrm.query_norm.eps,
            )
            q, k = q[0], k[0]
            v = lin[0, :, 2 * hs: 3 * hs].view(t, self.num_heads, -1)
            mlp = lin[..., 3 * hs:]
            if last:
                q, mlp, x = q[img_pos], mlp[0][img_pos][None], x[0][img_pos][None]
                g = gate[:, 0][img_row][None]
                attn = varlen_core(q, k, v, cu_img, cu, max_img, max_len)
            else:
                g = gate[:, 0][tok_row][None]
                attn = varlen_core(q, k, v, cu, cu, max_len, max_len)
            return x + g * self.linear2(torch.cat((attn[None], self.mlp_act(mlp)), dim=2))
        qkv, mlp = torch.split(
            self.linear1((1 + sc) * self.pre_norm(x) + sh),
            [3 * self.hidden_size, 2 * self.mlp_hidden_dim],
            dim=-1,
        )
        q, k, v = qkv.view(t, 3, self.num_heads, -1).unbind(1)
        q, k = self.norm(q, k)
        if last:
            q, mlp, x = q[img_pos], mlp[0][img_pos][None], x[0][img_pos][None]
            g = gate[:, 0][img_row][None]
            attn = attention_varlen(q, k, v, pe_img, pe, cu_img, cu, max_img, max_len)
        else:
            g = gate[:, 0][tok_row][None]
            attn = attention_varlen(q, k, v, pe, pe, cu, cu, max_len, max_len)
        return x + g * self.linear2(torch.cat((attn[None], self.mlp_act(mlp)), dim=2))


class LastLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=False)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=False))

    def forward(self, x: torch.Tensor, vec: torch.Tensor):
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=-1)
        hidden = (1 + scale[:, None, :]) * self.norm_final(x) + shift[:, None, :]
        return hidden, self.linear(hidden)

    def forward_packed(self, x: torch.Tensor, vec: torch.Tensor, img_row: torch.Tensor):
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=-1)
        hidden = (1 + scale[img_row][None]) * self.norm_final(x) + shift[img_row][None]
        return hidden, self.linear(hidden)


class PreparedLayout:
    __slots__ = ("layout", "pe", "mask", "embed", "decode", "text_len", "grid", "added", "active", "static")

    def __init__(self, layout, pe, mask, embed, decode, text_len: int, grid: int, active: dict):
        self.layout, self.pe, self.mask, self.embed, self.decode = layout, pe, mask, embed, decode
        self.text_len, self.grid, self.added, self.active = text_len, grid, {}, active
        self.static = None


class _StaticLayoutInfo:
    """Minimal stand-in for Layout on statically prepared (exact, unpadded) layouts."""

    __slots__ = ("batch", "length")
    padded = False

    def __init__(self, batch: int, length: int):
        self.batch, self.length = batch, length


# Offsets of each pyramid level inside the per-image embed table [cells | P2 | P4 | P8].
def _level_offsets(grid: int) -> dict:
    off, o = {}, 0
    for s in (1, 2, 4, 8):
        off[s] = o
        o += (grid // s) ** 2
    off["total"] = o
    return off


def static_caps(n: int, grid: int) -> dict:
    """Provable per-row upper bounds on the number of scale-s tokens in an exact n-token quadtree layout.

    A scale-s leaf removes (s*s - 1) tokens relative to the dense grid, so n_s <= (G*G - n) // (s*s - 1).
    """
    dense = grid * grid
    caps = {1: min(n, dense)}
    for s in (2, 4, 8):
        caps[s] = max(0, min(dense // (s * s), n, (dense - n) // (s * s - 1)))
    return caps


class BudgetPixFlux2(nn.Module):
    def __init__(self, cfg: TrunkConfig = TrunkConfig(), bp: BPConfig = BPConfig()):
        super().__init__()
        self.cfg, self.bp = cfg, bp
        self.in_channels, self.hidden_size, self.num_heads = cfg.in_channels, cfg.hidden_size, cfg.num_heads
        self.img_in = nn.Linear(cfg.in_channels, cfg.hidden_size, bias=False)
        self.time_in = MLPEmbedder(256, cfg.hidden_size)
        self.txt_in = nn.Linear(cfg.context_in_dim, cfg.hidden_size, bias=False)
        self.double_blocks = nn.ModuleList(
            [DoubleStreamBlock(cfg.hidden_size, cfg.num_heads, cfg.mlp_ratio) for _ in range(cfg.depth)]
        )
        self.single_blocks = nn.ModuleList(
            [SingleStreamBlock(cfg.hidden_size, cfg.num_heads, cfg.mlp_ratio) for _ in range(cfg.depth_single_blocks)]
        )
        self.double_stream_modulation_img = Modulation(cfg.hidden_size, double=True)
        self.double_stream_modulation_txt = Modulation(cfg.hidden_size, double=True)
        self.single_stream_modulation = Modulation(cfg.hidden_size, double=False)
        self.final_layer = LastLayer(cfg.hidden_size, cfg.in_channels)

        # Added BudgetPix s8 modules
        dim = cfg.hidden_size
        self.scale_emb = nn.Parameter(torch.zeros(4, dim))
        self.mixers = nn.ModuleDict({str(s): CascadeMixer2D(dim, bp.mix_bottleneck) for s in COARSE})
        self.ipe_2d = MipNeRFIPE2DV3(dim, grid=bp.grid)
        self.refiners = nn.ModuleDict(
            {
                str(s): CascadeRefineStage2D(
                    cfg.in_channels,
                    dim,
                    bp.refine_width,
                    bp.refine_depth,
                    bp.refine_heads,
                    bp.refine_mlp_hidden,
                )
                for s in COARSE
            }
        )
        self._pe_cache: dict = {}

    def text_pe(self, length: int, device):
        key = ("txt", length, str(device))
        if key not in self._pe_cache:
            pos = torch.zeros(1, length, 4, dtype=torch.float64, device=device)
            pos[0, :, 3] = torch.arange(length, dtype=torch.float64, device=device)
            self._pe_cache[key] = rope_tables(pos, self.cfg.axes_dim, self.cfg.theta)
        return self._pe_cache[key]

    def grid_pe(self, gh: int, gw: int, device):
        key = ("img", gh, gw, str(device))
        if key not in self._pe_cache:
            pos = torch.zeros(1, gh, gw, 4, dtype=torch.float64, device=device)
            pos[0, :, :, 1] = torch.arange(gh, dtype=torch.float64, device=device)[:, None]
            pos[0, :, :, 2] = torch.arange(gw, dtype=torch.float64, device=device)[None, :]
            self._pe_cache[key] = rope_tables(pos.flatten(1, 2), self.cfg.axes_dim, self.cfg.theta)
        return self._pe_cache[key]

    @staticmethod
    def join_pe(pe_txt, pe_img):
        b = max(pe_txt[0].shape[0], pe_img[0].shape[0])
        return tuple(
            torch.cat((t.expand(b, -1, -1), i.expand(b, -1, -1)), dim=1)[:, None] for t, i in zip(pe_txt, pe_img)
        )

    def image_pe(self, cy: torch.Tensor, cx: torch.Tensor, var: torch.Tensor | None = None):
        pos = torch.zeros(*cy.shape, 4, dtype=torch.float64, device=cy.device)
        pos[..., 1], pos[..., 2] = cy, cx
        v = None
        if var is not None:
            v = torch.zeros_like(pos)
            v[..., 1] = v[..., 2] = var
        return rope_tables(pos, self.cfg.axes_dim, self.cfg.theta, v)

    def layout_pe(self, layout: Layout):
        cy, cx = layout.centers()
        var = layout.box_var() if self.bp.rope_box_damping and not layout.is_dense else None
        return self.image_pe(cy, cx, var)

    def time_vec(self, sigma: torch.Tensor) -> torch.Tensor:
        emb = timestep_embedding(sigma)
        if not torch.is_autocast_enabled():
            emb = emb.to(self.time_in.in_layer.weight.dtype)
        return self.time_in(emb)

    def project_text(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.txt_in(ctx)

    def pool(self, sub: torch.Tensor, s: int) -> torch.Tensor:
        m, g, d = sub.shape[0], s, sub.shape[-1]
        for k in COARSE:
            if k > s:
                break
            blocks = sub.reshape(m, g // 2, 2, g // 2, 2, d).permute(0, 1, 3, 2, 4, 5).reshape(-1, 2, 2, d)
            g //= 2
            sub = self.mixers[str(k)](blocks).view(m, g, g, d)
        return sub.view(m, d)

    def prepare(self, layout: Layout, active: dict, text_len: int, repeat: int = 1) -> PreparedLayout:
        lay = layout.repeat(repeat)
        b, n, g = lay.batch, lay.length, lay.cell_scale.shape[1]
        device = lay.scale.device
        pe = self.join_pe(self.text_pe(text_len, device), self.layout_pe(lay))
        cy, cx = lay.centers()
        embed, decode = {}, {}
        for s, (bi, ti, gy, gx) in lay.groups.items():
            tok = bi * n + ti
            if s == 1:
                cell = bi * (g * g) + gy * g + gx
            else:
                o = torch.arange(s, device=device)
                cell = bi[:, None, None] * (g * g) + (gy[:, None] + o)[:, :, None] * g + (gx[:, None] + o)[:, None, :]
            embed[s] = (tok, cell, cy[bi, ti], cx[bi, ti])
            decode[s] = (tok, cell, bi)
        p = PreparedLayout(lay, pe, lay.valid if lay.padded else None, embed, decode, text_len, g, active)
        if not lay.padded:
            p.static = self.static_tables(layout, lay)
        elif PACKED_VARLEN and fa4_varlen is not None:
            p.static = self.packed_tables(layout, lay, pe, text_len)
        return p

    # ------------------------------------------------------------------ layout-independent position tables
    def _ipe_table_compute(self, device, g: int | None = None) -> torch.Tensor:
        """[1 + (g/2)^2 + (g/4)^2 + (g/8)^2, D] bf16 IPE of every candidate coarse token (zero row for s=1)."""
        g = g or self.bp.grid
        parts = [torch.zeros(1, self.hidden_size, dtype=torch.bfloat16, device=device)]
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
            for s in (2, 4, 8):
                gs = g // s
                c = torch.arange(gs * gs, device=device)
                hs = 0.5 * torch.full((), s - 1, dtype=torch.long, device=device).double()
                pcy = ((c // gs) * s).double() + hs
                pcx = ((c % gs) * s).double() + hs
                parts.append(self.ipe_2d(pcy, pcx, s).to(torch.bfloat16))
        return torch.cat(parts, dim=0)

    def _ipe_pos_table(self, device) -> torch.Tensor:
        cache = self.__dict__.setdefault("_pos_cache", {})
        key = ("ipe", str(device))
        if key not in cache:
            cache[key] = self._ipe_table_compute(device)
        return cache[key]

    @torch.no_grad()
    def refresh_weight_tables(self) -> None:
        """Recompute weight-dependent cached tables IN PLACE (captured graphs keep their addresses)."""
        cache = self.__dict__.get("_pos_cache", {})
        for key, val in cache.items():
            if key[0] == "ipe":
                with torch.inference_mode():
                    val.copy_(self._ipe_table_compute(val.device))

    def _rope_table(self, device):
        """(cos, sin) [sum_s (g/s)^2, D/2] fp32 RoPE of every (scale, cell) in pyramid order [s=1|2|4|8]: the exact
        per-token formula of static_prepare (centers, box-variance damping), evaluated once (weight-independent)."""
        cache = self.__dict__.setdefault("_pos_cache", {})
        key = ("rope", str(device))
        if key not in cache:
            g = self.bp.grid
            sc, gy, gx = [], [], []
            for s in (1, 2, 4, 8):
                gs = g // s
                c = torch.arange(gs * gs, device=device)
                sc.append(torch.full_like(c, s))
                gy.append((c // gs) * s)
                gx.append((c % gs) * s)
            sc, gy, gx = torch.cat(sc), torch.cat(gy), torch.cat(gx)
            half = 0.5 * (sc.clamp(min=1) - 1).double()
            sv = sc.clamp(min=1).double()
            cache[key] = self.image_pe(gy.double() + half, gx.double() + half, (sv * sv - 1.0) / 12.0)
        return cache[key]

    @torch.no_grad()
    def static_prepare(self, active: dict, text_len: int, repeat: int, n: int) -> "PreparedLayout":
        """Sync-free, static-shape equivalent of prepare(pack(active)) for exact layouts (every row has n tokens).

        Token order reproduces pack(): per row, scales in (1, 2, 4, 8) order, row-major within a scale, i.e.
        token = (#tokens of smaller scales in the row) + exclusive-cumsum rank. All tables (RoPE, embed gather,
        IPE, padded decode lists) are bitwise identical to prepare()/static_tables(); the IPE MLP is evaluated on
        every candidate position (row results are independent of the GEMM M) and gathered per token.
        Graph-capturable: no host syncs, all shapes depend only on (B, n, repeat)."""
        if STATIC_PREPARE_COMPILED and active[1].is_cuda:
            dev = active[1].device
            # weight/layout-independent caches populated eagerly (never traced); the IPE table is refreshed in place
            self._ipe_pos_table(dev)
            self._rope_table(dev)
            self.text_pe(text_len, dev)
            fn = self.__dict__.get("_sp_fn")
            if fn is None:
                fn = self.__dict__["_sp_fn"] = torch.compile(self._static_prepare_body, dynamic=False)
            pe, static = fn(active, text_len, repeat, n)
        else:
            pe, static = self._static_prepare_body(active, text_len, repeat, n)
        rows = active[1].shape[0] * repeat
        p = PreparedLayout(_StaticLayoutInfo(rows, n), pe, None, None, None, text_len, active[1].shape[1], active)
        p.static = static
        return p

    def _static_prepare_body(self, active: dict, text_len: int, repeat: int, n: int):
        a1 = active[1]
        device = a1.device
        bsz, g = a1.shape[0], a1.shape[1]
        dense = g * g
        rows = bsz * repeat
        dim = self.hidden_size
        lng = torch.long
        brow = torch.arange(bsz, device=device)[:, None]
        scale_t = torch.zeros(bsz * n + 1, dtype=lng, device=device)
        gy_t = torch.zeros_like(scale_t)
        gx_t = torch.zeros_like(scale_t)
        off = torch.zeros(bsz, dtype=lng, device=device)
        tokpos = {}
        for s in SCALES_ALL:
            gs = g // s
            m = active[s].reshape(bsz, gs * gs)
            t = off[:, None] + torch.cumsum(m.long(), 1) - 1
            dest = torch.where(m, brow * n + t, bsz * n).reshape(-1)
            cell = torch.arange(gs * gs, device=device)
            scale_t.scatter_(0, dest, torch.full_like(dest, s))
            gy_t.scatter_(0, dest, ((cell // gs) * s).expand(bsz, -1).reshape(-1))
            gx_t.scatter_(0, dest, ((cell % gs) * s).expand(bsz, -1).reshape(-1))
            tokpos[s] = (m, t)
            off = off + m.sum(1)
        scale_t, gy_t, gx_t = (x[:-1].view(bsz, n) for x in (scale_t, gy_t, gx_t))
        # ---- embed gather index into the per-image pyramid table
        off_l = _level_offsets(g)
        s_t = scale_t.clamp(min=1)
        local = (gy_t // s_t) * (g // s_t) + gx_t // s_t
        lvl = torch.zeros_like(s_t)
        ipe_off = torch.zeros_like(s_t)
        base = 1
        for s in (2, 4, 8):
            lvl = torch.where(s_t == s, torch.full_like(s_t, off_l[s]), lvl)
            ipe_off = torch.where(s_t == s, torch.full_like(s_t, base), ipe_off)
            base += (g // s) ** 2
        embed_idx = (brow * off_l["total"] + lvl + local).reshape(-1)
        # ---- RoPE tables: per-(scale, cell) table (same fp64 elementwise math as Layout.centers()/box_var()
        # + image_pe(), so identical values), gathered per token with the pyramid index lvl + local
        if self.bp.rope_box_damping and g == self.bp.grid:
            cos_tab, sin_tab = self._rope_table(device)
            cos_i, sin_i = cos_tab[lvl + local], sin_tab[lvl + local]
        else:
            half = 0.5 * (scale_t.clamp(min=1) - 1).double()
            cy, cx = gy_t.double() + half, gx_t.double() + half
            sv = scale_t.clamp(min=1).double()
            var = (sv * sv - 1.0) / 12.0 if self.bp.rope_box_damping else None
            cos_i, sin_i = self.image_pe(cy, cx, var)
        pe = self.join_pe(self.text_pe(text_len, device), (cos_i.repeat(repeat, 1, 1), sin_i.repeat(repeat, 1, 1)))
        # ---- IPE: cached per-position table [zero | s=2 | s=4 | s=8], gathered per token (zero row for s=1)
        if self.bp.use_ipe_2d:
            table = self._ipe_pos_table(device) if g == self.bp.grid else self._ipe_table_compute(device, g)
            ipe = table[torch.where(s_t == 1, torch.zeros_like(local), ipe_off + local).reshape(-1)]
        else:
            ipe = torch.zeros(bsz * n, dim, dtype=torch.bfloat16, device=device)
        # ---- decode: padded per-scale lists over the repeated rows, in (row, i, j) order like lay.groups
        trash = rows * dense
        caps = static_caps(n, g)
        rrow = torch.arange(rows, device=device)[:, None]
        dec = {}
        for s in SCALES_ALL:
            cap = caps[s] * rows
            if cap == 0:
                continue
            gs = g // s
            m, t = tokpos[s]
            m_r, t_r = m.repeat(repeat, 1), t.repeat(repeat, 1)
            flat = m_r.reshape(-1)
            dest = torch.where(flat, torch.cumsum(flat.long(), 0) - 1, cap)
            cell = torch.arange(gs * gs, device=device)
            cbase = rrow * dense + ((cell // gs) * s)[None, :] * g + ((cell % gs) * s)[None, :]
            o = torch.arange(s, device=device)
            cblk = (cbase[:, :, None, None] + o[:, None] * g + o[None, :]).reshape(-1, s, s)
            tok_v = (rrow * n + t_r).reshape(-1)
            bi_v = rrow.expand(rows, gs * gs).reshape(-1)
            tok = torch.zeros(cap + 1, dtype=lng, device=device).scatter_(0, dest, tok_v)[:cap]
            bi = torch.zeros(cap + 1, dtype=lng, device=device).scatter_(0, dest, bi_v)[:cap]
            cell_g = torch.zeros(cap + 1, s, s, dtype=lng, device=device)
            cell_g[dest] = cblk
            cell_s = torch.full((cap + 1, s, s), trash, dtype=lng, device=device)
            cell_s[dest] = cblk
            dec[s] = (tok, cell_g[:cap], cell_s[:cap], bi)
        static = {"embed_idx": embed_idx, "ipe": ipe, "dec": dec, "n": n, "rows": rows, "bsz": bsz}
        return pe, static

    def _embed_index(self, base_lay: Layout) -> torch.Tensor:
        """[B, Lmax] gather index of every (row, token) into the per-image pyramid table."""
        device = base_lay.scale.device
        g = base_lay.cell_scale.shape[1]
        off = _level_offsets(g)
        s_t = base_lay.scale.clamp(min=1)
        local = (base_lay.gy // s_t) * (g // s_t) + base_lay.gx // s_t
        lvl = torch.zeros_like(s_t)
        for s in (2, 4, 8):
            lvl = torch.where(s_t == s, torch.full_like(s_t, off[s]), lvl)
        return torch.arange(base_lay.batch, device=device)[:, None] * off["total"] + lvl + local

    def _ipe_table(self, base_lay: Layout) -> torch.Tensor:
        """[B, Lmax, D] bf16 per-token IPE (zero for s=1 / padding), same per-group math as embed_prepared."""
        device = base_lay.scale.device
        ipe = torch.zeros(base_lay.batch, base_lay.length, self.hidden_size, dtype=torch.bfloat16, device=device)
        if self.bp.use_ipe_2d:
            cy, cx = base_lay.centers()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for s, (bi, ti, _, _) in base_lay.groups.items():
                    if s == 1:
                        continue
                    ipe[bi, ti] = self.ipe_2d(cy[bi, ti], cx[bi, ti], s).to(torch.bfloat16)
        return ipe

    @torch.no_grad()
    def packed_tables(self, base_lay: Layout, lay: Layout, pe, text_len: int) -> dict:
        """1D packed varlen tables for padded (pooled) layouts: rows are packed contiguously as
        [txt_r (lt); img_r (n_r)], so every GEMM runs on exactly T = R*lt + sum(n_r) tokens.
        All sizes depend only on (R, lt, sum n_r), which pooled allocation conserves."""
        device = lay.scale.device
        rows, lmax, g = lay.batch, lay.length, lay.cell_scale.shape[1]
        lt = int(text_len)
        n = lay.n.long()
        valid_img = lay.valid
        valid_full = torch.cat((torch.ones(rows, lt, dtype=torch.bool, device=device), valid_img), dim=1)
        r_full = torch.arange(rows, device=device)[:, None].expand(rows, lt + lmax)
        p_full = torch.arange(lt + lmax, device=device)[None, :].expand(rows, lt + lmax)
        img_off = torch.cumsum(n, 0) - n
        ti = int(n.sum())
        src_full = torch.where(p_full < lt, r_full * lt + p_full, rows * lt + img_off[:, None] + (p_full - lt))
        join_idx = src_full[valid_full]
        packed_pos = (torch.cumsum(valid_full.reshape(-1).long(), 0) - 1).view(rows, lt + lmax)
        txt_pos = packed_pos[:, :lt].reshape(-1)
        img_pos = packed_pos[:, lt:][valid_img]
        img_row = r_full[:, lt:][valid_img]
        tok_row = r_full[valid_full]
        zero = torch.zeros(1, dtype=torch.int32, device=device)
        cu = torch.cat((zero, torch.cumsum(n + lt, 0).to(torch.int32)))
        cu_img = torch.cat((zero, torch.cumsum(n, 0).to(torch.int32)))
        pe_p = tuple(x[:, 0][valid_full][None, None] for x in pe)
        pe_i = tuple(x[:, :, img_pos] for x in pe_p)
        # ---- embed tables over the un-repeated rows (CFG halves share z and layout)
        bsz = base_lay.batch
        embed_idx = self._embed_index(base_lay)[base_lay.valid]
        ipe = self._ipe_table(base_lay)[base_lay.valid]
        # ---- decode tables: token index = position in the packed image stream; caps over totals
        trash = rows * g * g
        dense = g * g
        dec = {}
        for s in SCALES_ALL:
            if s == 1:
                cap = ti
            else:
                cap = max(0, min(rows * dense // (s * s), ti, (rows * dense - ti) // (s * s - 1)))
            if cap == 0:
                continue
            if s in lay.groups:
                bi, tk, gy, gx = lay.groups[s]
                tok = img_off[bi] + tk
                o = torch.arange(s, device=device)
                cell = bi[:, None, None] * dense + (gy[:, None] + o)[:, :, None] * g + (gx[:, None] + o)[:, None, :]
            else:
                bi = tok = torch.zeros(0, dtype=torch.long, device=device)
                cell = torch.zeros(0, s, s, dtype=torch.long, device=device)
            m = tok.shape[0]
            if m > cap:
                raise RuntimeError(f"packed cap violated: scale {s} has {m} > {cap} tokens")
            pad = cap - m
            zl = torch.zeros(pad, dtype=torch.long, device=device)
            dec[s] = (
                torch.cat((tok, zl)),
                torch.cat((cell, torch.zeros(pad, s, s, dtype=torch.long, device=device))),
                torch.cat((cell, torch.full((pad, s, s), trash, dtype=torch.long, device=device))),
                torch.cat((bi, zl)),
            )
        n_host = n.tolist()
        seg_full, seg_img, a, b = [], [], 0, 0
        for nr in n_host:
            seg_full.append((a, a + lt + nr))
            seg_img.append((b, b + nr))
            a, b = a + lt + nr, b + nr
        return {
            "mode": "packed",
            "_host_segments": {"full": tuple(seg_full), "img": tuple(seg_img)},
            "n": ("packed", rows, ti, lt),
            "rows": rows,
            "bsz": bsz,
            "embed_idx": embed_idx,
            "ipe": ipe,
            "dec": dec,
            "join_idx": join_idx,
            "txt_pos": txt_pos,
            "img_pos": img_pos,
            "img_row": img_row,
            "tok_row": tok_row,
            "cu": cu,
            "cu_img": cu_img,
            "pe": pe_p,
            "pe_img": pe_i,
            "max_len": lt + dense,
            "max_img": dense,
        }

    @torch.no_grad()
    def static_tables(self, base_lay: Layout, lay: Layout) -> dict:
        """Static-shape tables (fixed sizes given rows and n) for the graph-friendly forward.

        Embed tables use the un-repeated layout (CFG halves share z and layout); decode tables use the
        repeated layout (rows = repeat * B). Coarse decode token sets are padded to provable caps with
        dummy entries that scatter into a trash row.
        """
        device = lay.scale.device
        bsz, n, g = base_lay.batch, base_lay.length, lay.cell_scale.shape[1]
        dim = self.hidden_size
        off = _level_offsets(g)
        # ---- embed: one gather index per token into [cells | P2+emb | P4+emb | P8+emb]
        s_t = base_lay.scale.clamp(min=1)
        side = g // s_t
        local = (base_lay.gy // s_t) * side + base_lay.gx // s_t
        lvl = torch.zeros_like(s_t)
        for s in (2, 4, 8):
            lvl = torch.where(s_t == s, torch.full_like(s_t, off[s]), lvl)
        embed_idx = (torch.arange(bsz, device=device)[:, None] * off["total"] + lvl + local).reshape(-1)
        ipe = torch.zeros(bsz, n, dim, dtype=torch.bfloat16, device=device)
        if self.bp.use_ipe_2d:
            cy, cx = base_lay.centers()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for s, (bi, ti, _, _) in base_lay.groups.items():
                    if s == 1:
                        continue
                    ipe[bi, ti] = self.ipe_2d(cy[bi, ti], cx[bi, ti], s).to(torch.bfloat16)
        # ---- decode: padded per-scale token / cell index tables over the repeated layout
        rows, nl = lay.batch, lay.length
        trash = rows * g * g
        caps = static_caps(n, g)
        dec = {}
        for s in SCALES_ALL:
            cap = caps[s] * rows
            if cap == 0:
                continue
            if s in lay.groups:
                bi, ti, gy, gx = lay.groups[s]
                tok = bi * nl + ti
                o = torch.arange(s, device=device)
                cell = bi[:, None, None] * (g * g) + (gy[:, None] + o)[:, :, None] * g + (gx[:, None] + o)[:, None, :]
            else:
                bi = tok = torch.zeros(0, dtype=torch.long, device=device)
                cell = torch.zeros(0, s, s, dtype=torch.long, device=device)
            m = tok.shape[0]
            if m > cap:
                raise RuntimeError(f"static cap violated: scale {s} has {m} > {cap} tokens")
            pad = cap - m
            zl = torch.zeros(pad, dtype=torch.long, device=device)
            dec[s] = (
                torch.cat((tok, zl)),
                torch.cat((cell, torch.zeros(pad, s, s, dtype=torch.long, device=device))),
                torch.cat((cell, torch.full((pad, s, s), trash, dtype=torch.long, device=device))),
                torch.cat((bi, zl)),
            )
        return {"embed_idx": embed_idx, "ipe": ipe.view(bsz * n, dim), "dec": dec, "n": n, "rows": rows, "bsz": bsz}

    # ------------------------------------------------------------------ static-shape (graph-friendly) path
    def embed_static(self, cells: torch.Tensor, embed_idx: torch.Tensor, ipe: torch.Tensor, n: int) -> torch.Tensor:
        """cells: [B, G*G, D]. Full-grid mixer pyramid (identical math to the per-token cascade since coarse
        leaves are aligned), then one gather per token plus the per-token IPE."""
        b, _, d = cells.shape
        g = self.bp.grid
        cur = cells.view(b, g, g, d)
        parts = [cells]
        for k in COARSE:
            blocks = cur.reshape(b, g // 2, 2, g // 2, 2, d).permute(0, 1, 3, 2, 4, 5).reshape(-1, 2, 2, d)
            g //= 2
            cur = self.mixers[str(k)](blocks).view(b, g, g, d)
            parts.append((cur + self.scale_emb[SCALE_INDEX[k]].to(cells.dtype)).view(b, g * g, d))
        table = torch.cat(parts, dim=1).view(-1, d)
        x = table[embed_idx] + ipe
        return x if n is None else x.view(b, n, d)

    def run_blocks_packed(self, img, txt, vec, P) -> torch.Tensor:
        mod_img = self.double_stream_modulation_img(vec)
        mod_txt = self.double_stream_modulation_txt(vec)
        mod_single = self.single_stream_modulation(vec)
        pe, cu, max_len = P["pe"], P["cu"], P["max_len"]
        if PACKED_DOUBLE_FUSED and PACKED_ATTENTION in ("cudnn", "fa4"):
            pi = pt = None
            for block in self.double_blocks:
                img, txt, pi, pt = DoubleStreamBlock.forward_packed_fused(
                    block, img, txt, pi, pt, mod_img, mod_txt, pe, P["img_row"], P["join_idx"], P["txt_pos"],
                    P["img_pos"], cu, max_len,
                )
            i_g2, t_g2 = mod_img[1][2], mod_txt[1][2]
            if PACKED_JOIN_FUSED:
                # residuals of both streams written straight to their packed positions (no fp32 eager ops, no cat/gather)
                x = _fused.packed_join_residual(
                    img, i_g2, P["img_row"], pi, P["img_pos"], txt, t_g2, pt, P["txt_pos"], P["join_idx"].shape[0]
                )[None]
            else:
                n_img = img.shape[1]
                ar = torch.arange(n_img, device=img.device)
                img = _fused.gather_residual(img[0], ar, i_g2, P["img_row"], pi[0])[None]
                txt = _packed_final_residual(txt, t_g2, pt)
                x = None
        else:
            x = None
            for block in self.double_blocks:
                img, txt = block.forward_packed(
                    img, txt, mod_img, mod_txt, pe, P["img_row"], P["join_idx"], P["txt_pos"], P["img_pos"], cu, max_len
                )
        if x is None:
            x = torch.cat((txt.flatten(0, 1), img[0]), dim=0)[P["join_idx"]][None]
        last = len(self.single_blocks) - 1
        if PACKED_RES_LN and PACKED_FUSED_QK and PACKED_ATTENTION in ("cudnn", "fa4"):
            # single-pass residual+LayerNorm+modulation boundaries (per-token modulation rows via tok_row)
            shift, scale, gate = mod_single
            eps = float(self.single_blocks[0].pre_norm.eps)
            tok_row = P["tok_row"]
            out = None
            for i, block in enumerate(self.single_blocks):
                if out is None:
                    hmod = _fused.ln_mod_rows(x, scale, shift, tok_row, eps)
                else:
                    x, hmod = _fused.res_ln_mod_rows(x, out[None], gate, scale, shift, tok_row, eps)
                out = SingleStreamBlock.core_packed(
                    block, hmod, pe, cu, max_len, i == last, P["img_pos"], P["cu_img"], P["max_img"]
                )
            if PACKED_FAST_RESIDUAL:
                return _fused.gather_residual(x[0], P["img_pos"], gate, P["img_row"], out)[None]
            return _packed_final_residual(x[0][P["img_pos"]], gate[:, 0][P["img_row"]], out)[None]
        for i, block in enumerate(self.single_blocks):
            x = block.forward_packed(
                x, mod_single, pe, P["tok_row"], cu, max_len, i == last,
                P["img_pos"], P["img_row"], P["pe_img"], P["cu_img"], P["max_img"],
            )
        return x

    def forward_packed_step(self, z, t, txt, P, guided: bool, cfg: float) -> torch.Tensor:
        if guided:
            t = torch.cat([t, t], dim=0)
        sigma = 1.0 - t.float()
        vec = self.time_vec(sigma)
        cells = self.img_in(z.flatten(1, 2))
        if PACKED_COMPILED_EMBED:
            fn = self.__dict__.get("_embed_fn")
            if fn is None:
                fn = self.__dict__["_embed_fn"] = torch.compile(self.embed_static, dynamic=None)
            x = fn(cells, P["embed_idx"], P["ipe"], None)
        else:
            x = self.embed_static(cells, P["embed_idx"], P["ipe"], None)
        if guided:
            x = torch.cat([x, x], dim=0)
        img = self.run_blocks_packed(x[None], txt, vec, P)
        hidden, base = self.final_layer.forward_packed(img, vec, P["img_row"])
        z2 = torch.cat([z, z], dim=0) if guided else z
        v2 = -self.decode_static(hidden, base, z2, sigma, P["dec"], compiled=PACKED_COMPILED_DECODE)
        if guided:
            v_c, v_u = v2.chunk(2, dim=0)
            return v_u + cfg * (v_c - v_u)
        return v2

    def _refine_chain(self, s: int):
        """torch.compile'd FP32 refiner cascade for scale-s tokens (+ Wiener HF skip): one graph per scale,
        dynamic in the (padded) token count. Same ops as the eager loop, fused elementwise in FP32."""
        fns = self.__dict__.setdefault("_refine_fns", {})
        if s not in fns:
            refiners, hf = self.refiners, self.bp.use_hf_skip

            def chain(bas, hid, zf, w_all, tok, cell_g, bi):
                lat, cond, feat = bas[tok].float()[:, None, None, :], hid[tok].float(), None
                for k in reversed(COARSE):
                    if k <= s:
                        lat, feat = refine_stage_fast(refiners[str(k)], lat, feat, cond)
                if hf:
                    z_sub = zf[cell_g]
                    lat = lat + w_all[bi][:, None, None, None] * (z_sub - z_sub.mean(dim=(1, 2), keepdim=True))
                return lat

            fns[s] = torch.compile(chain, dynamic=True)
        return fns[s]

    def decode_static(
        self, hidden: torch.Tensor, base: torch.Tensor, z: torch.Tensor, sigma: torch.Tensor, dec: dict, compiled: bool = False
    ) -> torch.Tensor:
        b, g, _, c = z.shape
        out = torch.zeros(b * g * g + 1, c, dtype=torch.float32, device=z.device)
        hid, bas = hidden.flatten(0, 1), base.flatten(0, 1)
        zf = z.float().flatten(0, 2)
        w_all = hf_skip_gain(sigma.float(), self.bp.hf_rho) if self.bp.use_hf_skip else None
        if compiled and PARALLEL_DECODE and z.is_cuda:
            return self._decode_parallel(out, hid, bas, zf, w_all, dec).view(b, g, g, c)
        for s, (tok, cell_g, cell_s, bi) in dec.items():
            if s == 1:
                out[cell_s.view(-1)] = bas[tok].float()
                continue
            if compiled:
                with torch.autocast(device_type=z.device.type, enabled=False):
                    out[cell_s] = self._refine_chain(s)(bas, hid, zf, w_all, tok, cell_g, bi)
                continue
            with torch.autocast(device_type=z.device.type, enabled=False):
                lat, cond, feat = bas[tok].float()[:, None, None, :], hid[tok].float(), None
                for k in reversed(COARSE):
                    if k <= s:
                        lat, feat = self.refiners[str(k)](lat, feat, cond)
                if w_all is not None:
                    z_sub = zf[cell_g]
                    lat = lat + w_all[bi][:, None, None, None] * (z_sub - z_sub.mean(dim=(1, 2), keepdim=True))
                out[cell_s] = lat
        return out[:-1].view(b, g, g, c)

    def _decode_parallel(self, out, hid, bas, zf, w_all, dec) -> torch.Tensor:
        """Compiled refiner chains for s = 8, 4, 2 forked onto side streams (independent work writing disjoint
        cells; dummy pad entries all land in the discarded trash row). Same kernels as the serial loop, so the
        result is bit-identical; the latency-bound small kernels of the three chains overlap."""
        cur = torch.cuda.current_stream()
        streams = self.__dict__.get("_dec_streams")
        if streams is None or streams[0].device != out.device:
            streams = self.__dict__["_dec_streams"] = [torch.cuda.Stream(out.device) for _ in range(3)]
        items = sorted(((s, v) for s, v in dec.items() if s != 1), key=lambda kv: -kv[0])
        used = []
        for st, (s, (tok, cell_g, cell_s, bi)) in zip(streams, items):
            st.wait_stream(cur)
            with torch.cuda.stream(st), torch.autocast(device_type="cuda", enabled=False):
                out[cell_s] = self._refine_chain(s)(bas, hid, zf, w_all, tok, cell_g, bi)
            used.append(st)
        if 1 in dec:
            tok, _, cell_s, _ = dec[1]
            out[cell_s.view(-1)] = bas[tok].float()
        for st in used:
            cur.wait_stream(st)
        return out[:-1]

    def _trunk_plain(self, x, txt, sigma, pe, embed=None, guided: bool = False):
        """[embed pyramid +] time_vec + modulations + all blocks (uncompiled class forwards) + final layer, for one
        whole-graph compile. embed=(cells, embed_idx, ipe, n) runs the static pyramid embed inside the graph."""
        if embed is not None:
            cells, embed_idx, ipe, n = embed
            x = self.embed_static(cells, embed_idx, ipe, n)
            if guided:
                x = torch.cat([x, x], dim=0)
        vec = self.time_vec(sigma)
        mod_img = self.double_stream_modulation_img(vec)
        mod_txt = self.double_stream_modulation_txt(vec)
        mod_single = self.single_stream_modulation(vec)
        img = x
        lt = txt.shape[1]
        single_ok = RES_LN_FUSED and FUSED_QK and CAT_FUSED and _FA4_ACTIVE and fa4_attention is not None
        pre_h = pre_hmod = None
        if RES_LN_GROUPED and RES_LN_DOUBLE and single_ok and self.double_blocks[0]._grouped_ok(img, txt, None):
            # rows == 1 small sequences: joint [txt; img] residual stream through all double blocks
            X = torch.cat((txt, img), dim=1)
            pend = None
            for block in self.double_blocks:
                X, pend = DoubleStreamBlock.forward_grouped_fused(block, X, pend, mod_img, mod_txt, pe, lt)
            i_g2, t_g2 = mod_img[1][2], mod_txt[1][2]
            s_sh, s_sc, _ = mod_single
            eps0 = float(self.single_blocks[0].pre_norm.eps)
            pre_h, pre_hmod = _fused.res_ln_mod_split(X, pend, t_g2, i_g2, s_sc, s_sc, s_sh, s_sh, lt, eps0)
        elif RES_LN_DOUBLE and FUSED_QK and _FA4_ACTIVE and fa4_attention is not None:
            pi = pt = None
            i_g2, t_g2 = mod_img[1][2], mod_txt[1][2]
            for i, block in enumerate(self.double_blocks):
                dup = CFG_DEDUP and guided and i == 0 and img.shape[0] % 2 == 0
                if block._grouped_ok(img, txt, None):
                    if pi is not None:
                        img, txt, pi, pt = img + i_g2 * pi, txt + t_g2 * pt, None, None
                    img, txt = DoubleStreamBlock.forward(block, img, txt, mod_img, mod_txt, pe, None, dup)
                else:
                    img, txt, pi, pt = DoubleStreamBlock.forward_fused(
                        block, img, txt, pi, pt, mod_img, mod_txt, pe, dup
                    )
            if pi is not None:
                img, txt = img + i_g2 * pi, txt + t_g2 * pt
        else:
            for i, block in enumerate(self.double_blocks):
                dup = CFG_DEDUP and guided and i == 0 and img.shape[0] % 2 == 0
                img, txt = DoubleStreamBlock.forward(block, img, txt, mod_img, mod_txt, pe, None, dup)
        h = torch.cat((txt, img), dim=1) if pre_h is None else pre_h
        last = len(self.single_blocks) - 1
        if single_ok:
            # Block boundaries as single-pass residual+LayerNorm+modulation kernels: each block returns only its
            # linear2 output; the gated residual is applied inside the next block's LayerNorm kernel.
            shift, scale, gate = mod_single
            eps = float(self.single_blocks[0].pre_norm.eps)
            out = None
            for i, block in enumerate(self.single_blocks):
                if i == 0 and pre_hmod is not None:
                    hmod = pre_hmod
                elif out is None:
                    hmod = _fused.ln_mod(h, scale, shift, eps)
                else:
                    h, hmod = _fused.res_ln_mod(h, out, gate, scale, shift, eps)
                out = SingleStreamBlock.core(block, hmod, pe, lt if i == last else 0)
            h = h[:, lt:] + gate * out
            return self.final_layer(h, vec)
        for i, block in enumerate(self.single_blocks):
            h = SingleStreamBlock.forward(block, h, mod_single, pe, None, lt if i == last else 0)
        return self.final_layer(h, vec)

    def _compiled_trunk(self):
        fn = self.__dict__.get("_trunk_fn")
        if fn is None:
            fn = torch.compile(self._trunk_plain, dynamic=None)
            self.__dict__["_trunk_fn"] = fn
        return fn

    def forward_static(self, z, t, txt, pe, tables, guided: bool, cfg: float) -> torch.Tensor:
        """Whole predict_velocity step with static shapes (CUDA-graph capturable). tables=None -> dense."""
        if tables is not None and tables.get("mode") == "packed":
            return self.forward_packed_step(z, t, txt, tables, guided, cfg)
        bsz, gh, gw, _ = z.shape
        if guided:
            t = torch.cat([t, t], dim=0)
        sigma = 1.0 - t.float()
        cells = self.img_in(z.flatten(1, 2))
        if COMPILE_TRUNK and tables is not None and EMBED_IN_TRUNK:
            emb = (cells, tables["embed_idx"], tables["ipe"], tables["n"])
            hidden, base = self._compiled_trunk()(None, txt, sigma, pe, emb, guided)
            x = hidden  # rows = hidden.shape[0]
        else:
            if tables is None:
                x = cells
            else:
                x = self.embed_static(cells, tables["embed_idx"], tables["ipe"], tables["n"])
            if guided:
                x = torch.cat([x, x], dim=0)
        if COMPILE_TRUNK and not (tables is not None and EMBED_IN_TRUNK):
            hidden, base = self._compiled_trunk()(x, txt, sigma, pe, None, guided)
        elif not COMPILE_TRUNK:
            vec = self.time_vec(sigma)
            img = self.run_blocks(x, txt, vec, pe, None)
            hidden, base = self.final_layer(img, vec)
        rows = x.shape[0]
        if tables is None:
            v2 = -base.float().view(rows, gh, gw, -1)
        else:
            z2 = torch.cat([z, z], dim=0) if guided else z
            v2 = -self.decode_static(hidden, base, z2, sigma, tables["dec"], compiled=COMPILE_REFINERS)
        if guided:
            v_c, v_u = v2.chunk(2, dim=0)
            return v_u + cfg * (v_c - v_u)
        return v2

    def embed_prepared(self, z: torch.Tensor, p: PreparedLayout) -> torch.Tensor:
        b = z.shape[0]
        cells = self.img_in(z.flatten(1, 2)).flatten(0, 1)
        x = cells.new_zeros(b * p.layout.length, cells.shape[-1])
        for s, (tok, cell, cy, cx) in p.embed.items():
            if s == 1:
                x[tok] = cells[cell]
                continue
            key = (s, cells.dtype)
            if key not in p.added:
                ipe = self.ipe_2d(cy, cx, s).to(cells.dtype) if self.bp.use_ipe_2d else None
                p.added[key] = (self.scale_emb[SCALE_INDEX[s]].to(cells.dtype), ipe)
            emb, ipe = p.added[key]
            tok_s = self.pool(cells[cell], s) + emb
            if ipe is not None:
                tok_s = tok_s + ipe
            x[tok] = tok_s.to(cells.dtype)
        return x.view(b, p.layout.length, -1)

    def decode_prepared(self, hidden: torch.Tensor, base: torch.Tensor, z: torch.Tensor, sigma: torch.Tensor, p: PreparedLayout) -> torch.Tensor:
        b, g, _, c = z.shape
        out = torch.zeros(b * g * g, c, dtype=torch.float32, device=z.device)
        hid, bas = hidden.flatten(0, 1), base.flatten(0, 1)
        zf, w_all = None, None
        for s, (tok, cell, bi) in p.decode.items():
            if s == 1:
                out[cell] = bas[tok].float()
                continue
            with torch.autocast(device_type=z.device.type, enabled=False):
                lat, cond, feat = bas[tok].float()[:, None, None, :], hid[tok].float(), None
                for k in reversed(COARSE):
                    if k <= s:
                        lat, feat = self.refiners[str(k)](lat, feat, cond)
                if self.bp.use_hf_skip:
                    if zf is None:
                        zf = z.float().flatten(0, 2)
                        w_all = hf_skip_gain(sigma.float(), self.bp.hf_rho)
                    z_sub = zf[cell]
                    lat = lat + w_all[bi][:, None, None, None] * (z_sub - z_sub.mean(dim=(1, 2), keepdim=True))
                out[cell] = lat
        return out.view(b, g, g, c)

    def run_blocks(self, img: torch.Tensor, txt: torch.Tensor, vec: torch.Tensor, pe, mask=None) -> torch.Tensor:
        mod_img = self.double_stream_modulation_img(vec)
        mod_txt = self.double_stream_modulation_txt(vec)
        mod_single = self.single_stream_modulation(vec)
        lt = txt.shape[1]
        if mask is not None and VARLEN_ATTENTION:
            mask = KeyLengths(n + lt for n in mask.sum(dim=1).tolist())
        elif mask is not None:
            mask = torch.cat((mask.new_ones(mask.shape[0], lt), mask), dim=1)[:, None, None, :]
        for block in self.double_blocks:
            img, txt = block(img, txt, mod_img, mod_txt, pe, mask)
        x = torch.cat((txt, img), dim=1)
        last = len(self.single_blocks) - 1
        for i, block in enumerate(self.single_blocks):
            skip = lt if i == last else 0
            x = block(x, mod_single, pe, mask, skip)
        return x

    def forward_dense(self, z: torch.Tensor, t: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        b, gh, gw, _ = z.shape
        sigma = 1.0 - t.float()
        vec = self.time_vec(sigma)
        pe = self.join_pe(self.text_pe(txt.shape[1], z.device), self.grid_pe(gh, gw, z.device))
        img = self.run_blocks(self.img_in(z.flatten(1, 2)), txt, vec, pe, None)
        _, raw = self.final_layer(img, vec)
        return -raw.float().view(b, gh, gw, -1)

    def forward_prepared(self, z: torch.Tensor, t: torch.Tensor, txt: torch.Tensor, p: PreparedLayout) -> torch.Tensor:
        sigma = 1.0 - t.float()
        vec = self.time_vec(sigma)
        img = self.run_blocks(self.embed_prepared(z, p), txt, vec, p.pe, p.mask)
        hidden, base = self.final_layer(img, vec)
        return -self.decode_prepared(hidden, base, z, sigma, p)
