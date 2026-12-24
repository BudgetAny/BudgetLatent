"""quack (CuTe DSL Hopper GEMM) helpers.

swiglu_bf16in: gated activation for quack's GEMM epilogue that first rounds the FP32 gate/up accumulators to
bf16 (round-to-nearest-even, exactly what a bf16 GEMM output store does) and then computes silu(g) * u in FP32.
This reproduces the eager path's numerics (bf16 linear1 output -> SwiGLU) while keeping the 2*mlp_hidden
pre-activation out of HBM. Plain "swiglu" applies SiLU to the unrounded FP32 accumulators instead.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_gated_name = None
try:
    import cutlass.cute as cute
    from cutlass import Float32, Uint32, const_expr
    from cutlass.cutlass_dsl import dsl_user_op
    from quack import activation as _qa
    from quack import gemm_interface as _qgi
    from quack.gemm_interface import gemm_gated as _gemm_gated
    from quack.rounding import _bits_f32, _f32_bits

    @dsl_user_op
    def _rne_bf16(x, *, loc=None, ip=None):
        u = _f32_bits(Float32(x))
        u = (u + Uint32(0x7FFF) + ((u >> Uint32(16)) & Uint32(1))) & Uint32(0xFFFF0000)
        return _bits_f32(u)

    @dsl_user_op
    def swiglu_bf16in(x, y, *, loc=None, ip=None):
        if const_expr(not isinstance(x, tuple)):
            return _qa.silu(_rne_bf16(x)) * _rne_bf16(y)
        xr = (_rne_bf16(x[0]), _rne_bf16(x[1]))
        yr = (_rne_bf16(y[0]), _rne_bf16(y[1]))
        return cute.arch.mul_packed_f32x2(_qa.silu(xr), yr)

    _qa.gate_fn_map["swiglu_bf16in"] = swiglu_bf16in
    _qgi.gated_to_pytorch_fn_map["swiglu_bf16in"] = lambda gate, up: F.silu(gate.bfloat16().float()) * up.bfloat16().float()
    _gated_name = "swiglu_bf16in"
except Exception:  # pragma: no cover
    _gemm_gated = None


def gated_swiglu(h2d: torch.Tensor, w_mlp: torch.Tensor, bf16_inputs: bool) -> torch.Tensor:
    """act = SwiGLU(h2d @ w_mlp.T) with w_mlp = [gate; up] rows, via one quack GEMM with a gated epilogue."""
    act_name = _gated_name if bf16_inputs else "swiglu"
    _, act = _gemm_gated(h2d, w_mlp.t(), activation=act_name, concat_layout=("B",), store_preact=False, tuned=False)
    return act


available = _gemm_gated is not None and _gated_name is not None

# ---------------------------------------------------------------- grouped (varlen-M) GEMM over two weight sets
try:
    from quack.gemm_interface import gemm as _qgemm
except Exception:  # pragma: no cover
    _qgemm = None

_CU: dict = {}


def _cu2(m0: int, total: int, device) -> torch.Tensor:
    key = (m0, total, str(device))
    cu = _CU.get(key)
    if cu is None:  # first created on an eager (uncaptured) warmup call
        cu = _CU[key] = torch.tensor([0, m0, total], dtype=torch.int32, device=device)
    return cu


if _qgemm is not None:

    @torch.library.custom_op("blopt::gemm_grouped2", mutates_args=())
    def gemm_grouped2(a: torch.Tensor, w: torch.Tensor, m0: int) -> torch.Tensor:
        """out[:m0] = a[:m0] @ w[0].T, out[m0:] = a[m0:] @ w[1].T in ONE quack varlen-M launch (w: [2, N, K]
        stacked nn.Linear weights). Bitwise equal to two cuBLAS F.linear calls here, but fills the GPU at small M."""
        return _qgemm(a, w.transpose(1, 2), cu_seqlens_m=_cu2(m0, a.shape[0], a.device), tuned=False)

    @gemm_grouped2.register_fake
    def _gemm_grouped2_fake(a, w, m0):
        return a.new_empty((a.shape[0], w.shape[1]))

    @torch.library.custom_op("blopt::gemm_grouped2_swiglu", mutates_args=())
    def gemm_grouped2_swiglu(a: torch.Tensor, w: torch.Tensor, m0: int) -> torch.Tensor:
        """SwiGLU(a @ w[g].T) per group (w: [2, 2*H, K] stacked [gate; up] weights) in ONE quack varlen-M launch
        with the gated epilogue (the 2*H pre-activation never hits HBM)."""
        _, act = _gemm_gated(
            a, w.transpose(1, 2), activation="swiglu", concat_layout=("B",), store_preact=False, tuned=False,
            cu_seqlens_m=_cu2(m0, a.shape[0], a.device),
        )
        return act

    @gemm_grouped2_swiglu.register_fake
    def _gemm_grouped2_swiglu_fake(a, w, m0):
        return a.new_empty((a.shape[0], w.shape[1] // 2))

else:  # pragma: no cover
    gemm_grouped2 = None

grouped_available = gemm_grouped2 is not None

# ---------------------------------------------------------------- per-shape pinned quack GEMMs (bitwise == cuBLAS)
# Plain bf16 GEMMs without split-K accumulate K sequentially in both libraries, so every quack config below was
# verified BITWISE equal to cuBLAS (F.linear / torch.addmm) on these exact shapes (tools/gemm_sweep*.py) while
# being >= 2.5% faster in isolation. Shapes not listed fall back to cuBLAS. In-step (power-capped) the isolated
# gains mostly shrink; M=921 (dist_b10 single blocks) was a net in-step loss (-1.7%, tools/ab_table.py) and is
# excluded. Key: (M, K, N, with_C) ->
# (tile_m, tile_n, pingpong, cluster_m, cluster_n, swap_ab).
QLINEAR = True
_LIN_RAW = {
    (1024, 3072, 18432, False): (128, 192, True, 2, 1, False),  # +6.3%
    (1024, 3072, 3072, False): (128, 192, True, 1, 2, False),  # +5.2%
    (1024, 3072, 6144, False): (256, 192, False, 1, 2, False),  # +9.9%
    (1024, 3072, 9216, False): (128, 192, True, 1, 2, False),  # +5.0%
    (16376, 12288, 3072, False): (256, 192, False, 1, 2, False),  # +2.6%
    (16376, 3072, 3072, False): (256, 192, False, 1, 2, False),  # +9.3%
    (16376, 3072, 3072, True): (128, 192, True, 2, 1, True),  # +13.8%
    (16376, 3072, 9216, False): (128, 192, True, 2, 1, True),  # +7.4%
    (1842, 12288, 3072, False): (256, 192, False, 1, 2, True),  # +6.3%
    (1842, 3072, 27648, False): (128, 208, True, 2, 1, True),  # +4.5%
    (2047, 3072, 27648, False): (128, 160, True, 2, 1, False),  # +9.1%
    (2047, 3072, 3072, False): (256, 192, False, 2, 1, False),  # +10.8%
    (2047, 3072, 9216, False): (128, 192, True, 2, 1, True),  # +7.1%
    (2047, 9216, 3072, False): (256, 192, False, 2, 1, False),  # +3.5%
    (20472, 3072, 3072, True): (128, 208, True, 2, 1, True),  # +9.5%
    (20472, 3072, 9216, False): (128, 160, True, 2, 1, True),  # +3.5%
    (2559, 12288, 3072, False): (128, 160, True, 2, 1, True),  # +5.4%
    (2559, 3072, 27648, False): (192, 128, True, 1, 2, True),  # +10.2%
    (32752, 3072, 27648, False): (128, 208, True, 2, 1, False),  # +4.4%
    (32752, 3072, 3072, False): (128, 208, True, 2, 1, True),  # +9.3%
    (4094, 3072, 18432, False): (128, 128, True, 1, 2, True),  # +6.6%
    (4094, 3072, 27648, False): (128, 192, True, 2, 1, False),  # +8.7%
    (4094, 3072, 3072, False): (256, 192, False, 1, 2, False),  # +3.3%
    (4094, 3072, 9216, False): (128, 192, True, 2, 1, True),  # +6.1%
    (40944, 3072, 3072, False): (128, 192, True, 2, 1, True),  # +4.4%
    (40944, 3072, 3072, True): (192, 128, True, 1, 2, True),  # +11.1%
    (4096, 3072, 18432, False): (128, 128, True, 2, 1, False),  # +8.6%
    (4096, 3072, 27648, False): (192, 128, True, 1, 2, True),  # +8.4%
    (4096, 3072, 9216, False): (128, 192, True, 2, 1, False),  # +4.4%
    (4608, 3072, 27648, False): (128, 128, True, 1, 2, True),  # +10.6%
    (5118, 3072, 3072, False): (192, 128, True, 1, 2, True),  # +5.1%
    (5118, 3072, 3072, True): (128, 160, True, 2, 1, True),  # +10.2%
    (5118, 3072, 9216, False): (192, 128, True, 1, 2, False),  # +3.5%
    (512, 3072, 18432, False): (128, 192, True, 2, 1, False),  # +7.7%
    (512, 3072, 9216, False): (256, 160, False, 1, 2, False),  # +5.4%
    (818, 3072, 27648, False): (128, 208, True, 1, 2, True),  # +12.9%
    (8192, 3072, 3072, False): (256, 192, False, 1, 2, False),  # +2.6%
    (8192, 3072, 6144, False): (256, 192, False, 1, 2, True),  # +3.6%
    (8192, 3072, 9216, False): (128, 128, True, 1, 2, True),  # +10.5%
    (9216, 3072, 3072, False): (128, 192, True, 2, 1, True),  # +3.9%
    (9216, 3072, 3072, True): (192, 128, True, 1, 2, True),  # +7.6%
    (9216, 3072, 9216, False): (128, 160, True, 1, 2, True),  # +6.3%
    (921, 12288, 3072, False): (192, 128, True, 1, 2, False),  # +8.2% isolated (in-step: -1.7%, excluded)
    (921, 3072, 27648, False): (128, 160, True, 1, 2, True),  # +3.3% isolated
}
_LIN_TABLE: dict = {}
try:
    from quack import gemm_interface as _GI
    from quack.gemm_config import GemmConfig as _GemmConfig

    for _k, (_tm, _tn, _pp, _cm, _cn, _sw) in _LIN_RAW.items():
        _LIN_TABLE[_k] = _GemmConfig(
            tile_m=_tm, tile_n=_tn, pingpong=_pp, cluster_m=_cm, cluster_n=_cn, swap_ab=_sw,
            device_capacity=9, is_dynamic_persistent=False, use_tma_gather=False,
        )
except Exception:  # pragma: no cover
    _GI = None


BMM_STRIDED = True
BMM_MIN_ROWS = 1024  # per-batch rows; small slices (text, 10% img) are faster as copy + one 2-D GEMM (A/B)
QLIN_EXCLUDE_M: set = {921}  # diagnostic: route these M back to cuBLAS


def _lin_cfg(m: int, k: int, n: int, with_c: bool, a: torch.Tensor, w: torch.Tensor):
    if not QLINEAR or _GI is None or not a.is_cuda or m in QLIN_EXCLUDE_M:
        return None
    if a.stride(-1) != 1 or w.stride(-1) != 1 or a.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        return None
    return _LIN_TABLE.get((m, k, n, with_c))


@torch.library.custom_op("blopt::qlinear", mutates_args=())
def qlinear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x @ w.T (nn.Linear, no bias) via a pinned quack config when the shape is tabled, else cuBLAS."""
    k, n = x.shape[-1], w.shape[0]
    if (
        BMM_STRIDED and x.dim() == 3 and x.shape[0] > 1 and x.shape[1] >= BMM_MIN_ROWS and not x.is_contiguous()
        and x.stride(2) == 1 and x.stride(1) == k and x.dtype == w.dtype
    ):
        # row-contiguous slices of a larger [b, L, k] tensor (e.g. attn[:, lt:]): one strided-batched GEMM reads
        # them in place instead of a reshape copy
        return torch.bmm(x, w.t().unsqueeze(0).expand(x.shape[0], k, n))
    x2 = x.reshape(-1, k)
    cfg = _lin_cfg(x2.shape[0], k, n, False, x2, w)
    if cfg is None:
        return F.linear(x, w)
    out = x.new_empty(tuple(x.shape[:-1]) + (n,))
    _GI.gemm_tuned.fn(x2, w.t(), out.view(-1, n), C=None, bias=None, config=cfg)
    return out


@qlinear.register_fake
def _qlinear_fake(x, w):
    return x.new_empty(tuple(x.shape[:-1]) + (w.shape[0],))


@torch.library.custom_op("blopt::qaddmm", mutates_args=())
def qaddmm(c: torch.Tensor, a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """torch.addmm(c, a, w.T) (2-D) via a pinned quack config (D = A @ B + C epilogue) when tabled."""
    cfg = _lin_cfg(a.shape[0], a.shape[1], w.shape[0], True, a, w)
    if cfg is None or not c.is_contiguous():
        return torch.addmm(c, a, w.t())
    out = torch.empty_like(c)
    _GI.gemm_tuned.fn(a, w.t(), out, C=c, bias=None, config=cfg)
    return out


@qaddmm.register_fake
def _qaddmm_fake(c, a, w):
    return torch.empty_like(c)


def lin(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Autocast-equivalent F.linear(x, w) (input cast to the weight dtype) through the pinned-config dispatch."""
    return qlinear(x.to(w.dtype), w)
