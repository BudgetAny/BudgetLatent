"""Hand-fused channels_last FLUX.2 VAE decoder (AutoencoderKLFlux2 post_quant_conv + Decoder), BF16 weights.

Same math as the diffusers decoder, restructured for Hopper memory bandwidth:
  * activations live in channels_last (NHWC), so cuDNN runs native NHWC implicit-GEMM convs;
  * GroupNorm(+SiLU) = Triton two-pass (per-tile partial sums -> fp64 combine -> fused normalize/affine/SiLU),
    with the preceding conv bias and the resnet residual add folded into those passes (convs run bias-free);
  * nearest-2x upsample + 3x3 conv == stride-2 4x4 transposed conv whose taps are exact sums of the 3x3 taps
    (per axis: [w2, w1+w2, w0+w1, w0]), so the 4x-larger upsampled tensor is never materialized and the
    upsample convs do 2.25x fewer FLOPs.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

CL = torch.channels_last
ATTN_MANUAL = True
USE_GRAPHS = True
CUDNN_BENCHMARK = False
CUDNN_DETERMINISTIC = True


@triton.jit
def _gn_stats_kernel(
    X, BIAS, RES, OUT, PART, HW, n_tiles,
    C: tl.constexpr, G: tl.constexpr, BLOCK_P: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_RES: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // n_tiles
    t = pid - b * n_tiles
    offs_p = t * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_c = tl.arange(0, C)
    mask = (offs_p < HW)[:, None]
    ptrs = b.to(tl.int64) * HW * C + offs_p[:, None].to(tl.int64) * C + offs_c[None, :]
    x = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        x += tl.load(BIAS + offs_c).to(tl.float32)[None, :]
    if HAS_RES:
        x += tl.load(RES + ptrs, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT + ptrs, x.to(OUT.dtype.element_ty), mask=mask)
    x = tl.where(mask, x, 0.0)
    xg = tl.reshape(x, (BLOCK_P, G, C // G))
    s = tl.sum(tl.sum(xg, axis=2), axis=0)
    ss = tl.sum(tl.sum(xg * xg, axis=2), axis=0)
    offs_g = tl.arange(0, G)
    base = (b * n_tiles + t) * 2 * G
    tl.store(PART + base + offs_g, s)
    tl.store(PART + base + G + offs_g, ss)


@triton.jit
def _gn_finalize_kernel(PART, MEAN, RSTD, n_tiles, count, eps, G: tl.constexpr, BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // G
    g = pid - b * G
    acc_s = tl.zeros([BLOCK_T], dtype=tl.float64)
    acc_ss = tl.zeros([BLOCK_T], dtype=tl.float64)
    for start in range(0, n_tiles, BLOCK_T):
        offs = start + tl.arange(0, BLOCK_T)
        m = offs < n_tiles
        base = (b * n_tiles + offs).to(tl.int64) * 2 * G
        acc_s += tl.load(PART + base + g, mask=m, other=0.0).to(tl.float64)
        acc_ss += tl.load(PART + base + G + g, mask=m, other=0.0).to(tl.float64)
    n = count.to(tl.float64)
    mean = tl.sum(acc_s, axis=0) / n
    var = tl.sum(acc_ss, axis=0) / n - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(MEAN + pid, mean.to(tl.float32))
    tl.store(RSTD + pid, rstd.to(tl.float32))


@triton.jit
def _gn_apply_kernel(
    X, BIAS, Y, MEAN, RSTD, W, B, HW, n_tiles,
    C: tl.constexpr, G: tl.constexpr, BLOCK_P: tl.constexpr, HAS_BIAS: tl.constexpr, SILU: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // n_tiles
    t = pid - b * n_tiles
    offs_p = t * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_c = tl.arange(0, C)
    mask = (offs_p < HW)[:, None]
    ptrs = b.to(tl.int64) * HW * C + offs_p[:, None].to(tl.int64) * C + offs_c[None, :]
    x = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        x += tl.load(BIAS + offs_c).to(tl.float32)[None, :]
    grp = offs_c // (C // G)
    mean = tl.load(MEAN + b * G + grp)
    rstd = tl.load(RSTD + b * G + grp)
    w = tl.load(W + offs_c).to(tl.float32)
    bb = tl.load(B + offs_c).to(tl.float32)
    y = (x - mean[None, :]) * (rstd * w)[None, :] + bb[None, :]
    if SILU:
        y = y * tl.sigmoid(y)
    tl.store(Y + ptrs, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _scaled_softmax_kernel(S, P, n_cols, scale, BLOCK: tl.constexpr):
    """P[row] = softmax(scale * S[row]) (fp32 math) stored as bf16."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < n_cols
    s = tl.load(S + row * n_cols + offs, mask=m, other=-float("inf")) * scale
    s = s - tl.max(s, axis=0)
    e = tl.exp(s)
    p = e / tl.sum(e, axis=0)
    tl.store(P + row * n_cols + offs, p.to(P.dtype.element_ty), mask=m)


def attention_d512(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Single-head attention for large head_dim (VAE mid-block, d=512): FP32 scores via cuBLAS (bf16 inputs,
    fp32 accumulate/output), fused scaled softmax -> bf16 probabilities, bf16 P@V with fp32 accumulation."""
    b, n, d = q.shape
    s = torch.ops.aten.bmm.dtype(q, k.transpose(1, 2), torch.float32)
    p = torch.empty(s.shape, dtype=q.dtype, device=q.device)
    block = triton.next_power_of_2(n)
    _scaled_softmax_kernel[(b * n,)](s, p, n, float(d) ** -0.5, BLOCK=block, num_warps=16 if block >= 8192 else 8)
    del s
    return torch.bmm(p, v)


def _block_p(c: int) -> int:
    return max(1, 8192 // c)


def _check_cl(x: torch.Tensor) -> None:
    if not x.is_contiguous(memory_format=CL):
        raise RuntimeError("fast_vae expects channels_last activations")


def gn_stats(x: torch.Tensor, groups: int, eps: float, bias=None, res=None):
    """Statistics of (x [+ bias] [+ res]). If res is given, the sum is materialized and returned as `out`."""
    _check_cl(x)
    b, c, h, w = x.shape
    hw = h * w
    bp = _block_p(c)
    n_tiles = triton.cdiv(hw, bp)
    part = torch.empty(b * n_tiles * 2 * groups, dtype=torch.float32, device=x.device)
    out = None
    if res is not None:
        _check_cl(res)
        out = torch.empty_like(x, memory_format=CL)
    _gn_stats_kernel[(b * n_tiles,)](
        x, bias if bias is not None else x, res if res is not None else x, out if out is not None else x, part,
        hw, n_tiles, C=c, G=groups, BLOCK_P=bp, HAS_BIAS=bias is not None, HAS_RES=res is not None, num_warps=4,
    )
    mean = torch.empty(b * groups, dtype=torch.float32, device=x.device)
    rstd = torch.empty_like(mean)
    _gn_finalize_kernel[(b * groups,)](part, mean, rstd, n_tiles, hw * (c // groups), eps, G=groups, BLOCK_T=1024, num_warps=4)
    return (mean, rstd), out


def gn_apply(x: torch.Tensor, stats, groups: int, weight, bias_affine, silu: bool, bias=None) -> torch.Tensor:
    _check_cl(x)
    b, c, h, w = x.shape
    hw = h * w
    bp = _block_p(c)
    n_tiles = triton.cdiv(hw, bp)
    y = torch.empty_like(x, memory_format=CL)
    mean, rstd = stats
    _gn_apply_kernel[(b * n_tiles,)](
        x, bias if bias is not None else x, y, mean, rstd, weight, bias_affine, hw, n_tiles,
        C=c, G=groups, BLOCK_P=bp, HAS_BIAS=bias is not None, SILU=silu, num_warps=4,
    )
    return y


_UPMIX = [[0, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 0]]


def upsample_conv_weight(w: torch.Tensor) -> torch.Tensor:
    """3x3 conv weight [Co, Ci, 3, 3] applied after nearest-2x upsampling -> conv_transpose2d weight
    [Ci, Co, 4, 4] (stride 2, padding 1). Taps are summed in fp32 from the bf16 weights."""
    m = torch.tensor(_UPMIX, dtype=torch.float32, device=w.device)
    k = torch.einsum("kd,oidc,lc->oikl", m, w.float(), m)
    return k.permute(1, 0, 2, 3).contiguous()


class _Norm:
    def __init__(self, gn: nn.GroupNorm, dtype):
        self.groups, self.eps = gn.num_groups, float(gn.eps)
        self.weight = gn.weight.detach().to(dtype).contiguous()
        self.bias = gn.bias.detach().to(dtype).contiguous()


class _Conv:
    def __init__(self, conv: nn.Conv2d, dtype):
        self.weight = conv.weight.detach().to(dtype).contiguous(memory_format=CL)
        self.bias = None if conv.bias is None else conv.bias.detach().to(dtype).contiguous()
        self.padding = conv.padding

    def __call__(self, x: torch.Tensor, with_bias: bool = False) -> torch.Tensor:
        return F.conv2d(x, self.weight, self.bias if with_bias else None, padding=self.padding)


class _Resnet:
    def __init__(self, r, dtype):
        self.norm1, self.norm2 = _Norm(r.norm1, dtype), _Norm(r.norm2, dtype)
        self.conv1, self.conv2 = _Conv(r.conv1, dtype), _Conv(r.conv2, dtype)
        self.shortcut = None if r.conv_shortcut is None else _Conv(r.conv_shortcut, dtype)
        b2 = self.conv2.bias.float()
        if self.shortcut is not None:
            b2 = b2 + self.shortcut.bias.float()
        self.out_bias = b2.to(dtype).contiguous() if self.shortcut is None else b2.contiguous()
        if float(getattr(r, "output_scale_factor", 1.0)) != 1.0:
            raise NotImplementedError("output_scale_factor != 1")

    def fold_input_bias(self, in_bias: torch.Tensor) -> None:
        """The block input arrives without its producer's per-channel bias (transposed upsample conv). Fold it
        into norm1's passes and into the residual: shortcut is linear, so conv1x1(x + b) = conv1x1(x) + W b."""
        self.in_bias = in_bias.float().contiguous()
        extra = self.in_bias if self.shortcut is None else self.shortcut.weight[:, :, 0, 0].float() @ self.in_bias
        self.out_bias = (self.out_bias.float() + extra).contiguous()

    in_bias = None

    def __call__(self, x, stats):
        if stats is None:
            stats, _ = gn_stats(x, self.norm1.groups, self.norm1.eps, bias=self.in_bias)
        h = gn_apply(x, stats, self.norm1.groups, self.norm1.weight, self.norm1.bias, silu=True, bias=self.in_bias)
        h = self.conv1(h)
        st2, _ = gn_stats(h, self.norm2.groups, self.norm2.eps, bias=self.conv1.bias)
        h = gn_apply(h, st2, self.norm2.groups, self.norm2.weight, self.norm2.bias, silu=True, bias=self.conv1.bias)
        h = self.conv2(h)
        res = x if self.shortcut is None else self.shortcut(x)
        return h, res


class _Attn:
    def __init__(self, a, dtype):
        if a.heads != 1 or not a.residual_connection or float(a.rescale_output_factor) != 1.0:
            raise NotImplementedError("unexpected VAE attention config")
        self.norm = _Norm(a.group_norm, dtype)
        self.wq, self.bq = a.to_q.weight.detach().to(dtype), a.to_q.bias.detach().to(dtype)
        self.wk, self.bk = a.to_k.weight.detach().to(dtype), a.to_k.bias.detach().to(dtype)
        self.wv, self.bv = a.to_v.weight.detach().to(dtype), a.to_v.bias.detach().to(dtype)
        self.wo, self.bo = a.to_out[0].weight.detach().to(dtype), a.to_out[0].bias.detach().to(dtype)

    def __call__(self, x, stats):
        b, c, h, w = x.shape
        if stats is None:
            stats, _ = gn_stats(x, self.norm.groups, self.norm.eps)
        hn = gn_apply(x, stats, self.norm.groups, self.norm.weight, self.norm.bias, silu=False)
        hs = hn.permute(0, 2, 3, 1).reshape(b, h * w, c)
        q = F.linear(hs, self.wq, self.bq)
        k = F.linear(hs, self.wk, self.bk)
        v = F.linear(hs, self.wv, self.bv)
        if ATTN_MANUAL:
            o = attention_d512(q, k, v)
        else:
            o = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        o = F.linear(o, self.wo)  # bias folded into the residual pass
        o = o.view(b, h, w, c).permute(0, 3, 1, 2)
        return o, x


class FastDecoder(nn.Module):
    """post_quant_conv + diffusers Decoder, fused. Input NCHW latent [B, 32, h, w]; output NCHW [B, 3, 8h, 8w]."""

    def __init__(self, post_quant_conv, decoder, dtype=torch.bfloat16):
        super().__init__()
        for m in decoder.modules():
            if isinstance(m, nn.GroupNorm) and (m.num_groups != 32 or float(m.eps) != 1e-6 or not m.affine):
                raise NotImplementedError("fused residual GN stats assume GroupNorm(32, eps=1e-6, affine)")
        self.dtype = dtype
        self.pq = _Conv(post_quant_conv, dtype) if post_quant_conv is not None else None
        self.conv_in = _Conv(decoder.conv_in, dtype)
        mid = decoder.mid_block
        self.mid = []
        self.mid.append(("res", _Resnet(mid.resnets[0], dtype)))
        for a, r in zip(mid.attentions, mid.resnets[1:]):
            if a is not None:
                self.mid.append(("attn", _Attn(a, dtype)))
            self.mid.append(("res", _Resnet(r, dtype)))
        self.ups = []
        pending_bias = None
        for ub in decoder.up_blocks:
            res = [_Resnet(r, dtype) for r in ub.resnets]
            if pending_bias is not None:
                res[0].fold_input_bias(pending_bias)
                pending_bias = None
            up = None
            if ub.upsamplers is not None:
                u = ub.upsamplers[0]
                if not (u.use_conv and u.interpolate and not u.use_conv_transpose and u.norm is None):
                    raise NotImplementedError("unexpected upsampler")
                up = upsample_conv_weight(u.conv.weight.detach().to(dtype)).to(dtype).contiguous(memory_format=CL)
                pending_bias = u.conv.bias.detach().to(dtype)  # folded into the next block's passes
            self.ups.append((res, up))
        if pending_bias is not None:
            raise NotImplementedError("decoder ends with an upsampler")
        self.norm_out = _Norm(decoder.conv_norm_out, dtype)
        self.conv_out = _Conv(decoder.conv_out, dtype)

    @staticmethod
    def _residual(h, res, bias, groups, eps):
        stats, out = gn_stats(h, groups, eps, bias=bias, res=res)
        return out, stats

    _graphs: dict = None
    _pool = None

    @torch.no_grad()
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Returns a graph-owned bf16 buffer when CUDA graphs are on: consume (e.g. .float()) before the next call."""
        if not (USE_GRAPHS and z.is_cuda):
            return self._forward(z)
        if self._graphs is None:
            self._graphs = {}
        key = (tuple(z.shape), z.dtype)
        ent = self._graphs.get(key)
        if ent is None:
            static_in = z.detach().clone().contiguous()
            cur = torch.cuda.current_stream()
            side = torch.cuda.Stream()
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                self._forward(static_in)  # cuDNN autotune + Triton JIT outside capture
            cur.wait_stream(side)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._pool):
                out = self._forward(static_in)
            if self._pool is None:
                self._pool = g.pool()
            ent = (g, static_in, out)
            self._graphs[key] = ent
        g, static_in, out = ent
        static_in.copy_(z)
        g.replay()
        return out

    def _forward(self, z: torch.Tensor) -> torch.Tensor:
        # benchmark=False + deterministic: conv algorithms are chosen by cuDNN heuristics, identically in every
        # process (timed autotuning picks different algorithms per process -> run-to-run different previews).
        with torch.backends.cudnn.flags(enabled=True, benchmark=CUDNN_BENCHMARK, deterministic=CUDNN_DETERMINISTIC, allow_tf32=True):
            x = z.to(self.dtype).contiguous(memory_format=CL)
            if self.pq is not None:
                x = self.pq(x, with_bias=True)
            x = self.conv_in(x, with_bias=True)
            stats = None
            for kind, blk in self.mid:
                h, res = blk(x, stats)
                bias = blk.out_bias if kind == "res" else blk.bo
                x, stats = self._residual(h, res, bias, 32, 1e-6)
            for res_blocks, up in self.ups:
                for r in res_blocks:
                    h, res = r(x, stats)
                    x, stats = self._residual(h, res, r.out_bias, 32, 1e-6)
                if up is not None:
                    x = F.conv_transpose2d(x, up, None, stride=2, padding=1)
                    stats = None
            if stats is None:
                stats, _ = gn_stats(x, self.norm_out.groups, self.norm_out.eps)
            h = gn_apply(x, stats, self.norm_out.groups, self.norm_out.weight, self.norm_out.bias, silu=True)
            out = self.conv_out(h, with_bias=True)
        return out.contiguous()
