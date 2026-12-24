"""Fused Triton kernels for the regular (unmasked) trunk path.

qk_norm_rope: per-head QK-RMSNorm (FP32) + 4-axis RoPE (FP32) read straight from the strided linear output and
written once as bf16 [rows, L, H, D] (FA4's native bshd layout). Replaces inductor's fusion, which stored the
rotated k in FP32 and converted it in an extra pass. Math: y = (x * rsqrt(mean(x^2) + eps) * w) in fp32, then
pairs (y1, y2) -> (c*y1 - s*y2, s*y1 + c*y2) in fp32, single rounding to bf16 at the store.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _round_bf16(x):
    """fp32 -> nearest-even bf16 value, kept in fp32 (bit trick: an explicit .to(bf16).to(fp32) pair may be
    folded away by the compiler). Matches eager RMSNorm's `.to(bfloat16)` before RoPE's `.float()`."""
    u = x.to(tl.uint32, bitcast=True)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.to(tl.float32, bitcast=True)


@triton.jit
def _qk_norm_rope_kernel(
    SRC, W, COS, SIN, OUT,
    n_items, l_count, L_src, src_off, src_tok_stride, src_col, pe_off, pe_row_stride, L_out, out_off, eps,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    items = pid * BLOCK + tl.arange(0, BLOCK)  # item = (row, l, h), l in [0, l_count)
    m = items < n_items
    h = items % H
    rl = items // H
    l = rl % l_count
    r = rl // l_count
    src_tok = (r * L_src + l + src_off).to(tl.int64)
    d = tl.arange(0, D)
    x = tl.load(SRC + src_tok[:, None] * src_tok_stride + src_col + h[:, None] * D + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=1) / D
    y = x * tl.rsqrt(ms + eps)[:, None] * tl.load(W + d).to(tl.float32)[None, :]
    y = _round_bf16(y)  # QKNorm output is bf16 in the reference module
    y1, y2 = tl.split(tl.reshape(y, (BLOCK, D // 2, 2)))
    half = tl.arange(0, D // 2)
    pe_idx = r.to(tl.int64)[:, None] * pe_row_stride + (l + pe_off).to(tl.int64)[:, None] * (D // 2) + half[None, :]
    c = tl.load(COS + pe_idx, mask=m[:, None], other=0.0)
    s = tl.load(SIN + pe_idx, mask=m[:, None], other=0.0)
    o = tl.reshape(tl.join(c * y1 - s * y2, s * y1 + c * y2), (BLOCK, D))
    out_tok = (r * L_out + l + out_off).to(tl.int64)
    tl.store(OUT + out_tok[:, None] * (H * D) + h[:, None] * D + d[None, :], o.to(OUT.dtype.element_ty), mask=m[:, None])


def _launch(src, w, cos, sin, out, l_count, src_off, col, pe_off, out_off, heads, eps):
    rows, l_src = src.shape[0], src.shape[1]
    dim = cos.shape[-1] * 2
    n_items = rows * l_count * heads
    if n_items == 0:
        return
    pe_row_stride = 0 if cos.shape[0] == 1 else cos.stride(0)
    block = 16
    _qk_norm_rope_kernel[(triton.cdiv(n_items, block),)](
        src, w, cos, sin, out, n_items, l_count, l_src, src_off, src.stride(1), col, pe_off, pe_row_stride,
        out.shape[1], out_off, eps, H=heads, D=dim, BLOCK=block, num_warps=4,
    )


@triton.jit
def _copy_rows_kernel(
    SRC, DST, l_count, L_src, src_off, src_stride, src_col, L_dst, dst_off, dst_stride, BLOCK: tl.constexpr,
):
    """DST[r, dst_off + l, :n] = SRC[r, src_off + l, src_col:src_col + n] (coalesced per-token row copy)."""
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    r = pid_t // l_count
    l = pid_t - r * l_count
    s = (r * L_src + l + src_off).to(tl.int64) * src_stride + src_col
    d = (r * L_dst + l + dst_off).to(tl.int64) * dst_stride
    cols = pid_c * BLOCK + tl.arange(0, BLOCK)
    tl.store(DST + d + cols, tl.load(SRC + s + cols))


def _copy_rows(src, src_col, width, dst, l_count, dst_off):
    """dst[:, dst_off:dst_off+l_count, :width] = src[:, :l_count, src_col:src_col+width] (dst [R, L, width])."""
    rows = src.shape[0]
    if rows * l_count == 0:
        return
    block = 1024 if width % 1024 == 0 else 512
    assert width % block == 0 and src.stride(2) == 1 and dst.is_contiguous()
    assert src.stride(0) == src.shape[1] * src.stride(1)
    _copy_rows_kernel[(rows * l_count, width // block)](
        src, dst, l_count, src.shape[1], 0, src.stride(1), src_col, dst.shape[1], dst_off, dst.stride(1),
        BLOCK=block, num_warps=4,
    )


# ---------------------------------------------------------------- block boundary: residual + LayerNorm + modulation
@triton.jit
def _res_ln_mod_kernel(
    X, O, G, SC, SH, XN, H, n_rows, L, mod_stride, eps, IDX,
    HAS_RES: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr, HAS_IDX: tl.constexpr = False,
):
    """Single pass per row: x_new = bf16(x + g * o) (stored), h = bf16((1 + sc) * LN(x_new) + sh) with an fp32
    two-pass mean/var held in registers (no reloads, residual materialized exactly once)."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rm = rows < n_rows
    cols = tl.arange(0, BD)
    cm = cols < D
    m = rm[:, None] & cm[None, :]
    off = rows.to(tl.int64)[:, None] * D + cols[None, :]
    if HAS_IDX:  # packed rows: modulation row of each token from an index table
        brow = tl.load(IDX + rows, mask=rm, other=0).to(tl.int64)
    else:
        brow = (rows // L).to(tl.int64)
    moff = brow[:, None] * mod_stride + cols[None, :]
    x = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
    if HAS_RES:
        o = tl.load(O + off, mask=m, other=0.0).to(tl.float32)
        g = tl.load(G + moff, mask=m, other=0.0).to(tl.float32)
        x = _round_bf16(x + g * o)  # the residual stream is bf16; normalize exactly what is stored
        tl.store(XN + off, x.to(XN.dtype.element_ty), mask=m)
    mean = tl.sum(x, axis=1) / D
    d = tl.where(m, x - mean[:, None], 0.0)
    var = tl.sum(d * d, axis=1) / D
    rstd = tl.rsqrt(var + eps)
    sc = tl.load(SC + moff, mask=m, other=0.0).to(tl.float32)
    sh = tl.load(SH + moff, mask=m, other=0.0).to(tl.float32)
    h = d * rstd[:, None] * (1.0 + sc) + sh
    tl.store(H + off, h.to(H.dtype.element_ty), mask=m)


def _res_ln_mod_launch(x, o, gate, scale, shift, eps, xn, h, idx=None):
    rows, l, d = x.shape
    n_rows = rows * l
    if n_rows == 0:
        return
    bm = 2
    _res_ln_mod_kernel[(triton.cdiv(n_rows, bm),)](
        x, o if o is not None else x, gate if gate is not None else scale, scale, shift,
        xn if xn is not None else x, h, n_rows, l, scale.stride(0), eps, idx if idx is not None else x,
        HAS_RES=o is not None, D=d, BD=triton.next_power_of_2(d), BM=bm, HAS_IDX=idx is not None, num_warps=8,
    )


@triton.jit
def _packed_qk_kernel(
    TXT, IMG, IDX, WT, WI, COS, SIN, OUT, n_items, n_txt, txt_stride, img_stride, col, eps,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, NORM: tl.constexpr,
):
    """Packed joint q/k/v for the double blocks: packed token p takes its row from txt (IDX[p] < n_txt) or img;
    q/k: per-head RMSNorm (fp32, txt or img weight) -> bf16 RNE -> RoPE at packed position p -> bf16; v: copy."""
    pid = tl.program_id(0)
    items = pid * BLOCK + tl.arange(0, BLOCK)  # item = (p, h)
    m = items < n_items
    h = items % H
    p = items // H
    src = tl.load(IDX + p, mask=m, other=0).to(tl.int64)
    is_t = src < n_txt
    d = tl.arange(0, D)
    mt = (m & is_t)[:, None]
    mi = (m & (src >= n_txt))[:, None]
    coloff = col + h[:, None] * D + d[None, :]
    xt = tl.load(TXT + src[:, None] * txt_stride + coloff, mask=mt, other=0.0).to(tl.float32)
    xi = tl.load(IMG + (src - n_txt)[:, None] * img_stride + coloff, mask=mi, other=0.0).to(tl.float32)
    x = xt + xi
    out_off = p.to(tl.int64)[:, None] * (H * D) + h[:, None] * D + d[None, :]
    if NORM:
        ms = tl.sum(x * x, axis=1) / D
        w = tl.where(is_t[:, None], tl.load(WT + d).to(tl.float32)[None, :], tl.load(WI + d).to(tl.float32)[None, :])
        y = _round_bf16(x * tl.rsqrt(ms + eps)[:, None] * w)
        y1, y2 = tl.split(tl.reshape(y, (BLOCK, D // 2, 2)))
        half = tl.arange(0, D // 2)
        pe_idx = p.to(tl.int64)[:, None] * (D // 2) + half[None, :]
        c = tl.load(COS + pe_idx, mask=m[:, None], other=0.0)
        s = tl.load(SIN + pe_idx, mask=m[:, None], other=0.0)
        o = tl.reshape(tl.join(c * y1 - s * y2, s * y1 + c * y2), (BLOCK, D))
        tl.store(OUT + out_off, o.to(OUT.dtype.element_ty), mask=m[:, None])
    else:
        tl.store(OUT + out_off, x.to(OUT.dtype.element_ty), mask=m[:, None])


@torch.library.custom_op("blopt::packed_joint_qkv", mutates_args=())
def packed_joint_qkv(
    txt: torch.Tensor, img: torch.Tensor, join_idx: torch.Tensor,
    t_wq: torch.Tensor, t_wk: torch.Tensor, i_wq: torch.Tensor, i_wk: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, heads: int, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """txt [R, lt, 3*H*D], img [1, Ti, 3*H*D] qkv projections; join_idx [T] maps packed position -> row of
    cat(txt.flatten(0, 1), img[0]); cos/sin [T, D/2] packed RoPE tables. Returns packed q, k (normed + RoPE) and v,
    each [T, H, D] bf16."""
    t2 = txt.reshape(-1, txt.shape[-1])
    i2 = img.reshape(-1, img.shape[-1])
    assert t2.stride(1) == 1 and i2.stride(1) == 1 and cos.is_contiguous() and sin.is_contiguous()
    n_tok = join_idx.shape[0]
    dim = cos.shape[-1] * 2
    hd = heads * dim
    outs = []
    block = 16
    for col, wt, wi, norm in ((0, t_wq, i_wq, True), (hd, t_wk, i_wk, True), (2 * hd, t_wq, i_wq, False)):
        o = txt.new_empty((n_tok, heads, dim))
        n_items = n_tok * heads
        _packed_qk_kernel[(triton.cdiv(n_items, block),)](
            t2, i2, join_idx, wt, wi, cos, sin, o, n_items, t2.shape[0], t2.stride(0), i2.stride(0), col, eps,
            H=heads, D=dim, BLOCK=block, NORM=norm, num_warps=4,
        )
        outs.append(o)
    return outs[0], outs[1], outs[2]


@packed_joint_qkv.register_fake
def _packed_joint_qkv_fake(txt, img, join_idx, t_wq, t_wk, i_wq, i_wk, cos, sin, heads, eps):
    n_tok = join_idx.shape[0]
    dim = cos.shape[-1] * 2
    shape = (n_tok, heads, dim)
    return txt.new_empty(shape), txt.new_empty(shape), txt.new_empty(shape)


@triton.jit
def _gather_residual_kernel(X, POS, G, GROW, O, OUT, mod_stride, D: tl.constexpr, BD: tl.constexpr):
    """OUT[i] = bf16(fp32(X[POS[i]]) + fp32(G[GROW[i]]) * fp32(O[i])), with separately rounded fp32 mul and add
    (no FMA contraction; launched with enable_fp_fusion=False) -- bitwise what the eager fp32 expression gives."""
    i = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BD)
    m = cols < D
    p = tl.load(POS + i).to(tl.int64)
    r = tl.load(GROW + i).to(tl.int64)
    x = tl.load(X + p * D + cols, mask=m, other=0.0).to(tl.float32)
    g = tl.load(G + r * mod_stride + cols, mask=m, other=0.0).to(tl.float32)
    o = tl.load(O + i * D + cols, mask=m, other=0.0).to(tl.float32)
    prod = g * o
    tl.store(OUT + i * D + cols, (x + prod).to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _scatter_residual_kernel(X, G, GROW, O, OUT, OPOS, row_div, mod_stride, D: tl.constexpr, BD: tl.constexpr,
                             HAS_GROW: tl.constexpr):
    """OUT[OPOS[i]] = bf16(fp32(X[i]) + fp32(G[row(i)]) * fp32(O[i])) (separately rounded mul/add, no FMA);
    row(i) = GROW[i] or i // row_div."""
    i = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BD)
    m = cols < D
    if HAS_GROW:
        r = tl.load(GROW + i).to(tl.int64)
    else:
        r = i // row_div
    q = tl.load(OPOS + i).to(tl.int64)
    x = tl.load(X + i * D + cols, mask=m, other=0.0).to(tl.float32)
    g = tl.load(G + r * mod_stride + cols, mask=m, other=0.0).to(tl.float32)
    o = tl.load(O + i * D + cols, mask=m, other=0.0).to(tl.float32)
    prod = g * o
    tl.store(OUT + q * D + cols, (x + prod).to(OUT.dtype.element_ty), mask=m)


@torch.library.custom_op("blopt::packed_join_residual", mutates_args=())
def packed_join_residual(
    img: torch.Tensor, g_img: torch.Tensor, img_row: torch.Tensor, o_img: torch.Tensor, img_pos: torch.Tensor,
    txt: torch.Tensor, g_txt: torch.Tensor, o_txt: torch.Tensor, txt_pos: torch.Tensor, n_tok: int,
) -> torch.Tensor:
    """Packed single-stream input x [n_tok, D]: x[img_pos[i]] = img[i] + g_img[img_row[i]] * o_img[i] and
    x[txt_pos[j]] = txt[j] + g_txt[j // lt] * o_txt[j] (txt rows [R, lt, D]); bitwise the eager fp32 residuals
    followed by cat(txt, img)[join_idx]."""
    img2, o_img2 = img.reshape(-1, img.shape[-1]).contiguous(), o_img.reshape(-1, img.shape[-1]).contiguous()
    lt = txt.shape[1]
    txt2, o_txt2 = txt.reshape(-1, txt.shape[-1]).contiguous(), o_txt.reshape(-1, txt.shape[-1]).contiguous()
    d = img2.shape[1]
    out = img2.new_empty((n_tok, d))
    bd = triton.next_power_of_2(d)
    if img2.shape[0]:
        _scatter_residual_kernel[(img2.shape[0],)](
            img2, g_img, img_row, o_img2, out, img_pos, 1, g_img.stride(0), D=d, BD=bd, HAS_GROW=True,
            num_warps=4, enable_fp_fusion=False,
        )
    if txt2.shape[0]:
        _scatter_residual_kernel[(txt2.shape[0],)](
            txt2, g_txt, txt2, o_txt2, out, txt_pos, lt, g_txt.stride(0), D=d, BD=bd, HAS_GROW=False,
            num_warps=4, enable_fp_fusion=False,
        )
    return out


@packed_join_residual.register_fake
def _packed_join_residual_fake(img, g_img, img_row, o_img, img_pos, txt, g_txt, o_txt, txt_pos, n_tok):
    return img.new_empty((n_tok, img.shape[-1]))


@torch.library.custom_op("blopt::gather_residual", mutates_args=())
def gather_residual(x: torch.Tensor, pos: torch.Tensor, gate: torch.Tensor, grow: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
    """x [T, D] bf16, pos [Ti], gate [R, 1, D] (row stride), grow [Ti], o [Ti, D] -> x[pos] + gate[grow] * o."""
    x, o, pos, grow = x.contiguous(), o.contiguous(), pos.contiguous(), grow.contiguous()
    n, d = o.shape
    out = torch.empty_like(o)
    if n:
        _gather_residual_kernel[(n,)](
            x, pos, gate, grow, o, out, gate.stride(0), D=d, BD=triton.next_power_of_2(d), num_warps=4,
            enable_fp_fusion=False,
        )
    return out


@gather_residual.register_fake
def _gather_residual_fake(x, pos, gate, grow, o):
    return torch.empty_like(o)


@torch.library.custom_op("blopt::res_ln_mod_rows", mutates_args=())
def res_ln_mod_rows(
    x: torch.Tensor, o: torch.Tensor, gate: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, idx: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed rows: x, o [1, T, D]; gate/scale/shift [R, 1, D]; idx [T] int modulation row of each token."""
    x, o, idx = x.contiguous(), o.contiguous(), idx.contiguous()
    assert _mod_ok(gate, x.shape[2]) and gate.stride(0) == scale.stride(0) == shift.stride(0)
    xn = torch.empty_like(x)
    h = torch.empty_like(x)
    _res_ln_mod_launch(x, o, gate, scale, shift, eps, xn, h, idx)
    return xn, h


@res_ln_mod_rows.register_fake
def _res_ln_mod_rows_fake(x, o, gate, scale, shift, idx, eps):
    return torch.empty_like(x), torch.empty_like(x)


@torch.library.custom_op("blopt::ln_mod_rows", mutates_args=())
def ln_mod_rows(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, idx: torch.Tensor, eps: float) -> torch.Tensor:
    x, idx = x.contiguous(), idx.contiguous()
    assert _mod_ok(scale, x.shape[2]) and scale.stride(0) == shift.stride(0)
    h = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    _res_ln_mod_launch(x, None, None, scale, shift, eps, None, h, idx)
    return h


@ln_mod_rows.register_fake
def _ln_mod_rows_fake(x, scale, shift, idx, eps):
    return torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)


def _mod_ok(t, d):
    return t.dim() == 3 and t.shape[1] == 1 and t.stride(2) == 1 and t.shape[2] == d


@torch.library.custom_op("blopt::res_ln_mod", mutates_args=())
def res_ln_mod(
    x: torch.Tensor, o: torch.Tensor, gate: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """x, o: [R, L, D] bf16; gate/scale/shift: [R, 1, D] modulation views (same row stride). Returns
    (x + gate * o, (1 + scale) * LayerNorm(x + gate * o) + shift), both bf16."""
    x, o = x.contiguous(), o.contiguous()
    assert _mod_ok(gate, x.shape[2]) and gate.stride(0) == scale.stride(0) == shift.stride(0)
    xn = torch.empty_like(x)
    h = torch.empty_like(x)
    _res_ln_mod_launch(x, o, gate, scale, shift, eps, xn, h)
    return xn, h


@res_ln_mod.register_fake
def _res_ln_mod_fake(x, o, gate, scale, shift, eps):
    return torch.empty_like(x), torch.empty_like(x)


@torch.library.custom_op("blopt::ln_mod", mutates_args=())
def ln_mod(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float) -> torch.Tensor:
    """(1 + scale) * LayerNorm(x) + shift -> bf16 (x: [R, L, D])."""
    x = x.contiguous()
    assert _mod_ok(scale, x.shape[2]) and scale.stride(0) == shift.stride(0)
    h = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    _res_ln_mod_launch(x, None, None, scale, shift, eps, None, h)
    return h


@ln_mod.register_fake
def _ln_mod_fake(x, scale, shift, eps):
    return torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)


@triton.jit
def _res_ln_mod_split_kernel(
    X, O, GA, GB, SCA, SCB, SHA, SHB, XN, H, n_rows, L, LT, sa, sb, eps,
    HAS_RES: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr,
):
    """_res_ln_mod_kernel for a joint [txt; img] stream: tokens < LT of each row use modulation set A (txt), the
    rest set B (img)."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rm = rows < n_rows
    cols = tl.arange(0, BD)
    cm = cols < D
    m = rm[:, None] & cm[None, :]
    off = rows.to(tl.int64)[:, None] * D + cols[None, :]
    b = (rows // L).to(tl.int64)[:, None]
    ma = m & ((rows % L) < LT)[:, None]
    mb = m & ((rows % L) >= LT)[:, None]
    oa = b * sa + cols[None, :]
    ob = b * sb + cols[None, :]
    x = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
    if HAS_RES:
        o = tl.load(O + off, mask=m, other=0.0).to(tl.float32)
        g = tl.load(GA + oa, mask=ma, other=0.0).to(tl.float32) + tl.load(GB + ob, mask=mb, other=0.0).to(tl.float32)
        x = _round_bf16(x + g * o)
        tl.store(XN + off, x.to(XN.dtype.element_ty), mask=m)
    mean = tl.sum(x, axis=1) / D
    d = tl.where(m, x - mean[:, None], 0.0)
    var = tl.sum(d * d, axis=1) / D
    rstd = tl.rsqrt(var + eps)
    sc = tl.load(SCA + oa, mask=ma, other=0.0).to(tl.float32) + tl.load(SCB + ob, mask=mb, other=0.0).to(tl.float32)
    sh = tl.load(SHA + oa, mask=ma, other=0.0).to(tl.float32) + tl.load(SHB + ob, mask=mb, other=0.0).to(tl.float32)
    h = d * rstd[:, None] * (1.0 + sc) + sh
    tl.store(H + off, h.to(H.dtype.element_ty), mask=m)


def _split_launch(x, o, ga, gb, sca, scb, sha, shb, lt, eps, xn, h):
    rows, l, d = x.shape
    n_rows = rows * l
    if n_rows == 0:
        return
    bm = 2
    _res_ln_mod_split_kernel[(triton.cdiv(n_rows, bm),)](
        x, o if o is not None else x, ga if ga is not None else sca, gb if gb is not None else scb, sca, scb, sha, shb,
        xn if xn is not None else x, h, n_rows, l, lt, sca.stride(0), scb.stride(0), eps,
        HAS_RES=o is not None, D=d, BD=triton.next_power_of_2(d), BM=bm, num_warps=8,
    )


@torch.library.custom_op("blopt::res_ln_mod_split", mutates_args=())
def res_ln_mod_split(
    x: torch.Tensor, o: torch.Tensor, ga: torch.Tensor, gb: torch.Tensor, sca: torch.Tensor, scb: torch.Tensor,
    sha: torch.Tensor, shb: torch.Tensor, lt: int, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """res_ln_mod on a joint [txt (lt tokens); img] stream with per-segment modulation (A = txt, B = img)."""
    x, o = x.contiguous(), o.contiguous()
    d = x.shape[2]
    assert all(_mod_ok(t, d) for t in (ga, gb, sca, scb, sha, shb))
    if x.shape[0] > 1:  # one row stride per modulation set (irrelevant for a single row)
        assert ga.stride(0) == sca.stride(0) == sha.stride(0) and gb.stride(0) == scb.stride(0) == shb.stride(0)
    xn = torch.empty_like(x)
    h = torch.empty_like(x)
    _split_launch(x, o, ga, gb, sca, scb, sha, shb, lt, eps, xn, h)
    return xn, h


@res_ln_mod_split.register_fake
def _res_ln_mod_split_fake(x, o, ga, gb, sca, scb, sha, shb, lt, eps):
    return torch.empty_like(x), torch.empty_like(x)


@torch.library.custom_op("blopt::ln_mod_split", mutates_args=())
def ln_mod_split(
    x: torch.Tensor, sca: torch.Tensor, scb: torch.Tensor, sha: torch.Tensor, shb: torch.Tensor, lt: int, eps: float
) -> torch.Tensor:
    x = x.contiguous()
    d = x.shape[2]
    assert all(_mod_ok(t, d) for t in (sca, scb, sha, shb))
    if x.shape[0] > 1:
        assert sca.stride(0) == sha.stride(0) and scb.stride(0) == shb.stride(0)
    h = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    _split_launch(x, None, None, None, sca, scb, sha, shb, lt, eps, None, h)
    return h


@ln_mod_split.register_fake
def _ln_mod_split_fake(x, sca, scb, sha, shb, lt, eps):
    return torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)


FAST_V_COPY = True  # joint v via _copy_rows (PyTorch's strided cat ran ~4-5x below HBM bandwidth)


def _check(src, cos):
    assert src.stride(2) == 1 and src.stride(0) == src.shape[1] * src.stride(1), "src must be token-contiguous"
    assert cos.is_contiguous() and cos.dtype == torch.float32


@torch.library.custom_op("blopt::qk_norm_rope", mutates_args=())
def qk_norm_rope(
    src: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    q_col: int, k_col: int, heads: int, skip: int, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-stream block. src [R, L, C]; cos/sin [R|1, L, D/2] fp32. Returns q [R, L-skip, H, D] (positions
    skip..L-1) and k [R, L, H, D], bf16."""
    _check(src, cos)
    rows, l_src, _ = src.shape
    dim = cos.shape[-1] * 2
    q = src.new_empty((rows, l_src - skip, heads, dim))
    k = src.new_empty((rows, l_src, heads, dim))
    _launch(src, wq, cos, sin, q, l_src - skip, skip, q_col, skip, 0, heads, eps)
    _launch(src, wk, cos, sin, k, l_src, 0, k_col, 0, 0, heads, eps)
    return q, k


@qk_norm_rope.register_fake
def _qk_norm_rope_fake(src, wq, wk, cos, sin, q_col, k_col, heads, skip, eps):
    rows, l_src, _ = src.shape
    dim = cos.shape[-1] * 2
    return src.new_empty((rows, l_src - skip, heads, dim)), src.new_empty((rows, l_src, heads, dim))


@torch.library.custom_op("blopt::last_block_qkv", mutates_args=())
def last_block_qkv(
    kv_txt: torch.Tensor, lin_img: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, heads: int, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Last single-stream block with pruned text rows. kv_txt [R, Lt, 2*H*D] (text k|v only), lin_img [R, N, C]
    (full linear1 of image rows: q|k|v|mlp). Returns image-only q [R, N, H, D] and joint [txt; img] k, v
    [R, Lt+N, H, D]; cos/sin cover the joint positions."""
    _check(kv_txt, cos)
    _check(lin_img, cos)
    rows, lt, _ = kv_txt.shape
    n = lin_img.shape[1]
    dim = cos.shape[-1] * 2
    hd = heads * dim
    q = lin_img.new_empty((rows, n, heads, dim))
    k = lin_img.new_empty((rows, lt + n, heads, dim))
    _launch(lin_img, wq, cos, sin, q, n, 0, 0, lt, 0, heads, eps)
    _launch(kv_txt, wk, cos, sin, k, lt, 0, 0, 0, 0, heads, eps)
    _launch(lin_img, wk, cos, sin, k, n, 0, hd, lt, lt, heads, eps)
    if FAST_V_COPY:
        v = lin_img.new_empty((rows, lt + n, hd))
        _copy_rows(kv_txt, hd, hd, v, lt, 0)
        _copy_rows(lin_img, 2 * hd, hd, v, n, lt)
        return q, k, v.view(rows, lt + n, heads, dim)
    v = torch.cat((kv_txt[..., hd: 2 * hd], lin_img[..., 2 * hd: 3 * hd]), dim=1).view(rows, lt + n, heads, dim)
    return q, k, v


@last_block_qkv.register_fake
def _last_block_qkv_fake(kv_txt, lin_img, wq, wk, cos, sin, heads, eps):
    rows, lt, _ = kv_txt.shape
    n = lin_img.shape[1]
    dim = cos.shape[-1] * 2
    return lin_img.new_empty((rows, n, heads, dim)), lin_img.new_empty((rows, lt + n, heads, dim)), lin_img.new_empty((rows, lt + n, heads, dim))


@torch.library.custom_op("blopt::joint_qkv_norm_rope", mutates_args=())
def joint_qkv_norm_rope(
    txt: torch.Tensor, img: torch.Tensor,
    t_wq: torch.Tensor, t_wk: torch.Tensor, i_wq: torch.Tensor, i_wk: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, heads: int, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Double-stream block. txt [R, Lt, 3*H*D], img [R, N, 3*H*D] qkv projections. Returns the joint
    [txt; img] q, k (normed + RoPE) and v, each [R, Lt+N, H, D] bf16."""
    _check(txt, cos)
    _check(img, cos)
    rows, lt, c3 = txt.shape
    n = img.shape[1]
    dim = cos.shape[-1] * 2
    hd = heads * dim
    q = txt.new_empty((rows, lt + n, heads, dim))
    k = torch.empty_like(q)
    _launch(txt, t_wq, cos, sin, q, lt, 0, 0, 0, 0, heads, eps)
    _launch(txt, t_wk, cos, sin, k, lt, 0, hd, 0, 0, heads, eps)
    _launch(img, i_wq, cos, sin, q, n, 0, 0, lt, lt, heads, eps)
    _launch(img, i_wk, cos, sin, k, n, 0, hd, lt, lt, heads, eps)
    if FAST_V_COPY:
        v = txt.new_empty((rows, lt + n, hd))
        _copy_rows(txt, 2 * hd, hd, v, lt, 0)
        _copy_rows(img, 2 * hd, hd, v, n, lt)
        return q, k, v.view(rows, lt + n, heads, dim)
    v = torch.cat((txt[..., 2 * hd:], img[..., 2 * hd:]), dim=1).view(rows, lt + n, heads, dim)
    return q, k, v


# ---------------------------------------------------------------- attention + SwiGLU written into one linear2 input
try:
    from torch._inductor.runtime.triton_compat import libdevice as _libdevice
except Exception:  # pragma: no cover
    from triton.language.extra import libdevice as _libdevice

try:
    from flash_attn.cute.interface import _flash_attn_fwd as _fa4_fwd
except Exception:  # pragma: no cover
    _fa4_fwd = None


@triton.jit
def _swiglu_into_kernel(
    SRC, OUT, l_count, L_src, src_off, src_stride, col0, out_stride, out_col0,
    HID: tl.constexpr, BLOCK: tl.constexpr,
):
    """OUT[tok, out_col0 + j] = silu(g) * u with g = SRC[src_tok, col0 + j], u = SRC[src_tok, col0 + HID + j];
    same fp32 formula as inductor's fused SwiGLU (x / (1 + exp(-x)) * u, libdevice exp, one bf16 rounding)."""
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    r = pid_t // l_count
    l = pid_t - r * l_count
    src_tok = (r * L_src + l + src_off).to(tl.int64)
    cols = pid_c * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(SRC + src_tok * src_stride + col0 + cols).to(tl.float32)
    u = tl.load(SRC + src_tok * src_stride + col0 + HID + cols).to(tl.float32)
    s = g / (_libdevice.exp(-g) + 1.0)
    tl.store(OUT + pid_t.to(tl.int64) * out_stride + out_col0 + cols, (s * u).to(OUT.dtype.element_ty))


@torch.library.custom_op("blopt::attn_mlp_cat", mutates_args=())
def attn_mlp_cat(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lin: torch.Tensor, mlp_off: int) -> torch.Tensor:
    """Single-stream block linear2 input [b, Lq, H*D + hid] = cat(FA4(q, k, v), SwiGLU(lin MLP cols of rows
    mlp_off..mlp_off+Lq)), written in place: FA4 stores straight into the first H*D columns (strided out view), so
    the attention output is never copied. Bitwise equal to cat((fa4(q,k,v), silu(g) * u))."""
    b, lq, h, d = q.shape
    hs = h * d
    hid = (lin.shape[-1] - 3 * hs) // 2
    buf = q.new_empty((b, lq, hs + hid))
    _fa4_fwd(q, k, v, out=buf[..., :hs].view(b, lq, h, d))
    block = 1024
    assert lin.stride(2) == 1 and lin.stride(0) == lin.shape[1] * lin.stride(1) and hid % block == 0
    _swiglu_into_kernel[(b * lq, hid // block)](
        lin, buf, lq, lin.shape[1], mlp_off, lin.stride(1), 3 * hs, hs + hid, hs, HID=hid, BLOCK=block, num_warps=4,
    )
    return buf


@attn_mlp_cat.register_fake
def _attn_mlp_cat_fake(q, k, v, lin, mlp_off):
    b, lq, h, d = q.shape
    hs = h * d
    hid = (lin.shape[-1] - 3 * hs) // 2
    return q.new_empty((b, lq, hs + hid))


@joint_qkv_norm_rope.register_fake
def _joint_fake(txt, img, t_wq, t_wk, i_wq, i_wk, cos, sin, heads, eps):
    rows, lt, _ = txt.shape
    n = img.shape[1]
    dim = cos.shape[-1] * 2
    shape = (rows, lt + n, heads, dim)
    return txt.new_empty(shape), txt.new_empty(shape), txt.new_empty(shape)
