"""Hopper FLUX.2 [klein] inference with reusable step, layout and VAE graphs."""
from __future__ import annotations

import gc
import time
import types
from contextlib import contextmanager
from typing import Any

import torch
from safetensors.torch import load_file

from . import layout as L
from . import model as M
from .model import (
    BPConfig,
    BudgetPixFlux2,
    DoubleStreamBlock,
    FP32_ONLY,
    PreparedLayout,
    SingleStreamBlock,
    TrunkConfig,
)
from .vae import Flux2VAE, decode_preview

_COMPILED_BLOCKS: dict = {}
_COMPILED_LAYOUT = None


def _compile_blocks(model: BudgetPixFlux2) -> None:
    import torch._dynamo as dynamo

    dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 512)
    if hasattr(dynamo.config, "accumulated_cache_size_limit"):
        dynamo.config.accumulated_cache_size_limit = max(dynamo.config.accumulated_cache_size_limit, 4096)
    for mod in model.modules():
        if isinstance(mod, (DoubleStreamBlock, SingleStreamBlock)):
            key = type(mod)
            if key not in _COMPILED_BLOCKS:
                _COMPILED_BLOCKS[key] = torch.compile(type(mod).forward, dynamic=None)
            mod.forward = types.MethodType(_COMPILED_BLOCKS[key], mod)
            pkey = (key, "packed")
            if pkey not in _COMPILED_BLOCKS:
                _COMPILED_BLOCKS[pkey] = torch.compile(type(mod).forward_packed, dynamic=None)
            mod.forward_packed = types.MethodType(_COMPILED_BLOCKS[pkey], mod)


def _compile_layouts() -> None:
    global _COMPILED_LAYOUT
    if _COMPILED_LAYOUT is None:
        _COMPILED_LAYOUT = torch.compile(L._exact_layout, dynamic=False)
    L.EXACT_LAYOUT_FN = _COMPILED_LAYOUT


@contextmanager
def _blas_library(name: str | None):
    if name is None or not torch.cuda.is_available():
        yield
        return
    prev = torch.backends.cuda.preferred_blas_library()
    if prev == name:
        yield
        return
    torch.backends.cuda.preferred_blas_library(name)
    try:
        yield
    finally:
        torch.backends.cuda.preferred_blas_library(prev)


class BudgetLatentRunner:
    def __init__(
        self,
        base_ckpt_path: str | None,
        distilled_ckpt_path: str | None,
        vae_dir: str,
        device: str = "cuda",
        compile_enabled: bool = True,
    ) -> None:
        self.base_ckpt_path = base_ckpt_path
        self.distilled_ckpt_path = distilled_ckpt_path
        self.vae_dir = vae_dir
        self.device = torch.device(device)
        if L.GRID != 64:
            raise ValueError("Hopper inference requires BP_GRID=64")
        if (self.device.type != "cuda" or not torch.cuda.is_available()
                or torch.cuda.get_device_capability(self.device) != (9, 0)):
            raise RuntimeError("Hopper inference requires a CUDA sm_90 device")
        self.compile_enabled = compile_enabled

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if self.compile_enabled:
            _compile_layouts()

        self.vae = Flux2VAE(vae_dir, device=device)
        self.vae.optimize(compile_decoder=False, channels_last=False)
        self.vae.bf16_preview(compile=self.compile_enabled)

        self.model: BudgetPixFlux2 | None = None
        self.active_family: str | None = None
        self._blas_choice: dict[tuple, str] = {}
        self.use_graphs = self.device.type == "cuda"
        self._graphs: dict[tuple, _StepGraph] = {}
        self._pool = None
        self._layout_graphs: dict = {}
        self._layout_pool = None

    def activate(self, family: str) -> None:
        if family not in ("flux2", "flux2_distilled"):
            raise ValueError(f"Unknown family: {family!r}")
        if self.active_family == family and self.model is not None:
            return
        ckpt_path = self.base_ckpt_path if family == "flux2" else self.distilled_ckpt_path
        if not ckpt_path:
            raise ValueError(f"No checkpoint supplied for {family}")
        if self.model is not None:
            # Swap families IN PLACE: the previous transformer's weights are overwritten (unloaded) and the
            # parameter storage addresses stay fixed, so captured CUDA graphs remain valid for either family.
            model = self.model
            self.active_family = None
            raw_sd = load_file(ckpt_path)
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    v.copy_(raw_sd[k], non_blocking=False)
            del raw_sd
            model.refresh_weight_tables()  # weight-dependent cached tables (IPE), refreshed in place
            gc.collect()
            self.active_family = family
            return

        with torch.device("meta"):
            model = BudgetPixFlux2(TrunkConfig(), BPConfig(grid=L.GRID))
        raw_sd = load_file(ckpt_path)
        names = list(model.state_dict())
        sd = {
            k: raw_sd[k].detach().to(self.device, torch.float32 if k.startswith(FP32_ONLY) else torch.bfloat16)
            for k in names
        }
        model.load_state_dict(sd, strict=True, assign=True)
        model.eval().requires_grad_(False)
        if M.GROUPED_DOUBLE and self.device.type == "cuda":
            for blk in model.double_blocks:
                blk.stack_weights()  # txt/img weights as views of stacked buffers (grouped GEMMs)
            del sd
            torch.cuda.empty_cache()
        if self.compile_enabled:
            _compile_blocks(model)
        self.model = model
        self.active_family = family

    def _require_model(self) -> BudgetPixFlux2:
        if self.model is None:
            raise RuntimeError("Call runner.activate('flux2' | 'flux2_distilled') before inference")
        return self.model

    @torch.inference_mode()
    def prepare_condition(
        self,
        ctx_cond: torch.Tensor,
        ctx_uncond_1: torch.Tensor | None,
        guided: bool,
    ) -> dict[str, Any]:
        model = self._require_model()
        bsz = ctx_cond.shape[0]
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            cond = model.project_text(ctx_cond.to(self.device, dtype=torch.bfloat16))
            uncond = None
            if guided and ctx_uncond_1 is not None:
                u1 = model.project_text(ctx_uncond_1.to(self.device, dtype=torch.bfloat16))
                uncond = u1.expand(bsz, -1, -1).contiguous()
        return {"cond": cond, "uncond": uncond, "text_len": int(cond.shape[1]), "guided": bool(guided)}

    # ------------------------------------------------------------------ static CUDA-graph layout builder
    def _layout_body(self, kind: str, x: torch.Tensor, budget: float, preview_px: int, n: int, repeat: int):
        model = self._require_model()
        if kind == "noise":
            pyr = L.noise_latent_pyramid_s8(x)
        else:
            from . import fast_vae

            prev, fast_vae.USE_GRAPHS = fast_vae.USE_GRAPHS, False  # plain kernels inside the outer capture
            try:
                preview = decode_preview(self.vae, x, preview_px, bf16=PREVIEW_DECODE)
            finally:
                fast_vae.USE_GRAPHS = prev
            pyr = L.pixel_entropy_pyramid_s8(preview)
        active = L.build_exact_budget_layout_s8(pyr, budget)
        return model.static_prepare(active, 512, repeat, n)

    def _graph_layout(self, kind: str, x: torch.Tensor, budget: float, preview_px: int = 0):
        n = L.snap_tokens(budget)
        repeat = 2 if self.active_family == "flux2" else 1
        key = (kind, tuple(x.shape), x.dtype, n, int(preview_px), repeat)
        ent = self._layout_graphs.get(key)
        if ent is None:
            static_in = x.detach().clone()
            cur = torch.cuda.current_stream()
            side = torch.cuda.Stream()
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                self._layout_body(kind, static_in, budget, preview_px, n, repeat)
            cur.wait_stream(side)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._layout_pool):
                out = self._layout_body(kind, static_in, budget, preview_px, n, repeat)
            if self._layout_pool is None:
                self._layout_pool = g.pool()
            ent = (g, static_in, out)
            self._layout_graphs[key] = ent
        g, static_in, out = ent
        static_in.copy_(x)
        g.replay()
        # the returned layout must own its tensors (graph buffers are overwritten by the next relayout)
        p = PreparedLayout(out.layout, _clone_tree(out.pe), None, None, None, out.text_len, out.grid, _clone_tree(out.active))
        p.static = _clone_tree(out.static)
        return p

    def _use_graph_layout(self, x: torch.Tensor, pooled: bool) -> bool:
        return self.use_graphs and GRAPH_LAYOUTS and x.is_cuda and (not pooled or x.shape[0] == 1)

    @torch.inference_mode()
    def build_noise_layout(self, z: torch.Tensor, budget: float, pooled: bool = False) -> Any:
        model = self._require_model()
        if self._use_graph_layout(z, pooled):
            return self._graph_layout("noise", z, budget)
        pyr = L.noise_latent_pyramid_s8(z)
        active = L.build_pooled_budget_layout_s8(pyr, budget) if pooled else L.build_exact_budget_layout_s8(pyr, budget)
        raw = L.pack(active)
        repeat = 2 if self.active_family == "flux2" else 1
        return model.prepare(raw, active, text_len=512, repeat=repeat)

    @torch.inference_mode()
    def build_pixel_layout(self, z0_hat: torch.Tensor, budget: float, preview_px: int, pooled: bool = False) -> Any:
        model = self._require_model()
        if self._use_graph_layout(z0_hat, pooled):
            return self._graph_layout("pixel", z0_hat, budget, preview_px)
        preview = decode_preview(self.vae, z0_hat, preview_px, bf16=POOLED_PREVIEW_DECODE if pooled else PREVIEW_DECODE)
        pyr = L.pixel_entropy_pyramid_s8(preview)
        active = L.build_pooled_budget_layout_s8(pyr, budget) if pooled else L.build_exact_budget_layout_s8(pyr, budget)
        raw = L.pack(active)
        repeat = 2 if self.active_family == "flux2" else 1
        return model.prepare(raw, active, text_len=512, repeat=repeat)

    def layout_from_active(self, active: dict[int, torch.Tensor], guided: bool, text_len: int = 512) -> PreparedLayout:
        model = self._require_model()
        raw = L.pack(active)
        return model.prepare(raw, active, text_len=text_len, repeat=2 if guided else 1)

    def layout_metadata(self, layout: Any) -> dict[str, Any]:
        if not isinstance(layout, PreparedLayout):
            raise TypeError(f"Expected PreparedLayout, got {type(layout)}")
        active = layout.active
        n_tokens = L.count_tokens(active)
        return {"active": active, "n_tokens": n_tokens}

    # ------------------------------------------------------------------ static CUDA-graph step
    def _static_step(self, z, t, cond_state, layout, cfg: float, guided: bool) -> torch.Tensor:
        model = self._require_model()
        bsz = z.shape[0]
        lt = cond_state["text_len"]
        tables = None if layout is None else layout.static
        n = L.N_DENSE if tables is None else tables["n"]
        key = (guided, float(cfg) if guided else 1.0, bsz, n, lt, tables is None, tuple(z.shape))
        entry = self._graphs.get(key)
        if entry is None:
            entry = _StepGraph(self, key, z, t, cond_state, layout, cfg, guided)
            self._graphs[key] = entry
        return entry.run(z, t, cond_state, layout)

    @torch.inference_mode()
    def predict_velocity(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        cond_state: dict[str, Any],
        layout: Any,
        cfg: float,
    ) -> torch.Tensor:
        model = self._require_model()
        cond = cond_state["cond"]
        uncond = cond_state["uncond"]
        guided = cfg != 1.0 and cond_state["uncond"] is not None
        bsz = z.shape[0]
        if layout is not None:
            want = bsz * (2 if guided else 1)
            if layout.layout.batch != want:
                layout = model.prepare(L.pack(layout.active), layout.active, cond_state["text_len"], repeat=2 if guided else 1)
        if (
            self.use_graphs
            and layout is not None
            and layout.static is not None
            and layout.static.get("mode") == "packed"
            and M.PACKED_ATTENTION == "rows"
        ):
            # Pooled (padded) layouts: 1D packed varlen trunk run eagerly with per-row cuDNN attention
            # (B=8 Base is GPU-bound, so graph capture buys nothing here).
            M._ROW_SEGMENTS = layout.static["_host_segments"]
            txt = torch.cat([cond, uncond], dim=0) if guided else cond
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                return model.forward_packed_step(z, t, txt, layout.static, guided, cfg)
        if self.use_graphs and z.is_cuda and (layout is None or layout.static is not None):
            return self._static_step(z, t, cond_state, layout, cfg, guided)
        if layout is not None and layout.embed is None:  # statically prepared layout -> eager reference form
            layout = model.prepare(L.pack(layout.active), layout.active, cond_state["text_len"], repeat=2 if guided else 1)
        n_tok = L.N_DENSE if layout is None else int(layout.layout.length)
        rows = bsz * (2 if guided else 1)
        blas = self._blas_choice.get((self.active_family, n_tok, rows, cond_state["text_len"]))

        with _blas_library(blas), torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            if guided:
                z2 = torch.cat([z, z], dim=0)
                t2 = torch.cat([t, t], dim=0)
                txt2 = torch.cat([cond, uncond], dim=0)
                if layout is None:
                    v2 = model.forward_dense(z2, t2, txt2)
                else:
                    if layout.layout.batch != rows:
                        layout = model.prepare(L.pack(layout.active), layout.active, cond_state["text_len"], repeat=2)
                    v2 = model.forward_prepared(z2, t2, txt2, layout)
                v_c, v_u = v2.chunk(2, dim=0)
                return v_u + cfg * (v_c - v_u)

            if layout is None:
                return model.forward_dense(z, t, cond)
            if layout.layout.batch != bsz:
                layout = model.prepare(L.pack(layout.active), layout.active, cond_state["text_len"], repeat=1)
            return model.forward_prepared(z, t, cond, layout)

    @torch.inference_mode()
    def decode_final(self, z: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(z, bf16="weights").clamp(-1.0, 1.0)

    @torch.inference_mode()
    def generate(self, condition, noise, *, budget=1.0, pooled=False):
        """Run the released Base or Distilled schedule and return decoded images and the final layout."""
        self._require_model()
        guided = self.active_family == "flux2"
        if guided != (condition["uncond"] is not None) or condition["text_len"] != 512:
            raise ValueError("Expected 512 text tokens and unconditional text only for Base")
        if not L.N_MIN / L.N_DENSE <= budget <= 1:
            raise ValueError("budget must be between 1/64 and 1")
        if noise.shape != (len(condition["cond"]), 64, 64, 128):
            raise ValueError("Expected noise [B,64,64,128] matching the prompt batch")
        steps, cfg, every, until, preview = (50, 4.0, 4, 20, 512) if guided else (4, 1.0, 1, 1, 256)
        ts = L.flux2_klein_timesteps(steps, L.N_DENSE)
        z = noise.to(self.device, torch.float32)
        layout = None
        total = 0
        counts = torch.full((len(z),), L.N_DENSE, device=self.device)
        for i, (tc, tn) in enumerate(zip(ts, ts[1:])):
            if budget < 1 and i <= until and i % every == 0:
                if i == 0:
                    layout = self.build_noise_layout(z, budget, pooled)
                else:
                    layout = self.build_pixel_layout(clean, budget, preview, pooled)
                counts = L.count_tokens(layout.active)
            total = total + counts.sum()
            t = torch.full((len(z),), tc, device=self.device, dtype=torch.float32)
            v = self.predict_velocity(z, t, condition, layout, cfg)
            clean = z + (1.0 - tc) * v
            z = z + (tn - tc) * v
        return {"image": self.decode_final(z), "layout": layout.active if layout is not None else None,
                "tokens": float(total) / (len(z) * steps)}

    @torch.inference_mode()
    def warmup_scenario(
        self,
        family: str,
        batch_size: int,
        budget: float,
        pooled: bool,
        guided: bool,
        preview_px: int,
        cond_state: dict[str, Any],
        noise: torch.Tensor,
        steps: int,
    ) -> None:
        self.activate(family)
        cfg = 4.0 if guided else 1.0
        ts = L.flux2_klein_timesteps(50 if family == "flux2" else 4, L.N_DENSE)
        z = noise.clone()
        z0 = z
        lay = None
        rel_every = 4 if family == "flux2" else 1
        rel_until = 20 if family == "flux2" else 1
        n_run = min(steps, len(ts) - 1)
        for i in range(n_run):
            tc, tn = ts[i], ts[i + 1]
            if budget < 1.0 and i % rel_every == 0 and (lay is None or i <= rel_until):
                lay = (
                    self.build_noise_layout(z, budget, pooled=pooled)
                    if i == 0
                    else self.build_pixel_layout(z0, budget, preview_px, pooled=pooled)
                )
            tt = torch.full((batch_size,), tc, device=self.device, dtype=torch.float32)
            v = self.predict_velocity(z, tt, cond_state, lay, cfg=cfg)
            z0 = z + (1.0 - tc) * v
            z = z + (tn - tc) * v
        _ = self.decode_final(z)
        if self.device.type == "cuda":
            torch.cuda.synchronize()


GRAPH_LAYOUTS = True  # exact (non-pooled) noise/pixel layouts built by a captured static-shape graph
# Fixed and pooled layouts use the same BF16 preview decoder.
PREVIEW_DECODE = "weights"
POOLED_PREVIEW_DECODE = "weights"


def _clone_tree(obj):
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, dict):
        return {k: _clone_tree(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return type(obj)(_clone_tree(v) for v in obj)
    return obj


def _alloc_like(obj):
    if isinstance(obj, torch.Tensor):
        return torch.empty_like(obj)
    if isinstance(obj, dict):
        return {k: _alloc_like(v) for k, v in obj.items() if not str(k).startswith("_host")}
    if isinstance(obj, (tuple, list)):
        return type(obj)(_alloc_like(v) for v in obj)
    return obj


def _copy_into(dst, src) -> None:
    if isinstance(dst, torch.Tensor):
        if dst.shape != src.shape:
            raise RuntimeError(f"static table shape mismatch {tuple(dst.shape)} vs {tuple(src.shape)}")
        dst.copy_(src)
    elif isinstance(dst, dict):
        for k, v in dst.items():
            _copy_into(v, src[k])
    elif isinstance(dst, (tuple, list)):
        for d, s in zip(dst, src):
            _copy_into(d, s)
    elif dst != src:
        raise RuntimeError(f"static table constant mismatch {dst!r} vs {src!r}")


class _StepGraph:
    """One captured CUDA graph of a full static-shape predict_velocity step for a fixed
    (guided, cfg, B, n_tokens, text_len) key. Reused across every step and every layout with the same
    token count: per-layout tables are copied into static buffers only when the layout object changes."""

    def __init__(self, runner: BudgetLatentRunner, key, z, t, cond_state, layout, cfg: float, guided: bool):
        model = runner._require_model()
        self.runner, self.key, self.guided, self.cfg = runner, key, guided, float(cfg)
        dev = z.device
        bsz = z.shape[0]
        self.bsz = bsz
        cond = cond_state["cond"]
        rows = bsz * (2 if guided else 1)
        self.z = torch.empty(z.shape, dtype=torch.float32, device=dev)
        self.t = torch.empty((bsz,), dtype=torch.float32, device=dev)
        self.txt = torch.empty((rows,) + tuple(cond.shape[1:]), dtype=cond.dtype, device=dev)
        self.cur_layout = None
        if layout is None:
            gh, gw = z.shape[1], z.shape[2]
            self.pe = model.join_pe(model.text_pe(cond.shape[1], dev), model.grid_pe(gh, gw, dev))
            self.tables = None
        else:
            self.packed = layout.static.get("mode") == "packed"
            # packed tables carry their own (packed) RoPE tables; padded layout.pe is not needed then
            self.pe = None if self.packed else _alloc_like(layout.pe)
            self.tables = _alloc_like(layout.static)
        self.graph = None
        self.out = None

    def _load_layout(self, layout) -> None:
        if layout is None or layout is self.cur_layout:
            return
        if self.pe is not None:
            _copy_into(self.pe, layout.pe)
        _copy_into(self.tables, layout.static)
        self.cur_layout = layout

    def _forward(self) -> torch.Tensor:
        model = self.runner._require_model()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model.forward_static(self.z, self.t, self.txt, self.pe, self.tables, self.guided, self.cfg)

    def _capture(self) -> None:
        cur = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            self._forward()
        cur.wait_stream(side)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.runner._pool):
            self.out = self._forward()
        if self.runner._pool is None:
            self.runner._pool = g.pool()
        self.graph = g

    def run(self, z, t, cond_state, layout) -> torch.Tensor:
        self.z.copy_(z)
        self.t.copy_(t)
        if self.guided:
            b = self.bsz
            self.txt[:b].copy_(cond_state["cond"])
            self.txt[b:].copy_(cond_state["uncond"].expand(b, -1, -1))
        else:
            self.txt.copy_(cond_state["cond"])
        self._load_layout(layout)
        if self.graph is None:
            self._capture()
        self.graph.replay()
        return self.out.clone()
