"""Frozen FLUX.2 VAE decoder wrapper (AutoencoderKLFlux2) for preview and final 1024x1024 decode.

Derived from BudgetAny/BudgetLatent (`budgetlatent/encoders/vae.py`, MIT License).
"""
from __future__ import annotations

import copy
import os

import torch
import torch.nn as nn

FAST_DECODER = True  # fused channels_last Triton-GN decoder (fast_vae.FastDecoder) for preview + final decode


class Flux2VAE(nn.Module):
    def __init__(self, path: str, device: str = "cpu", chunk: int | None = None):
        super().__init__()
        from diffusers import AutoencoderKLFlux2

        sub = os.path.join(path, "vae") if os.path.isdir(os.path.join(path, "vae")) else path
        self.vae = AutoencoderKLFlux2.from_pretrained(sub, torch_dtype=torch.float32).eval().requires_grad_(False)
        eps = self.vae.config.batch_norm_eps
        self.register_buffer("mean", self.vae.bn.running_mean.detach().float().view(1, -1, 1, 1).clone(), persistent=False)
        self.register_buffer(
            "std",
            torch.sqrt(self.vae.bn.running_var.detach().float().view(1, -1, 1, 1) + eps).clone(),
            persistent=False,
        )
        self.chunk, self.memory_format = chunk, torch.contiguous_format
        self.preview = None
        self.to(device)

    def optimize(self, compile_decoder: bool = False, channels_last: bool = True):
        torch.backends.cudnn.benchmark = False
        if channels_last:
            self.memory_format = torch.channels_last
            self.vae.to(memory_format=torch.channels_last)
        if compile_decoder and not getattr(self, "_compiled", False):
            self.vae.decoder = torch.compile(self.vae.decoder, dynamic=False)
            self._compiled = True
        return self

    def bf16_preview(self, compile: bool = False):
        if self.preview is None:
            dec = getattr(self.vae.decoder, "_orig_mod", self.vae.decoder)
            pq = self.vae.post_quant_conv
            if FAST_DECODER and torch.cuda.is_available() and next(dec.parameters()).is_cuda:
                try:
                    from .fast_vae import FastDecoder

                    self.preview = FastDecoder(pq, dec, torch.bfloat16)
                    return self
                except NotImplementedError:
                    self.preview = None
            mods = [m for m in (pq, dec) if m is not None]
            self.preview = nn.Sequential(*copy.deepcopy(mods)).to(torch.bfloat16).to(memory_format=self.memory_format)
            if compile:
                import torch._dynamo as dynamo

                dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 64)
                self.preview = torch.compile(self.preview, dynamic=False)
        return self

    def _chunk(self, side_px: int) -> int:
        return self.chunk or max(1, int(4 * (512 * 512) // (side_px * side_px)))

    @torch.no_grad()
    def decode(self, z: torch.Tensor, bf16: bool | str = False, downscale: int = 1) -> torch.Tensor:
        z = z.float().permute(0, 3, 1, 2) * self.std + self.mean
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)
        if downscale > 1:
            z = torch.nn.functional.avg_pool2d(z, int(downscale))
        z = z.contiguous(memory_format=self.memory_format)
        n = self._chunk(8 * z.shape[-1])
        if bf16 == "weights" and self.preview is not None and z.is_cuda:
            with torch.autocast(device_type=z.device.type, enabled=False):
                return torch.cat([self.preview(part).float() for part in z.to(torch.bfloat16).split(n)])
        with torch.autocast(device_type=z.device.type, dtype=torch.bfloat16, enabled=bool(bf16) and z.is_cuda):
            return torch.cat([self.vae.decode(part).sample.float() for part in z.split(n)])


def decode_preview(vae: Flux2VAE, z0_hat: torch.Tensor, side_px: int, bf16: bool | str = "weights") -> torch.Tensor:
    full = 16 * z0_hat.shape[1]
    factor = max(1, full // int(side_px))
    if factor == 1:
        return vae.decode(z0_hat, bf16=bf16)
    small = vae.decode(z0_hat, bf16=bf16, downscale=factor)
    return torch.nn.functional.interpolate(small, size=(full, full), mode="bilinear", align_corners=False)
