"""Sampling at a token budget: Iris-360 dev's own 50 Euler steps, each on fewer tokens.

The budget is the average share of tokens per step. The last few steps run on all tokens, because that is where fine
detail appears; the earlier ones share what is left of the budget. The layout is chosen from the noise at first and
renewed at fixed steps from a decoded preview of the panorama so far.
"""
import math

import torch

from .layout import (ALL_TOKENS, COLS, MIN_TOKENS, ROWS, choose_tokens, detail_of_noise, detail_of_picture, make_layout,
                     token_count)

STEPS = 50
SHIFT = math.exp(3.0)                               # of Iris-360's noise schedule
RENEW_LAYOUT_AT = (0, 4, 8, 12, 16, 20, 24, 32, 40)
FULL_PREVIEW_FROM = 24                              # before this step, half-size previews are enough
FULL_STEPS = 0.3                                    # the steps on all tokens at the end, as a share of budget x 50


def schedule():
    """51 times from 0 (noise) to 1 (clean)."""
    sigma = [1 - i / STEPS for i in range(STEPS + 1)]
    return [1 - SHIFT * s / (1 + (SHIFT - 1) * s) for s in sigma]


def tokens_per_step(budget):
    """How many tokens each of the 50 steps runs on."""
    if token_count(budget) == ALL_TOKENS:
        return [ALL_TOKENS] * STEPS
    full = int(FULL_STEPS * budget * STEPS + 0.5 + 1e-9)
    rest = (token_count(budget) * STEPS - full * ALL_TOKENS) / (STEPS - full)
    return [token_count(max(rest, MIN_TOKENS) / ALL_TOKENS)] * (STEPS - full) + [ALL_TOKENS] * full


def bf16(x):
    return x.to(torch.bfloat16).float()


def model_time(t):
    """Iris-360's pipeline keeps latents and times in bf16. Which panorama a seed gives depends on that rounding."""
    sigma = bf16(bf16(torch.tensor(1000 * (1 - t))) / 1000)
    return 1 - float(bf16(1000 * sigma)) / 1000


def noise(seed):
    generator = torch.Generator("cpu").manual_seed(seed)
    return torch.randn((ROWS, COLS, 128), generator=generator)[None]


@torch.inference_mode()
def sample(model, vae, text, budget=1.0, seed=0, progress=None):
    """text: from model.project_text. progress: called with (step, tokens) after every step.
    Returns the latents of the panorama and the last layout (None at 100 %)."""
    device = text.device
    z = estimate = bf16(noise(seed).to(device))
    times, layout, last_layout = schedule(), None, None
    for i, n in enumerate(tokens_per_step(budget)):
        if n == ALL_TOKENS:
            layout = None
        elif i in RENEW_LAYOUT_AT:
            if i == 0:
                detail = detail_of_noise(z)
            else:
                half = i < FULL_PREVIEW_FROM
                detail = detail_of_picture(vae.decode(estimate, bf16="weights", downscale=2 if half else 1), half)
            layout = last_layout = make_layout(choose_tokens(detail, n), device)
        t = torch.full((1,), model_time(times[i]), device=device)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            v = bf16(model(z, t, text, layout))
        estimate = z + (1 - times[i]) * v
        z = bf16(z + (times[i + 1] - times[i]) * v)
        if progress:
            progress(i + 1, n)
    return z, last_layout
