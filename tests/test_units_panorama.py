"""CPU checks of the panorama model (budgetlatent/panorama) on a tiny random network:

  layouts    exactly the tokens asked for, every cell covered once, small tokens where the detail is
  budgets    50 steps whose average is the budget, the last ones on all tokens
  model      all tokens at 16 px: exactly the plain transformer; mixed sizes: finite, and 16 px tokens keep its prediction
  sampler    runs end to end at a budget and gives the same panorama for the same seed
  seam       the decoded panorama closes
  prompts    the template, with and without people

    python tests/test_units_panorama.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from budgetlatent.models.flux2_trunk import Flux2Trunk, TrunkConfig
from budgetlatent.panorama import iris360, layout as L, sampling as S
from budgetlatent.panorama.model import BudgetLatentIris360

TINY = TrunkConfig(context_in_dim=96, hidden_size=64, num_heads=2, axes_dim=(8, 8, 8, 8), depth=1, depth_single_blocks=1)


class ToyDecoder:
    """A picture from the first latent channels, instead of the real decoder."""

    def decode(self, z, bf16=False, downscale=1):
        x = F.interpolate(z[..., :3].permute(0, 3, 1, 2).float(), scale_factor=16, mode="bilinear")
        return F.avg_pool2d(x, downscale) if downscale > 1 else x


def check(name, ok):
    assert ok, name
    print(f"  ok  {name}")


def tiny_model():
    torch.manual_seed(0)
    return BudgetLatentIris360(TINY, width=32, heads=2, hidden=48).eval().requires_grad_(False)


def test_layouts():
    print("[layouts]")
    picture = torch.zeros(1, 3, 1600, 3232)
    picture[..., 1616:] = torch.rand(1, 3, 1600, 1616) * 2 - 1                    # flat on the left, noisy on the right
    detail = L.detail_of_picture(picture)
    for budget in (0.02, 0.1, 0.33, 0.5, 0.9, 1.0):
        n = L.token_count(budget)
        layout = L.make_layout(L.choose_tokens(detail, n))
        check(f"{budget:.0%}: exactly {n} tokens that cover every cell once",
              len(layout) == n and int((layout.side ** 2).sum()) == L.ALL_TOKENS and int(layout.cell_side.min()) >= 1
              and torch.equal(layout.slot.unique(), torch.arange(n)))
    side = L.make_layout(L.choose_tokens(detail, L.token_count(0.5))).cell_side.float()
    check("small tokens where the detail is", side[:96, 112:200].mean() < 2 < 6 < side[:96, :96].mean())


def test_budgets():
    print("[budgets]")
    for budget in (0.1, 0.2, 0.5, 0.9):
        n = S.tokens_per_step(budget)
        check(f"{budget:.0%}: 50 steps with the budget as their average, {n.count(L.ALL_TOKENS)} of them on all tokens",
              len(n) == 50 and abs(sum(n) / 50 / L.ALL_TOKENS - budget) < 2e-4 and n == sorted(n))
    check("100 %: all tokens at every step", S.tokens_per_step(1.0) == [L.ALL_TOKENS] * 50)
    t = S.schedule()
    check("the schedule goes from noise to clean", t[0] == 0 and t[-1] == 1 and t == sorted(t))


@torch.inference_mode()
def test_model():
    print("[model]")
    model, z, t = tiny_model(), S.noise(0), torch.tensor([0.4])
    text = model.project_text(torch.randn(1, 20, 96))
    trunk = Flux2Trunk(TINY).eval()
    trunk.load_state_dict({k: v for k, v in model.state_dict().items() if k in trunk.state_dict()})
    everything = model(z, t, text)
    plain = trunk.forward_dense(z, t, text, ctx_projected=True)
    check("all tokens: exactly the plain transformer", torch.equal(everything, plain))
    layout = L.make_layout(L.choose_tokens(L.detail_of_noise(z), L.token_count(0.3)))
    encoded = model.pyramid.encode(z, 1 - t, layout)
    base = torch.randn(1, len(layout), 128)
    out = model.pyramid.decode(encoded, torch.randn(1, len(layout), 64), base, z, 1 - t, layout)
    small = layout.cell_side == 1
    check("16 px tokens keep the transformer's own prediction", torch.equal(out[0][small], base[0, layout.slot][small]))
    mixed = model(z, t, text, layout)
    check("30 %: a finite prediction for every cell", mixed.shape == everything.shape and bool(mixed.isfinite().all()))


def test_sampler():
    print("[sampler]")
    steps, renew = S.STEPS, S.RENEW_LAYOUT_AT
    S.STEPS, S.RENEW_LAYOUT_AT = 6, (0, 2, 4)                                     # a short run, for the test only
    try:
        model = tiny_model()
        text = model.project_text(torch.randn(1, 20, 96))
        (a, layout), (b, _) = (S.sample(model, ToyDecoder(), text, budget=0.2, seed=3) for _ in range(2))
    finally:
        S.STEPS, S.RENEW_LAYOUT_AT = steps, renew
    check("a panorama at 20 %, twice the same", bool(a.isfinite().all()) and torch.equal(a, b))
    check("on the tokens of the budget", len(layout) == L.token_count(0.2))
    x = iris360.decode_panorama(ToyDecoder(), a)
    check("3200 x 1600", tuple(x.shape) == (1, 3, 1600, 3200))


def test_seam():
    print("[seam]")
    ring = torch.randn(1, 100, 200, 128)
    x = iris360.decode_panorama(ToyDecoder(), torch.cat((ring, ring[:, :, :2]), dim=2))
    inside = (x[..., 1:] - x[..., :-1]).abs().mean()
    check("the edges meet", (x[..., 0] - x[..., -1]).abs().mean() < 1.5 * inside)


def test_prompts():
    print("[prompts]")
    f = iris360.prompt_template
    check("template", f("a park") == "A seamless 360-degree equirectangular panorama of a park. No people are present anywhere in "
          "the space, with continuous left-right wrap, a stable horizon, natural lighting, and detailed textures.")
    check("with people", "No people" not in f("a busy square", people=True))
    check("not applied twice", f(f("a park")) == f("a park"))


if __name__ == "__main__":
    torch.set_num_threads(min(8, torch.get_num_threads()))
    for test in (test_layouts, test_budgets, test_model, test_sampler, test_seam, test_prompts):
        test()
    print("panorama: all checks passed")
