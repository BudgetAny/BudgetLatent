"""Check the 1024px Hopper layouts and sampling schedules without weights or a GPU."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budgetlatent.fast import layout as fast
from budgetlatent.tokenization import layout as ref


def check():
    assert fast.GRID == ref.GRID == 64, "run with BP_GRID=64"
    torch.manual_seed(42)
    noise = torch.randn(3, 64, 64, 128)
    noise[0].zero_()
    pyr = ref.noise_latent_pyramid_s8(noise)
    for budget in (1, 0.5, 0.1, 1 / 64):
        expected = ref.build_exact_budget_layout_s8(pyr, budget)
        fixed = fast.build_exact_budget_layout_s8(pyr, budget)
        pooled = fast.build_pooled_budget_layout_s8(pyr, budget)
        for s in fast.SCALES:
            assert torch.equal(fixed[s], expected[s]), (budget, s)
        coverage = sum(mask.int().repeat_interleave(s, 1).repeat_interleave(s, 2) for s, mask in pooled.items())
        assert (coverage == 1).all()
        counts = fast.count_tokens(pooled)
        assert counts.sum() == len(noise) * ref.snap_tokens(budget)
        if budget == 0.5:
            assert counts[0] < counts[1]
    for steps in (4, 50):
        times = fast.flux2_klein_timesteps(steps)
        assert len(times) == steps + 1 and times[0] == 0 and times[-1] == 1
        assert all(a < b for a, b in zip(times, times[1:]))
    print("Hopper layouts and schedules passed")


if __name__ == "__main__":
    check()
