"""Check the 1024px Hopper layouts and sampling schedules without weights or a GPU."""
import sys
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budgetlatent.fast import layout as fast
from budgetlatent.benchmark_hopper import measure
from budgetlatent.tokenization import layout as ref


def check_benchmark_noise():
    noise = torch.randn(2, 64, 64, 128)
    calls = []

    def sample(batch_noise):
        assert batch_noise is noise
        calls.append(len(calls))
        return len(calls)

    with patch("budgetlatent.benchmark_hopper.torch.cuda") as cuda:
        cuda.max_memory_allocated.return_value = 0
        cuda.get_device_name.return_value = "test"
        assert measure(sample, noise, repeats=3) == 4  # warm-up + three timed calls
        assert cuda.synchronize.call_count == 4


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
    check_benchmark_noise()
    check()
