# FLUX.2 [klein] 4B inference on Hopper

Complete the [standard setup](../README.md#-usage) and install the optional
packages in `requirements-hopper.txt` in an environment with CUDA-enabled PyTorch.
Keep the matching Triton supplied by your PyTorch distribution. The FA4 and
Quack versions matter: this backend calls their low-level interfaces. Tested on
GH200 (sm_90), Python 3.12, PyTorch 2.15.0a0 (NVIDIA 26.10), CUDA 13.4 and
Triton 3.8. The kernels were developed with Avocado and run without it.

```bash
export BP_GRID=64
ckpt=BudgetAny/BudgetLatent-FLUX.2-klein-4B
python scripts/inference/sample.py --ckpt "$ckpt" --prompts 'A red fox in snow' \
    --budget 0.1 --hopper --benchmark-runs 5 --out samples/hopper
python scripts/inference/sample.py --ckpt "$ckpt" --prompts 'A red fox in snow' \
    --budget 0.1 --fast --benchmark-runs 5 --out samples/fast
python tests/compare_hopper.py samples/fast/p00_b010.png samples/hopper/p00_b010.png
python scripts/inference/sample.py --ckpt BudgetAny/BudgetLatent-FLUX.2-klein-base-4B \
    --prompts 'A red fox in snow' 'A city skyline' --budget 0.5 --hopper --pooled --overlay
```

The Hopper path uses the released 1024 × 1024 text-to-image checkpoints,
512 text tokens, pixel previews and BF16 decode. Base runs 50 Euler steps
with guidance 4 and refreshes every four steps through step 20. Distilled runs
four unguided steps with a refresh at step 1. Both start with a noise layout.
Budgets range from 1/64 to 1. `--pooled` shares tokens across prompts, so a
prompt's output may depend on its batch. Use the standard path for FLUX 3,
editing, non-default schedules, other resolutions or deterministic settings.

With `from budgetlatent.fast import BudgetLatentRunner`, construct
`BudgetLatentRunner(base_ckpt_path, distilled_ckpt_path, vae_dir)` using resolved
local paths. Pass `None` for the unused checkpoint. Call `activate("flux2")` or
`activate("flux2_distilled")`, then `prepare_condition(ctx, empty, guided)` on
the encoder outputs (one empty prompt for Base, `None` for Distilled) and
`generate(condition, noise, budget=0.5)` with noise `[B,64,64,128]`.
Use one worker per GPU and run calls sequentially: the runner reuses CUDA graph
buffers and configures process-wide TF32 and compiler settings. The first call
can take minutes to compile. Fixed shapes use replayable step and layout graphs;
pooled execution packs variable lengths. A fused channels-last decoder handles
previews and the final image.

## Checks and timing

`BP_GRID=64 python tests/test_hopper.py` checks token counts, tiling, fixed
layout parity and the two schedules on CPU. For the two Distilled commands
above, use an idle GPU. Both discard a full warm-up call and measure the median
of five synchronized wall times, including final decode. Both modes generate
initial noise once from the same seed and copy it to the GPU before timing.
Loading, text encoding, projection and PNG writing are excluded. Peak memory is PyTorch allocated
memory during sampling. On one GH200, batch 1, seed 42, 409 image tokens:

| Backend | ms/image | Peak GiB |
| --- | ---: | ---: |
| `--fast` | 116.7 | 8.98 |
| `--hopper` | 67.7 | 7.81 |

The two saved 8-bit RGB images had PSNR 27.18 dB in this run. `--fast` tunes
kernel selection at startup, so numbers and outputs can vary across processes.
Different accumulation orders and BF16 rounding can also affect layout selection.
These observations cover one prompt and one batch size.
