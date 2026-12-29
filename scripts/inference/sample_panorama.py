"""Make 360-degree panoramas (3200 x 1600) with BudgetLatent-Iris-360-dev at one or more token budgets.

    python scripts/inference/sample_panorama.py --prompts "a quiet alpine lake at dawn, a wooden pier" --budget 1.0 0.5 0.2

The first run downloads the weights (18 GB) and Iris-360's text encoder and image decoder (17 GB). Every panorama takes 50
steps; the budget is the average share of the 20,200 tokens per step. It peaks at 45 GiB of GPU memory.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))    # the repository root

from budgetlatent.panorama.pipeline import BASE, WEIGHTS, PanoramaPipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", nargs="+", required=True, help="one or more descriptions of a place")
    ap.add_argument("--budget", type=float, nargs="+", default=[1.0], help="share of the tokens, 0.1 to 1.0; one or more")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--people", action="store_true",
                    help="allow people (by default the prompt template says that nobody is there)")
    ap.add_argument("--fast", action="store_true",
                    help="compile the model: a few minutes once, then faster; for more than a few panoramas")
    ap.add_argument("--overlay", action="store_true",
                    help="also save each panorama with its last mixed token layout drawn on top "
                         "(green 16 px, yellow 32 px, blue 64 px, purple 128 px)")
    ap.add_argument("--out", default="samples_panorama", help="output folder")
    ap.add_argument("--ckpt", default=WEIGHTS, help="Hugging Face repository or local file of the weights")
    ap.add_argument("--base", default=BASE, help="Hugging Face repository or local folder of Iris-360")
    a = ap.parse_args()
    if any(not 0.1 <= b <= 1 for b in a.budget):
        ap.error("--budget must be between 0.1 and 1.0")

    from budgetlatent.panorama.layout import draw_layout
    pipe = PanoramaPipeline.from_pretrained(a.ckpt, a.base, compile=a.fast)
    texts = [pipe.encode(p, a.people) for p in a.prompts]
    pipe.free_text_encoder()
    os.makedirs(a.out, exist_ok=True)
    if a.fast:
        print("compiling ...", flush=True)
        for b in sorted({min(a.budget), max(a.budget)}):
            pipe(texts[0], b)
    for budget in a.budget:
        for i, text in enumerate(texts):
            start = time.time()
            image = pipe(text, budget, a.seed)
            seconds = time.time() - start
            path = os.path.join(a.out, f"{i:02d}_budget{round(100 * budget):03d}.png")
            image.save(path)
            if a.overlay:
                draw_layout(image, pipe.layout).save(path.replace(".png", "_layout.png"))
            print(f"{path}: {budget:.0%} of the tokens, {seconds:.1f} s", flush=True)


if __name__ == "__main__":
    main()
