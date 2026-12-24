"""Report PSNR of paired RGB outputs from the standard and Hopper sampling commands."""
import argparse
import math

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("hopper")
    args = parser.parse_args()
    ref, got = [np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) for p in (args.reference, args.hopper)]
    if ref.shape != got.shape:
        parser.error("the two images must have matching dimensions")
    mse = np.mean((ref - got) ** 2)
    psnr = math.inf if mse == 0 else 10 * math.log10(255**2 / mse)
    print(f"RGB PSNR: {psnr:.2f} dB")


if __name__ == "__main__":
    main()
