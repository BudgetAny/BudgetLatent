"""Optional steady-state measurement around a complete sampler call."""
import statistics
import time

import torch


def measure(sample, noise, repeats):
    """Reuse the same device-resident initial noise for warm-up and every measured batch."""
    if repeats < 1:
        raise ValueError("--benchmark-runs must be positive")
    batch, device = len(noise), noise.device
    sample(noise)  # compilation, graph capture and allocator warm-up
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    elapsed = []
    for i in range(repeats):
        start = time.perf_counter()
        result = sample(noise)
        torch.cuda.synchronize(device)
        elapsed.append((time.perf_counter() - start) / batch)
        if i + 1 < repeats:
            del result
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    print(f"B={batch}, median {statistics.median(elapsed):.4f} s/item over {repeats} batches, "
          f"peak allocated {peak:.2f} GiB ({torch.cuda.get_device_name(device)}, torch {torch.__version__})")
    return result
