import time
import torch


def bench_func(fn, num_steps=100, num_warmup_steps=10):
    """Benchmark a callable: warmup then measure latency and peak memory.

    Returns (avg_latency_ms, peak_memory_mb).
    """
    # warmup
    for _ in range(num_warmup_steps):
        fn()
    torch.cuda.synchronize()

    # reset peak memory tracker
    torch.cuda.reset_peak_memory_stats()

    # measured runs
    t0 = time.perf_counter()
    for _ in range(num_steps):
        fn()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / num_steps * 1000  # ms

    peak_memory = torch.cuda.max_memory_allocated() / 1024 / 1024  # MB

    return elapsed, peak_memory
