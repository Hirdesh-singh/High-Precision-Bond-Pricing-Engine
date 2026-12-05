"""Standalone throughput, latency percentile, and memory benchmark for BondPricer."""

from __future__ import annotations

import gc
import random
import time
import tracemalloc
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from src.cashflow import BondTermSheet
from src.conventions import DayCountConvention
from src.pricer import BondPricer

_CONVENTIONS: tuple[DayCountConvention, ...] = (
    DayCountConvention.THIRTY_360_US_ISDA,
    DayCountConvention.ACTUAL_ACTUAL_ICMA,
    DayCountConvention.ACTUAL_360,
)
_FREQUENCIES: tuple[int, ...] = (1, 2, 4, 12)


@dataclass(frozen=True)
class BenchmarkResult:
    """Aggregated performance metrics from a randomized bond pricing benchmark run."""

    iterations: int
    total_elapsed_s: float
    throughput_bonds_per_sec: float
    p50_us: float
    p90_us: float
    p99_us: float
    p999_us: float
    mean_us: float
    memory_current_delta_kb: float
    memory_peak_delta_kb: float


def _build_pricer_pool(pool_size: int, seed: int) -> list[BondPricer]:
    """Build a diverse pool of randomized BondPricer instances."""
    rng = random.Random(seed)
    pool: list[BondPricer] = []
    for _ in range(pool_size):
        issue_year = rng.randint(2020, 2025)
        issue_month = rng.randint(1, 12)
        issue_day = rng.randint(1, 28)
        issue_date = date(issue_year, issue_month, issue_day)
        maturity_date = date(issue_year + rng.randint(1, 30), issue_month, issue_day)

        total_days = (maturity_date - issue_date).days
        settlement_date = issue_date + timedelta(days=rng.randint(0, total_days - 1))

        ts = BondTermSheet(
            face_value=rng.choice((100.0, 1000.0)),
            coupon_rate=round(rng.uniform(0.0, 0.12), 4),
            coupon_frequency=rng.choice(_FREQUENCIES),
            issue_date=issue_date,
            maturity_date=maturity_date,
            day_count_convention=rng.choice(_CONVENTIONS),
        )
        pool.append(BondPricer(ts, settlement_date))
    return pool


def _measure_memory_delta(
    pool: list[BondPricer],
    yields: list[float],
    *,
    use_jit: bool = False,
) -> tuple[float, float]:
    """Measure current and peak memory delta (in KiB) for a pricing batch."""
    gc.collect()
    tracemalloc.start()
    try:
        base_current, _ = tracemalloc.get_traced_memory()
        sink = 0.0
        for pricer, y in zip(pool, yields, strict=True):
            metrics = (
                pricer.calculate_price_metrics_jit(y)
                if use_jit
                else pricer.calculate_price_metrics(y)
            )
            sink += metrics.dirty_price
        _ = sink
        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        current_delta_kb = max(0.0, (current_bytes - base_current) / 1024.0)
        peak_delta_kb = max(0.0, (peak_bytes - base_current) / 1024.0)
        return current_delta_kb, peak_delta_kb
    finally:
        tracemalloc.stop()


def run_benchmark(
    iterations: int = 50_000,
    *,
    pool_size: int = 1_000,
    seed: int = 42,
    use_jit: bool = False,
) -> BenchmarkResult:
    """Execute ``iterations`` randomized bond valuations and compute latency/memory stats."""
    if iterations <= 0:
        raise ValueError(f"iterations must be > 0, got {iterations}")
    if pool_size <= 0:
        raise ValueError(f"pool_size must be > 0, got {pool_size}")

    pool = _build_pricer_pool(pool_size=pool_size, seed=seed)
    rng = random.Random(seed + 1)

    schedule_pairs: list[tuple[BondPricer, float]] = [
        (pool[rng.randrange(pool_size)], rng.uniform(-0.03, 0.25))
        for _ in range(iterations)
    ]

    # Warmup pass to stabilize interpreter, NumPy, and Numba JIT dispatch overhead.
    for pricer, y in schedule_pairs[: min(1_000, iterations)]:
        if use_jit:
            pricer.calculate_price_metrics_jit(y)
        else:
            pricer.calculate_price_metrics(y)

    latencies_ns = np.empty(iterations, dtype=np.int64)
    perf_ns = time.perf_counter_ns
    sink = 0.0

    batch_start_ns = perf_ns()
    if use_jit:
        for idx, (pricer, y) in enumerate(schedule_pairs):
            t0 = perf_ns()
            metrics = pricer.calculate_price_metrics_jit(y)
            t1 = perf_ns()
            latencies_ns[idx] = t1 - t0
            sink += metrics.dirty_price
    else:
        for idx, (pricer, y) in enumerate(schedule_pairs):
            t0 = perf_ns()
            metrics = pricer.calculate_price_metrics(y)
            t1 = perf_ns()
            latencies_ns[idx] = t1 - t0
            sink += metrics.dirty_price
    batch_end_ns = perf_ns()
    _ = sink

    total_elapsed_s = max((batch_end_ns - batch_start_ns) / 1e9, 1e-12)
    throughput = iterations / total_elapsed_s

    latencies_us = latencies_ns.astype(np.float64) / 1_000.0
    p50, p90, p99, p999 = np.percentile(latencies_us, [50.0, 90.0, 99.0, 99.9])
    mean_us = float(np.mean(latencies_us))

    mem_yields = [rng.uniform(-0.03, 0.25) for _ in range(len(pool))]
    current_delta_kb, peak_delta_kb = _measure_memory_delta(
        pool, mem_yields, use_jit=use_jit
    )

    return BenchmarkResult(
        iterations=iterations,
        total_elapsed_s=total_elapsed_s,
        throughput_bonds_per_sec=throughput,
        p50_us=float(p50),
        p90_us=float(p90),
        p99_us=float(p99),
        p999_us=float(p999),
        mean_us=mean_us,
        memory_current_delta_kb=current_delta_kb,
        memory_peak_delta_kb=peak_delta_kb,
    )


def run_jit_benchmark(
    iterations: int = 50_000,
    *,
    pool_size: int = 1_000,
    seed: int = 42,
) -> BenchmarkResult:
    """Execute ``iterations`` randomized bond valuations using the Numba JIT kernel."""
    return run_benchmark(
        iterations=iterations,
        pool_size=pool_size,
        seed=seed,
        use_jit=True,
    )


def format_benchmark_report(
    result: BenchmarkResult,
    *,
    title: str = "BOND PRICING ENGINE BENCHMARK REPORT",
) -> str:
    """Format a BenchmarkResult into a structured ASCII table."""
    lines = [
        "=" * 64,
        title,
        "=" * 64,
        f"{'Iterations':<30}: {result.iterations:,}",
        f"{'Total Elapsed Time':<30}: {result.total_elapsed_s:.4f} s",
        f"{'Throughput':<30}: {result.throughput_bonds_per_sec:,.2f} bonds/sec",
        "-" * 64,
        "Latency Percentiles (microseconds)",
        f"  {'Mean':<28}: {result.mean_us:8.2f} us",
        f"  {'p50':<28}: {result.p50_us:8.2f} us",
        f"  {'p90':<28}: {result.p90_us:8.2f} us",
        f"  {'p99':<28}: {result.p99_us:8.2f} us",
        f"  {'p99.9':<28}: {result.p999_us:8.2f} us",
        "-" * 64,
        "Memory Footprint Delta (tracemalloc)",
        f"  {'Current Delta':<28}: {result.memory_current_delta_kb:8.2f} KiB",
        f"  {'Peak Delta':<28}: {result.memory_peak_delta_kb:8.2f} KiB",
        "=" * 64,
    ]
    return "\n".join(lines)


def main() -> None:
    """Run both standard and JIT-accelerated benchmarks and print results."""
    std_result = run_benchmark()
    print(format_benchmark_report(std_result))
    print()
    jit_result = run_jit_benchmark()
    print(
        format_benchmark_report(
            jit_result,
            title="BOND PRICING ENGINE JIT-ACCELERATED BENCHMARK REPORT",
        )
    )


if __name__ == "__main__":
    main()
