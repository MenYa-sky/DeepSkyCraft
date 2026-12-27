"""Compare the original one-star solver and the batch solver on synthetic data."""
from __future__ import annotations

import math
from statistics import median
from time import perf_counter

import numpy as np

from deepskycraft.astro_catalog import bailer_jones_distances_pc


def scalar_reference(parallax: float, error: float) -> float:
    """Original EDSD posterior mode for finite inputs within the benchmark range."""
    variance = error ** 2
    roots = np.roots((variance / 1.35, -2 * variance, parallax, -1.0))
    candidates = [root.real for root in roots if abs(root.imag) <= 1e-8 and root.real > 0]

    def score(distance: float) -> float:
        inverse = 1.0 / distance
        return (variance * (2 * math.log(distance) - distance / 1.35)
                + inverse * (parallax - 0.5 * inverse))

    return float(np.clip(1000.0 * max(candidates, key=score), 5.0, 12000.0))


def measure(solver, parallax, error):
    times = []
    for _ in range(5):
        start = perf_counter()
        distances = solver(parallax, error)
        times.append(perf_counter() - start)
    return median(times), distances


def main() -> None:
    rng = np.random.default_rng(2026)
    parallax = rng.uniform(-0.5, 15, 4096)
    error = rng.uniform(0.01, 1.5, parallax.size)

    def individual(p, e):
        return np.array([scalar_reference(float(x), float(y)) for x, y in zip(p, e, strict=True)])

    scalar_time, reference = measure(individual, parallax, error)
    batch_time, actual = measure(bailer_jones_distances_pc, parallax, error)
    np.testing.assert_allclose(actual, reference, rtol=1e-8, atol=1e-7)
    print(f"{parallax.size} simulated stars, median of five runs")
    print(f"Scalar {scalar_time:.4f}s, batch {batch_time:.4f}s, speedup {scalar_time/batch_time:.2f}x")
    print(f"Max absolute difference {np.max(np.abs(actual - reference)):.3g} pc")


if __name__ == "__main__":
    main()
