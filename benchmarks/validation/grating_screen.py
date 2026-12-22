"""Compare shared and independent section solves at equal precision and order."""

import argparse
from time import perf_counter

import jax
import numpy as np

from hyperbolic_optics.vector_grating import solve, solve_fills

from .butt_joint import grids


def benchmark(repeats=3):
    lead = grids(0.04, (4.0, 4.0))[0]
    etched = lead.copy()
    etched[53:] = 1.45**2 * np.eye(3)
    args = (lead, etched, 1.55, (0.04, 0.04), (4, 6))
    kwargs = dict(
        periods=6, period_um=0.8, medium=1.45, monitor_row=75, absorber_um=0.92, padding_samples=60
    )
    fills = (0.375, 0.5, 0.625)

    def separate():
        return [solve(*args, **kwargs, fill=f) for f in fills]

    def shared():
        return solve_fills(*args, **kwargs, fills=fills)

    times = {separate: [], shared: []}
    values = {}
    with jax.enable_x64():
        for i in range(repeats + 1):
            for method in (shared, separate) if i % 2 else (separate, shared):
                start = perf_counter()
                values[method] = method()
                times[method].append(perf_counter() - start)
            for a, b in zip(values[separate], values[shared], strict=True):
                for field in ("reflected", "transmitted", "electric", "magnetic"):
                    np.testing.assert_allclose(
                        getattr(a, field), getattr(b, field), rtol=1e-9, atol=1e-8
                    )
    for method, samples in times.items():
        print(method.__name__, "seconds", samples, "warm median", np.median(samples[1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    benchmark(**vars(parser.parse_args()))
