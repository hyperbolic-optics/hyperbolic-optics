"""Absorber sensitivity for a finite-width anisotropic grating."""

import argparse

import jax
import numpy as np

from hyperbolic_optics.coupling import fiber_slice
from hyperbolic_optics.vector_grating import solve

from .butt_joint import grids


def simulate(
    width, height, n, m, absorber, padding=0, fill=0.5, *, refinement=1, integrate_cells=False
):
    if not isinstance(refinement, int) or refinement < 1 or refinement % 2 != 1:
        raise ValueError("Use odd refinement to preserve the monitor height")
    h = 0.04 / refinement
    lead = grids(h, (width, height))[0]
    y, z = [(np.arange(round(d / h)) + 0.5) * h - d / 2 for d in (width, height)]
    etched = lead.copy()
    etched[z > 0.12] = 1.45**2 * np.eye(3)
    s = solve(
        lead,
        etched,
        1.55,
        (h, h),
        (n, m),
        periods=6,
        period_um=0.8,
        fill=fill,
        monitor_row=int(np.argmin(abs(z - 1.02))),
        medium=1.45,
        absorber_um=absorber,
        padding_samples=padding,
        integrate_cells=integrate_cells,
    )
    return s, y


def run(width, height, n, m, absorber, padding=0, *, refinement=1, integrate_cells=False):
    s, y = simulate(
        width,
        height,
        n,
        m,
        absorber,
        padding,
        refinement=refinement,
        integrate_cells=integrate_cells,
    )
    beam = fiber_slice(np.hypot(s.x - 2.4, y[:, None]), 1.55, 1.0, 1.52, 1.44)[..., None] * [
        0.0,
        1.0,
    ]
    p = s.project(beam)
    print(
        width,
        height,
        n,
        m,
        absorber,
        padding,
        refinement,
        integrate_cells,
        s.neff[:2],
        abs(s.reflected[0]) ** 2,
        abs(s.transmitted[0]) ** 2,
        p.upward,
        p.downward,
        p.coupled,
        flush=True,
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cells", action="store_true", help="Compare pixel integration with center sampling"
    )
    if parser.parse_args().cells:
        for refinement in (1, 3):
            for integrated in (False, True):
                run(4.0, 4.0, 6, 10, 0.92, 60, refinement=refinement, integrate_cells=integrated)
        for n, m in [(7, 11), (8, 12), (9, 13)]:
            run(4.0, 4.0, n, m, 0.92, 60, integrate_cells=True)
        raise SystemExit
    for pad in [30, 60, 120, 240]:
        run(4.0, 4.0, 4, 6, 0.92, pad)
    for n, m in [(4, 6), (5, 8), (6, 10)]:
        for a in (0, 0.92):
            run(4.0, 4.0, n, m, a)
    for args in [(5.6, 4.0, 8, 10, 0.92), (4.0, 4.8, 6, 12, 1.24), (5.6, 4.8, 8, 12, 1.24)]:
        run(*args)
