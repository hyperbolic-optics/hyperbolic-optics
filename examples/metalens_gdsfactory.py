#!/usr/bin/env python3
"""A geometric-phase metalens of TiO₂ nanofins: unit cell → lens → GDS → re-simulation.

An ideal half-wave fin turned by θ gives circular light the phase 2θ, but only
if the lattice turns with it. Here the fin turns in a fixed 325 nm lattice:
converged (``--max-order 16``) it converts 0.86 at 0° and about 0.675 near 45°.
The script picks the fin, builds its 48-angle library from 13 solves by
symmetry, designs an f = 30 µm lens from it (angular spectrum, local
periodicity), and writes, reads back and re-simulates the GDS.

Run:  uv run --extra gdsfactory python examples/metalens_gdsfactory.py
"""

import argparse
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import gdsfactory as gf  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hyperbolic_optics import metasurfaces as ms  # noqa: E402
from hyperbolic_optics import plots, rcwa2d  # noqa: E402
from hyperbolic_optics.integrations import gdsfactory as hog  # noqa: E402

OUT = Path(__file__).parent / "output"
WAVELENGTH, PITCH, HEIGHT = 0.66, 0.325, 0.6
N_TIO2, N_GLASS = 2.4, 1.46
RADIUS, FOCAL = 10.0, 30.0
LATTICE = rcwa2d.Lattice.square(PITCH)
LEFT, RIGHT = np.array([1, 1j]) / np.sqrt(2), np.array([1, -1j]) / np.sqrt(2)
ANGLES = np.linspace(0.0, np.pi, 48, endpoint=False)


def fin(dims) -> hog.VerticalStack:
    """A TiO₂ fin ``(length, width)`` along x, on glass (light from the glass side)."""
    outline = (rcwa2d.rectangle((0.0, 0.0), dims),)
    layer = hog.StackLayer(HEIGHT, N_TIO2**2, background=1.0, polygons=outline, name="fin")
    return hog.VerticalStack((layer,), incident=N_GLASS**2, exit=1.0)


def library(cell_of, parameters, max_order=(8, 8)):
    """Jones matrices ``[P, 2, 2]`` of ``cell_of(p)`` for each ``p``."""
    return np.asarray(ms.cell_library(lambda p: hog.cell_layers(cell_of(p), WAVELENGTH),
                                      parameters, LATTICE, WAVELENGTH, N_GLASS**2, 1.0,
                                      max_order, batch_size=1))  # fmt: skip


def converted(t):
    """The field converted to the opposite handedness, ``a†·t·p``."""
    return np.einsum("i,...ij,j->...", np.conj(RIGHT), t, LEFT)


def angle_library(dims, max_order):
    """48 angles from 13 solves, using this rectangle/square lattice's symmetries."""
    reduced = library(lambda a: hog.turned(fin(dims), a), ANGLES[:13], (max_order, max_order))
    quarter_turn, mirror = np.array([[0.0, -1.0], [1.0, 0.0]]), np.diag([1.0, -1.0])
    full = []
    for k in range(len(ANGLES)):
        index, transform = k % 24, np.eye(2)
        if index > 12:
            index, transform = 24 - index, quarter_turn @ mirror
        if k >= 24:
            transform = quarter_turn @ transform
        full.append(transform @ reduced[index] @ transform.T)
    return np.stack(full)


def spot(sites, values):
    """Focal-plane cut, its FWHM, and the power within 1.5 FWHM of the peak."""
    coords, field = ms.sample_grid(sites, values, PITCH, pad=4)
    _, aperture = ms.sample_grid(sites, np.ones(len(sites)), PITCH, pad=4)
    intensity = np.abs(np.asarray(ms.focus(coords, coords, field, WAVELENGTH, FOCAL))) ** 2
    i, j = np.unravel_index(intensity.argmax(), intensity.shape)
    fine = np.linspace(coords[i] - 2, coords[i] + 2, 4001)
    cut = intensity[:, j]
    fwhm = np.ptp(fine[np.interp(fine, coords, cut) >= cut.max() / 2])
    x, y = np.meshgrid(coords - coords[i], coords - coords[j], indexing="ij")
    power = intensity[np.hypot(x, y) <= 1.5 * fwhm].sum()
    efficiency = power / (np.sum(np.abs(np.asarray(aperture)) ** 2) * N_GLASS)
    return coords - coords[i], cut, fwhm, efficiency


def main(max_order=8):
    OUT.mkdir(exist_ok=True)
    gf.gpdk.PDK.activate()

    # 1. fin: the best conversion at the worst of 0° and 45° in the lattice
    lengths, widths = np.linspace(0.20, 0.30, 6), np.linspace(0.07, 0.17, 6)
    dims = np.array([(length, width) for length in lengths for width in widths])
    t0 = time.perf_counter()
    at = {deg: np.abs(converted(library(lambda d, a=np.radians(deg): hog.turned(fin(d), a),
                                        dims, (3, 3)))) ** 2 / N_GLASS
          for deg in (0, 45)}  # fmt: skip
    worst = np.minimum(at[0], at[45]).reshape(len(lengths), len(widths))
    best = int(np.argmax(worst))
    fin_dims = tuple(float(v) for v in dims[best])
    print(f"Fin scan: {2 * len(dims)} RCWA solves in {time.perf_counter() - t0:.0f} s; "
          f"{fin_dims[0] * 1e3:.0f} × {fin_dims[1] * 1e3:.0f} nm converts "
          f"{at[0][best]:.3f} at 0° and {at[45][best]:.3f} at 45°")  # fmt: skip

    # 2. the angle library: the real turned fin, and the ideal rotation
    angles = ANGLES
    order = (max_order, max_order)
    real = angle_library(fin_dims, max_order)  # [48, 2, 2]
    print(
        f"Angle library: {(2 * max_order + 1) ** 2} harmonics; "
        "repeat with higher --max-order to check convergence."
    )
    ideal = np.asarray(ms.geometric_phase_jones(real[0], angles))
    efficiencies = np.abs(converted(real)) ** 2 / N_GLASS
    print(
        f"  turned in its lattice it converts {efficiencies.min():.3f}–"
        f"{efficiencies.max():.3f}; the ideal rotator {efficiencies[0]:.3f} at every angle"
    )

    # 3. lens: each site's angle chosen from the real library
    sites = ms.square_sites(RADIUS, PITCH)
    phase = np.asarray(ms.lens_phase(sites[:, 0], sites[:, 1], FOCAL, WAVELENGTH))
    indices, realised = ms.choose_cells(phase, real, polarization=LEFT, analyzer=RIGHT)
    x_real, cut_real, fwhm, efficiency = spot(sites, realised)
    ideal_field = converted(real[0]) * np.exp(1j * phase)  # every fin the ideal rotator
    x_ideal, cut_ideal, _, efficiency_ideal = spot(sites, ideal_field)
    airy = 0.51 * WAVELENGTH / np.sin(np.arctan(RADIUS / FOCAL))
    print(f"\nLens: {len(sites)} fins, f = {FOCAL:.0f} µm; FWHM {fwhm * 1e3:.0f} nm "
          f"(diffraction limit {airy * 1e3:.0f} nm); scalar local-periodicity efficiency "
          f"{efficiency:.4f}, "
          f"against {efficiency_ideal:.4f} if every fin were the ideal rotator")  # fmt: skip

    # 4. GDS: one fin cell, a turned reference per site; read back and re-simulated
    component = hog.metasurface_component(sites, [fin(fin_dims)] * len(sites), [(1, 0)],
                                          (LATTICE.a1, LATTICE.a2), angles[indices])  # fmt: skip
    gds = OUT / "metalens.gds"
    component.write_gds(gds)
    read_sites, read_cells, _ = hog.read_metasurface(gf.import_gds(gds))
    probe = np.arange(0, len(read_cells), len(read_cells) // 5)
    resolved = np.stack(
        [library(lambda _, c=read_cells[k]: c, np.zeros(1), order)[0] for k in probe]
    )
    nearest = [int(np.argmin(np.hypot(*(sites - read_sites[k]).T))) for k in probe]
    mismatch = np.abs(resolved - real[indices[nearest]]).max()
    print(f"\nWritten {gds.name}: {len(component.insts)} references to "
          f"{component.info['n_cells']} fin cell. Read back, {len(probe)} sites re-simulated "
          f"from the GDS match the library to {mismatch:.1e}")  # fmt: skip

    dark, light = plt.get_cmap("PuRd")(0.85), plt.get_cmap("PuRd")(0.5)
    fig, ax = plots.styled_axes("a")
    ax.plot(np.degrees(angles), efficiencies, color=dark, linewidth=2, label="in a fixed lattice")
    ax.plot(np.degrees(angles), np.abs(converted(ideal)) ** 2 / N_GLASS, color=light,
            linewidth=2, linestyle="--", label="ideal rotator")  # fmt: skip
    ax.set_xlabel(r"Fin angle ($^\circ$)")
    ax.set_ylabel("Converted power")
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, fontsize=14, loc="lower right")
    fig.savefig(OUT / "metalens_conversion.png", dpi=300, bbox_inches="tight")

    fig, ax = plots.styled_axes("b")
    near_real, near_ideal = np.abs(x_real) < 3, np.abs(x_ideal) < 3
    ax.axvspan(-airy / 2, airy / 2, color="0.92", linewidth=0, label="diffraction limit")
    ax.plot(x_ideal[near_ideal], cut_ideal[near_ideal] / cut_ideal.max(), color=light,
            linewidth=2, linestyle="--", label="ideal rotators")  # fmt: skip
    ax.plot(x_real[near_real], cut_real[near_real] / cut_ideal.max(), color=dark, linewidth=2,
            label="from the library")  # fmt: skip
    ax.set_xlabel(r"$x$ in the focal plane ($\mu$m)")
    ax.set_ylabel("Intensity (ideal peak = 1)")
    ax.legend(frameon=False, fontsize=14, loc="upper right")
    fig.savefig(OUT / "metalens_focus.png", dpi=300, bbox_inches="tight")
    print(f"\nFigures: {OUT}/metalens_conversion.png, metalens_focus.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-order", type=int, default=8, help="Fourier order on each lattice axis"
    )
    main(parser.parse_args().max_order)
