#!/usr/bin/env python3
"""α-MoO₃ discs on gold from a gdsfactory layout: absorption that follows the crystal.

    air | MoO₃ discs (300 nm, 0.7 µm across, 1 µm pitch) | KBr 0.5 µm | gold

α-MoO₃ is hyperbolic in the plane between 820 and 972 cm⁻¹ (ε_x < 0 < ε_y).
The discs are drawn as a gdsfactory array and solved through a LayerStack
(2D RCWA, gold as the substrate). At normal incidence, reflectance against the
polarization angle shows a disc resonance only for light along [100]. The
discs are round: turn the crystal by 45° on the same layout (a → b) and the
absorption turns with it.

Run:  uv run --extra gdsfactory python examples/moo3_disc_array_gdsfactory.py
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import gdsfactory as gf  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from gdsfactory.technology import LayerLevel, LayerStack, LogicalLayer  # noqa: E402

from hyperbolic_optics import plots, rcwa2d  # noqa: E402
from hyperbolic_optics.integrations import gdsfactory as hog  # noqa: E402

OUT = Path(__file__).parent / "output"
FREQUENCIES = np.linspace(850.0, 1000.0, 121)  # cm⁻¹, clear of the 820 cm⁻¹ phonon pole
ANGLES = np.linspace(0.0, 180.0, 181)  # polarization angle from the layout's x axis, degrees
MAX_ORDER = (5, 5)  # 121 harmonics: the band holds its position; its depth moves by ~0.05 to 361


def gold(wavelength_um):
    """Drude gold (ω_p = 72 500 cm⁻¹, γ = 216 cm⁻¹)."""
    w = 1e4 / wavelength_um
    return 1 - 72500.0**2 / (w**2 + 216j * w)


def reflectance(r):
    """``R[frequency, angle]`` for linear polarization, from Jones ``r[F, out, in]``."""
    phi = np.radians(ANGLES)
    incident = np.stack([np.cos(phi), np.sin(phi)])  # [in, angle]
    return np.sum(np.abs(np.einsum("foi,ia->foa", r, incident)) ** 2, axis=1)


def main():
    OUT.mkdir(exist_ok=True)
    gf.gpdk.PDK.activate()
    wafer = LogicalLayer(layer=gf.get_layer("WAFER"))
    layer_stack = LayerStack(layers={
        "gold": LayerLevel(layer=wafer, zmin=-0.7, thickness=0.2, material="au", mesh_order=3),
        "spacer": LayerLevel(layer=wafer, zmin=-0.5, thickness=0.5, material="kbr", mesh_order=2),
        "moo3": LayerLevel(layer=LogicalLayer(layer=(2, 0)), zmin=0.0, thickness=0.3,
                           material="moo3", mesh_order=1),
    })  # fmt: skip

    disc = tuple(map(tuple, np.asarray(rcwa2d.ellipse((0.5, 0.5), (0.35, 0.35), 48)).tolist()))
    array = hog.periodic_array(period_um=(1.0, 1.0), polygons=(disc,), n_cells=(10, 10),
                               layer=(2, 0))  # fmt: skip
    plots.CONFIG["PLOT"]["SAVE_PATH"] = OUT
    for turn, label in ((0.0, "a"), (45.0, "b")):
        materials = {"au": gold, "kbr": 1.52**2, "moo3": hog.Oriented("MoO3", (0.0, 0.0, turn))}
        _, _, response = hog.simulate_crossed_grating(
            array, (2, 0), layer_stack, 1e4 / FREQUENCIES, [0.0], max_order=MAX_ORDER,
            materials=materials,
        )  # fmt: skip
        r = response.r[:, 0, response.order(0, 0)]  # [frequency, out, in], 0 = x, 1 = y
        plots.plot_map(ANGLES, FREQUENCIES, reflectance(r), r"Polarization angle ($^\circ$)",
                       title=f"[100] at {turn:.0f}$^\\circ$", label=label,
                       save_name=f"moo3_discs_{turn:.0f}deg")  # fmt: skip
    print(f"Figures: {OUT}/moo3_discs_0deg.png, moo3_discs_45deg.png")


if __name__ == "__main__":
    main()
