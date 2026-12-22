#!/usr/bin/env python3
"""Thin-film LiNbO₃ in Luxtelligence's LNOI400 PDK: anisotropy at 1550 nm.

Stacks are read from the PDK's LayerStack (https://github.com/Luxtelligence/lxt_pdk_gf)
in a slab region, under its rib waveguide and under a partially etched line
grating. The PDK does not record the crystal cut; this assumes x-cut
(``Oriented("LiNbO3", x_cut(angle))``). The figures show effects only a crystal
produces: (a) p→s conversion by the slab, and (b) a grating's −1 order with
the optic axis across or along the ridges.

Run:  uv run --with lnoi400 python examples/tfln_gdsfactory.py
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import gdsfactory as gf  # noqa: E402
import lnoi400  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hyperbolic_optics import plots  # noqa: E402
from hyperbolic_optics.integrations import gdsfactory as hog  # noqa: E402

OUT = Path(__file__).parent / "output"
WAVELENGTH = 1.55
CUT = hog.x_cut  # assumed: an x-cut film; the PDK does not record the cut


@gf.cell
def grating_on_slab(period_um: float = 1.2, n_periods: int = 12) -> gf.Component:
    """LN ridges of half-period width on LN_RIDGE, over an LN_SLAB region."""
    component = gf.Component()
    component.add_ref(
        hog.line_grating(period_um=period_um, fill=0.5, n_periods=n_periods, layer="LN_RIDGE")
    )
    size = period_um * n_periods
    component.add_polygon(
        [(-5.0, -5.0), (size + 5.0, -5.0), (size + 5.0, 25.0), (-5.0, 25.0)], layer="LN_SLAB"
    )
    return component


def main():
    OUT.mkdir(exist_ok=True)
    lnoi400.PDK.activate()
    layer_stack = lnoi400.PDK.layer_stack

    # The PDK's own rib waveguide, read at its centre and beside the ridge.
    rib = lnoi400.PDK.get_component("straight_rwg1000")
    x_mid = rib.dbbox().center().x
    for label, y in (("centre", 0.0), ("beside the ridge", 3.0)):
        column = hog.vertical_stack(rib, layer_stack, (x_mid, y), {"ln": hog.Oriented("LiNbO3")})
        layers = ", ".join(f"{layer.name} {layer.thickness_um:g} µm" for layer in column.layers)
        print(f"straight_rwg1000, {label}: {layers} | {column.exit}")

    # --- (a): the slab region, beside the grating -----------------------------
    cell = grating_on_slab()
    in_slab = (-2.0, 10.0)
    azimuths = np.linspace(0.0, 180.0, 121)
    angles = np.linspace(0.0, 75.0, 121)
    materials = {"ln": hog.Oriented("LiNbO3", CUT(0.0))}
    slab, planar = hog.simulate_stack(
        cell, layer_stack, in_slab, [WAVELENGTH], angles, azimuths, materials=materials
    )
    conversion = planar.R[0, :, :, 1, 0]  # [angle, azimuth], p in -> s out

    # --- (b): the grating, etched into the PDK stack, for two orientations ----
    # at 30°, the −1 order propagates in air once |sin 30° − λ/Λ| < 1, i.e. Λ > 1.03 µm;
    # the fringes are Fabry–Pérot in the PDK's thick oxides (converged at 25 orders)
    periods = np.linspace(1.05, 2.0, 381)
    first_order = {}
    for label, axis in (("axis across the ridges", 0.0), ("axis along the ridges", 90.0)):
        oriented = {"ln": hog.Oriented("LiNbO3", CUT(axis))}
        curve = []
        for period in periods:
            _, stack, response = hog.simulate_grating(
                grating_on_slab(period_um=float(period)), "LN_RIDGE", layer_stack,
                [WAVELENGTH], [30.0], max_order=12, materials=oriented,
            )  # fmt: skip
            # unpolarized: the mean over p and s in, summed over the outgoing pair
            curve.append(float(response.R[0, 0, response.order(-1)].sum() / 2))
        first_order[label] = curve
    print("grating stack:", [(layer.name, layer.thickness_um) for layer in stack.layers])

    # --- figures --------------------------------------------------------------
    plots.CONFIG["PLOT"]["SAVE_PATH"] = OUT
    plots.plot_map(azimuths, angles, conversion, r"Optic-axis rotation ($^\circ$)",
                   ylabel=r"Angle of incidence ($^\circ$)", colorbar_label="p→s reflectance",
                   vmax=0.002, cmap="PuRd", save_name="tfln_slab_conversion")  # fmt: skip

    fig, ax = plots.styled_axes("b")
    for (label, curve), shade in zip(first_order.items(), (0.85, 0.5), strict=True):
        ax.plot(periods, curve, color=plt.get_cmap("PuRd")(shade), linewidth=2, label=label)
    ax.set_xlabel(r"Grating period ($\mu$m)")
    ax.set_ylabel(r"$-1$ order reflected at 30$^\circ$")
    ax.legend(frameon=False, fontsize=14, loc="upper right")
    fig.savefig(OUT / "tfln_grating.png", dpi=300, bbox_inches="tight")
    print("slab column:", [(layer.name, layer.thickness_um) for layer in slab.layers], slab.exit)
    peak = np.unravel_index(np.argmax(conversion), conversion.shape)
    print(f"max p→s conversion {conversion.max():.4f} at {angles[peak[0]]:.0f}°, "
          f"axis rotated {azimuths[peak[1]]:.0f}°")  # fmt: skip
    print(f"Figures: {OUT}/tfln_slab_conversion.png, tfln_grating.png")


if __name__ == "__main__":
    main()
