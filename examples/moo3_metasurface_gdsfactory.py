#!/usr/bin/env python3
"""A hyperbolic α-MoO₃ metasurface polarization converter: design → GDS → re-simulation.

    air | MoO₃ ellipses in air | KBr spacer | gold | Si

Ellipse radii and rotation, the crystal's in-plane rotation and both
thicknesses are optimised for cross-polarized reflectance R_ps over
880–920 cm⁻¹ (2D RCWA, gradients through MoO₃'s dispersion). The design is
drawn, written to GDS, read back through a LayerStack and re-simulated at
higher order, so what is checked is what would be fabricated.

Run:  uv run --extra gdsfactory python examples/moo3_metasurface_gdsfactory.py
"""

import argparse
import json
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import gdsfactory as gf  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from gdsfactory.technology import LayerLevel, LayerStack, LogicalLayer  # noqa: E402

from hyperbolic_optics import plots, rcwa2d  # noqa: E402
from hyperbolic_optics.batching import mean_value_and_grad  # noqa: E402
from hyperbolic_optics.convergence import refine  # noqa: E402
from hyperbolic_optics.integrations import gdsfactory as hog  # noqa: E402

OUT = Path(__file__).parent / "output"
PERIOD = 4.0  # µm; subwavelength (λ ≈ 11 µm), so only the zeroth order leaves
BAND = np.linspace(880.0, 920.0, 5)  # cm⁻¹, where MoO₃ is in-plane hyperbolic
LAYER = (1, 0)
DESIGN_ORDER = (4, 4)  # 81 harmonics while optimising; checked at two higher orders below
EPS_KBR, EPS_SI = 2.31, 11.7  # transparent here


def gold(wavelength_um):
    """Drude gold, ω_p ≈ 7.28e4 cm⁻¹, γ ≈ 215 cm⁻¹ (Ordal et al.); approximate."""
    w = 1e4 / wavelength_um
    return 1.0 - 7.28e4**2 / (w**2 + 1j * 215.0 * w)


BOUNDS = {  # parameter: (low, high)
    "a_um": (0.3, 1.9),  # ellipse semi-axes: the cell is 4 µm, so they stay apart
    "b_um": (0.3, 1.9),
    "ellipse_rad": (-np.pi / 2, np.pi / 2),
    "crystal_deg": (0.0, 90.0),
    "moo3_um": (0.1, 1.5),
    "spacer_um": (0.2, 3.0),
}


DESIGN_ATOL = {"R_ps": 0.01, **dict.fromkeys(BOUNDS, 0.05)}


def physical(raw):
    return {k: lo + (hi - lo) * jax.nn.sigmoid(raw[k]) for k, (lo, hi) in BOUNDS.items()}


def unconstrained(values):
    return {k: jnp.log((values[k] - lo) / (hi - values[k])) for k, (lo, hi) in BOUNDS.items()}


def ellipse(p, n_vertices=48):
    return rcwa2d.ellipse(
        (PERIOD / 2, PERIOD / 2), (p["a_um"], p["b_um"]), n_vertices, p["ellipse_rad"]
    )


def moo3(p):
    return hog.Oriented("MoO3", (0.0, 0.0, p["crystal_deg"]))


def reflectance(p, wavenumbers, max_order=DESIGN_ORDER, cell=None):
    """Zeroth-order R ``[F, out, in]`` at normal incidence (p = x, s = y)."""
    wavelengths = 1e4 / jnp.asarray(wavenumbers)  # [F]
    cell = cell or hog.UnitCell((PERIOD, PERIOD), (ellipse(p),))
    stack = [
        hog.StackLayer(p["moo3_um"], moo3(p), background=1.0),
        hog.StackLayer(p["spacer_um"], EPS_KBR),
        hog.StackLayer(0.2, gold),
    ]
    layers = hog.crossed_grating_layers(cell, stack, wavelengths)
    result = rcwa2d.solve_crossed_grating(
        layers, cell.period_um, wavelengths, 0.0, 1.0, EPS_SI, max_order
    )
    zeroth = int(np.flatnonzero((np.asarray(result.orders) == 0).all(axis=1))[0])
    return result.R[..., zeroth, :, :]


def check_design(design, orders):
    """Compare spectra and mean-power slopes per unit of normalized parameter range."""

    def evaluate(order):
        def objective(params):
            powers = reflectance(params, BAND, max_order=order)[:, 1, 0]
            return powers.mean(), powers

        (_, powers), slopes = jax.jit(jax.value_and_grad(objective, has_aux=True))(design)
        return {
            "R_ps": powers,
            **{key: slopes[key] * (high - low) for key, (low, high) in BOUNDS.items()},
        }

    return refine(evaluate, orders, atol=DESIGN_ATOL)


def optimise(start, steps=100, rate=0.06, max_order=DESIGN_ORDER, *, chunk_size=None):
    def spectrum(raw, band):
        return reflectance(physical(raw), band, max_order=max_order)[:, 1, 0]

    if chunk_size is None:
        step_fn = jax.jit(jax.value_and_grad(lambda raw: spectrum(raw, BAND).mean()))
    else:
        step_fn = jax.jit(
            lambda raw: mean_value_and_grad(spectrum, raw, BAND, chunk_size=chunk_size)
        )
    raw = unconstrained(start)
    first = {k: jnp.zeros(()) for k in raw}
    second = {k: jnp.zeros(()) for k in raw}
    history = []
    for step in range(1, steps + 1):
        value, grad = step_fn(raw)
        history.append(float(value))
        for k in raw:  # Adam, ascending
            first[k] = 0.9 * first[k] + 0.1 * grad[k]
            second[k] = 0.999 * second[k] + 0.001 * grad[k] ** 2
            m_hat, v_hat = first[k] / (1 - 0.9**step), second[k] / (1 - 0.999**step)
            raw[k] = raw[k] + rate * m_hat / (jnp.sqrt(v_hat) + 1e-12)
    return {k: float(v) for k, v in physical(raw).items()}, history


def layer_stack(design):
    """The PDK-side description: WAFER films, MoO₃ on LAYER, Si as the exit."""
    wafer = LogicalLayer(layer=gf.get_layer("WAFER"))
    spacer, film = design["spacer_um"], design["moo3_um"]
    return LayerStack(
        layers={
            "substrate": LayerLevel(
                layer=wafer, zmin=-1.2, thickness=1.0, material="si", mesh_order=10
            ),
            "mirror": LayerLevel(
                layer=wafer, zmin=-0.2, thickness=0.2, material="gold", mesh_order=5
            ),
            "spacer": LayerLevel(
                layer=wafer, zmin=0.0, thickness=spacer, material="kbr", mesh_order=5
            ),
            "moo3": LayerLevel(
                layer=LogicalLayer(layer=LAYER),
                zmin=spacer,
                thickness=film,
                material="moo3",
                mesh_order=1,
            ),  # fmt: skip
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument(
        "--retry-steps",
        type=int,
        default=0,
        help="Extra Adam steps at order 5 if the design fails refinement",
    )
    parser.add_argument("--chunk-size", type=int, help="Wavenumbers per Adam gradient block")
    args = parser.parse_args()
    if args.chunk_size is not None and args.chunk_size < 1:
        parser.error("Use a positive chunk size")
    if args.steps < 1 or args.retry_steps < 0:
        parser.error("Use positive steps and nonnegative retry steps")
    OUT.mkdir(exist_ok=True)
    gf.gpdk.PDK.activate()
    start = {
        "a_um": 1.2, "b_um": 0.8, "ellipse_rad": 0.0, "crystal_deg": 20.0,
        "moo3_um": 0.5, "spacer_um": 1.5,
    }  # fmt: skip

    t0 = time.perf_counter()
    design, history = optimise(start, steps=args.steps, chunk_size=args.chunk_size)
    candidates = [design]
    checks = [check_design(design, [DESIGN_ORDER, (5, 5), (6, 6)])]
    if not checks[-1].converged and args.retry_steps:
        print("Unresolved design. Restarting Adam at 121 harmonics.")
        design, _ = optimise(
            design, steps=args.retry_steps, max_order=(5, 5), chunk_size=args.chunk_size
        )
        candidates.append(design)
        checks.append(check_design(design, [(5, 5), (6, 6), (7, 7)]))
    print("Design spectrum and normalized slope spreads", checks[-1].history[-1].changes)
    if not checks[-1].converged:
        print("UNRESOLVED design. Exporting for diagnostics only.")
    print(f"Optimised in {time.perf_counter() - t0:.0f} s ({len(history)} initial steps, "
          f"{(2 * DESIGN_ORDER[0] + 1) ** 2} harmonics):")  # fmt: skip
    for k, v in design.items():
        print(f"  {k:12s} {start[k]:.3f} → {v:.4f}")
    print(f"  Starting mean R_ps over {BAND[0]:.0f}–{BAND[-1]:.0f} cm⁻¹: {history[0]:.4f}")
    aligned = dict(design, crystal_deg=0.0, ellipse_rad=0.0)
    aligned_ps = float(reflectance(aligned, BAND)[:, 1, 0].mean())
    print(f"  with crystal and ellipse along x/y: {aligned_ps:.1e}")
    turned = dict(design, ellipse_rad=0.0)
    ellipse_only = dict(design, crystal_deg=0.0)
    print(f"  ellipse along x, crystal as designed: "
          f"{float(reflectance(turned, BAND)[:, 1, 0].mean()):.4f}; "
          f"crystal along x, ellipse as designed: "
          f"{float(reflectance(ellipse_only, BAND)[:, 1, 0].mean()):.1e}")  # fmt: skip

    # --- to GDS and back ---------------------------------------------------
    polygon = tuple(map(tuple, np.asarray(ellipse(design, 64)).tolist()))
    component = hog.periodic_array((PERIOD, PERIOD), (polygon,), (15, 15), layer=LAYER)
    gds = OUT / "moo3_metasurface.gds"
    component.write_gds(gds)
    component.delete()  # read the GDS back as itself, not as the cell in memory
    layout = gf.import_gds(gds)
    materials = {"moo3": moo3(design), "kbr": EPS_KBR, "gold": gold, "si": EPS_SI}
    tech = layer_stack(design)

    wavenumbers = np.linspace(850.0, 960.0, 45)
    fabricated, column, coarse = hog.simulate_crossed_grating(
        layout, LAYER, tech, 1e4 / wavenumbers, [0.0], max_order=DESIGN_ORDER,
        materials=materials,
    )  # fmt: skip
    print(f"\nWritten {gds.name}; read back {fabricated.n_cells[0]} × {fabricated.n_cells[1]} "
          f"cells, period {fabricated.period_um}, "
          f"{len(fabricated.polygons[0])}-vertex ellipse")  # fmt: skip
    print("  stack from the LayerStack:",
          [(layer.name, round(layer.thickness_um, 4)) for layer in column.layers])  # fmt: skip
    tolerance = DESIGN_ATOL["R_ps"]
    from_gds = coarse.R[:, 0, coarse.order(0, 0)]
    model = np.asarray(reflectance(design, wavenumbers))
    layout_delta = np.abs(model[:, 1, 0] - from_gds[:, 1, 0])
    layout_worst = int(layout_delta.argmax())
    layout_passed = bool(layout_delta.max() <= tolerance)
    print(
        f"  Largest model-to-layout R_ps change {layout_delta[layout_worst]:.4f} "
        f"at {wavenumbers[layout_worst]:g} cm⁻¹."
    )
    fine_wavenumbers = np.union1d(wavenumbers[::4], np.append(BAND, wavenumbers[layout_worst]))
    coarse_indices = np.searchsorted(wavenumbers, fine_wavenumbers)
    np.testing.assert_array_equal(wavenumbers[coarse_indices], fine_wavenumbers)

    def evaluate(order):
        if order == DESIGN_ORDER:
            return {"R_ps": from_gds[coarse_indices, 1, 0]}
        powers = []
        for w in fine_wavenumbers:  # limit memory at high orders
            _, _, response = hog.simulate_crossed_grating(
                layout, LAYER, tech, [1e4 / w], [0.0], max_order=order, materials=materials
            )
            powers.append(response.R[0, 0, response.order(0, 0), 1, 0])
        return {"R_ps": np.asarray(powers)}

    report = refine(evaluate, [DESIGN_ORDER, (5, 5), (7, 7)], atol={"R_ps": tolerance})
    final = report.history[-1]
    fine = final.values["R_ps"]
    spread = np.ptp([step.values["R_ps"] for step in report.history], axis=0)
    worst = int(spread.argmax())
    summary = {
        "optimizer_chunk_size": args.chunk_size,
        "design": design,
        "max_layout_delta_at_design_order": float(layout_delta.max()),
        "layout_within_tolerance": layout_passed,
        "layout_comparison": {
            "max_order": DESIGN_ORDER,
            "worst_cm_inv": float(wavenumbers[layout_worst]),
            "wavenumber_cm_inv": wavenumbers.tolist(),
            "model_R_ps": model[:, 1, 0].tolist(),
            "gds_R_ps": from_gds[:, 1, 0].tolist(),
        },
        "converged": report.converged and checks[-1].converged and layout_passed,
        "gds_spectrum_converged": report.converged,
        "design_atol": DESIGN_ATOL,
        "design_band_cm_inv": BAND.tolist(),
        "design_checks": [
            {
                "converged": check.converged,
                "design": candidate,
                "runs": [
                    {
                        "max_order": step.order,
                        "R_ps": step.values["R_ps"].tolist(),
                        "normalized_slopes": {k: float(step.values[k]) for k in BOUNDS},
                    }
                    for step in check.history
                ],
                "spreads": check.history[-1].changes,
            }
            for candidate, check in zip(candidates, checks, strict=True)
        ],
        "atol": tolerance,
        "wavenumber_cm_inv": fine_wavenumbers.tolist(),
        "R_ps_spread": spread.tolist(),
        "runs": [
            {"max_order": step.order, "R_ps": step.values["R_ps"].tolist()}
            for step in report.history
        ],
    }
    (OUT / "moo3_convergence.json").write_text(json.dumps(summary, indent=2) + "\n")
    status = "within tolerance" if report.converged else "UNRESOLVED, refine further"
    print(
        f"  GDS Fourier check {status}. Largest R_ps spread {spread[worst]:.4f} "
        f"at {fine_wavenumbers[worst]:g} cm⁻¹."
    )
    band_indices = np.searchsorted(wavenumbers, BAND)
    print(
        f"  Mean R_ps at the five design frequencies, 81 harmonics. "
        f"Model {model[band_indices, 1, 0].mean():.4f}, "
        f"GDS {from_gds[band_indices, 1, 0].mean():.4f}, "
        f"GDS at 225 harmonics {fine[np.searchsorted(fine_wavenumbers, BAND)].mean():.4f}"
    )

    # --- figures ----------------------------------------------------------
    dark, light = plt.get_cmap("PuRd")(0.85), plt.get_cmap("PuRd")(0.5)
    fig, ax = plots.styled_axes("a")
    ax.axvspan(BAND[0], BAND[-1], color="0.92", linewidth=0)
    ax.plot(wavenumbers, model[:, 1, 0], color=dark, linewidth=2, label=r"$R_{ps}$, design")
    ax.plot(wavenumbers, from_gds[:, 1, 0], color=light, linewidth=2, linestyle="--",
            label=r"$R_{ps}$, from the GDS")  # fmt: skip
    ax.plot(fine_wavenumbers, fine, linestyle="none", marker="o", markersize=6,
            markerfacecolor="none", color=dark, label="225 harmonics")  # fmt: skip
    ax.plot(wavenumbers, from_gds[:, 0, 0], color="0.55", linewidth=1.5, label=r"$R_{pp}$")
    ax.set_ylim(0, 1.1)
    ax.set_xlabel(r"$\omega/2\pi c$ (cm$^{-1}$)")
    ax.set_ylabel("Reflectance")
    ax.legend(frameon=False, fontsize=13, loc="lower center")
    fig.savefig(OUT / "moo3_metasurface_spectra.png", dpi=300, bbox_inches="tight")

    fig, ax = plots.styled_axes("b", figsize=(5.5, 5))
    polygons = layout.get_polygons_points(layers=[LAYER])[gf.get_layer(LAYER)]
    for shape in polygons:
        if shape[:, 0].max() < 3 * PERIOD and shape[:, 1].max() < 3 * PERIOD:
            ax.fill(shape[:, 0], shape[:, 1], color=light, linewidth=0)
    angle = np.radians(design["crystal_deg"])
    centre = np.array([PERIOD * 1.5, PERIOD * 1.5])
    for label, direction in (
        (r"$\varepsilon_x<0$", (np.cos(angle), np.sin(angle))),
        (r"$\varepsilon_y$", (-np.sin(angle), np.cos(angle))),
    ):
        tip = centre + 1.4 * np.array(direction)
        ax.annotate("", xy=tip, xytext=centre, arrowprops={"arrowstyle": "->", "linewidth": 1.6})
        ax.text(*(tip + 0.25 * np.array(direction)), label, fontsize=14, ha="center", va="center")
    ax.set_aspect("equal")
    ax.set_xlim(0, 3 * PERIOD)
    ax.set_ylim(0, 3 * PERIOD)
    ax.set_xlabel(r"$x$ ($\mu$m)")
    ax.set_ylabel(r"$y$ ($\mu$m)")
    fig.savefig(OUT / "moo3_metasurface_layout.png", dpi=300, bbox_inches="tight")
    print(f"\nFigures: {OUT}/moo3_metasurface_spectra.png, moo3_metasurface_layout.png")


if __name__ == "__main__":
    main()
