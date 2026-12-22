#!/usr/bin/env python3
"""Prism coupling to calcite's surface phonon polaritons, as a SAX circuit.

    KRS-5 prism | air gap (d) | x-cut calcite, 100 µm | air

In calcite's ordinary Reststrahlen band (ε_o < 0 < ε_e), a TM wave across the
optic axis binds to the surface as a polariton; along the axis the crystal is
hyperbolic. Each element is a planar SAX model sharing ``wl`` and ``kx``. The
script checks the circuit against the whole stack, maps the polariton dip,
shows p→s conversion with the axis turned, and tunes the gap to critical
coupling by gradient descent through the circuit.

Run:  uv run --with sax python examples/sax_otto_calcite.py
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
import sax  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402

from hyperbolic_optics import bcm, dispersion, plots  # noqa: E402
from hyperbolic_optics.integrations import sax as hsax  # noqa: E402

OUT = Path(__file__).parent / "output"
EPS_PRISM = 2.37**2  # KRS-5, transparent here
CALCITE_UM = 100.0
ACROSS, OBLIQUE = 90.0, 60.0  # optic-axis azimuth from the plane of incidence, degrees


def calcite(azimuth_deg):
    """x-cut: the optic axis in the surface, ``azimuth_deg`` from the plane of incidence."""
    rotation = bcm.rotation_matrix(0.0, np.radians(90.0), np.radians(azimuth_deg))
    return lambda wl: bcm.rotate_tensor(dispersion.at_wavelength("Calcite", wl), rotation)


def otto(azimuth_deg=0.0, backend="default"):
    """The circuit: prism face → gap (thickness a setting) → calcite sample."""

    def gap(wl=6.8, kx=0.0, gap_um=2.0):
        return hsax.planar_model([(1.0, gap_um)], 1.0, 1.0)(wl=wl, kx=kx)

    models = {
        "prism": hsax.planar_model([], EPS_PRISM, 1.0),
        "gap": gap,
        "sample": hsax.planar_model([(calcite(azimuth_deg), CALCITE_UM)], 1.0, 1.0),
    }
    netlist = {
        "instances": {"prism": "prism", "gap": "gap", "sample": "sample"},
        "connections": {"prism,bottom": "gap,top", "gap,bottom": "sample,top"},
        "ports": {"top": "prism,top", "bottom": "sample,bottom"},
    }
    circuit, _ = sax.circuit(netlist, models, backend=backend)
    return circuit


def one_piece(wl, kx, gap_um, azimuth_deg=0.0):
    tensors = jnp.stack(
        jnp.broadcast_arrays(jnp.eye(3, dtype=complex), calcite(azimuth_deg)(wl)), axis=-3
    )
    return bcm.stack_smatrix(tensors, jnp.array([gap_um, CALCITE_UM]), wl, kx, EPS_PRISM, 1.0)


def main():
    OUT.mkdir(exist_ok=True)

    # --- 1. the circuit is the stack --------------------------------------
    wl, kx, gap_um = 1e4 / 1470.17, 1.3, 1.5
    sd = otto(OBLIQUE)(wl=wl, kx=kx, gap={"gap_um": gap_um})
    whole = np.asarray(one_piece(wl, kx, gap_um, OBLIQUE).s)
    worst = max(
        abs(complex(sd[p_in, p_out]) - whole[i_out, i_in])
        for i_in, p_in in enumerate(hsax.PORTS)
        for i_out, p_out in enumerate(hsax.PORTS)
    )
    print(f"SAX circuit vs one-piece stack, all 16 entries: max |Δs| = {worst:.1e}")

    # --- 2 and 3. reflectance maps ----------------------------------------
    wavenumbers = np.linspace(1410.0, 1560.0, 151)
    kxs = np.linspace(1.02, 2.3, 129)
    grid_w, grid_k = np.meshgrid(wavenumbers, kxs, indexing="ij")
    maps = {}
    for azimuth in (ACROSS, OBLIQUE):
        sd = otto(azimuth)(wl=1e4 / grid_w.ravel(), kx=grid_k.ravel(), gap={"gap_um": gap_um})
        maps[azimuth] = {
            "pp": np.abs(np.asarray(sd["top@p", "top@p"])).reshape(grid_w.shape) ** 2,
            "ps": np.abs(np.asarray(sd["top@p", "top@s"])).reshape(grid_w.shape) ** 2,
        }
    across, oblique = maps[ACROSS]["ps"].max(), maps[OBLIQUE]["ps"].max()
    print(f"largest p→s conversion, axis across the plane of incidence: {across:.1e}; "
          f"at {OBLIQUE:.0f}°: {oblique:.3f}")  # fmt: skip

    # --- 4. critical coupling by gradient descent through the circuit ------
    target_w = 1470.17
    row = np.argmin(np.abs(wavenumbers - target_w))
    target_kx = float(kxs[np.argmin(maps[ACROSS]["pp"][row])])
    circuit = otto(ACROSS, backend="filipsson_gunnar")

    def reflectance(params):
        log_gap, kx = params
        sd = circuit(wl=1e4 / target_w, kx=kx, gap={"gap_um": jnp.exp(log_gap)})
        return jnp.abs(sd["top@p", "top@p"]) ** 2

    # gap and kx together: the resonance moves as the gap loads it
    step = jax.jit(jax.value_and_grad(reflectance))
    params = jnp.array([jnp.log(3.0), target_kx])  # start well away from critical coupling
    first, second, history = jnp.zeros(2), jnp.zeros(2), []
    for i in range(1, 201):  # Adam
        value, grad = step(params)
        history.append((float(jnp.exp(params[0])), float(params[1]), float(value)))
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        params = params - 0.02 * (first / (1 - 0.9**i)) / (
            jnp.sqrt(second / (1 - 0.999**i)) + 1e-12
        )
    best_gap, best_kx = float(jnp.exp(params[0])), float(params[1])
    best_r = float(reflectance(params))
    print(f"critical coupling at {target_w} cm⁻¹: gap 3.00 → {best_gap:.3f} µm, kx "
          f"{target_kx:.3f} → {best_kx:.4f}, R_pp {history[0][2]:.3f} → {best_r:.1e}")  # fmt: skip

    plots.CONFIG["PLOT"]["SAVE_PATH"] = OUT
    oblique = rf"{OBLIQUE:.0f}$^\circ$"
    conversion = {"colorbar_label": "p→s reflectance", "vmax": 0.2, "cmap": "PuRd"}
    panels = (
        ("a", maps[ACROSS]["pp"], "axis across the plane", {}, "rpp_across"),
        ("b", maps[OBLIQUE]["pp"], f"axis at {oblique}", {}, "rpp_oblique"),
        ("c", maps[OBLIQUE]["ps"], rf"p$\to$s, axis at {oblique}", conversion, "rps_oblique"),
    )
    for label, values, title, options, name in panels:
        plots.plot_map(kxs, wavenumbers, values, r"$k_x/k_0$", title=title, label=label,
                       save_name=f"sax_otto_{name}", **options)  # fmt: skip
    print(f"Figures: {OUT}/sax_otto_*.png")


if __name__ == "__main__":
    main()
