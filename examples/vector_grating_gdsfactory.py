"""Finite-width grating from GDS with an assumed anisotropic layer stack."""

import json
from pathlib import Path

import gdsfactory as gf
import jax
import numpy as np
from gdsfactory.technology import LayerLevel, LayerStack, LogicalLayer

from hyperbolic_optics import vector_grating
from hyperbolic_optics.coupling import fiber_slice
from hyperbolic_optics.integrations import gdsfactory as hog


def sections(output, axis, fill=0.5):
    """Write and read the base and ridge masks, then cut one period."""
    gf.gpdk.PDK.activate()
    output.mkdir(exist_ok=True, parents=True)
    path = output / "vector_grating.gds"
    device = gf.Component()
    device << hog.line_grating(0.8, fill, 6, 0.96, layer=(2, 0))
    device.add_polygon([(0, 0), (4.8, 0), (4.8, 0.96), (0, 0.96)], layer=(1, 0))
    device.flatten()
    device.write_gds(path)
    device.delete()
    layout = gf.import_gds(path)
    mask = hog.extract_line_grating(layout, (2, 0))
    stack = LayerStack(
        layers={
            name: LayerLevel(
                layer=LogicalLayer(layer=layer),
                zmin=bottom,
                thickness=height,
                material=material,
                mesh_order=priority,
            )
            for name, layer, bottom, height, material, priority in [
                ("clad", "WAFER", -3.0, 6.0, "glass", 10),
                ("base", (1, 0), -0.28, 0.4, "core", 1),
                ("ridge", (2, 0), 0.12, 0.16, "core", 1),
            ]
        }
    )
    angle = np.radians(35.0)
    optic = np.array([np.cos(angle), np.sin(angle), 0.0])
    materials = {"glass": 1.45**2, "core": 4 * np.eye(3) - 0.35 * np.outer(optic, optic)}
    x, y = mask.origin_um

    def cut(fraction):
        center = (x + fraction * mask.period_um, y + mask.length_um / 2)
        section = hog.guide_section(layout, stack, center, axis, axis, materials=materials)
        return np.asarray(section.permittivity(1.55))

    return mask, cut(mask.fill / 2), cut((1 + mask.fill) / 2)


def alignment(output, mask, axis, step, s):
    center = mask.period_um * mask.n_periods / 2
    rows = []
    for dx in (-0.5, 0.0, 0.5):
        for dy in (-0.4, 0.0, 0.4):
            r = np.hypot(s.x - center - dx, axis[:, None] - dy)
            beam = fiber_slice(r, 1.55, 1.0, 1.52, 1.44)[..., None]
            for label, pol in (("x", [1.0, 0.0]), ("y", [0.0, 1.0])):
                p = s.project(beam * pol)
                rows.append(dict(dx_um=dx, dy_um=dy, polarization=label, coupled_W=p.coupled))
    report = dict(
        mask=vars(mask),
        wavelength_um=1.55,
        launch_W=1.0,
        orders=[4, 6],
        step_um=step,
        integrate_cells=True,
        absorber_um=0.92,
        padding_samples=60,
        guided_T=abs(s.transmitted[0]) ** 2,
        upward_W=p.upward,
        downward_W=p.downward,
        projections=rows,
    )
    (output / "alignment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def screen(output):
    """Rank three drawn ridge widths by worst y-polarized alignment power."""
    step = 0.04
    axis = (np.arange(100) - 49.5) * step
    widths = (300, 400, 500)
    folders = [output if w == 400 else output / f"{w}nm" for w in widths]
    with jax.enable_x64():
        layouts = [
            sections(folder, axis, w / 800) for folder, w in zip(folders, widths, strict=True)
        ]
        first, lead, groove = layouts[0]
        for mask, a, b in layouts[1:]:
            if (
                not np.array_equal(a, lead)
                or not np.array_equal(b, groove)
                or mask.n_periods != first.n_periods
                or not np.isclose(mask.period_um, first.period_um)
            ):
                raise ValueError("Expected identical sections, pitch and period count")
        results = vector_grating.solve_fills(
            lead,
            groove,
            1.55,
            (step, step),
            (4, 6),
            periods=first.n_periods,
            period_um=first.period_um,
            fills=[m.fill for m, _, _ in layouts],
            medium=1.45,
            monitor_row=75,
            integrate_cells=True,
            absorber_um=0.92,
            padding_samples=60,
        )
    rows = []
    for folder, (mask, _, _), s in zip(folders, layouts, results, strict=True):
        report = alignment(folder, mask, axis, step, s)
        mask = report["mask"]
        powers = [
            p["coupled_W"]
            for p in report["projections"]
            if p["polarization"] == "y" and p["dx_um"] == 0
        ]
        rows.append(
            dict(
                ridge_nm=round(1000 * mask["period_um"] * mask["fill"]),
                centered_W=powers[1],
                worst_W=min(powers),
                guided_T=report["guided_T"],
            )
        )
    rows.sort(key=lambda r: r["worst_W"], reverse=True)
    (output / "ranking.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    return rows


if __name__ == "__main__":
    print(screen(Path(__file__).parent / "output" / "vector_grating"))
