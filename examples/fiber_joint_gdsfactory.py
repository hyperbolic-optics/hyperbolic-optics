"""Compare guided power at an anisotropic GDS strip facet for two fiber offsets."""

import json
from pathlib import Path

import gdsfactory as gf
import jax
import numpy as np
from gdsfactory.technology import LayerLevel, LayerStack, LogicalLayer

from hyperbolic_optics.butt_coupling import match
from hyperbolic_optics.integrations import gdsfactory as hog


def section(output, axis):
    """Read the strip width from a flattened GDS and apply the assumed layer stack."""
    gf.gpdk.PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "strip.gds"
    strip = gf.Component()
    strip.add_polygon([(-5, -0.48), (0, -0.48), (0, 0.48), (-5, 0.48)], layer=(1, 0))
    strip.write_gds(path)
    strip.delete()
    layout = gf.import_gds(path)
    stack = LayerStack(
        layers={
            "cladding": LayerLevel(
                layer=LogicalLayer(layer="WAFER"),
                zmin=-3,
                thickness=6,
                material="clad",
                mesh_order=10,
            ),
            "guide": LayerLevel(
                layer=LogicalLayer(layer=(1, 0)),
                zmin=-0.28,
                thickness=0.56,
                material="strip",
                mesh_order=1,
            ),
        }
    )
    angle = np.radians(35.0)
    optical_axis = np.array([np.cos(angle), np.sin(angle), 0.0])
    core = 4.0 * np.eye(3) - 0.35 * np.outer(optical_axis, optical_axis)
    cut = hog.guide_section(
        layout, stack, (-1.0, 0.0), axis, axis, materials={"clad": 1.45**2, "strip": core}
    )
    return np.asarray(cut.permittivity(1.55))


def main(output, order=8):
    h = 0.02
    axis = (np.arange(200) - 99.5) * h
    y, z = np.meshgrid(axis, axis)
    report = []
    with jax.enable_x64():
        guide = section(output, axis)
        for offset in (0.0, 0.32):
            fiber = np.where((y - offset) ** 2 + z * z < 0.48**2, 1.85**2, 1.45**2)[
                ..., None, None
            ] * np.eye(3)
            joint = match(guide, fiber, 1.55, (h, h), (order, order), fiber_clad=1.45)
            if len(joint.fiber_indices) != 2 or joint.guide_neff[1] <= 1.45:
                raise ArithmeticError("Recheck guided branch selection")
            matrix = joint.guided_matrix(2)
            report.append(
                dict(
                    offset_um=offset,
                    guide_neff=joint.guide_neff[:2].tolist(),
                    fiber_neff=joint.fiber_neff[:2].tolist(),
                    reflection=joint.reflection[:2].tolist(),
                    transmission=joint.transmission[:2].tolist(),
                    residual=joint.residual,
                    matrix_real=matrix.real.tolist(),
                    matrix_imag=matrix.imag.tolist(),
                )
            )
            print(offset, joint.transmission[:2], flush=True)
    data = dict(
        wavelength_um=1.55,
        step_um=h,
        window_um=4.0,
        order=order,
        ports=["strip_1", "strip_2", "fiber_y", "fiber_z"],
        cases=report,
    )
    (output / "joint.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data


if __name__ == "__main__":
    main(Path(__file__).parent / "output" / "fiber_joint")
