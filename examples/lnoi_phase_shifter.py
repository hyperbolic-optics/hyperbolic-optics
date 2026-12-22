"""Illustrative single-arm X-cut phase shifter on the LNOI400 straight rib.

Use from the repository root with uv run --with lnoi400 python -m examples.lnoi_phase_shifter.
The electrode geometry, wafer orientation and electrical data are assumptions.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import gdsfactory as gf  # noqa: E402
import lnoi400  # noqa: E402
import numpy as np  # noqa: E402

from hyperbolic_optics import bcm, dispersion, waveguide  # noqa: E402
from hyperbolic_optics.electrostatics import solve_static  # noqa: E402
from hyperbolic_optics.integrations import gdsfactory as hog  # noqa: E402


@dataclass(frozen=True)
class ElectricalData:
    """Crystal-frame electro-optic and low-frequency dielectric inputs."""

    source: str
    wavelength_nm: float
    dc_xy: float
    dc_z: float
    oxide_dc: float
    r13: float
    r22: float
    r33: float
    r51: float

    def __post_init__(self):
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("Document the source and drive conditions")
        params = [
            self.wavelength_nm,
            self.dc_xy,
            self.dc_z,
            self.oxide_dc,
            self.r13,
            self.r22,
            self.r33,
            self.r51,
        ]
        if not np.isfinite(params).all() or min(params[:4]) <= 0 or not any(params[4:]):
            raise ValueError(
                "Supply finite coefficients and positive wavelength and permittivities"
            )

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


ILLUSTRATIVE = ElectricalData(
    "Assumed DC permittivities and package 633 nm LiNbO3 coefficients",
    633.0,
    84.0,
    28.0,
    3.9,
    8.6,
    3.4,
    30.8,
    28.0,
)


@gf.cell
def phase_shifter(width: float = 1.0, gap: float = 3.0, length: float = 10.0) -> gf.Component:
    """Straight test section with a pair of 2 µm wide differential rails."""
    if not 0 < width < gap or length <= 0:
        raise ValueError("Expected positive length and a ridge narrower than the gap")
    component = gf.Component()
    xs = lnoi400.PDK.get_cross_section("xs_rwg1000", width=width)
    rib = component << lnoi400.PDK.get_component(
        "straight_rwg1000", length=length, cross_section=xs
    )
    component.add_ports(rib.ports)
    for sign in (-1, 1):
        inner = sign * gap / 2
        outer = inner + sign * 2.0
        component.add_polygon(
            [(0, inner), (length, inner), (length, outer), (0, outer)], layer="TL"
        )
    return component


def dimensions(component):
    """Read centered rectangular ridge and rail edges in layout coordinates."""

    def rectangles(layer):
        polygons = component.get_polygons_points(layers=[layer])[gf.get_layer(layer)]
        bounds = []
        for p in polygons:
            lo, hi = p.min(axis=0), p.max(axis=0)
            if len(p) != 4 or set(map(tuple, p)) != {
                (x, y) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
            }:
                raise ValueError("Only straight rectangular test sections are supported")
            bounds.append((lo[0], hi[0], lo[1], hi[1]))
        return sorted(bounds)

    ((x0, x1, y0, y1),) = rectangles("LN_RIDGE")
    left, right = rectangles("TL")
    if (
        not np.allclose([left[:2], right[:2]], (x0, x1))
        or not np.isclose(y0, -y1)
        or not np.allclose(left[2:], [-right[3], -right[2]])
        or right[2] <= y1
    ):
        raise ValueError("Expected centered ridge and symmetric rails spanning its length")
    return (
        (float((x0 + x1) / 2), 0.0),
        float(y1 - y0),
        float(2 * right[2]),
        float(right[3] - right[2]),
    )


def run(
    step=0.05,
    gap=3.0,
    angle=90.0,
    *,
    width=1.0,
    component=None,
    gsg_arm=None,
    sidewall_slices=0,
    dc_half_width=15.0,
    air_height=6.0,
    optical_half_width=2.0,
    optical_half_height=1.5,
    verify=True,
    mode_cache=None,
    electrical=None,
):
    lnoi400.PDK.activate()
    stack = lnoi400.PDK.layer_stack
    rib = phase_shifter(width, gap) if component is None else component
    if gsg_arm is None:
        center, width, gap, rail_width = dimensions(rib)
        conductors = [(-gap / 2 - rail_width, -gap / 2, 0.5), (gap / 2, gap / 2 + rail_width, -0.5)]
    else:
        center, width, gap, conductors = gsg_arm
        rail_width = None
    # The ideal conductors enter the DC problem. Optical loss is excluded.
    dielectric = stack.model_copy(deep=True)
    del dielectric.layers["tl"]
    del dielectric.layers["ht"]
    wavelength = 1.55
    if electrical is not None and electrical.wavelength_nm != wavelength * 1000:
        raise ValueError("Supply electro-optic data for 1550 nm")
    data = ILLUSTRATIVE if electrical is None else electrical
    pockels = dispersion.trigonal_3m(data.r13, data.r22, data.r33, data.r51)
    cut = hog.x_cut(angle)
    rotation = np.asarray(bcm.rotation_matrix(*np.radians(cut)))
    crystal = np.asarray(dispersion.at_wavelength("LiNbO3", wavelength))
    # The electric problem spans the oxide down to a grounded handle.
    # Ideal TL conductors use the supplied signal and ground potentials.
    bottom = stack.layers["box"].zmin
    metal = stack.layers["tl"]
    top = metal.zmin + metal.thickness
    if (
        air_height < 0
        or gap <= 0
        or (gsg_arm is None and gap / 2 + rail_width > dc_half_width)
        or not 0 < optical_half_width <= dc_half_width - abs(center[1])
        or not 0 < optical_half_height <= 1.8
        or step <= 0
        or any(
            not np.isclose(d / step, round(d / step))
            for d in (
                width / 2,
                gap / 2,
                center[1],
                *(edge for a, b, _ in conductors for edge in (a, b)),
                0.2,
                optical_half_height,
                optical_half_width,
                dc_half_width,
                air_height,
                bottom,
                top,
                metal.zmin,
            )
        )
    ):
        raise ValueError("Align interfaces and electrode edges with the grid and fit both rails")

    def nodes(a, b):
        return np.linspace(a, b, round((b - a) / step) + 1)

    y, z = nodes(-dc_half_width, dc_half_width), nodes(bottom, top + air_height)
    yc, zc = (y[1:] + y[:-1]) / 2, (z[1:] + z[:-1]) / 2
    section = hog.guide_section(
        rib,
        dielectric,
        (center[0], 0.0),
        yc,
        zc,
        sidewall_slices=sidewall_slices,
        materials={"ln": hog.Oriented("LiNbO3", cut)},
    )
    ln = np.isin(
        section.indices, [i for i, s in enumerate(section.materials) if isinstance(s, hog.Oriented)]
    )
    if not ln.any():
        raise ValueError("No LN in extracted section")
    # DC relative permittivities are separate from optical data.
    dc_ln = rotation @ np.diag([data.dc_xy, data.dc_xy, data.dc_z]) @ rotation.T
    dc = np.where(
        ln[..., None, None],
        dc_ln[1:, 1:],
        np.where(zc[:, None, None, None] < 2.0, data.oxide_dc, 1.0) * np.eye(2),
    )
    voltage = np.full((len(z), len(y)), np.nan)
    voltage[0] = 0.0
    for a, b, value in conductors:
        mask = (
            (z[:, None] >= metal.zmin - 1e-9)
            & (z[:, None] <= top + 1e-9)
            & (y >= a - 1e-9)
            & (y <= b + 1e-9)
        )
        if not mask.any():
            raise ValueError("Every conductor must intersect the DC window")
        voltage[mask] = value
    field = solve_static(dc, (step, step), voltage).field_v_per_um
    # Crop to dielectric only. Electrode absorption and substrate leakage
    # are outside this periodic optical calculation.
    crop = np.ix_(abs(zc - 0.2) < optical_half_height, abs(yc - center[1]) < optical_half_width)
    tensors = np.stack(
        [np.asarray(hog.material_tensor(spec, wavelength)) for spec in section.materials]
    )
    eps = tensors[section.indices[crop]]
    ln = ln[crop]
    field = field[crop]
    assert np.allclose(eps[ln], rotation @ crystal @ rotation.T)

    def biased(v):
        result = eps.copy()
        result[ln] = np.asarray(
            dispersion.pockels_tensor(crystal, pockels, v * field[ln], rotation)
        )
        return result

    def modes(tensor):
        return waveguide.solve_yee(tensor, wavelength, (step, step), target_neff=1.95)

    # Equal sampled tensors give the same unbiased optical mode across gaps.
    key = (step, eps.shape, eps.tobytes())
    if mode_cache is not None and key in mode_cache:
        mode = mode_cache[key]
    else:
        mode = modes(eps)[0]
        if mode_cache is not None:
            mode_cache[key] = mode
    # Moving the two LN sidewalls changes the zero-bias optical phase.
    # A uniform slab has no y transitions and contributes no moving faces.
    velocity = -0.5 * np.diff(ln.astype(float), axis=1)
    width_slope = (
        None if sidewall_slices else waveguide.sidewall_sensitivity(mode, eps, step, velocity)
    )
    # At zero bias the response is linear in the four Pockels coefficients.
    # Differentiate the constitutive law without re-solving the optical mode.
    weights = {}
    names = ("r13", "r22", "r33", "r51")
    for name, basis in zip(names, np.eye(4), strict=True):
        unit = dispersion.trigonal_3m(*basis)
        _, tangent = jax.jvp(
            lambda v: dispersion.pockels_tensor(crystal, unit, v * field[ln], rotation),
            (0.0,),
            (1.0,),
        )
        delta = np.zeros_like(eps)
        delta[ln] = np.asarray(tangent)
        weights[name] = waveguide.index_sensitivity(mode, delta, (step, step))
    slope = sum(weights[k] * getattr(data, k) for k in names)
    direct = None
    if verify:
        lo, hi = biased(-1.0), biased(1.0)
        direct = (
            waveguide.track_mode(mode, modes(hi)).neff - waveguide.track_mode(mode, modes(lo)).neff
        ) / 2
        np.testing.assert_allclose(slope, direct, rtol=1e-4, atol=1e-11)
    if not np.isfinite(slope) or slope == 0:
        raise ValueError("No finite nonzero voltage response for this drive and material")
    return dict(
        electrical=asdict(data),
        uses_default_electrical_data=electrical is None,
        step_um=step,
        gap_um=gap,
        width_um=width,
        rail_width_um=rail_width,
        dc_half_width_um=dc_half_width,
        air_height_um=air_height,
        optical_half_width_um=optical_half_width,
        optical_half_height_um=optical_half_height,
        optic_axis_deg=angle,
        neff=mode.neff,
        dn_dwidth_per_um=width_slope,
        sidewall_slices=sidewall_slices,
        rad_per_nm_mm=None if width_slope is None else 2 * np.pi * width_slope / wavelength,
        dn_dV=slope,
        dn_dV_per_pm_per_V=weights,
        direct_dn_dV=direct,
        rad_per_V_mm=2 * np.pi * 1e3 * slope / wavelength,
        VpiL_V_cm=wavelength * 1e-4 / (2 * abs(slope)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--gap", type=float, default=3.0)
    parser.add_argument("--angle", type=float, default=90.0)
    parser.add_argument("--electrical", type=ElectricalData.load)
    args = parser.parse_args()
    print(json.dumps(run(args.step, args.gap, args.angle, electrical=args.electrical), indent=2))
