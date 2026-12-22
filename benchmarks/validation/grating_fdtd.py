"""Independent Meep time-domain check for the anisotropic surface grating."""

import argparse
from pathlib import Path

import numpy as np


def contour(fill, etched=True):
    """Single x,z polygon extending beyond both longitudinal absorbers."""
    vertices = [(-7.0, -0.28), (7.0, -0.28), (7.0, 0.28)]
    if etched:
        for i in reversed(range(6)):
            end = -2.4 + 0.8 * (i + 1)
            edge = end - 0.8 * (1 - fill)
            vertices.extend([(end, 0.28), (end, 0.12), (edge, 0.12), (edge, 0.28)])
    return [*vertices, (-7.0, 0.28)]


def blocks(etched, fill, z_shift, split, overcut, prism):
    import meep as mp

    v = mp.Vector3
    axis = np.radians(35)
    c, s = np.cos(axis), np.sin(axis)
    core = mp.Medium(
        epsilon_diag=v(4 - 0.35 * c * c, 4 - 0.35 * s * s, 4),
        epsilon_offdiag=v(-0.35 * c * s, 0, 0),
    )
    glass = mp.Medium(index=1.45)
    geometry = [mp.Block(center=v(0, 0, z_shift), size=v(mp.inf, 0.96, 0.56), material=core)]
    if prism:
        vertices = [v(x, -0.48, z + z_shift) for x, z in reversed(contour(fill, etched))]
        geometry = [mp.Prism(vertices=vertices, axis=v(0, 1, 0), height=0.96, material=core)]
    elif split:
        # Same union of dielectric regions without an overlapping glass mask.
        geometry = [
            mp.Block(center=v(0, 0, z_shift - 0.08), size=v(mp.inf, 0.96, 0.4), material=core)
        ]
        runs = [(-7, 7)]
        if etched:
            runs = [(-7, -2.4 + 0.8 * fill), (2.4, 7)] + [
                (-2.4 + 0.8 * i, -2.4 + 0.8 * (i + fill)) for i in range(1, 6)
            ]
        for left, right in runs:
            geometry.append(
                mp.Block(
                    center=v((left + right) / 2, 0, z_shift + 0.2),
                    size=v(right - left, 0.96, 0.16),
                    material=core,
                )
            )
    elif etched:
        gap = 0.8 * (1 - fill)
        geometry += [
            mp.Block(
                center=v(-1.6 + i * 0.8 - gap / 2, 0, 0.2 + z_shift + overcut / 2),
                size=v(gap, 1.2, 0.16 + overcut),
                material=glass,
            )
            for i in range(6)
        ]
    return glass, geometry


def translate(geometry, dx, dy):
    """Translate both masks and leads by the same transverse and axial offsets."""
    import meep as mp

    return [obj + mp.Vector3(dx, dy, 0) for obj in geometry]


def simulate(
    resolution,
    width,
    lateral,
    etched,
    decay,
    fill,
    z_shift,
    split,
    overcut,
    prism,
    dx=0.0,
    dy=0.0,
    repair=False,
):
    import meep as mp

    mp.verbosity(0)
    v = mp.Vector3
    f = 1 / 1.55
    glass, geometry = blocks(etched, fill, z_shift, split, overcut, prism)
    if dx or dy:
        geometry = translate(geometry, dx, dy)
    layers = [mp.PML(1.0, direction=d) for d in (mp.X, mp.Z)]
    if lateral:
        layers.append(mp.PML(1.0, direction=mp.Y))
    source = mp.EigenModeSource(
        src=mp.GaussianSource(f, fwidth=0.2, cutoff=4),
        center=v(-4.4 + dx, dy, z_shift),
        size=v(0, width, 3.2),
        direction=mp.X,
        eig_band=1,
        eig_kpoint=v(1.68 * f),
        eig_match_freq=True,
    )
    sim = mp.Simulation(
        cell_size=v(12, width + 2 * lateral, 4.8),
        resolution=resolution,
        geometry=geometry,
        default_material=glass,
        boundary_layers=layers,
        sources=[source],
        k_point=False if lateral else v(),
    )

    if repair and etched:
        from .grating_corners import replace_outliers

        print("Replaced diagonal entries", replace_outliers(sim), flush=True)

    def monitor(center, size, components):
        return sim.add_dft_fields(
            components, f, 0, 1, center=center, size=size, decimation_factor=1
        )

    xy = [mp.Ex, mp.Ey, mp.Hx, mp.Hy]
    yz = [mp.Ey, mp.Ez, mp.Hy, mp.Hz]
    top = monitor(v(dx, 0, 1.02 + z_shift), v(7.8, width), xy)
    right = monitor(v(4.0 + dx, 0, z_shift), v(0, width, 2.6), yz)
    sim.run(until_after_sources=decay)

    def read(mon, components):
        return np.stack([sim.get_dft_array(mon, c, 0) for c in components], axis=-1)

    x, y, _, _ = sim.get_array_metadata(dft_cell=top)
    _, _, _, weights = sim.get_array_metadata(dft_cell=right)
    result = x - dx, y - dy, read(top, xy).transpose(1, 0, 2), read(right, yz), weights
    sim.reset_meep()
    return result


def run(
    resolution,
    width,
    lateral,
    decay,
    output,
    fill=0.5,
    shift_cells=0.0,
    split=False,
    overcut=0.0,
    prism=None,
    shift_x=0.0,
    shift_y=0.0,
    repair=False,
):
    import meep as mp

    if repair and (fill != 0.5 or shift_x or shift_y or shift_cells or overcut != 0.2):
        raise ValueError("Corner diagnostic requires the unshifted 50% extended mask")
    if prism is None:
        prism = not (split or overcut)
    if not 0 <= overcut <= 0.5 or sum(map(bool, (overcut, split, prism))) > 1:
        raise ValueError("Use a 0 to 0.5 µm mask extension with the glass mask only")
    if not 0 < fill < 1:
        raise ValueError("Expected a fill fraction between zero and one")
    if not -0.5 <= shift_cells <= 0.5 or resolution < 10:
        raise ValueError("Use at least 10 cells/µm and at most half a cell of vertical shift")
    if not all(-0.5 <= a <= 0.5 for a in (shift_x, shift_y)) or (shift_y and lateral):
        raise ValueError("Use at most half a cell and periodic y for lateral shifts")
    dx, dy = shift_x / resolution, shift_y / resolution
    z_shift = shift_cells / resolution

    def solve(etched):
        return simulate(
            resolution,
            width,
            lateral,
            etched,
            decay,
            fill,
            z_shift,
            split,
            overcut,
            prism,
            dx,
            dy,
            repair,
        )

    x, y, reference, launch, w = solve(False)
    print("straight", reference.shape, launch.shape, x[[0, -1]], y[[0, -1]], flush=True)
    x1, y1, total, out, _ = solve(True)
    np.testing.assert_allclose(x1, x)
    np.testing.assert_allclose(y1, y)

    def flux(a, b):
        ey, ez, hy, hz = np.moveaxis(a, -1, 0)
        fy, fz, gy, gz = np.moveaxis(b.conj(), -1, 0)
        return np.sum(w * (ey * gz - ez * gy + hz * fy - hy * fz)) / 4

    watts = flux(launch, launch).real
    if not watts > 0:
        raise ArithmeticError("Invalid forward power")
    t = flux(out, launch) / watts
    print("incident", watts, "T", abs(t) ** 2, "phase", np.angle(t), flush=True)

    # Crop interpolation guard cells for a uniform periodic FFT aperture.
    def inside(a, length):
        return (a >= -length / 2 - 1e-9) & (a < length / 2 - 1e-9)

    ix, iy = inside(x, 7.8), inside(y + dy, width)
    fields = (total - reference)[iy][:, ix] / np.sqrt(watts)
    np.savez(
        output,
        x=x[ix],
        y=y[iy],
        fields=fields,
        t=t,
        resolution=resolution,
        width=width,
        lateral=lateral,
        decay=decay,
        fill=fill,
        shift_cells=shift_cells,
        shift_x=shift_x,
        shift_y=shift_y,
        repair=repair,
        split=split,
        prism=prism,
        overcut=overcut,
        version=mp.__version__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=10)
    parser.add_argument("--width", type=float, default=4.0)
    parser.add_argument("--lateral", action="store_true")
    parser.add_argument("--decay", type=float, default=35.0)
    parser.add_argument("--fill", type=float, default=0.5)
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--overcut", type=float, default=0.0)
    geometry.add_argument(
        "--prism", action="store_true", default=None, help="Single extruded profile (default)"
    )
    geometry.add_argument(
        "--mask",
        dest="prism",
        action="store_false",
        default=None,
        help="Legacy coincident faces, for diagnostics only",
    )
    geometry.add_argument("--split", action="store_true")
    parser.add_argument("--shift-cells", type=float, default=0.0)
    parser.add_argument("--shift-x", type=float, default=0.0, help="Axial shift in grid cells")
    parser.add_argument("--shift-y", type=float, default=0.0, help="Lateral shift in grid cells")
    parser.add_argument("--repair", action="store_true", help="Diagnostic midpoint replacement")
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
