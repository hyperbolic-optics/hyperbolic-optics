"""Inspect Meep's staggered inverse-permittivity samples around one groove."""

import argparse

import numpy as np

from .grating_corners import axis_weights, core_fraction, limits
from .grating_fdtd import blocks, translate


def sample(resolution, kind, etched=True, shift=(0.0, 0.0, 0.0)):
    import meep as mp

    dx, dy, dz = np.asarray(shift) / resolution
    glass, geometry = blocks(
        etched, 0.5, dz, kind == "split", 0.2 if kind == "extended" else 0.0, kind == "prism"
    )
    sim = mp.Simulation(
        cell_size=mp.Vector3(6, 2, 2),
        resolution=resolution,
        geometry=translate(geometry, dx, dy) if dx or dy else geometry,
        default_material=glass,
    )
    sim.init_sim()
    # x=0.4 to 0.8 is the groove following the fourth ridge.
    x, y, z = np.meshgrid(
        np.arange(round(0.8 * resolution)) / resolution,
        np.arange(-int(0.6 * resolution), int(0.6 * resolution) + 1) / resolution,
        np.arange(0, int(0.4 * resolution) + 1) / resolution,
        indexing="ij",
    )
    points = []
    values = []
    for i, (component, direction) in enumerate([(mp.Ex, mp.X), (mp.Ey, mp.Y), (mp.Ez, mp.Z)]):
        xyz = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        xyz[:, i] += 0.5 / resolution
        points.append(xyz - [dx, dy, dz])
        values.append(
            np.array(
                [sim.structure.get_chi1inv(component, direction, mp.vec(*p)).real for p in xyz]
            )
        )
    sim.reset_meep()
    return np.array(points), np.array(values)


def glass_error(points, values, resolution):
    """Largest error where a full Yee averaging cell is inside glass."""
    x, y, z = np.moveaxis(points, -1, 0)
    margin = 0.51 / resolution
    inside = (
        (x > 0.4 + margin) & (x < 0.8 - margin) & (abs(y) < 0.48 - margin) & (z > 0.12 + margin)
    )
    return np.max(np.abs(values[inside] - 1 / 1.45**2))


def bounds_error(points, values, resolution):
    """Amount each diagonal sample exceeds the inverse Voigt/Reuss bounds."""
    f = core_fraction(np.moveaxis(points, -1, 0), resolution)
    low, high = limits(f, axis_weights()[:, None])
    return np.maximum(0, np.maximum(low - values, values - high))


def check(resolution, shift=(0.0, 0.0, 0.0)):
    import meep as mp

    mp.verbosity(0)
    points, base = sample(resolution, "mask", shift=shift)
    x, y, z = np.moveaxis(points, -1, 0)
    # Exclude the vicinity of all x- and y-normal edges to check
    # the exact planar mixing law for the z-normal inverse component.
    safe = (
        (abs(y[2]) < 0.48 - 1 / resolution)
        & (abs(x[2] - 0.4) > 1 / resolution)
        & (x[2] > 1 / resolution)
        & (x[2] < 0.8 - 1 / resolution)
    )
    height = np.where(x[2] < 0.4, 0.28, 0.12)
    fraction = np.clip((height - z[2]) * resolution + 0.5, 0, 1)
    expected = fraction / 4 + (1 - fraction) / 1.45**2
    for kind in ("mask", "extended", "split", "prism"):
        values = base if kind == "mask" else sample(resolution, kind, shift=shift)[1]
        error = abs(values[2] - expected)[safe].max()
        glass = glass_error(points, values, resolution)
        outside = bounds_error(points, values, resolution)
        if kind == "prism" and not (glass <= 1e-6 and error <= 1e-5 and outside.max() <= 1e-5):
            raise ArithmeticError("Prism failed a material check")
        delta = abs(values - base)
        k = np.unravel_index(delta.argmax(), delta.shape)
        print(
            resolution,
            kind,
            "glass error",
            glass,
            "flat Ez error",
            error,
            "bound violations",
            (outside > 1e-5).sum(axis=1),
            "worst excess",
            outside.max(),
            "changed entries",
            np.sum(delta > 1e-3),
            "largest",
            delta[k],
            "xyz",
            points[k],
            "component",
            "xyz"[k[0]],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolutions", nargs="+", type=int, default=[15, 20, 25])
    parser.add_argument(
        "--shift", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z")
    )
    args = parser.parse_args()
    if any(not -0.5 <= s <= 0.5 for s in args.shift):
        parser.error("Use shifts of at most half a cell")
    for r in args.resolutions:
        check(r, args.shift)
