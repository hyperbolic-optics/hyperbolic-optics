"""Diagnostic replacement of invalid diagonal samples in a serial Meep structure."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def limits(f, axis_sq):
    """Inverse of mean epsilon and mean of inverse epsilon on one diagonal."""
    ordinary = 4 * f + 1.45**2 * (1 - f)
    extraordinary = 3.65 * f + 1.45**2 * (1 - f)
    low = (1 - axis_sq) / ordinary + axis_sq / extraordinary
    high = f * ((1 - axis_sq) / 4 + axis_sq / 3.65) + (1 - f) / 1.45**2
    return low, high


def core_fraction(points, resolution):
    """Exact core volume fraction in the six nominal 50% periods and both leads."""
    x, y, z = points

    def overlap(q, lo, hi):
        return np.clip((hi - q) * resolution + 0.5, 0, 1) - np.clip(
            (lo - q) * resolution + 0.5, 0, 1
        )

    grooves = sum(overlap(x, end - 0.4, end) for end in 0.8 * np.arange(-2, 4))
    return overlap(y, -0.48, 0.48) * (
        overlap(z, -0.28, 0.12) + (1 - grooves) * overlap(z, 0.12, 0.28)
    )


def axis_weights():
    c, s = np.cos(np.radians(35)), np.sin(np.radians(35))
    return np.array([c * c, s * s, 0.0])


def replace_outliers(sim):
    """Use midpoint of the two bounds only where the diagonal violates them."""
    import h5py
    import meep as mp

    if mp.count_processors() != 1 or sim.fields is not None:
        raise ValueError("Expected a serial simulation before field initialization")
    # Load the modified structure before Meep constructs fields or launches
    # the source. This diagnostic uses the serial 1.36.0 HDF5 chunk layout.
    if mp.__version__ != "1.36.0":
        raise ValueError("Use Meep 1.36.0 for the HDF5 corner diagnostic")
    sim._init_structure(sim.k_point)
    components = {mp.Ex: mp.X, mp.Ey: mp.Y, mp.Ez: mp.Z}
    counts = np.zeros(3, dtype=int)
    with TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "interfaces.h5")
        sim.dump_structure(path)
        with h5py.File(path, "r+") as h:
            data = h["chi1inv"]
            sizes = h["num_chi1inv"][:].astype(int)
            volumes = sim.structure.get_chunk_volumes()
            offset = 0
            for vol, entries in zip(volumes, sizes, strict=True):
                shape = (vol.nx() + 1, vol.ny() + 1, vol.nz() + 1)
                for comp, direction in np.argwhere(entries):
                    n = entries[comp, direction]
                    if n != np.prod(shape):
                        raise ValueError("Unexpected Meep chunk size")
                    start, offset = offset, offset + n
                    if components.get(comp) != direction:
                        continue
                    origin = vol.loc(int(comp), 0)
                    coords = [
                        o + np.arange(m) / sim.resolution
                        for o, m in zip([origin.x(), origin.y(), origin.z()], shape, strict=True)
                    ]
                    points = np.meshgrid(*coords, indexing="ij", sparse=True)
                    f = core_fraction(points, sim.resolution)
                    lo, hi = limits(f, axis_weights()[direction])
                    values = data[start:offset].reshape(shape)
                    if not np.all(np.isfinite(values)):
                        raise ValueError("Nonfinite diagonal")
                    bad = (values < lo - 1e-5) | (values > hi + 1e-5)
                    x, y, z = points
                    # Exclude the waveguide leads and absorbing layers.
                    bad &= (abs(x) < 2.6) & (abs(y) < 0.6) & (z > 0) & (z < 0.4)
                    if bad.any():
                        counts[direction] += bad.sum()
                        values[bad] = (lo[bad] + hi[bad]) / 2
                        data[start:offset] = values.ravel()
            if offset != data.size:
                raise ValueError("Unexpected Meep structure layout")
        sim.load_structure(path)
    return counts
