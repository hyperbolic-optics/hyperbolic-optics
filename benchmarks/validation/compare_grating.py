"""Compare Meep fields against a matched Fourier grating and alignment sweep."""

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from hyperbolic_optics.coupling import fiber_slice


def aperture(fields, x, y):
    """Direct plane wave integrals in Meep units, Cartesian admittance."""
    dx, dy = np.diff(x).mean(), np.diff(y).mean()
    area = len(x) * len(y) * dx * dy
    qx, qy = np.meshgrid(np.fft.fftfreq(len(x), dx) * 1.55, np.fft.fftfreq(len(y), dy) * 1.55)
    keep = qx * qx + qy * qy < 1.45**2
    q = np.stack([qx[keep], qy[keep]], axis=-1)
    kz = np.sqrt(1.45**2 - (q * q).sum(-1))
    adm = kz[:, None, None] * np.eye(2) + q[:, :, None] * q[:, None, :] / kz[:, None, None]
    ax = np.exp(-2j * np.pi / 1.55 * q[:, 0, None] * x) / len(x)
    ay = np.exp(-2j * np.pi / 1.55 * q[:, 1, None] * y) / len(y)

    def project(field):
        return ((ay @ field) * ax).sum(-1)

    ex, ey, hx, hy = [project(a) for a in np.moveaxis(fields, -1, 0)]
    e = np.stack([ex, ey], axis=1)
    dual = np.linalg.solve(adm, np.stack([hy, -hx], axis=1)[..., None])[..., 0]
    up, down = (e + dual) / 2, (e - dual) / 2

    def dot(a, b):
        return area / 2 * np.einsum("qi,qij,qj->", a.conj(), adm, b)

    powers = []
    for offset in (-0.4, 0.0, 0.4):
        beam = fiber_slice(np.hypot(x, y[:, None] - offset), 1.55, 1.0, 1.52, 1.44)
        target = project(beam)[:, None] * [0.0, 1.0]
        powers.append(abs(dot(target, up)) ** 2 / dot(target, target).real)
    return np.array([dot(up, up).real, dot(down, down).real, *powers])


def aperture_sweep(path):
    """Crop the same complex fields to isolate finite x aperture sensitivity."""
    with np.load(path) as d:
        for length in (4.8, 5.8, 6.8, 7.8):
            x = d["x"]
            keep = (x >= -length / 2 - 1e-9) & (x < length / 2 - 1e-9)
            if not np.isclose(keep.sum() / d["resolution"], length):
                raise ValueError("Aperture must fit and span an integer number of samples")
            powers = aperture(d["fields"][:, keep], x[keep], d["y"])
            yield length, powers


def compare_geometry(prism, mask):
    """Compare saved projections only when the two runs share a physical grid."""
    with np.load(prism) as a, np.load(mask) as b:
        if not a["prism"] or b["prism"] or b["split"] or b["overcut"] <= 0:
            raise ValueError("Expected a prism and an extended mask")
        for key in (
            "resolution",
            "width",
            "lateral",
            "decay",
            "fill",
            "shift_cells",
            "version",
            "shift_x",
            "shift_y",
        ):
            if not np.array_equal(a.get(key, 0.0), b.get(key, 0.0)):
                raise ValueError(f"Different {key}")
        for key in ("x", "y"):
            np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-10)
        pa, pb = (aperture(d["fields"], d["x"], d["y"])[2:] for d in (a, b))
        if not np.isfinite([pa, pb]).all() or np.any(pa <= 0):
            raise ValueError("Expected finite projections and positive reference powers")
        return dict(
            prism_mw=(1000 * pa).tolist(),
            mask_mw=(1000 * pb).tolist(),
            relative_percent=(100 * (pb / pa - 1)).tolist(),
            through_change=float(abs(b["t"]) ** 2 - abs(a["t"]) ** 2),
            phase_change_rad=float(np.angle(b["t"] * a["t"].conj())),
            midpoint_replacement=bool(b.get("repair", False)),
        )


def compare(paths, order, fill, *, integrate_cells=False):
    import jax

    from hyperbolic_optics.waveguide import Z0

    from .vector_grating import simulate

    with jax.enable_x64():
        s, y = simulate(4.0, 4.0, *order, 0.92, 60, fill, integrate_cells=integrate_cells)
    x = s.x - 2.4
    t = s.transmitted[0] * np.exp(-2j * np.pi * 4.8 * s.neff[0] / 1.55)
    fields = np.concatenate([s.electric, s.magnetic * Z0], axis=-1) * 1e-6 / np.sqrt(Z0)

    def report(label, t, fields, x, y):
        print(label, abs(t) ** 2, np.angle(t), aperture(fields, x, y), flush=True)

    report("Fourier", t, fields, x, y)
    interp = RegularGridInterpolator((y, x), fields, bounds_error=False, fill_value=None)
    for path in paths:
        with np.load(path) as d:
            if not np.isclose(d["width"], 4.0) or not np.isclose(d.get("fill", 0.5), fill):
                raise ValueError("Expected matching fill and the 4 µm monitor")
            report(path.name, d["t"], d["fields"], d["x"], d["y"])
            ref = interp((d["y"][:, None], d["x"]))
            # Sources have different phase conventions. Align a single
            # phase for all four components, retaining absolute amplitudes.
            a, b = ref.ravel(), d["fields"].ravel()
            inner = np.vdot(a, b)
            print(
                "field correlation",
                abs(inner) / np.linalg.norm(a) / np.linalg.norm(b),
                "relative L2",
                np.linalg.norm(a * np.exp(1j * np.angle(inner)) - b) / np.linalg.norm(b),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--order", nargs=2, type=int, default=[6, 10])
    parser.add_argument("--integrate-cells", action="store_true")
    parser.add_argument("--fill", type=float, default=0.5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apertures", action="store_true")
    mode.add_argument(
        "--geometry",
        action="store_true",
        help="Compare prism and extended mask at the same grid offset",
    )
    args = parser.parse_args()
    if args.geometry:
        if len(args.paths) != 2:
            parser.error("Supply prism and mask files for --geometry")
        print(compare_geometry(*args.paths))
    elif args.apertures:
        for path in args.paths:
            for length, powers in aperture_sweep(path):
                print(path.name, length, "up, center (mW)", powers[[0, 3]] * 1000)
    else:
        compare(args.paths, args.order, args.fill, integrate_cells=args.integrate_cells)
