"""Anisotropic strip to circular step-index fiber at 1550 nm."""

import argparse

import numpy as np


def he11():
    """Hybrid fundamental of the isolated circular step-index fiber."""
    from scipy.optimize import brentq
    from scipy.special import jv, jvp, kv, kvp

    def characteristic(n):
        u, w = 2 * np.pi * 0.48 / 1.55 * np.sqrt([1.85**2 - n * n, n * n - 1.45**2])
        a = jvp(1, u) / (u * jv(1, u))
        b = kvp(1, w) / (w * kv(1, w))
        return (a + b) * (1.85**2 * a + 1.45**2 * b) - n * n * (1 / u**2 + 1 / w**2) ** 2

    return brentq(characteristic, 1.45001, 1.84999)


def materials(offset):
    c = np.radians(35.0)
    axis = np.array([np.cos(c), np.sin(c), 0.0])
    core = 4.0 * np.eye(3) - 0.35 * np.outer(axis, axis)
    clad = 1.45**2 * np.eye(3)

    def strip(y, z):
        mask = (abs(y) < 0.48) & (abs(z) < 0.28)
        return np.where(mask[..., None, None], core, clad)

    def fiber(y, z):
        mask = (y - offset) ** 2 + z * z < 0.48**2
        return np.where(mask[..., None, None], 1.85**2 * np.eye(3), clad)

    return strip, fiber


def grids(step, window, offset=0.0):
    y, z = np.meshgrid(*[(np.arange(round(d / step)) + 0.5) * step - d / 2 for d in window])
    return tuple(m(y, z) for m in materials(offset))


def fem(step, window, offset):
    from .rib_modes import fem as modes

    guide, fiber = [
        modes(step, 0.0, 1.0, window, medium=m, traces=True)[:2] for m in materials(offset)
    ]

    def flux(a, b):
        return (np.vdot(a[0], b[1]) + np.vdot(a[1], b[0])) / 2

    # Project onto the entire fiber pair, independent of eigenvector choice.
    gram = np.array([[flux(a, b) for _, b in fiber] for _, a in fiber])
    overlap = []
    for _, mode in guide:
        v = np.array([flux(f, mode) for _, f in fiber])
        overlap.append(float((np.vdot(v, np.linalg.solve(gram, v)) / flux(mode, mode)).real))
    print(step, window, offset, [n for n, _ in guide], [n for n, _ in fiber], overlap, flush=True)


def fourier(n, step, window, offset):
    import jax

    from hyperbolic_optics.butt_coupling import match

    with jax.enable_x64():
        result = match(*grids(step, window, offset), 1.55, (step, step), (n, n), fiber_clad=1.45)
    print(
        n,
        step,
        window,
        offset,
        result.guide_neff[:2],
        result.fiber_neff[:2],
        result.reflection[:2],
        result.transmission[:2],
        np.sum(abs(result.overlap[:, :2]) ** 2, axis=0),
        result.residual,
        flush=True,
    )


def yee(spacing, window, offset):
    """Separate surface admittance calculation on a staggered mesh."""
    from scipy.linalg import eig

    from hyperbolic_optics.waveguide import _yee_operator

    def admittance(eps, sign):
        matrix = _yee_operator(eps, 1.55, spacing)[0].toarray()
        values, fields = eig(matrix)
        propagating = abs(values.imag) < 1e-8
        direction = np.where(propagating, values.real, values.imag)
        keep = np.flatnonzero(sign * direction > 0)
        keep = keep[np.argsort(-sign * values[keep].real)]
        if 2 * len(keep) != len(values):
            raise ValueError("Mode at cutoff")
        electric, magnetic = np.split(fields[:, keep], 2)
        hy, hz = np.split(magnetic, 2)
        dual = np.vstack((hz, -hy))
        # Maps tangential E to (Hz,-Hy) for the outgoing half space.
        surface = np.linalg.solve(electric.T, dual.T).T
        return surface, electric, dual, values[keep]

    y, z = np.meshgrid(
        *[(np.arange(round(d / h)) + 0.5) * h - d / 2 for d, h in zip(window, spacing, strict=True)]
    )
    strip, fiber = materials(offset)
    left, el, hl, nl = admittance(strip(y, z), -1)
    # Average the circular fill by subcell quadrature. A center sample
    # changes the fiber area when the offset is not a mesh multiple.
    delta = (np.arange(32) + 0.5) / 32 - 0.5
    averaged = (
        sum(fiber(y + dy * spacing[0], z + dz * spacing[1]) for dy in delta for dz in delta)
        / len(delta) ** 2
    )
    right, er, hr, nr = admittance(averaged, 1)
    # Time-reverse outgoing guide modes. Determine the joint electric
    # trace by equating total magnetic fields. Integrate reflected flux.
    incident = el[:, :2].conj()
    magnetic = -hl[:, :2].conj()
    trace = np.linalg.solve(right - left, magnetic - left @ incident)
    reflected = trace - incident
    coeff = np.linalg.solve(er, trace)
    guided = (nr.real > 1.45) & (abs(nr.imag) < 1e-8)

    def power(e, h):
        return np.sum(e.conj() * h, axis=0).real

    p = power(incident, magnetic)
    r = -power(reflected, left @ reflected) / p
    t = power(er[:, guided] @ coeff[guided], hr[:, guided] @ coeff[guided]) / p
    np.testing.assert_allclose(r + power(trace, right @ trace) / p, 1, atol=1e-8, rtol=0)
    print(spacing, window, offset, -nl[:2].real, nr[:2].real, r, t, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=("fem", "fourier", "yee"))
    parser.add_argument("--orders", type=int, nargs="+", default=[4, 6, 8])
    parser.add_argument("--steps", type=float, nargs="+")
    parser.add_argument("--dz", type=float, default=0.14)
    parser.add_argument("--window", type=float, default=4.0)
    parser.add_argument("--offsets", type=float, nargs="+", default=[0.0, 0.32])
    args = parser.parse_args()
    print("isolated HE11", he11(), flush=True)
    for offset in args.offsets:
        if args.solver == "yee" and not args.steps:
            parser.error("Specify --steps for the dense Yee comparison")
        for step in args.steps or ([0.04, 0.02] if args.solver == "fem" else [0.02]):
            window = (args.window,) * 2
            if args.solver == "yee":
                window = tuple(round(args.window / (2 * h)) * 2 * h for h in (step, args.dz))
                if not np.allclose(
                    [0.48 / step, 0.28 / args.dz], np.rint([0.48 / step, 0.28 / args.dz])
                ):
                    parser.error("Use a Yee mesh aligned to the strip")
                yee((step, args.dz), window, offset)
            elif args.solver == "fem":
                fem(step, window, offset)
            else:
                for n in args.orders:
                    fourier(n, step, window, offset)
