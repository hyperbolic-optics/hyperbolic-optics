"""Independent quadratic FEM scattering reference for six shallow grooves."""

import argparse

import numpy as np


def fem(step, pol):
    from scipy.integrate import simpson
    from scipy.optimize import brentq
    from scipy.sparse.linalg import spsolve
    from scipy.special import j0, k0
    from skfem import Basis, BilinearForm, ElementTriP2, LinearForm, MeshTri

    tm = pol == "tm"
    k = 2 * np.pi / 1.55
    n, m = 2.0, 1.45
    v = 0.2 * k * np.sqrt(n * n - m * m)
    u = brentq(lambda u: u * np.tan(u) - (n / m if tm else 1.0) ** 2 * np.sqrt(v * v - u * u), 0, v)
    beta = np.sqrt((k * n) ** 2 - (u / 0.2) ** 2)
    decay = np.sqrt(beta**2 - (k * m) ** 2)

    def guided(z):
        r = z - 0.2
        tail = np.cos(u) * np.exp(-decay * (abs(r) - 0.2))
        return (
            np.where(abs(r) < 0.2, np.cos(u * r / 0.2), tail),
            np.where(abs(r) < 0.2, -u / 0.2 * np.sin(u * r / 0.2), -np.sign(r) * decay * tail),
        )

    inner = (0.2 + 0.1 * np.sin(2 * u) / u) / (n**2 if tm else 1.0)
    outer = np.cos(u) ** 2 / decay / (m**2 if tm else 1.0)
    norm = inner + outer
    xs = np.linspace(-2.5, 7.3, round(9.8 / step) + 1)
    zs = np.linspace(-2, 2.4, round(4.4 / step) + 1)
    mesh = MeshTri.init_tensor(xs, zs)
    basis = Basis(mesh, ElementTriP2())

    def groove(x, z):
        return (x > 0) & (x < 4.8) & (x % 0.8 > 0.4) & (z > 0.3) & (z < 0.4)

    @BilinearForm(dtype=complex)
    def wave(f, g, w):
        x, z = w.x
        sx = 1 + 4j * np.maximum(abs(x - 2.4) - 3.9, 0) ** 3
        sz = 1 + 4j * np.maximum(abs(z - 0.2) - 1.2, 0) ** 3
        eps = np.where((z > 0) & (z < 0.4) & ~groove(x, z), n * n, m * m)
        return (
            sz / sx * f.grad[0] * g.grad[0]
            + sx / sz * f.grad[1] * g.grad[1]
            - k * k * eps * sx * sz * f * g
        ) / (eps if tm else 1.0)

    @LinearForm(dtype=complex)
    def source(g, w):
        x, z = w.x
        field, dz = guided(z)
        if tm:
            rhs = (1 / n**2 - 1 / m**2) * (1j * beta * field * g.grad[0] + dz * g.grad[1])
        else:
            rhs = k * k * (m * m - n * n) * field * g
        return groove(x, z) * np.exp(1j * beta * x) * rhs

    sol = spsolve(wave.assemble(basis), source.assemble(basis))
    field = sol[basis.nodal_dofs[0]].reshape(len(xs), len(zs))

    def amplitude(x, sign):
        col = field[np.argmin(abs(xs - x))]
        weights = guided(zs)[0] * col
        integral = 0j
        for lo, hi, idx in [(-1.3, 0, m), (0, 0.4, n), (0.4, 1.7, m)]:
            s = (zs >= lo - 1e-8) & (zs <= hi + 1e-8)
            integral += simpson(weights[s], x=zs[s]) / (idx**2 if tm else 1.0)
        return integral * np.exp(-1j * beta * x * sign) / norm

    r = amplitude(-1, -1)
    t = 1 + amplitude(5.8, 1)
    # Independent Fourier sum on the top observation line.
    mask = (xs >= -1.5 - 1e-8) & (xs < 6.3 - 1e-8)
    x = xs[mask]
    f = field[mask, np.argmin(abs(zs - 1.4))]
    q = np.arange(-7, 8) * 2 * np.pi / 7.8
    weight = np.sqrt(np.maximum((k * m) ** 2 - q * q, 0)) / (m * m if tm else 1.0) / 7.8
    transform = step * np.exp(-1j * q[:, None] * x)
    beam = transform @ np.exp(-(((x - 2.4) / 1.5) ** 2))
    overlap = np.vdot(beam, weight * (transform @ f)) / np.sqrt(
        np.vdot(beam, weight * beam).real * beta * norm
    )
    # LP01 root at V=1.9725999565, radius 1 µm, indices 1.52/1.44.
    u, w = 1.5187837676777216, 1.258747971387567
    radius = abs(x - 2.4)
    fiber = transform @ np.where(
        radius <= 1, j0(u * radius), j0(u) * k0(w * np.maximum(radius, 1)) / k0(w)
    )
    amplitude = np.vdot(fiber, weight * (transform @ f)) / np.sqrt(
        np.vdot(fiber, weight * fiber).real * beta * norm
    )
    return complex(r), complex(t), float(abs(overlap) ** 2), float(abs(amplitude) ** 2)


def fd(step, pol):
    from hyperbolic_optics.coupling import FiniteGrating, fiber_slice, solve

    result = solve(FiniteGrating(0.8, 0.5, 6, 0.4, 0.1, 2.0, 1.45), step=step, polarization=pol)
    return (
        complex(result.reflection),
        complex(result.transmission),
        float(abs(result.gaussian(2.4, 1.5)) ** 2),
        float(abs(result.overlap(fiber_slice(result.x, 1.55, 1.0, 1.52, 1.44, center=2.4))) ** 2),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=["fem", "fd"])
    parser.add_argument("--steps", nargs="+", type=float, default=[0.05, 0.025])
    args = parser.parse_args()
    for h in args.steps:
        if not np.isclose(0.1 / h, round(0.1 / h)):
            parser.error("Use a step dividing 0.1 µm")
        for pol in ("te", "tm"):
            print(h, pol, (fem if args.solver == "fem" else fd)(h, pol), flush=True)
