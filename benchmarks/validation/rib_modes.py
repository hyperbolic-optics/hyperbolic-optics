"""Independent mixed-element and staggered-grid solves of an X-cut model rib."""

import argparse

import numpy as np


def material(y, z, angle, width):
    # Assumed 400 nm film, 200 nm etch, oxide cladding throughout.
    core = (z >= -0.2) & (z < 0.2) & ((z < 0) | (abs(y) < width / 2))
    axis = np.array([np.cos(angle), np.sin(angle), 0.0])
    ln = 4.889012 * np.eye(3) + (4.5691614 - 4.889012) * np.outer(axis, axis)
    return np.where(core[..., None, None], ln, 1.444**2 * np.eye(3))


def fem(step, angle, width, window, *, nominal_width=None, fields=False, medium=None, traces=False):
    from scipy.sparse.linalg import LinearOperator, eigs, splu
    from skfem import Basis, BilinearForm, ElementTriN1, ElementTriP1, MeshTri
    from skfem.helpers import curl, grad

    k = 2 * np.pi / 1.55
    y, z = [np.linspace(-d / 2, d / 2, round(d / step) + 1) for d in window]
    if nominal_width is not None:
        # Remap the transverse coordinates, keeping both walls on mesh
        # lines even for width steps much smaller than one element.
        if not 0 < width < window[0] or not 0 < nominal_width < window[0]:
            raise ValueError("Rib must lie inside the transverse window")
        bounds = np.array([-window[0], -nominal_width, nominal_width, window[0]]) / 2
        if not np.allclose((bounds - y[0]) / step, np.rint((bounds - y[0]) / step)):
            raise ValueError("Align nominal rib to the mesh")
        y = np.interp(y, bounds, [-window[0] / 2, -width / 2, width / 2, window[0] / 2])
    mesh = MeshTri.init_tensor(y, z)
    basis = Basis(mesh, ElementTriN1() * ElementTriP1())

    # C(n) E = (curl_transverse E, grad Ex / k - i n E_transverse)
    # after a rotation of the last two curl components. Expand C^H C - eps.
    @BilinearForm
    def constant(t, x, v, u, w):
        eps = material(*w.x, angle, width) if medium is None else medium(*w.x)
        e = (x, t[0], t[1])
        f = (u, v[0], v[1])
        return (curl(t) * curl(v) + np.sum(grad(x) * grad(u), axis=0)) / k**2 - sum(
            e[i] * eps[..., i, j] * f[j] for i in range(3) for j in range(3)
        )

    @BilinearForm
    def linear(t, x, v, u, w):
        return np.sum(v * grad(x) - t * grad(u), axis=0) / k

    @BilinearForm
    def quadratic(t, x, v, u, w):
        return np.sum(t * v, axis=0)

    a, b, c = [form.assemble(basis) for form in (constant, linear, quadratic)]
    b = 1j * b
    shift = 1.95
    lu = splu((a + shift * b + shift**2 * c).tocsc())

    def inverse(v):
        p, q = np.split(v, 2)
        e = lu.solve(-c @ q - (b + shift * c) @ p)
        return np.concatenate((e, p + shift * e))

    op = LinearOperator((2 * basis.N,) * 2, matvec=inverse, dtype=complex)
    values, vec = eigs(op, k=4, tol=1e-9)
    modes = []
    for n, e in zip(shift + 1 / values, vec[: basis.N].T, strict=True):
        t, x = basis.interpolate(e)
        energy = np.sum(abs(t) ** 2 * basis.dx, axis=(1, 2))
        if traces:
            # Z0 (Hz, -Hy) from curl E = i k Z0 H. Integrate on the
            # same quadrature rule on both sides of the butt plane.
            h = n * t + 1j * x.grad / k
            weight = np.sqrt(basis.dx)
            modes.append((float(n.real), np.stack([t * weight, h * weight]).reshape(2, -1)))
        elif fields:
            # Area-average the two triangles in each Yee cell. Use all
            # quadrature points to avoid choosing a trace on the diagonal.
            centroids = mesh.p[:, mesh.t].mean(axis=1)
            iy, iz = [
                np.searchsorted(axis, v) - 1 for axis, v in zip((y, z), centroids, strict=True)
            ]
            integral = np.zeros((len(z) - 1, len(y) - 1, 3), complex)
            vector = np.stack((x, t[0], t[1]), axis=-1)
            np.add.at(integral, (iz, iy), np.sum(vector * basis.dx[..., None], axis=1))
            area = np.outer(np.diff(z), np.diff(y))
            modes.append((float(n.real), integral / area[..., None]))
        else:
            modes.append((float(n.real), float(energy[0] / sum(energy))))
    if fields or traces:
        return sorted(modes, key=lambda m: m[0], reverse=True)
    return sorted(modes, reverse=True)[:2]


def yee(step, angle, width, window, *, boundary=False, fields=False):
    from hyperbolic_optics.waveguide import solve_yee

    y, z = np.meshgrid(*[(np.arange(round(d / step)) + 0.5) * step - d / 2 for d in window])
    eps = material(y, z, angle, width)
    modes = solve_yee(eps, 1.55, (step, step), target_neff=1.95, count=4)
    if fields:
        return modes
    if boundary:
        from hyperbolic_optics.waveguide import sidewall_sensitivity

        core = (eps[..., 2, 2] > 3).astype(float)
        return sidewall_sensitivity(modes[0], eps, step, -0.5 * np.diff(core, axis=1))
    result = []
    for m in modes[:2]:
        energy = np.sum(abs(m.electric[..., 1:]) ** 2, axis=(0, 1))
        result.append((m.neff, float(energy[0] / sum(energy))))
    return result


def compare_fields(step, angle, width, window):
    """Match independent FEM branches to Yee modes and track ±1° changes."""
    from hyperbolic_optics.waveguide import track_mode

    reference = fem(step, angle, width, window, fields=True)
    modes = yee(step, angle, width, window, fields=True)
    neighbors = [
        yee(step, angle + np.radians(sign), width, window, fields=True) for sign in (-1, 1)
    ]
    fem_neighbors = [
        fem(step, angle + np.radians(sign), width, window, fields=True) for sign in (-1, 1)
    ]

    def fem_match(field, candidates):
        scores = sorted(
            (
                (
                    float(
                        abs(np.vdot(field, other)) / (np.linalg.norm(field) * np.linalg.norm(other))
                    ),
                    n,
                )
                for n, other in candidates
            ),
            reverse=True,
        )
        if scores[0][0] < 0.7 or scores[0][0] - scores[1][0] <= 0.1:
            raise ValueError("Ambiguous FEM field match")
        return scores[0][1]

    matches = []
    for index, e in reference[:2]:
        # Only the electric array is read from the reference by track_mode.
        match = track_mode(modes[0]._replace(electric=e, neff=index), modes)
        overlap = abs(np.vdot(e, match.electric)) / (
            np.linalg.norm(e) * np.linalg.norm(match.electric)
        )
        shifts = [track_mode(match, others).neff for others in neighbors]
        lo, hi = [fem_match(e, others) for others in fem_neighbors]
        matches.append(
            dict(
                fem=index,
                fem_per_degree=(hi - lo) / 2,
                yee=match.neff,
                overlap=float(overlap),
                per_degree=(shifts[1] - shifts[0]) / 2,
            )
        )
    if matches[0]["yee"] == matches[1]["yee"]:
        raise ValueError("Both FEM fields selected the same Yee branch")
    return matches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=("fem", "yee", "overlap"))
    parser.add_argument("--steps", nargs="+", type=float, default=[0.05, 0.025])
    parser.add_argument("--window", nargs=2, type=float, default=[4.0, 3.0])
    parser.add_argument("--angle", type=float, default=35.0)
    parser.add_argument("--width", type=float, default=1.0)
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Central differences over 100 nm and 1 degree half-steps",
    )
    parser.add_argument(
        "--boundary",
        action="store_true",
        help="Compare Yee wall integrals or FEM width differences at 10 and 2 nm",
    )
    args = parser.parse_args()
    for h in args.steps:
        if any(
            not np.isclose(d / h, round(d / h))
            for d in (*np.array(args.window) / 2, 0.2, args.width / 2)
        ):
            parser.error("Choose a grid aligned to all interfaces")

        if args.solver == "overlap":
            if args.sweep or args.boundary:
                parser.error("Use overlap without --sweep or --boundary")
            print(h, compare_fields(h, np.radians(args.angle), args.width, args.window), flush=True)
            continue

        def solve(angle, width):
            return (fem if args.solver == "fem" else yee)(h, np.radians(angle), width, args.window)

        if args.boundary:
            angle = np.radians(args.angle)
            if args.solver == "yee":
                print(h, "wall", yee(h, angle, args.width, args.window, boundary=True), flush=True)
            else:
                for dw in (0.01, 0.002):
                    lo, hi = [
                        fem(
                            h, angle, args.width + sign * dw, args.window, nominal_width=args.width
                        )[0]
                        for sign in (-1, 1)
                    ]
                    if min(lo[1], hi[1]) < 0.9:
                        raise ValueError("Fundamental branch changed polarization")
                    print(h, dw, (hi[0] - lo[0]) / (2 * dw), flush=True)
            if not args.sweep:
                continue
        print(h, solve(args.angle, args.width), flush=True)
        if args.sweep:
            if not np.isclose(0.05 / h, round(0.05 / h)):
                parser.error("The width sweep must also align to the mesh")
            for name, da, dw in (("width_um", 0.0, 0.1), ("angle_deg", 1.0, 0.0)):
                lo, hi = [
                    solve(args.angle + sign * da, args.width + sign * dw)[0] for sign in (-1, 1)
                ]
                if min(lo[1], hi[1]) < 0.9:
                    raise ValueError("Fundamental branch changed polarization")
                print(name, (hi[0] - lo[0]) / (2 * (da + dw)), flush=True)
