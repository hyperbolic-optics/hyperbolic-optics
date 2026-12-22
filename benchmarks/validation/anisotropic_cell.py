#!/usr/bin/env python3
"""Independent NGSolve FEM / RCWA comparison for one rotated biaxial periodic cell.

Run FEM in a separate environment: uv run --no-project --with ngsolve --with numpy
    benchmarks/validation/anisotropic_cell.py fem --output /tmp/fem.json
Run RCWA: uv run python benchmarks/validation/anisotropic_cell.py rcwa --output /tmp/rcwa.json
Units µm; exp(-iωt); air on both sides; reference planes z=0,h.
The FEM code imports no hyperbolic_optics code, material model or Fourier operators.
"""

import argparse
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

PITCH, HEIGHT, WAVELENGTH = 0.6, 0.3, 1.55
SIZE = (0.3, 0.2)


def geometry(case):
    if case == "hbn":
        wavelength = 1e4 / 1560.0
        scale = wavelength / WAVELENGTH
        return PITCH * scale, 0.1 * scale, wavelength, np.array(SIZE) * scale
    return PITCH, HEIGHT, WAVELENGTH, np.array(SIZE)


def tensor(case="dielectric"):
    """Independent Rz Ry Rx rotation; hBN Lorentz parameters are explicit here."""
    x, y, z = np.radians([17.0, 31.0, 23.0])
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    rotation = (
        np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    )
    principal = [2.25, 3.24, 4.0]
    if case == "metal":
        # Synthetic lossy biaxial stress test, no material fit.
        principal = [-8 + 1j, -6 + 1.5j, -10 + 2j]
    if case == "hbn":
        # Caldwell et al., Nat. Commun. 5, 5221 (2014); cm^-1, exp(-iωt).
        def lorentz(einf, to, lo, gamma):
            return einf * (1 + (lo**2 - to**2) / (to**2 - 1560.0**2 - 1j * gamma * 1560.0))

        ordinary = lorentz(4.9, 1360.0, 1614.0, 7.0)
        principal = [ordinary, ordinary, lorentz(2.95, 760.0, 825.0, 2.0)]
    return rotation @ np.diag(principal) @ rotation.T


def _pillar_mesh(pitch, height, size, padding, maxh, crystal_mesh, control):
    import ngsolve as ng
    from netgen.occ import Box, Glue, OCCGeometry, Pnt, Z

    parts = []
    edges = [-padding, -0.5, -0.2, 0.0, height, height + 0.2, height + 0.5, height + padding]
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        box = Box(Pnt(-pitch / 2, -pitch / 2, low), Pnt(pitch / 2, pitch / 2, high))
        box.mat("air")
        if low == -padding:
            box.faces.Min(Z).name = "input"
        if high == height + padding:
            box.faces.Max(Z).name = "output"
        if high == -0.2:
            box.faces.Max(Z).name = "probe_top"
        if low == height + 0.2:
            box.faces.Min(Z).name = "probe_bottom"
        if low == 0.0:
            if control:
                box.mat("crystal")
                parts.append(box)
            else:
                pillar = Box(
                    Pnt(-size[0] / 2, -size[1] / 2, 0), Pnt(size[0] / 2, size[1] / 2, height)
                )
                pillar.mat("crystal")
                if crystal_mesh is not None:
                    pillar.maxh = crystal_mesh
                    pillar.faces.maxh = crystal_mesh
                parts.extend([box - pillar, pillar])
        else:
            parts.append(box)
    shape = Glue(parts)
    for axis in (0, 1):
        left = [f for f in shape.faces if abs(f.center[axis] + pitch / 2) < 1e-8]
        right = [f for f in shape.faces if abs(f.center[axis] - pitch / 2) < 1e-8]
        for i, face in enumerate(left):
            other = min(
                right,
                key=lambda f: sum(
                    (f.center[j] - face.center[j]) ** 2 for j in range(3) if j != axis
                ),
            )
            other.Identify(face, f"periodic{axis}_{i}")
    return ng.Mesh(OCCGeometry(shape).GenerateMesh(maxh=maxh))


def brick_axes(pitch, height, size, padding, cells, grading):
    """Grade distances from each crystal face while preserving the element counts."""
    if not np.isfinite(grading) or grading < 1:
        raise ValueError("Use a finite mesh grading exponent >= 1")

    def interior(length, count):
        t = np.linspace(0, 1, count + 1)
        return length * np.where(t <= 0.5, (2 * t) ** grading / 2, 1 - (2 * (1 - t)) ** grading / 2)

    t = np.linspace(0, 1, cells + 1)[1:] ** grading

    def lateral(width):
        outer = width / 2 + (pitch - width) * t / 2
        return np.r_[-outer[::-1], interior(width, 2 * cells) - width / 2, outer]

    far = np.linspace(0.2, padding, round((padding - 0.2) * 10) + 1)[1:]
    gap = np.r_[0.2 * t, far]
    axes = [lateral(w) for w in size] + [np.r_[-gap[::-1], interior(height, cells), height + gap]]
    if any(np.min(np.diff(a)) < 1e-10 for a in axes):
        raise ValueError("Grading collapses adjacent mesh nodes")
    return axes


def _brick_mesh(pitch, height, size, padding, cells, control, grading=1.0):
    """Fit hexahedra to each face and vary only the outer vacuum layers."""
    import ngsolve as ng
    from ngsolve.meshes import MakeStructured3DMesh

    axes = brick_axes(pitch, height, size, padding, cells, grading)
    counts = [len(a) - 1 for a in axes]
    mesh = MakeStructured3DMesh(
        nx=counts[0],
        ny=counts[1],
        nz=counts[2],
        periodic_x=True,
        periodic_y=True,
        mapping=lambda *p: tuple(
            float(a[round(v * n)]) for a, n, v in zip(axes, counts, p, strict=True)
        ),
    ).ngmesh
    mesh.SetMaterial(1, "air")
    mesh.SetMaterial(2, "crystal")
    mesh.SetBCName(4, "input")
    mesh.SetBCName(5, "output")
    points = mesh.Points()
    for element in mesh.Elements3D():
        x, y, z = np.mean([points[v].p for v in element.vertices], axis=0)
        if 0 < z < height and (control or (abs(x) < size[0] / 2 and abs(y) < size[1] / 2)):
            element.index = 2
    result = ng.Mesh(mesh)
    volume = ng.Integrate(ng.CF(1), result, definedon=result.Materials("crystal"))
    np.testing.assert_allclose(volume, height * (pitch**2 if control else np.prod(size)), rtol=1e-8)
    return result


def fem(
    maxh,
    padding=1.5,
    control=None,
    crystal_mesh=None,
    *,
    case="dielectric",
    angle=0.0,
    azimuth=0.0,
    width_um=None,
    reference_mesh=None,
    element_order=2,
    brick_cells=None,
    adjoint=False,
    grading=1.0,
    local_motion=False,
):
    import ngsolve as ng

    if local_motion and (
        not adjoint or not brick_cells or brick_cells < 2 or reference_mesh is None
    ):
        raise ValueError("Local motion requires an adjoint reference mesh with at least two cells")
    ng.SetNumThreads(2)
    pitch, height, wavelength, size = geometry(case)
    if width_um is not None and reference_mesh is None:
        size[1] = width_um
    # Scale coordinates for comparable mesh settings between infrared and visible cases.
    unit = wavelength / WAVELENGTH
    pitch, height, wavelength, size = pitch / unit, height / unit, wavelength / unit, size / unit
    k = 2 * np.pi / wavelength
    theta, phi = np.radians([angle, azimuth])
    cosine = np.cos(theta)
    p = ng.CF((np.cos(phi), np.sin(phi), 0.0))
    s = ng.CF((-np.sin(phi), np.cos(phi), 0.0))
    q = k * np.sin(theta) * p
    mesh = reference_mesh
    if mesh is None and brick_cells:
        mesh = _brick_mesh(pitch, height, size, padding, brick_cells, control, grading)
    elif mesh is None:
        mesh = _pillar_mesh(pitch, height, size, padding, maxh, crystal_mesh, control)
    else:
        mesh.UnsetDeformation()
    if reference_mesh is not None and width_um is not None:
        # Move vertices linearly inside the pillar and taper to zero at the
        # periodic walls. The same nodal map applies on both periodic x faces.
        displacement = ng.GridFunction(ng.VectorH1(mesh, order=1))
        dy = displacement.components[1]
        width = size[1]
        if local_motion:
            inner = brick_axes(pitch, height, size, padding, brick_cells, grading)[1][
                3 * brick_cells - brick_cells // 2
            ]
        for vertex in mesh.vertices:
            y = vertex.point[1]
            weight = min(abs(y) / width, (pitch / 2 - abs(y)) / (pitch - width))
            if local_motion and abs(y) <= width / 2:
                weight = max(abs(y) - inner, 0) / (width - 2 * inner)
            if adjoint:
                z = vertex.point[2]
                weight *= 1 - max(-z, z - height, 0.0) / padding
            (dof,) = dy.space.GetDofNrs(vertex)
            dy.vec[dof] = np.copysign(weight, y) * (width_um / unit - width)
        mesh.SetDeformation(displacement)
        volume = ng.Integrate(ng.CF(1), mesh, definedon=mesh.Materials("crystal"))
        np.testing.assert_allclose(volume, size[0] * width_um / unit * height, rtol=1e-8)
    space = ng.Periodic(ng.HCurl(mesh, order=element_order, complex=True))
    print(
        dict(
            stage="FEM assembly",
            dofs=space.ndof,
            maxh=maxh,
            crystal_mesh=crystal_mesh,
            padding=padding,
            control=control,
        ),
        flush=True,
    )
    u, v = space.TnT()
    eps = np.eye(3) * (1.0 if control == "empty" else 4.0) if control else tensor(case)
    crystal = ng.CF(tuple(eps.ravel()), dims=(3, 3))
    identity = ng.CF(tuple(np.eye(3).ravel()), dims=(3, 3))
    epsilon = mesh.MaterialCF({"crystal": crystal}, default=identity)
    condense = element_order > 2 or bool(brick_cells)
    form = ng.BilinearForm(space, condense=condense)
    # E = exp(i q·r) u with periodic u. Conjugating the test field reverses i q.
    form += (
        (ng.curl(u) + 1j * ng.Cross(q, u)) * (ng.curl(v) - 1j * ng.Cross(q, v))
        - k * k * (epsilon * u) * v
    ) * ng.dx

    # Exact outgoing impedance for the only propagating (zeroth) order.
    # Other orders decay in the vacuum spacer; vary padding to check their reflection.
    def admittance(a, b):
        return (a * p) * (b * p) / cosine + cosine * (a * s) * (b * s)

    form += -1j * k * admittance(u.Trace(), v.Trace()) * ng.ds("input|output")
    form.Assemble()
    inverse = form.mat.Inverse(space.FreeDofs(coupling=condense), inverse="umfpack")

    def solve(incident, boundary):
        rhs = ng.LinearForm(space)
        rhs += -2j * k * admittance(incident, v.Trace()) * ng.ds(boundary)
        rhs.Assemble()
        field = ng.GridFunction(space)
        # Eliminate element interiors for higher orders, then reconstruct
        # the volume field before evaluating loss and port amplitudes.
        if condense:
            rhs.vec.data += form.harmonic_extension_trans * rhs.vec
        field.vec.data = inverse * rhs.vec
        if condense:
            field.vec.data += form.harmonic_extension * field.vec
            field.vec.data += form.inner_solve * rhs.vec

        return field

    reflection, transmission, fields = [], [], []
    for pol in (cosine * p + ng.CF((0, 0, -np.sin(theta))), s):
        incident = pol * ng.exp(1j * k * cosine * ng.z)
        field = solve(incident, "input")

        def average(cf, boundary):
            return (
                np.array(
                    [
                        ng.Integrate(cf * direction, mesh, definedon=mesh.Boundaries(boundary))
                        for direction in (p / cosine, s)
                    ]
                )
                / pitch**2
            )

        top, bottom, distance = (
            ("input", "output", padding) if brick_cells else ("probe_top", "probe_bottom", 0.2)
        )
        phase = np.exp(-1j * k * cosine * distance)
        r = average(field - incident, top) * phase
        r[0] *= -1  # reflected p shares Hy's sign, so Ex is negative
        reflection.append(r)
        transmission.append(average(field, bottom) * phase)
        fields.append(field)
    sensitivity = {}
    if adjoint and not control and width_um is None:
        if angle != 0 or not brick_cells:
            raise ValueError("The reciprocal width derivative needs normal incidence and bricks")
        # Pull back the H(curl) weak form under a y displacement, tapered
        # to zero at both ports so sources and monitors stay fixed.
        w = size[1]
        inside = ng.IfPos(w / 2 - ng.IfPos(ng.y, ng.y, -ng.y), 1, 0)
        velocity = inside * ng.y / w + (1 - inside) * (
            ng.IfPos(ng.y, pitch / 2, -pitch / 2) - ng.y
        ) / (pitch - w)
        dy = inside / w - (1 - inside) / (pitch - w)
        taper = ng.IfPos(
            -ng.z, 1 + ng.z / padding, ng.IfPos(ng.z - height, 1 - (ng.z - height) / padding, 1)
        )
        dz = ng.IfPos(-ng.z, 1 / padding, ng.IfPos(ng.z - height, -1 / padding, 0))
        # Reciprocal bilinear pairing, without complex conjugation.
        dual = solve(s * ng.exp(-1j * k * (ng.z - height)), "output")
        primal = fields[0]

        def derivative(speed, slope):
            trace = slope * taper / unit
            jac = ng.CF((0, 0, 0, 0, trace, speed * dz / unit, 0, 0, 0), dims=(3, 3))
            curl_weight = jac + jac.trans - trace * identity
            mass_weight = trace * epsilon - jac * epsilon - epsilon * jac.trans
            return ng.Integrate(
                ng.curl(dual) * (curl_weight * ng.curl(primal))
                - k**2 * dual * (mass_weight * primal),
                mesh,
                order=2 * element_order + 4,
            ) / (2j * k * pitch**2)

        def power_slope(dt):
            return float(2 * (transmission[0][1].conjugate() * dt).real)

        dt = derivative(velocity, dy)
        sensitivity = dict(
            dt_ps_per_um=[float(dt.real), float(dt.imag)],
            adjoint_gradient=power_slope(dt),
        )
        if brick_cells > 1:
            # Same face motion, but hold the middle of the crystal fixed.
            # Use an existing node for the kink so each segment is exactly
            # representable by the trilinear displacement field.
            y_nodes = brick_axes(pitch, height, size, padding, brick_cells, grading)[1]
            inner = y_nodes[3 * brick_cells - brick_cells // 2]
            sign = ng.IfPos(ng.y, 1, -1)
            active = ng.IfPos(sign * ng.y - inner, 1, 0)
            rate = 0.5 / (w / 2 - inner)
            local = derivative(
                (1 - inside) * velocity + inside * active * (ng.y - sign * inner) * rate,
                (1 - inside) * dy + inside * active * rate,
            )
            sensitivity.update(
                local_dt_ps_per_um=[float(local.real), float(local.imag)],
                local_gradient=power_slope(local),
                fixed_half_width_um=float(inner * unit),
            )
    loss = ng.CF(tuple(np.asarray(eps).imag.ravel()), dims=(3, 3))
    absorption = np.array(
        [
            [
                k
                / (cosine * pitch**2)
                * ng.Integrate(
                    ng.Conj(a) * (loss * b),
                    mesh,
                    definedon=mesh.Materials("crystal"),
                    order=max(5, 2 * element_order + (2 if brick_cells else 0)),
                )
                for b in fields
            ]
            for a in fields
        ]
    )
    return (
        np.array(reflection).T,
        np.array(transmission).T,
        dict(
            **sensitivity,
            maxh=maxh,
            padding=padding,
            length_unit_um=unit,
            dofs=space.ndof,
            element_order=element_order,
            brick_cells=brick_cells,
            grading=grading,
            control=control,
            crystal_mesh=crystal_mesh,
            volume_absorption_real=absorption.real.tolist(),
            volume_absorption_imag=absorption.imag.tolist(),
        ),
    )


def observables(r, t):
    absorption = np.eye(2) - r.conj().T @ r - t.conj().T @ t
    return {
        f"{name}_{part}": getattr(value, part).tolist()
        for name, value in (("r", r), ("t", t), ("absorption", absorption))
        for part in ("real", "imag")
    }


def width_sample(step, solve):
    minus, plus = solve(-step), solve(step)
    lo, hi = (float(abs(t[1, 0]) ** 2) for r, t in (minus, plus))
    return dict(
        step_um=step,
        T_ps_minus=lo,
        T_ps_plus=hi,
        gradient=(hi - lo) / (2 * step),
        minus=observables(*minus),
        plus=observables(*plus),
    )


def peak_rss_bytes():
    """Process high-water mark, cumulative across all orders in this invocation."""
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def rcwa(
    order,
    forward_only=False,
    *,
    case="dielectric",
    angle=0.0,
    azimuth=0.0,
    factorization="normal",
    grid=None,
    doublings=None,
    width_steps=(),
    edge_width=None,
):
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from hyperbolic_optics import rcwa2d

    pitch, height, wavelength, size = geometry(case)

    def scattering(width, smoothing=edge_width):
        layers = [
            rcwa2d.PatternedLayer(
                height,
                jnp.eye(3),
                (
                    rcwa2d.Shape(
                        rcwa2d.rectangle((0.0, 0.0), (size[0], width)), jnp.asarray(tensor(case))
                    ),
                ),
                edge_width=smoothing,
            )
        ]
        return rcwa2d.crossed_grating_smatrix(
            layers,
            (pitch, pitch),
            wavelength,
            np.radians(angle),
            1.0,
            1.0,
            (order, order),
            azimuth_rad=np.radians(azimuth),
            factorization=factorization,
            grid=grid,
            doublings=doublings,
        ).s

    def timed(fn):
        start = time.perf_counter()
        fn(size[1]).block_until_ready()
        first = time.perf_counter() - start
        samples = []
        for _ in range(3):
            start = time.perf_counter()
            result = fn(size[1]).block_until_ready()
            samples.append(time.perf_counter() - start)
        median = float(np.median(samples))
        memory = result.device.memory_stats() or {}
        return result, dict(
            first_call_s=first,
            warm_median_s=median,
            warm_calls_per_s=1 / median,
            process_peak_rss_bytes=peak_rss_bytes(),
            peak_device_bytes=memory.get("peak_bytes_in_use"),
        )

    forward_fn = jax.jit(scattering)
    result, forward = timed(forward_fn)
    s = np.asarray(result)
    stats = dict(
        order=order,
        harmonics=(2 * order + 1) ** 2,
        device=result.device.device_kind,
        backend=result.device.platform,
        jaxlib=version("jaxlib"),
        host=platform.platform(),
        python=platform.python_version(),
        dtype=str(result.dtype),
        forward=forward,
    )
    if edge_width is not None:
        hard = np.asarray(jax.jit(lambda width: scattering(width, None))(size[1]))
        stats["hard_geometry"] = observables(hard[:2, :2], hard[2:, :2])
        stats["hard_max_delta"] = float(np.max(np.abs(hard[:, :2] - s[:, :2])))
    if width_steps:

        def solve(delta):
            matrix = np.asarray(forward_fn(size[1] + delta))
            return matrix[:2, :2], matrix[2:, :2]

        stats["width_sweep"] = [width_sample(step, solve) for step in width_steps]
    if forward_only:
        jax.clear_caches()
        return s[:2, :2], s[2:, :2], stats
    objective = jax.jit(lambda width: jnp.abs(scattering(width)[3, 0]) ** 2)
    gradient, stats["backward_with_forward"] = timed(jax.jit(jax.grad(objective)))
    finite_difference = {
        str(step): float((objective(size[1] + step) - objective(size[1] - step)) / (2 * step))
        for step in (1e-3, 1e-4, 1e-5)
    }
    jax.clear_caches()
    return (
        s[:2, :2],
        s[2:, :2],
        dict(
            **stats,
            gradient=float(gradient),
            finite_difference=finite_difference,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=("fem", "rcwa"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[2, 4, 6, 8])
    parser.add_argument("--forward-only", action="store_true")
    parser.add_argument("--factorization", choices=("normal", "laurent"), default="normal")
    parser.add_argument("--grid", type=int, nargs=2)
    parser.add_argument("--doublings", type=int)
    parser.add_argument(
        "--edge-width", type=float, help="RCWA box width as a fraction of the period"
    )
    parser.add_argument(
        "--width-steps-um",
        type=float,
        nargs="+",
        help="Central difference half-steps in micrometres",
    )
    parser.add_argument(
        "--shared-mesh", action="store_true", help="Deform one FEM mesh per width sweep"
    )
    parser.add_argument("--case", choices=("dielectric", "hbn", "metal"), default="dielectric")
    parser.add_argument("--angle", type=float, default=0.0, help="Incidence angle in degrees")
    parser.add_argument(
        "--azimuth", type=float, default=0.0, help="Incidence-plane azimuth in degrees"
    )
    parser.add_argument("--element-order", type=int, choices=(1, 2, 3, 4))
    parser.add_argument(
        "--brick-cells", type=int, nargs="+", help="Aligned FEM cells through the pillar height"
    )
    parser.add_argument("--meshes", type=float, nargs="+", default=[0.16, 0.12, 0.09, 0.08])
    parser.add_argument(
        "--crystal-meshes",
        type=float,
        nargs="+",
        help="Local crystal refinement with the finest --meshes vacuum mesh",
    )
    parser.add_argument(
        "--grading", type=float, default=1.0, help="Power-law grading near brick faces"
    )
    parser.add_argument("--adjoint", action="store_true", help="Reciprocal FEM width sensitivity")
    parser.add_argument("--brick-padding", type=float, nargs="+", default=[1.5, 1.0])
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    controls = [(0.09, 1.5, "empty"), (0.09, 1.5, "film")]
    runs = (
        (
            controls
            if args.controls_only
            else [(h, 1.5, None) for h in args.meshes] + [(min(args.meshes), 1.0, None)] + controls
        )
        if args.solver == "fem"
        else [(m, args.forward_only) for m in args.orders]
    )
    if args.solver == "fem" and args.crystal_meshes and not args.controls_only:
        runs = [(min(args.meshes), 1.5, None, h) for h in args.crystal_meshes]
        runs += [(min(args.meshes), 1.0, None, min(args.crystal_meshes))] + controls
    if args.grading != 1.0 and not args.brick_cells:
        parser.error("--grading requires --brick-cells")
    if args.adjoint and (not args.brick_cells or args.angle or args.controls_only):
        parser.error("--adjoint requires normal incidence and --brick-cells on a pillar")
    if args.adjoint and args.width_steps_um and not args.shared_mesh:
        parser.error("Use --shared-mesh to compare the same displacement with --adjoint")
    if any(
        not np.isfinite(p) or p < 0.2 or not np.isclose(10 * p, round(10 * p))
        for p in args.brick_padding
    ):
        parser.error("Use brick padding >= 0.2 in steps of 0.1")
    if args.brick_cells:
        if args.solver != "fem" or args.crystal_meshes or min(args.brick_cells) < 1:
            parser.error("Use positive --brick-cells for FEM without --crystal-meshes")
        runs = [(None, 1.5, c) for c in ("empty", "film")]
        if not args.controls_only:
            runs.extend((None, p, None, n) for n in args.brick_cells for p in args.brick_padding)
    pitch, height, wavelength, size = geometry(args.case)
    if args.width_steps_um and (
        args.controls_only
        or any(not 0 < step < min(size[1], pitch - size[1]) for step in args.width_steps_um)
    ):
        parser.error("Width steps require pillars with both perturbed widths inside the cell")
    if args.shared_mesh and (not args.width_steps_um or args.solver != "fem"):
        parser.error("--shared-mesh requires fem with --width-steps-um")
    if args.edge_width is not None and (args.solver != "rcwa" or not 0 < args.edge_width < 1):
        parser.error("Edge width requires RCWA and a fraction between zero and one")
    if args.element_order is not None and args.solver != "fem":
        parser.error("--element-order requires fem")
    options = dict(
        element_order=args.element_order or 2, adjoint=args.adjoint, grading=args.grading
    )
    if args.solver == "rcwa":
        options = dict(
            factorization=args.factorization,
            grid=args.grid,
            doublings=args.doublings,
            width_steps=args.width_steps_um,
            edge_width=args.edge_width,
        )
    epsilon = tensor(args.case)
    data = dict(
        solver=args.solver,
        shared_mesh=args.shared_mesh,
        **options,
        version=version("ngsolve" if args.solver == "fem" else "jax"),
        case=args.case,
        rotation_deg=[17.0, 31.0, 23.0],
        angle_deg=args.angle,
        azimuth_deg=args.azimuth,
        pitch_um=pitch,
        height_um=height,
        wavelength_um=wavelength,
        size_um=size.tolist(),
        epsilon_real=epsilon.real.tolist(),
        epsilon_imag=epsilon.imag.tolist(),
        runs=[],
    )
    for params in runs:
        start = time.perf_counter()
        if args.brick_cells:
            options["brick_cells"] = params[3] if len(params) > 3 else 1
            params = params[:3]
        if args.shared_mesh and params[2] is None and args.brick_cells:
            unit = wavelength / WAVELENGTH
            options["reference_mesh"] = _brick_mesh(
                pitch / unit,
                height / unit,
                size / unit,
                params[1],
                options["brick_cells"],
                None,
                args.grading,
            )
        elif args.shared_mesh and params[2] is None:
            unit = wavelength / WAVELENGTH
            options["reference_mesh"] = _pillar_mesh(
                pitch / unit,
                height / unit,
                size / unit,
                params[1],
                params[0],
                params[3] if len(params) > 3 else None,
                None,
            )
        else:
            options.pop("reference_mesh", None)
        r, t, row = (fem if args.solver == "fem" else rcwa)(
            *params, case=args.case, angle=args.angle, azimuth=args.azimuth, **options
        )
        if args.solver == "fem" and args.width_steps_um and not row.get("control"):

            def solve(delta):
                return fem(
                    *params,
                    case=args.case,
                    angle=args.angle,
                    azimuth=args.azimuth,
                    width_um=size[1] + delta,
                    **options,
                )[:2]

            row["width_sweep"] = [width_sample(step, solve) for step in args.width_steps_um]
        row.update(seconds=time.perf_counter() - start, **observables(r, t))
        if args.solver == "fem":
            absorption = np.array(row["absorption_real"]) + 1j * np.array(row["absorption_imag"])
            volume = np.array(row["volume_absorption_real"]) + 1j * np.array(
                row["volume_absorption_imag"]
            )
            row["balance_error"] = float(np.max(abs(absorption - volume)))
        if row.get("control"):
            n = 1 if row["control"] == "empty" else 2
            c = np.cos(np.radians(args.angle))
            kz = np.sqrt(n**2 - np.sin(np.radians(args.angle)) ** 2)
            phase = np.exp(2j * np.pi * kz * height / wavelength)
            air, film = np.array([1 / c, c]), np.array([n**2 / kz, kz])
            q = (air - film) / (air + film)
            expected_r = np.diag(q * (1 - phase**2) / (1 - q * q * phase**2) * [-1, 1])
            expected_t = np.diag((1 - q * q) * phase / (1 - q * q * phase**2))
            row["analytic_error"] = float(
                max(np.max(abs(r - expected_r)), np.max(abs(t - expected_t)))
            )
            assert row["analytic_error"] < 0.002, row
        data["runs"].append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, indent=2))
        print(
            {
                k: v
                for k, v in row.items()
                if not k.endswith(("real", "imag")) and k not in ("width_sweep", "hard_geometry")
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
