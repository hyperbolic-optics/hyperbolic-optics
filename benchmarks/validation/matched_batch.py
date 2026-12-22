"""Independent references and matched thickness-gradient timing for two optics tasks."""

import argparse
import json
import platform
from importlib.metadata import version
from time import perf_counter

import numpy as np

from .anisotropic_cell import peak_rss_bytes

AZ = np.pi / 6
NO, NE, NS = 2.2, 2.0, 1.5
PERIOD = 0.8
FILL = 0.5
ANGLE = np.pi / 12


def film_reference(d, wl):
    """Normal-incidence cross-reflection of a rotated uniaxial film."""

    def airy(n):
        a, b = (1 - n) / (1 + n), (n - NS) / (n + NS)
        phase = np.exp(4j * np.pi * d[0] * n / wl)
        return (a + b * phase) / (1 + a * b * phase)

    return abs((airy(NE) - airy(NO)) * np.sin(AZ) * np.cos(AZ)) ** 2


def grating_reference(d, wl, order):
    """Direct TE Fourier eigenproblem and two-interface continuity solve."""
    m = np.arange(-order, order + 1)
    diff = m[:, None] - m
    # Centered ridge. Translation leaves specular power invariant.
    eye = np.eye(len(m))
    eps = eye + (NE**2 - 1) * FILL * np.sinc(FILL * diff)
    q = np.sin(ANGLE) + wl[:, None] / PERIOD * m
    val, u = np.linalg.eigh(eps - eye * q[..., None] ** 2)
    kz = np.sqrt(val + 0j)[:, None, :]
    phase = np.exp(2j * np.pi * d[0] * kz / wl[:, None, None])
    top = np.sqrt(1 - q**2 + 0j)[..., None] * u
    bot = np.sqrt(NS**2 - q**2 + 0j)[..., None] * u
    h = u * kz
    # Unknown forward coefficients at the top, backward at the bottom.
    matrix = np.concatenate(
        [
            np.concatenate([top + h, (top - h) * phase], axis=-1),
            np.concatenate([(bot - h) * phase, bot + h], axis=-1),
        ],
        axis=-2,
    )
    rhs = np.zeros(matrix.shape[:-1] + (1,), complex)
    rhs[:, order, 0] = 2 * np.cos(ANGLE)
    f, b = np.split(np.linalg.solve(matrix, rhs), 2, axis=1)
    r = u @ (f + phase.swapaxes(-1, -2) * b)
    return abs(r[:, order, 0] - 1) ** 2


def jax_solver(name, order):
    import jax
    import jax.numpy as jnp

    if name == "bcm":
        from hyperbolic_optics import bcm

        axis = jnp.array([np.cos(AZ), np.sin(AZ), 0])
        eps = NO**2 * jnp.eye(3) + (NE**2 - NO**2) * jnp.outer(axis, axis)

        def spectrum(d, wl):
            return bcm.solve_stack(eps[None], d, wl, 0.0, 1.0, NS**2).R[..., 0, 1]
    elif name == "rcwa":
        from hyperbolic_optics import rcwa

        def spectrum(d, wl):
            layer = rcwa.lamellar_layer(NE**2 * jnp.eye(3), jnp.eye(3), FILL, d[0])
            return rcwa.solve_grating([layer], PERIOD, wl, ANGLE, 1.0, NS**2, order).R[
                ..., order, 1, 1
            ]
    else:
        import fmmax

        lattice = fmmax.LatticeVectors(u=jnp.array([PERIOD, 0.0]), v=jnp.array([0.0, 1.0]))
        expansion = fmmax.Expansion(
            basis_coefficients=np.array([[m, 0] for m in range(-order, order + 1)])
        )
        grid = jnp.where(jnp.arange(2048)[:, None] < 2048 * FILL, NE**2 + 0j, 1.0 + 0j)

        def solve(d, w):
            k = fmmax.plane_wave_in_plane_wavevector(
                w, jnp.array(ANGLE), jnp.array(0.0), jnp.array(1.0)
            )

            def layer(eps):
                return fmmax.eigensolve_isotropic_media(
                    w, k, lattice, eps, expansion, fmmax.Formulation.FFT
                )

            top = layer(jnp.array([[1.0 + 0j]]))
            stack = fmmax.stack_s_matrix(
                [top, layer(grid), layer(jnp.array([[NS**2 + 0j]]))],
                [jnp.array(0.0), d[0], jnp.array(0.0)],
            )
            return abs(stack.s21[order, order]) ** 2

        spectrum = jax.vmap(solve, in_axes=(None, 0))
    return spectrum


def difftmm(size, repeats):
    import torch
    from difftmm.film_solver_anisotropic import create_eps_matrix_XY, create_jones_matrix_AOIAz

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = torch.tensor([[[NO, NO, NE]]], dtype=torch.complex64, device=device)
    a = torch.tensor([[[AZ - np.pi / 2, -np.pi / 2, 0.0]]], dtype=torch.complex64, device=device)
    zeros = torch.zeros((1, 1), device=device)
    eps = create_eps_matrix_XY(a, n.unsqueeze(1), zeros.unsqueeze(1))[0, 0, 0, 0, 0]
    axis = np.array([np.cos(AZ), np.sin(AZ), 0])
    np.testing.assert_allclose(
        eps.cpu().numpy(), NO**2 * np.eye(3) + (NE**2 - NO**2) * np.outer(axis, axis), atol=1e-6
    )
    wl = torch.linspace(1.45, 1.65, size, device=device)[None]
    d = torch.tensor([[0.37]], device=device)
    w0 = wl.cpu().numpy().ravel().astype(float)
    d0 = d.cpu().numpy().ravel().astype(float)
    fd = (film_reference(d0 + 1e-6, w0) - film_reference(d0 - 1e-6, w0)).mean() / 2e-6
    report = dict(
        solver="difftmm",
        stack="film",
        size=size,
        repeats=repeats,
        python=platform.python_version(),
        platform=platform.platform(),
        backend=device.type,
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        torch=torch.__version__,
        dtype=str(d.dtype),
        difftmm=version("difftmm"),
    )
    for label, expected in (("forward", film_reference(d0, w0)), ("gradient", fd)):
        durations = []
        d.requires_grad_(label == "gradient")
        if device.type == "cuda":
            torch.cuda.synchronize()
        for _ in range(repeats + 1):
            start = perf_counter()
            _, jr = create_jones_matrix_AOIAz(
                a, n, d.to(torch.complex64), wl, 1.0, NS, zeros, zeros
            )
            result = jr[0, :, 0, 0, 0, 1].abs().square()
            if label == "gradient":
                result = torch.autograd.grad(result.mean(), d)[0]
            del jr
            if device.type == "cuda":
                torch.cuda.synchronize()
            durations.append(perf_counter() - start)
        warm = float(np.median(durations[1:]))
        report[label] = dict(
            first_s=durations[0],
            warm_s=warm,
            samples_s=size / warm,
            error=float(np.max(np.abs(result.detach().cpu().numpy() - expected))),
            peak_rss_bytes=peak_rss_bytes(),
            peak_device_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        )
    report["passed"] = report["forward"]["error"] < 1e-5 and report["gradient"]["error"] < 1e-4
    return report


def run(name, size, chunk, remat, repeats, order, accumulate=False):
    if min(size, chunk, repeats, order) < 1 or size % chunk:
        raise ValueError("Use positive counts and a chunk dividing the batch")
    if accumulate and (remat or name == "difftmm"):
        raise ValueError("Use accumulation alone with JAX solvers")
    if name == "difftmm":
        if chunk != size or remat:
            raise ValueError("Chunk and remat options only apply to JAX solvers")
        return difftmm(size, repeats)
    import jax
    import jax.numpy as jnp

    from .planar_batch import profile

    jax.config.update("jax_enable_x64", True)
    d = jnp.array([0.37])
    wl = jnp.linspace(1.45, 1.65, size)
    ref = film_reference if name == "bcm" else lambda d, w: grating_reference(d, w, order)
    report = profile(
        name,
        "film" if name == "bcm" else "grating",
        jax_solver(name, order),
        ref,
        d,
        wl,
        chunk,
        remat,
        repeats,
        accumulate=accumulate,
    )
    if name != "bcm":
        report["order"] = order
    if name == "fmmax":
        report["fmmax"] = version("fmmax")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=["bcm", "rcwa", "fmmax", "difftmm"])
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--chunk", type=int)
    parser.add_argument("--accumulate", action="store_true")
    parser.add_argument("--remat", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.solver,
                args.size,
                args.size if args.chunk is None else args.chunk,
                args.remat,
                args.repeats,
                args.order,
                args.accumulate,
            ),
            allow_nan=False,
        )
    )
