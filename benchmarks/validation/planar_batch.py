"""Profile s reflectance and thickness gradients on one or two isotropic films."""

import argparse
import json
import platform
from importlib.metadata import version
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from .anisotropic_cell import peak_rss_bytes

STACKS = {"single": (1.0, 2.0, 1.5), "bilayer": (1.0, 2.0, 1.375, 1.5)}
ANGLE = np.pi / 6


def reference(d, wl, indices):
    """NumPy recursion from substrate to incident medium."""
    q = np.sqrt(np.square(indices) - np.sin(ANGLE) ** 2)
    r = (q[:-1] - q[1:]) / (q[:-1] + q[1:])
    a = r[-1]
    for i in reversed(range(len(d))):
        b = a * np.exp(4j * np.pi * q[i + 1] * d[i] / wl)
        a = (r[i] + b) / (1 + r[i] * b)
    return np.abs(a) ** 2


def solver(name, indices):
    if name == "tmmax":
        from tmmax.tmm import vectorized_coh_tmm

        data = jnp.array([[[1e-6, 2e-6], [n, n], [0.0, 0.0]] for n in indices], dtype=jnp.float32)

        def spectrum(d, wl):
            r, _ = vectorized_coh_tmm(
                data,
                jnp.arange(len(indices)),
                d * 1e-6,
                wl * 1e-6,
                jnp.array([ANGLE]),
                jnp.array([False]),
            )
            return r.reshape(wl.shape)
    else:
        from hyperbolic_optics import bcm

        eps = jnp.square(jnp.array(indices[1:-1]))[:, None, None] * jnp.eye(3)

        def spectrum(d, wl):
            return bcm.solve_stack(eps, d, wl, ANGLE, 1.0, indices[-1] ** 2).R[..., 1, 1]

    return spectrum


def run(name, size, chunk, remat, repeats, stack):
    if min(size, chunk, repeats) < 1 or size % chunk:
        raise ValueError("Use positive counts and a chunk dividing the batch")
    jax.config.update("jax_enable_x64", name == "bcm")
    indices = STACKS[stack]
    d = jnp.array([0.18, 0.27][: len(indices) - 2])
    wl = jnp.linspace(1.45, 1.65, size)
    spectrum = solver(name, indices)
    return profile(
        name, stack, spectrum, lambda x, w: reference(x, w, indices), d, wl, chunk, remat, repeats
    )


def profile(name, stack, spectrum, ref, d, wl, chunk, remat, repeats, *, accumulate=False):
    """Measure a compiled spectrum and its mean thickness derivative."""
    size = len(wl)
    block = jax.checkpoint(spectrum) if remat else spectrum

    def forward(d, wl):
        if chunk == size:
            return block(d, wl)
        return jax.lax.map(lambda w: block(d, w), wl.reshape(-1, chunk)).reshape(-1)

    if accumulate:
        from hyperbolic_optics.batching import mean_value_and_grad

        def gradient(d, wl):
            return mean_value_and_grad(spectrum, d, wl, chunk_size=chunk)[1]
    else:
        gradient = jax.grad(lambda d, wl: forward(d, wl).mean())
    d0, w0 = np.asarray(d, dtype=float), np.asarray(wl, dtype=float)
    h = 1e-6
    fd = np.array(
        [(ref(d0 + x, w0) - ref(d0 - x, w0)).mean() / (2 * h) for x in h * np.eye(len(d))]
    )
    device = jax.devices()[0]
    report = dict(
        solver=name,
        stack=stack,
        size=size,
        chunk=chunk,
        remat=remat,
        accumulate=accumulate,
        repeats=repeats,
        python=platform.python_version(),
        platform=platform.platform(),
        device=device.device_kind,
        backend=device.platform,
        dtype=str(d.dtype),
        jax=jax.__version__,
        jaxlib=version("jaxlib"),
        tmmax=version("tmmax") if name == "tmmax" else None,
    )
    for label, fn, expected in (
        ("forward", forward, ref(d0, w0)),
        ("gradient", gradient, fd),
    ):
        compiled = jax.jit(fn)
        durations = []
        for _ in range(repeats + 1):
            start = perf_counter()
            result = compiled(d, wl).block_until_ready()
            durations.append(perf_counter() - start)
        warm = float(np.median(durations[1:]))
        memory = compiled.lower(d, wl).compile().memory_analysis()
        stats = device.memory_stats() or {}
        report[label] = dict(
            first_s=durations[0],
            warm_s=warm,
            samples_s=size / warm,
            error=float(np.max(np.abs(np.asarray(result) - expected))),
            peak_rss_bytes=peak_rss_bytes(),
            peak_device_bytes=stats.get("peak_bytes_in_use"),
            compiled_temp_bytes=getattr(memory, "temp_size_in_bytes", None),
        )
    report["passed"] = report["forward"]["error"] < 1e-5 and report["gradient"]["error"] < 1e-4
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=["bcm", "tmmax"])
    parser.add_argument("--stack", choices=STACKS, default="single")
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--chunk", type=int)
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
                args.stack,
            ),
            allow_nan=False,
        )
    )
