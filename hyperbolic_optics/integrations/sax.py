"""SAX models of planar anisotropic stacks and executed payloads.

Models return ``SDict`` s over ``top@p``, ``top@s``, ``bottom@p`` and
``bottom@s``, keyed ``(in, out)``, from :func:`hyperbolic_optics.bcm.stack_smatrix`.
SAX itself is not imported (it pins JAX below 0.10). See the SAX user guide.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import jax.numpy as jnp

from hyperbolic_optics import bcm

__all__ = [
    "PORTS",
    "fiber_joint_model",
    "guided_grating_model",
    "phase_shifter_model",
    "planar_model",
    "push_pull_model",
    "sdict",
    "structure_sdict",
    "structure_smatrix",
]

PORTS = bcm.PORTS

Material = Any  # a number (isotropic ε), a 3×3 tensor, or a callable wavelength_um → either


def _tensor(material: Material, wavelength_um) -> jnp.ndarray:
    value = material(wavelength_um) if callable(material) else material
    value = jnp.asarray(value, dtype=complex)
    if value.ndim < 2 or value.shape[-2:] != (3, 3):
        value = value[..., None, None] * jnp.eye(3)
    return value


def _scalar(material: Material, wavelength_um) -> jnp.ndarray:
    value = material(wavelength_um) if callable(material) else material
    value = jnp.asarray(value)
    if value.ndim >= 2 and value.shape[-2:] == (3, 3):
        value = value[..., 0, 0]
    return jnp.real(value)


def sdict(smatrix: bcm.PlanarSMatrix) -> dict[tuple[str, str], jnp.ndarray]:
    """SAX's ``SDict`` for a :class:`~hyperbolic_optics.bcm.PlanarSMatrix`: ``(in, out)`` keys."""
    s = smatrix.s
    return {
        (port_in, port_out): s[..., i_out, i_in]
        for i_in, port_in in enumerate(PORTS)
        for i_out, port_out in enumerate(PORTS)
    }


def planar_model(
    layers: Sequence[tuple[Material, Any]],
    eps_top: Material,
    eps_bottom: Material,
    doublings: int = bcm.DEFAULT_DOUBLINGS,
) -> Callable[..., dict[tuple[str, str], jnp.ndarray]]:
    """A SAX model of a planar stack.

    Args:
        layers: ``(material, thickness_um)`` from the top down. A material is
            a number, a 3×3 tensor in the lab frame, or a callable
            ``wavelength_um → ε`` (for dispersion, e.g.
            ``lambda wl: dispersion.at_wavelength("hBN", wl)``).
        eps_top, eps_bottom: The half-spaces (real, positive, isotropic), as
            numbers or callables of the wavelength.
        doublings: Doublings per layer (see :data:`hyperbolic_optics.bcm.DEFAULT_DOUBLINGS`).

    Returns:
        ``model(wl=1.55, kx=0.0, azimuth=0.0) -> SDict``. ``azimuth`` (radians)
        turns every layer about the stack normal, as the payload API's
        ``rotationZ`` does; the plane of incidence stays x-z.
    """
    layers = list(layers)

    def model(wl=1.55, kx=0.0, azimuth=0.0):
        wl = jnp.asarray(wl, dtype=float)
        rotation = bcm.rotation_matrix(0.0, 0.0, jnp.asarray(azimuth, dtype=float))
        if layers:
            tensors = [bcm.rotate_tensor(_tensor(m, wl), rotation) for m, _ in layers]
            tensors = jnp.stack(jnp.broadcast_arrays(*tensors), axis=-3)
            thickness = jnp.stack(
                jnp.broadcast_arrays(*(jnp.asarray(d, dtype=float) for _, d in layers)), axis=-1
            )
        else:
            tensors = jnp.zeros((0, 3, 3), dtype=complex)
            thickness = jnp.zeros((0,))
        smatrix = bcm.stack_smatrix(
            tensors, thickness, wl, jnp.asarray(kx, dtype=float),
            _scalar(eps_top, wl), _scalar(eps_bottom, wl), doublings=doublings,
        )  # fmt: skip
        return sdict(smatrix)

    return model


def structure_smatrix(structure) -> bcm.PlanarSMatrix:
    """The four-port S-matrix of an executed payload, on its scenario grid.

    ``Structure.execute`` computes the response to light from the incident side
    only: 8 of the 16 entries. A SAX circuit also needs light arriving from
    below, so the whole matrix is built here from the executed structure's own
    layer tensors and thicknesses, with the JAX solver (which matches the NumPy
    engine to ~1e-14). Its incident-side entries are the engine's r and t,
    scaled by √(kz_out / kz_in).

    Args:
        structure: A :class:`~hyperbolic_optics.structure.Structure` after
            ``execute``, ending in a ``Semi Infinite Isotropic Layer``.

    Returns:
        :class:`~hyperbolic_optics.bcm.PlanarSMatrix` with ``s`` shaped
        ``[A, B, F, T, 4, 4]``: the canonical axes (incident angle, azimuth,
        frequency, swept thickness), each of size 1 where the scenario does not
        sweep it. The azimuth is already in the tensors, and ``kx`` comes from
        the incident angle in the prism.
    """
    from hyperbolic_optics.layers import IsotropicSemiInfiniteLayer

    if structure.k_0 is None:
        raise ValueError("execute the structure first")
    exit_layer = structure.layers[-1]
    if not isinstance(exit_layer, IsotropicSemiInfiniteLayer):
        raise NotImplementedError(
            f"the exit is a {type(exit_layer).__name__}; the S-matrix needs an isotropic, "
            "lossless exit half-space (a Semi Infinite Isotropic Layer)"
        )
    layers = structure.layers[1:-1]
    thickness_um = [jnp.asarray(layer.thickness) * 1e4 for layer in layers]  # cm -> µm
    grid = jnp.broadcast_shapes(
        jnp.shape(structure.k_x),
        jnp.shape(structure.k_0),
        *(jnp.shape(layer.eps_tensor)[:-2] for layer in layers),
        *(jnp.shape(layer.mu_tensor)[:-2] for layer in layers),
        *(jnp.shape(d) for d in thickness_um),
    )

    def stacked(tensors):
        if not tensors:
            return jnp.zeros(grid + (0, 3, 3), dtype=complex)
        return jnp.stack([jnp.broadcast_to(jnp.asarray(t), grid + (3, 3)) for t in tensors], -3)

    eps = stacked([layer.eps_tensor for layer in layers])
    mu = stacked([layer.mu_tensor for layer in layers])
    thickness = (
        jnp.stack([jnp.broadcast_to(d, grid) for d in thickness_um], -1)
        if layers
        else jnp.zeros(grid + (0,))
    )
    wavelength_um = jnp.broadcast_to(2 * jnp.pi / jnp.asarray(structure.k_0) * 1e4, grid)
    kx = jnp.broadcast_to(jnp.real(jnp.asarray(structure.k_x)), grid)
    return bcm.stack_smatrix(
        eps, thickness, wavelength_um, kx, float(structure.eps_prism),
        float(exit_layer.eps_exit), mu=mu,
    )  # fmt: skip


def structure_sdict(structure) -> dict[tuple[str, str], jnp.ndarray]:
    """SAX's ``SDict`` for an executed payload, values on its grid ``[A, B, F, T]``.

    SAX combines S-matrices elementwise, so these arrays compose with any other
    model evaluated on the same grid (same wavelengths, same ``kx``). Wrap it
    as a SAX model with ``lambda: structure_sdict(structure)``.
    """
    return sdict(structure_smatrix(structure))


def phase_shifter_model(neff: float, dn_dV: float, wavelength_um: float):
    """Reciprocal single-mode SAX model at a fixed reference wavelength.

    Use the effective index and its voltage derivative from a verified
    mode solve. Assumes lossless matched ports and small-signal operation.
    The applied voltage is the differential voltage between the rails.
    """
    import math

    if (
        not all(math.isfinite(x) for x in (neff, dn_dV, wavelength_um))
        or wavelength_um <= 0
        or neff <= 0
    ):
        raise ValueError("Supply finite parameters, positive index and positive wavelength")

    def model(length_um=10.0, voltage=0.0):
        phase = (
            2
            * jnp.pi
            * jnp.asarray(length_um)
            * (neff + dn_dV * jnp.asarray(voltage))
            / wavelength_um
        )
        transmission = jnp.exp(1j * phase)
        return {("o1", "o2"): transmission, ("o2", "o1"): transmission}

    return model


def push_pull_model(lower, upper, wavelength_um):
    """Ideal balanced Mach-Zehnder with two signed (neff, dn_dV) pairs.

    Drive both arms with the same signal voltage. Opposite signs belong
    in the simulated derivatives. A static upper-arm bias in radians
    represents any differential phase outside the active length.
    The two 50:50 splitters are inverse lossless transformations.
    Ports o1,o2 are inputs and o3,o4 outputs for forward incidence.
    """
    bottom = phase_shifter_model(*lower, wavelength_um)
    top = phase_shifter_model(*upper, wavelength_um)

    def model(length_um=1000.0, voltage=0.0, bias_rad=0.0):
        a = bottom(length_um, voltage)["o1", "o2"]
        b = top(length_um, voltage)["o1", "o2"] * jnp.exp(1j * jnp.asarray(bias_rad))
        same, cross = (a + b) / 2, (a - b) / 2
        forward = {
            ("o1", "o3"): same,
            ("o2", "o4"): same,
            ("o1", "o4"): cross,
            ("o2", "o3"): cross,
        }
        return {**forward, **{(j, i): v for (i, j), v in forward.items()}}

    return model


def guided_grating_model(wavelengths_um, matrices):
    """Interpolate passive two-port samples from coupling.guided_matrix.

    Interpolation is linear in complex amplitude and returns NaN outside
    the sampled range. Resolve propagation phase before interpolating.
    """
    import numpy as np

    wl = np.asarray(wavelengths_um, dtype=float)
    data = np.asarray(matrices, dtype=complex)
    if (
        wl.ndim != 1
        or wl.size < 2
        or not np.isfinite(wl).all()
        or wl[0] <= 0
        or np.any(np.diff(wl) <= 0)
        or data.shape != (len(wl), 2, 2)
        or not np.isfinite(data).all()
    ):
        raise ValueError("Expected increasing wavelengths and finite [N,2,2] matrices")
    if np.any(np.linalg.norm(data, ord=2, axis=(-2, -1)) > 1 + 1e-6):
        raise ValueError("Expected passive guided scattering matrices")
    samples = jnp.asarray(data)
    grid = jnp.asarray(wl)
    center = float(wl[len(wl) // 2])

    def model(wl=center):
        return {
            (f"o{i + 1}", f"o{j + 1}"): jnp.interp(
                wl, grid, samples[:, j, i], left=jnp.nan, right=jnp.nan
            )
            for i in range(2)
            for j in range(2)
        }

    return model


def fiber_joint_model(matrix, ports):
    """A fixed-wavelength SAX model for a reduced butt-joint scattering matrix.

    Supply the guided submatrix [out,in] and a unique name for each channel.
    Each channel is a separate port. Omitted channels are matched loads.
    """
    import numpy as np

    ports = tuple(ports)
    data = np.asarray(matrix, dtype=complex)
    if (
        len(ports) < 2
        or not all(isinstance(p, str) and p for p in ports)
        or len(set(ports)) != len(ports)
        or data.shape != (len(ports), len(ports))
        or not np.isfinite(data).all()
    ):
        raise ValueError("Supply a finite square matrix and unique channel names")
    if np.linalg.norm(data, 2) > 1 + 1e-6 or not np.allclose(data, data.T, atol=1e-7, rtol=0):
        raise ValueError("Expected a passive reciprocal joint")
    s = jnp.asarray(data)

    def model():
        return {(src, dst): s[j, i] for i, src in enumerate(ports) for j, dst in enumerate(ports)}

    return model
