"""Full-vector, nonmagnetic waveguide modes in a periodic transverse window.

The sampled relative permittivity is indexed [z, y, component, component]
in the (propagation, left, up) basis. Increase both window and Fourier order
to distinguish localized modes from periodic images and radiation modes.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .rcwa import _fourier_system_matrix

Z0 = 376.730313412  # vacuum impedance in ohms


class Mode(NamedTuple):
    """Forward mode normalized to 1 W. E (V/m) and H (A/m) have shape [z,y,3]."""

    neff: float
    electric: np.ndarray
    magnetic: np.ndarray
    residual: float
    # For Yee modes, corner samples normalized by the discrete flux form.
    electric_corners: np.ndarray | None = None


def _basis(shape, max_order):
    my, mz = max_order
    nz, ny = shape
    if any(not isinstance(m, (int, np.integer)) or m < 0 for m in max_order):
        raise ValueError("Use nonnegative integer orders (my, mz)")
    if ny <= 4 * my or nz <= 4 * mz:
        raise ValueError("Use at least 4*m+1 samples per axis to resolve coefficient differences")
    return np.meshgrid(np.arange(-my, my + 1), np.arange(-mz, mz + 1))


def _operator(
    eps,
    wavelength_um,
    spacing_um,
    max_order,
    *,
    permeability=None,
    layered=False,
    integrate_cells=False,
):
    # Cycle (x,y,z) to (y,z,x) for the existing +z propagation operator.
    my, mz = (a.ravel() for a in _basis(eps.shape[:2], max_order))
    nz, ny = eps.shape[:2]
    dy, dz = spacing_um
    k1 = jnp.asarray(my) * wavelength_um / (ny * dy)
    k2 = jnp.asarray(mz) * wavelength_um / (nz * dz)

    def project(tensor):
        cyclic = jnp.roll(tensor, -1, axis=(-2, -1))
        coeff = jnp.fft.fft2(cyclic, axes=(0, 1)) / (ny * nz)
        dz_order, dy_order = mz[:, None] - mz, my[:, None] - my
        result = coeff[dz_order, dy_order].transpose(2, 3, 0, 1)
        if integrate_cells:
            # Exact Fourier integral of a constant tensor over each pixel.
            # The phase origin remains the center of the first pixel.
            result *= jnp.sinc(dz_order / nz) * jnp.sinc(dy_order / ny)
        return result

    def vertical(tensor):
        # In a z-stratified section Ex, Ey and Dz are continuous.
        # Project the map (Ex,Ey,Dz) -> (Dx,Dy,Ez) and eliminate Dz
        # only after projection. This gives the inverse rule for zz.
        normal = tensor[..., 2:3, 2:3]
        col = tensor[..., :2, 2:3] / normal
        row = tensor[..., 2:3, :2]
        top = jnp.concatenate([tensor[..., :2, :2] - col * row, col], axis=-1)
        bottom = jnp.concatenate([-row / normal, 1 / normal], axis=-1)
        a = project(jnp.concatenate([top, bottom], axis=-2))
        # Cyclic order in project is y,z,x.
        inv = jnp.linalg.inv(a[1, 1])
        result = a - (a[:, 1] @ inv)[:, None] @ a[1, :]
        result = result.at[:, 1].set(a[:, 1] @ inv)
        result = result.at[1, :].set(-inv @ a[1, :])
        return result.at[1, 1].set(inv)

    if layered and ny != 1:
        raise ValueError("Vertical inverse rule requires a single y sample")
    factor = vertical if layered else project
    blocks = factor(eps)
    mu = (
        jnp.einsum("ij,mn->ijmn", jnp.eye(3), jnp.eye(my.size))
        if permeability is None
        else factor(permeability)
    )
    return _fourier_system_matrix(blocks, mu, k1, k2), blocks, k1, k2


def solve_modes(eps, wavelength_um, spacing_um, max_order, *, min_neff, count=2):
    """Select positive-power modes above min_neff by decreasing effective index.

    Supply a lossless positive-definite tensor on a uniform periodic grid.
    Spacing (dy,dz) and wavelength are in µm. max_order is (my,mz).
    The solver uses dense Fourier projection. A small eigenpair residual
    checks the discrete solve only. Verify convergence before using a mode.
    """
    eps = np.asarray(eps)
    if eps.ndim != 4 or eps.shape[-2:] != (3, 3) or not np.isfinite(eps).all():
        raise ValueError("Expected finite [nz, ny, 3, 3] permittivity")
    if (
        not np.allclose(eps, eps.conj().swapaxes(-1, -2), atol=1e-10, rtol=0)
        or np.min(np.linalg.eigvalsh(eps)) <= 0
    ):
        raise ValueError("Use Hermitian positive-definite permittivity")
    if (
        not all(np.isfinite(v) and v > 0 for v in (*spacing_um, wavelength_um))
        or not np.isfinite(min_neff)
        or min_neff < 0
        or count < 1
    ):
        raise ValueError("Invalid spacing, wavelength, minimum index or mode count")
    matrix, blocks, k1, k2 = map(
        np.asarray, _operator(jnp.asarray(eps, dtype=complex), wavelength_um, spacing_um, max_order)
    )
    if matrix.dtype != np.complex128:
        raise ValueError("Enable jax_enable_x64 for the waveguide solver")
    eigenvalues, vectors = np.linalg.eig(matrix)
    my, mz = _basis(eps.shape[:2], max_order)
    area = np.prod(spacing_um) * 1e-12
    modes = []

    def spatial(x, y, z):
        spectrum = np.zeros(eps.shape[:2] + (3,), complex)
        spectrum[mz.ravel(), my.ravel()] = np.stack([x, y, z], axis=-1)
        return np.fft.ifft2(spectrum, axes=(0, 1), norm="forward")

    for i in np.argsort(-eigenvalues.real):
        n = eigenvalues[i]
        if n.real <= min_neff or abs(n.imag) > 1e-8:
            continue
        vector = vectors[:, i]
        ey, ez, hy, hz = np.split(vector, 4)
        ex = np.linalg.solve(
            blocks[2, 2], k2 * hy - k1 * hz - blocks[2, 0] @ ey - blocks[2, 1] @ ez
        )
        hx = k1 * ez - k2 * ey
        e, h = spatial(ex, ey, ez), spatial(hx, hy, hz) / Z0
        power = 0.5 * area * np.cross(e, h.conj())[..., 0].real.sum()
        if power <= 0:
            continue
        scale = np.exp(-1j * np.angle(e.flat[np.abs(e).argmax()])) / np.sqrt(power)
        residual = np.linalg.norm(matrix @ vector - n * vector) / abs(n)
        modes.append(Mode(float(n.real), e * scale, h * scale, float(residual)))
        if len(modes) == count:
            break
    return modes


def index_sensitivity(mode, delta_eps, spacing_um):
    """First-order index derivative for an isolated lossless mode on a fixed grid.

    Supply dεᵣ/dp in the same frame as the solve. Returns dn_eff/dp.
    This volume perturbation requires a smooth material change. Moving sharp
    interfaces needs a boundary derivative or a resolved geometry sweep.
    """
    delta = np.asarray(delta_eps)
    if delta.shape != mode.electric.shape[:-1] + (3, 3):
        raise ValueError("Supply a tensor derivative at each field sample")
    if not np.isfinite(delta).all() or not np.allclose(
        delta, delta.conj().swapaxes(-1, -2), rtol=0, atol=1e-10
    ):
        raise ValueError("Expected a finite Hermitian perturbation")
    if mode.electric_corners is None:
        fields = mode.electric[None]
    else:
        fields = mode.electric_corners
    integral = np.einsum("...i,...ij,...j->...", fields.conj(), delta, fields).sum() / len(fields)
    return float(integral.real * np.prod(spacing_um) * 1e-12 / (4 * Z0))


def track_mode(reference, candidates, *, min_overlap=0.7, min_margin=0.1, min_gap=1e-6):
    """Match a mode by normalized electric-field overlap on an identical grid.

    Include nearby competing modes in candidates. A small index gap or an
    ambiguous match raises instead of silently switching the tracked branch.
    """
    if not candidates:
        raise ValueError("No candidate modes")
    scores = []
    for candidate in candidates:
        a, b = reference.electric, candidate.electric
        if a.shape != b.shape:
            raise ValueError("Use an identical field grid for tracking")
        scores.append(abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))
    best = int(np.argmax(scores))
    for i, candidate in enumerate(candidates):
        if i != best and (
            scores[best] - scores[i] <= min_margin
            or abs(candidates[best].neff - candidate.neff) <= min_gap
        ):
            raise ValueError("Ambiguous mode match near a crossing")
    if scores[best] < min_overlap:
        raise ValueError("Insufficient field overlap")
    return candidates[best]


def _yee_operator(eps, wavelength_um, spacing_um):
    """Assemble the periodic staggered-grid Maxwell operator for +x propagation."""
    from scipy.sparse import bmat, csr_matrix, diags, eye, hstack, vstack

    nz, ny = eps.shape[:2]
    size = nz * ny
    indices = np.arange(size).reshape(nz, ny)
    identity = eye(size, format="csr")
    sy, sz = (identity[np.roll(indices, -1, axis=axis).ravel(), :] for axis in (1, 0))
    dy, dz = spacing_um
    ky, kz = (
        (s - identity) * (-1j * wavelength_um / (2 * np.pi * d)) for s, d in ((sy, dy), (sz, dz))
    )
    # Ex lives on vertices, Ey and Ez on edges. Average the four corner
    # contributions of each cell to the electric energy before elimination.
    corners = [(i @ j, j, i) for i in (identity, sy) for j in (identity, sz)]

    def block(a, b):
        diagonal = diags(eps[..., a, b].ravel())
        return sum(c[a].T @ diagonal @ c[b] for c in corners) * 0.25

    xx = block(0, 0)
    xy, xz = block(0, 1), block(0, 2)
    yy, yz, zz = block(1, 1), block(1, 2), block(2, 2)
    zero = csr_matrix(identity.shape)
    # State vector [Ey, Ez, Z0 Hy, Z0 Hz]. Curl operators on the dual
    # mesh are Hermitian adjoints in the normalized wavevector convention.
    ex = diags(1 / xx.diagonal()) @ hstack([-xy, -xz, kz.getH(), -ky.getH()])
    hx = hstack([-kz, ky, zero, zero])
    matrix = bmat(
        [
            [zero, zero, zero, identity],
            [zero, zero, -identity, zero],
            [-yz.getH(), -zz, zero, zero],
            [yy, yz.getH(), zero, zero],
        ],
        format="csr",
    )

    matrix += vstack(
        [ky @ ex, kz @ ex, ky.getH() @ hx - xz.getH() @ ex, kz.getH() @ hx + xy.getH() @ ex]
    )
    return matrix, ex, hx, corners


def solve_yee(eps, wavelength_um, spacing_um, *, target_neff, count=2):
    """Find forward modes nearest target_neff in a periodic transverse box.

    Use [nz,ny,3,3] cell tensors and (dy,dz) in µm. Set the target just
    above the largest expected index for the fundamental branch. Check
    confinement and repeat for smaller cells and a larger window. Returned
    fields are averaged to cell centers and normalized there to 1 W.
    """
    from scipy.sparse.linalg import eigs

    eps = np.asarray(eps)
    if (
        eps.ndim != 4
        or eps.shape[-2:] != (3, 3)
        or not np.isfinite(eps).all()
        or min(eps.shape[:2]) < 2
    ):
        raise ValueError("Expected a finite [nz, ny, 3, 3] grid with at least two cells per axis")
    if (
        not np.allclose(eps, eps.conj().swapaxes(-1, -2), rtol=0, atol=1e-10)
        or np.min(np.linalg.eigvalsh(eps)) <= 0
    ):
        raise ValueError("Use Hermitian positive-definite permittivity")
    if (
        not all(np.isfinite(v) and v > 0 for v in (*spacing_um, wavelength_um, target_neff))
        or not isinstance(count, int)
        or count < 1
        or count >= 4 * np.prod(eps.shape[:2]) - 1
    ):
        raise ValueError("Invalid spacing, wavelength, target or count")
    matrix, ex, hx, corners = _yee_operator(eps, wavelength_um, spacing_um)
    values, vectors = eigs(matrix, k=count, sigma=target_neff, tol=1e-10)
    modes = []
    area = np.prod(spacing_um) * 1e-12
    for index in np.argsort(-values.real):
        value = values[index]
        if value.real <= 0 or abs(value.imag) > 1e-8:
            continue
        vector = vectors[:, index]
        ey, ez, hy, hz = np.split(vector, 4)
        vertex = ex @ vector
        samples = np.stack(
            [np.stack([c[0] @ vertex, c[1] @ ey, c[2] @ ez], axis=-1) for c in corners]
        )
        e = samples.mean(axis=0)
        # Ey and Hz share the same transverse position, as do Ez and Hy.
        # Use the discrete power for derivatives of the actual eigenproblem.
        flux = 0.5 * area * (np.vdot(hz, ey) - np.vdot(hy, ez)).real / Z0
        h = (
            np.stack(
                [
                    hx @ vector,
                    sum(c[2] @ hy for c in corners) * 0.25,
                    sum(c[1] @ hz for c in corners) * 0.25,
                ],
                -1,
            )
            / Z0
        )
        power = 0.5 * area * np.cross(e, h.conj())[:, 0].real.sum()
        if power <= 0 or flux <= 0:
            continue
        phase = np.exp(-1j * np.angle(e.flat[np.abs(e).argmax()]))
        scale = phase / np.sqrt(power)
        shape = eps.shape[:2] + (3,)
        residual = np.linalg.norm(matrix @ vector - value * vector) / abs(value)
        modes.append(
            Mode(
                float(value.real),
                e.reshape(shape) * scale,
                h.reshape(shape) * scale,
                float(residual),
                samples.reshape((4,) + shape) * phase / np.sqrt(flux),
            )
        )
    return modes


def sidewall_sensitivity(mode, eps, dz_um, velocity):
    """Return dn_eff/dp for moving vertical interfaces of an isolated Yee mode.

    velocity[z, j] is the signed +y displacement in µm per unit parameter
    of the face between cells j and j+1. Use shape [nz, ny-1]. Positive
    velocity expands the left material. For a centered rib width in µm,
    assign -0.5 and +0.5 on the two etched walls and zero elsewhere.
    This continuum boundary integral converges with mesh refinement.
    """
    samples = mode.electric_corners
    eps = np.asarray(eps)
    velocity = np.asarray(velocity)
    nz, ny = mode.electric.shape[:2]
    if samples is None or samples.shape != (4, nz, ny, 3):
        raise ValueError("Supply a Yee mode with corner samples")
    if (
        eps.shape != (nz, ny, 3, 3)
        or not np.isfinite(eps).all()
        or not np.allclose(eps, eps.conj().swapaxes(-1, -2), rtol=0, atol=1e-10)
        or np.min(np.linalg.eigvalsh(eps)) <= 0
    ):
        raise ValueError("Supply the Hermitian positive-definite material grid used for the mode")
    if (
        velocity.shape != (nz, ny - 1)
        or not np.isrealobj(velocity)
        or not np.isfinite(velocity).all()
        or not np.isfinite(dz_um)
        or dz_um <= 0
    ):
        raise ValueError("Expected real face velocities and positive vertical spacing")

    # Corner order is (low y, low z), (low y, high z), then high y.
    # Average the two estimates of continuous Dy/epsilon0 at each endpoint.
    left, right = eps[:, :-1], eps[:, 1:]
    el, er = samples[2:, :, :-1], samples[:2, :, 1:]
    # Ey is sampled half a cell from the wall. Extrapolate on each
    # side only when the next edge belongs to the same material.
    el, er = el.copy(), er.copy()
    same = np.all(left == right, axis=(-2, -1))
    el[:, :, 1:, 1] += 0.5 * same[:, :-1] * np.diff(el[..., 1], axis=2)
    er[:, :, :-1, 1] -= 0.5 * same[:, 1:] * np.diff(er[..., 1], axis=2)
    normal = 0.5 * ((left[..., 1, :] * el).sum(-1) + (right[..., 1, :] * er).sum(-1))
    tangent = (el + er) * np.array([0.5, 0.0, 0.5])

    def density(tensor):
        # Partial Legendre transform at fixed Ex, Ez and Dy/epsilon0.
        dt = np.einsum("...ij,...j->...i", tensor, tangent)
        return (tangent.conj() * dt).sum(-1).real - abs(normal - dt[..., 1]) ** 2 / tensor[
            ..., 1, 1
        ].real

    jump = (density(left) - density(right)).mean(axis=0)
    return float(np.sum(velocity * jump) * dz_um * 1e-12 / (4 * Z0))
