"""Full-vector mode matching at a planar waveguide-to-fiber butt joint.

The guide occupies x < 0 and the fiber x > 0. Both are uniform along x.
Transverse periodic boundaries discretize the radiation continuum.
"""

from dataclasses import dataclass

import numpy as np

from .waveguide import _operator


@dataclass(frozen=True)
class Joint:
    """Power-normalized scattering between propagating channels at x=0.

    Channels are ordered by decreasing effective index in each lead,
    guide first, then fiber. Rows are outgoing and columns incoming.
    The fiber channels have time-reversed incoming partners. The matrix
    includes propagating box modes, so use fiber_indices for guided power.
    """

    matrix: np.ndarray
    guide_neff: np.ndarray
    fiber_neff: np.ndarray
    fiber_indices: np.ndarray
    overlap: np.ndarray
    residual: float

    def guided_matrix(self, guide_count=1):
        """Return the reciprocal submatrix for selected guide and all guided fiber modes.

        The first guide_count channels must be independently confirmed
        guided. Degenerate fundamental fiber polarizations are aligned by
        the mean transverse electric field in y,z order. Check mode identity
        across wavelengths before interpolating complex amplitudes.
        """
        if not isinstance(guide_count, int) or not 1 <= guide_count <= len(self.guide_neff):
            raise ValueError("Invalid number of guide channels")
        indices = np.r_[np.arange(guide_count), len(self.guide_neff) + self.fiber_indices]
        return self.matrix[np.ix_(indices, indices)]

    @property
    def transmission(self):
        """Guided fiber power per incident guide channel."""
        return np.sum(
            abs(self.matrix[len(self.guide_neff) + self.fiber_indices, : len(self.guide_neff)])
            ** 2,
            axis=0,
        )

    @property
    def reflection(self):
        """Total reflected power, including radiation in the guide lead."""
        return np.sum(abs(self.matrix[: len(self.guide_neff), : len(self.guide_neff)]) ** 2, axis=0)


def _flux(a, b):
    """Hermitian flux form in Fourier coordinates, up to a common area factor."""
    ey, ez, hy, hz = np.split(a, 4)
    fy, fz, gy, gz = np.split(b, 4)
    return (ey.conj().T @ gz - ez.conj().T @ gy + hz.conj().T @ fy - hy.conj().T @ fz) / 2


def _channels(
    eps,
    wavelength,
    spacing,
    order,
    *,
    longitudinal=False,
    stretch=None,
    medium=None,
    integrate_cells=False,
):
    permeability = None
    if stretch is not None:
        eps = eps * stretch
        permeability = np.broadcast_to(stretch * np.eye(3), eps.shape)
    matrix, blocks, ky, kz = map(
        np.asarray,
        _operator(
            eps.astype(complex),
            wavelength,
            spacing,
            order,
            permeability=permeability,
            integrate_cells=integrate_cells,
            layered=longitudinal and eps.shape[1] == 1,
        ),
    )
    if matrix.dtype != np.complex128:
        raise ValueError("Enable jax_enable_x64 for vector mode matching")

    from scipy.linalg import eig

    n, v = eig(matrix)
    if stretch is not None:
        # Select confined branches by phase index and small attenuation.
        guided = (abs(n.real) > medium) & (abs(n.imag) < 1e-3)
        n[guided] = n[guided].real
        if np.any(~guided & (abs(n.imag) < 1e-8)):
            raise ValueError("Unresolved attenuation in absorbing box")
    real = abs(n.imag) < 1e-8
    if np.any(abs(n) < 1e-7):
        raise ValueError("Change transverse window to avoid a channel at cutoff")
    indices = np.flatnonzero(real)
    flux = np.diag(_flux(v[:, indices], v[:, indices])).real
    forward = indices[flux > 0]
    forward = forward[np.argsort(-n[forward].real)]
    neff = n[forward].real
    modes = v[:, forward]
    # Whiten only degenerate eigenspaces, e.g. the fiber polarization pair.
    for group in np.split(np.arange(len(neff)), np.flatnonzero(abs(np.diff(neff)) > 1e-8) + 1):
        if not len(group):
            continue
        a = modes[:, group]
        w, u = np.linalg.eigh(_flux(a, a))
        if w.min() <= 1e-10:
            raise ValueError("Unresolved channel flux")
        modes[:, group] = a @ ((u / np.sqrt(w)) @ u.conj().T)
        # Select a reproducible basis for a degenerate polarization pair.
        # Align the transverse mean electric field by its polar decomposition.
        size = len(matrix) // 4
        rows = [size // 2, size + size // 2]
        central = modes[rows][:, group]
        if len(group) == 2:
            left, singular, right = np.linalg.svd(central)
            if singular[-1] > 1e-8:
                modes[:, group] = modes[:, group] @ (left @ right).conj().T
        elif len(group) == 1:
            anchor = central[np.argmax(abs(central[:, 0])), 0]
            if abs(anchor) > 1e-8:
                modes[:, group] *= np.exp(-1j * np.angle(anchor))
    # Fourier conjugation reverses both transverse harmonic indices.
    e, h = np.split(modes.reshape(4, len(matrix) // 4, len(neff)), 2)
    backward = np.concatenate([e, -h]).conj()
    backward = backward[:, ::-1, :]
    backward = backward.reshape(modes.shape)
    if stretch is not None:
        # Absorbing media break time reversal. Use the actual backward
        # eigenvectors, paired by opposite propagation constants.
        reverse = indices[flux < 0]
        reverse = reverse[np.argsort(n[reverse].real)]
        backward = v[:, reverse]
        norm = -np.diag(_flux(backward, backward)).real
        backward = backward / np.sqrt(norm)
        # Align each reverse branch to its time-reversed partner in the
        # physical part of the box, fixing the reflection phase convention.
        if len(reverse) == len(forward):
            reference = np.concatenate([e, -h]).conj()[:, ::-1, :].reshape(modes.shape)
            phase = np.sum(reference.conj() * backward, axis=0)
            backward *= np.exp(-1j * np.angle(phase))
        if len(reverse) != len(forward) or not np.allclose(n[reverse], -neff, atol=1e-6):
            raise ValueError("Unmatched confined modes. Refine the absorbing box")
    positive = np.column_stack([modes, v[:, n.imag > 1e-8]])
    negative = np.column_stack([backward, v[:, n.imag < -1e-8]])
    if positive.shape != negative.shape or positive.shape[1] * 2 != len(n):
        raise ValueError("Could not separate outgoing and incoming modes")
    if longitudinal:
        # The negative set contains backward propagating channels followed
        # by modes decaying toward negative x.
        plus = np.r_[neff, n[n.imag > 1e-8]]
        minus = np.r_[-neff, n[n.imag < -1e-8]]
        ey, ez, hy, hz = np.split(np.column_stack([positive, negative]), 4)
        ex = np.linalg.solve(
            blocks[2, 2],
            kz[:, None] * hy - ky[:, None] * hz - blocks[2, 0] @ ey - blocks[2, 1] @ ez,
        )
        hx = ky[:, None] * ez - kz[:, None] * ey
        if stretch is not None:
            from .waveguide import _basis

            my, mz = (m.ravel() for m in _basis(eps.shape[:2], order))
            mux = np.fft.fft2(permeability[..., 0, 0]) / np.prod(eps.shape[:2])
            hx = np.linalg.solve(mux[mz[:, None] - mz, my[:, None] - my], hx)
        return neff, positive, negative, plus, minus, np.stack([ex, ey, hx, hy])
    return neff, positive, negative


def match(guide, fiber, wavelength_um, spacing_um, max_order, *, fiber_clad):
    """Match two real positive-definite tensor grids [z,y,3,3] on the same box.

    spacing_um is (dy,dz). fiber_clad is the refractive index of the
    isotropic fiber exterior. Check confinement and window dependence before
    identifying weakly guided modes. Both tensor maps use (x,y,z) axes.
    """
    guide, fiber = map(np.asarray, (guide, fiber))
    if (
        guide.shape != fiber.shape
        or guide.ndim != 4
        or guide.shape[-2:] != (3, 3)
        or min(guide.shape[:2]) < 1
        or len(spacing_um) != 2
        or not np.isfinite([*spacing_um, wavelength_um, fiber_clad]).all()
        or min(*spacing_um, wavelength_um, fiber_clad) <= 0
    ):
        raise ValueError("Use matching tensor grids, positive lengths and cladding index")
    for eps in (guide, fiber):
        if (
            not np.isfinite(eps).all()
            or np.any(eps.imag != 0)
            or not np.allclose(eps, eps.swapaxes(-1, -2), atol=1e-12, rtol=0)
            or np.linalg.eigvalsh(eps).min() <= 0
        ):
            raise ValueError("Use real symmetric positive-definite permittivity")
    ng, gp, gm = _channels(guide, wavelength_um, spacing_um, max_order)
    nf, fp, fm = _channels(fiber, wavelength_um, spacing_um, max_order)
    return _match_channels(ng, gp, gm, nf, fp, fm, fiber_clad)


def _match_channels(ng, gp, gm, nf, fp, fm, fiber_clad):
    guided = np.flatnonzero(nf > fiber_clad)
    if not len(guided):
        raise ValueError("No guided fiber channels above cladding index")
    # Tangential continuity for all incoming propagating channels.
    # Evanescent outgoing waves decay away from the joint on each side.
    lhs = np.column_stack([gm, -fp])
    rhs = np.column_stack([-gp[:, : len(ng)], fm[:, : len(nf)]])
    solution = np.linalg.solve(lhs, rhs)
    residual = np.linalg.norm(lhs @ solution - rhs) / np.linalg.norm(rhs)
    matrix = np.vstack([solution[: len(ng)], solution[len(lhs) // 2 : len(lhs) // 2 + len(nf)]])
    if (
        not np.isfinite(residual)
        or residual > 1e-8
        or not np.allclose(matrix.conj().T @ matrix, np.eye(len(matrix)), atol=1e-7, rtol=0)
        or not np.allclose(matrix, matrix.T, atol=1e-7, rtol=0)
    ):
        raise ArithmeticError("Unresolved interface continuity, channel power or reciprocity")
    return Joint(matrix, ng, nf, guided, _flux(fp[:, guided], gp[:, : len(ng)]), float(residual))


def mode_overlap(source, target, spacing_um):
    """Symmetric flux overlap of two unit-power forward modes on one grid.

    This compares unperturbed modes, omitting the interface scattering.
    The squared magnitude can exceed unity for mismatched impedances.
    """
    if (
        source.electric.shape != target.electric.shape
        or len(spacing_um) != 2
        or min(spacing_um) <= 0
        or not np.isfinite(spacing_um).all()
    ):
        raise ValueError("Use identical grids and positive spacing")
    flux = np.cross(source.electric, target.magnetic.conj()) + np.cross(
        target.electric.conj(), source.magnetic
    )
    return np.sum(flux[..., 0]) * np.prod(spacing_um) * 1e-12 / 4


@dataclass(frozen=True)
class MonitorOverlap:
    """Traveling-wave powers in watts and projection in square-root watts."""

    upward: float
    downward: float
    amplitude: complex

    @property
    def coupled(self):
        return abs(self.amplitude) ** 2


def upward_overlap(electric, magnetic, target, wavelength_um, spacing_um, medium):
    """Project the upward propagating field onto a target on a uniform xy plane.

    Arrays have shape [ny,nx,2] with tangential components in x,y order.
    Supply complex phasors E (V/m), H (A/m) for exp(-i omega t) and
    target tangential E in arbitrary units. spacing_um is (dx,dy).
    The plane lies entirely in a homogeneous lossless nonmagnetic medium
    with refractive index medium. Fields must be collocated. The target
    is continued as upward plane waves in that same medium. Check the
    aperture and sampling and avoid grazing diffraction orders.
    """
    from .waveguide import Z0

    e, h, t = map(np.asarray, (electric, magnetic, target))
    if (
        e.shape != h.shape
        or e.shape != t.shape
        or e.ndim != 3
        or e.shape[-1] != 2
        or min(e.shape[:2]) < 1
        or not all(np.isfinite(a).all() for a in (e, h, t))
    ):
        raise ValueError("Expected finite tangential fields [ny,nx,2]")
    if (
        len(spacing_um) != 2
        or not np.isfinite([wavelength_um, medium, *spacing_um]).all()
        or min(wavelength_um, medium, *spacing_um) <= 0
    ):
        raise ValueError("Expected positive wavelength, refractive index and spacing")
    dx, dy = spacing_um
    ny, nx = e.shape[:2]
    qx, qy = np.meshgrid(
        np.fft.fftfreq(nx, dx) * wavelength_um, np.fft.fftfreq(ny, dy) * wavelength_um
    )
    q = np.hypot(qx, qy)
    mask = q < medium
    if np.any(np.isclose(q, medium, atol=1e-10, rtol=1e-10)):
        raise ValueError("Change aperture to avoid grazing orders")
    kz = np.sqrt(medium**2 - q[mask] ** 2)
    phi = np.arctan2(qy[mask], qx[mask])
    radial = np.stack([np.cos(phi), np.sin(phi)], axis=-1)

    def channels(field):
        f = np.fft.fft2(field, axes=(0, 1), norm="ortho")[mask]
        return np.stack(
            [(f * radial).sum(-1), f[:, 1] * radial[:, 0] - f[:, 0] * radial[:, 1]], axis=-1
        )

    # The traveling waves obey (Hy,-Hx) = ±Y E with Y diagonal in
    # the local tangential p,s basis. Evanescent bins carry no far power.
    admittance = np.stack([medium**2 / kz, kz], axis=-1) / Z0
    weight = np.sqrt(0.5 * dx * dy * 1e-12 * admittance)
    a = channels(e) * weight
    b = channels(h[..., ::-1] * np.array([1.0, -1.0])) * weight / admittance
    upward, downward = (a + b) / 2, (a - b) / 2
    beam = channels(t) * weight
    norm = np.linalg.norm(beam)
    if norm <= np.finfo(float).eps * np.linalg.norm(t) * weight.max():
        raise ValueError("Target has no propagating power")
    return MonitorOverlap(
        float(np.vdot(upward, upward).real),
        float(np.vdot(downward, downward).real),
        complex(np.vdot(beam, upward) / norm),
    )
