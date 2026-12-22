"""Bidirectional slab ports from a transverse RCWA supercell.

The finite device propagates along x. Periodicity is imposed only along
z, so the artificial cladding height must be increased independently of
the number of Fourier harmonics. Real isotropic nonmagnetic layers only.
"""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from .coupling import slab_beta
from .rcwa import fourier_coefficients


@dataclass(frozen=True)
class PortResult:
    """Fundamental two-port at the cell ends and all open-channel powers.

    powers[side, order, input] includes the guided mode at index zero.
    Without absorption, channels follow decreasing squared propagation
    constant and closed channels carry zero power. With absorption, the
    modes are nonorthogonal and powers is None. beta gives the lead
    propagation constants in rad/µm with the fundamental first.
    The optional bloch_factor is the complex field multiplier per period
    of the forward branch most similar to the fundamental slab mode.
    """

    matrix: np.ndarray
    powers: np.ndarray | None
    beta: np.ndarray
    bloch_factor: complex | None


def _section(g, thickness, height, k, order, tm, absorber):
    from scipy.linalg import eig, eigh

    m = np.arange(-order, order + 1)
    eye = np.eye(len(m))
    q = np.diag(2 * np.pi * m / (height * k))
    # Shared bottom face at z=0 in every section.
    coeff = np.asarray(
        fourier_coefficients(
            jnp.array([1.0, 0.0]), jnp.array([0.0, thickness / height, 1.0]), 2 * order
        )
    )
    mask = coeff[m[:, None] - m + 2 * order]
    eps = g.clad**2 * eye + (g.core**2 - g.clad**2) * mask
    stretch = eye
    if absorber:
        # Cubic complex coordinate stretch confined to the cladding.
        # Fourier integrals by Gauss quadrature over the two end strips.
        nodes, weights = np.polynomial.legendre.leggauss(max(32, 2 * order))
        t = (nodes + 1) / 2
        edge = (height / 2 - absorber * (1 - t)) / height
        harmonics = np.arange(-2 * order, 2 * order + 1)
        values = (np.cos(2 * np.pi * harmonics[:, None] * edge) @ (weights * t**3)) * (
            absorber / height
        )
        values = values * np.exp(-1j * np.pi * harmonics * g.thickness / height)
        stretch = eye + 4j * values[m[:, None] - m + 2 * order]
    stretched_eps = eps + g.clad**2 * (stretch - eye)
    if tm:
        # Li inverse rule for the derivative normal to the interfaces.
        # H_y and epsilon^-1 dH_y/dx are continuous at the x junctions.
        metric = stretch / g.clad**2 + (g.core**-2 - g.clad**-2) * mask
        operator = stretch - q @ np.linalg.solve(stretched_eps, q)
    else:
        metric = stretch
        operator = stretched_eps - q @ np.linalg.solve(stretch, q)
    if absorber:
        values, fields = eig(operator, metric)
        # Absorber modes can have large real propagation constants.
        # Identify the port by the isolated lead dispersion instead.
        target = slab_beta(g, 2 * np.pi / k, "tm" if tm else "te")
        indices = np.argsort(abs(k * np.sqrt(values) - target))
        fields = fields[:, indices]
        beta = k * np.sqrt(values[indices])
        guided = (beta.real > g.clad * k) & (beta.real < g.core * k) & (abs(beta.imag) < 1e-4 * k)
        beta = np.where(guided, beta.real, np.where(beta.imag < 0, -beta, beta))
    else:
        values, fields = eigh(operator, metric)
        beta = k * np.sqrt(values[::-1] + 0j)
        fields = fields[:, ::-1]
    if np.any(abs(beta) < 1e-8 * k):
        raise ValueError("Change height to avoid a channel at cutoff")
    # Fix the arbitrary eigenvector phase using the zero harmonic.
    fields = fields * np.exp(-1j * np.angle(fields[order]))[None, :]
    return beta, fields, (metric @ fields) * (beta / k)


def _junction(a, b):
    n = len(a[0])
    op = np.block([[a[1], -b[1]], [-a[2], -b[2]]])
    src = np.block([[-a[1], b[1]], [-a[2], -b[2]]])
    s = np.linalg.solve(op, src)
    return s[:n, :n], s[:n, n:], s[n:, :n], s[n:, n:]


def _join(a, b):
    # Port blocks are [out,in], left then right. Eliminate both
    # internal waves in a single linear solve.
    eye = np.eye(len(a[0]))
    x, y = np.hsplit(np.linalg.solve(eye - a[3] @ b[0], np.hstack((a[2], a[3] @ b[1]))), 2)
    return (a[0] + a[1] @ b[0] @ x, a[1] @ (b[1] + b[0] @ y), b[2] @ x, b[3] + b[2] @ y)


def _propagate(section, length):
    phase = np.diag(np.exp(1j * section[0] * length))
    zero = np.zeros_like(phase)
    return zero, phase, phase, zero


def _forward_bloch(period, lead):
    """Match the forward Bloch multiplier of a cell to the incident slab mode."""
    from scipy.linalg import eig

    # S [f_L,b_R] = [b_L,f_R] and [f_R,b_R] = lambda [f_L,b_L].
    # Form a pencil without inverting an evanescent transmission block.
    r, t_back, t, r_back = period
    eye = np.eye(len(r))
    zero = np.zeros_like(eye)
    values, fields = eig(
        np.block([[t, zero], [-r, eye]]), np.block([[eye, -r_back], [zero, t_back]])
    )
    candidates = np.isfinite(values) & (abs(values) <= 1 + 1e-7)
    # Absorber eigenvectors are not orthogonal. Compare reconstructed
    # fields in the slab Fourier basis instead of modal coefficients.
    f, b = np.split(fields, 2)
    basis = lead[1]
    forward, backward = basis @ f, basis @ b
    incident = basis[:, 0]
    score = abs(incident.conj() @ forward) ** 2 / (
        np.vdot(incident, incident).real * np.sum(abs(forward) ** 2 + abs(backward) ** 2, axis=0)
    )
    ranked = np.argsort(np.where(candidates, score, -1))[::-1]
    i, j = ranked[:2]
    if not candidates[i] or score[i] < 0.5 or (candidates[j] and score[i] - score[j] < 0.1):
        raise ValueError("No unique guided Bloch branch")
    return complex(values[i])


def solve(
    grating, wavelength=1.55, polarization="te", *, height=6.0, order=60, absorber=1.5, bloch=False
):
    """Cascade a finite train of ridge and groove sections in a periodic box.

    Set jax_enable_x64 for the RCWA coefficients. Increase order at
    fixed height before studying periodic-image errors. The port planes
    lie at x=0 and x=grating.length. absorber is the thickness in µm of
    each absorbing strip. Set it to zero to check lossless channel power.
    Set bloch=True to solve the infinite-periodic cell alongside the
    finite device. An ambiguous forward branch raises ValueError.
    The Fourier coefficients use JAX. The eigenproblems and cascades
    use CPU SciPy and NumPy and do not propagate gradients.
    """
    import jax

    if not jax.config.jax_enable_x64:
        raise ValueError("Enable jax_enable_x64 for Fourier ports")
    g = grating
    if (
        not np.isfinite([height, wavelength, absorber]).all()
        or not 0 <= absorber < (height - g.thickness) / 2
        or height <= g.thickness
        or wavelength <= 0
        or not isinstance(order, int)
        or order < 1
        or polarization not in ("te", "tm")
    ):
        raise ValueError(
            "Use positive wavelength, valid cladding and absorber widths, order >= 1 and te or tm"
        )
    k = 2 * np.pi / wavelength
    lead, groove = [
        _section(g, t, height, k, order, polarization == "tm", absorber)
        for t in (g.thickness, g.thickness - g.etch)
    ]
    exact = slab_beta(g, wavelength, polarization)
    if (
        lead[0][0].real <= g.clad * k
        or lead[0][0].imag != 0
        or abs(lead[0][0] - exact) > 0.001 * exact
    ):
        raise ValueError("Unresolved fundamental")
    ab = _junction(lead, groove)
    ba = ab[::-1]
    period = _join(_propagate(lead, g.period * g.fill), ab)
    period = _join(_join(period, _propagate(groove, g.period * (1 - g.fill))), ba)
    device = period
    for _ in range(g.periods - 1):
        device = _join(device, period)
    outgoing = np.stack([s[:, 0] for s in device]).reshape(2, 2, -1).transpose(0, 2, 1)
    beta = lead[0]
    matrix = outgoing[:, 0, :]
    if (
        not np.isfinite(matrix).all()
        or np.linalg.norm(matrix, 2) > 1 + 1e-6
        or abs(matrix[0, 1] - matrix[1, 0]) > 1e-5
    ):
        raise ArithmeticError("Refine port basis or absorber before using the two-port")
    powers = None
    if not absorber:
        powers = abs(outgoing) ** 2 * (beta.real / beta[0].real)[None, :, None]
        if not np.allclose(powers.sum(axis=(0, 1)), 1, atol=1e-7, rtol=0):
            raise ArithmeticError("Propagating channels failed power conservation")
    return PortResult(matrix, powers, beta, _forward_bloch(period, lead) if bloch else None)
