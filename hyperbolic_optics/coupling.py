"""Finite 2D surface gratings, invariant along y, with slab ports along x.

Time convention exp(-iωt). TE uses Ey, TM uses Hy. Lengths are in µm.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FiniteGrating:
    """Full-height slab leads and top-etched grooves. First ridge starts at x=0."""

    period: float
    fill: float
    periods: int
    thickness: float
    etch: float
    core: float
    clad: float

    def __post_init__(self):
        if not (
            0 < self.fill < 1
            and 0 <= self.etch < self.thickness
            and self.core > self.clad > 0
            and self.period > 0
            and isinstance(self.periods, int)
            and self.periods > 0
            and np.isfinite([self.thickness, self.period, self.core]).all()
        ):
            raise ValueError("Expected a positive-index partially etched slab grating")

    @property
    def length(self):
        return self.period * self.periods


@dataclass(frozen=True)
class Scattering:
    """Powers relative to the launched fundamental mode, per unit y length.

    Left and right include continuum and guided power. Guided amplitudes
    use a phase origin at x=0 for both leads.
    """

    reflection: complex
    transmission: complex
    left: float
    right: float
    up: float
    down: float
    x: np.ndarray
    field: np.ndarray
    wavelength: float
    clad: float
    polarization: str
    incident_flux: float
    step: float
    beta: float

    @property
    def balance_error(self):
        return self.left + self.right + self.up + self.down - 1

    def gaussian(self, center, waist, angle_deg=0.0):
        """Amplitude into a 2D Gaussian at the upper monitor.

        Waist is the 1/e field radius along x. Tilt is toward +x from +z.
        Project on propagating plane waves with normal flux weights.
        """
        if (
            not np.isfinite([center, waist, angle_deg]).all()
            or not waist > 0
            or not abs(angle_deg) < 90
        ):
            raise ValueError("Expected positive waist and tilt within ±90 degrees")
        k = 2 * np.pi * self.clad / self.wavelength
        offset = self.x - center
        beam = np.exp(-((offset / waist) ** 2) + 1j * k * np.sin(np.radians(angle_deg)) * offset)
        return self.overlap(beam)

    def overlap(self, beam):
        """Outgoing amplitude for a target Ey (TE) or Hy (TM) sampled at x.

        Uses an angular spectrum on the finite aperture. The target must
        decay before either edge. This projects the scattered field only.
        """
        beam = np.asarray(beam)
        if beam.shape != self.x.shape or not np.isfinite(beam).all():
            raise ValueError("Expected a finite target field on the monitor grid")
        k = 2 * np.pi * self.clad / self.wavelength
        h = self.x[1] - self.x[0]
        q = 2 * np.pi * np.fft.fftfreq(len(self.x), h)
        transverse = q if self.step == 0 else 2 * np.sin(q * self.step / 2) / self.step
        kz = np.sqrt(np.maximum(k * k - transverse**2, 0))
        weight = kz * np.sqrt(np.maximum(1 - (kz * self.step / 2) ** 2, 0))
        weight *= h / (self.clad**2 if self.polarization == "tm" else 1.0)
        a, b = (np.fft.fft(v, norm="ortho") for v in (self.field, beam))
        norm = np.vdot(b, weight * b).real
        if norm <= np.finfo(float).eps * np.vdot(b, b).real * weight.max():
            raise ValueError("No propagating power in target")
        return np.vdot(b, weight * a) / np.sqrt(norm * self.incident_flux)


def solve(
    grating,
    wavelength=1.55,
    polarization="te",
    *,
    step=0.025,
    padding=1.5,
    pml=1.0,
    height=1.0,
    reverse=False,
):
    """Scatter the fundamental slab mode with a cell-centered finite difference solve.

    Set reverse=True to mirror the geometry about its midpoint, keeping
    the input on the left in the mirrored coordinate frame.
    Align all material interfaces and box lengths to the grid. Padding
    separates the flux contour from the grating ends. Height is the gap
    from either slab face to the flux contour. A scattered-field formulation
    leaves the incident field out of the absorbing boundary layers.
    """
    from scipy.linalg import eigh_tridiagonal
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve

    g = grating
    if (
        polarization not in ("te", "tm")
        or not np.isfinite([step, wavelength, padding, pml, height]).all()
        or min(step, wavelength, padding, pml, height) <= 0
    ):
        raise ValueError("Expected te or tm and finite positive lengths")

    def cells(d):
        n = round(d / step)
        if not np.isclose(n * step, d, rtol=0, atol=1e-9):
            raise ValueError("Align all interfaces and box lengths to the grid")
        return n

    npml = cells(pml)
    if npml < 4 or cells(padding) < 2 or cells(height) < 2:
        raise ValueError("Use at least four PML cells and two monitor padding cells")
    if 2 * np.pi * g.core * step / wavelength >= 2:
        raise ValueError("Grid too coarse for the core wavelength")
    period, ridge = cells(g.period), cells(g.period * g.fill)
    slab, etch = cells(g.thickness), cells(g.etch)
    ix = np.arange(-cells(padding) - npml, period * g.periods + cells(padding) + npml)
    iz = np.arange(-cells(height) - npml, slab + cells(height) + npml)
    x = (ix + 0.5) * step
    nz, nx = len(iz), len(ix)
    k = 2 * np.pi / wavelength
    tm = polarization == "tm"

    def medium(core):
        epsilon = np.where(core, g.core**2, g.clad**2)
        return (1 / epsilon, np.ones_like(epsilon)) if tm else (np.ones_like(epsilon), epsilon)

    def face(a, b):
        return 2 * a * b / (a + b)

    a, b = medium((iz >= 0) & (iz < slab))
    az = face(a[:-1], a[1:])
    diag = (k * k * b - (np.r_[a[0], az] + np.r_[az, a[-1]]) / step**2) / a
    off = az / np.sqrt(a[:-1] * a[1:]) / step**2
    vals, vecs = eigh_tridiagonal(diag, off, select="i", select_range=(nz - 1, nz - 1))
    if not (k * g.clad < np.sqrt(vals[0]) < 2 / step):
        raise ValueError("No resolved guided input mode")
    beta = 2 * np.arcsin(np.sqrt(vals[0]) * step / 2) / step
    profile = vecs[:, 0] / np.sqrt(a)
    profile *= np.sign(profile[np.abs(profile).argmax()])
    incident = profile[:, None] * np.exp(1j * beta * x)
    flux = np.sin(beta * step)
    groove = (ix >= 0) & (ix < period * g.periods) & (ix % period >= ridge)
    if reverse:
        groove = groove[::-1]
    aa, bb = medium((iz[:, None] >= 0) & (iz[:, None] < slab - etch * groove))

    def stretch(n):
        distance = np.minimum(np.arange(n) + 0.5, np.arange(n)[::-1] + 0.5)
        return 1 + 4j * np.maximum(1 - distance / (npml - 1), 0) ** 3

    sx, sz = stretch(nx)[None, :], stretch(nz)[:, None]

    def operator(a, b):
        ax = face(a[:, :-1], a[:, 1:]) * sz / (0.5 * (sx[:, :-1] + sx[:, 1:]))
        az = face(a[:-1], a[1:]) * sx / (0.5 * (sz[:-1] + sz[1:]))
        main = (k * step) ** 2 * b * sx * sz
        main[:, :-1] -= ax
        main[:, 1:] -= ax
        main[:-1] -= az
        main[1:] -= az
        side = np.pad(ax, ((0, 0), (0, 1))).ravel()[:-1]
        return diags(
            [az.ravel(), side, main.ravel(), side, az.ravel()], [-nx, -1, 0, 1, nx], format="csc"
        )

    matrix = operator(aa, bb)
    background = operator(np.broadcast_to(a[:, None], aa.shape), b[:, None])
    source = (background - matrix) @ incident.ravel()
    scattered = spsolve(matrix, source).reshape(nz, nx)
    total = scattered + incident
    j = npml

    def outward(u, v, weight):
        return float(np.imag(np.vdot(u, weight * v)) / flux)

    inside = slice(j, -j)
    incident_fraction = np.sum(a[inside] * profile[inside] ** 2)
    left = outward(total[inside, j], total[inside, j - 1], a[inside]) + incident_fraction
    right = outward(total[inside, -j - 1], total[inside, -j], a[inside])
    top = outward(total[-j - 1, inside], total[-j, inside], a[-j])
    bottom = outward(total[j, inside], total[j - 1, inside], a[j])

    # Remove the incident tail from the transmitted face accounting so
    # unetched leads give exactly unit transmission across the finite box.
    right += 1 - incident_fraction

    def project(index, direction):
        p = profile * a
        u, v = p @ scattered[:, index], p @ scattered[:, index + direction]
        return (
            (v - u * np.exp(-1j * beta * step))
            / (2j * flux)
            * np.exp(-1j * direction * beta * x[index])
        )

    return Scattering(
        project(j, -1),
        1 + project(-j - 1, 1),
        left,
        right,
        top,
        bottom,
        x[inside],
        scattered[-j - 1, inside],
        wavelength,
        g.clad,
        polarization,
        flux,
        step,
        float(beta),
    )


def fiber_slice(x, wavelength, radius, core, clad, *, center=0.0, angle_deg=0.0, medium=1.0):
    """Weak-guidance LP01 field along a diameter of a step-index fiber.

    Use the radius and indices of a single-mode fiber. Tilt adds a phase
    ramp at the monitor in the external medium. This 1D cut excludes lateral
    confinement along y, facet reflection and vector polarization corrections.
    """
    from scipy.optimize import brentq
    from scipy.special import j0, j1, k0e, k1e

    if (
        not np.isfinite([wavelength, radius, core, clad, center, angle_deg, medium]).all()
        or min(wavelength, radius, medium) <= 0
        or not core > clad > 0
        or abs(angle_deg) >= 90
    ):
        raise ValueError("Expected positive fiber parameters and a forward tilt")
    v = 2 * np.pi * radius * np.sqrt(core**2 - clad**2) / wavelength
    if not 1 <= v < 2.4048255577:
        raise ValueError("Use a single-mode fiber with 1 ≤ V < 2.4048255577")

    def residual(u):
        w = np.sqrt(v * v - u * u)
        return u * j1(u) / j0(u) - w * k1e(w) / k0e(w)

    u = brentq(residual, 0, v * (1 - 1e-14))
    w = np.sqrt(v * v - u * u)
    dx = np.asarray(x) - center
    r = abs(dx) / radius
    exterior = np.maximum(1, r)
    tail = j0(u) * k0e(w * exterior) / k0e(w) * np.exp(w * (1 - exterior))
    profile = np.where(r <= 1, j0(u * r), tail)
    return profile * np.exp(2j * np.pi * medium * np.sin(np.radians(angle_deg)) * dx / wavelength)


def slab_beta(grating, wavelength, polarization):
    """Exact fundamental propagation constant of the symmetric slab, in rad/µm."""
    from scipy.optimize import brentq

    g = grating
    if polarization not in ("te", "tm") or not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("Use te or tm with a finite positive wavelength")
    k = 2 * np.pi / wavelength
    v = k * g.thickness * np.sqrt(g.core**2 - g.clad**2) / 2
    ratio = (g.core / g.clad) ** 2 if polarization == "tm" else 1.0
    u = brentq(lambda u: u * np.tan(u) - ratio * np.sqrt(v * v - u * u), 0, min(v, np.pi / 2))
    return np.sqrt((k * g.core) ** 2 - (2 * u / g.thickness) ** 2)


def guided_matrix(grating, wavelength=1.55, polarization="te", **settings):
    """Reduced two-port matrix [out,in] at x=0 and x=length.

    Solve both launch directions. Radiation and other guided channels
    leave this reduced network. Require reciprocal, passive results.
    """
    left, right = (
        solve(grating, wavelength, polarization, reverse=r, **settings) for r in (False, True)
    )
    # The scattered transmission is relative to an unetched numerical slab.
    # Restore its physical phase without the grid's dispersion error.
    phase = np.exp(1j * slab_beta(grating, wavelength, polarization) * grating.length)
    matrix = np.array(
        [
            [left.reflection, right.transmission * phase],
            [left.transmission * phase, right.reflection],
        ]
    )
    if max(abs(s.balance_error) for s in (left, right)) > 1e-7:
        raise ArithmeticError("Flux contour failed to balance")
    if abs(matrix[0, 1] - matrix[1, 0]) > 1e-3 or np.linalg.norm(matrix, 2) > 1 + 1e-6:
        raise ArithmeticError("Refine ports and absorbing boundaries before circuit export")
    return matrix
