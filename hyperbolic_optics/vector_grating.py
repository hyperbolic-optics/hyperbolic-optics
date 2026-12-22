"""Experimental vector modal cascade for finite-width, top-etched gratings.

A transverse periodic box includes radiation returning from image devices.
Use for convergence studies. The upper plane measures the scattered field.
"""

from dataclasses import dataclass

import numpy as np

from .butt_coupling import _channels, upward_overlap
from .waveguide import Z0, _basis


@dataclass(frozen=True)
class VectorResult:
    """One guided input normalized to 1 W, cell-centered x samples in µm."""

    x: np.ndarray
    electric: np.ndarray
    magnetic: np.ndarray
    neff: np.ndarray
    reflected: np.ndarray
    transmitted: np.ndarray
    wavelength: float
    spacing: tuple
    medium: float

    def project(self, target):
        return upward_overlap(
            self.electric, self.magnetic, target, self.wavelength, self.spacing, self.medium
        )


def solve(
    lead,
    etched,
    wavelength_um,
    spacing_um,
    max_order,
    *,
    periods,
    period_um,
    fill,
    monitor_row,
    medium,
    samples_per_period=32,
    padding_samples=0,
    channel=0,
    absorber_um=0.0,
    integrate_cells=False,
):
    """Alternate sections with tensor maps [z,y,3,3] in the (x,y,z) frame.

    The full section starts at x=0. The incident mode index is zero-based
    in decreasing effective index order. Both exterior leads are full.
    The scattered fields have shape [ny,nx,2] and components x,y.
    padding_samples extends the monitor into each lead by that many
    x samples. The guided reference planes stay at the grating ends.
    Vertical cladding strips of thickness absorber_um absorb outgoing
    radiation. The lateral direction remains periodic. With absorption
    only confined channels are reported in reflected and transmitted.
    Without absorption these include the propagating box channels.
    Set integrate_cells=True to integrate the piecewise constant material
    and absorber pixels exactly in the Fourier projection. The default
    uses point samples at their centers.
    """
    return solve_fills(
        lead,
        etched,
        wavelength_um,
        spacing_um,
        max_order,
        periods=periods,
        period_um=period_um,
        fills=(fill,),
        monitor_row=monitor_row,
        medium=medium,
        samples_per_period=samples_per_period,
        padding_samples=padding_samples,
        channel=channel,
        absorber_um=absorber_um,
        integrate_cells=integrate_cells,
    )[0]


def solve_fills(
    lead,
    etched,
    wavelength_um,
    spacing_um,
    max_order,
    *,
    periods,
    period_um,
    fills,
    monitor_row,
    medium,
    samples_per_period=32,
    padding_samples=0,
    channel=0,
    absorber_um=0.0,
    integrate_cells=False,
):
    """Solve several duty cycles with the same cross sections and pitch.

    Return a list of VectorResult objects in input order. The full and
    etched section modes and the two interface matrices are built once.
    Use solve separately if the transverse geometry or materials change.
    The integrate_cells option has the same meaning as in solve.
    """
    fills = tuple(fills)
    lead, etched = map(np.asarray, (lead, etched))
    if (
        lead.shape != etched.shape
        or lead.ndim != 4
        or not isinstance(monitor_row, (int, np.integer))
        or not 0 <= monitor_row < lead.shape[0]
        or lead.shape[-2:] != (3, 3)
        or not isinstance(periods, int)
        or periods < 1
        or not isinstance(samples_per_period, int)
        or samples_per_period < 2
        or not isinstance(padding_samples, int)
        or padding_samples < 0
        or min(lead.shape[:2]) < 1
        or len(spacing_um) != 2
        or not np.isfinite([wavelength_um, *spacing_um, period_um, medium]).all()
        or min(wavelength_um, *spacing_um, period_um, medium) <= 0
        or not fills
        or not all(0 < fill < 1 for fill in fills)
    ):
        raise ValueError("Use matching tensor grids and positive dimensions")
    for eps in (lead, etched):
        if (
            not np.isfinite(eps).all()
            or np.any(eps.imag != 0)
            or not np.allclose(eps, eps.swapaxes(-1, -2), atol=1e-12, rtol=0)
            or np.linalg.eigvalsh(eps).min() <= 0
        ):
            raise ValueError("Expected real symmetric positive-definite tensors")
        if not np.allclose(eps[monitor_row], medium**2 * np.eye(3)):
            raise ValueError("Monitor must lie in homogeneous cladding")
    dy, dz = spacing_um
    nz, ny = lead.shape[:2]
    stretch = None
    if not np.isfinite(absorber_um) or not 0 <= absorber_um < nz * dz / 2:
        raise ValueError("Invalid absorber thickness")
    if absorber_um:
        distance = dz * np.minimum(np.arange(nz) + 0.5, np.arange(nz)[::-1] + 0.5)
        mask = distance < absorber_um
        if (
            mask[monitor_row]
            or not mask.any()
            or not all(np.allclose(e[mask], medium**2 * np.eye(3)) for e in (lead, etched))
        ):
            raise ValueError("Place both absorbers in cladding outside the monitor")
        sz = 1 + 3j * np.maximum(1 - distance / absorber_um, 0) ** 3
        s = np.stack((np.ones(nz), np.ones(nz), sz), axis=-1)
        stretch = sz[:, None, None, None] / (s[:, None, :, None] * s[:, None, None, :])
    k = 2 * np.pi / wavelength_um
    full, groove = [
        _channels(
            eps,
            wavelength_um,
            spacing_um,
            max_order,
            longitudinal=True,
            integrate_cells=integrate_cells,
            stretch=stretch,
            medium=medium,
        )
        for eps in (lead, etched)
    ]
    neff = full[0]
    if not isinstance(channel, int) or not 0 <= channel < len(neff) or neff[channel] <= medium:
        raise ValueError("Select a guided input above the cladding index")
    size = full[1].shape[1]

    def junction(left, right):
        return np.linalg.solve(
            np.column_stack([left[2], -right[1]]), np.column_stack([-left[1], right[2]])
        )

    ab = junction(full, groove)
    ba = junction(groove, full)

    # Work from right to left. Each load maps incident forward
    # amplitudes to outgoing backward amplitudes at the same plane.
    def section(modes, length, s, load):
        r, tb, t, rb = s[:size, :size], s[:size, size:], s[size:, :size], s[size:, size:]
        f = np.exp(1j * k * length * modes[3])
        b = np.exp(-1j * k * length * modes[4])
        through = np.linalg.solve(np.eye(size) - rb @ load, t * f)
        back = r * f + tb @ load @ through
        return b[:, None] * back, (through, back)

    # Synthesize collocated tangential fields from the Fourier coefficients.
    my, mz = (a.ravel() for a in _basis((nz, ny), max_order))
    phase = np.exp(2j * np.pi * (monitor_row * mz / nz + np.arange(ny)[:, None] * my / ny))
    planes = [phase @ m[5] for m in (full, groove)]
    dx = period_um / samples_per_period
    local = (np.arange(samples_per_period) + 0.5) * dx
    pad = padding_samples
    x = (np.arange(-pad, periods * samples_per_period + pad) + 0.5) * dx

    def cascade(fill):
        ridge = period_um * fill
        lengths = (ridge, period_um - ridge)
        load = np.zeros((size, size), complex)
        steps = []
        for _ in range(periods):
            load, second = section(groove, lengths[1], ba, load)
            load, first = section(full, lengths[0], ab, load)
            steps.append((first, second))
        fields = np.empty((4, ny, len(x)), complex)
        incident = np.eye(size, dtype=complex)[:, channel]
        reflected = load @ incident
        for i, pair in enumerate(reversed(steps)):
            for j, (through, back) in enumerate(pair):
                m = (full, groove)[j]
                idx = np.flatnonzero((local >= ridge) == bool(j))
                u = local[idx] - j * ridge
                forward = incident[:, None] * np.exp(1j * k * m[3][:, None] * u)
                backward = (back @ incident)[:, None] * np.exp(
                    1j * k * m[4][:, None] * (u - lengths[j])
                )
                fields[:, :, pad + i * samples_per_period + idx] = planes[j] @ np.vstack(
                    [forward, backward]
                )
                incident = through @ incident
        if pad:
            # Propagate only outgoing waves away from each interface so
            # evanescent modes decay. On the left the launch cancels exactly.
            fields[:, :, :pad] = planes[0][:, :, size:] @ (
                reflected[:, None] * np.exp(1j * k * full[4][:, None] * x[:pad])
            )
            fields[:, :, -pad:] = planes[0][:, :, :size] @ (
                incident[:, None]
                * np.exp(1j * k * full[3][:, None] * (x[-pad:] - periods * period_um))
            )
        # Subtract the exact unperturbed launch. Its evanescent cladding
        # tail leaks into propagating FFT bins on a finite x aperture.
        fields[:, :, pad:] -= planes[0][:, :, channel, None] * np.exp(
            1j * k * neff[channel] * x[pad:]
        )
        fields *= np.sqrt(2 * Z0 / (ny * nz * dy * dz * 1e-12))
        electric, magnetic = np.split(np.moveaxis(fields, 0, -1), 2, axis=-1)
        r, t = reflected[: len(neff)], incident[: len(neff)]
        power = np.sum(abs(r) ** 2 + abs(t) ** 2)
        if (
            not np.isfinite(power)
            or power > 1 + 1e-5
            or (not absorber_um and abs(power - 1) > 1e-7)
        ):
            raise ArithmeticError("Propagating box channels failed power conservation")
        return VectorResult(x, electric, magnetic / Z0, neff, r, t, wavelength_um, (dx, dy), medium)

    return [cascade(fill) for fill in fills]
