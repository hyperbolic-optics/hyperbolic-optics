import numpy as np
import pytest

jax = pytest.importorskip("jax")

from benchmarks.validation.butt_joint import grids  # noqa: E402
from hyperbolic_optics.coupling import fiber_slice  # noqa: E402
from hyperbolic_optics.vector_grating import solve  # noqa: E402


def strip(etch=True, **kwargs):
    lead = grids(0.04, (4.0, 4.0))[0]
    etched = lead.copy()
    if etch:
        etched[53:] = 1.45**2 * np.eye(3)
    with jax.enable_x64():
        return solve(
            lead,
            etched,
            1.55,
            (0.04, 0.04),
            (4, 6),
            periods=6,
            period_um=0.8,
            fill=0.5,
            monitor_row=75,
            medium=1.45,
            **kwargs,
        )


def test_straight_reference_planes():
    s = strip(False, padding_samples=60)
    np.testing.assert_allclose(s.x[[0, -1]], [-1.4875, 6.2875])
    np.testing.assert_allclose(s.reflected, 0, atol=1e-10)
    np.testing.assert_allclose(s.transmitted[1:], 0, atol=1e-10)
    assert s.transmitted[0] == pytest.approx(np.exp(2j * np.pi * 4.8 * s.neff[0] / 1.55))
    assert s.project(np.ones_like(s.electric)).upward < 1e-20


def test_anisotropic_absorber():
    closed = strip()
    assert np.sum(abs(closed.reflected) ** 2 + abs(closed.transmitted) ** 2) == pytest.approx(1)
    s = strip(absorber_um=0.92)
    y = (np.arange(100) - 49.5) * 0.04
    target = fiber_slice(np.hypot(s.x - 2.4, y[:, None]), 1.55, 1.0, 1.52, 1.44)[..., None] * [0, 1]
    p = s.project(target)
    assert p.downward < 0.03 * closed.project(target).downward
    # Finite-box regressions, not independent efficiency estimates.
    np.testing.assert_allclose(
        [abs(s.transmitted[0]) ** 2, p.upward, p.coupled],
        [0.91330708, 0.04007450, 0.00510181],
        rtol=1e-5,
    )


@pytest.mark.parametrize("order", [30, 60])
@pytest.mark.parametrize("channel", [0, 1])
def test_slab_fem(order, channel):
    # Quadratic FEM, 50 nm mesh in benchmarks/validation/finite_grating.py
    z = np.arange(600) * 0.01 - 2.995
    lead = np.where(abs(z) < 0.2, 4.0, 1.45**2)[:, None, None, None] * np.eye(3)
    etched = lead.copy()
    etched[z > 0.1] = 1.45**2 * np.eye(3)
    with jax.enable_x64():
        s = solve(
            lead,
            etched,
            1.55,
            (1.0, 0.01),
            (0, order),
            periods=6,
            period_um=0.8,
            fill=0.5,
            monitor_row=419,
            medium=1.45,
            absorber_um=1.5,
            channel=channel,
            padding_samples=60,
        )
    t = s.transmitted[channel] * np.exp(-2j * np.pi * 4.8 * s.neff[channel] / 1.55)
    beam = fiber_slice(s.x, 1.55, 1.0, 1.52, 1.44, center=2.4)
    if channel:
        # FEM prescribes Hy for TM. Convert to Ex up to a common scale.
        q = np.fft.fftfreq(len(s.x), s.spacing[0]) * 1.55
        beam = np.fft.ifft(np.fft.fft(beam) * np.sqrt(np.maximum(1.45**2 - q * q, 0)))
    p = s.project(beam[None, :, None] * [channel, 1 - channel])
    if channel:
        # Time reversal flips Hy. FEM defines reflection using Hy.
        assert abs(-s.reflected[1] - (-0.00350039 - 0.00144246j)) < 0.0001
        assert abs(t - (0.71558351 - 0.68187305j)) < (0.006 if order == 30 else 0.001)
        assert p.coupled == pytest.approx(0.000892375, rel=0.025 if order == 30 else 0.005)
    else:
        assert abs(t - (0.72112329 - 0.63779224j)) < 0.001
        assert abs(s.reflected[0] - (0.02310848 - 0.01040991j)) < 0.001
        assert p.coupled == pytest.approx(0.01106349, rel=0.01)


def test_invalid_monitor():
    with pytest.raises(ValueError, match="absorbers"):
        strip(absorber_um=1.2)
    with pytest.raises(ValueError, match="dimensions"):
        strip(padding_samples=-1)


def test_direct_angular_integral():
    from benchmarks.validation.compare_grating import aperture
    from hyperbolic_optics.waveguide import Z0

    s = strip(absorber_um=0.92, padding_samples=60)
    x = s.x - 2.4
    y = (np.arange(100) - 49.5) * 0.04
    fields = np.concatenate([s.electric, s.magnetic * Z0], axis=-1) * 1e-6 / np.sqrt(Z0)
    direct = aperture(fields, x, y)
    powers = []
    for offset in (-0.4, 0.0, 0.4):
        beam = fiber_slice(np.hypot(x, y[:, None] - offset), 1.55, 1.0, 1.52, 1.44)
        p = s.project(beam[..., None] * [0.0, 1.0])
        powers.append(p.coupled)
    np.testing.assert_allclose(direct, [p.upward, p.downward, *powers], rtol=1e-10)


def test_duty_sweep_matches_individual_solves():
    from hyperbolic_optics.vector_grating import solve_fills

    lead = grids(0.04, (4.0, 4.0))[0]
    groove = lead.copy()
    groove[53:] = 1.45**2 * np.eye(3)
    args = (lead, groove, 1.55, (0.04, 0.04), (2, 3))
    options = dict(periods=2, period_um=0.8, medium=1.45, monitor_row=75, padding_samples=4)
    with jax.enable_x64():
        fills = (0.625, 0.375)
        results = solve_fills(*args, **options, fills=fills)
        for fill, s in zip(fills, results, strict=True):
            single = solve(*args, **options, fill=fill)
            np.testing.assert_allclose(s.transmitted, single.transmitted, atol=1e-10)
            np.testing.assert_allclose(s.electric, single.electric, atol=1e-6)
        with pytest.raises(ValueError, match="dimensions"):
            solve_fills(*args, **options, fills=[])


def test_fdtd_aperture_crop_preserves_uniform_power_density(tmp_path):
    from benchmarks.validation.compare_grating import aperture_sweep

    ny, nx = 40, 78
    x, y = [(np.arange(n) - (n - 1) / 2) / 10 for n in (nx, ny)]
    path = tmp_path / "plane.npz"
    fields = np.broadcast_to([0.0, 1.0, -1.45, 0.0], (ny, nx, 4))
    np.savez(path, x=x, y=y, fields=fields, resolution=10)
    rows = list(aperture_sweep(path))
    assert [length for length, _ in rows] == [4.8, 5.8, 6.8, 7.8]
    for length, powers in rows:
        assert powers[0] == pytest.approx(length * 4 * 1.45 / 2)
        assert powers[1] < 1e-20


@pytest.mark.slow
def test_single_prism_fdtd_reference():
    # Independent 25 cells/µm Meep run, benchmarks/validation/README.md.
    from benchmarks.validation.vector_grating import simulate

    with jax.enable_x64():
        s, y = simulate(4.0, 4.0, 6, 10, 0.92, 60)
    through = s.transmitted[0] * np.exp(-2j * np.pi * 4.8 * s.neff[0] / 1.55)
    assert abs(through) ** 2 == pytest.approx(0.90942857, abs=0.003)
    assert np.angle(through) == pytest.approx(-0.7583517, abs=0.01)
    for dy, expected in zip((-0.4, 0.0, 0.4), (0.00367928, 0.00460368, 0.00378143), strict=True):
        beam = fiber_slice(np.hypot(s.x - 2.4, y[:, None] - dy), 1.55, 1.0, 1.52, 1.44)
        projection = s.project(beam[..., None] * [0.0, 1.0])
        assert projection.coupled == pytest.approx(expected, rel=0.06)
        assert projection.upward == pytest.approx(0.04231379, rel=0.04)


def test_geometry_comparison_requires_same_grid(tmp_path):
    from benchmarks.validation.compare_grating import compare_geometry

    x, y = [(np.arange(n) - (n - 1) / 2) / 10 for n in (78, 40)]
    data = dict(
        x=x,
        y=y,
        resolution=10,
        fill=0.5,
        width=4.0,
        lateral=False,
        decay=35.0,
        shift_cells=0.0,
        version="test",
    )
    fields = np.broadcast_to([0.0, 1.0, -1.45, 0.0], (40, 78, 4))
    a, b = tmp_path / "prism.npz", tmp_path / "mask.npz"
    np.savez(a, **data, fields=fields, t=0.9, prism=True)
    for shift in (0.0, 0.5):
        np.savez(
            b,
            **data,
            fields=1.1 * fields,
            t=0.9 * np.exp(0.2j),
            prism=False,
            split=False,
            overcut=0.2,
            shift_x=shift,
        )
        if shift:
            with pytest.raises(ValueError, match="shift_x"):
                compare_geometry(a, b)
        else:
            result = compare_geometry(a, b)
            np.testing.assert_allclose(result["relative_percent"], [21] * 3)
            assert result["phase_change_rad"] == pytest.approx(0.2)


def test_integrated_fourier_cells_preserve_subdivided_geometry():
    """Three identical subcells in each direction preserve the physical monitor plane."""
    lead = grids(0.04, (4.0, 4.0))[0]
    groove = lead.copy()
    groove[53:] = 1.45**2 * np.eye(3)

    def subdivide(factor):
        sections = [a.repeat(factor, axis=0).repeat(factor, axis=1) for a in (lead, groove)]
        return solve(
            *sections,
            1.55,
            (0.04 / factor,) * 2,
            (2, 3),
            periods=2,
            period_um=0.8,
            fill=0.5,
            medium=1.45,
            monitor_row=75 * factor + factor // 2,
            integrate_cells=True,
        )

    with jax.enable_x64():
        coarse, fine = subdivide(1), subdivide(3)
    np.testing.assert_allclose(coarse.neff, fine.neff, atol=1e-10, rtol=0)
    np.testing.assert_allclose(coarse.transmitted[0], fine.transmitted[0], atol=1e-10, rtol=0)
    for a, b in [(coarse.electric, fine.electric), (coarse.magnetic, fine.magnetic)]:
        np.testing.assert_allclose(a, b[1::3], atol=1e-6, rtol=1e-9)
