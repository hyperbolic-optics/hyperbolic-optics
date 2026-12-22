import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
from hyperbolic_optics.waveguide import index_sensitivity, solve_modes  # noqa: E402


def test_full_tensor_plane_wave_and_power():
    eps = np.array([[4, 1, 0.3], [1, 5, 0.2], [0.3, 0.2, 3.0]])
    transverse = eps[1:, 1:] - np.outer(eps[1:, 0], eps[0, 1:]) / eps[0, 0]
    modes = solve_modes(eps[None, None], 1.55, (2, 3), (0, 0), min_neff=1.0)
    np.testing.assert_allclose(
        [m.neff for m in modes], np.sqrt(np.linalg.eigvalsh(transverse)[::-1]), atol=1e-12
    )
    for mode in modes:
        e, h = mode.electric, mode.magnetic
        assert abs(eps[0] @ e[0, 0]) < 1e-6
        assert mode.residual < 1e-12
        power = 0.5 * 6e-12 * np.cross(e, h.conj())[0, 0, 0].real
        assert power == pytest.approx(1.0)


def test_slab_limit():
    z = (np.arange(400) - 199.5) * 0.01
    eps = np.where(abs(z) < 0.3, 4.0, 1.45**2)[:, None, None, None] * np.eye(3)
    modes = solve_modes(eps, 1.55, (1, 0.01), (0, 40), min_neff=1.45)
    # Even TE and TM roots of u tan(u) = (1 or n_core²/n_clad²) sqrt(V²-u²)
    np.testing.assert_allclose(
        [m.neff for m in modes], [1.83750525, 1.77287797], atol=0.0021, rtol=0
    )


def test_strip_against_femwell():
    from benchmarks.validation.strip_modes import fourier

    np.testing.assert_allclose(fourier(5), [1.70791523, 1.66444962], atol=0.01, rtol=0)


def test_orientation_sensitivity():
    y, z = np.meshgrid((np.arange(40) - 19.5) * 0.08, (np.arange(32) - 15.5) * 0.08)
    core = ((abs(y) < 0.5) & (abs(z) < 0.3))[..., None, None]

    def tensor(a):
        axis = np.array([np.cos(a), np.sin(a), 0.0])
        return np.where(core, 5.4 * np.eye(3) - 0.4 * np.outer(axis, axis), 2.1 * np.eye(3))

    def mode(a):
        return solve_modes(tensor(a), 1.55, (0.08, 0.08), (2, 2), min_neff=1.45)[0]

    a, h = 0.7, 1e-5
    slope = index_sensitivity(mode(a), (tensor(a + h) - tensor(a - h)) / (2 * h), (0.08, 0.08))
    assert abs(slope) > 1e-4
    assert slope == pytest.approx((mode(a + h).neff - mode(a - h).neff) / (2 * h), rel=1e-5)


def test_tracking_rejects_crossing():
    from hyperbolic_optics.waveguide import track_mode

    modes = solve_modes(np.diag([4.0, 5.0, 3.0])[None, None], 1.55, (1, 1), (0, 0), min_neff=1.0)
    assert track_mode(modes[0], modes[::-1]) is modes[0]
    with pytest.raises(ValueError, match="Ambiguous"):
        track_mode(modes[0], [modes[0], modes[1]._replace(neff=modes[0].neff)])


def test_yee_strip_matches_independent_mesh():
    from benchmarks.validation.strip_modes import yee

    np.testing.assert_allclose(yee(0.04), [1.70791523, 1.66444962], atol=0.001, rtol=0)


def test_yee_rib_and_discrete_derivative():
    from benchmarks.validation.rib_modes import material
    from hyperbolic_optics.waveguide import solve_yee, track_mode

    h = 0.05
    y, z = np.meshgrid((np.arange(80) - 39.5) * h, (np.arange(60) - 29.5) * h)

    def eps(angle):
        return material(y, z, angle, 1.0)

    def solve(angle):
        return solve_yee(eps(angle), 1.55, (h, h), target_neff=1.95)

    angle = np.radians(35.0)
    modes = solve(angle)
    np.testing.assert_allclose(
        [m.neff for m in modes], [1.82924183, 1.70175945], atol=0.004, rtol=0
    )
    m = modes[0]
    assert m.residual < 1e-8
    assert 0.5 * h * h * 1e-12 * np.cross(m.electric, m.magnetic.conj())[
        ..., 0
    ].real.sum() == pytest.approx(1.0)
    delta = 1e-4
    lo, hi = angle - delta, angle + delta
    slope = index_sensitivity(m, (eps(hi) - eps(lo)) / (2 * delta), (h, h))
    actual = (track_mode(m, solve(hi)).neff - track_mode(m, solve(lo)).neff) / (2 * delta)
    assert abs(actual) > 0.01
    assert slope == pytest.approx(actual, rel=1e-6)


def test_wall_sensitivity_slab_normal_and_tangential_fields():
    from hyperbolic_optics.coupling import FiniteGrating, slab_beta
    from hyperbolic_optics.waveguide import sidewall_sensitivity, solve_yee

    h = 0.01
    y = (np.arange(400) - 199.5) * h
    core = np.tile(abs(y) < 0.3, (4, 1))
    eps = np.where(core, 4.0, 1.45**2)[..., None, None] * np.eye(3)
    modes = solve_yee(eps, 1.55, (h, h), target_neff=1.95)
    velocity = -0.5 * np.diff(core.astype(float), axis=1)
    for mode, pol in zip(modes, ("te", "tm"), strict=True):

        def neff(width):
            slab = FiniteGrating(0.8, 0.5, 1, width, 0.0, 2.0, 1.45)
            return slab_beta(slab, 1.55, pol) * 1.55 / (2 * np.pi)

        expected = (neff(0.60001) - neff(0.59999)) / 0.00002
        result = sidewall_sensitivity(mode, eps, h, velocity)
        assert result == pytest.approx(expected, rel=0.003)
        assert sidewall_sensitivity(mode, eps, h, -velocity) == pytest.approx(-result)
        with pytest.raises(ValueError, match="velocities"):
            sidewall_sensitivity(mode, eps, h, velocity[:, :-1])


def test_rotated_rib_boundary_refinement():
    from benchmarks.validation.rib_modes import yee

    estimates = [yee(h, np.radians(35), 1.0, (4.0, 3.0), boundary=True) for h in (0.05, 0.025)]
    # Independent wall-fitted FEM at ±2 nm on a nominally 25 nm mesh.
    expected = 0.10463324
    assert abs(estimates[1] - expected) < abs(estimates[0] - expected)
    assert estimates[1] == pytest.approx(expected, rel=0.01)
