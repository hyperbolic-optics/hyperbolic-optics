import numpy as np
import pytest

pytest.importorskip("scipy")
from hyperbolic_optics.coupling import (  # noqa: E402
    FiniteGrating,
    fiber_slice,
    guided_matrix,
    slab_beta,
    solve,
)


def grating(etch=0.1):
    return FiniteGrating(0.8, 0.5, 6, 0.4, etch, 2.0, 1.45)


@pytest.mark.parametrize("pol", ["te", "tm"])
def test_unetched_leads(pol):
    s = solve(grating(0.0), polarization=pol, step=0.05)
    np.testing.assert_allclose(
        [s.reflection, s.transmission, s.left, s.right, s.up, s.down],
        [0, 1, 0, 1, 0, 0],
        atol=1e-12,
    )
    assert s.gaussian(2.4, 1.5) == 0


@pytest.mark.parametrize(
    "pol,r,t,power",
    [
        ("te", 0.02310848 - 0.01040991j, 0.72112329 - 0.63779224j, 0.01075407),
        ("tm", -0.00350039 - 0.00144246j, 0.71558351 - 0.68187305j, 0.00067521),
    ],
)
def test_fem_reference(pol, r, t, power):
    # Quadratic FEM, 50 nm mesh in benchmarks/validation/finite_grating.py
    s = solve(grating(), polarization=pol)
    assert abs(s.balance_error) < 1e-10
    assert abs(s.reflection - r) < 0.0015
    assert abs(s.transmission - t) < 0.002
    amplitude = s.gaussian(2.4, 1.5)
    assert abs(amplitude) ** 2 == pytest.approx(power, rel=0.05)
    assert abs(amplitude) ** 2 < s.up
    fiber = fiber_slice(s.x, 1.55, 1.0, 1.52, 1.44, center=2.4)
    expected = 0.01106349 if pol == "te" else 0.000892375
    assert abs(s.overlap(fiber)) ** 2 == pytest.approx(expected, rel=0.05)
    beam = np.exp(-(((s.x - 2.4) / 1.5) ** 2))
    assert s.overlap(2j * beam) == pytest.approx(-1j * amplitude)
    with pytest.raises(ValueError, match="propagating"):
        s.overlap(np.zeros_like(s.x))


def test_refuse_unresolved_geometry():
    with pytest.raises(ValueError, match="Align"):
        solve(grating(0.101))


def test_guided_ports_reciprocity_and_phase():
    s = guided_matrix(grating(), step=0.05)
    assert np.linalg.norm(s, 2) < 1
    assert s[0, 1] == pytest.approx(s[1, 0], abs=1e-5)
    straight = grating(0.0)
    beta = slab_beta(straight, 1.55, "te")
    np.testing.assert_allclose(
        guided_matrix(straight, step=0.05),
        np.array([[0, 1], [1, 0]]) * np.exp(1j * beta * straight.length),
    )
