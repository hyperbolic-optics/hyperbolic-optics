import numpy as np
import pytest

jax = pytest.importorskip("jax")
from hyperbolic_optics.coupling import FiniteGrating, slab_beta  # noqa: E402
from hyperbolic_optics.fourier_ports import solve  # noqa: E402


@pytest.mark.parametrize(
    "pol,r,t",
    [
        ("te", 0.02310848 - 0.01040991j, 0.72112329 - 0.63779224j),
        ("tm", -0.00350039 - 0.00144246j, 0.71558351 - 0.68187305j),
    ],
)
def test_absorbing_fourier_ports_against_fem(pol, r, t):
    g = FiniteGrating(0.8, 0.5, 6, 0.4, 0.1, 2.0, 1.45)
    with jax.enable_x64():
        closed = solve(g, polarization=pol, absorber=0, order=30)
        opened = solve(g, polarization=pol, bloch=True)
    np.testing.assert_allclose(closed.powers.sum(axis=(0, 1)), 1, atol=1e-10, rtol=0)
    np.testing.assert_allclose(closed.powers[:, 0, :], abs(closed.matrix) ** 2)
    assert opened.powers is None
    assert 0 < abs(opened.bloch_factor) < 1
    # A leaky Bloch branch alone omits the two finite-device transitions.
    assert abs(opened.bloch_factor**g.periods - opened.matrix[1, 0]) > 1e-3
    assert abs(opened.matrix[0, 0] - r) < 0.00005
    assert abs(opened.matrix[1, 0] * np.exp(-1j * opened.beta[0] * g.length) - t) < 0.0006
    np.testing.assert_allclose(opened.matrix, opened.matrix.T, atol=1e-9, rtol=0)
    assert np.linalg.norm(opened.matrix, 2) < 1


@pytest.mark.parametrize("pol", ["te", "tm"])
def test_unetched_fourier_port_reference(pol):
    g = FiniteGrating(0.8, 0.5, 6, 0.4, 0.0, 2.0, 1.45)
    with jax.enable_x64():
        straight = solve(g, polarization=pol, bloch=True)
        with pytest.raises(ValueError):
            solve(g, absorber=3.0)
    assert straight.bloch_factor**g.periods == pytest.approx(straight.matrix[1, 0], abs=1e-8)
    assert straight.beta[0].real == pytest.approx(slab_beta(g, 1.55, pol), abs=1e-4)
    ideal = np.array([[0, 1], [1, 0]]) * np.exp(1j * g.length * straight.beta[0])
    np.testing.assert_allclose(straight.matrix, ideal, atol=1e-9, rtol=0)
