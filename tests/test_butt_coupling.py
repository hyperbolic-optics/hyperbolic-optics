import numpy as np
import pytest

jax = pytest.importorskip("jax")

from benchmarks.validation.butt_joint import grids, he11  # noqa: E402
from hyperbolic_optics.butt_coupling import match, mode_overlap  # noqa: E402
from hyperbolic_optics.waveguide import solve_modes  # noqa: E402


def test_fresnel_normal_incidence():
    air = np.eye(3)[None, None]
    with jax.enable_x64():
        result = match(air, 2.25 * air, 1.55, (1.0, 1.0), (0, 0), fiber_clad=1.0)
    np.testing.assert_allclose(
        result.matrix, np.kron([[-0.2, np.sqrt(0.96)], [np.sqrt(0.96), 0.2]], np.eye(2)), atol=1e-12
    )
    np.testing.assert_allclose(result.reflection, 0.04, atol=1e-12)
    np.testing.assert_allclose(result.transmission, 0.96, atol=1e-12)
    # The unperturbed overlap alone is not a coupling efficiency.
    assert abs(result.overlap[0, 0]) > 1


def test_identical_tilted_guides():
    eps, _ = grids(0.04, (4.0, 4.0))
    with jax.enable_x64():
        joint = match(eps, eps, 1.55, (0.04, 0.04), (3, 3), fiber_clad=1.45)
        modes = solve_modes(eps, 1.55, (0.04, 0.04), (3, 3), min_neff=1.45)
    np.testing.assert_allclose(joint.reflection, 0.0, atol=1e-12)
    np.testing.assert_allclose(joint.transmission[:2], 1.0, atol=1e-12)
    np.testing.assert_allclose(mode_overlap(modes[0], modes[1], (0.04, 0.04)), 0.0, atol=1e-10)
    np.testing.assert_allclose(mode_overlap(modes[0], modes[0], (0.04, 0.04)), 1.0, atol=1e-10)
    with pytest.raises(ValueError, match="guide channels"):
        joint.guided_matrix(0)


@pytest.mark.parametrize(
    "offset,overlap", [(0.0, [0.971513, 0.994866]), (0.32, [0.703736, 0.728547])]
)
def test_fiber_overlap_against_mixed_fem(offset, overlap):
    guide, fiber = grids(0.02, (4.0, 4.0), offset)
    with jax.enable_x64():
        joint = match(guide, fiber, 1.55, (0.02, 0.02), (6, 6), fiber_clad=1.45)
    # Vector HE11 dispersion and 20 nm Nedelec/P1 overlaps.
    np.testing.assert_allclose(joint.fiber_neff[joint.fiber_indices], [he11()] * 2, atol=0.0025)
    np.testing.assert_allclose(np.sum(abs(joint.overlap[:, :2]) ** 2, axis=0), overlap, atol=0.006)
    np.testing.assert_allclose(joint.matrix, joint.matrix.T, atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        joint.matrix.conj().T @ joint.matrix, np.eye(len(joint.matrix)), atol=1e-9
    )
    assert joint.residual < 1e-10
    reduced = joint.guided_matrix(2)
    assert np.linalg.norm(reduced, 2) <= 1 + 1e-9
    np.testing.assert_allclose(np.sum(abs(reduced[2:, :2]) ** 2, axis=0), joint.transmission[:2])


def test_reject_bad_inputs():
    eps = np.eye(3)[None, None]
    for other in (eps * 1j, -eps, eps[..., 0]):
        with pytest.raises(ValueError):
            match(eps, other, 1.55, (1.0, 1.0), (0, 0), fiber_clad=1.0)
    with jax.enable_x64(), pytest.raises(ValueError, match="No guided"):
        match(eps, eps, 1.55, (1.0, 1.0), (0, 0), fiber_clad=1.1)


@pytest.mark.parametrize("polarization", [0, 1])
def test_bidirectional_monitor(polarization):
    from hyperbolic_optics.butt_coupling import upward_overlap
    from hyperbolic_optics.waveguide import Z0

    nx, ny = 32, 24
    x, y = np.meshgrid(np.arange(nx), np.arange(ny))
    phase = np.exp(2j * np.pi * (x / nx + y / ny))
    q = np.array([1.55 / (nx * 0.1), 1.55 / (ny * 0.1)])
    kz = np.sqrt(1.45**2 - q @ q)
    radial = q / np.linalg.norm(q)
    direction = (radial, [-radial[1], radial[0]])[polarization]
    admittance = (1.45**2 / kz, kz)[polarization] / Z0
    e = phase[..., None] * direction
    h = admittance * e[..., ::-1] * np.array([-1.0, 1.0])
    expected = 0.5 * nx * ny * 1e-14 * admittance
    result = upward_overlap(e * (1 + 0.3j), h * (1 - 0.3j), e, 1.55, (0.1, 0.1), 1.45)
    np.testing.assert_allclose(
        [result.upward, result.downward, result.coupled],
        expected * np.array([1, 0.09, 1]),
        atol=0,
        rtol=1e-12,
    )
    with pytest.raises(ValueError, match="no propagating"):
        upward_overlap(e, h, 0 * e, 1.55, (0.1, 0.1), 1.45)


def test_monitor_fiber_projection():
    from hyperbolic_optics.butt_coupling import upward_overlap
    from hyperbolic_optics.coupling import fiber_slice
    from hyperbolic_optics.waveguide import Z0

    axis = (np.arange(128) - 63.5) * 0.1
    x, y = np.meshgrid(axis, axis)
    target = fiber_slice(np.hypot(x, y), 1.55, 1.0, 1.52, 1.44)[..., None] * [0.0, 1.0]
    h = target[..., ::-1] * [-1.45 / Z0, 0.0]
    centered = upward_overlap(target, h, target, 1.55, (0.1, 0.1), 1.45)
    shifted = upward_overlap(target, h, np.roll(target, 20, axis=0), 1.55, (0.1, 0.1), 1.45)
    assert 0 < shifted.coupled < centered.coupled <= centered.upward * (1 + 1e-12)
    assert centered.coupled / centered.upward > 0.999
