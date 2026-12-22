"""Reference amplitudes computed independently with NGSolve, without a runtime FEM dependency."""

import json
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

from hyperbolic_optics import rcwa2d  # noqa: E402


def test_biaxial_cell_matches_independent_fem():
    data = json.loads(
        (
            Path(__file__).parents[1]
            / "benchmarks"
            / "validation"
            / "anisotropic_cell_reference.json"
        ).read_text()
    )["fem"]
    fine = next(row for row in data["runs"] if row["maxh"] == 0.08 and row["padding"] == 1.5)
    layer = rcwa2d.PatternedLayer(
        data["height_um"],
        np.eye(3),
        (rcwa2d.Shape(rcwa2d.rectangle((0.0, 0.0), data["size_um"]), np.asarray(data["epsilon"])),),
    )
    s = np.asarray(
        rcwa2d.crossed_grating_smatrix(
            [layer], (data["pitch_um"],) * 2, data["wavelength_um"], 0.0, 1.0, 1.0, (8, 8)
        ).s
    )
    for key, result in [("r", s[:2, :2]), ("t", s[2:, :2])]:
        expected = np.array(fine[f"{key}_real"]) + 1j * np.array(fine[f"{key}_imag"])
        # Empirical Fourier/mesh convergence envelope; no LAPACK eigenvector coordinates.
        np.testing.assert_allclose(result, expected, rtol=0, atol=0.002)
    assert fine["energy_error"] < 2e-5


def test_hyperbolic_hbn_cell_matches_independent_fem():
    """A tilted, lossy hBN pillar in its upper Reststrahlen band (hyperbolic).

    RCWA converges erratically here: at 169 harmonics a spurious resonance
    triples the p absorption. At 441 the nominal amplitudes pass this tolerance.
    This comparison does not validate the width derivative.
    """
    data = json.loads(
        (
            Path(__file__).parents[1]
            / "benchmarks"
            / "validation"
            / "anisotropic_cell_reference.json"
        ).read_text()
    )["hbn_fem"]
    finest = [run for run in data["runs"] if run.get("crystal_mesh") and run["padding"] == 1.5][-1]
    epsilon = np.array(data["epsilon_real"]) + 1j * np.array(data["epsilon_imag"])
    layer = rcwa2d.PatternedLayer(
        data["height_um"],
        np.eye(3),
        (rcwa2d.Shape(rcwa2d.rectangle((0.0, 0.0), data["size_um"]), epsilon),),
    )
    s = np.asarray(
        rcwa2d.crossed_grating_smatrix(
            [layer], (data["pitch_um"],) * 2, data["wavelength_um"], 0.0, 1.0, 1.0, (10, 10)
        ).s
    )
    for key, result in [("r", s[:2, :2]), ("t", s[2:, :2])]:
        expected = np.array(finest[f"{key}_real"]) + 1j * np.array(finest[f"{key}_imag"])
        np.testing.assert_allclose(result, expected, rtol=0, atol=0.02)


@pytest.mark.parametrize(("order", "tolerance"), [(3, 0.075), (4, 0.025), (5, 0.03), (6, 0.055)])
def test_dielectric_width_gradient_against_reciprocal_fem(order, tolerance):
    """Cross-polarized transmission power derivative per µm of full y width."""
    data = json.loads(
        (Path(__file__).parents[1] / "benchmarks/validation/dielectric_adjoint.json").read_text()
    )
    reference = next(row for row in data["runs"] if row["brick_cells"] == 2)
    assert reference["balance_error"] < 2e-7
    eps = np.array(data["epsilon_real"]) + 1j * np.array(data["epsilon_imag"])

    def power(width):
        shape = rcwa2d.Shape(rcwa2d.rectangle((0.0, 0.0), (data["size_um"][0], width)), eps)
        layer = rcwa2d.PatternedLayer(data["height_um"], np.eye(3), (shape,))
        s = rcwa2d.crossed_grating_smatrix(
            [layer],
            (data["pitch_um"],) * 2,
            data["wavelength_um"],
            0.0,
            1.0,
            1.0,
            (order, order),
            grid=(64, 64),
            doublings=20,
        ).s
        return abs(s[3, 0]) ** 2

    slope = jax.jit(jax.grad(power))(data["size_um"][1])
    np.testing.assert_allclose(slope, reference["adjoint_gradient"], rtol=tolerance, atol=0)
