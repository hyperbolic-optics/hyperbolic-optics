import numpy as np
import pytest

from benchmarks.validation.anisotropic_cell import observables, width_sample
from benchmarks.validation.compare_widths import compare, slope_difference


def test_power_slope_split_with_complex_amplitudes():
    def sample(mean, derivative):
        return width_sample(
            0.005,
            lambda x: (np.zeros((2, 2)), np.array([[0, 0], [mean + derivative * x, 0]])),
        )

    a, b = sample(0.2 + 0.1j, 0.3 - 0.4j), sample(-0.2j, 0.7 + 0.1j)
    split = slope_difference(a, b)
    assert split["from_mean_per_um"] == pytest.approx(0.11)
    assert split["from_mean_per_um"] + split["from_derivative_per_um"] == pytest.approx(
        a["gradient"] - b["gradient"]
    )
    with pytest.raises(ValueError, match="Power slope"):
        slope_difference(dict(a, gradient=0), b)


def test_width_comparison_detects_phase_even_at_equal_power():
    def run(solver, phase):
        def solve(delta):
            return np.zeros((2, 2)), np.array([[0, 0], [phase * (0.2 + delta), 0]])

        row = dict(
            harmonics=49,
            maxh=0.1,
            crystal_mesh=None,
            padding=1.5,
            width_sweep=[width_sample(0.01, solve)],
            **observables(*solve(0)),
        )
        return dict(
            solver=solver,
            runs=[row],
            case="test",
            angle_deg=0,
            azimuth_deg=0,
            pitch_um=1,
            wavelength_um=2,
            height_um=1,
            size_um=[0.3, 0.4],
            epsilon_real=np.eye(3).tolist(),
            epsilon_imag=np.zeros((3, 3)).tolist(),
        )

    rcwa, fem = run("rcwa", 1), run("fem", 1j)
    (result,) = compare(rcwa, fem)
    assert result["rcwa_fd"] == pytest.approx(0.4)
    assert result["fem_fd"] == pytest.approx(0.4)
    assert result["errors"]["plus"]["t"] == pytest.approx(0.21 * np.sqrt(2))
    assert result["errors"]["minus"]["absorption"] == pytest.approx(0)
    with pytest.raises(ValueError, match="adjoint"):
        compare(rcwa, fem, adjoint=True)
    rcwa["runs"][0].update(gradient=-0.4)
    fem["runs"][0].update(adjoint_gradient=0.4, dt_ps_per_um=[0, 1], element_order=1, brick_cells=2)
    (analytic,) = compare(rcwa, fem, adjoint=True)
    assert analytic["signed_difference_per_um"] == pytest.approx(-0.8)
    fem["runs"][0].update(local_gradient=-0.2, local_dt_ps_per_um=[0, -0.5], grading=1.5)
    (analytic,) = compare(rcwa, fem, adjoint=True)
    assert analytic["grading"] == 1.5
    assert analytic["mesh_motion_sign_reversal"]
    assert analytic["mesh_motion_change_per_um"] == pytest.approx(-0.6)
    assert analytic["mesh_motion_amplitude_change_per_um"] == pytest.approx(1.5)
    fem["runs"][0]["dt_ps_per_um"] = [1, 0]
    with pytest.raises(ValueError, match="inconsistent"):
        compare(rcwa, fem, adjoint=True)
    fem["angle_deg"] = 1
    with pytest.raises(ValueError, match="angle_deg"):
        compare(rcwa, fem)


def test_brick_width_changes_only_requested_dimension():
    ng = pytest.importorskip("ngsolve")
    from benchmarks.validation.anisotropic_cell import WAVELENGTH, _brick_mesh, fem, geometry

    pitch, height, wl, size = geometry("hbn")
    unit = wl / WAVELENGTH
    mesh = _brick_mesh(pitch / unit, height / unit, size / unit, 1.0, 1, None)
    width = size[1] + 0.005
    r, t, row = fem(
        None, padding=1.0, case="hbn", width_um=width, reference_mesh=mesh, brick_cells=1
    )
    # A hex HCurl component can have degree p+1 in each transverse axis.
    # Loss quadrature must resolve its square even on this coarse mesh.
    power = np.eye(2) - r.conj().T @ r - t.conj().T @ t
    loss = np.asarray(row["volume_absorption_real"]) + 1j * np.asarray(
        row["volume_absorption_imag"]
    )
    np.testing.assert_allclose(power, loss, atol=1e-8)
    crystal = mesh.Materials("crystal")
    volume = ng.Integrate(ng.CF(1), mesh, definedon=crystal)
    for coord, length in [(ng.x, size[0]), (ng.y, width), (ng.z - height / (2 * unit), height)]:
        moment = ng.Integrate(coord**2, mesh, definedon=crystal)
        np.testing.assert_allclose(moment / volume, (length / unit) ** 2 / 12, rtol=1e-8)


@pytest.mark.parametrize(
    ("case", "cells", "grading"), [("dielectric", 1, 1.0), ("hbn", 1, 1.0), ("hbn", 2, 1.5)]
)
def test_reciprocal_width_derivative_matches_moving_mesh(case, cells, grading):
    pytest.importorskip("ngsolve")
    from benchmarks.validation.anisotropic_cell import WAVELENGTH, _brick_mesh, fem, geometry

    pitch, height, wl, size = geometry(case)
    unit = wl / WAVELENGTH
    mesh = _brick_mesh(pitch / unit, height / unit, size / unit, 0.4, cells, None, grading)

    def solve(width, local=False):
        return fem(
            None,
            padding=0.4,
            case=case,
            width_um=width,
            reference_mesh=mesh,
            element_order=1,
            brick_cells=cells,
            grading=grading,
            local_motion=local,
            adjoint=True,
        )

    _, _, row = solve(None)
    step = 1e-4
    if cells > 1:
        a, b = (solve(size[1] + sign * step, True)[1][1, 0] for sign in (-1, 1))
        np.testing.assert_allclose(
            complex(*row["local_dt_ps_per_um"]), (b - a) / (2 * step), rtol=1e-5
        )
        np.testing.assert_allclose(
            row["local_gradient"], (abs(b) ** 2 - abs(a) ** 2) / (2 * step), rtol=1e-5
        )
    minus, plus = (solve(size[1] + sign * step)[1][1, 0] for sign in (-1, 1))
    np.testing.assert_allclose(
        complex(*row["dt_ps_per_um"]), (plus - minus) / (2 * step), rtol=2e-6
    )
    np.testing.assert_allclose(
        row["adjoint_gradient"], (abs(plus) ** 2 - abs(minus) ** 2) / (2 * step), rtol=2e-6
    )


def test_graded_bricks_preserve_faces_and_symmetry():
    from benchmarks.validation.anisotropic_cell import brick_axes

    args = (0.6, 0.1, (0.3, 0.2), 0.6, 4)
    flat = brick_axes(*args, 1)
    graded = brick_axes(*args, 2)
    for a, b, lo, hi in zip(flat, graded, [-0.15, -0.1, 0], [0.15, 0.1, 0.1], strict=True):
        assert len(a) == len(b)
        assert np.all(np.diff(b) > 0)
        np.testing.assert_allclose(b + b[::-1], lo + hi, atol=1e-14)
        for face in [lo, hi]:
            i = np.argmin(abs(a - face))
            assert b[i] == pytest.approx(face)
            assert b[i] - b[i - 1] < a[i] - a[i - 1]
            assert b[i + 1] - b[i] < a[i + 1] - a[i]
    with pytest.raises(ValueError, match="grading"):
        brick_axes(*args, 0.5)
