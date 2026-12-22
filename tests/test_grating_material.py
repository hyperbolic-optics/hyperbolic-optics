"""Meep reference geometry and staggered sample diagnostics."""

import numpy as np
import pytest

from benchmarks.validation.grating_fdtd import contour
from benchmarks.validation.grating_material import bounds_error, glass_error


@pytest.mark.parametrize("fill", [0.375, 0.5, 0.625])
def test_prism_profile(fill):
    x, z = np.asarray(contour(fill)).T
    area = (x @ np.roll(z, -1) - z @ np.roll(x, -1)) / 2
    assert area == pytest.approx(14 * 0.56 - 6 * 0.8 * (1 - fill) * 0.16)
    np.testing.assert_allclose(x[3:-1:4], np.arange(6, 0, -1) * 0.8 - 2.4, atol=1e-12)
    np.testing.assert_allclose(x[5:-1:4], np.arange(5, -1, -1) * 0.8 - 2.4 + fill * 0.8, atol=1e-12)
    assert len(contour(fill, etched=False)) == 4


def test_glass_diagnostic_excludes_edge_cells():
    points = np.array([[0.52, 0.0, 0.28], [0.40, 0.0, 0.20], [0.6, 0.0, 0.12], [0.6, 0.48, 0.2]])
    values = np.full(4, 1 / 1.45**2)
    values[1:] = 0.25
    assert glass_error(points, values, 25) == 0
    values[0] = 0.3343
    assert glass_error(points, values, 25) == pytest.approx(0.141324, abs=1e-6)


def test_meep_etched_prism():
    mp = pytest.importorskip("meep")
    from benchmarks.validation.grating_fdtd import blocks
    from benchmarks.validation.grating_material import sample

    _, (shape,) = blocks(True, 0.5, 0.0, False, 0.0, True)
    for x in np.arange(6) * 0.8 - 2.4:
        assert mp.is_point_in_object(mp.Vector3(x + 0.2, 0, 0.2), shape)
        assert not mp.is_point_in_object(mp.Vector3(x + 0.6, 0, 0.2), shape)
        assert mp.is_point_in_object(mp.Vector3(x + 0.6, 0, 0.1), shape)
    for shift in [(0, 0, 0), (0.5, 0, 0.5)]:
        p, values = sample(25, "prism", shift=shift)
        assert glass_error(p, values, 25) < 1e-6
        assert bounds_error(p, values, 25).max() < 1e-5


def test_default_fixture_uses_prism(tmp_path, monkeypatch):
    pytest.importorskip("meep")
    from benchmarks.validation import grating_fdtd

    calls = []

    def simulate(
        resolution,
        width,
        lateral,
        etched,
        decay,
        fill,
        z_shift,
        split,
        overcut,
        prism,
        dx,
        dy,
        repair,
    ):
        calls.append((etched, prism, dx, dy, z_shift, repair))
        x, y = (np.arange(n) / resolution for n in (2, 3))
        launch = np.array([[[1, 0, 0, 1]]], dtype=complex)
        return x, y, np.zeros((3, 2, 4)), launch, np.ones((1, 1))

    monkeypatch.setattr(grating_fdtd, "simulate", simulate)
    path = tmp_path / "ref.npz"
    grating_fdtd.run(15, 4.0, False, 35.0, path)
    assert calls == [(e, True, 0, 0, 0, False) for e in (False, True)]
    with np.load(path) as data:
        assert data["prism"]
        assert data["t"] == 1
        assert not data["fields"].any()
    grating_fdtd.run(25, 4.0, False, 35.0, path, shift_x=0.5, shift_cells=0.5)
    assert calls[-2:] == [(e, True, 0.02, 0.0, 0.02, False) for e in (False, True)]
    with pytest.raises(ValueError, match="unshifted"):
        grating_fdtd.run(25, 4.0, False, 35.0, path, shift_x=0.5, overcut=0.2, repair=True)
    with pytest.raises(ValueError, match="half a cell"):
        grating_fdtd.run(25, 4.0, False, 35.0, path, shift_x=0.6)


def test_corner_fraction_and_bounds():
    from benchmarks.validation.grating_corners import core_fraction, limits

    points = np.array(
        [
            [0.4, 0.0, 0.28],
            [0.4, 0.0, 0.12],
            [0.4, 0.48, 0.28],
            [0.6, 0.0, 0.2],
            [-2.6, 0.0, 0.2],
            [2.4, 0.0, 0.2],
        ]
    )
    f = core_fraction(points.T, 25)
    np.testing.assert_allclose(f, [0.25, 0.75, 0.125, 0.0, 1.0, 0.5], atol=1e-13)
    low, high = limits(f, 0.0)
    np.testing.assert_allclose(low, 1 / (4 * f + 1.45**2 * (1 - f)))
    np.testing.assert_allclose(high, f / 4 + (1 - f) / 1.45**2)
    assert low[0] > 1 / 4


def test_corner_diagnostic_round_trip(tmp_path):
    mp = pytest.importorskip("meep")
    if mp.__version__ != "1.36.0":
        pytest.skip("Diagnostic uses the Meep 1.36.0 HDF5 layout")
    h5py = pytest.importorskip("h5py")
    from benchmarks.validation.grating_corners import replace_outliers
    from benchmarks.validation.grating_fdtd import blocks

    for prism in (False, True):
        g, b = blocks(True, 0.5, 0, False, 0.2, prism)
        sim = mp.Simulation(
            cell_size=mp.Vector3(6, 2, 2), resolution=25, geometry=b, default_material=g
        )
        baseline = mp.Simulation(
            cell_size=mp.Vector3(6, 2, 2), resolution=25, geometry=b, default_material=g
        )
        baseline.init_sim()
        before = str(tmp_path / "before.h5")
        after = str(tmp_path / "after.h5")
        baseline.dump_structure(before)
        baseline.reset_meep()
        counts = replace_outliers(sim)
        sim.init_sim()
        sim.dump_structure(after)
        with h5py.File(before) as a, h5py.File(after) as b:
            np.testing.assert_array_equal(a["num_chi1inv"][:], b["num_chi1inv"][:])
            changed = (a["chi1inv"][:] != b["chi1inv"][:]).reshape(5, -1).sum(axis=1)
            np.testing.assert_array_equal(changed, [counts[0], 0, 0, counts[1], counts[2]])
        if prism:
            assert not counts.any()
        else:
            np.testing.assert_array_equal(counts, [252, 492, 96])
        p = np.array([[0.4, 0.02, 0.28], [0.2, 0.02, 0.2], [0.6, 0.02, 0.2]])
        values = np.array(
            [sim.structure.get_chi1inv(mp.Ey, mp.Y, mp.vec(*point)).real for point in p]
        )
        assert bounds_error(np.tile(p, (3, 1, 1)), values, 25)[1].max() < 1e-5
        sim.reset_meep()
