"""Optional public PDK checks for the phase-shifter example."""

import numpy as np
import pytest

lnoi400 = pytest.importorskip("lnoi400")
gf = pytest.importorskip("gdsfactory")
from examples.lnoi_phase_shifter import dimensions, phase_shifter, run  # noqa: E402
from examples.optimize_lnoi import CLEARANCE, candidates, corners, round_trip  # noqa: E402


@pytest.fixture(autouse=True)
def pdk():
    lnoi400.PDK.activate()
    yield
    gf.gpdk.PDK.activate()


def test_clearance_applies_to_all_corners():
    feasible = list(candidates())
    assert (1.2, 2.4) not in feasible
    assert (1.0, 2.4) in feasible
    assert len(feasible) == 8
    for width, gap in feasible:
        assert all((g - w) / 2 >= CLEARANCE - 1e-9 for w, g in corners(width, gap))


def test_imported_rail_and_ridge_dimensions_drive_solve(tmp_path):
    path = tmp_path / "test.gds"
    layout = round_trip(phase_shifter(1.1, 2.7), path)
    np.testing.assert_allclose(dimensions(layout)[1:], [1.1, 2.7, 2.0])
    result = run(component=layout)
    np.testing.assert_allclose([result["width_um"], result["gap_um"]], [1.1, 2.7])
    assert result["dn_dV"] < 0
    assert result["dn_dwidth_per_um"] > 0
    assert result["rad_per_nm_mm"] == pytest.approx(2 * np.pi * result["dn_dwidth_per_um"] / 1.55)
    assert result["direct_dn_dV"] == pytest.approx(result["dn_dV"], rel=1e-4)


def test_unsupported_layout_is_rejected():
    with pytest.raises(ValueError, match="narrower"):
        phase_shifter(1.2, 1.0)
    with pytest.raises(ValueError, match="Align interfaces"):
        run(width=1.03)


def test_supplied_electrical_data(tmp_path):
    import json
    from dataclasses import asdict, replace

    from examples.lnoi_phase_shifter import ILLUSTRATIVE, ElectricalData

    path = tmp_path / "coefficients.json"
    path.write_text(json.dumps(asdict(ILLUSTRATIVE)))
    with pytest.raises(ValueError, match="1550"):
        run(electrical=ElectricalData.load(path))
    with pytest.raises(ValueError, match="positive"):
        replace(ILLUSTRATIVE, dc_z=-1)
    sample = replace(
        ILLUSTRATIVE,
        source="synthetic scaling check",
        wavelength_nm=1550.0,
        r13=4.3,
        r22=1.7,
        r33=15.4,
        r51=14.0,
    )
    path.write_text(json.dumps(asdict(sample)))
    result = run(electrical=ElectricalData.load(path))
    assert not result["uses_default_electrical_data"]
    assert result["electrical"] == asdict(sample)
    assert result["VpiL_V_cm"] == pytest.approx(2 * 6.369, rel=0.001)


def test_public_push_pull_lnoi(tmp_path):
    from examples.lnoi_mzm import main
    from hyperbolic_optics.integrations.sax import push_pull_model

    report = main(tmp_path)
    np.testing.assert_allclose(report["intervals_um"]["TL"], [[-189, -9], [-5, 5], [9, 189]])
    arms = [report[k] for k in ("lower", "upper")]
    for arm in arms:
        assert arm["width_um"] == pytest.approx(2.5)
        assert arm["gap_um"] == pytest.approx(4.0)
        assert arm["direct_dn_dV"] == pytest.approx(arm["dn_dV"], rel=1e-4)
    assert arms[0]["dn_dV"] == pytest.approx(-arms[1]["dn_dV"], rel=1e-5)
    assert report["push_pull_VpiL_V_cm"] == pytest.approx(2.915, rel=0.001)
    weights = report["delta_dn_dV_per_pm_per_V"]
    assert set(weights) == {"r13", "r22", "r33", "r51"}
    reconstructed = sum(w * arms[0]["electrical"][k] for k, w in weights.items())
    assert reconstructed == pytest.approx(
        arms[1]["direct_dn_dV"] - arms[0]["direct_dn_dV"], rel=1e-4
    )
    model = push_pull_model(*[(a["neff"], a["dn_dV"]) for a in arms], 1.55)
    vpi = report["push_pull_VpiL_V_cm"] / 0.73
    assert abs(model(7300.0, vpi)["o1", "o3"]) < 1e-8


def test_rotated_coefficient_prediction():
    from dataclasses import replace

    from examples.lnoi_phase_shifter import ILLUSTRATIVE

    reference = run(angle=35, verify=False)
    sample = replace(
        ILLUSTRATIVE, source="synthetic test", wavelength_nm=1550, r13=6, r22=-2, r33=25, r51=17
    )
    weights = reference["dn_dV_per_pm_per_V"]
    prediction = sum(w * getattr(sample, k) for k, w in weights.items())
    actual = run(angle=35, electrical=sample)
    assert prediction == pytest.approx(actual["direct_dn_dV"], rel=1e-4)


def test_lnoi_reference_material_corners(tmp_path):
    import json

    from examples.lnoi_materials import main
    from examples.lnoi_phase_shifter import ElectricalData

    report = main(tmp_path)
    rows = report["corners"]
    assert len(rows) == 16
    assert len({tuple(row["electrical"][key] for key in report["spans"]) for row in rows}) == 16
    nominal = report["nominal"]
    assert nominal["push_pull_VpiL_V_cm"] == pytest.approx(3.37122, rel=1e-4)
    assert abs(report["omitted_terms_probe_dn_dV"] / nominal["delta_dn_dV"]) < 1e-4
    assert json.loads((tmp_path / "materials.json").read_text())["corners"] == rows
    for row in (rows[0], rows[-1]):
        from examples.lnoi_mzm import main as check

        direct = check(
            tmp_path / str(row["push_pull_VpiL_V_cm"]),
            sidewall_slices=4,
            electrical=ElectricalData(**row["electrical"]),
        )
        assert direct["delta_dn_dV"] == pytest.approx(row["delta_dn_dV"], rel=1e-7, abs=0)
