import numpy as np
import pytest

pytest.importorskip("scipy")
from hyperbolic_optics.electrostatics import solve_static  # noqa: E402


def test_series_dielectrics_and_voltage_scaling():
    eps = np.tile(np.eye(2), (8, 10, 1, 1))
    eps[:, 5:, 0, 0] = 4
    voltage = np.full((9, 11), np.nan)
    voltage[:, 0] = 1
    voltage[:, -1] = 0
    field = solve_static(eps, (0.2, 0.3), voltage)
    np.testing.assert_allclose(field.field_v_per_um[:, :5, 1], 0.8)
    np.testing.assert_allclose(field.field_v_per_um[:, 5:, 1], 0.2)
    np.testing.assert_allclose(field.field_v_per_um[..., 2], 0, atol=1e-13)
    rev = solve_static(eps, (0.2, 0.3), -2 * voltage + 3)
    np.testing.assert_allclose(rev.field_v_per_um, -2 * field.field_v_per_um, atol=1e-13)


def test_rotated_dc_tensor_affine_solution():
    eps = np.tile([[3.0, 0.6], [0.6, 2.0]], (6, 7, 1, 1))
    z, y = np.mgrid[:7, :8]
    v = 0.5 * y - 0.4 * z
    v[1:-1, 1:-1] = np.nan
    result = solve_static(eps, (0.25, 0.1), v)
    np.testing.assert_allclose(result.field_v_per_um[..., 1], -2)
    np.testing.assert_allclose(result.field_v_per_um[..., 2], 4)
    with pytest.raises(ValueError, match="nodal voltage"):
        solve_static(eps, (1, 1), np.full_like(v, np.nan))
