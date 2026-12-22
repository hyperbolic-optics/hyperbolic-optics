import numpy as np
import pytest

jax = pytest.importorskip("jax")
from benchmarks.validation.planar_batch import STACKS, reference, solver  # noqa: E402


@pytest.mark.parametrize("stack", ["single", "bilayer"])
def test_planar_batch_against_recursive_fresnel(stack):
    with jax.enable_x64():
        indices = STACKS[stack]
        spectrum = solver("bcm", indices)
        d = np.array([0.18, 0.27][: len(indices) - 2])
        wl = np.linspace(1.45, 1.65, 8)
        np.testing.assert_allclose(spectrum(d, wl), reference(d, wl, indices), atol=1e-12, rtol=0)
        grad = jax.grad(lambda x: spectrum(x, wl).mean())(d)
        for i, delta in enumerate(1e-6 * np.eye(len(d))):
            fd = (
                reference(d + delta, wl, indices) - reference(d - delta, wl, indices)
            ).mean() / 2e-6
            assert grad[i] == pytest.approx(fd, abs=1e-8)


def test_batch_suite_requires_actual_accelerator_allocation():
    from benchmarks.validation.batch_suite import fixtures, validate

    assert len(list(fixtures())) == 12
    stats = dict(error=0.0, first_s=1.0, warm_s=0.1, samples_s=80.0, peak_device_bytes=None)
    row = dict(backend="cpu", dtype="float64", forward=stats, gradient=stats.copy())
    validate(row, "cpu")
    with pytest.raises(ValueError, match="backend"):
        validate(row, "gpu")
    row["backend"] = "gpu"
    with pytest.raises(ValueError, match="allocation"):
        validate(row, "gpu")
    for key in ("forward", "gradient"):
        row[key]["peak_device_bytes"] = 1024
    validate(row, "gpu")
    row["gradient"]["error"] = 1e-3
    with pytest.raises(ValueError, match="gradient"):
        validate(row, "gpu")
