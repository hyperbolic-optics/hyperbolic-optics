import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from benchmarks.validation.matched_batch import (  # noqa: E402
    film_reference,
    grating_reference,
    jax_solver,
)
from hyperbolic_optics.batching import mean_value_and_grad  # noqa: E402


@pytest.mark.parametrize("chunk", [1, 3, 8])
def test_mean_gradient_handles_remainders_and_parameter_trees(chunk):
    def spectrum(params, w):
        return (params["x"] * w + params["coeff"][0] / w + params["coeff"][1]) ** 2

    params = {"x": jnp.array(0.4), "coeff": jnp.array([0.1, 0.3])}
    w = jnp.linspace(1.0, 2.0, 5)
    expected = jax.value_and_grad(lambda p: spectrum(p, w).mean())(params)
    actual = jax.jit(lambda p, w: mean_value_and_grad(spectrum, p, w, chunk_size=chunk))(params, w)
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, rtol=1e-6), actual, expected)


@pytest.mark.parametrize("name", ["bcm", "rcwa"])
def test_matched_thickness_gradient(name):
    with jax.enable_x64():
        spectrum = jax_solver(name, 2)
        ref = film_reference if name == "bcm" else lambda d, w: grating_reference(d, w, 2)
        w = np.linspace(1.45, 1.65, 5)
        d = np.array([0.37])
        np.testing.assert_allclose(spectrum(d, w), ref(d, w), rtol=0, atol=1e-10)
        expected = (ref(d + 1e-6, w) - ref(d - 1e-6, w)).mean() / 2e-6
        value, grad = mean_value_and_grad(spectrum, d, w, chunk_size=2)
        assert value == pytest.approx(ref(d, w).mean(), abs=1e-10)
        assert grad[0] == pytest.approx(expected, abs=1e-8)


def test_invalid_batch():
    for w, chunk in [([], 2), ([1.0], 0), ([[1.0]], 1)]:
        with pytest.raises(ValueError, match="chunk size"):
            mean_value_and_grad(lambda x, w: x * w, 1.0, w, chunk_size=chunk)
    with pytest.raises(ValueError, match="one real"):
        mean_value_and_grad(lambda x, w: x * w.mean(), 1.0, [1.0, 2.0], chunk_size=2)
