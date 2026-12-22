import numpy as np
import pytest

from hyperbolic_optics.convergence import refine


def test_gradient_stops_early_only_after_drift_settles():
    def evaluate(order):
        gradient = [0, 0.09, 0.18, 0.18, 0.18][order]
        return {"spectrum": np.ones(2), "grad": [0, gradient]}

    report = refine(evaluate, range(6), atol={"spectrum": 0, "grad": 0.1})
    assert report.converged
    assert report.history[-1].order == 3
    assert report.history[2].changes["grad"] == pytest.approx(0.18)


def test_hbn_reference_truncations_do_not_settle():
    # Rounded p absorptances in benchmarks/validation/README.md.
    absorption = {4: 0.053, 6: 0.331, 8: 0.094, 10: 0.111, 12: 0.115}
    report = refine(
        lambda order: {"A": absorption[order[0]]},
        [(m, m) for m in absorption],
        atol={"A": 0.01},
    )
    assert not report.converged
    assert report.history[-1].changes["A"] == pytest.approx(0.021)


@pytest.mark.parametrize("orders", [[1, 2], [1, 2, 2], [(1, 1), (2, 2), (3, 1)], [1, 2, (3, 3)]])
def test_invalid_schedule(orders):
    with pytest.raises(ValueError):
        refine(lambda m: {"r": 1}, orders, atol={"r": 0.01})


def test_complex_phase_and_invalid_samples():
    report = refine(lambda m: {"r": 1j**m}, [1, 2, 3], atol={"r": 0.1})
    assert not report.converged
    with pytest.raises(FloatingPointError, match="grad at order 2"):
        refine(lambda m: {"grad": np.nan if m == 2 else 1}, [1, 2, 3], atol={"grad": 0.1})
    with pytest.raises(ValueError, match="shape"):
        refine(lambda m: {"T": np.ones(m)}, [1, 2, 3], atol={"T": 0.1})


def test_design_rejects_order_dependent_slope_even_when_spectrum_is_fixed(monkeypatch):
    pytest.importorskip("jax")
    pytest.importorskip("gdsfactory")
    import jax.numpy as jnp

    from examples import moo3_metasurface_gdsfactory as demo

    design = {k: (lo + hi) / 2 for k, (lo, hi) in demo.BOUNDS.items()}

    def reflectance(params, band, max_order):
        slope = 0.001 if max_order[0] == 4 else 0.0
        value = 0.5 + slope * (params["crystal_deg"] - design["crystal_deg"])
        return jnp.full((len(band), 2, 2), value)

    monkeypatch.setattr(demo, "reflectance", reflectance)
    report = demo.check_design(design, [(4, 4), (5, 5), (6, 6)])
    assert not report.converged
    assert report.history[-1].changes["R_ps"] == 0
    assert report.history[-1].changes["crystal_deg"] == pytest.approx(0.09)
    assert demo.check_design(design, [(5, 5), (6, 6), (7, 7)]).converged
