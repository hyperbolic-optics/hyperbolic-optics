"""Run with an isolated interpreter (-I) after installing a built wheel."""

import argparse
import sys
from importlib.metadata import version

import numpy as np

from hyperbolic_optics import Structure

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--integration", action="store_true")
args = parser.parse_args()
assert "jax" not in sys.modules and "gdsfactory" not in sys.modules
stack = Structure()
stack.execute(
    {
        "ScenarioData": {"type": "Incident", "incidentAngle": [0.0], "frequency": [1000.0]},
        "Layers": [
            {"type": "Ambient Incident Layer", "permittivity": 1.0},
            {"type": "Semi Infinite Isotropic Layer", "permittivity": 2.25},
        ],
    }
)
np.testing.assert_allclose(abs(stack.r_pp) ** 2, 0.04)
if args.integration:
    import jax

    jax.config.update("jax_enable_x64", True)
    import gdsfactory as gf

    from hyperbolic_optics import (
        batching,
        coupling,
        dispersion,
        fourier_ports,
        vector_grating,
        waveguide,
    )
    from hyperbolic_optics.integrations import gdsfactory as hog
    from hyperbolic_optics.integrations.sax import guided_grating_model, push_pull_model

    gf.gpdk.PDK.activate()
    mzm = push_pull_model((1.85, 1e-5), (1.85, -1e-5), 1.55)
    assert abs(mzm(10000.0, 3.875)["o1", "o3"]) < 1e-9
    assert np.isfinite(dispersion.at_wavelength("LiNbO3", 1.55)).all()
    cell = hog.VerticalStack((), exit=2.25)
    s = hog.cell_sax_model(cell, ((0.4, 0.0), (0.0, 0.4)), (0, 0))(wl=1.55)
    np.testing.assert_allclose(abs(s["top@p", "top@p"]) ** 2, 0.04)
    value, slope = batching.mean_value_and_grad(
        lambda x, w: x * w, 2.0, np.array([1.0, 2.0, 3.0]), chunk_size=2
    )
    np.testing.assert_allclose([value, slope], [4.0, 2.0])
    grating = coupling.FiniteGrating(0.8, 0.5, 2, 0.4, 0.1, 2.0, 1.45)
    ports = fourier_ports.solve(grating, bloch=True)
    assert 0 < abs(ports.bloch_factor) < 1
    wavelengths = [1.54, 1.56]
    model = guided_grating_model(
        wavelengths, [coupling.guided_matrix(grating, wl, step=0.05) for wl in wavelengths]
    )
    assert 0 < abs(model(wl=1.55)["o1", "o2"]) < 1
    y = (np.arange(60) - 29.5) * 0.05
    core = np.tile(abs(y) < 0.3, (4, 1))
    eps = np.where(core, 4.0, 1.45**2)[..., None, None] * np.eye(3)
    slab = eps[:1].swapaxes(0, 1)
    straight = vector_grating.solve(
        slab,
        slab,
        1.55,
        (1.0, 0.05),
        (0, 8),
        periods=1,
        period_um=0.8,
        fill=0.5,
        monitor_row=50,
        medium=1.45,
    )
    np.testing.assert_allclose(abs(straight.transmitted[0]), 1.0)
    mode = waveguide.solve_yee(eps, 1.55, (0.05, 0.05), target_neff=1.95)[0]
    assert 1.83 < mode.neff < 1.85
    assert (
        waveguide.sidewall_sensitivity(mode, eps, 0.05, -0.5 * np.diff(core.astype(float), axis=1))
        > 0
    )
    print({p: version(p) for p in ("jax", "gdsfactory", "sax")})
print("Installed wheel smoke checks passed")
