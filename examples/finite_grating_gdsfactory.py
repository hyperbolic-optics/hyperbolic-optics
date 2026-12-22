"""GDS to a finite slab grating with a swept fiber-mode target."""

import json
from pathlib import Path

import gdsfactory as gf
import jax
import numpy as np

from hyperbolic_optics import fourier_ports
from hyperbolic_optics.coupling import FiniteGrating, fiber_slice, guided_matrix, solve
from hyperbolic_optics.integrations import gdsfactory as hog


def main(output):
    gf.gpdk.PDK.activate()
    output.mkdir(exist_ok=True, parents=True)
    layer = (1, 0)
    device = hog.line_grating(period_um=0.8, fill=0.5, n_periods=6, layer=layer)
    path = output / "six_ridges.gds"
    export = device.dup()
    export.flatten()
    export.write_gds(path)
    export.delete()
    layout = gf.import_gds(path)
    mask = hog.extract_line_grating(layout, layer)
    grating = FiniteGrating(mask.period_um, mask.fill, mask.n_periods, 0.4, 0.1, 2.0, 1.45)
    results = []
    for wavelength in (1.5, 1.55, 1.6):
        for pol in ("te", "tm"):
            s = solve(grating, wavelength, pol, padding=4.0)
            if abs(s.balance_error) > 1e-8:
                raise ArithmeticError("Power balance failed")
            for offset in (-0.5, 0.0, 0.5):
                for angle in (-10.0, 0.0, 10.0):
                    target = fiber_slice(
                        s.x,
                        wavelength,
                        1.0,
                        1.52,
                        1.44,
                        center=grating.length / 2 + offset,
                        angle_deg=angle,
                        medium=grating.clad,
                    )
                    coupling = s.overlap(target)
                    results.append(
                        dict(
                            wavelength_um=wavelength,
                            polarization=pol,
                            offset_um=offset,
                            angle_deg=angle,
                            guided_R=abs(s.reflection) ** 2,
                            guided_T=abs(s.transmission) ** 2,
                            up=s.up,
                            down=s.down,
                            left=s.left,
                            right=s.right,
                            balance_error=s.balance_error,
                            slice_power=abs(coupling) ** 2,
                        )
                    )
            print(wavelength, pol, results[-5]["slice_power"], flush=True)
    report = dict(
        grating=vars(grating),
        step_um=0.025,
        padding_um=4.0,
        fiber_radius_um=1.0,
        fiber_core=1.52,
        fiber_clad=1.44,
        results=results,
    )
    # Store both port directions at 5 nm spacing. Check every omitted
    # midpoint against a separate direct solve.
    wavelengths = np.linspace(1.5, 1.6, 21)
    matrices = np.array([guided_matrix(grating, wl, "te") for wl in wavelengths])
    # Check both propagation directions with the transverse Fourier solver.
    # Propagating a single Bloch factor omits the finite end transitions.
    with jax.enable_x64():
        periodic = [fourier_ports.solve(grating, wl, bloch=True) for wl in wavelengths]
    matrix_errors = np.max(np.abs(matrices - np.array([s.matrix for s in periodic])), axis=(1, 2))
    report["fourier_check"] = dict(
        wavelengths_um=wavelengths.tolist(),
        height_um=6.0,
        order=60,
        absorber_um=1.5,
        matrix_errors=matrix_errors.tolist(),
        bloch_power=[abs(s.bloch_factor) ** (2 * grating.periods) for s in periodic],
        finite_power=[float(abs(s.matrix[1, 0]) ** 2) for s in periodic],
    )
    if matrix_errors.max() > 0.005:
        raise ArithmeticError("Refine both guided solvers before circuit export")
    midpoints = (wavelengths[:-1] + wavelengths[1:]) / 2
    direct = np.array([guided_matrix(grating, wl, "te") for wl in midpoints])
    errors = np.max(np.abs(direct - (matrices[:-1] + matrices[1:]) / 2), axis=(1, 2))
    error = float(errors.max())
    report["te_worst_midpoint_um"] = float(midpoints[errors.argmax()])
    report["te_midpoint_errors"] = errors.tolist()
    report["te_port_padding_um"] = 1.5
    report["te_midpoint_max_error"] = error
    if error > 0.005:
        raise ArithmeticError("Refine the compact-model wavelength grid")
    np.savez(output / "guided_te.npz", wavelengths_um=wavelengths, matrices=matrices)
    (output / "sweep.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(__file__).parent / "output" / "finite_grating")
