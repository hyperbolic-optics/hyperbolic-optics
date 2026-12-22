"""Compare all RCWA orders with each FEM mesh at identical physical widths."""

import argparse
import json
from pathlib import Path

import numpy as np


def matrix(row, key):
    result = np.array(row[key + "_real"]) + 1j * np.array(row[key + "_imag"])
    if result.shape != (2, 2) or not np.isfinite(result).all():
        raise ValueError(f"Invalid {key} matrix")
    return result


def slope_difference(sample, reference):
    """Split the RCWA minus FEM power slope using the complex t_ps endpoints."""

    def secant(row):
        step = row["step_um"]
        if not np.isfinite(step) or step <= 0:
            raise ValueError("Expected a positive width step")
        a, b = (matrix(row[key], "t")[1, 0] for key in ("minus", "plus"))
        mean, derivative = (a + b) / 2, (b - a) / (2 * step)
        if not np.isclose(
            2 * np.vdot(mean, derivative).real, row["gradient"], atol=1e-12, rtol=1e-9
        ):
            raise ValueError("Power slope disagrees with complex transmission")
        return mean, derivative

    m, d = secant(sample)
    n, e = secant(reference)
    return dict(
        mean_amplitude_error=float(abs(m - n)),
        amplitude_derivative_error=float(abs(d - e)),
        from_mean_per_um=float(np.vdot(m - n, d + e).real),
        from_derivative_per_um=float(np.vdot(m + n, d - e).real),
    )


def compare(rcwa, fem, *, adjoint=False):
    """Report maximum complex entry errors and signed slopes, without assuming convergence."""
    if (rcwa["solver"], fem["solver"]) != ("rcwa", "fem"):
        raise ValueError("Expected RCWA then FEM")
    for key in (
        "case",
        "angle_deg",
        "azimuth_deg",
        "pitch_um",
        "wavelength_um",
        "height_um",
        "size_um",
        "epsilon_real",
        "epsilon_imag",
    ):
        if rcwa[key] != fem[key]:
            raise ValueError(f"Different {key}")
    rows = []
    for fourier in rcwa["runs"]:
        for mesh in fem["runs"]:
            if mesh.get("control"):
                continue
            if adjoint:
                if "gradient" not in fourier or "adjoint_gradient" not in mesh:
                    raise ValueError("Need RCWA autodiff and FEM adjoint gradients")
                a, b = fourier["gradient"], mesh["adjoint_gradient"]
                t = matrix(mesh, "t")[1, 0]
                dt = complex(*mesh["dt_ps_per_um"])
                if not np.isfinite([a, b, dt]).all() or not np.isclose(
                    b, 2 * (t.conjugate() * dt).real, atol=1e-12, rtol=1e-9
                ):
                    raise ValueError("Invalid gradients or inconsistent FEM power derivative")
                motion = {}
                if "local_gradient" in mesh:
                    local = mesh["local_gradient"]
                    tangent = complex(*mesh["local_dt_ps_per_um"])
                    if not np.isfinite([local, tangent]).all() or not np.isclose(
                        local, 2 * (t.conjugate() * tangent).real, atol=1e-12, rtol=1e-9
                    ):
                        raise ValueError("Inconsistent local power derivative")
                    motion = dict(
                        fem_local=local,
                        mesh_motion_change_per_um=local - b,
                        mesh_motion_amplitude_change_per_um=abs(tangent - dt),
                        mesh_motion_sign_reversal=bool(local * b < 0),
                    )
                rows.append(
                    dict(
                        **motion,
                        harmonics=fourier["harmonics"],
                        element_order=mesh["element_order"],
                        brick_cells=mesh["brick_cells"],
                        grading=mesh.get("grading", 1.0),
                        padding=mesh["padding"],
                        autodiff=a,
                        fem_adjoint=b,
                        signed_difference_per_um=a - b,
                        amplitude_error=float(abs(matrix(fourier, "t")[1, 0] - t)),
                    )
                )
                continue
            samples = [{x["step_um"]: x for x in run["width_sweep"]} for run in (fourier, mesh)]
            if not samples[0] or samples[0].keys() != samples[1].keys():
                raise ValueError("Unequal or empty width steps")
            for step, sample in samples[0].items():
                reference = samples[1][step]
                errors = {}
                for pos, a, b in (
                    ("center", fourier, mesh),
                    ("minus", sample["minus"], reference["minus"]),
                    ("plus", sample["plus"], reference["plus"]),
                ):
                    errors[pos] = {
                        k: float(np.max(np.abs(matrix(a, k) - matrix(b, k))))
                        for k in ("r", "t", "absorption")
                    }
                rows.append(
                    dict(
                        harmonics=fourier["harmonics"],
                        maxh=mesh["maxh"],
                        element_order=mesh.get("element_order"),
                        crystal_mesh=mesh["crystal_mesh"],
                        brick_cells=mesh.get("brick_cells"),
                        grading=mesh.get("grading", 1.0),
                        padding=mesh["padding"],
                        step_um=step,
                        errors=errors,
                        autodiff=fourier.get("gradient"),
                        rcwa_fd=sample["gradient"],
                        fem_fd=reference["gradient"],
                        slope_difference=slope_difference(sample, reference),
                    )
                )
    if not rows:
        raise ValueError("No paired pillar runs")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rcwa", type=Path)
    parser.add_argument("fem", type=Path)
    parser.add_argument("--adjoint", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            compare(
                json.loads(args.rcwa.read_text()),
                json.loads(args.fem.read_text()),
                adjoint=args.adjoint,
            ),
            indent=2,
            allow_nan=False,
        )
    )
