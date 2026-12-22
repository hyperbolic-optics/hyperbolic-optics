"""Convergence of the six-ridge Fourier port model against quadratic FEM."""

from dataclasses import replace

import jax
import numpy as np

from hyperbolic_optics.coupling import FiniteGrating, guided_matrix
from hyperbolic_optics.fourier_ports import solve

if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    g = FiniteGrating(0.8, 0.5, 6, 0.4, 0.1, 2.0, 1.45)
    refs = {
        "te": (0.02310848 - 0.01040991j, 0.72112329 - 0.63779224j),
        "tm": (-0.00350039 - 0.00144246j, 0.71558351 - 0.68187305j),
    }
    for h, n, a in [
        (6, 30, 0),
        (12, 60, 0),
        (6, 30, 1.5),
        (6, 60, 1.5),
        (8, 80, 2),
        (8, 120, 2),
        (10, 150, 2.5),
    ]:
        for pol, (r, t) in refs.items():
            s = solve(g, polarization=pol, height=h, order=n, absorber=a)
            deembedded = s.matrix[1, 0] * np.exp(-1j * s.beta[0] * g.length)
            print(
                h,
                n,
                a,
                pol,
                abs(s.matrix[0, 0] - r),
                abs(deembedded - t),
                np.linalg.norm(s.matrix, 2),
                np.max(abs(s.matrix - s.matrix.T)),
                flush=True,
            )

    for count in (1, 3, 6, 12):
        for pol in refs:
            device = replace(g, periods=count)
            s = solve(device, polarization=pol, bloch=True)
            fd = guided_matrix(device, polarization=pol)
            print(
                "length",
                count,
                pol,
                "bloch_power",
                abs(s.bloch_factor) ** (2 * count),
                "finite_power",
                abs(s.matrix[1, 0]) ** 2,
                "fd_power",
                abs(fd[1, 0]) ** 2,
                "matrix_error",
                np.max(abs(s.matrix - fd)),
                flush=True,
            )
