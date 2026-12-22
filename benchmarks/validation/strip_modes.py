"""Compare a 960 × 560 nm strip at 1550 nm in two separate environments."""

import argparse
from importlib.metadata import version

import numpy as np


def index(y, z):
    return np.where((np.abs(y) < 0.48) & (np.abs(z) < 0.28), 2.0, 1.45)


def fem(step):
    from femwell.maxwell.waveguide import compute_modes
    from skfem import Basis, ElementTriP0, MeshTri

    # Uniform mesh with both interfaces exactly on element boundaries.
    mesh = MeshTri.init_tensor(*[np.linspace(-r, r, round(2 * r / step) + 1) for r in (2.0, 1.6)])
    basis = Basis(mesh, ElementTriP0())
    modes = compute_modes(basis, index(*basis.doflocs) ** 2, 1.55, num_modes=2, n_guess=1.8)
    return [float(m.n_eff.real) for m in modes]


def fourier(order):
    import jax

    jax.config.update("jax_enable_x64", True)
    from hyperbolic_optics.waveguide import solve_modes

    y, z = np.meshgrid((np.arange(200) - 99.5) * 0.02, (np.arange(160) - 79.5) * 0.02)
    eps = index(y, z)[..., None, None] ** 2 * np.eye(3)
    return [m.neff for m in solve_modes(eps, 1.55, (0.02, 0.02), (order, order), min_neff=1.45)]


def yee(step, window=(4.0, 3.2)):
    from hyperbolic_optics.waveguide import solve_yee

    y, z = np.meshgrid(*[(np.arange(round(d / step)) + 0.5) * step - d / 2 for d in window])
    eps = index(y, z)[..., None, None] ** 2 * np.eye(3)
    return [m.neff for m in solve_yee(eps, 1.55, (step, step), target_neff=1.8)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=("fem", "fourier", "yee"))
    args = parser.parse_args()
    if args.solver == "fem":
        print("femwell", version("femwell"))
        for step in (0.04, 0.02):
            print(step, fem(step), flush=True)
    elif args.solver == "yee":
        for step in (0.04, 0.02):
            for window in ((4.0, 3.2), (4.8, 4.0)):
                print(step, window, yee(step, window), flush=True)
    else:
        for order in (3, 5, 7):
            print(order, fourier(order), flush=True)
