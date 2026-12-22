"""Static transverse fields of longitudinally invariant electrodes."""

from typing import NamedTuple

import numpy as np


class StaticField(NamedTuple):
    potential_v: np.ndarray
    field_v_per_um: np.ndarray


def solve_static(eps_dc, spacing_um, voltage):
    """Solve div(ε_dc grad φ)=0 by linear triangular finite elements.

    Supply real transverse (y,z) relative permittivities [nz,ny,2,2] on
    cells, spacings (dy,dz) in µm, and electrode potentials [nz+1,ny+1]
    on nodes. Use NaN for free nodes. Unspecified exterior boundaries are
    insulating. Return nodal potential and cell-average E in (x,y,z).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    eps = np.asarray(eps_dc)
    volts = np.asarray(voltage)
    if eps.ndim != 4 or eps.shape[-2:] != (2, 2) or min(eps.shape[:2]) < 1:
        raise ValueError("Expected [nz,ny,2,2] transverse DC tensors")
    if (
        np.iscomplexobj(eps)
        or not np.isfinite(eps).all()
        or not np.allclose(eps, eps.swapaxes(-1, -2), rtol=0, atol=1e-12)
        or np.min(np.linalg.eigvalsh(eps)) <= 0
    ):
        raise ValueError("Use real symmetric positive-definite DC tensors")
    nz, ny = eps.shape[:2]
    if (
        volts.shape != (nz + 1, ny + 1)
        or np.iscomplexobj(volts)
        or np.isinf(volts).any()
        or np.isnan(volts).all()
    ):
        raise ValueError("Specify at least one finite nodal voltage, with NaN at free nodes")
    dy, dz = spacing_um
    if not all(np.isfinite(s) and s > 0 for s in (dy, dz)):
        raise ValueError("Spacings must be positive and finite")
    nodes = np.arange(volts.size).reshape(volts.shape)
    corners = np.stack([nodes[:-1, :-1], nodes[:-1, 1:], nodes[1:, :-1], nodes[1:, 1:]], -1)
    # Average both triangulations to remove bias toward one diagonal.
    gy = np.array([[-1, 1, 0, 0], [0, 0, -1, 1]]) / dy
    gz = np.array([[-1, 0, 1, 0], [0, -1, 0, 1]]) / dz
    local = np.zeros((nz, ny, 4, 4))
    for y in gy:
        for z in gz:
            grad = np.stack([y, z])
            local += grad.T @ eps @ grad * (dy * dz / 4)
    i, j = np.broadcast_arrays(corners[..., None], corners[..., None, :])
    stiffness = coo_matrix((local.ravel(), (i.ravel(), j.ravel())), shape=(volts.size,) * 2).tocsr()
    phi = volts.astype(float).ravel()
    free = np.isnan(phi)
    if free.any():
        rhs = -stiffness[free][:, ~free] @ phi[~free]
        phi[free] = spsolve(stiffness[free][:, free], rhs)
    e = np.zeros((nz, ny, 3))
    e[..., 1:] = -phi[corners] @ np.stack([gy.mean(axis=0), gz.mean(axis=0)], axis=-1)
    return StaticField(phi.reshape(volts.shape), e)
