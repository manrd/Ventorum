"""Compiled scalar integrals for the displaced harmonic wake.

The 64-node contour and Biot-Savart integrands are those in
``ventorum.unsteady.tail`` (Katz and Plotkin, 2001, chapters 10 and 13).
Each pair sums its nodes serially, without fast-math transforms.
"""

import cmath
import math

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def displaced_contour_integrals(a, rho2, kappa, nodes, weights):
    """Return four contour integrals for distances [m] and wavenumber [1/m].

    Parameters
    ----------
    a : numpy.ndarray
        Upstream distances [m], shape ``(n_pairs,)``.
    rho2 : numpy.ndarray
        Squared transverse distances [m^2], shape ``(n_pairs,)``.
    kappa : float
        Positive spatial wavenumber [1/m].
    nodes, weights : numpy.ndarray
        Dimensionless contour nodes and Jacobian-weight products [-].

    Returns
    -------
    numpy.ndarray
        Shape ``(n_pairs, 4)``. Columns are J30 [1/m^2], J31 [1/m],
        J50 [1/m^4] and J51 [1/m^3] from the numpy reference rule.
    """
    out = np.empty((a.size, 4), dtype=np.complex128)
    for i in prange(a.size):
        scale = min(math.sqrt(a[i] * a[i] + rho2[i]), 2.0 / kappa)
        j30 = j31 = j50 = j51 = 0.0j
        for q in range(nodes.size):
            uv = scale * nodes[q]
            xi = (1.0 - 1.0j) * uv
            wt = (1.0 - 1.0j) * (scale * weights[q]) * math.exp(-min(kappa * uv, 700.0))
            wt *= cmath.exp(-1j * kappa * uv)
            s = xi + a[i]
            r2 = s * s + rho2[i]
            inv_r3 = 1.0 / (cmath.sqrt(r2) * r2)
            inv_r5 = inv_r3 / r2
            j30 += wt * inv_r3
            j31 += (wt * xi) * inv_r3
            j50 += wt * inv_r5
            j51 += (wt * xi) * inv_r5
        out[i, 0] = j30
        out[i, 1] = j31
        out[i, 2] = j50
        out[i, 3] = j51
    return out
