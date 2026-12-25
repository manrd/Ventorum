"""Solve the unsteady Morino system on the device.

Use the Woodbury identity (M. A. Woodbury, 1950) for the first wake row.
When the body or its ground image moves, use the updated anchor inverse
as a right preconditioner for GMRES (Y. Saad and M. H. Schultz, 1986).
For a float32 LU, refine the direct solution with float64 residuals and
updates (N. J. Higham, Accuracy and Stability of Numerical Algorithms,
second edition, 2002, chapter 12).

With a manual Tenuon selection of the GPU kernels, the factors come from
Tenuon DenseLU. A float64 system of 256 rows or more then uses the
mixed-precision mode of :mod:`ventorum.gpu.linalg_tenuon`: a float32 factor
with iterative refinement in float64.
"""

from __future__ import annotations

import torch

from ventorum.gpu import linalg
from ventorum.panel3d import gpu as panel_gpu

# The time derivative amplifies the error of successive solutions. Require
# a true residual near double precision round-off before reusing an anchor.
_GMRES_RTOL = 8 * torch.finfo(torch.float64).eps
_GMRES_MAXITER = 15


def _gmres(apply, inverse, rhs, initial, scale):
    """Return the doublets [m^2/s] and relative residual [-], or request a new LU.

    Use the right-preconditioned Arnoldi iteration of Saad and Schultz
    (1986). Keep the preconditioned vectors for the update. This avoids
    another rounding of the correction through the float32 factors.
    """
    if initial is None:
        initial = torch.zeros_like(rhs)
    residual = rhs - apply(initial)
    beta = torch.linalg.vector_norm(residual)
    if beta <= _GMRES_RTOL * scale:
        return initial, beta / scale

    steps = min(len(rhs), _GMRES_MAXITER)
    basis = rhs.new_empty((steps + 1, len(rhs)))
    directions = rhs.new_empty((steps, len(rhs)))
    h = rhs.new_zeros((steps + 1, steps))
    projected = rhs.new_zeros(steps + 1)
    projected[0] = beta
    basis[0] = residual / beta
    for j in range(steps):
        size = j + 1
        directions[j] = inverse(basis[j])
        v = apply(directions[j])
        # Orthogonalize twice. Each pass uses two matrix-vector products
        # on the device, independent of the number of previous vectors.
        q = basis[:size]
        for _ in range(2):
            projection = q @ v
            h[:size, j] += projection
            v -= q.T @ projection
        h[size, j] = torch.linalg.vector_norm(v)
        block = h[:size + 1, :size]
        target = projected[:size + 1]
        weights = linalg.lstsq(block, target).solution
        if torch.linalg.vector_norm(target - block @ weights) <= _GMRES_RTOL * scale:
            mu = initial + directions[:size].T @ weights
            error = torch.linalg.vector_norm(rhs - apply(mu)) / scale
            if error <= _GMRES_RTOL:
                return mu, error
            break
        basis[size] = v / h[size, j].clamp_min(1e-300)
    return None


def _gmres_columns(apply, inverse, rhs, initial, scale):
    """Use one anchor for the doublets [m^2/s] and all wake sensitivities [-]."""
    if rhs.ndim == 1:
        return _gmres(apply, inverse, rhs, initial, scale)
    solution = torch.empty_like(rhs)
    errors = torch.empty_like(scale)
    for j, column in enumerate(rhs.T):
        # Only the source column has a doublet history.
        result = _gmres(apply, inverse, column, initial if j == 0 else None, scale[j])
        if result is None:
            return None
        solution[:, j], errors[j] = result
    return solution, errors.max()


class PanelMarchSolve:
    """Keep the LU of the body and its ground image across time steps.

    Parameters
    ----------
    dtype : torch.dtype
        Precision of the body and strip LU factors.
    up, lo : torch.Tensor
        Upper and lower trailing-edge indices in strip order on the device.
    record : callable, optional
        Function that gets each Tenuon factor after a solve with it. The
        march records the dense solver that ran.
    """

    def __init__(self, dtype, up, lo, record=None):
        self.record = record
        self.dtype = dtype
        self.up = up
        self.lo = lo
        self.lu = None
        self._current = False

    def _jump(self, x):
        """Apply the upper minus lower difference E to each column."""
        return x[self.up] - x[self.lo]

    def _inverse(self, first):
        """Build the inverse of the anchor C plus the current wake term D E."""
        def solve_lu(lu, rhs):
            one = rhs.ndim == 1
            solution = panel_gpu.lu_solve_device(lu, (rhs[:, None] if one else rhs).to(self.dtype))
            if self.record is not None and getattr(lu, "is_tenuon_factor", False):
                self.record(lu)
            return (solution[:, 0] if one else solution).double()

        def solve_body(rhs):
            return solve_lu(self.lu, rhs)

        if first is None:
            return solve_body

        # Z = C^-1 D. Factor the small strip system once for all
        # corrections and Krylov vectors of this sample.
        z = solve_body(first)
        strips = self._jump(z)
        strips.diagonal().add_(1)
        lu = panel_gpu.lu_factor_device(strips.to(self.dtype))

        def solve_updated(rhs):
            y = solve_body(rhs)
            return y - z @ solve_lu(lu, self._jump(y))

        return solve_updated

    def solve(self, body, rhs, first, initial=None, *, changed=False):
        """Solve (C + D E) mu = b with a direct or a preconditioned solve.

        Parameters
        ----------
        body : torch.Tensor
            Current float64 body matrix C [-], including any ground image.
        rhs : torch.Tensor
            Source and shed wake right-hand side b [m^2/s] in float64.
            For pressure Kutta, append the columns of -D [-] to b.
        first : torch.Tensor or None
            Attached wake influence D [-] in float64, or None before shedding.
        initial : torch.Tensor, optional
            Initial doublets [m^2/s] for GMRES.
        changed : bool, optional
            True when C changed since the previous solve.

        Returns
        -------
        mu : torch.Tensor
            Body doublets [m^2/s] and any wake sensitivity columns [-]
            in float64 on the device.
        residual : torch.Tensor
            Largest relative Euclidean residual [-] over all columns.
        """
        def apply(mu):
            value = body @ mu
            if first is not None:
                value += first @ self._jump(mu)
            return value

        scale = torch.linalg.vector_norm(rhs, dim=0).clamp_min(1e-300)
        # Holding a new pose does not make the old anchor current again.
        if changed:
            self._current = False
        if not self._current:
            if self.lu is not None:
                try:
                    result = _gmres_columns(apply, self._inverse(first), rhs, initial, scale)
                except torch.linalg.LinAlgError:
                    # The old anchor with the new strip update or the
                    # projected system can lose rank. Use the current C.
                    result = None
                if result is not None:
                    return result
                self.lu = None
            self.lu = panel_gpu.lu_factor_device(body.to(self.dtype))
            self._current = True

        inverse = self._inverse(first)
        mu = inverse(rhs)
        residual = rhs - apply(mu)
        if self.dtype == torch.float32:
            for _ in range(2):
                mu += inverse(residual)
                residual = rhs - apply(mu)
        error = torch.linalg.vector_norm(residual, dim=0) / scale
        return mu, error.max() if error.ndim else error
