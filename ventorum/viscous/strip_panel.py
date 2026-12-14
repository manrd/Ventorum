"""Steady wall and wake source response for the strip boundary layer.

Use the internal Dirichlet system of L. Morino and C. C. Kuo (1974)
with the displacement sources of B. Maskew (1987, NASA CR-4023,
Eq. 12). Source strengths in Ventorum are normal velocities [m/s].
The potential kernels include the factor 1/(4 pi).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from ventorum.aero.system import has_rates
from ventorum.panel3d import kernels
from ventorum.panel3d.images import mirror_panels_y
from ventorum.panel3d.kutta import strip_influence_matrix
from ventorum.panel3d.post import compute_surface_velocity_and_cp, integrate_forces_and_moments, surface_gradient
from ventorum.panel3d.solver import PanelResult, _fold_wake


def _wake_sources(wake, wake_s):
    """Build source panels [m] along the free-air lifting wake (+x)."""
    edge = np.stack([wake.p_left, wake.p_right], axis=1)
    rows = edge[:, None, :, :] + wake_s[:, :, None, None] * np.array([1.0, 0.0, 0.0])
    return np.stack([
        rows[:, :-1, 0], rows[:, 1:, 0], rows[:, 1:, 1], rows[:, :-1, 1],
    ], axis=2).reshape(-1, 4, 3)


def _axial_velocity(solver, points, sources, wake):
    """Return the source [-] and doublet [1/m] maps at wake midpoints.

    The wake sources lie in planes parallel to x. The normal velocity
    jump of each source sheet has zero x component. Its on-sheet x
    velocity thus equals the mean of the exterior and interior limits.
    """
    source, doublet = kernels.source_velocity, kernels.doublet_velocity
    if solver.backend == "numba":
        from ventorum.panel3d.kernels_numba import doublet_velocity_numba, source_velocity_numba

        source, doublet = source_velocity_numba, doublet_velocity_numba

    def axial(kernel, panels):
        velocity = kernel(points, panels, solver.far_ratio)[:, :, 0].copy()
        if solver.mesh.half:
            velocity += kernel(points, mirror_panels_y(panels), solver.far_ratio)[:, :, 0]
        return velocity

    body = axial(doublet, solver.body_verts)
    vortex = strip_influence_matrix(axial(doublet, wake.panels), wake.strip_panel_indices)
    return axial(source, sources), _fold_wake(body, vortex, wake)


class StripPanel:
    """Project the Morino panel response onto each strip and its wake.

    Parameters
    ----------
    solver : PanelSolver
        CPU solver on a full wing or a symmetric half wing.
    cfg : _Configuration
        Active free-air configuration with its LU factors.
    tangent : numpy.ndarray
        Signed unit vector per body panel [-]. Use zero on caps.
    wake_s : numpy.ndarray
        Streamwise distances [m] from the shedding edge, starting at
        zero. Each row describes one strip in the order of cfg.wake.

    Attributes
    ----------
    response : numpy.ndarray
        Change in projected velocity per unit transpiration [-]. Both
        axes use body panel order followed by wake panels in strip order.
    wake_len : numpy.ndarray
        Streamwise lengths [m] of the wake source panels on each strip.
    """

    def __init__(self, solver, cfg, tangent, wake_s):
        self._solver = solver
        self._cfg = cfg
        self._tangent = tangent
        self.wake_len = np.diff(wake_s, axis=1)
        n = len(solver.centroids)
        sheet = _wake_sources(cfg.wake, wake_s)
        self._points = sheet.mean(axis=1)
        sources = np.concatenate([solver.body_verts, sheet])

        # The viscous wake carries sources. Only the lifting wake enters A.
        # Positive transpiration adds to sigma, so A dmu = -B dsigma.
        b = solver._matrices(solver.centroids, sources)[0]
        if solver.mesh.half:
            b += solver._matrices(solver.centroids, mirror_panels_y(sources))[0]
        parity = "sym" if solver.mesh.half else "full"
        self._mu = solver._solve_host(cfg, parity, -b)
        del b

        # Project the sparse surface gradient before applying the dense
        # response. No normal source term enters the wall speed.
        grad = solver._grad_op[:3*n]
        if solver.mesh.half:
            grad = grad[:, :n] + grad[:, n:]
        project = csr_matrix((-tangent.ravel(), np.arange(3*n), np.arange(0, 3*n+1, 3)), shape=(n, 3*n))
        self.response = np.empty((len(sources), len(sources)))
        self.response[:n] = (project @ grad) @ self._mu
        direct, induced = _axial_velocity(solver, self._points, sources, cfg.wake)
        self._wake_units = direct[:, :n] @ solver._unit_sigma + induced @ cfg.unit_mu
        self.response[n:] = direct + induced @ self._mu

    def baseline(self, condition):
        """Return the inviscid signed wall and axial wake speeds [m/s]."""
        solver = self._solver
        coeffs = solver._condition_coeffs(condition)
        n = len(solver.centroids)
        grad = np.einsum("k,nkd->nd", coeffs, self._cfg.unit_grad[:n])
        velocity, _ = compute_surface_velocity_and_cp(
            solver._condition_velocity(condition, solver.centroids), solver.normals, grad, condition.V_inf,
        )
        body = np.sum(velocity * self._tangent, axis=1)
        wake = solver._condition_velocity(condition, self._points)[:, 0] + self._wake_units @ coeffs
        return np.concatenate([body, wake])

    def result(self, condition, source) -> PanelResult:
        """Evaluate pressure and Trefftz loads for transpiration [m/s]."""
        solver, cfg = self._solver, self._cfg
        coeffs = solver._condition_coeffs(condition)
        mu = cfg.unit_mu @ coeffs + self._mu @ source
        mu_full = np.tile(mu, 2) if solver.mesh.half else mu
        geom = solver._full_geom
        onset = solver._condition_velocity(condition, geom.centroid)
        grad = surface_gradient(solver._grad_op, mu_full)
        velocity, cp = compute_surface_velocity_and_cp(onset, geom.normal, grad, condition.V_inf, has_rates(condition))
        loads = integrate_forces_and_moments(
            cp, geom.area, geom.normal, solver._moment_points, condition,
            solver.S_ref, solver.b_ref, solver.c_ref, solver.ref_point,
        )
        cdi, cn, cy = solver._trefftz_pair(cfg, mu_full, condition, coeffs)
        up, lo = cfg.wake.wake_up, cfg.wake.wake_lo
        n = len(mu)
        return PanelResult(
            **loads, CDi_trefftz=cdi, Cn_trefftz=cn, CY_farfield=cy, condition=condition,
            mu=mu, sigma=solver._unit_sigma @ coeffs + source[:n], cp=cp[:n], velocity=velocity[:n],
            mu_w=mu[up] - mu[lo], kutta_residual=float(np.max(np.abs(cp[up] - cp[lo]))),
        )
