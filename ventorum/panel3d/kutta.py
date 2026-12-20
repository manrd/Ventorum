# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Iterative pressure Kutta condition for the 3D panel method.

The linear Morino Kutta condition sets each wake strip strength from the
trailing-edge doublet jump. A thick trailing edge then keeps a pressure jump
between the upper and lower trailing-edge panels. The pressure Kutta
condition gives equal pressure for the edge-reconstructed trailing-edge
velocity by adjusting the wake strip strengths. The adjustment is
nonlinear because the pressure depends on the square of the surface speed.

The unknowns are the wake strip strength corrections. The residual at each
trailing-edge panel pair is the pressure jump. The iteration starts from
the Morino solution. Each Newton step uses an exact Jacobian built from the
linear sensitivity of the body doublets to the wake strengths. Each wake
strength enters the solved linear system on the right-hand side only, so one
triangular solve per wake strip gives one sensitivity column. The body
matrix factorization is reused. Broyden rank updates are allowed after the
first exact Jacobian; this module recomputes the exact Jacobian at each
step, which is the stronger option. The surface gradient is a linear
operator (see :func:`ventorum.panel3d.post.build_surface_gradient_operator`),
so the gradients of all sensitivity columns come from one sparse product.

PanelSolver uses an auxiliary potential at a shared shedding edge (Bose, 1994).
Ventorum extends the construction to three dimensions and selects the
side to adjust. The fit keeps the velocity along the edge on both sides.
With separate corners it retains the two ordinary panel gradients.

On a half mesh the solver gives the sensitivity of the full-mesh doublets
to each unknown: for a symmetric flow one correction per right strip that
also applies to its mirror strip; for an asymmetric flow one correction per
strip of the full wake, from the symmetric and the antisymmetric
factorizations (a correction on one side is half a symmetric plus half an
antisymmetric correction).

Published sources
-----------------
* Kinnas, S. A. and Hsin, C. Y., 1992, Boundary element method for the
  analysis of the unsteady flow around extreme propeller geometries,
  AIAA Journal, Vol. 30, No. 3 (iterative pressure Kutta).
* Katz, J. and Plotkin, A., 2001, Low-Speed Aerodynamics, 2nd ed.,
  Cambridge University Press, section 12.4 (the Kutta condition) and
  chapter 13 (the unsteady Bernoulli equation).
* Maskew, B., 1987, Program VSAERO Theory Document, NASA CR-4023.
* Bose, N., 1994, Explicit Kutta condition for an unsteady two-dimensional
  constant potential panel method, AIAA Journal, 32(5), pp. 1078-1080.
  DOI 10.2514/3.12097.
* Chouliaras, S. P., Kaklis, P. D., Kostas, K. V., Ginnis, A. I. and
  Politis, C. G., 2021, An isogeometric boundary element method for 3D
  lifting flows using T-splines, DOI 10.1016/j.cma.2020.113556
  (tip singularity, section 4.2 not verified).
* Golub, G. H. and Van Loan, C. F., 2013, Matrix Computations, 4th ed.,
  Johns Hopkins University Press, section 5.4.1 (numerical rank from the
  singular values; the test of a singular Newton Jacobian).

Conventions
-----------
* Geometry axes: x aft [m], y right [m], z up [m].
* Doublet strengths in [m^2/s]. Source strengths in [m/s].
* Pressure coefficient [-]. Residual is a pressure jump [-].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ventorum.panel3d.post import compute_surface_velocity_and_cp, surface_gradient

__all__ = [
    "PressureKuttaResult",
    "strip_influence_matrix",
    "trailing_edge_residual",
    "solve_pressure_kutta",
]

#: Largest number of Newton steps per pressure Kutta solve.
MAX_ITERATIONS = 20

#: Convergence threshold on the largest trailing-edge pressure jump [-].
TOLERANCE = 1.0e-6


def trailing_edge_residual(
    cp: np.ndarray,
    wake_up: np.ndarray,
    wake_lo: np.ndarray,
) -> np.ndarray:
    """Compute the trailing-edge pressure jump at each strip.

    Parameters
    ----------
    cp : numpy.ndarray
        Pressure coefficients on body panels with shape (Np,) [-].
    wake_up : numpy.ndarray
        Upper trailing-edge panel indices with shape (Ns,).
    wake_lo : numpy.ndarray
        Lower trailing-edge panel indices with shape (Ns,).

    Returns
    -------
    numpy.ndarray
        Residual vector with shape (Ns,) [-].
    """
    c = np.asarray(cp, dtype=float)
    up_idx = np.asarray(wake_up, dtype=int)
    lo_idx = np.asarray(wake_lo, dtype=int)
    return c[up_idx] - c[lo_idx]


def strip_influence_matrix(
    cw: np.ndarray,
    strip_panel_indices: list[list[int]],
) -> np.ndarray:
    """Sum wake panel potentials into one column per wake strip.

    Parameters
    ----------
    cw : numpy.ndarray
        Doublet potentials of wake panels with shape (Np, Nw) [-].
    strip_panel_indices : list of list of int
        Wake panel indices of each strip.

    Returns
    -------
    numpy.ndarray
        Strip influence matrix with shape (Np, Ns) [-].
    """
    c = np.asarray(cw, dtype=float)
    n_s = len(strip_panel_indices)
    d_mat = np.zeros((c.shape[0], n_s), dtype=float)
    lengths = np.fromiter(map(len, strip_panel_indices), dtype=np.intp, count=n_s)
    active = lengths > 0
    if np.any(active):
        cols = np.concatenate(strip_panel_indices).astype(np.intp, copy=False)
        starts = np.cumsum(lengths) - lengths
        d_mat[:, active] = np.add.reduceat(c[:, cols], starts[active], axis=1)
    return d_mat


@dataclass(slots=True)
class PressureKuttaResult:
    """Result of the pressure Kutta iteration.

    Attributes
    ----------
    delta : numpy.ndarray
        Wake strength corrections of the unknowns with shape (Nu,) in m^2/s.
    mu_full : numpy.ndarray
        Corrected body doublets on the full mesh with shape (Nf,) in m^2/s.
    n_iters : int
        Number of Newton updates performed.
    residual : float
        Final largest trailing-edge pressure jump [-].
    converged : bool
        True when the residual falls below the tolerance.
    lstsq_steps : int
        Number of Newton steps that used the least-squares solution
        because the Jacobian was singular. The Jacobian is singular when
        its smallest singular value is at most ``n eps`` times its largest
        (``n`` unknowns, ``eps`` the float64 machine epsilon). An exact
        zero pivot of the LU factorization is not a reliable test: it
        depends on the rounding of the BLAS kernel.
    """

    delta: np.ndarray
    mu_full: np.ndarray
    n_iters: int
    residual: float
    converged: bool
    lstsq_steps: int = 0


def _surface_cp(grad_op, mu_full, v_onset, normals, v_inf, rates=False):
    """Return the surface velocity (Nf, 3) in m/s and Cp (Nf,) of a doublet vector."""
    grad = surface_gradient(grad_op, mu_full)
    return compute_surface_velocity_and_cp(v_onset, normals, grad, v_inf, rates)


@dataclass(slots=True)
class _PanelEdges:
    """Geometry for the pressure and outflow checks on the full wake.

    Each row represents one full-wake strip. The pair holds its upper
    and lower panel indices. Offsets run from the centroids to the edge
    midpoint [m]. The transverse directions [1/m] point towards the edge.
    """

    pair: np.ndarray
    offsets: np.ndarray
    transverse: np.ndarray

    def reverse_strips(self, velocity):
        """Return full-wake indices without outflow on both sides (velocity in m/s)."""
        towards = np.sum(velocity[self.pair] * self.transverse, axis=2)
        return tuple(np.flatnonzero(np.any(towards <= 0.0, axis=1)).tolist())

    def panel_residual(self, cp):
        """Return the largest ordinary panel pressure jump [-] on the full wake."""
        up, lo = self.pair.T
        return float(np.max(np.abs(cp[up] - cp[lo])))


@dataclass(slots=True)
class _EdgeGradient(_PanelEdges):
    """Linear reconstruction of the wake jump at a common edge.

    The weight [1/m] has the sign of the target side in the jump. Strip
    maps each row to the corresponding independent wake correction.
    """

    target: np.ndarray
    weight: np.ndarray
    strip: np.ndarray

    def apply(self, grad, delta):
        """Fit the edge potentials in place for a field or its sensitivity columns.

        The gradient is in m/s and the wake correction is in m^2/s.
        Their derivatives with respect to the correction are in 1/m and
        dimensionless, respectively.
        """
        along = np.einsum("sij,sij...->si...", self.offsets, grad[self.pair])
        defect = delta[self.strip] - (along[:, 0] - along[:, 1])
        grad[self.target] += np.einsum("sj,s...->sj...", self.weight, defect)

    def outflow_step(self, velocity, dv_target, speed, jump, jac):
        """Linearize the positive speed root on rows near a branch change.

        Let u [m/s] be the signed target speed towards the edge. The
        pressure jump R gives the required squared speed a [m^2/s^2]
        as u^2 + sign R V_inf^2. At fixed a the pressure Newton change
        (a - u^2)/(2 u) exceeds u when a > 3 u^2 and u > 0. There or
        with nonpositive u, use (sqrt(a) - u)/V_inf. Differentiate a
        too. Keep the pressure row if no positive square root exists.
        Only independent rows enter the solve. The mirror rows follow.
        """
        n = len(jump)
        target = self.target[:n]
        sign = np.where(target == self.pair[:n, 0], 1.0, -1.0)
        unit = self.weight[:n] * sign[:, None]
        unit /= np.linalg.norm(unit, axis=1)[:, None]
        u = np.sum(unit * velocity[target], axis=1)
        a = u**2 + sign * jump * speed**2
        use = (a > 0.0) & ((u <= 0.0) | (a > 3.0 * u**2))
        if not np.any(use):
            return jump, jac
        root = np.sqrt(a[use])
        du = np.einsum("ij,ijk->ik", unit[use], dv_target[use])
        da = 2 * u[use, None] * du + (sign[use, None] * speed**2) * jac[use]
        residual, matrix = jump.copy(), jac.copy()
        residual[use] = (root - u[use]) / speed
        matrix[use] = (da / (2 * root[:, None]) - du) / speed
        return residual, matrix


def _edge_gradient(mesh, geom, wake, strip, velocity, onset, rates, *, local_pair=None, rate=None):
    """Apply Ventorum's 3D extension of the edge potential of Bose (1994).

    Use the full mesh and the Morino velocity and onset in m/s. Keep the
    derivative along the edge on each side. Fit the transverse derivative
    on the side with the larger attainable Cp. Ventorum selects this side
    to permit a real outgoing speed even with large crossflow. Hold the choice
    fixed for the Newton solve. If a pair has separate corners, use the
    ordinary gradients on the entire mesh for every condition. The march
    can supply fields in local upper and lower panel order.
    """
    pair = wake.wake_edges[:, :2]
    nodes = wake.wake_edges[:, 2:]
    shared = np.any(mesh.panels[pair, :, None] == nodes[:, None, None, :], axis=2)
    if np.unique(pair).size != pair.size:
        return None
    ends = mesh.nodes[nodes]
    offsets = ends.mean(axis=1)[:, None] - geom.centroid[pair]
    edge = ends[:, 1] - ends[:, 0]
    transverse = np.cross(edge[:, None], geom.normal[pair])
    scale = np.sum(transverse * offsets, axis=2)
    if np.any(scale == 0.0):
        return None
    # The dot product with the centroid-to-edge offset is now one.
    transverse /= scale[:, :, None]
    if local_pair is not None:
        pair = local_pair
    if not np.all(shared):
        return _PanelEdges(pair, offsets, transverse)
    unit = transverse / np.linalg.norm(transverse, axis=2, keepdims=True)
    v = velocity[pair]
    parallel = v - np.sum(v * unit, axis=2, keepdims=True) * unit
    limit = -np.sum(parallel**2, axis=2)
    if rates:
        limit += np.sum(onset[pair]**2, axis=2)
    if rate is not None:
        limit += 2 * rate[pair]
    side = np.argmax(limit, axis=1)
    rows = np.arange(len(pair))
    weight = transverse[rows, side] * (1 - 2 * side[:, None])
    return _EdgeGradient(pair, offsets, transverse, pair[rows, side], weight, strip)


def _numerically_singular(jac: np.ndarray) -> bool:
    """Return True if the square matrix *jac* is singular to float64 round-off.

    The test is the numerical rank of Golub and Van Loan (section 5.4.1):
    the smallest singular value is at most ``n eps`` times the largest,
    with ``n`` the size of the matrix and ``eps`` the float64 machine
    epsilon. A zero matrix is singular. A matrix with a value that is not
    finite is not tested (the result is False); :func:`solve_pressure_kutta`
    stops before this test in that case.
    """
    if jac.size == 0 or not np.all(np.isfinite(jac)):
        return False
    sv = np.linalg.svd(jac, compute_uv=False)
    return bool(sv[-1] <= jac.shape[0] * np.finfo(np.float64).eps * sv[0])


def solve_pressure_kutta(
    mu_full0: np.ndarray,
    z_full: np.ndarray,
    grad_op,
    wake_up: np.ndarray,
    wake_lo: np.ndarray,
    normals_full: np.ndarray,
    v_onset_full: np.ndarray,
    v_inf: float,
    max_iter: int = MAX_ITERATIONS,
    tol: float = TOLERANCE,
    rates: bool = False,
    *,
    edge: _EdgeGradient | None = None,
    g_z: np.ndarray | None = None,
) -> PressureKuttaResult:
    """Iterate the wake strengths to zero trailing-edge pressure jump.

    The body doublets follow the wake corrections through the sensitivity
    matrix *z_full*: ``mu_full = mu_full0 + z_full @ delta``. The corrections
    start at zero (the Morino solution). Each Newton step solves
    ``J d = -R`` with the exact Jacobian
    ``J[s, t] = 2 (V_up(s) . g_t,up(s) - V_lo(s) . g_t,lo(s)) / V_inf^2``,
    where ``g_t`` is the surface gradient of column t of *z_full*. Near
    a reversal the edge fit uses the positive speed root and its exact
    derivative for that row. The line search tests the pressure jump.
    The edge fit allows ten halvings, as in the viscous coupling.
    The independent panel gradients allow five.

    Parameters
    ----------
    mu_full0 : numpy.ndarray
        Morino body doublets on the full mesh with shape (Nf,) in m^2/s.
    z_full : numpy.ndarray
        Sensitivity of the full-mesh doublets to the unknown wake
        corrections with shape (Nf, Nu) [-].
    grad_op : scipy.sparse.spmatrix
        Surface gradient operator of the full mesh with shape (3 Nf, Nf)
        in 1/m.
    wake_up : numpy.ndarray
        Upper trailing-edge panel indices of the residual with shape (Nu,).
    wake_lo : numpy.ndarray
        Lower trailing-edge panel indices of the residual with shape (Nu,).
    normals_full : numpy.ndarray
        Full mesh unit normals with shape (Nf, 3).
    v_onset_full : numpy.ndarray
        Onset velocity at full centroids with shape (Nf, 3) in m/s.
    v_inf : float
        Free-stream speed in m/s.
    max_iter : int, default=20
        Maximum Newton steps.
    tol : float, default=1e-6
        Convergence threshold on ``max abs(delta Cp)`` [-].
    rates : bool, default=False
        True when the condition has a body rate. Cp then includes the
        kinematic term of the rotating body (see
        :func:`ventorum.panel3d.post.compute_surface_velocity_and_cp`).
        The term does not depend on the doublets, so the Jacobian does not
        change.
    edge : _EdgeGradient or None, optional
        Common edge fit for the field and all sensitivity columns.
        Without a common edge, use the independent panel gradients.
    g_z : numpy.ndarray or None, optional
        Surface gradients of the columns of *z_full* before the edge fit,
        ``surface_gradient(grad_op, z_full)``, with shape (Nf, 3, Nu) in
        1/m, dtype float64. They depend only on the configuration, so a
        sweep of conditions can compute them once. The function does not
        change this array. None computes them here.

    Returns
    -------
    PressureKuttaResult
        Corrections, corrected doublets, step count, residual and the
        convergence flag.

    Raises
    ------
    ValueError
        If the number of residuals is not the number of unknowns, or if
        *g_z* does not have the shape (Nf, 3, Nu) and the dtype float64.
    """
    mu_f = np.array(mu_full0, dtype=float, copy=True).reshape(-1)
    z_f = np.asarray(z_full, dtype=float)
    n_u = z_f.shape[1]
    up_idx = np.asarray(wake_up, dtype=int).reshape(-1)
    lo_idx = np.asarray(wake_lo, dtype=int).reshape(-1)
    v_on = np.asarray(v_onset_full, dtype=float)
    v_inf_f = float(v_inf)

    if n_u == 0 or v_inf_f <= 1.0e-12:
        return PressureKuttaResult(np.zeros(n_u), mu_f, 0, 0.0, True)
    if up_idx.shape[0] != n_u or lo_idx.shape[0] != n_u:
        raise ValueError(
            f"The pressure Kutta system needs one residual per unknown: "
            f"{up_idx.shape[0]} residuals for {n_u} unknowns."
        )
    if g_z is not None:
        g_z = np.asarray(g_z)
        if g_z.shape != (z_f.shape[0], 3, n_u) or g_z.dtype != np.float64:
            raise ValueError(
                f"The gradients g_z need the shape ({z_f.shape[0]}, 3, {n_u}) and the dtype float64. "
                f"They have the shape {g_z.shape} and the dtype {g_z.dtype}."
            )

    return _iterate_pressure(
        mu_f, z_f, grad_op, up_idx, lo_idx, normals_full, v_on, v_inf_f, rates, max_iter, tol, edge, g_z,
    )


def _iterate_pressure(
    mu_f, z_f, grad_op, up_idx, lo_idx, normals_full, v_on, v_inf_f, rates,
    max_iter=MAX_ITERATIONS, tol=TOLERANCE, edge=None, g_z=None,
):
    """Start Newton at Morino, with an optional auxiliary edge potential.

    Body doublets are in m^2/s. Onset and free-stream speeds are in m/s.
    *g_z* holds the surface gradients of the columns of *z_f* [1/m], or
    None to compute them.
    """
    def evaluate(mu, correction):
        if edge is None:
            return _surface_cp(grad_op, mu, v_on, normals_full, v_inf_f, rates)
        grad = surface_gradient(grad_op, mu)
        edge.apply(grad, correction)
        return compute_surface_velocity_and_cp(v_on, normals_full, grad, v_inf_f, rates)

    # Gradients of all sensitivity columns: shape (Nf, 3, Nu).
    if g_z is None:
        g_z = surface_gradient(grad_op, z_f)
    elif edge is not None:
        # The edge fit changes the gradients in place. Keep the input.
        g_z = np.array(g_z, copy=True)
    if edge is not None:
        edge.apply(g_z, np.eye(z_f.shape[1]))
    return _newton_pressure(mu_f, z_f, evaluate, g_z, up_idx, lo_idx, v_inf_f, max_iter, tol, edge)


def _unsteady_pressure(solver, mu, z, grad, g_z, onset, speed, rate, alpha, slide):
    """Solve the Kinnas and Hsin (1992) condition on the attached row.

    The fields contain upper panels followed by lower panels. At Morino,
    mu is the doublet [m^2/s], grad its surface gradient [m/s] and rate
    its backward difference [m^2/s^2]. The current coefficient alpha
    [1/s] multiplies each sensitivity z [-]. The gradient columns g_z
    [1/m] include the direct edge correction after the fit. The onset,
    free stream and grid velocity relative to the material are in m/s.
    Only this strip system needs to be on the host for a CUDA march.
    """
    wake = solver.wake
    ids = np.r_[wake.wake_up, wake.wake_lo]
    normals = solver.normals[ids]
    up, lo = np.split(np.arange(len(ids)), 2)
    velocity, _ = compute_surface_velocity_and_cp(onset, normals, grad, speed, True)
    # Subtracting the tangential slip from both speeds completes the
    # square in Bernoulli. Use these speeds only to select the fit side.
    local_onset = onset if slide is None else onset - slide
    pairs = _edge_gradient(
        solver.mesh, solver._full_geom, wake, up, velocity if slide is None else velocity - slide,
        local_onset, not np.all(local_onset == local_onset[0]), local_pair=np.column_stack((up, lo)), rate=rate,
    )
    edge = pairs if isinstance(pairs, _EdgeGradient) else None
    if edge is not None:
        edge.apply(grad, np.zeros(len(up)))
        edge.apply(g_z, np.eye(len(up)))

    # Both the fitted gradient and the BDF rate are affine in the wake
    # corrections. The previous accepted doublets stay fixed in Newton.
    rate_z = alpha * z
    if slide is not None:
        rate = rate - np.sum(slide * grad, axis=1)
        rate_z -= np.einsum("ij,ijk->ik", slide, g_z)

    def evaluate(_value, delta):
        velocity, cp = compute_surface_velocity_and_cp(onset, normals, grad + g_z @ delta, speed, True)
        cp += (2 / speed**2) * (rate + rate_z @ delta)
        return velocity, cp

    result = _newton_pressure(
        mu, z, evaluate, g_z, up, lo, speed, MAX_ITERATIONS, TOLERANCE, edge, rate_z,
    )
    return result, grad + g_z @ result.delta


def _newton_pressure(mu_f, z_f, evaluate, g_z, up_idx, lo_idx, v_inf_f, max_iter, tol, edge, rate_z=None):
    """Solve the pressure rows, including optional material rate derivatives [1/s]."""
    delta = np.zeros(z_f.shape[1], dtype=float)
    if edge is not None:
        dv_target = -g_z[edge.target[:len(delta)]]
    g_up = g_z[up_idx]
    g_lo = g_z[lo_idx]

    v_surf, cp = evaluate(mu_f, delta)
    resid = trailing_edge_residual(cp, up_idx, lo_idx)
    max_res = float(np.max(np.abs(resid)))
    if max_res < tol:
        return PressureKuttaResult(delta, mu_f, 0, max_res, True)

    n_iters = 0
    lstsq_steps = 0
    converged = False
    for _ in range(int(max_iter)):
        # Exact Jacobian from the linearized pressure at the current speed.
        jac = 2.0 * (
            np.einsum("sd,sdt->st", v_surf[up_idx], g_up)
            - np.einsum("sd,sdt->st", v_surf[lo_idx], g_lo)
        ) / v_inf_f**2
        if rate_z is not None:
            jac += (2 / v_inf_f**2) * (rate_z[up_idx] - rate_z[lo_idx])
        if edge is not None:
            resid, jac = edge.outflow_step(v_surf, dv_target, v_inf_f, resid, jac)
        if not (np.all(np.isfinite(jac)) and np.all(np.isfinite(resid))):
            # A speed that is not finite at a trailing-edge panel: no Newton
            # step is possible. Stop with the current state, not converged.
            break
        if _numerically_singular(jac):
            # Singular Jacobian (for example a degenerate trailing-edge
            # pair): take the least-squares step and count it.
            step, _, _, _ = np.linalg.lstsq(jac, -resid, rcond=None)
            lstsq_steps += 1
        else:
            try:
                step = np.linalg.solve(jac, -resid)
            except np.linalg.LinAlgError:
                step, _, _, _ = np.linalg.lstsq(jac, -resid, rcond=None)
                lstsq_steps += 1
        n_iters += 1

        # A full step can cross a stationary point. Require a decrease
        # with the edge fit. Retain the original panel reference search.
        frac_used = 1.0
        # Test the physical pressure jump even for a speed row.
        for halve in range(11 if edge is not None else 6):
            frac = 0.5**halve
            trial = mu_f + z_f @ (frac * step)
            _, cp_try = evaluate(trial, delta + frac * step)
            m_try = float(np.max(np.abs(trailing_edge_residual(cp_try, up_idx, lo_idx))))
            if m_try < max_res:
                frac_used = frac
                break
        else:
            if edge is not None:
                break
        delta = delta + frac_used * step
        mu_f = mu_f + z_f @ (frac_used * step)
        v_surf, cp = evaluate(mu_f, delta)
        resid = trailing_edge_residual(cp, up_idx, lo_idx)
        max_res = float(np.max(np.abs(resid)))
        if max_res < tol:
            converged = True
            # Resolve small differences in the refined GPU wake response.
            # Keep a closed root if the next step cannot improve the fit.
            if edge is None or max_res < 1.0e-10:
                break

    return PressureKuttaResult(
        delta, mu_f, int(n_iters), float(max_res), bool(converged), int(lstsq_steps),
    )
