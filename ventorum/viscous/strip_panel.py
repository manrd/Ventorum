"""Steady wall and wake source response for the strip boundary layer.

Use the internal Dirichlet system of L. Morino and C. C. Kuo (1974)
with the displacement sources of B. Maskew (1987, NASA CR-4023,
Eq. 12). Source strengths in Ventorum are normal velocities [m/s].
The potential kernels include the factor 1/(4 pi).

With the pressure Kutta condition the wake strip strengths are
unknowns too (Kinnas and Hsin, 1992; see :mod:`ventorum.panel3d.kutta`).
The strip field then follows the corrected wake as well.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from ventorum.aero.system import has_rates
from ventorum.core.errors import InputError
from ventorum.panel3d import kernels
from ventorum.panel3d.images import mirror_panels_y, reflect_panels_plane
from ventorum.panel3d.kutta import (
    _EdgeGradient,
    _PanelEdges,
    _edge_gradient,
    _surface_cp,
    solve_pressure_kutta,
    strip_influence_matrix,
)
from ventorum.panel3d.post import (
    compute_surface_velocity_and_cp,
    integrate_forces_and_moments,
    surface_gradient,
)
from ventorum.panel3d.solver import PanelResult, _ASYM_COLS, _fold_wake


def _images(panels, solver, ground):
    """Yield the panel sets of the half mesh and of the ground, as the solve does."""
    yield panels
    if solver.mesh.half:
        yield mirror_panels_y(panels)
    if ground is not None:
        normal, offset = ground
        yield reflect_panels_plane(panels, normal, offset)
        if solver.mesh.half:
            yield reflect_panels_plane(mirror_panels_y(panels), normal, offset)


def _wake_sources(wake, wake_s, direction=None):
    """Build source panels [m] along the lifting wake.

    The wake follows the body x axis in free air (default) and the free
    stream in ground effect, as the steady panel wake does.
    """
    edge = np.stack([wake.p_left, wake.p_right], axis=1)
    step = np.array([1.0, 0.0, 0.0]) if direction is None else np.asarray(direction, dtype=float)
    rows = edge[:, None, :, :] + wake_s[:, :, None, None] * step
    return np.stack([
        rows[:, :-1, 0], rows[:, 1:, 0], rows[:, 1:, 1], rows[:, :-1, 1],
    ], axis=2).reshape(-1, 4, 3)


def _axial_velocity(solver, points, sources, wake, ground=None, direction=None):
    """Return the source [-] and doublet [1/m] maps at wake midpoints.

    The wake sources lie in planes parallel to the wake direction. The
    normal velocity jump of each source sheet has zero component along
    that direction. Its on-sheet speed thus equals the mean of the
    exterior and interior limits. In ground effect, *direction* is the
    free-stream wake direction and the images of the body and of the wake
    have the same strengths as in the steady panel solve.
    """
    source, doublet = kernels.source_velocity, kernels.doublet_velocity
    if solver.backend == "numba":
        from ventorum.panel3d.kernels_numba import doublet_velocity_numba, source_velocity_numba

        source, doublet = source_velocity_numba, doublet_velocity_numba
    elif solver.backend == "tenuon":
        from ventorum.panel3d.kernels_tenuon import doublet_velocity_tenuon, source_velocity_tenuon

        source, doublet = source_velocity_tenuon, doublet_velocity_tenuon

    def images(panels):
        """Yield the panel sets of the half mesh and of the ground, as the solve does."""
        return _images(panels, solver, ground)

    def axial(kernel, panels):
        total = None
        for image in images(panels):
            part = kernel(points, image, solver.far_ratio)
            part = part[:, :, 0] if direction is None else np.einsum("pjk,k->pj", part, direction)
            if total is None:
                total = part.copy()
            else:
                total += part
        return total

    body = axial(doublet, solver.body_verts)
    vortex = strip_influence_matrix(axial(doublet, wake.panels), wake.strip_panel_indices)
    return axial(source, sources), _fold_wake(body, vortex, wake)


def _image_sum(kernel, sets, points, solver, direction):
    """Sum one kernel over panel sets [-] at points."""
    total = None
    for image in sets:
        part = kernel(points, image, solver.far_ratio)
        part = part[:, :, 0] if direction is None else np.einsum("pjk,k->pj", part, direction)
        if total is None:
            total = part.copy()
        else:
            total += part
    return total


def _split_maps(solver, points, sources, wake, ground=None, direction=None):
    """Return the source, body and wake maps of the pressure Kutta field.

    The body map has one column per full-mesh panel. The wake maps have one
    column per strip of the solved wake: the wake itself and, on a half
    mesh, its mirror. The source map has one column per source panel.
    """
    source, doublet = kernels.source_velocity, kernels.doublet_velocity
    if solver.backend == "numba":
        from ventorum.panel3d.kernels_numba import doublet_velocity_numba, source_velocity_numba

        source, doublet = source_velocity_numba, doublet_velocity_numba
    elif solver.backend == "tenuon":
        from ventorum.panel3d.kernels_tenuon import doublet_velocity_tenuon, source_velocity_tenuon

        source, doublet = source_velocity_tenuon, doublet_velocity_tenuon

    def axial(kernel, panels):
        return _image_sum(kernel, list(_images(panels, solver, ground)), points, solver, direction)

    body = list(_images(solver.body_verts, solver, ground))
    wake_panels = list(_images(wake.panels, solver, ground))
    strips = wake.strip_panel_indices
    if solver.mesh.half:
        body_full = np.column_stack([_image_sum(doublet, body[0::2], points, solver, direction),
                                     _image_sum(doublet, body[1::2], points, solver, direction)])
        vortex = (strip_influence_matrix(_image_sum(doublet, wake_panels[0::2], points, solver, direction), strips),
                  strip_influence_matrix(_image_sum(doublet, wake_panels[1::2], points, solver, direction), strips))
    else:
        body_full = _image_sum(doublet, body, points, solver, direction)
        vortex = (strip_influence_matrix(_image_sum(doublet, wake_panels, points, solver, direction), strips),)
    return axial(source, sources), body_full, vortex


@dataclass
class _KuttaField:
    """Strip field and pressure Kutta state of one source vector.

    Attributes
    ----------
    field : numpy.ndarray
        Signed wall and axial wake speeds [m/s], in the solve order.
    result : ventorum.panel3d.kutta.PressureKuttaResult
        Wake corrections [m^2/s], corrected full doublets [m^2/s],
        iterations, residual [-] and the convergence flag.
    edge : _EdgeGradient or None
        Common edge fit of the condition, or None for the ordinary
        panel gradients.
    pairs : _PanelEdges or None
        Trailing-edge pairs of the diagnostics.
    """

    field: np.ndarray
    result: object
    edge: _EdgeGradient | None
    pairs: _PanelEdges | None


class StripPanel:
    """Project the Morino panel response onto each strip and its wake.

    Parameters
    ----------
    solver : PanelSolver
        CPU solver on a full wing or a symmetric half wing.
    cfg : _Configuration
        Active configuration with its LU factors.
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
        self._kutta = solver.kutta
        self.wake_len = np.diff(wake_s, axis=1)
        n = len(solver.centroids)
        self._n = n
        ground = cfg.ground
        direction = None if cfg.wake_dir is None else np.asarray(cfg.wake_dir, dtype=float)
        self._direction = direction
        self._ground = ground
        sheet = _wake_sources(cfg.wake, wake_s, direction)
        self._points = sheet.mean(axis=1)
        sources = np.concatenate([solver.body_verts, sheet])
        self._sources = sources

        # The viscous wake carries sources. Only the lifting wake enters A.
        # Positive transpiration adds to sigma, so A dmu = -B dsigma.
        # In ground effect the source images have the same strengths and
        # the reflected panels, as in the steady panel assembly.
        parity = "sym" if solver.mesh.half else "full"
        if solver.backend == "gpu":
            # The source matrix and all of its columns stay on the device.
            from ventorum.gpu.viscous_panel import source_response

            self._mu = source_response(solver, cfg, parity, sources)
        else:
            b = solver._matrices(solver.centroids, sources)[0]
            if solver.mesh.half:
                b += solver._matrices(solver.centroids, mirror_panels_y(sources))[0]
            if ground is not None:
                normal, offset = ground
                b += solver._matrices(solver.centroids, reflect_panels_plane(sources, normal, offset))[0]
                if solver.mesh.half:
                    b += solver._matrices(
                        solver.centroids, reflect_panels_plane(mirror_panels_y(sources), normal, offset),
                    )[0]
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
        direct, induced = _axial_velocity(solver, self._points, sources, cfg.wake, ground, direction)
        self._wake_units = direct[:, :n] @ solver._unit_sigma + induced @ cfg.unit_mu
        self.response[n:] = direct + induced @ self._mu
        if self._kutta == "pressure":
            self._source_map, self._body_full, self._vortex = _split_maps(
                solver, self._points, sources, cfg.wake, ground, direction,
            )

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
        onset = solver._condition_velocity(condition, self._points)
        wake_onset = onset[:, 0] if self._direction is None else onset @ self._direction
        wake = wake_onset + self._wake_units @ coeffs
        return np.concatenate([body, wake])

    def _kutta_data(self, condition):
        """Return the pressure Kutta arrays of one condition (cached per configuration)."""
        solver, cfg = self._solver, self._cfg
        coeffs = solver._condition_coeffs(condition)
        if solver.mesh.half and np.any(coeffs[list(_ASYM_COLS)] != 0.0):
            # Defensive check: the public path builds a full mesh for an
            # asymmetric flow (see is_symmetric_condition), so it normally
            # does not trigger. Keep it for a direct half-mesh solver.
            raise InputError(
                "V2 with the pressure Kutta condition does not support an asymmetric flow on a half mesh. "
                "Set use_symmetry=False."
            )
        case = "sym"
        cached = cfg.pressure_wake.get(case)
        if cached is None:
            cached = solver._pressure_sensitivity(cfg, coeffs)
            # The surface gradients below belong to this array.
            cached[1].flags.writeable = False
            cfg.pressure_wake[case] = cached
        z_solve, z_full, up, lo, expand = cached
        kept = cfg.pressure_grad.get(case)
        if kept is None or kept[0] is not z_full:
            g_z = surface_gradient(solver._grad_op, z_full)
            g_z.flags.writeable = False
            cfg.pressure_grad[case] = (z_full, g_z)
        return coeffs, z_solve, z_full, up, lo, expand, cfg.pressure_grad[case][1]

    def _full_mu(self, mu_solve):
        """Expand solve-mesh doublets to the full mesh [m^2/s]."""
        return np.concatenate([mu_solve, mu_solve]) if self._solver.mesh.half else mu_solve

    def pressure_field(self, condition, source):
        """Close the pressure Kutta on one source vector and return its strip field.

        Parameters
        ----------
        condition : FlightCondition
            Flight condition (speed [m/s], angles [rad], optional rates).
        source : numpy.ndarray
            Transpiration source vector in the solve order, scaled by the
            free-stream speed as in the strip iteration.

        Returns
        -------
        _KuttaField or None
            None when the pressure Kutta refuses the condition (no common
            edge or no closed solution).
        """
        solver, cfg = self._solver, self._cfg
        n = self._n
        v_inf = float(condition.V_inf)
        rates = has_rates(condition)
        coeffs, _, z_full, up, lo, expand, g_z = self._kutta_data(condition)
        mu_solve0 = cfg.unit_mu @ coeffs + self._mu @ (source * v_inf)
        mu_full0 = self._full_mu(mu_solve0)
        normals = solver._full_geom.normal
        v_onset_full = solver._condition_velocity(condition, solver._full_geom.centroid)
        pairs = None
        if len(up):
            velocity, _ = _surface_cp(
                solver._grad_op, mu_full0, v_onset_full, normals, v_inf, rates,
            )
            pairs = _edge_gradient(
                solver._full_mesh, solver._full_geom, cfg.full_wake, expand(np.arange(len(up))),
                velocity, v_onset_full, rates,
            )
            if pairs is None:
                return None
        edge = pairs if isinstance(pairs, _EdgeGradient) else None
        kres = solve_pressure_kutta(
            mu_full0, z_full, solver._grad_op, up, lo, normals, v_onset_full, v_inf,
            rates=rates, edge=edge, g_z=g_z,
        )
        if not kres.converged:
            return None

        grad = surface_gradient(solver._grad_op, kres.mu_full)
        if edge is not None:
            edge.apply(grad, kres.delta)
        velocity_full, _ = compute_surface_velocity_and_cp(v_onset_full, normals, grad, v_inf, rates)
        wall = np.sum(velocity_full[:n] * self._tangent, axis=1)
        onset = solver._condition_velocity(condition, self._points)
        wake_onset = onset[:, 0] if self._direction is None else onset @ self._direction
        transpiration = source * v_inf
        transpiration = transpiration.copy()
        transpiration[:n] += solver._unit_sigma @ coeffs
        wake = self._source_map @ transpiration + self._body_full @ kres.mu_full
        up_full, lo_full = cfg.full_wake.wake_up, cfg.full_wake.wake_lo
        if len(up_full):
            gamma = (kres.mu_full[up_full] - kres.mu_full[lo_full]) + _expand_delta(kres.delta, solver)
        else:
            gamma = np.zeros(0)
        if solver.mesh.half:
            # A symmetric wake: the mirror strips carry the same strengths.
            wake += (self._vortex[0] + self._vortex[1]) @ gamma[:len(gamma) // 2]
        else:
            wake += self._vortex[0] @ gamma
        # The strip iteration works with speeds scaled by the free stream.
        return _KuttaField(np.concatenate([wall, wake_onset + wake]) / v_inf, kres, edge, pairs)

    def result(self, condition, source, kutta=None) -> PanelResult:
        """Evaluate pressure and Trefftz loads for transpiration [m/s].

        With the pressure Kutta condition *kutta* is the field of the same
        source (from :meth:`pressure_field`). None solves it here.
        """
        solver, cfg = self._solver, self._cfg
        coeffs = solver._condition_coeffs(condition)
        n = len(solver.centroids)
        if self._kutta == "pressure":
            if kutta is None:
                kutta = self.pressure_field(condition, source / float(condition.V_inf))
                if kutta is None:
                    raise InputError("The pressure Kutta condition did not close on this mesh.")
            kres = kutta.result
            mu_full = kres.mu_full
            mu = mu_full[:n] if solver.mesh.half else mu_full
            normals = solver._full_geom.normal
            v_onset_full = solver._condition_velocity(condition, solver._full_geom.centroid)
            grad = surface_gradient(solver._grad_op, mu_full)
            edge = kutta.edge
            if edge is not None:
                _, panel_cp = compute_surface_velocity_and_cp(
                    v_onset_full, normals, grad, condition.V_inf, has_rates(condition),
                )
                edge.apply(grad, kres.delta)
            velocity_full, cp_full = compute_surface_velocity_and_cp(
                v_onset_full, normals, grad, condition.V_inf, has_rates(condition),
            )
            loads = integrate_forces_and_moments(
                cp_full, solver._full_geom.area, normals, solver._moment_points, condition,
                solver.S_ref, solver.b_ref, solver.c_ref, solver.ref_point,
            )
            up, lo = cfg.full_wake.wake_up, cfg.full_wake.wake_lo
            if len(up):
                gamma_full = (mu_full[up] - mu_full[lo]) + _expand_delta(kres.delta, solver)
            else:
                gamma_full = np.zeros(0)
            cdi, cn, cy = solver._trefftz_pair(cfg, mu_full, condition, coeffs, wake_gamma=gamma_full)
            n_strips = len(cfg.wake.wake_up)
            diagnostics = {}
            if kutta.pairs is not None:
                from ventorum.panel3d.solver import _pressure_diagnostics

                diagnostics = _pressure_diagnostics(
                    kutta.pairs, cp_full if edge is None else panel_cp, velocity_full,
                )
            return PanelResult(
                **loads, CDi_trefftz=cdi, Cn_trefftz=cn, CY_farfield=cy, condition=condition,
                mu=mu, sigma=solver._unit_sigma @ coeffs + source[:n], cp=cp_full[:n],
                velocity=velocity_full[:n], mu_w=gamma_full[:n_strips],
                kutta="pressure", kutta_iters=int(kres.n_iters), kutta_residual=float(kres.residual),
                kutta_converged=bool(kres.converged), kutta_lstsq_steps=int(kres.lstsq_steps),
                **diagnostics,
            )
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
        return PanelResult(
            **loads, CDi_trefftz=cdi, Cn_trefftz=cn, CY_farfield=cy, condition=condition,
            mu=mu, sigma=solver._unit_sigma @ coeffs + source[:n], cp=cp[:n], velocity=velocity[:n],
            mu_w=mu[up] - mu[lo], kutta_residual=float(np.max(np.abs(cp[up] - cp[lo]))),
        )


def _expand_delta(delta, solver):
    """Return the wake corrections of all strips of the full wake [m^2/s]."""
    if not solver.mesh.half:
        return np.asarray(delta, dtype=float)
    return np.concatenate([delta, delta])
