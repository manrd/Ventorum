"""Experimental steady wake relaxation for the inviscid 3D panel solver.

B. Maskew, Program VSAERO Theory Document, NASA CR-4023 (1987), section
3.5, aligns wake edges with the local velocity and updates the potential
system. J. Katz and A. Plotkin, Low-Speed Aerodynamics (2001), give the
equivalent vortex ring of a doublet panel in section 10.4.3 and the ring
sum in section 10.4.6. The midpoint and the finite part on a wake edge
are numerical choices here. Only the coincident segment is excluded.

Each solve uses the jump of L. Morino and C. C. Kuo (1974), or the
pressure iteration of S. A. Kinnas and C. Y. Hsin (1992) with the edge
potential of N. Bose (1994), as in the rigid solver.
"""

from __future__ import annotations

import re
import warnings
from copy import deepcopy
from dataclasses import dataclass, field, replace

import numpy as np

from ventorum.aero.system import freestream_direction, rotation_vector
from ventorum.core.errors import GroundStrikeError, ValidityError
from ventorum.panel3d.images import check_ground_clearance, mirror_panels_y, reflect_panels_plane
from ventorum.panel3d.kernels import doublet_velocity, source_velocity
from ventorum.panel3d.mesh import _refuse_jump_lines
from ventorum.panel3d.solver import PanelResult, PanelSolver, _Configuration
from ventorum.panel3d.wake import PanelWake, _wake_body_contact, _wake_triangles
from ventorum.utils.validation import check_flight_condition_values


@dataclass(slots=True)
class RelaxedWakeResult:
    """Last solution of the coupled wake and body equations.

    Attributes
    ----------
    result : PanelResult
        Loads and distributions on the requested mesh.
    wake : PanelWake
        Full sheet [m] for plotting only. The left and right endpoints
        follow the order at release, even if their exit y order changes.
        Do not pass this sheet to the rigid Trefftz calculation.
    exit_trace : PanelWake
        Signed exit endpoints [m] and control fractions [-] for the
        Trefftz calculation. The trace has no faces. Use the full strip
        strengths [m^2/s] and the initial wake direction [-].
    iterations : int
        Number of accepted geometry updates [-].
    residual : float
        Larger of the slope defect and path error in reference chords [-].
        Infinite if the local velocity cannot define a downstream path.
    converged : bool
        True if both the wake and the selected Kutta condition closed.
    notes : list of str
        Notes of the solve. A solve that fell back to the CPU after a GPU
        memory problem (:meth:`PanelSolver.solve_relaxed`) has the note of
        :func:`ventorum.gpu.memory.device_memory_note` with the device
        reason. Empty for the other solves.
    """

    result: PanelResult
    wake: PanelWake
    exit_trace: PanelWake
    iterations: int
    residual: float
    converged: bool
    notes: list[str] = field(default_factory=list)


def _sheet(solver, lines, edges, reverse):
    """Return the solved and full wake sheets [m] with fixed strip orientation."""
    a, b = lines[edges.T]
    panels = np.stack((a[:, :-1], a[:, 1:], b[:, 1:], b[:, :-1]), axis=2)
    panels[reverse] = panels[reverse][:, :, [0, 3, 2, 1]]
    panels = panels.reshape(-1, 4, 3)

    def sheet(base, faces, ends_a, ends_b):
        # Keep the span fractions of build_wake, also on a vertical strip.
        left = (ends_a[:, 0, 1] < ends_b[:, 0, 1])[:, None]
        return replace(
            base, panels=faces, p_left=np.where(left, ends_a[:, -1], ends_b[:, -1]),
            p_right=np.where(left, ends_b[:, -1], ends_a[:, -1]),
        )

    wake = sheet(solver.wake, panels, a, b)
    if not solver.mesh.half:
        return wake, wake
    faces = np.concatenate((panels, mirror_panels_y(panels)))
    full = sheet(
        solver._full_wake, faces,
        np.concatenate((a, a * [1, -1, 1])), np.concatenate((b, b * [1, -1, 1])),
    )
    return wake, full


def _exit_trace(wake, nodes, n_wake):
    """Orient the exit [m] by connectivity, even after a turn past vertical.

    The rigid algorithm infers signs from the first panel normal and the
    trace tangent. That test can reverse a rolled tip. Give it only the
    two signed endpoints of each strip and its span fraction.
    """
    a, b = nodes[wake.wake_edges[:, 2:]].transpose(1, 0, 2)
    reversed_panel = np.all(wake.panels[::n_wake, 1] == b, axis=1)
    flip = (a[:, 1] < b[:, 1]) == reversed_panel
    frac = wake.cp_frac
    return replace(
        wake, panels=np.empty((0, 4, 3)), strip_panel_indices=[[] for _ in flip],
        p_left=np.where(flip[:, None], wake.p_right, wake.p_left),
        p_right=np.where(flip[:, None], wake.p_left, wake.p_right),
        cp_frac=None if frac is None else np.where(flip, 1.0 - frac, frac),
    )


def _solve_sheet(solver, condition, direction, ground, wake, full):
    """Check the geometry [m] and solve both the body and the Kutta equations."""
    triangles = _wake_triangles(wake)
    a, b, c = triangles.panels[:, :3].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    scale = np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - a, axis=1)
    if not np.all(np.isfinite(area)) or np.any(area <= 32 * np.finfo(float).eps * scale):
        raise ValidityError("The wake has a degenerate triangle.")
    if ground is not None:
        check_ground_clearance(full.panels, *ground)
    body = solver._full_mesh.nodes[solver._standardized_full_panels]
    node_b = solver._full_mesh.nodes[full.wake_edges[:, 3]]
    if _wake_body_contact(body, full.panels, solver.n_wake, node_b):
        raise ValidityError("The wake touches or crosses a body panel.")
    # A fresh system for each shape. Neither the key nor its attitude pair
    # (None, None) can match an entry in the rigid configuration caches.
    cfg = _Configuration(
        key=("relaxed", None, None, None), wake_dir=direction, ground=ground,
        wake=triangles, full_wake=_exit_trace(full, solver._full_mesh.nodes, solver.n_wake),
        wake_panels_m=mirror_panels_y(triangles.panels) if solver.mesh.half else None,
    )
    try:
        solver._ensure_direct(cfg, ["sym" if solver.mesh.half else "full"])
    except RuntimeError as exc:
        # The SciPy path checks the LU diagonal. PyTorch on CPU and
        # CUDA reports the diagonal index in its factorization error.
        pivot = "The panel system is singular. The LU factorization has a zero pivot."
        if solver.backend == "gpu" or solver.cpu_lu == "torch":
            zero = re.match(r"torch\.linalg\.lu_factor: U\[(\d+),\s*\1\] is zero\b", str(exc))
        else:
            zero = str(exc) == pivot
        if not zero:
            raise
        raise ValidityError(pivot) from exc
    if solver.kutta == "pressure":
        result = solver._evaluate_pressure_result(cfg, condition)
        if result.kutta_error:
            raise ValidityError(result.kutta_error)
    else:
        result = solver._evaluate_result(cfg, condition)
    return result, cfg.full_wake


def _velocity(solver, points, result, wake, ground):
    """Return local velocity [m/s] at wake edge midpoints [m], including images."""
    source, doublet = source_velocity, doublet_velocity
    if solver.backend == "numba":
        from ventorum.panel3d.kernels_numba import doublet_velocity_numba, source_velocity_numba

        source, doublet = source_velocity_numba, doublet_velocity_numba
    elif solver.backend == "tenuon":
        from ventorum.panel3d.kernels_tenuon import doublet_velocity_tenuon, source_velocity_tenuon

        source, doublet = source_velocity_tenuon, doublet_velocity_tenuon
    body = solver._full_mesh.nodes[solver._standardized_full_panels]
    triangles = _wake_triangles(wake).panels
    copies = 2 if solver.mesh.half else 1
    sigma = np.tile(result.sigma, copies)
    mu = np.tile(result.mu, copies)
    strengths = np.repeat(np.tile(result.mu_w, copies), 2 * solver.n_wake)
    velocity = solver._condition_velocity(result.condition, points).copy()
    # Bound each pair array. A target on a segment gets its finite part.
    # Exact wake velocities cancel the internal edges of each strip.
    block = max(1, 131072 // max(len(body), len(triangles)))
    for image in (False, True) if ground is not None else (False,):
        if image:
            body = reflect_panels_plane(body, *ground)
            triangles = reflect_panels_plane(triangles, *ground)
        for start in range(0, len(points), block):
            p = points[start:start + block]
            v = velocity[start:start + block]
            v += np.einsum("ijk,j->ik", source(p, body, solver.far_ratio), sigma)
            v += np.einsum("ijk,j->ik", doublet(p, body, solver.far_ratio), mu)
            v += np.einsum("ijk,j->ik", doublet(p, triangles, np.inf), strengths)
    return velocity


def _update(solver, lines, result, full, ground, axis, step):
    """Integrate the local slopes from the fixed edge and return the path error [m]."""
    mid = 0.5 * (lines[:, 1:] + lines[:, :-1])
    v = _velocity(solver, mid.reshape(-1, 3), result, full, ground).reshape(mid.shape)
    axial = v @ axis
    if not np.all(np.isfinite(v)) or np.any(axial <= 0.0):
        raise ValidityError("The wake velocity is nonfinite or has no downstream component.")
    slope = v / axial[..., None]
    if solver.mesh.half:
        slope[lines[:, 0, 1] == 0.0, :, 1] = 0.0
    defect = slope - np.diff(lines, axis=1) / step
    delta = np.cumsum(step * defect, axis=1)
    residual = max(np.linalg.norm(defect, axis=2).max(), np.linalg.norm(delta, axis=2).max() / solver.c_ref)
    return delta, float(residual)


def solve_relaxed(solver: PanelSolver, condition, ground, tol, max_iter) -> RelaxedWakeResult:
    """Solve one wake with the controls of :meth:`PanelSolver.solve_relaxed`."""
    _refuse_jump_lines(solver.mesh, "The relaxed wake")
    check_flight_condition_values(condition)
    if condition.mach is not None and float(condition.mach) > 0.0:
        raise ValidityError("The 3D panel method does not support compressibility. Use mach=None or mach=0.")
    if not np.isfinite(solver.c_ref) or solver.c_ref <= 0.0:
        raise ValueError("The reference chord c_ref [m] must be positive and finite.")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("The wake tolerance must be positive and finite.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("The wake iteration limit must be a positive integer.")
    plane = solver._ground_of(condition, ground)
    direction = None
    if plane is not None:
        normal, offset = plane
        if not np.isfinite(offset):
            raise ValidityError("The ground offset must be finite.")
        # Match the angle precision of the onset and the height-based plane.
        direction = freestream_direction(float(condition.alpha), float(condition.beta))
        # Images cancel only the perturbation. The onset must be tangent
        # at every point of the fixed plane, including the rotational term.
        if abs(direction @ normal) > 1e-12:
            raise ValidityError("The free stream must be tangent to the stationary ground plane.")
        omega = rotation_vector(condition)
        if np.linalg.norm(np.cross(omega, normal)) > 1e-12 * np.linalg.norm(omega):
            raise ValidityError("Rotation must be about the stationary ground plane normal.")
        check_ground_clearance(solver._full_mesh.nodes, *plane)
    note = "The relaxed wake is experimental. Check the mesh and wake resolution."
    if not len(solver.wake.wake_up):
        result = solver.solve(condition, ground)
        result.trust_note = f"{result.trust_note} {note}".strip()
        return RelaxedWakeResult(result, deepcopy(solver._full_wake), deepcopy(solver._full_wake), 0, 0.0, True)

    # Only a symmetric flow can have a mirrored wake. At sideslip or
    # with asymmetric rates, solve both sides even in free air.
    parities = solver._parities_needed([solver._condition_coeffs(condition)])
    if solver.mesh.half and ("asym" in parities or not solver._symmetric_config(direction, plane)):
        state = solve_relaxed(solver._full_mesh_solver(), condition, plane, tol, max_iter)
        return replace(state, result=solver._to_half(state.result))

    axis = np.array([1.0, 0.0, 0.0]) if direction is None else direction
    wake = solver.wake
    ends = solver.mesh.nodes[wake.wake_edges[:, 2:]]
    pin, indices = np.unique(ends.reshape(-1, 3), axis=0, return_inverse=True)
    edges = indices.reshape(-1, 2)
    span = ends[:, 1] - ends[:, 0]
    reverse = np.sum(np.cross(axis, span) * solver.normals[wake.wake_up], axis=1) < 0.0
    step = solver.wake_length / solver.n_wake
    stations = np.linspace(0.0, solver.wake_length, solver.n_wake + 1)
    lines = pin[:, None] + stations[:, None] * axis
    previous = None
    reason = ""
    for iteration in range(max_iter + 1):
        wake, full = _sheet(solver, lines, edges, reverse)
        try:
            result, trace = _solve_sheet(solver, condition, direction, plane, wake, full)
        except (GroundStrikeError, ValidityError, np.linalg.LinAlgError) as exc:
            if previous is None:
                raise
            reason = f"The wake update failed for {solver.kutta} Kutta. {exc}"
            break
        previous = RelaxedWakeResult(result, full, trace, iteration, np.inf, False)
        try:
            delta, previous.residual = _update(solver, lines, result, full, plane, axis, step)
        except ValidityError as exc:
            reason = str(exc)
            break
        if previous.residual <= tol:
            previous.converged = True
            break
        if iteration == max_iter:
            reason = "The wake reached the iteration limit."
            break
        lines[:, 1:] += 0.5 * delta

    if reason:
        note += f" {reason} Use the last solution for diagnostics only."
        warnings.warn(note, RuntimeWarning, stacklevel=3)
    previous.result.trust_note = f"{previous.result.trust_note} {note}".strip()
    # A plot may change the arrays or strip lists. Keep the cached rigid
    # connectivity private to the solver.
    previous.wake = deepcopy(previous.wake)
    previous.exit_trace = deepcopy(previous.exit_trace)
    return previous
