"""Private free-air time march for rigid, closed source-doublet meshes.

L. Morino and C. C. Kuo (1974) give the internal Dirichlet condition.
L. Morino, L. T. Chen and E. O. Suciu (1975) give the unsteady potential
formulation. See also L. Morino and M. Gennaretti (1992) for moving bodies,
J. Katz and B. Maskew (1988) and J. Katz and A. Plotkin (2001, chapter 13)
for time stepping, wake shedding and the unsteady Bernoulli equation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ventorum.aero.system import freestream_direction, lift_direction, side_direction
from ventorum.airfoil import airfoil
from ventorum.core.datatypes import Aircraft, FlightCondition, SolverSettings
from ventorum.core.errors import InputError, ValidityError
from ventorum.geometry.lattice import _sorted_sections, _surface_eta, resolve_spacing, surface_reference_line
from ventorum.panel3d.mesh import CONTROL_TRANSITION, _active_controls, _transition_edge_lists
from ventorum.panel3d.post import compute_surface_velocity_and_cp, surface_gradient
from ventorum.panel3d.solver import PanelSolver
from ventorum.solvers.panel3d import _build_geometry
from ventorum.unsteady.timedomain import (
    _StepLoads,
    _angular_velocity_321,
    _rotation_matrix_321,
    _validate_initial_wake_args,
)

_DEFAULT_N_CHORD = 20
_SHED_FRACTION = 0.25  # Katz and Plotkin (2001, chapter 13).
_WAKE_BLOCK_BYTES = 64 * 2**20


def _strip_dimensions(surf, meta, spacing):
    """Return the mesh strip areas [m^2] and widths [m] from root to tip."""
    controls = _active_controls(surf)
    if not controls:
        return meta["area"], meta["width"]
    # The steady load report uses the requested stations. The wake also
    # has strips at the ends of the control transitions.
    rule = resolve_spacing(surf.spacing if surf.spacing is not None else spacing, surf, "vlm")
    base, _ = _surface_eta(surf, len(meta["area"]), rule)
    sections = _sorted_sections(surf)
    fr = [s.y_frac for s in sections]
    chords = [s.chord for s in sections]
    edges, _, _ = _transition_edge_lists(
        surf, base, controls, lambda eta: float(np.interp(eta, fr, chords)), CONTROL_TRANSITION,
    )
    # The two stations of a side closure do not enclose a wake strip.
    edges = np.unique(edges)
    _, y, z = surface_reference_line(surf, edges)
    width = np.hypot(np.diff(y), np.diff(z))
    chord = np.interp(edges, fr, chords)
    return 0.5 * (chord[:-1] + chord[1:]) * width, width


@dataclass(slots=True)
class _PanelLoads(_StepLoads):
    """Mean-frame loads and body-frame surface fields for one step.

    Attributes
    ----------
    mu, mu_w : numpy.ndarray
        Body doublets and current upper minus lower trailing-edge jumps [m^2/s].
    sigma : numpy.ndarray
        Body sources [m/s].
    velocity : numpy.ndarray
        Surface velocity relative to the body [m/s].
    mu_dot : numpy.ndarray
        Time derivative of the doublets at fixed body points [m^2/s^2].
    cp : numpy.ndarray
        Unsteady pressure coefficient [-].
    """

    mu: np.ndarray
    mu_w: np.ndarray
    sigma: np.ndarray
    velocity: np.ndarray
    mu_dot: np.ndarray
    cp: np.ndarray


class _PanelStepper:
    """March a full mesh in free air with one body LU and a prescribed wake.

    Parameters
    ----------
    solver : PanelSolver
        Full mesh, Morino Kutta and CPU kernels. The wake length [m] sets
        the extent of the single starting row for a steady start.
    condition : FlightCondition
        Mean speed [m/s], density [kg/m^3], alpha and beta [rad].
        Use mach=None or mach=0 for incompressible flow.
    dt : float
        Positive uniform time step [s].
    strip_area : numpy.ndarray, optional
        Planform areas [m^2] in mesh strip order. Omit for a body without a wake.
    initial_wake : str
        "impulsive" starts with no wake. "steady" starts with one long row
        at the mean flight condition before any motion or gust.
    wake_alignment : str
        Convect along the mean "freestream" or the mean "body" x axis.
        Use "body" to keep the steady sheet fixed at nonzero incidence.
    uniform_gust : callable, optional
        Uniform air velocity in mean geometry axes [m/s] at time t [s].
        Treat it as opposite rigid translation.
    """

    def __init__(
        self,
        solver: PanelSolver,
        condition: FlightCondition,
        *,
        dt: float,
        strip_area: np.ndarray | None = None,
        initial_wake: str = "impulsive",
        wake_alignment: str = "freestream",
        uniform_gust: Callable[[float], np.ndarray] | None = None,
    ) -> None:
        if solver.mesh.half or solver.backend == "gpu" or solver.kutta != "morino" or solver.n_wake != 1:
            raise InputError("Use a full CPU mesh with Morino Kutta and one starting panel per strip.")
        if condition.h is not None or condition.p or condition.q or condition.r:
            raise InputError("Use free air and supply the body motion to advance().")
        if condition.mach is not None and float(condition.mach) > 0.0:
            raise ValidityError(
                "The 3D panel method does not support compressibility (mach > 0): it has no "
                "Prandtl-Glauert correction. Use solver='vlm' for a compressible case, or mach=None."
            )
        for name, value in (("dt", dt), ("V_inf", condition.V_inf), ("rho", condition.rho),
                            ("S_ref", solver.S_ref), ("b_ref", solver.b_ref), ("c_ref", solver.c_ref)):
            if not np.isfinite(value) or value <= 0:
                raise InputError(f"{name} must be positive and finite.")
        _validate_initial_wake_args(initial_wake, None)
        if wake_alignment not in ("freestream", "body"):
            raise InputError("Use 'freestream' or 'body' for wake_alignment.")

        self.solver = solver
        self.dt = float(dt)
        self.step = 0
        self.initial_wake = initial_wake
        self.speed = float(condition.V_inf)
        self.q_inf = 0.5 * condition.rho * self.speed**2
        self.wind = np.array([
            freestream_direction(condition.alpha, condition.beta),
            side_direction(condition.alpha, condition.beta),
            lift_direction(condition.alpha),
        ])
        self._stream = self.speed * self.wind[0]
        self._convection = self._stream if wake_alignment == "freestream" else np.array([self.speed, 0., 0.])
        self._uniform_gust = uniform_gust
        self._shift = np.zeros(3)
        self._prev_gust = np.zeros(3)
        self._prev_mu = self._prev2_mu = None

        wake = solver.wake
        self._te = solver.mesh.nodes[wake.wake_edges[:, 2:]]
        # Keep the orientation of the steady wake, also on mirrored surfaces.
        self._reverse = np.all(wake.panels[:, 1] == self._te[:, 1], axis=1)
        self._previous_edge = None
        self._previous_shed = None
        self._rows: list[np.ndarray] = []
        self._strengths: list[np.ndarray] = []
        self._steady = initial_wake == "steady"
        self._fixed = initial_wake == "impulsive"
        self._age_blocks: list[np.ndarray] = []
        self._block_rows = max(1, _WAKE_BLOCK_BYTES // (8 * len(solver.centroids) * max(1, len(self._te))))
        if self._steady:
            solver._check_wake_crossing(wake)
        self.strip_area = np.asarray([] if strip_area is None else strip_area, dtype=float)
        if self.strip_area.shape != wake.wake_up.shape or np.any(self.strip_area <= 0) or not np.all(np.isfinite(self.strip_area)):
            raise InputError("Supply one positive finite area [m^2] per strip.")
        if self.strip_area.size and solver.mesh.strip is None:
            raise InputError("Strip loads need panel strip indices.")

        # Assemble B sigma for all six unit onsets without retaining B.
        body, sources = solver._pair_system(solver.body_verts, None, 1.0, range(6))
        self._unit_rhs = -sources
        self._lu = solver._factorize(np.asfortranarray(body))

    @classmethod
    def from_aircraft(
        cls, aircraft: Aircraft, condition: FlightCondition, settings: SolverSettings,
        *, backend: str, dt: float | None = None, **kwargs,
    ) -> _PanelStepper:
        """Build the full steady geometry and use the mean panel length for dt.

        Parameters
        ----------
        aircraft : Aircraft
            Aircraft with reference area [m^2], lengths and pivot [m].
        condition : FlightCondition
            Mean free-air condition.
        settings : SolverSettings
            Chord count, spacing and panel settings.
        backend : str
            CPU kernel backend, "numpy" or "numba".
        dt : float, optional
            Time step [s]. The default is the strip-width-weighted mean
            chord [m] divided by the chord count and mean speed [m/s].
        **kwargs
            Other arguments of the stepper.

        Returns
        -------
        _PanelStepper
            Stepper at the start of the march.
        """
        if backend not in ("numpy", "numba") or settings.panel_kutta != "morino":
            raise InputError("The free-air panel march needs CPU kernels and Morino Kutta.")
        nc = _DEFAULT_N_CHORD if settings.n_chord is None else settings.n_chord
        coords = [[airfoil(sec.shape if sec.shape is not None else "0012").coords
                   for sec in surf.sections] for surf in aircraft.surfaces]
        geometry = _build_geometry(
            aircraft, settings, coords, nc, settings.panel_chord_spacing,
            use_half=False, scale_root_thickness=settings.panel_scale_root_thickness,
        )
        # Mesh strips run left tip to right tip for a symmetric surface.
        areas = []
        total_width = 0.0
        for surf, meta in zip(aircraft.surfaces, geometry.geom_meta):
            area, width = _strip_dimensions(surf, meta, settings.spacing)
            if meta["is_symmetric"]:
                areas.append(area[::-1])
            areas.append(area)
            total_width += (2 if meta["is_symmetric"] else 1) * np.sum(width)
        strip_area = np.concatenate(areas)
        if dt is None:
            if not condition.V_inf > 0:
                raise InputError("V_inf must be positive [m/s].")
            dt = np.sum(strip_area) / (total_width * nc * condition.V_inf)
        solver = PanelSolver(
            geometry.mesh, backend=backend, S_ref=aircraft.S_ref, b_ref=aircraft.b_ref,
            c_ref=aircraft.c_ref, ref_point=aircraft.ref_point, wake_length=settings.panel_wake_length,
        )
        kwargs.setdefault("wake_alignment", settings.wake_alignment)
        return cls(solver, condition, dt=dt, strip_area=strip_area, **kwargs)

    def _solve(self, rhs, first):
        """Apply the Woodbury identity for the current Morino row [m^2/s]."""
        solver = self.solver
        if first is None:
            return solver._lu_solve(self._lu, rhs)
        # If E takes the upper minus lower jump, solve (C + D E) mu = rhs.
        # Use the same LU of C for both y = C^-1 rhs and Z = C^-1 D.
        d = solver._doublet(solver.centroids, first)
        solution = solver._lu_solve(self._lu, np.column_stack((rhs, d)))
        y, z = solution[:, 0], solution[:, 1:]
        up, lo = solver.wake.wake_up, solver.wake.wake_lo
        jump = np.linalg.solve(np.eye(len(up)) + (z[up] - z[lo]), y[up] - y[lo])
        return y - z @ jump

    def _old_wake_rhs(self, rhs, origin, rot):
        """Subtract the potential of the shed rows [m^2/s] in bounded blocks."""
        solver = self.solver
        # Store rows in coordinates that convect with the air. Transform
        # only the current block to body coordinates for the kernels.
        size = self._block_rows
        if self._fixed and len(self._rows) <= size:
            # A stationary wing sees the same row at the same age. Only
            # the oldest row reaches a new age at this step.
            if self._rows:
                oldest = self._rows[0] - origin + solver.ref_point
                self._age_blocks.append(solver._doublet(solver.centroids, oldest))
                for block, strength in zip(self._age_blocks, reversed(self._strengths)):
                    rhs -= block @ strength
            return
        self._age_blocks.clear()
        for i in range(0, len(self._rows), size):
            panels = np.concatenate(self._rows[i:i + size])
            body = (panels - origin) @ rot + solver.ref_point
            rhs -= solver._doublet(solver.centroids, body) @ np.concatenate(self._strengths[i:i + size])

    def _wake_row(self, edge, back):
        """Join two lines [m] with the panel orientation of the steady wake."""
        row = np.stack((edge[:, 0], back[:, 0], back[:, 1], edge[:, 1]), axis=1)
        row[self._reverse] = row[self._reverse][:, [0, 3, 2, 1]]
        return row

    def _attached_row(self, rhs, origin, rot, starting_sheet):
        """Apply the shed wake to the RHS [m^2/s] and return the attached panels [m]."""
        solver = self.solver
        if not len(self._te):
            return None
        edge = (self._te - solver.ref_point) @ rot.T + origin
        previous = self._previous_edge
        self._previous_edge = edge
        if starting_sheet:
            # Solve the full starting sheet. Store only the part aft of
            # the first shed line so the sheet stays continuous at release.
            length = min(_SHED_FRACTION * self.speed * self.dt, solver.wake_length)
            self._previous_shed = edge + length * rot[:, 0]
            self._rows.clear()
            self._strengths.clear()
            if length < solver.wake_length:
                far = edge + solver.wake_length * rot[:, 0]
                self._rows.append(self._wake_row(self._previous_shed, far))
            return solver.wake.panels
        if previous is None:
            return None

        # In convecting coordinates the old edge has already moved with
        # the air. Trace one quarter of the local step along this path.
        shed = edge + _SHED_FRACTION * (previous - edge)
        if self._previous_shed is not None:
            self._rows.append(self._wake_row(shed, self._previous_shed))
            wake = solver.wake
            self._strengths.append(self._prev_mu[wake.wake_up] - self._prev_mu[wake.wake_lo])
            self._old_wake_rhs(rhs, origin, rot)
        self._previous_shed = shed
        return (self._wake_row(edge, shed) - origin) @ rot + solver.ref_point

    def _gust(self, time):
        """Return the uniform gust [m/s] at time [s]."""
        gust = np.asarray(self._uniform_gust(time), dtype=float)
        if gust.shape != (3,) or not np.all(np.isfinite(gust)):
            raise InputError("The uniform gust must give a finite velocity vector [m/s].")
        return gust

    def _start_steady(self, gust):
        """Solve one mean sample before a disturbance at time zero."""
        # Use the same Simpson step as after a hold. The gust is zero
        # before time zero. Store the old sheet in convecting coordinates.
        origin = self.dt * (self._convection + gust / 6)
        rhs = self._unit_rhs @ np.r_[self._stream, np.zeros(3)]
        sheet = self._attached_row(rhs, origin, np.eye(3), starting_sheet=True)
        self._prev_mu = self._solve(rhs, sheet)
        if self._rows:
            wake = self.solver.wake
            self._strengths.append(self._prev_mu[wake.wake_up] - self._prev_mu[wake.wake_lo])

    def advance(
        self, *, x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0,
        x_dot=0.0, y_dot=0.0, z_dot=0.0, roll_dot=0.0, pitch_dot=0.0, yaw_dot=0.0,
    ) -> _PanelLoads:
        """Solve at the next sample, starting at time zero.

        Parameters
        ----------
        x, y, z : float
            Pivot translation along the mean wind axes [m].
        roll, pitch, yaw : float
            Intrinsic 3-2-1 angles [rad], with the signs of Cl, Cm and Cn.
        x_dot, y_dot, z_dot : float
            Pivot velocity along the mean wind axes [m/s].
        roll_dot, pitch_dot, yaw_dot : float
            Euler angle rates [rad/s].

        Returns
        -------
        _PanelLoads
            Surface fields, strip lift and integrated loads.
        """
        solver = self.solver
        rot = _rotation_matrix_321(roll, pitch, yaw)
        omega = _angular_velocity_321(pitch, yaw, roll_dot, pitch_dot, yaw_dot)
        offset = np.array([x, y, z]) @ self.wind
        velocity = np.array([x_dot, y_dot, z_dot]) @ self.wind
        gust = mid = np.zeros(3)
        shift = self.step * self.dt * self._convection
        if self._uniform_gust is not None:
            gust = self._gust(self.step * self.dt)
            if self.step:
                # For a spatially uniform gust, RK4 reduces to Simpson's rule.
                mid = self._gust((self.step - 0.5) * self.dt)
                shift = self._shift + self.dt * (self._convection + (self._prev_gust + 4 * mid + gust) / 6)
        weights = np.concatenate((
            (self._stream + gust - velocity) @ rot, (omega @ rot) * [-1, 1, -1],
        ))
        rhs = self._unit_rhs @ weights

        origin = offset - shift
        at_rest = (not np.any(gust) and not np.any(mid)
                   and not any((x, y, z, roll, pitch, yaw, x_dot, y_dot, z_dot, roll_dot, pitch_dot, yaw_dot)))
        self._fixed = self._fixed and at_rest
        if self._steady and self.step == 0 and not at_rest:
            self._start_steady(gust)
        # Keep the finite, flat steady wake compressed up to the first
        # disturbance. Release it as a single material row at that point.
        steady = self._steady and at_rest and not np.any(self._convection[1:])
        starting_sheet = steady or (self._steady and self._prev_mu is None)
        first = self._attached_row(rhs, origin, rot, starting_sheet)
        mu = self._solve(rhs, first)
        jump = mu[solver.wake.wake_up] - mu[solver.wake.wake_lo]
        if self._prev_mu is None:
            mu_dot = np.zeros_like(mu)
        elif self._prev2_mu is None:
            mu_dot = (mu - self._prev_mu) / self.dt
        else:
            mu_dot = (3 * mu - 4 * self._prev_mu + self._prev2_mu) / (2 * self.dt)
        onset = np.einsum("i,ijk->jk", weights, solver._v_unit)
        surface, cp = compute_surface_velocity_and_cp(
            onset, solver.normals, surface_gradient(solver._grad_op, mu), self.speed, rates=True,
        )
        cp += (2 / self.speed**2) * mu_dot
        loads = self._loads(rot, gust, cp, surface, solver._unit_sigma @ weights, mu, mu_dot, jump)
        if starting_sheet and self._rows:
            self._strengths.append(jump.copy())
        self._steady = steady
        self._prev2_mu, self._prev_mu = self._prev_mu, mu.copy()
        self._shift, self._prev_gust = shift, gust.copy()
        self.step += 1
        return loads

    def _loads(self, rot, gust, cp, surface, sigma, mu, mu_dot, jump):
        """Rotate the net force [N] and moment [N m] to mean geometry axes."""
        solver = self.solver
        forces = (-self.q_inf * cp * solver.areas)[:, None] * solver.normals
        force = rot @ forces.sum(axis=0)
        moment = rot @ np.cross(solver._moment_points - solver.ref_point, forces).sum(axis=0)
        scale = self.q_inf * solver.S_ref
        cd, cy, cl = self.wind @ force / scale
        strip_cl = np.empty(0)
        if self.strip_area.size:
            strips = solver.mesh.strip
            keep = strips >= 0
            lift = forces[keep] @ (self.wind[2] @ rot)
            strip_cl = np.bincount(strips[keep], weights=lift) / (self.q_inf * self.strip_area)
        return _PanelLoads(
            CL=float(cl), CD=float(cd), CY=float(cy),
            Cl=float(-moment[0] / (scale * solver.b_ref)),
            Cm=float(moment[1] / (scale * solver.c_ref)),
            Cn=float(-moment[2] / (scale * solver.b_ref)),
            F_tot=force, M_tot=moment, strip_cl=strip_cl, gust_ref=gust,
            mu=mu, mu_w=jump, mu_dot=mu_dot, sigma=sigma, velocity=surface, cp=cp,
        )
