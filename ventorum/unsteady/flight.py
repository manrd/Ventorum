# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Public free-body flight interface for lattice and panel marches.

:func:`free_flight` couples the prescribed-wake lattice or panel
solver to the rigid-body
equations of motion (:mod:`ventorum.unsteady.freeflight`). The aircraft moves
freely in the degrees of freedom that the user selects, under the
aerodynamic loads, gravity, a point thrust force and moment, and control
deflections that can depend on time or on the state. The run is in free air
or in flat-ground effect, in incompressible flow (Mach <= 0.3).

Force coefficients ``(CL, CD, CY)`` are along the mean wind axes and moment
coefficients ``(Cl, Cm, Cn)`` are in the body axes of the mean state about the
instantaneous reference point, normalised by the nominal ``V_inf`` [m/s] and
``rho`` [kg/m^3] of the mean flight condition. The dimensional aerodynamic
loads at the centre of gravity are in the inertial mean-flight frame.

References
----------
* B. Etkin and L. D. Reid, "Dynamics of Flight: Stability and Control", 3rd
  ed., Wiley, 1996, chapter 4 (rigid-body equations of motion).
* B. L. Stevens and F. L. Lewis, "Aircraft Control and Simulation", 2nd ed.,
  Wiley, 2003, chapter 1 (rigid-body equations and Euler-angle kinematics).
* T. R. Kane and D. A. Levinson, "Dynamics: Theory and Applications",
  McGraw-Hill, 1985 (partial velocities and the generalised equations of
  motion).
* U. Kuttler and W. A. Wall, "Fixed-point fluid-structure interaction solvers
  with dynamic relaxation", Computational Mechanics 43, 2008, pp. 61-72
  (Aitken relaxation of the implicit coupling).
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge
  University Press, 2001, chapter 13 (time-domain vortex-ring lattice).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    LiftingSurface,
    SolverResult,
    SolverSettings,
    TrustScore,
)
from ventorum.core.errors import InputError
from ventorum.unsteady.derivatives import (
    MIN_TRUST_WAKE_CHORDS,
    _build_unsteady_trust,
    _check_unsteady_bodies,
    _json_float,
)
from ventorum.unsteady.freeflight import (
    FlightState,
    _solve_free_flight,
    _validate_inertia,
    _validate_mass_and_gravity,
    _validate_point3,
)
from ventorum.unsteady.response import (
    _STORE_OPTIONS,
    _add_viscous_notes,
    _default_dt_for_lattice,
    _device_execution_notes,
    _drag_ratio_fn,
    _history_section_inputs,
    _initial_wake_note,
    _mean_state_trust,
    _pack_1d,
    _pack_nd,
    _pack_panel_fields,
    _pack_trust,
    _prepare_setup,
    _reraise_with_case_index,
    _solve_steady_base,
    _steady_moment_coefficients,
    _uses_panels,
    _validate_batch_cases,
    _validate_n_jobs,
    _validate_n_steps,
    _validate_positive_float,
)
from ventorum.unsteady.timedomain import (
    _MOTION_AXES,
    _select_time_device,
    _validate_initial_wake_args,
    _validate_profile_drag,
)
from ventorum.utils.parallel import run_cases

if TYPE_CHECKING:
    from ventorum.unsteady.dynamic_stall import GomanKhrabrov, ShengGalbraithCoton

__all__ = [
    "FlightState",
    "FreeFlightResult",
    "free_flight",
    "free_flight_batch",
]

_FREE_FLIGHT_CASE_KEYS = frozenset({
    "dofs",
    "initial_state",
    "motion",
    "controls",
    "thrust",
    "thrust_point",
    "gust",
    "profile_drag",
    "initial_wake",
    "initial_wake_length",
})
_FREE_FLIGHT_SHARED_KEYS = frozenset({
    "geometry",
    "condition",
    "settings",
    "cases",
    "mass",
    "inertia",
    "cg",
    "t_end",
    "n_steps",
    "dt",
    "resolution",
    "polars",
    "dynamic_stall",
    "gravity",
    "store",
    "coupling_tol",
    "max_subiterations",
    "n_jobs",
})


@dataclass
class FreeFlightResult:
    """Result of :func:`free_flight`.

    The inertial frame is the mean-flight frame: it translates at the
    constant mean flight velocity, ``e_x`` is aft along the mean flight path,
    ``e_z`` is up (along the lift direction in free air, along the ground
    normal in ground effect) and ``e_y`` is right. Gravity acts along
    ``-e_z``. The pose is the displacement of ``ref_point`` and the 3-2-1
    Euler rotation about it (AVL signs: roll > 0 right wing down, pitch > 0
    nose up, yaw > 0 nose right).

    Attributes
    ----------
    time : numpy.ndarray
        Time instants [s], shape ``(n_steps + 1,)``.
    s : numpy.ndarray
        Distance travelled in semichords ``2 * V_inf * t / c_ref`` [-], shape
        ``(n_steps + 1,)``.
    x, y, z : numpy.ndarray
        Displacements of ``ref_point`` in the inertial frame [m], shape
        ``(n_steps + 1,)``.
    roll, pitch, yaw : numpy.ndarray
        3-2-1 Euler angles about ``ref_point`` [rad], shape ``(n_steps + 1,)``.
    x_dot, y_dot, z_dot : numpy.ndarray
        Rates of ``(x, y, z)`` [m/s], shape ``(n_steps + 1,)``.
    roll_dot, pitch_dot, yaw_dot : numpy.ndarray
        Euler-angle rates [rad/s], shape ``(n_steps + 1,)``.
    controls, controls_dot : dict[str, numpy.ndarray]
        Control deflection histories [rad] and their rates [rad/s], each of
        shape ``(n_steps + 1,)``.
    thrust_force : numpy.ndarray
        Thrust force in body axes [N], shape ``(n_steps + 1, 3)``.
    thrust_moment : numpy.ndarray
        Thrust moment about the centre of gravity in body axes, including
        ``(thrust_point - cg) x thrust_force`` [N m], shape
        ``(n_steps + 1, 3)``.
    gust_velocity : numpy.ndarray
        Gust velocity at the instantaneous reference point in geometry axes
        [m/s], shape ``(n_steps + 1, 3)``.
    CL, CD, CY : numpy.ndarray
        Force coefficients along the mean wind axes [-], shape
        ``(n_steps + 1,)``.
    Cl, Cm, Cn : numpy.ndarray
        Moment coefficients in the body axes of the mean state about
        ``ref_point`` [-], shape ``(n_steps + 1,)``.
    strip_cl : numpy.ndarray
        Section lift coefficient per strip [-], shape
        ``(n_steps + 1, n_strips)``.
    aero_force_cg, aero_moment_cg : numpy.ndarray
        Aerodynamic force [N] and moment about the centre of gravity [N m] in
        the inertial frame, shape ``(n_steps + 1, 3)``.
    kinetic_energy, potential_energy, energy : numpy.ndarray
        Kinetic energy, potential energy ``m g z_cg`` and their sum [J], shape
        ``(n_steps + 1,)``.
    aero_work, thrust_work, work : numpy.ndarray
        Cumulative work of the aerodynamic loads, of the thrust and of both on
        the free degrees of freedom [J], shape ``(n_steps + 1,)``.
    angular_momentum : numpy.ndarray
        Angular momentum about the centre of gravity in the inertial frame
        [kg m^2/s], shape ``(n_steps + 1, 3)``.
    initial_force_imbalance, initial_moment_imbalance : numpy.ndarray
        Net force [N] and net moment about the centre of gravity [N m] at
        ``t = 0`` in the inertial frame, shape ``(3,)`` (the impulsive-start
        load with ``initial_wake="impulsive"``, or the steady initial-wake
        load with ``initial_wake="steady"``).
    initial_force_imbalance_body, initial_moment_imbalance_body : numpy.ndarray
        The same net force [N] and moment [N m] in body axes, shape ``(3,)``.
        A constant thrust equal to minus these values cancels the load at
        ``t = 0``. With ``initial_wake="impulsive"`` this does not trim the
        steady state.
    steady_force_imbalance, steady_moment_imbalance : numpy.ndarray
        Net force ``F_aero + F_grav`` [N] and net moment about the centre of
        gravity [N m] of the steady load of the mean state, without thrust,
        in the inertial frame, shape ``(3,)``. For an impulsive start, the
        panel solver uses steady pressure loads with near-field drag.
        VLM uses the steady lattice load with induced drag ``CDi``.
        With ``profile_drag=True``, VLM also includes the profile drag and
        its moment about the centre of gravity. For a steady start, both
        solvers use the initial load of the march at the mean pose.
        The steady horseshoe and ring lattices can differ by a small
        amount of the order of the mesh error.
    steady_force_imbalance_body, steady_moment_imbalance_body : numpy.ndarray
        The same steady net force [N] and moment [N m] in body axes at the
        mean pose, shape ``(3,)``. A constant thrust equal to minus these
        values trims the mean state: after the starting transient the loads
        approach the steady load and the body stays near the mean state.
    subiterations : numpy.ndarray
        Coupling sub-iterations per step [-], shape ``(n_steps + 1,)``.
    residuals : numpy.ndarray
        Final relative state residual per step [-], shape ``(n_steps + 1,)``.
    dofs : tuple[str, ...]
        Free degrees of freedom.
    ground_contact : bool
        True when the run stopped because a wing, flap or vortex ring node reached the
        ground.
    ground_contact_step : int or None
        Step of the ground contact, or None.
    gamma_bound, gamma_wake, wake_corners : numpy.ndarray or None
        Bound ring circulations [m^2/s], wake ring circulations [m^2/s] and
        wake ring corners [m] at the last valid step when
        ``store="strengths"``, else None.
    store : str
        Storage mode: ``"loads"`` or ``"strengths"``.
    dt, dt_default, dx_w, dx_te_mean : float
        Time step [s], default convective time step [s], wake row length [m]
        and mean trailing-edge panel length [m].
    n_steps, n_panels, n_strips, n_chord : int
        Steps, bound rings or body panels, strips and chordwise panels [-].
    in_ground_effect : bool
        True when solved over a flat ground plane.
    h_m : float or None
        Height of ``ref_point`` above the ground in the mean state
        (``condition.h``) [m], or None. With ``initial_state`` ``z`` the height
        at ``t = 0`` is ``h_m + z(0)``.
    S_ref : float
        Reference area [m^2].
    b_ref : float
        Reference span [m].
    c_ref : float
        Reference chord [m].
    ref_point, cg : numpy.ndarray
        Reference point [m] and centre of gravity [m] in geometry axes, shape
        ``(3,)``.
    mass : float
        Mass [kg].
    inertia : numpy.ndarray
        Inertia tensor about the centre of gravity in geometry axes [kg m^2],
        shape ``(3, 3)``.
    gravity : float
        Gravitational acceleration [m/s^2].
    V_inf : float
        Nominal free-stream speed [m/s].
    rho : float
        Nominal air density [kg/m^3].
    base : SolverResult
        Steady result of the mean state with the selected solver.
        The lattice reference excludes the optional strip correction.
    trust : TrustScore or None
        Trust score of the mean state with the unsteady warnings added.
    peak_local_mach : float
        Peak onset Mach number [-] over the stored steps and surface
        control points. Includes gust and motion. Excludes induced velocity.
    peak_local_mach_time : float
        First time [s] of the peak local onset Mach number.
    trust_notes : list[str]
        Unsteady trust warnings of this run.
    notes : list[str]
        Solver, device, coupling, gust, ground-contact and trust notes.
    device, precision : str
        Execution device (``"cpu"`` or ``"gpu"``) and precision
        (``"float64"`` or ``"float32"``).
    initial_wake : str
        Start type of the wake: ``"impulsive"`` or ``"steady"``.
    n_initial_wake : int
        Number of steady initial wake rows present at ``t = 0`` [-] (0 for
        ``"impulsive"``).
    initial_wake_length : float or None
        Length ``L0`` [m] used to size the steady initial wake, or None for
        ``"impulsive"``.
    solver_type : str
        Aerodynamic method, "vlm" or "panel3d".
    mu_body, mu_wake : numpy.ndarray or None
        Final body and wake doublets [m^2/s] with panel strength storage.
        Wake rows run from the trailing edge to the oldest row.
    sigma_body, cp : numpy.ndarray or None
        Final panel sources [m/s] and pressure coefficients [-].
    """

    time: np.ndarray
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    roll: np.ndarray
    pitch: np.ndarray
    yaw: np.ndarray
    x_dot: np.ndarray
    y_dot: np.ndarray
    z_dot: np.ndarray
    roll_dot: np.ndarray
    pitch_dot: np.ndarray
    yaw_dot: np.ndarray
    controls: dict[str, np.ndarray]
    controls_dot: dict[str, np.ndarray]
    thrust_force: np.ndarray
    thrust_moment: np.ndarray
    gust_velocity: np.ndarray
    CL: np.ndarray
    CD: np.ndarray
    CY: np.ndarray
    Cl: np.ndarray
    Cm: np.ndarray
    Cn: np.ndarray
    strip_cl: np.ndarray
    aero_force_cg: np.ndarray
    aero_moment_cg: np.ndarray
    kinetic_energy: np.ndarray
    potential_energy: np.ndarray
    energy: np.ndarray
    aero_work: np.ndarray
    thrust_work: np.ndarray
    work: np.ndarray
    angular_momentum: np.ndarray
    initial_force_imbalance: np.ndarray
    initial_moment_imbalance: np.ndarray
    initial_force_imbalance_body: np.ndarray
    initial_moment_imbalance_body: np.ndarray
    steady_force_imbalance: np.ndarray
    steady_moment_imbalance: np.ndarray
    steady_force_imbalance_body: np.ndarray
    steady_moment_imbalance_body: np.ndarray
    subiterations: np.ndarray
    residuals: np.ndarray
    dofs: tuple[str, ...]
    ground_contact: bool
    ground_contact_step: int | None
    gamma_bound: np.ndarray | None
    gamma_wake: np.ndarray | None
    wake_corners: np.ndarray | None
    store: str
    dt: float
    dt_default: float
    dx_w: float
    dx_te_mean: float
    n_steps: int
    n_panels: int
    n_strips: int
    n_chord: int
    in_ground_effect: bool
    h_m: float | None
    S_ref: float
    b_ref: float
    c_ref: float
    ref_point: np.ndarray
    cg: np.ndarray
    mass: float
    inertia: np.ndarray
    gravity: float
    V_inf: float
    rho: float
    base: SolverResult
    trust: TrustScore | None
    trust_notes: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    device: str = "cpu"
    precision: str = "float64"
    initial_wake: str = "impulsive"
    n_initial_wake: int = 0
    initial_wake_length: float | None = None
    peak_local_mach: float = 0.0
    peak_local_mach_time: float = 0.0
    solver_type: str = "vlm"
    mu_body: np.ndarray | None = None
    sigma_body: np.ndarray | None = None
    cp: np.ndarray | None = None
    mu_wake: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a strict JSON-compatible dictionary of the result."""
        out: dict[str, Any] = {
            "time": _pack_1d(self.time),
            "s": _pack_1d(self.s),
            "CL": _pack_1d(self.CL),
            "CD": _pack_1d(self.CD),
            "CY": _pack_1d(self.CY),
            "Cl": _pack_1d(self.Cl),
            "Cm": _pack_1d(self.Cm),
            "Cn": _pack_1d(self.Cn),
            "strip_cl": _pack_nd(self.strip_cl),
            "motion": {
                "x_m": _pack_1d(self.x),
                "y_m": _pack_1d(self.y),
                "z_m": _pack_1d(self.z),
                "roll_rad": _pack_1d(self.roll),
                "pitch_rad": _pack_1d(self.pitch),
                "yaw_rad": _pack_1d(self.yaw),
                "x_dot_m_s": _pack_1d(self.x_dot),
                "y_dot_m_s": _pack_1d(self.y_dot),
                "z_dot_m_s": _pack_1d(self.z_dot),
                "roll_dot_rad_s": _pack_1d(self.roll_dot),
                "pitch_dot_rad_s": _pack_1d(self.pitch_dot),
                "yaw_dot_rad_s": _pack_1d(self.yaw_dot),
            },
            "controls": {name: _pack_1d(arr) for name, arr in self.controls.items()},
            "controls_dot": {name: _pack_1d(arr) for name, arr in self.controls_dot.items()},
            "thrust_force_N": _pack_nd(self.thrust_force),
            "thrust_moment_Nm": _pack_nd(self.thrust_moment),
            "gust_velocity": _pack_nd(self.gust_velocity),
            "aero_force_cg_N": _pack_nd(self.aero_force_cg),
            "aero_moment_cg_Nm": _pack_nd(self.aero_moment_cg),
            "energy": {
                "kinetic_J": _pack_1d(self.kinetic_energy),
                "potential_J": _pack_1d(self.potential_energy),
                "total_J": _pack_1d(self.energy),
                "aero_work_J": _pack_1d(self.aero_work),
                "thrust_work_J": _pack_1d(self.thrust_work),
                "work_J": _pack_1d(self.work),
            },
            "angular_momentum_kg_m2_s": _pack_nd(self.angular_momentum),
            "initial_imbalance": {
                "force_N": _pack_1d(self.initial_force_imbalance),
                "moment_Nm": _pack_1d(self.initial_moment_imbalance),
                "force_body_N": _pack_1d(self.initial_force_imbalance_body),
                "moment_body_Nm": _pack_1d(self.initial_moment_imbalance_body),
            },
            "steady_imbalance": {
                "force_N": _pack_1d(self.steady_force_imbalance),
                "moment_Nm": _pack_1d(self.steady_moment_imbalance),
                "force_body_N": _pack_1d(self.steady_force_imbalance_body),
                "moment_body_Nm": _pack_1d(self.steady_moment_imbalance_body),
            },
            "coupling": {
                "subiterations": [int(v) for v in np.asarray(self.subiterations).tolist()],
                "residuals": _pack_1d(self.residuals),
            },
            "dofs": list(self.dofs),
            "ground_contact": bool(self.ground_contact),
            "ground_contact_step": None if self.ground_contact_step is None else int(self.ground_contact_step),
            "store": self.store,
            "n_steps": int(self.n_steps),
            "dt_s": _json_float(self.dt),
            "dt_default_s": _json_float(self.dt_default),
            "dx_w_m": _json_float(self.dx_w),
            "dx_te_mean_m": _json_float(self.dx_te_mean),
            "in_ground_effect": bool(self.in_ground_effect),
            "h_m": None if self.h_m is None else _json_float(self.h_m),
            "S_ref_m2": _json_float(self.S_ref),
            "b_ref_m": _json_float(self.b_ref),
            "c_ref_m": _json_float(self.c_ref),
            "ref_point_m": _pack_1d(self.ref_point),
            "cg_m": _pack_1d(self.cg),
            "mass_kg": _json_float(self.mass),
            "inertia_kg_m2": _pack_nd(self.inertia),
            "gravity_m_s2": _json_float(self.gravity),
            "V_inf_m_s": _json_float(self.V_inf),
            "rho_kg_m3": _json_float(self.rho),
            "mesh": {
                "n_panels": int(self.n_panels),
                "n_strips": int(self.n_strips),
                "n_chord": int(self.n_chord),
            },
            "device": str(self.device),
            "precision": str(self.precision),
            "initial_wake": str(self.initial_wake),
            "n_initial_wake": int(self.n_initial_wake),
            "initial_wake_length_m": (
                None if self.initial_wake_length is None else _json_float(self.initial_wake_length)
            ),
            "trust": _pack_trust(self.trust),
            "peak_local_mach": float(self.peak_local_mach),
            "peak_local_mach_time": float(self.peak_local_mach_time),
            "trust_notes": list(self.trust_notes),
            "notes": list(self.notes),
        }
        _pack_panel_fields(self, out)
        if self.store == "strengths" and self.gamma_bound is not None:
            out["gamma_bound"] = _pack_1d(self.gamma_bound)
            out["gamma_wake"] = _pack_nd(self.gamma_wake) if self.gamma_wake is not None else None
            out["wake_corners"] = _pack_nd(self.wake_corners) if self.wake_corners is not None else None
        return out


def _make_steady_loads_fn(
    solver: Any,
    ac: Aircraft,
    fixed_sett: SolverSettings,
    condition: FlightCondition,
    rp: np.ndarray,
    main_surface: Any,
    base: SolverResult,
    *,
    profile_drag: bool = False,
) -> Callable[[dict[str, float]], tuple[dict[str, float], str | None]]:
    """Build the ``steady_loads(controls0)`` callback shared by :func:`free_flight` and :func:`free_flight_batch`."""

    def _loads_of(res: Any) -> dict[str, float]:
        tot = res.totals
        cl, cm, cn = _steady_moment_coefficients(res, condition, ac, rp, profile_drag=profile_drag)
        loads = {
            "CL": float(tot.CL),
            "CD": float(tot.CDi),
            # Transfer the moment with the near-field forces that produced it.
            "CD_nearfield": float(tot.CDi_nearfield),
            "CY": float(tot.CY),
            "Cl": cl,
            "Cm": cm,
            "Cn": cn,
        }
        if profile_drag:
            if tot.CD_total is not None:
                loads["CD"] = float(tot.CD_total)
            loads["CD_nearfield"] += float(tot.CDp or 0.0)
        return loads

    base_loads = _loads_of(base)
    # Built deflection [rad] of each physical control, keyed by surface index
    # and control index. Two controls can share a surface name and a control
    # name with different deflections, so a name key cannot hold them.
    geometry_deflection = {
        (i_surf, i_cs): (cs.name, float(cs.deflection))
        for i_surf, surf in enumerate(ac.surfaces)
        for i_cs, cs in enumerate(getattr(surf, "controls", None) or [])
    }

    def steady_loads(controls0: dict[str, float]) -> tuple[dict[str, float], str | None]:
        """Return the steady loads at the t = 0 control values and a note when they are not the geometry ones."""
        changed = {
            name: float(val)
            for name, val in controls0.items()
            if any(cn == name and float(val) != d for cn, d in geometry_deflection.values())
        }
        if not changed:
            return base_loads, None
        ac_t0 = ac.clone()
        for surf in ac_t0.surfaces:
            for cs in getattr(surf, "controls", None) or []:
                if cs.name in changed:
                    cs.deflection = changed[cs.name]
        lattice_t0 = solver.build(ac_t0, fixed_sett, condition, None, rp)
        base_t0, _ = _solve_steady_base(solver, lattice_t0, condition, fixed_sett, ac, rp, main_surface)
        given = ", ".join(f"{name} = {math.degrees(val):.4g} deg" for name, val in changed.items())
        note = (
            f"The steady imbalance uses the control values of controls at t = 0 ({given}); "
            "they differ from the geometry deflections. The values of controls are absolute deflections."
        )
        return _loads_of(base_t0), note

    return steady_loads


def _build_free_flight_result(
    resp: Any,
    *,
    lattice: Any,
    condition: FlightCondition,
    ac: Aircraft,
    rp: np.ndarray,
    ground: Any,
    base: SolverResult,
    store: str,
    panel: Any = None,
) -> FreeFlightResult:
    """Build a :class:`FreeFlightResult` from a solved free-flight march."""
    if panel is not None:
        trust, trust_notes = panel.trust(base, resp.n_steps)
    else:
        te_idx = np.arange(resp.n_strips, dtype=np.int64) * resp.n_chord + (resp.n_chord - 1)
        dx_te = np.asarray(lattice.panel_length[te_idx], dtype=np.float64)
        trust, trust_notes = _build_unsteady_trust(
            _mean_state_trust(base, resp),
            n_chord=resp.n_chord,
            dx_te_ratio=dx_te / resp.dx_w,
            k_values=np.array([0.0], dtype=np.float64),
            wake_chords=MIN_TRUST_WAKE_CHORDS,
            history_time=resp.time,
            peak_local_mach=resp.peak_local_mach,
            peak_local_mach_time=resp.peak_local_mach_time,
            strip_cl=resp.local_cl,
            force_cl=resp.strip_cl,
            **_history_section_inputs(resp, lattice, condition),
            base_totals=base.totals,
            lattice=lattice,
        )
        _add_viscous_notes(trust, trust_notes, resp.viscous_notes, base.totals, resp.peak_local_mach)

    wake_note = _initial_wake_note(resp.initial_wake, resp.n_initial_wake, resp.initial_wake_length)
    if wake_note not in trust_notes:
        trust_notes.append(wake_note)
    if trust is not None and wake_note not in trust.warnings:
        trust.warnings.append(wake_note)

    notes: list[str] = [
        "Force coefficients (CL, CD, CY) are in mean wind axes and moment coefficients (Cl, Cm, Cn) "
        "are in body axes of the mean state, normalised by the nominal V_inf and rho of condition.",
        "The inertial frame translates at the mean flight velocity of condition; gravity acts along -z of "
        "this frame. Dimensional aerodynamic loads at the centre of gravity are in this frame.",
    ]
    if panel is None:
        notes.extend(_device_execution_notes(resp.device, resp.precision, resp.notes))
    notes.extend(trust_notes)
    for note in resp.notes:
        if note not in notes:
            notes.append(note)
        if trust is not None and note not in trust.warnings:
            trust.warnings.append(note)

    keep_str = store == "strengths"
    return FreeFlightResult(
        time=resp.time,
        s=(2.0 * float(condition.V_inf) / float(ac.c_ref)) * resp.time,
        x=resp.x,
        y=resp.y,
        z=resp.z,
        roll=resp.roll,
        pitch=resp.pitch,
        yaw=resp.yaw,
        x_dot=resp.x_dot,
        y_dot=resp.y_dot,
        z_dot=resp.z_dot,
        roll_dot=resp.roll_dot,
        pitch_dot=resp.pitch_dot,
        yaw_dot=resp.yaw_dot,
        controls=resp.controls,
        controls_dot=resp.controls_dot,
        thrust_force=resp.thrust_force,
        thrust_moment=resp.thrust_moment,
        gust_velocity=resp.gust_velocity,
        CL=resp.CL,
        CD=resp.CD,
        CY=resp.CY,
        Cl=resp.Cl,
        Cm=resp.Cm,
        Cn=resp.Cn,
        strip_cl=resp.strip_cl,
        aero_force_cg=resp.aero_force_cg,
        aero_moment_cg=resp.aero_moment_cg,
        kinetic_energy=resp.kinetic_energy,
        potential_energy=resp.potential_energy,
        energy=resp.energy,
        aero_work=resp.aero_work,
        thrust_work=resp.thrust_work,
        work=resp.work,
        angular_momentum=resp.angular_momentum,
        initial_force_imbalance=resp.initial_force_imbalance,
        initial_moment_imbalance=resp.initial_moment_imbalance,
        initial_force_imbalance_body=resp.initial_force_imbalance_body,
        initial_moment_imbalance_body=resp.initial_moment_imbalance_body,
        steady_force_imbalance=resp.steady_force_imbalance,
        steady_moment_imbalance=resp.steady_moment_imbalance,
        steady_force_imbalance_body=resp.steady_force_imbalance_body,
        steady_moment_imbalance_body=resp.steady_moment_imbalance_body,
        subiterations=resp.subiterations,
        residuals=resp.residuals,
        dofs=tuple(resp.dofs),
        ground_contact=bool(resp.ground_contact),
        ground_contact_step=resp.ground_contact_step,
        gamma_bound=resp.gamma_bound if keep_str else None,
        gamma_wake=resp.gamma_wake if keep_str else None,
        solver_type="vlm" if panel is None else "panel3d",
        **(panel.strengths(store) if panel is not None else
           {"wake_corners": resp.wake_corners if keep_str else None}),
        store=store,
        dt=float(resp.dt),
        dt_default=float(resp.dt_default),
        dx_w=float(resp.dx_w),
        dx_te_mean=float(resp.dx_te_mean),
        n_steps=int(resp.n_steps),
        n_panels=int(resp.n_panels),
        n_strips=int(resp.n_strips),
        n_chord=int(resp.n_chord),
        in_ground_effect=ground is not None,
        h_m=None if condition.h is None else float(condition.h),
        S_ref=float(ac.S_ref),
        b_ref=float(ac.b_ref),
        c_ref=float(ac.c_ref),
        ref_point=rp.copy(),
        cg=np.asarray(resp.cg, dtype=np.float64).copy(),
        mass=float(resp.mass),
        inertia=np.asarray(resp.inertia, dtype=np.float64).copy(),
        gravity=float(resp.gravity),
        V_inf=float(condition.V_inf),
        rho=float(condition.rho),
        base=base,
        trust=trust,
        peak_local_mach=resp.peak_local_mach,
        peak_local_mach_time=resp.peak_local_mach_time,
        trust_notes=trust_notes,
        notes=notes,
        device=str(resp.device),
        precision=str(resp.precision),
        initial_wake=str(resp.initial_wake),
        n_initial_wake=int(resp.n_initial_wake),
        initial_wake_length=resp.initial_wake_length,
    )


def free_flight(
    geometry: Aircraft | LiftingSurface,
    condition: FlightCondition,
    settings: SolverSettings | None = None,
    *,
    mass: float,
    inertia: np.ndarray | Sequence[Sequence[float]],
    cg: np.ndarray | Sequence[float] | None = None,
    dofs: Sequence[str] = _MOTION_AXES,
    t_end: float | None = None,
    n_steps: int | None = None,
    dt: float | None = None,
    resolution: float = 1.0,
    initial_state: Mapping[str, float] | None = None,
    motion: Mapping[str, Sequence[float] | np.ndarray | Callable[[float], float]] | None = None,
    controls: Mapping[str, Sequence[float] | np.ndarray | Callable[..., float]] | None = None,
    thrust: Callable[..., tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]] | None = None,
    thrust_point: np.ndarray | Sequence[float] | None = None,
    gust: Callable[[np.ndarray, float], np.ndarray] | None = None,
    gravity: float = 9.80665,
    store: str = "loads",
    coupling_tol: float = 1.0e-10,
    max_subiterations: int = 20,
    initial_wake: str = "impulsive",
    initial_wake_length: float | None = None,
    profile_drag: bool = False,
    polars: Any = None,
    dynamic_stall: GomanKhrabrov | ShengGalbraithCoton | None = None,
) -> FreeFlightResult:
    """Compute free flight with a lattice or a closed panel mesh.

    The aircraft moves freely in the degrees of freedom *dofs* under the
    aerodynamic loads of the prescribed-wake solver, gravity, a
    point thrust force and moment, and the control deflections. The other
    degrees of freedom follow *motion* (default zero). Each step couples the
    loads and the rigid-body equations implicitly with sub-iterations. The
    run is in free air, or over a flat ground plane when ``condition.h`` is
    set; when a wing, flap or vortex ring node (the ring lattice extends aft of the
    trailing edge) reaches the ground, the run stops and the
    result holds the valid steps.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        Geometry to analyse. It is not modified. The pose, the rotations and
        the coefficients use ``Aircraft.ref_point`` [m] (default the origin).
    condition : FlightCondition
        Mean flight state: ``V_inf`` [m/s], ``rho`` [kg/m^3], ``alpha``
        [rad], ``beta`` [rad], and optional ground height ``h`` [m]. The
        inertial frame translates at this mean velocity. Must satisfy
        Mach <= 0.3. The body rates ``p``, ``q``, ``r`` must be 0; give
        initial rates through *initial_state*.
    settings : SolverSettings or None, optional
        Use ``"auto"`` or ``"vlm"`` for the vortex lattice. For a closed
        source-doublet surface, use ``"panel3d"`` with ``condition.mach``
        set to None or zero. Choose ``panel_kutta="morino"`` (default)
        or ``panel_kutta="pressure"`` on the CPU or GPU. Check
        ``trust_notes`` for pressure Kutta convergence.

        With ``panel_backend="auto"``, the march follows the device
        setting. Use ``"numpy"``, ``"numba"`` or ``"tenuon"`` for the
        CPU, or ``"gpu"`` for CUDA. If CUDA or Warp is unavailable, the march uses the
        CPU. If GPU memory is insufficient, automatic selection uses
        the CPU and an explicit GPU request raises ``MemoryError``.
        The result notes give the reason for the device choice.
    resolution : float, optional
        Positive factor [-] for the panel chord count (default 20).
        Round to the nearest integer. The default panel step [s] is the
        strip-width-weighted mean chord [m] divided by this count and
        the mean speed [m/s]. An explicit dt overrides the tie.
    mass : float
        Mass [kg] (finite, ``> 0``).
    inertia : array_like
        Inertia tensor about the centre of gravity in geometry axes
        [kg m^2], shape ``(3, 3)``, symmetric and positive definite.
    cg : array_like or None, optional
        Centre of gravity [m] in geometry axes, shape ``(3,)``. None uses
        ``Aircraft.ref_point``.
    dofs : sequence of str, optional
        Free degrees of freedom, a subset of ``('x', 'y', 'z', 'roll',
        'pitch', 'yaw')``. Default: all six.
    t_end : float or None, optional
        End time [s] (``> 0``). Give exactly one of *t_end* or *n_steps*.
    n_steps : int or None, optional
        Number of time steps (``>= 1``). Give exactly one of *t_end* or
        *n_steps*.
    dt : float or None, optional
        Time step [s] (``> 0``). None uses the solver default
        ``dx_TE / V_inf`` for VLM or the mean panel step [s] for panel3d.
    initial_state : mapping of str to float or None, optional
        Initial displacements (keys ``'x'``, ..., ``'yaw'``) [m, rad] and
        rates (keys ``'x_dot'``, ..., ``'yaw_dot'``) [m/s, rad/s] of the
        free degrees of freedom. Missing entries are zero.
    motion : mapping of str to array or callable, or None, optional
        Prescribed displacements [m, rad] of the degrees of freedom that are
        not in *dofs*, each a 1-D array of length ``n_steps + 1`` or a
        callable of time ``t`` [s].
    controls : mapping of str to array or callable, or None, optional
        Control deflections [rad] keyed by ``ControlSurface.name``: a 1-D
        array of length ``n_steps + 1``, a callable ``fn(t)`` or a callable
        ``fn(t, state)`` that gets a :class:`FlightState`. The values are
        absolute deflections: they replace ``ControlSurface.deflection`` of
        the geometry from t = 0. The steady imbalance uses the values at
        t = 0 (with a note when they differ from the geometry).
    thrust : callable or None, optional
        ``thrust(t) -> (force, moment)`` or ``thrust(t, state) -> (force,
        moment)``, with the force [N] and the moment [N m] in body axes
        (geometry axes that turn with the body), each of shape ``(3,)``.
    thrust_point : array_like or None, optional
        Point of the thrust force [m] in geometry axes, shape ``(3,)``. None
        uses *cg*. The moment ``(thrust_point - cg) x force`` is added.
    gust : callable or None, optional
        Gust field ``gust(points, t) -> velocities`` [m/s] (see
        :mod:`ventorum.unsteady.gusts`). On the GPU, a gust callable is
        evaluated on the host at every step and its velocities are copied to
        the device, so it adds a host cost per step.
    gravity : float, optional
        Gravitational acceleration [m/s^2] along ``-e_z``. Default
        ``9.80665``.
    store : {'loads', 'strengths'}, optional
        ``"loads"`` (default) keeps the histories only. ``"strengths"`` also
        keeps the final ring strengths or panel fields and wake corners.
    coupling_tol : float, optional
        Relative state convergence tolerance of the implicit coupling
        sub-iterations [-]. Default ``1e-10``.
    max_subiterations : int, optional
        Maximum coupling sub-iterations per step (``>= 1``). Default ``20``.
        A step that does not reach *coupling_tol* gets a note, and the run
        continues. Light bodies (large apparent-mass load compared with the
        inertia) can need more sub-iterations.
    initial_wake : {'impulsive', 'steady'}, optional
        The default ``"impulsive"`` start has no wake at ``t = 0``.
        The ``"steady"`` start uses the mean pose and the initial control
        deflections. VLM fills ``ceil(L0 / dx_w)`` rows with steady circulation.
        The panel solver keeps the starting sheet as one long row and
        adds rows at the trailing edge.
    initial_wake_length : float or None, optional
        Length ``L0`` [m] of the steady initial wake (finite and ``> 0``).
        Allowed only with ``initial_wake="steady"``. None uses
        ``max(20 * c_ref, 5 * b_ref)`` [m] for VLM. Panels use
        ``panel_wake_length`` or 50 times the largest streamwise chord.
    profile_drag : bool, optional
        For VLM, include section drag and its moment in the march
        and the steady imbalance. Use the same value for trim. Default False.
    polars : airfoil, PolarTable, SectionPolarSource, dict or None, optional
        Correct the lattice circulation and include profile drag once as
        in :func:`ventorum.time_response`. Use a steady initial wake for a
        trim imbalance that includes this correction.
    dynamic_stall : GomanKhrabrov, ShengGalbraithCoton or None, optional
        Apply the separation lag to the lattice section data. Requires
        *polars*. Each coupling trial starts with the last accepted
        strip state. None uses the static curve. The panel march refuses
        both *polars* and *dynamic_stall*.

    Returns
    -------
    FreeFlightResult
        Histories of the pose, rates, controls, thrust, aerodynamic loads,
        energy, work and angular momentum, the initial imbalance, the coupling
        statistics, trust metadata and notes.

    Raises
    ------
    InputError
        If both or neither of *t_end* and *n_steps* are given; if a mass,
        inertia, point, DOF, state, motion, control, thrust, gust or *store*
        input is invalid; if the solver is unsupported; if
        Mach > 0.3; or if the pitch angle reaches the 3-2-1 gimbal-lock limit
        near 90 deg.
    GroundStrikeError
        If the mean geometry touches or crosses the ground plane when
        ``condition.h`` is set.

    Notes
    -----
    The march starts impulsively: there is no wake at ``t = 0``, and the
    starting wake forms over the first chord lengths of travel (Katz and
    Plotkin 2001, section 13.11). The initial imbalance is the imbalance of
    this impulsive-start load. A constant thrust equal to minus
    ``initial_force_imbalance_body`` and ``initial_moment_imbalance_body``
    (from a first run with ``n_steps=1``) cancels the load at ``t = 0`` only.
    It does not trim the steady state: during the starting transient the
    loads change and the body moves. To trim the mean state, use minus
    ``steady_force_imbalance_body`` and ``steady_moment_imbalance_body``
    (the steady load of the mean state plus the weight). With the default
    ``initial_wake="impulsive"``, the body moves a little during the starting
    transient and returns towards the mean state when the motion is stable.
    With ``initial_wake="steady"``, the march starts from the steady flow of
    the mean state and the steady imbalance is that of the march itself,
    so the trimmed body stays near rest from ``t = 0`` and a disturbance can
    start at ``t = 0``. A small drift remains: the far end of the finite
    starting wake moves aft with the march and changes the induced flow a
    little. A longer ``initial_wake_length`` makes it smaller.
    """
    _check_unsteady_bodies(geometry)
    if (t_end is None) == (n_steps is None):
        raise InputError("Give exactly one of t_end [s] or n_steps (not both and not neither).")
    if store not in _STORE_OPTIONS:
        raise InputError(f"store must be one of {_STORE_OPTIONS}, got {store!r}.")
    _validate_initial_wake_args(initial_wake, initial_wake_length)
    _validate_profile_drag(profile_drag)
    dt_val = None if dt is None else _validate_positive_float(dt, "dt")
    t_end_val = None if t_end is None else _validate_positive_float(t_end, "t_end")
    n_steps_val = None if n_steps is None else _validate_n_steps(n_steps)

    if _uses_panels(settings, resolution, polars, dynamic_stall):
        from ventorum.unsteady._panel import solve_panel_case

        return solve_panel_case(
            geometry, condition, settings, resolution=resolution, n_steps=n_steps_val, t_end=t_end_val,
            dt=dt_val, store=store, motion=motion, controls=controls, gust=gust, initial_wake=initial_wake,
            initial_wake_length=initial_wake_length, profile_drag=profile_drag,
            flight=dict(mass=mass, inertia=inertia, cg=cg, dofs=dofs, initial_state=initial_state,
                        thrust=thrust, thrust_point=thrust_point, gravity=gravity, coupling_tol=coupling_tol,
                        max_subiterations=max_subiterations),
        )

    ac, sett, solver, geo, rp, lattice, ground = _prepare_setup(
        geometry, condition, settings, caller="free_flight",
    )

    dt_default = _default_dt_for_lattice(lattice, float(condition.V_inf))
    dt_eff = dt_default if dt_val is None else dt_val
    if n_steps_val is None:
        assert t_end_val is not None
        n_steps_val = max(1, int(math.ceil(t_end_val / dt_eff - 1.0e-12)))

    base, fixed_sett = _solve_steady_base(solver, lattice, condition, sett, ac, rp, geo["main"])
    drag_ratio = _drag_ratio_fn(solver, ac, fixed_sett, condition, rp, geo["main"], base)
    steady_loads = _make_steady_loads_fn(
        solver, ac, fixed_sett, condition, rp, geo["main"], base, profile_drag=profile_drag,
    )

    resp = _solve_free_flight(
        lattice,
        condition,
        S_ref=float(ac.S_ref),
        b_ref=float(ac.b_ref),
        c_ref=float(ac.c_ref),
        ref_point=rp,
        mass=mass,
        inertia=inertia,
        cg=cg,
        gravity=gravity,
        dofs=dofs,
        initial_state=initial_state,
        motion=motion,
        thrust=thrust,
        thrust_point=thrust_point,
        controls=controls,
        gust=gust,
        n_steps=n_steps_val,
        dt=dt_val,
        ground=ground,
        wake_alignment=sett.wake_alignment,
        steady_loads=steady_loads,
        coupling_tol=coupling_tol,
        max_subiterations=max_subiterations,
        initial_wake=initial_wake,
        initial_wake_length=initial_wake_length,
        profile_drag=profile_drag,
        aircraft=ac if polars is not None else None,
        polars=polars,
        dynamic_stall=dynamic_stall,
        drag_ratio=drag_ratio,
    )

    return _build_free_flight_result(
        resp,
        lattice=lattice,
        condition=condition,
        ac=ac,
        rp=rp,
        ground=ground,
        base=base,
        store=store,
    )


def free_flight_batch(
    geometry: Aircraft | LiftingSurface,
    condition: FlightCondition,
    settings: SolverSettings | None = None,
    *,
    cases: Sequence[Mapping[str, Any]],
    mass: float,
    inertia: np.ndarray | Sequence[Sequence[float]],
    cg: np.ndarray | Sequence[float] | None = None,
    t_end: float | None = None,
    n_steps: int | None = None,
    dt: float | None = None,
    resolution: float = 1.0,
    gravity: float = 9.80665,
    store: str = "loads",
    coupling_tol: float = 1.0e-10,
    max_subiterations: int = 20,
    polars: Any = None,
    dynamic_stall: GomanKhrabrov | ShengGalbraithCoton | None = None,
    n_jobs: int | str | None = "auto",
) -> list[FreeFlightResult]:
    """Run many free-body flight cases of one aircraft and return results in case order.

    Build the lattice once or a separate panel mesh per case. Run
    each case through the same solver path as :func:`free_flight`. Each result
    equals the corresponding single :func:`free_flight` call bit for bit.

    On the CPU, cases run in parallel worker threads with the two-level
    parallel plan of :mod:`ventorum.utils.parallel` (cases across workers and
    kernel threads per case from the plan). Because workers are threads,
    unpicklable Python callables in *cases* (``motion``, ``controls``,
    ``thrust``, ``gust``) work without pickling. When the GPU device is active for VLM
    or the panel method, cases run one after another on the GPU.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        Shared geometry to analyse. It is not modified. The pose, the
        rotations and the coefficients use ``Aircraft.ref_point`` [m]
        (default the origin).
    condition : FlightCondition
        Shared mean flight state: ``V_inf`` [m/s], ``rho`` [kg/m^3],
        ``alpha`` [rad], ``beta`` [rad], and optional ground height ``h`` [m].
        Must satisfy Mach <= 0.3 with zero steady body rates.
    settings : SolverSettings or None, optional
        Use ``"auto"`` or ``"vlm"`` for the vortex lattice. For a closed
        source-doublet surface, use ``"panel3d"`` with ``condition.mach``
        set to None or zero. Choose ``panel_kutta="morino"`` (default)
        or ``panel_kutta="pressure"`` on the CPU or GPU. Check
        ``trust_notes`` for pressure Kutta convergence.

        With ``panel_backend="auto"``, the march follows the device
        setting. Use ``"numpy"``, ``"numba"`` or ``"tenuon"`` for the
        CPU, or ``"gpu"`` for CUDA. If CUDA or Warp is unavailable, the march uses the
        CPU. If GPU memory is insufficient, automatic selection uses
        the CPU and an explicit GPU request raises ``MemoryError``.
        The result notes give the reason for the device choice.
    resolution : float, optional
        Positive factor [-] for the panel chord count (default 20).
        Round to the nearest integer. The default panel step [s] is the
        strip-width-weighted mean chord [m] divided by this count and
        the mean speed [m/s]. An explicit dt overrides the tie.
    cases : sequence of mapping
        Non-empty sequence of per-case keyword dicts. Each dict accepts only
        per-case keywords of :func:`free_flight`: ``dofs``, ``initial_state``
        [m, rad, m/s, rad/s], ``motion`` [m, rad], ``controls`` [rad],
        ``thrust`` [N, N m], ``thrust_point`` [m], ``gust`` [m/s],
        ``initial_wake`` (``"impulsive"`` or ``"steady"``),
        ``initial_wake_length`` [m] and ``profile_drag`` (default False).
        An empty dict runs the default six-DOF
        case. Unknown keys or shared keys inside a case raise
        :class:`InputError`.
    mass : float
        Shared aircraft mass [kg] (finite, ``> 0``).
    inertia : array_like
        Shared inertia tensor about the centre of gravity in geometry axes
        [kg m^2], shape ``(3, 3)``, symmetric and positive definite.
    cg : array_like or None, optional
        Shared centre of gravity [m] in geometry axes, shape ``(3,)``. None
        uses ``Aircraft.ref_point``.
    t_end : float or None, optional
        Shared end time [s] (``> 0``). Give exactly one of *t_end* or
        *n_steps*.
    n_steps : int or None, optional
        Shared number of time steps (``>= 1``). Give exactly one of *t_end*
        or *n_steps*.
    dt : float or None, optional
        Shared time step [s] (``> 0``). None uses the solver default
        ``dx_TE / V_inf`` for VLM or the mean panel step [s] for panel3d.
    gravity : float, optional
        Shared gravitational acceleration [m/s^2] along ``-e_z``. Default
        ``9.80665``.
    store : {'loads', 'strengths'}, optional
        Shared storage mode: ``"loads"`` (default) or ``"strengths"``.
    coupling_tol : float, optional
        Shared relative state convergence tolerance of the implicit coupling
        sub-iterations [-]. Default ``1e-10``.
    max_subiterations : int, optional
        Shared maximum coupling sub-iterations per step (``>= 1``). Default
        ``20``.
    polars : airfoil, PolarTable, SectionPolarSource, dict or None, optional
        Shared section polars as in :func:`free_flight`. Lattice only.
    dynamic_stall : GomanKhrabrov, ShengGalbraithCoton or None, optional
        Shared lattice separation model. Requires *polars*. Each case
        has its own state. The panel march refuses both inputs.
    n_jobs : int, str or None, optional
        Parallel worker count on the CPU (``"auto"``, ``"max"``, ``-1``, or a
        positive integer; see :func:`ventorum.utils.parallel.plan_parallel`).
        Ignored on the GPU, where cases run one after another.

    Returns
    -------
    list of FreeFlightResult
        Results in the same order as *cases*.

    Raises
    ------
    InputError
        If *cases* is empty, contains a non-mapping, an unknown key, a shared
        key, or an invalid value; if *n_jobs* or any shared argument is
        invalid; or if a case fails (its error names ``cases[i]`` and no
        partial list is returned).
    GroundStrikeError
        If the mean geometry touches or crosses the ground plane when
        ``condition.h`` is set.
    """
    _check_unsteady_bodies(geometry)
    if (t_end is None) == (n_steps is None):
        raise InputError("Give exactly one of t_end [s] or n_steps (not both and not neither).")
    if store not in _STORE_OPTIONS:
        raise InputError(f"store must be one of {_STORE_OPTIONS}, got {store!r}.")
    dt_val = None if dt is None else _validate_positive_float(dt, "dt")
    t_end_val = None if t_end is None else _validate_positive_float(t_end, "t_end")
    n_steps_val = None if n_steps is None else _validate_n_steps(n_steps)
    _validate_mass_and_gravity(mass, gravity)
    _validate_inertia(inertia)
    _validate_positive_float(coupling_tol, "coupling_tol")
    if isinstance(max_subiterations, bool) or not isinstance(max_subiterations, (int, np.integer)):
        raise InputError(f"max_subiterations must be an integer >= 1, got {max_subiterations!r}.")
    if int(max_subiterations) < 1:
        raise InputError(f"max_subiterations must be >= 1, got {int(max_subiterations)}.")
    n_jobs_val = _validate_n_jobs(n_jobs)
    case_list = _validate_batch_cases(
        cases,
        allowed_keys=_FREE_FLIGHT_CASE_KEYS,
        shared_keys=_FREE_FLIGHT_SHARED_KEYS,
        caller="free_flight_batch",
    )

    if _uses_panels(settings, resolution, polars, dynamic_stall):
        from ventorum.unsteady._panel import panel_batch

        return panel_batch(
            free_flight, geometry, condition, settings, case_list, n_jobs_val, resolution=resolution,
            n_steps=n_steps_val, t_end=t_end_val, dt=dt_val, store=store, mass=mass, inertia=inertia,
            cg=cg, gravity=gravity, coupling_tol=coupling_tol, max_subiterations=max_subiterations,
        )

    ac, sett, solver, geo, rp, lattice, ground = _prepare_setup(
        geometry, condition, settings, caller="free_flight_batch",
    )
    _validate_point3(cg, "cg", rp)

    dt_default = _default_dt_for_lattice(lattice, float(condition.V_inf))
    dt_eff = dt_default if dt_val is None else dt_val
    if n_steps_val is None:
        assert t_end_val is not None
        n_steps_val = max(1, int(math.ceil(t_end_val / dt_eff - 1.0e-12)))

    base, fixed_sett = _solve_steady_base(solver, lattice, condition, sett, ac, rp, geo["main"])
    trim_by_drag = {
        enabled: _make_steady_loads_fn(solver, ac, fixed_sett, condition, rp, geo["main"], base, profile_drag=enabled)
        for enabled in {case.get("profile_drag", False) for case in case_list}
    }
    drag_ratio = _drag_ratio_fn(solver, ac, fixed_sett, condition, rp, geo["main"], base)
    device, _, _ = _select_time_device(
        n_steps_val, int(lattice.n_panels), int(lattice.n_strips), ground is not None,
    )

    def _run_one(item: tuple[int, dict[str, Any]]) -> FreeFlightResult:
        idx, case = item
        try:
            profile_drag = case.get("profile_drag", False)
            resp = _solve_free_flight(
                lattice,
                condition,
                S_ref=float(ac.S_ref),
                b_ref=float(ac.b_ref),
                c_ref=float(ac.c_ref),
                ref_point=rp,
                mass=mass,
                inertia=inertia,
                cg=cg,
                gravity=gravity,
                dofs=case.get("dofs", _MOTION_AXES),
                initial_state=case.get("initial_state"),
                motion=case.get("motion"),
                thrust=case.get("thrust"),
                thrust_point=case.get("thrust_point"),
                controls=case.get("controls"),
                gust=case.get("gust"),
                n_steps=n_steps_val,
                dt=dt_val,
                ground=ground,
                wake_alignment=sett.wake_alignment,
                steady_loads=trim_by_drag[profile_drag],
                coupling_tol=coupling_tol,
                max_subiterations=max_subiterations,
                initial_wake=case.get("initial_wake", "impulsive"),
                initial_wake_length=case.get("initial_wake_length"),
                profile_drag=profile_drag,
                aircraft=ac if polars is not None else None,
                polars=polars,
                dynamic_stall=dynamic_stall,
                drag_ratio=drag_ratio,
            )
            return _build_free_flight_result(
                resp,
                lattice=lattice,
                condition=condition,
                ac=ac,
                rp=rp,
                ground=ground,
                base=base,
                store=store,
            )
        except Exception as exc:
            _reraise_with_case_index(exc, idx)
            raise  # pragma: no cover

    indexed = list(enumerate(case_list))
    if device == "gpu":
        return [_run_one(item) for item in indexed]
    return run_cases(_run_one, indexed, n_panels=int(lattice.n_panels), n_jobs=n_jobs_val)
