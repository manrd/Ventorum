# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Public time-domain unsteady response and indicial-response interfaces.

:func:`time_response` marches a vortex lattice or a closed panel mesh
with a prescribed wake for six-axis rigid-body
motion, moving control surfaces and arbitrary convected gust or wind-shear
fields, in free air or in flat-ground effect.

:func:`indicial_response` computes unit-step indicial aerodynamic responses
as functions of nondimensional distance travelled in semichords
``s = 2 V_inf t / c_ref`` [-]:

* ``kind="alpha"`` (Wagner): uniform onset step over the whole wing at
  ``t = 0``, ``V_inf cos(beta) lift_direction(alpha) amplitude`` (the
  first-order change of the free stream for an incidence step at fixed
  geometry).
* ``kind="gust"`` (Kussner): sharp-edged vertical gust front starting at the
  leading edge at ``t = 0``.
* ``kind="control"``: step deflection of a named control surface at ``t = 0``.

Force coefficients ``(CL, CD, CY)`` are projected onto the mean wind axes and
moment coefficients ``(Cl, Cm, Cn)`` are reported in the body axes of the mean
state about the instantaneous reference point, using the nominal ``V_inf``
[m/s] and ``rho`` [kg/m^3] of the mean flight condition.

References
----------
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge
  University Press, 2001, chapter 13 (time-domain unsteady vortex-ring
  lattice, impulsive start, wake shedding and unsteady Bernoulli loads).
* H. Wagner, "Uber die Entstehung des dynamischen Auftriebes von
  Tragflugeln", ZAMM 5(1), 1925, pp. 17-35 (indicial lift after an incidence
  step).
* H. G. Kussner, "Zusammenfassender Bericht uber den instationaren Auftrieb
  von Flugeln", Luftfahrtforschung 13(12), 1936, pp. 410-424 (sharp-edged
  gust penetration).
* R. T. Jones, "The Unsteady Lift of a Wing of Finite Aspect Ratio", NACA
  Report 681, 1940 (two-exponential approximation to the Wagner function).
* W. R. Sears and B. O. Sparks, "On the Reaction of an Elastic Wing to
  Vertical Gusts", Journal of the Aeronautical Sciences 9(2), 1941, pp. 64-67
  (two-exponential approximation to the Kussner function; also in
  R. L. Bisplinghoff, H. Ashley and R. L. Halfman, "Aeroelasticity",
  Addison-Wesley, 1955, chapter 5).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ventorum.aero.loads import prandtl_glauert_beta
from ventorum.aero.drag_speed import speed_ratio
from ventorum.aero.system import (
    freestream_direction,
    ground_plane_from_condition,
    lift_direction,
    side_direction,
)
from ventorum.aero.vortex import kernel_cache_scope
from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    LiftingSurface,
    SolverResult,
    SolverSettings,
    TrustScore,
)
from ventorum.core.errors import InputError
from ventorum.core.trust import _later_score
from ventorum.unsteady.derivatives import (
    MIN_TRUST_WAKE_CHORDS,
    _build_unsteady_trust,
    _check_incompressible_mach,
    _check_no_steady_rates,
    _check_unsteady_bodies,
    _incompressible_condition,
    _json_float,
    _keep_stated_mach_trust,
    _progress_callback,
    _validate_run_options,
)
from ventorum.unsteady.gusts import sharp_edged
from ventorum.unsteady.timedomain import (
    _check_prescribed_inputs,
    _check_wake_memory,
    _resolve_initial_wake,
    _select_time_device,
    _solve_time_rings,
    _validate_initial_wake_args,
    _validate_profile_drag,
)
from ventorum.utils.parallel import run_cases

if TYPE_CHECKING:
    from ventorum.unsteady.dynamic_stall import GomanKhrabrov, ShengGalbraithCoton

__all__ = [
    "IndicialResult",
    "TimeResponseResult",
    "indicial_response",
    "time_response",
    "time_response_batch",
]

_COEFFS = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
_STORE_OPTIONS = ("loads", "strengths")
_INDICIAL_KINDS = ("alpha", "gust", "control")
_TIME_RESPONSE_CASE_KEYS = frozenset({
    "motion",
    "controls",
    "gust",
    "profile_drag",
    "initial_wake",
    "initial_wake_length",
})
_TIME_RESPONSE_SHARED_KEYS = frozenset({
    "geometry",
    "condition",
    "settings",
    "cases",
    "t_end",
    "n_steps",
    "dt",
    "resolution",
    "polars",
    "dynamic_stall",
    "store",
    "n_jobs",
})


def _pack_1d(arr: np.ndarray) -> list[float | None]:
    """Convert a 1-D numpy array to a strict JSON list of floats."""
    return [_json_float(float(v)) for v in arr]


def _pack_nd(arr: np.ndarray) -> Any:
    """Convert an N-D numpy array to nested strict JSON lists of floats."""
    if arr.ndim == 1:
        return _pack_1d(arr)
    return [_pack_nd(sub) for sub in arr]


def _pack_trust(trust: TrustScore | None) -> dict[str, Any] | None:
    """Return a strict JSON-compatible dictionary for *trust*, or None."""
    if trust is None:
        return None
    return {
        "score": _json_float(trust.score),
        "rating": str(trust.rating),
        "drag_rating": str(trust.drag_rating),
        "warnings": list(trust.warnings),
        "recommendations": list(trust.recommendations),
    }


def _validate_positive_float(value: Any, name: str) -> float:
    """Validate *value* as a finite positive float (not bool)."""
    if isinstance(value, bool):
        raise InputError(f"{name} must be a positive finite number, got {value!r}.")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{name} must be a positive finite number, got {value!r}.") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise InputError(f"{name} must be finite and > 0, got {value!r}.")
    return val


def _validate_n_steps(value: Any) -> int:
    """Validate *value* as an integer >= 1 (not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise InputError(f"n_steps must be an integer >= 1, got {value!r}.")
    n_val = int(value)
    if n_val < 1:
        raise InputError(f"n_steps must be >= 1, got {n_val}.")
    return n_val


def _validate_n_jobs(n_jobs: Any) -> int | str | None:
    """Validate *n_jobs* for batch parallel execution."""
    if n_jobs is None:
        return None
    if isinstance(n_jobs, bool):
        raise InputError(f"n_jobs must be a positive integer, -1, 'auto' or 'max', got {n_jobs!r}.")
    if isinstance(n_jobs, str):
        low = n_jobs.lower()
        if low in ("auto", "max"):
            return low
        raise InputError(f"n_jobs must be a positive integer, -1, 'auto' or 'max', got {n_jobs!r}.")
    if isinstance(n_jobs, (int, np.integer)):
        n_val = int(n_jobs)
        if n_val == -1 or n_val >= 1:
            return n_val
        raise InputError(f"n_jobs must be a positive integer, -1, 'auto' or 'max', got {n_jobs!r}.")
    raise InputError(f"n_jobs must be a positive integer, -1, 'auto' or 'max', got {n_jobs!r}.")


def _reraise_with_case_index(exc: Exception, idx: int) -> None:
    """Re-raise *exc* with ``cases[idx]`` prepended to its message."""
    prefix = f"cases[{idx}]: "
    msg = str(exc)
    if msg.startswith(prefix):
        raise exc
    try:
        new_exc = type(exc)(f"{prefix}{msg}")
    except TypeError:
        raise RuntimeError(f"{prefix}{type(exc).__name__}: {msg}") from exc
    raise new_exc from exc


def _validate_batch_cases(
    cases: Any,
    *,
    allowed_keys: frozenset[str],
    shared_keys: frozenset[str],
    caller: str,
) -> list[dict[str, Any]]:
    """Validate *cases* as a non-empty sequence of mappings with per-case keys only."""
    if isinstance(cases, (str, bytes, Mapping)) or not isinstance(cases, Sequence):
        raise InputError(
            f"{caller}: cases must be a non-empty sequence of case dicts, got {type(cases).__name__}."
        )
    if len(cases) == 0:
        raise InputError(f"{caller}: cases must not be empty.")
    validated: list[dict[str, Any]] = []
    allowed_txt = ", ".join(sorted(allowed_keys))
    for idx, item in enumerate(cases):
        if not isinstance(item, Mapping):
            raise InputError(f"cases[{idx}] must be a mapping of per-case keywords, got {type(item).__name__}.")
        case_dict: dict[str, Any] = {}
        for key, val in item.items():
            if not isinstance(key, str):
                raise InputError(f"cases[{idx}]: case keys must be strings, got {key!r}.")
            if key in shared_keys:
                raise InputError(
                    f"cases[{idx}]: {key!r} is a shared argument of {caller}, not a per-case key. "
                    "Pass it at the top level."
                )
            if key not in allowed_keys:
                raise InputError(
                    f"cases[{idx}]: unknown key {key!r}. Allowed per-case keys: {allowed_txt}."
                )
            case_dict[key] = val
        try:
            _validate_profile_drag(case_dict.get("profile_drag", False))
            _validate_initial_wake_args(
                case_dict.get("initial_wake", "impulsive"),
                case_dict.get("initial_wake_length", None),
            )
        except Exception as exc:
            _reraise_with_case_index(exc, idx)
        validated.append(case_dict)
    return validated


def _uses_panels(settings, resolution, polars=None, dynamic_stall=None):
    """Reject options that do not apply to the selected solver."""
    if settings is not None and str(settings.solver_type).lower() in ("panel3d", "3dp"):
        if polars is not None or dynamic_stall is not None:
            raise InputError("polars and dynamic_stall apply only to the vortex lattice.")
        return True
    if resolution != 1.0 or isinstance(resolution, (bool, np.bool_)):
        raise InputError("resolution is available only for solver_type='panel3d'.")
    if dynamic_stall is not None:
        from ventorum.unsteady.dynamic_stall import _validate_model

        _validate_model(polars, dynamic_stall)
    return False


def _history_section_inputs(resp, lattice, condition):
    """Use the solved viscous angles [rad] or the original linear reconstruction. Add the slits at the joints."""
    if resp.viscous_alpha is not None:
        return dict(alpha_eff=resp.viscous_alpha, airfoils=resp.viscous_airfoils, viscous=True, joint_slits=resp.joint_slits)
    alpha = lattice.alpha_L0 + resp.local_cl / (
        np.maximum(lattice.a0, 1e-9) / prandtl_glauert_beta([condition])[0]
    )
    return dict(alpha_eff=alpha, airfoils=lattice.airfoils, joint_slits=resp.joint_slits)


def _mean_state_trust(base: SolverResult, resp: Any) -> TrustScore | None:
    """Return the steady trust that an unsteady run of the lattice starts from.

    This is the trust of the steady solve *base* without the section polars.
    When strips of the march *resp* read their polar at their height above the
    ground, the ground text and the thick-wing ground rule are those of the
    coupled steady state (:func:`ventorum.core.trust._coupled_ground_trust`).
    """
    trust = base.totals.trust
    if trust is None or resp.viscous_height is None or not np.any(resp.viscous_height):
        return trust
    from ventorum.core.trust import _coupled_ground_trust
    from ventorum.solvers.lattice_base import _ground_chord, _thick_wing_input

    totals, lattice = base.totals, base.details["lattice"]
    h_over_c = base.details["h_min"] / _ground_chord(lattice)
    thick = _thick_wing_input(lattice, base.details["ground"], h_over_c, totals, base.b_ref, resp.viscous_height)
    return _coupled_ground_trust(trust, h_over_c, thick, resp.viscous_height, totals.CL, totals.CDi, totals.CD_total)


def _add_viscous_notes(
    trust: TrustScore | None, trust_notes: list[str], notes: list[str], base_totals: Any = None,
    peak_local_mach: float = 0.0,
) -> None:
    """Include the strip diagnostics in the history and the trust report.

    A strip solve that did not converge gets the numerical penalty of a
    steady viscous coupling that did not converge. The penalty applies
    once. ``base_totals`` gives the CL [-] and drag [-] of the error bands.
    When the low-Mach stall model reports a peak local Mach number
    ``peak_local_mach`` [-] above 0.3, the compressibility factor gets
    the penalty of the steady local-Mach envelope rule.
    """
    from ventorum.core.trust import NOT_CONVERGED_PENALTY, _compressibility_penalty, _rated_bands
    from ventorum.unsteady.dynamic_stall import LOCAL_MACH_NOTE, NOT_CONVERGED_NOTE

    for note in notes:
        if note not in trust_notes:
            trust_notes.append(note)
        if trust is not None and note not in trust.warnings:
            trust.warnings.append(note)
    if trust is None:
        return
    changed = False
    if any(note.startswith(LOCAL_MACH_NOTE) for note in notes):
        # Use the larger value, as the steady rule does for the local Mach number.
        penalty = _compressibility_penalty(float(peak_local_mach))
        if penalty > trust.factors.get("compressibility", 0.0):
            trust.factors["compressibility"] = penalty
            changed = True
    # The steady rule adds the penalty once for a solve that did not converge.
    applied = any("did not converge to the specified tolerance" in w for w in trust.warnings)
    if any(note.startswith(NOT_CONVERGED_NOTE) for note in notes) and not applied:
        trust.factors["numerical"] = trust.factors.get("numerical", 0.0) + NOT_CONVERGED_PENALTY
        changed = True
    if not changed:
        return
    trust.score, trust.rating = _later_score(trust, trust.factors)
    if base_totals is not None:
        trust.uncertainty_CL, trust.uncertainty_CDi, trust.uncertainty_LD = _rated_bands(
            float(base_totals.CL), float(base_totals.CDi),
            getattr(base_totals, "CD_total", None), float(trust.score), trust._drag_limited, trust._lift_effect)


def _pack_panel_fields(result, out):
    """Keep the lattice payload unchanged. Add full panel fields on request."""
    if result.solver_type == "panel3d":
        out["solver_type"] = result.solver_type
        if result.store == "strengths":
            for key in ("mu_body", "sigma_body", "cp", "mu_wake", "wake_corners"):
                out[key] = _pack_nd(getattr(result, key))


def _prepare_setup(
    geometry: Aircraft | LiftingSurface,
    condition: FlightCondition,
    settings: SolverSettings | None,
    *,
    caller: str,
) -> tuple[Aircraft, SolverSettings, Any, dict[str, Any], np.ndarray, Any, Any]:
    """Validate inputs and build the VLM lattice and ground plane without a solve."""
    from ventorum.geometry import lattice_cache
    from ventorum.solvers.factory import make_solver, resolve_solver_type
    from ventorum.utils.deprecation import canonical_settings
    from ventorum.utils.validation import (
        validate_aircraft,
        validate_flight_condition,
        validate_solver_settings,
    )

    ac = Aircraft(name="SingleWing", surfaces=[geometry]) if isinstance(geometry, LiftingSurface) else geometry
    ac = ac.clone()
    sett = SolverSettings() if settings is None else settings.clone()
    sett = canonical_settings(sett)
    validate_solver_settings(sett)
    canonical = resolve_solver_type(sett.solver_type)
    if canonical != "vlm":
        raise InputError(
            f"{caller} supports solver_type='vlm', 'auto' or 'panel3d', got {sett.solver_type!r}."
        )

    _check_incompressible_mach(condition)
    validate_flight_condition(condition)
    _check_no_steady_rates(condition, caller)
    validate_aircraft(ac)

    solver = make_solver("vlm")
    fp = lattice_cache.surfaces_fingerprint(ac)
    geo = lattice_cache.geometry_info(fp, ac)
    ac.compute_reference_values(auto=geo["auto_ref"])
    rp = np.asarray(ac.moment_reference(), dtype=np.float64)

    lattice = solver.build(ac, sett, condition, None, rp, fingerprint=fp)
    ground = ground_plane_from_condition(lattice, condition, rp)
    return ac, sett, solver, geo, rp, lattice, ground


def _solve_steady_base(
    solver: Any,
    lattice: Any,
    condition: FlightCondition,
    sett: SolverSettings,
    ac: Aircraft,
    rp: np.ndarray,
    main_surface: Any,
) -> tuple[SolverResult, SolverSettings]:
    """Run the steady VLM base solve on *lattice* to preserve steady trust metadata.

    The solve is incompressible like the vortex-ring march: a stated Mach
    number [-] does not apply a correction. The result keeps *condition*
    and the trust notes of its stated Mach number.
    """
    fixed_sett = sett.clone()
    fixed_sett.n_chord = int(lattice.n_chord)
    with kernel_cache_scope(lattice):
        base = solver.solve_batch(
            lattice,
            [_incompressible_condition(condition)],
            fixed_sett,
            float(ac.S_ref),
            float(ac.b_ref),
            float(ac.c_ref),
            ref_point=rp,
            main_surface=main_surface,
            continuation=False,
        )[0]
    _keep_stated_mach_trust(base, condition)
    return base, fixed_sett


def _drag_ratio_fn(
    solver: Any,
    ac: Aircraft,
    sett: SolverSettings,
    condition: FlightCondition,
    rp: np.ndarray,
    main_surface: Any,
    base: SolverResult,
) -> Callable[[dict[str, float]], np.ndarray]:
    """Return ``f(controls0)`` -> |W| / |U| [-] of each strip in the steady state of a march.

    ``controls0`` maps a control name to its deflection [rad] at t = 0. A
    deflection that differs from the built one is solved with a steady lattice
    with that deflection, so a commanded and a built control give the same
    profile drag (:func:`ventorum.aero.drag_speed.speed_ratio`).
    """
    built = [(cs.name, float(cs.deflection)) for surf in ac.surfaces for cs in getattr(surf, "controls", None) or []]

    def ratio(controls0: dict[str, float]) -> np.ndarray:
        changed = {name: float(value) for name, value in controls0.items()
                   if any(n == name and float(value) != d for n, d in built)}
        if not changed:
            return speed_ratio(base)
        ac_t0 = ac.clone()
        for surf in ac_t0.surfaces:
            for cs in getattr(surf, "controls", None) or []:
                if cs.name in changed:
                    cs.deflection = changed[cs.name]
        lattice_t0 = solver.build(ac_t0, sett, condition, None, rp)
        base_t0, _ = _solve_steady_base(solver, lattice_t0, condition, sett, ac, rp, main_surface)
        return speed_ratio(base_t0)

    return ratio


def _steady_moment_coefficients(
    result: SolverResult, condition: FlightCondition, ac: Aircraft, rp: np.ndarray,
    *, profile_drag: bool = False,
) -> tuple[float, float, float]:
    """Return the steady body moment coefficients [-] for the march.

    Unless *profile_drag* is on, remove its moment about *rp* [m] for every
    reference point, so that the moment and the induced-drag force
    describe one load. Keep the section pitching couples. The mean
    body rates are zero, so all strips use the free-stream direction.
    """
    t = result.totals
    if profile_drag or t.CDp is None:
        return float(t.Cl), float(t.Cm), float(t.Cn)
    lattice = result.details["lattice"]
    cd = np.concatenate([span.Cd_profile for span in result.spanwise])
    direction = freestream_direction(condition.alpha, condition.beta)
    # Divide out the common dynamic pressure. Roll and yaw have the
    # opposite signs in geometry and flight-dynamics body axes.
    # The loads take each strip at its local speed (aero.drag_speed).
    drag = (lattice.chord * lattice.width * cd * speed_ratio(result)**2)[:, None] * direction
    mx, my, mz = np.sum(np.cross(lattice.qc_mid - rp, drag), axis=0) / ac.S_ref
    return float(t.Cl + mx / ac.b_ref), float(t.Cm - my / ac.c_ref), float(t.Cn + mz / ac.b_ref)


def _default_dt_for_lattice(lattice: Any, V_inf: float) -> float:
    """Return the default convective time step ``dx_TE_mean / V_inf`` [s] for *lattice*."""
    n_c = int(lattice.n_chord)
    n_s = int(lattice.n_strips)
    te_idx = np.arange(n_s, dtype=np.int64) * n_c + (n_c - 1)
    dx_te = np.asarray(lattice.panel_length[te_idx], dtype=np.float64)
    w = np.asarray(lattice.width, dtype=np.float64)
    dx_te_mean = float(np.sum(w * dx_te) / np.sum(w))
    return dx_te_mean / float(V_inf)


def _initial_wake_note(
    initial_wake: str,
    n_initial_wake: int,
    initial_wake_length: float | None,
) -> str:
    """Return a note stating the initial wake type of the time-domain march."""
    if initial_wake == "steady":
        assert initial_wake_length is not None
        return (
            f"Initial wake: steady start with {int(n_initial_wake)} initial wake row(s) "
            f"(length L0 = {float(initial_wake_length):.6g} m)."
        )
    return "Initial wake: impulsive start (no wake rows at t = 0)."


def _device_execution_notes(
    device: str,
    precision: str,
    solver_notes: Sequence[str] = (),
) -> list[str]:
    """Return execution-device notes for the time-domain vortex-ring march."""
    if device == "gpu":
        return [f"Time-domain vortex-ring marching ran on the GPU in {precision}."]
    if any("GPU unavailable" in note or "GPU out of memory" in note for note in solver_notes):
        return []
    return [f"Time-domain vortex-ring marching ran on the CPU in {precision}."]


@dataclass
class TimeResponseResult:
    """Result of :func:`time_response`.

    Force coefficients ``(CL, CD, CY)`` are along the mean wind axes (lift,
    free stream, side). Moment coefficients ``(Cl, Cm, Cn)`` are in body axes
    of the mean state (``Cl > 0`` right wing down, ``Cm > 0`` nose up,
    ``Cn > 0`` nose right) about the instantaneous reference point. All
    coefficients are normalised by the nominal ``V_inf`` [m/s] and ``rho``
    [kg/m^3] of the mean flight condition.

    Attributes
    ----------
    time : numpy.ndarray
        Time instants ``t[n] = n * dt`` [s], shape ``(n_steps + 1,)``.
    s : numpy.ndarray
        Nondimensional distance travelled in semichords
        ``2 * V_inf * t / c_ref`` [-], shape ``(n_steps + 1,)``.
    x, y, z : numpy.ndarray
        Prescribed rigid-body translations of ``ref_point`` along mean-flight
        axes ``(e_x, e_y, e_z)`` [m], shape ``(n_steps + 1,)``.
    roll, pitch, yaw : numpy.ndarray
        Prescribed rigid-body 3-2-1 Euler rotations about ``ref_point`` [rad]
        (AVL signs), shape ``(n_steps + 1,)``.
    x_dot, y_dot, z_dot : numpy.ndarray
        Time derivatives of ``(x, y, z)`` [m/s], shape ``(n_steps + 1,)``.
    roll_dot, pitch_dot, yaw_dot : numpy.ndarray
        Time derivatives of ``(roll, pitch, yaw)`` [rad/s], shape
        ``(n_steps + 1,)``.
    controls : dict[str, numpy.ndarray]
        Prescribed control-surface deflection histories [rad], each of shape
        ``(n_steps + 1,)``.
    controls_dot : dict[str, numpy.ndarray]
        Time derivatives of control-surface deflections [rad/s], each of shape
        ``(n_steps + 1,)``.
    gust_velocity : numpy.ndarray
        Gust velocity at the instantaneous reference point in geometry axes
        [m/s], shape ``(n_steps + 1, 3)``.
    CL, CD, CY : numpy.ndarray
        Force coefficients along mean wind axes [-], shape ``(n_steps + 1,)``.
    Cl, Cm, Cn : numpy.ndarray
        Moment coefficients in body axes of the mean state [-], shape
        ``(n_steps + 1,)``.
    strip_cl : numpy.ndarray
        Per-strip section lift coefficient per step [-], shape
        ``(n_steps + 1, n_strips)``.
    gamma_bound : numpy.ndarray or None
        Bound vortex-ring circulations at the last step [m^2/s], shape
        ``(n_panels,)`` when ``store="strengths"``, else None.
    gamma_wake : numpy.ndarray or None
        Wake vortex-ring circulations at the last step [m^2/s], shape
        ``(n_wake, n_strips)`` (``n_wake`` is ``n_steps`` plus the
        rows of a steady starting wake when ``initial_wake="steady"``) when ``store="strengths"``, else None.
    wake_corners : numpy.ndarray or None
        Wake corner coordinates at the last step [m], shape
        ``(n_wake, n_strips, 4, 3)`` when ``store="strengths"``, else None.
    store : str
        Storage mode used: ``"loads"`` or ``"strengths"``.
    dt : float
        Time step [s].
    dt_default : float
        Default step [s] from the mean panel length or the lattice trailing edge.
    dx_w : float
        Wake row convective length ``V_inf * dt`` [m].
    dx_te_mean : float
        Strip-width-weighted mean trailing-edge panel length [m].
    n_steps : int
        Number of time steps marched [-].
    n_panels : int
        Number of bound rings or full body panels [-].
    n_strips : int
        Number of spanwise strips [-].
    n_chord : int
        Number of chordwise panels per strip [-].
    in_ground_effect : bool
        True when solved over a flat ground plane.
    h_m : float or None
        Height of ``ref_point`` above the ground [m], or None in free air.
    S_ref : float
        Reference area [m^2].
    b_ref : float
        Reference span [m].
    c_ref : float
        Reference chord [m].
    ref_point : numpy.ndarray
        Mean moment reference point [m], shape ``(3,)``.
    V_inf : float
        Nominal free-stream speed of the mean flight condition [m/s].
    rho : float
        Nominal air density of the mean flight condition [kg/m^3].
    base : SolverResult
        Steady result of the mean state with the selected solver.
        The lattice reference excludes the optional strip correction.
    trust : TrustScore or None
        Mean-state trust with the warnings from the stored history.
    peak_local_mach : float
        Peak onset Mach number [-] over all surface control points and
        stored steps. Includes gust and motion. Excludes induced velocity.
    peak_local_mach_time : float
        First time [s] of the peak local onset Mach number.
    trust_notes : list[str]
        Unsteady trust warnings and notes triggered for this run.
    notes : list[str]
        Solver, device, gust and trust notes.
    device : str
        Execution device of the time march (``"cpu"`` or ``"gpu"``).
    precision : str
        Floating-point precision of the time march (``"float64"`` or
        ``"float32"``).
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
    gust_velocity: np.ndarray
    CL: np.ndarray
    CD: np.ndarray
    CY: np.ndarray
    Cl: np.ndarray
    Cm: np.ndarray
    Cn: np.ndarray
    strip_cl: np.ndarray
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
            "gust_velocity": _pack_nd(self.gust_velocity),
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


@dataclass
class IndicialResult:
    """Result of :func:`indicial_response`.

    All six aerodynamic coefficient histories and ``strip_cl`` are divided by
    the step ``amplitude`` and reported per unit step [1/rad] (per radian of
    incidence step for ``kind="alpha"``, per unit ``w_g / V_inf`` for
    ``kind="gust"``, and per radian of control deflection for
    ``kind="control"``).

    Attributes
    ----------
    kind : str
        Indicial response kind: ``"alpha"`` (Wagner), ``"gust"`` (Kussner), or
        ``"control"`` (control-surface step).
    s : numpy.ndarray
        Nondimensional distance travelled in semichords
        ``2 * V_inf * t / c_ref`` [-], shape ``(n_steps + 1,)``.
    time : numpy.ndarray
        Physical time instants ``t`` [s], shape ``(n_steps + 1,)``.
    amplitude : float
        Step amplitude used [rad] (or [-] for ``w_g / V_inf``).
    control : str or None
        Named control surface when ``kind="control"``, else None.
    CL, CD, CY : numpy.ndarray
        Force-coefficient indicial responses per unit step [1/rad], shape
        ``(n_steps + 1,)``.
    Cl, Cm, Cn : numpy.ndarray
        Moment-coefficient indicial responses per unit step [1/rad] in mean
        body axes, shape ``(n_steps + 1,)``.
    strip_cl : numpy.ndarray
        Per-strip section lift indicial response per unit step [1/rad], shape
        ``(n_steps + 1, n_strips)``.
    steady : dict[str, float] or None
        Steady final derivatives ``{CL, CD, CY, Cl, Cm, Cn}`` [1/rad] from the
        selected steady solver for ``kind="alpha"`` and
        ``kind="control"``; None for ``kind="gust"``. For ``kind="alpha"``
        they are the long-time limit of the step: the same onset at fixed
        geometry (and fixed ground), forces on the mean wind axes. With
        *polars* they give the uncorrected lattice reference only.
    dt : float
        Time step [s].
    n_steps : int
        Number of time steps marched [-].
    n_panels : int
        Number of bound rings or full body panels [-].
    n_strips : int
        Number of spanwise strips [-].
    n_chord : int
        Number of chordwise panels per strip [-].
    in_ground_effect : bool
        True when solved over a flat ground plane.
    h_m : float or None
        Height of ``ref_point`` above the ground [m], or None in free air.
    S_ref : float
        Reference area [m^2].
    b_ref : float
        Reference span [m].
    c_ref : float
        Reference chord [m].
    ref_point : numpy.ndarray
        Moment reference point [m], shape ``(3,)``.
    base : SolverResult
        Steady result of the mean state with the selected solver.
        The lattice reference excludes the optional strip correction.
    trust : TrustScore or None
        Mean-state trust with warnings from the physical step before normalisation.
    peak_local_mach : float
        Peak onset Mach number [-] of the physical step before normalisation,
        over all collocation points. Includes gust and motion.
        Excludes induced velocity.
    peak_local_mach_time : float
        First time [s] of the peak local onset Mach number.
    trust_notes : list[str]
        Unsteady trust warnings and notes triggered for this run.
    notes : list[str]
        Solver, device, gust and trust notes.
    device : str
        Execution device (``"cpu"`` or ``"gpu"``).
    precision : str
        Floating-point precision (``"float64"`` or ``"float32"``).
    solver_type : str
        Aerodynamic method, "vlm" or "panel3d".
    """

    kind: str
    s: np.ndarray
    time: np.ndarray
    amplitude: float
    control: str | None
    CL: np.ndarray
    CD: np.ndarray
    CY: np.ndarray
    Cl: np.ndarray
    Cm: np.ndarray
    Cn: np.ndarray
    strip_cl: np.ndarray
    steady: dict[str, float] | None
    dt: float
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
    base: SolverResult
    trust: TrustScore | None
    trust_notes: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    device: str = "cpu"
    precision: str = "float64"
    peak_local_mach: float = 0.0
    peak_local_mach_time: float = 0.0
    solver_type: str = "vlm"

    def to_dict(self) -> dict[str, Any]:
        """Return a strict JSON-compatible dictionary of the result."""
        return {
            **({"solver_type": self.solver_type} if self.solver_type == "panel3d" else {}),
            "kind": self.kind,
            "s": _pack_1d(self.s),
            "time": _pack_1d(self.time),
            "amplitude": _json_float(self.amplitude),
            "control": self.control,
            "CL": _pack_1d(self.CL),
            "CD": _pack_1d(self.CD),
            "CY": _pack_1d(self.CY),
            "Cl": _pack_1d(self.Cl),
            "Cm": _pack_1d(self.Cm),
            "Cn": _pack_1d(self.Cn),
            "strip_cl": _pack_nd(self.strip_cl),
            "steady": None if self.steady is None else {k: _json_float(v) for k, v in self.steady.items()},
            "dt_s": _json_float(self.dt),
            "n_steps": int(self.n_steps),
            "in_ground_effect": bool(self.in_ground_effect),
            "h_m": None if self.h_m is None else _json_float(self.h_m),
            "S_ref_m2": _json_float(self.S_ref),
            "b_ref_m": _json_float(self.b_ref),
            "c_ref_m": _json_float(self.c_ref),
            "ref_point_m": _pack_1d(self.ref_point),
            "mesh": {
                "n_panels": int(self.n_panels),
                "n_strips": int(self.n_strips),
                "n_chord": int(self.n_chord),
            },
            "device": str(self.device),
            "precision": str(self.precision),
            "trust": _pack_trust(self.trust),
            "peak_local_mach": float(self.peak_local_mach),
            "peak_local_mach_time": float(self.peak_local_mach_time),
            "trust_notes": list(self.trust_notes),
            "notes": list(self.notes),
        }


def _build_time_response_result(
    resp: Any,
    *,
    lattice: Any,
    condition: FlightCondition,
    ac: Aircraft,
    rp: np.ndarray,
    ground: Any,
    base: SolverResult,
    store: str,
) -> TimeResponseResult:
    """Build a :class:`TimeResponseResult` from a solved time-domain march."""
    te_idx = np.arange(resp.n_strips, dtype=np.int64) * resp.n_chord + (resp.n_chord - 1)
    dx_te = np.asarray(lattice.panel_length[te_idx], dtype=np.float64)
    dx_te_ratio = dx_te / resp.dx_w
    trust, trust_notes = _build_unsteady_trust(
        _mean_state_trust(base, resp),
        n_chord=resp.n_chord,
        dx_te_ratio=dx_te_ratio,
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
    ]
    notes.extend(_device_execution_notes(resp.device, resp.precision, resp.notes))
    notes.extend(trust_notes)
    for note in resp.notes:
        if note not in notes:
            notes.append(note)
        if trust is not None and note not in trust.warnings:
            trust.warnings.append(note)

    s_arr = (2.0 * float(condition.V_inf) / float(ac.c_ref)) * resp.time
    keep_str = store == "strengths"

    return TimeResponseResult(
        time=resp.time,
        s=s_arr,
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
        gust_velocity=resp.gust_velocity,
        CL=resp.CL,
        CD=resp.CD,
        CY=resp.CY,
        Cl=resp.Cl,
        Cm=resp.Cm,
        Cn=resp.Cn,
        strip_cl=resp.strip_cl,
        gamma_bound=resp.gamma_bound if keep_str else None,
        gamma_wake=resp.gamma_wake if keep_str else None,
        wake_corners=resp.wake_corners if keep_str else None,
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


def time_response(
    geometry: Aircraft | LiftingSurface,
    condition: FlightCondition,
    settings: SolverSettings | None = None,
    *,
    t_end: float | None = None,
    n_steps: int | None = None,
    dt: float | None = None,
    resolution: float = 1.0,
    motion: Mapping[str, Sequence[float] | np.ndarray | Callable[[float], float]] | None = None,
    controls: Mapping[str, Sequence[float] | np.ndarray | Callable[[float], float]] | None = None,
    gust: Callable[[np.ndarray, float], np.ndarray] | None = None,
    store: str = "loads",
    initial_wake: str = "impulsive",
    initial_wake_length: float | None = None,
    profile_drag: bool = False,
    polars: Any = None,
    dynamic_stall: GomanKhrabrov | ShengGalbraithCoton | None = None,
    estimate_only: bool = False,
    progress: bool | Callable[[int, int], None] = False,
) -> TimeResponseResult | int:
    """Compute the prescribed-wake response of a lattice or closed panel mesh.

    Marches a lifting surface or aircraft in incompressible flow (Mach <= 0.3)
    in free air or over a flat ground plane (``condition.h`` set), with
    optional six-axis prescribed motion, moving control surfaces and convected
    gust or wind-shear fields. Coefficients ``(CL, CD, CY)`` (mean wind axes)
    and ``(Cl, Cm, Cn)`` (mean body axes) use the nominal ``V_inf`` [m/s] and
    ``rho`` [kg/m^3] of *condition*.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        Geometry to analyse. It is not modified. Rotations and moments are
        about ``Aircraft.ref_point`` [m] (default the origin).
    condition : FlightCondition
        Mean flight state: ``V_inf`` [m/s], ``rho`` [kg/m^3], ``alpha`` [rad],
        ``beta`` [rad], ``phi`` [rad], and optional ground height ``h`` [m].
        Must satisfy Mach <= 0.3. The body rates ``p``, ``q``, ``r`` must be 0.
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
    t_end : float or None, optional
        End time [s] (must be ``> 0``). Give exactly one of *t_end* or
        *n_steps*.
    n_steps : int or None, optional
        Number of time steps to march (integer ``>= 1``). Give exactly one of
        *t_end* or *n_steps*.
    dt : float or None, optional
        Time step [s] (must be ``> 0``). None uses the solver default
        ``dx_TE / V_inf`` for VLM or the mean panel step [s] for panel3d.
    motion : mapping of str to array or callable, or None, optional
        Prescribed six-axis rigid-body displacements of ``ref_point``:
        ``'x'``, ``'y'``, ``'z'`` [m] along mean-flight axes and ``'roll'``,
        ``'pitch'``, ``'yaw'`` [rad] (3-2-1 sequence, AVL signs). Each entry
        is a 1-D array of length ``n_steps + 1`` or a callable of time ``t``
        [s].
    controls : mapping of str to array or callable, or None, optional
        Prescribed control-surface deflection histories [rad], keyed by
        ``ControlSurface.name``. Each entry is a 1-D array of length
        ``n_steps + 1`` or a callable of time ``t`` [s].
    gust : callable or None, optional
        Gust velocity field ``gust(points, t) -> velocities`` where *points*
        has shape ``(n, 3)`` [m] in geometry axes and the return value has
        shape ``(n, 3)`` [m/s] (see :mod:`ventorum.unsteady.gusts`). On the
        GPU, a gust callable is evaluated on the host at every step and its
        velocities are copied to the device, so it adds a host cost per step.
    store : {'loads', 'strengths'}, optional
        ``"loads"`` (default) stores time histories and ``strip_cl`` only.
        ``"strengths"`` also stores final ``gamma_bound`` [m^2/s],
        ``gamma_wake`` [m^2/s] and ``wake_corners`` [m]. The panel solver
        stores ``mu_body``, ``mu_wake`` [m^2/s], ``sigma_body`` [m/s]
        and ``cp`` [-] in place of the two circulation fields.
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
        For VLM, include quasi-steady strip drag from the section polars and its
        moment about the moving reference point. Default False.
    polars : airfoil, PolarTable, SectionPolarSource, dict or None, optional
        Use section polars as in :func:`ventorum.viscous.alpha_correction.solve_viscous`
        to correct the lattice circulation. Include profile drag once, regardless
        of *profile_drag*. None keeps the original lattice march.
    dynamic_stall : GomanKhrabrov, ShengGalbraithCoton or None, optional
        Apply the separation lag to the lattice section data. Requires
        *polars*. None uses the static curve. The panel march refuses
        both *polars* and *dynamic_stall*.
    estimate_only : bool, optional
        Return the agent work estimate in equivalent kernel pair evaluations
        [-] without a solve. Check *motion*, *controls*, *gust* and the wake
        memory limit as the march does, but do not call a callable or check
        the ground clearance of the flight path.
    progress : bool or callable, optional
        Call ``progress(completed, total)`` after each step. Exclude the
        initial sample at 0 s. True prints and flushes one line on stderr
        per step. The default is False.

    Returns
    -------
    TimeResponseResult
        Time histories of motion, controls, gust velocity at ``ref_point``,
        aerodynamic coefficients, trust metadata and diagnostic notes.
    int
        Estimated work [-] if ``estimate_only=True``.

    Raises
    ------
    InputError
        If both or neither of *t_end* and *n_steps* are given; if *dt*,
        *store*, *motion*, *controls* or *gust* are invalid; if
        the solver is unsupported; if Mach > 0.3; or if the wing, a
        deflected flap or a vortex ring corner (the ring lattice extends aft
        of the trailing edge) reaches or crosses the ground plane at any step.
    GroundStrikeError
        If the mean geometry touches or crosses the ground plane when
        ``condition.h`` is set.
    """
    _check_unsteady_bodies(geometry)
    _validate_run_options(estimate_only, progress)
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
            estimate_only=estimate_only, progress=progress,
        )

    ac, sett, solver, geo, rp, lattice, ground = _prepare_setup(
        geometry, condition, settings, caller="time_response",
    )

    dt_default = _default_dt_for_lattice(lattice, float(condition.V_inf))
    dt_eff = dt_default if dt_val is None else dt_val
    if n_steps_val is None:
        assert t_end_val is not None
        n_steps_val = max(1, int(math.ceil(t_end_val / dt_eff - 1.0e-12)))

    if estimate_only:
        from ventorum.agent.tools import _time_march_work

        # Refuse the inputs that the march refuses before its first step,
        # without a call to a motion, control or gust callable.
        _check_prescribed_inputs(lattice, motion=motion, controls=controls, gust=gust, n_pts=n_steps_val + 1)
        _, n_initial_wake, _ = _resolve_initial_wake(
            initial_wake, initial_wake_length, c_ref=float(ac.c_ref), b_ref=float(ac.b_ref),
            dx_w=float(condition.V_inf) * dt_eff,
        )
        _check_wake_memory(n_initial_wake + n_steps_val, int(lattice.n_strips), dt_eff, gust is not None)
        sett.n_chord = int(lattice.n_chord)
        return _time_march_work(
            ac, sett, condition, n_steps=n_steps_val, t_end_s=None, dt_s=dt_eff,
            initial_wake=initial_wake, initial_wake_length_m=initial_wake_length,
        )

    base, _ = _solve_steady_base(solver, lattice, condition, sett, ac, rp, geo["main"])
    resp = _solve_time_rings(
        lattice,
        condition,
        S_ref=float(ac.S_ref),
        b_ref=float(ac.b_ref),
        c_ref=float(ac.c_ref),
        ref_point=rp,
        motion=motion,
        controls=controls,
        gust=gust,
        n_steps=n_steps_val,
        dt=dt_val,
        ground=ground,
        wake_alignment=sett.wake_alignment,
        initial_wake=initial_wake,
        initial_wake_length=initial_wake_length,
        profile_drag=profile_drag,
        aircraft=ac if polars is not None else None,
        polars=polars,
        dynamic_stall=dynamic_stall,
        drag_ratio=_drag_ratio_fn(solver, ac, sett, condition, rp, geo["main"], base),
        progress=_progress_callback(progress, "step", n_steps_val),
    )

    return _build_time_response_result(
        resp,
        lattice=lattice,
        condition=condition,
        ac=ac,
        rp=rp,
        ground=ground,
        base=base,
        store=store,
    )


def time_response_batch(
    geometry: Aircraft | LiftingSurface,
    condition: FlightCondition,
    settings: SolverSettings | None = None,
    *,
    cases: Sequence[Mapping[str, Any]],
    t_end: float | None = None,
    n_steps: int | None = None,
    dt: float | None = None,
    resolution: float = 1.0,
    store: str = "loads",
    polars: Any = None,
    dynamic_stall: GomanKhrabrov | ShengGalbraithCoton | None = None,
    n_jobs: int | str | None = "auto",
) -> list[TimeResponseResult]:
    """Run many time-domain response cases of one aircraft and return results in case order.

    Build the lattice once or a separate panel mesh per case. Run
    each case through the same solver path as :func:`time_response`. Each
    result equals the corresponding single :func:`time_response` call bit for
    bit.

    On the CPU, cases run in parallel worker threads with the two-level
    parallel plan of :mod:`ventorum.utils.parallel` (cases across workers and
    kernel threads per case from the plan). Because workers are threads,
    unpicklable Python callables in *cases* (``motion``, ``controls``,
    ``gust``) work without pickling. When the GPU device is active for VLM
    or the panel method, cases run one after another on the GPU.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        Shared geometry to analyse. It is not modified. Rotations and moments
        are about ``Aircraft.ref_point`` [m] (default the origin).
    condition : FlightCondition
        Shared mean flight state: ``V_inf`` [m/s], ``rho`` [kg/m^3],
        ``alpha`` [rad], ``beta`` [rad], ``phi`` [rad], and optional ground
        height ``h`` [m]. Must satisfy Mach <= 0.3 with zero steady body rates.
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
        per-case keywords of :func:`time_response`: ``motion`` [m, rad],
        ``controls`` [rad], ``gust`` [m/s], ``initial_wake`` (``"impulsive"``
        or ``"steady"``), ``initial_wake_length`` [m] and ``profile_drag``
        (default False). An empty dict runs
        the unperturbed mean state. Unknown keys or shared keys inside a case
        raise :class:`InputError`.
    t_end : float or None, optional
        Shared end time [s] (must be ``> 0``). Give exactly one of *t_end* or
        *n_steps*.
    n_steps : int or None, optional
        Shared number of time steps to march (integer ``>= 1``). Give exactly
        one of *t_end* or *n_steps*.
    dt : float or None, optional
        Shared time step [s] (must be ``> 0``). None uses the solver default
        ``dx_TE / V_inf`` for VLM or the mean panel step [s] for panel3d.
    store : {'loads', 'strengths'}, optional
        Shared storage mode: ``"loads"`` (default) or ``"strengths"``.
    polars : airfoil, PolarTable, SectionPolarSource, dict or None, optional
        Shared section polars as in :func:`time_response`. Lattice only.
    dynamic_stall : GomanKhrabrov, ShengGalbraithCoton or None, optional
        Shared lattice separation model. Requires *polars*. Each case
        has its own state. The panel march refuses both inputs.
    n_jobs : int, str or None, optional
        Parallel worker count on the CPU (``"auto"``, ``"max"``, ``-1``, or a
        positive integer; see :func:`ventorum.utils.parallel.plan_parallel`).
        Ignored on the GPU, where cases run one after another.

    Returns
    -------
    list of TimeResponseResult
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
    n_jobs_val = _validate_n_jobs(n_jobs)
    case_list = _validate_batch_cases(
        cases,
        allowed_keys=_TIME_RESPONSE_CASE_KEYS,
        shared_keys=_TIME_RESPONSE_SHARED_KEYS,
        caller="time_response_batch",
    )

    if _uses_panels(settings, resolution, polars, dynamic_stall):
        from ventorum.unsteady._panel import panel_batch

        return panel_batch(
            time_response, geometry, condition, settings, case_list, n_jobs_val, resolution=resolution,
            n_steps=n_steps_val, t_end=t_end_val, dt=dt_val, store=store,
        )

    ac, sett, solver, geo, rp, lattice, ground = _prepare_setup(
        geometry, condition, settings, caller="time_response_batch",
    )

    dt_default = _default_dt_for_lattice(lattice, float(condition.V_inf))
    dt_eff = dt_default if dt_val is None else dt_val
    if n_steps_val is None:
        assert t_end_val is not None
        n_steps_val = max(1, int(math.ceil(t_end_val / dt_eff - 1.0e-12)))

    base, _ = _solve_steady_base(solver, lattice, condition, sett, ac, rp, geo["main"])
    drag_ratio = _drag_ratio_fn(solver, ac, sett, condition, rp, geo["main"], base)
    device, _, _ = _select_time_device(
        n_steps_val, int(lattice.n_panels), int(lattice.n_strips), ground is not None,
    )

    def _run_one(item: tuple[int, dict[str, Any]]) -> TimeResponseResult:
        idx, case = item
        try:
            resp = _solve_time_rings(
                lattice,
                condition,
                S_ref=float(ac.S_ref),
                b_ref=float(ac.b_ref),
                c_ref=float(ac.c_ref),
                ref_point=rp,
                motion=case.get("motion"),
                controls=case.get("controls"),
                gust=case.get("gust"),
                n_steps=n_steps_val,
                dt=dt_val,
                ground=ground,
                wake_alignment=sett.wake_alignment,
                initial_wake=case.get("initial_wake", "impulsive"),
                initial_wake_length=case.get("initial_wake_length"),
                profile_drag=case.get("profile_drag", False),
                aircraft=ac if polars is not None else None,
                polars=polars,
                dynamic_stall=dynamic_stall,
                drag_ratio=drag_ratio,
            )
            return _build_time_response_result(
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


def _indicial_alpha_steady(
    solver: Any,
    lattice: Any,
    condition: FlightCondition,
    settings: SolverSettings,
    ac: Aircraft,
    rp: np.ndarray,
    main_surface: int,
    ground: Any,
    *,
    profile_drag: bool = False,
) -> dict[str, float]:
    """Return the steady limit of the indicial alpha step per radian.

    The step tilts the onset at fixed geometry, and the time march projects
    the forces on the fixed mean wind axes. The steady solves at
    ``alpha +/- d_a`` with the same lattice have the same onset. In ground
    effect they keep the mean ground plane, so the wing does not rotate
    against the ground. Their forces are projected on the mean wind axes
    (so ``CD`` includes ``-CL0`` and ``CL`` includes ``+CD0``). The moments are
    in body axes and need no projection.
    """
    d_a = 1.0e-4
    alpha0 = float(condition.alpha)
    beta0 = float(condition.beta)
    axes0 = (
        freestream_direction(alpha0, beta0),
        side_direction(alpha0, beta0),
        lift_direction(alpha0),
    )
    conds = [
        FlightCondition(
            V_inf=condition.V_inf, rho=condition.rho, alpha=alpha0 + sgn * d_a,
            beta=condition.beta, phi=condition.phi, h=condition.h,
        )
        for sgn in (1.0, -1.0)
    ]
    S_ref, b_ref, c_ref = float(ac.S_ref), float(ac.b_ref), float(ac.c_ref)
    with kernel_cache_scope(lattice):
        if ground is None:
            results = solver.solve_batch(
                lattice, conds, settings, S_ref, b_ref, c_ref,
                ref_point=rp, main_surface=main_surface, continuation=False,
            )
        else:
            results = [
                solver.solve_lattice(
                    lattice, c, settings, S_ref, b_ref, c_ref,
                    ground=ground, ref_point=rp, main_surface=main_surface,
                )
                for c in conds
            ]

    def _fixed_axes(res: Any, cond: FlightCondition) -> np.ndarray:
        t = res.totals
        a, b = float(cond.alpha), float(cond.beta)
        cd = float(t.CDi_nearfield)
        if profile_drag and t.CDp is not None:
            cd += float(t.CDp)
        force = (
            cd * freestream_direction(a, b)
            + float(t.CY) * side_direction(a, b)
            + float(t.CL) * lift_direction(a)
        )
        return np.array([
            force @ axes0[2], force @ axes0[0], force @ axes0[1],
            *_steady_moment_coefficients(res, cond, ac, rp, profile_drag=profile_drag),
        ])

    diff = (_fixed_axes(results[0], conds[0]) - _fixed_axes(results[1], conds[1])) / (2.0 * d_a)
    return {key: float(val) for key, val in zip(("CL", "CD", "CY", "Cl", "Cm", "Cn"), diff, strict=True)}


def indicial_response(
    geometry: Aircraft | LiftingSurface,
    condition: FlightCondition,
    settings: SolverSettings | None = None,
    *,
    kind: str,
    resolution: float = 1.0,
    s_end: float = 20.0,
    amplitude: float = 1.0e-4,
    control: str | None = None,
    profile_drag: bool = False,
    polars: Any = None,
    dynamic_stall: GomanKhrabrov | ShengGalbraithCoton | None = None,
    estimate_only: bool = False,
    progress: bool | Callable[[int, int], None] = False,
) -> IndicialResult | int:
    """Compute unit-step indicial aerodynamic responses as functions of semichords ``s``.

    Marches a small step perturbation from ``t = 0`` to
    ``t_end = s_end * c_ref / (2 * V_inf)`` [s] at the default convective time
    step [s] of the selected solver and divides the response (minus the
    unperturbed mean-state transient when the mean state is loaded) by
    *amplitude*.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        Geometry to analyse. It is not modified.
    condition : FlightCondition
        Mean flight state: ``V_inf`` [m/s], ``rho`` [kg/m^3], ``alpha`` [rad],
        ``beta`` [rad], ``phi`` [rad], and optional ground height ``h`` [m].
        Must satisfy Mach <= 0.3. The body rates ``p``, ``q``, ``r`` must be 0.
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
        the mean speed [m/s].
    kind : {'alpha', 'gust', 'control'}
        Indicial response kind:

        * ``"alpha"`` (Wagner): uniform onset step
          ``V_inf cos(beta) lift_direction(alpha) amplitude`` [m/s] over the
          whole wing at ``t = 0`` (an incidence step at fixed geometry).
        * ``"gust"`` (Kussner): sharp-edged vertical gust front starting at
          the foremost leading edge at ``t = 0`` with ``w_g = V_inf * amplitude``
          [m/s].
        * ``"control"``: step deflection of *control* by ``amplitude`` [rad]
          at ``t = 0``.
    s_end : float, optional
        Final nondimensional distance travelled ``2 * V_inf * t / c_ref`` [-]
        (must be ``> 0``). Default ``20.0`` (10 reference chords).
    amplitude : float, optional
        Step size [rad] (or dimensionless ``w_g / V_inf`` [-] for
        ``kind="gust"``), must be ``> 0``. Default ``1e-4``.
    control : str or None, optional
        Control surface name. Required when ``kind="control"`` and refused for
        other kinds.
    profile_drag : bool, optional
        For VLM, include strip drag and its moment in the perturbed
        and mean marches. Default False.
    polars : airfoil, PolarTable, SectionPolarSource, dict or None, optional
        Section polars as in :func:`time_response` for both lattice marches.
        The steady reference excludes this correction.
    dynamic_stall : GomanKhrabrov, ShengGalbraithCoton or None, optional
        Apply the separation lag to the lattice section data. Requires
        *polars*. None uses the static curve. The panel march refuses
        both *polars* and *dynamic_stall*.
    estimate_only : bool, optional
        Return the agent work estimate in equivalent kernel pair evaluations
        [-] for two marches without a solve. An unloaded lattice can use one.
    progress : bool or callable, optional
        Call ``progress(completed, total)`` after each step. Count the
        perturbed march and any mean march together. Exclude the initial
        samples at 0 s. True prints and flushes one line on stderr per step.
        The default is False.

    Returns
    -------
    IndicialResult
        Semichord grid ``s`` [-], six unit-step coefficient histories [1/rad],
        ``strip_cl`` [1/rad], steady final derivatives [1/rad] (for
        ``"alpha"`` and ``"control"``), trust metadata and notes.
    int
        Estimated work [-] if ``estimate_only=True``.

    Raises
    ------
    InputError
        If *kind*, *s_end*, *amplitude* or *control* are invalid; if
        the solver is unsupported; or if Mach > 0.3.
    """
    _check_unsteady_bodies(geometry)
    _validate_run_options(estimate_only, progress)
    _validate_profile_drag(profile_drag)
    if not isinstance(kind, str) or kind not in _INDICIAL_KINDS:
        raise InputError(f"kind must be one of {_INDICIAL_KINDS}, got {kind!r}.")
    s_end_val = _validate_positive_float(s_end, "s_end")
    amp_val = _validate_positive_float(amplitude, "amplitude")
    if kind == "control":
        if not isinstance(control, str) or not control.strip():
            raise InputError("kind='control' requires a non-empty 'control' name.")
    elif control is not None:
        raise InputError(f"control={control!r} is only accepted when kind='control'.")

    if _uses_panels(settings, resolution, polars, dynamic_stall):
        from ventorum.unsteady._panel import panel_indicial

        return panel_indicial(
            geometry, condition, settings, resolution=resolution, kind=kind, control=control,
            s_end=s_end_val, amplitude=amp_val, profile_drag=profile_drag,
            estimate_only=estimate_only, progress=progress,
        )

    ac, sett, solver, geo, rp, lattice, ground = _prepare_setup(
        geometry, condition, settings, caller="indicial_response",
    )
    if control is not None:
        known = list(ac.control_names())
        if control not in known:
            raise InputError(f"Unknown control surface {control!r}; available controls: {known}.")

    V_inf = float(condition.V_inf)
    c_ref = float(ac.c_ref)
    t_end = s_end_val * c_ref / (2.0 * V_inf)
    dt_default = _default_dt_for_lattice(lattice, V_inf)
    n_steps = max(1, int(math.ceil(t_end / dt_default - 1.0e-12)))

    if estimate_only:
        from ventorum.agent.tools import _time_march_work

        sett.n_chord = int(lattice.n_chord)
        return _time_march_work(ac, sett, condition, n_steps=n_steps, t_end_s=None, dt_s=dt_default, n_marches=2)

    base, fixed_sett = _solve_steady_base(solver, lattice, condition, sett, ac, rp, geo["main"])
    # The indicial controls are increments about the built state: the drag speed is that of the mean state.
    def drag_ratio(controls0: dict[str, float]) -> np.ndarray:
        return speed_ratio(base)

    # A wing with zero circulation can still have a profile force or moment.
    has_mean_load = bool(
        polars is not None
        or (profile_drag and base.totals.CDp is not None)
        or abs(float(base.totals.CL)) > 1.0e-13
        or abs(float(base.totals.Cm)) > 1.0e-13
        or abs(float(base.totals.CY)) > 1.0e-13
        or abs(float(base.totals.Cl)) > 1.0e-13
        or abs(float(base.totals.Cn)) > 1.0e-13
        or any(
            float(np.max(np.abs(sp.gamma))) > 1.0e-13
            for sp in base.spanwise
            if getattr(sp, "gamma", None) is not None and len(sp.gamma) > 0
        )
    )

    d_0 = freestream_direction(float(condition.alpha), float(condition.beta))

    gust_arg: Callable[[np.ndarray, float], np.ndarray] | None = None
    ctrl_arg: dict[str, np.ndarray] | None = None
    steady_map: dict[str, float] | None = None
    extra_notes: list[str] = []

    if kind == "alpha":
        # The step is the first-order change of the free stream for d_alpha =
        # amplitude at fixed geometry: d(V_inf d(alpha, beta))/d_alpha =
        # V_inf cos(beta) lift_direction(alpha).
        beta0 = float(condition.beta)
        v_vec = (V_inf * amp_val * math.cos(beta0)) * lift_direction(float(condition.alpha))

        def _uniform_vertical(pts: np.ndarray, t: float) -> np.ndarray:
            _ = t
            return np.broadcast_to(v_vec[None, :], pts.shape).copy()

        gust_arg = _uniform_vertical
        steady_map = _indicial_alpha_steady(
            solver, lattice, condition, fixed_sett, ac, rp, geo["main"], ground,
            profile_drag=profile_drag,
        )
        if ground is not None:
            extra_notes.append(
                "Indicial kind='alpha' tilts the onset at fixed wing attitude and fixed ground; "
                "the steady values are the same input solved with the steady lattice."
            )
    elif kind == "gust":
        w_g = V_inf * amp_val
        le_pts = np.vstack([sf.edge_le for sf in lattice.surfaces])
        x_front = float(np.min(le_pts @ d_0))
        gust_arg = sharp_edged(w_g, "vertical", x_front=x_front)
        steady_map = None
    else:
        assert control is not None
        # The step is an increment over the built deflection of each surface
        # with this control name (the surfaces may have different deflections).
        ctrl_arg = {control: np.full(n_steps + 1, amp_val, dtype=np.float64)}
        from ventorum.solvers.control_derivatives import control_derivatives

        # Incompressible like the march (a stated Mach number gives no correction).
        cd_res = control_derivatives(ac, _incompressible_condition(condition), fixed_sett,
                                     controls=[control], axes="body")
        cd_ctrl = cd_res.derivatives[control]
        steady_map = {
            "CL": float(cd_ctrl.CL),
            "CD": float(cd_ctrl.CD),
            "CY": float(cd_ctrl.CY),
            "Cl": float(cd_ctrl.Cl),
            "Cm": float(cd_ctrl.Cm),
            "Cn": float(cd_ctrl.Cn),
        }

    if polars is not None and steady_map is not None:
        extra_notes.append("The steady derivatives are lattice references without the viscous strip correction.")
    total_steps = 2 * n_steps if has_mean_load else n_steps
    resp_pert = _solve_time_rings(
        lattice,
        condition,
        S_ref=float(ac.S_ref),
        b_ref=float(ac.b_ref),
        c_ref=float(ac.c_ref),
        ref_point=rp,
        controls=ctrl_arg,
        gust=gust_arg,
        n_steps=n_steps,
        ground=ground,
        wake_alignment=sett.wake_alignment,
        control_increments=True,
        profile_drag=profile_drag,
        aircraft=ac if polars is not None else None,
        polars=polars,
        dynamic_stall=dynamic_stall,
        drag_ratio=drag_ratio,
        progress=_progress_callback(progress, "step", total_steps),
    )

    solver_notes = list(resp_pert.notes)
    if has_mean_load:
        resp_base = _solve_time_rings(
            lattice,
            condition,
            S_ref=float(ac.S_ref),
            b_ref=float(ac.b_ref),
            c_ref=float(ac.c_ref),
            ref_point=rp,
            n_steps=n_steps,
            ground=ground,
            wake_alignment=sett.wake_alignment,
            profile_drag=profile_drag,
            aircraft=ac if polars is not None else None,
            polars=polars,
            dynamic_stall=dynamic_stall,
            drag_ratio=drag_ratio,
            progress=_progress_callback(progress, "step", total_steps, offset=n_steps),
        )
        for note in resp_base.notes:
            if note not in solver_notes:
                solver_notes.append(note)
        CL_ind = (resp_pert.CL - resp_base.CL) / amp_val
        CD_ind = (resp_pert.CD - resp_base.CD) / amp_val
        CY_ind = (resp_pert.CY - resp_base.CY) / amp_val
        Cl_ind = (resp_pert.Cl - resp_base.Cl) / amp_val
        Cm_ind = (resp_pert.Cm - resp_base.Cm) / amp_val
        Cn_ind = (resp_pert.Cn - resp_base.Cn) / amp_val
        strip_ind = (resp_pert.strip_cl - resp_base.strip_cl) / amp_val
    else:
        CL_ind = resp_pert.CL / amp_val
        CD_ind = resp_pert.CD / amp_val
        CY_ind = resp_pert.CY / amp_val
        Cl_ind = resp_pert.Cl / amp_val
        Cm_ind = resp_pert.Cm / amp_val
        Cn_ind = resp_pert.Cn / amp_val
        strip_ind = resp_pert.strip_cl / amp_val

    te_idx = np.arange(resp_pert.n_strips, dtype=np.int64) * resp_pert.n_chord + (resp_pert.n_chord - 1)
    dx_te = np.asarray(lattice.panel_length[te_idx], dtype=np.float64)
    dx_te_ratio = dx_te / resp_pert.dx_w
    trust, trust_notes = _build_unsteady_trust(
        _mean_state_trust(base, resp_pert),
        n_chord=resp_pert.n_chord,
        dx_te_ratio=dx_te_ratio,
        k_values=np.array([0.0], dtype=np.float64),
        wake_chords=MIN_TRUST_WAKE_CHORDS,
        history_time=resp_pert.time,
        peak_local_mach=resp_pert.peak_local_mach,
        peak_local_mach_time=resp_pert.peak_local_mach_time,
        strip_cl=resp_pert.local_cl,
        force_cl=resp_pert.strip_cl,
        **_history_section_inputs(resp_pert, lattice, condition),
        base_totals=base.totals,
        lattice=lattice,
    )
    _add_viscous_notes(trust, trust_notes, resp_pert.viscous_notes, base.totals, resp_pert.peak_local_mach)

    notes: list[str] = [
        f"Indicial response kind='{kind}' per unit step (amplitude={amp_val:g}), "
        "normalised by the nominal V_inf and rho of condition.",
    ]
    notes.extend(_device_execution_notes(resp_pert.device, resp_pert.precision, solver_notes))
    if resp_pert.precision == "float32":
        unit = "[-]" if kind == "gust" else "[rad]"
        estimate = (" Expect errors of order 1e-4 to 1e-2 of the history scale."
                    if amp_val == 1e-4 else "")
        notes.append(
            f"Division by the step amplitude of {amp_val:g} {unit} can amplify float32 round-off "
            f"when the response subtracts two marches.{estimate} Use float64 for small differences."
        )
    notes.extend(extra_notes)
    notes.extend(trust_notes)
    for note in solver_notes:
        if note not in notes:
            notes.append(note)
        if trust is not None and note not in trust.warnings:
            trust.warnings.append(note)

    s_arr = (2.0 * V_inf / c_ref) * resp_pert.time

    return IndicialResult(
        kind=kind,
        s=s_arr,
        time=resp_pert.time,
        amplitude=amp_val,
        control=control,
        CL=CL_ind,
        CD=CD_ind,
        CY=CY_ind,
        Cl=Cl_ind,
        Cm=Cm_ind,
        Cn=Cn_ind,
        strip_cl=strip_ind,
        steady=steady_map,
        dt=float(resp_pert.dt),
        n_steps=int(resp_pert.n_steps),
        n_panels=int(resp_pert.n_panels),
        n_strips=int(resp_pert.n_strips),
        n_chord=int(resp_pert.n_chord),
        in_ground_effect=ground is not None,
        h_m=None if condition.h is None else float(condition.h),
        S_ref=float(ac.S_ref),
        b_ref=float(ac.b_ref),
        c_ref=float(ac.c_ref),
        ref_point=rp.copy(),
        base=base,
        trust=trust,
        peak_local_mach=resp_pert.peak_local_mach,
        peak_local_mach_time=resp_pert.peak_local_mach_time,
        trust_notes=trust_notes,
        notes=notes,
        device=str(resp_pert.device),
        precision=str(resp_pert.precision),
    )
