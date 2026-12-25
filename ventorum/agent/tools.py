# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Aerodynamic tools for AI agents.

Each tool takes strict inputs (see :mod:`ventorum.agent.schemas`) and
returns a JSON-safe dict with ``"status": "success"`` or ``"status":
"error"``. A tool does not raise for bad input or solver refusals; it
returns an error payload.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
import math
import threading
from typing import Any
from collections.abc import Callable

import numpy as np

import ventorum as vt
from ventorum.aero.xfoil_runner import resolve_xfoil_executable, xfoil_version
from ventorum.agent.response import (
    compact_trust,
    computation_device_precision,
    condition_payload,
    device_summary_text,
    dispatch_payload,
    drag_and_ld,
    error_info,
    error_payload,
    fmt,
    geometry_payload,
    lift_to_drag,
    merge_warnings,
    metrics_payload,
    moments_all_sets,
    moments_in_axes,
    result_device_precision,
    rnd,
    row_warnings,
    ROW_WARNINGS_CAP,
    sectional_payload,
    settings_payload,
    spanwise_payload,
    stepped_trust_payload,
    trust_payload,
    warning_label,
)
from ventorum.agent.schemas import (
    _CANDIDATE_SCHEMA,
    AIRFOIL_FLAP_PROPS,
    AIRFOIL_GEOMETRY_PROPS,
    AIRFOIL_POLAR_PROPS,
    AIRFOIL_XFOIL_TIMEOUT_S,
    MAX_AIRFOIL_CALL_WORK,
    MAX_AIRFOIL_INPUT_POINTS,
    MAX_AIRFOIL_SOLVES,
    MAX_AIRFOIL_TEXT_CHARS,
    INPUT_UNCERTAINTY_FLOW_PROPS,
    INPUT_UNCERTAINTY_SECTION_PROPS,
    MAX_CALL_WORK,
    MAX_PANEL_CALL_WORK,
    MAX_PANEL_PANELS,
    PANEL_BAR_SETTINGS_PROPS,
    PANEL_SETTINGS_PROPS,
    MAX_TOTAL_PANELS,
    MIN_ALPHA_STEP_DEG,
    InputError,
    active_tool_context,
    boolean,
    build_aircraft_from_spec,
    check_keys,
    integer,
    make_flight_condition,
    number,
    number_list,
    parse_axes,
    parse_condition,
    parse_detail_level,
    parse_march_polars,
    parse_march_settings,
    parse_settings,
    parse_spacing,
    string,
    vector3,
)
from ventorum.core.constants import RHO_SL
from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, SolverSettings
from ventorum.core.errors import GroundStrikeError, ValidityError
from ventorum.ground_effect.solver import MAX_BANK_DEG
from ventorum.geometry import lattice_cache
from ventorum.geometry.lattice import _clear_zero_displacements, _has_node_motion, build_lattice
from ventorum.hardware.profile import size_class
from ventorum.solvers.factory import resolve_solver_type
from ventorum.solvers.lattice_base import DEFAULT_N_CHORD, MAX_AUTO_N_CHORD
from ventorum.unsteady.derivatives import _check_unsteady_bodies
from ventorum.utils.jsonsafe import json_safe
from ventorum.utils.parallel import estimate_panels, run_cases
from ventorum.utils.validation import MIN_SPEED_M_S

MAX_POLAR_POINTS = 61

#: Number of solves of one call of :func:`ventorum.height_derivatives`: the
#: base state and two steps in each of alpha, beta, phi and h.
HEIGHT_DERIVATIVE_SOLVES = 9

# Only one tuning run at a time. A second call while one runs is refused
# with "a tuning run is in progress" (see tune_machine).
_TUNE_LOCK = threading.Lock()

# The tuner sets the device, the precision and the machine profile for the
# whole process while it measures (see ventorum.hardware.tuner). A solve in
# another thread during that time would run with the settings of the tuner.
# So the tools refuse a tuning run while other tool calls run in this
# process, and refuse other tool calls while a tuning run is in progress.
# The gate counts the outermost tool call of each thread only.
_GATE_LOCK = threading.Lock()
_GATE_STATE = {"calls": 0, "tuning": False}
_GATE_DEPTH = threading.local()
#: Tools that do not take part in the gate (the tuning tool itself).
_GATE_EXEMPT = frozenset({"ventorum_tune_machine"})


@contextlib.contextmanager
def _tool_gate(tool_name: str):
    """Count one outermost tool call; refuse it while a tuning run is in progress."""
    depth = getattr(_GATE_DEPTH, "n", 0)
    counted = depth == 0 and tool_name not in _GATE_EXEMPT
    if counted:
        with _GATE_LOCK:
            if _GATE_STATE["tuning"]:
                raise InputError(
                    "a tuning run is in progress: the tuner sets the device and the machine profile "
                    "for the whole process. Call again when the tuning run is done.")
            _GATE_STATE["calls"] += 1
    _GATE_DEPTH.n = depth + 1
    try:
        yield
    finally:
        _GATE_DEPTH.n = depth
        if counted:
            with _GATE_LOCK:
                _GATE_STATE["calls"] -= 1


def _tool(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Catch every exception of a tool and return an error payload; make the output JSON-safe."""
    params = list(inspect.signature(fn).parameters.keys())
    has_geom_pair = len(params) >= 2 and params[0] == "wing" and params[1] == "aircraft"

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        tool_name = "ventorum_" + fn.__name__
        if has_geom_pair and len(args) >= 2 and "aircraft" not in kwargs:
            a1 = args[1]
            is_ac = isinstance(a1, Aircraft) or (isinstance(a1, dict) and "surfaces" in a1)
            if not is_ac:
                args = (args[0], None) + args[1:]
        try:
            with _tool_gate(tool_name), active_tool_context(tool_name):
                out = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - a tool must not raise
            return error_payload(exc)
        return json_safe(out)

    return wrapper


def _fmt_point(p: np.ndarray) -> str:
    return "[" + ", ".join(f"{v:.3g}" for v in p) + "]"


def _check_method(ac: Aircraft, solver: str | None, wake_alignment: str, in_ground: bool) -> None:
    """Refuse a method that is not valid in ground effect, before any solve.

    The Fourier solver has no ground effect: :class:`ValidityError`
    (``invalid_method``). The body-axis wake is not allowed in ground effect:
    :class:`InputError` (``invalid_input``), as the schema says. Slender
    bodies are accepted in ground effect by the lattice solvers, as in the
    Python API; the other solvers refuse them in their own checks.
    """
    if not in_ground:
        return
    if resolve_solver_type(solver) == "fourier":
        raise ValidityError("The Fourier solver has no ground effect. Use solver='vlm'.")
    if wake_alignment == "body":
        raise InputError("settings.wake_alignment 'body' is not allowed in ground effect. Use 'freestream'.")


def _uses_lattice_chord(ac: Aircraft, sett: SolverSettings) -> bool:
    return resolve_solver_type(sett.solver_type) == "vlm"


def _strip_count(ac: Aircraft, sett: SolverSettings) -> int:
    """Return the number of spanwise strips of all surfaces (both halves) of the lattice."""
    chord_spacing = getattr(sett, "chord_spacing", "uniform")
    key = lattice_cache.lattice_key(ac, sett, "vlm", 1, chord_spacing)
    probe = lattice_cache.get_or_build(key, lambda: build_lattice(
        ac, sett, collocation="vlm", n_chord=1, chord_spacing=chord_spacing,
    ))
    return int(probe.n_strips)


def _check_mesh(ac: Aircraft, sett: SolverSettings) -> int:
    """Refuse a mesh larger than MAX_TOTAL_PANELS. Return the number of spanwise strips.

    For an automatic n_chord the check uses the smallest automatic value;
    :func:`_case_settings` reduces a larger automatic value.
    """
    strips = _strip_count(ac, sett)
    if _uses_lattice_chord(ac, sett):
        n_chord = int(sett.n_chord) if sett.n_chord is not None else DEFAULT_N_CHORD
    else:
        n_chord = 1
    total = strips * n_chord
    if total > MAX_TOTAL_PANELS:
        auto = " (smallest automatic value)" if sett.n_chord is None and n_chord > 1 else ""
        raise InputError(
            f"The mesh is too large: {strips} spanwise strips x {n_chord} chordwise panels{auto} = {total} "
            f"panels. The limit is {MAX_TOTAL_PANELS} panels. Use a smaller n_panels or n_chord.")
    return strips


def _case_settings(ac: Aircraft, sett: SolverSettings, strips: int, condition: FlightCondition,
                   ground: Any = None, ref_point: np.ndarray | None = None) -> SolverSettings:
    """Return the solver settings for one case.

    If n_chord is automatic and its value makes the mesh larger than
    MAX_TOTAL_PANELS, return a copy with n_chord reduced to the limit.
    Otherwise return *sett*.
    """
    if sett.n_chord is not None or not _uses_lattice_chord(ac, sett):
        return sett
    cap = MAX_TOTAL_PANELS // strips
    if cap >= MAX_AUTO_N_CHORD:
        return sett
    from ventorum.solvers.horseshoe import VortexLatticeSolver

    rp = ac.moment_reference() if ref_point is None else ref_point
    auto = VortexLatticeSolver().resolve_n_chord(ac, sett, condition, ground, rp)
    if auto <= cap:
        return sett
    out = sett.clone()
    out.n_chord = int(cap)
    return out


def _common_settings(ac: Aircraft, sett: SolverSettings, strips: int,
                     conditions: list[FlightCondition]) -> tuple[SolverSettings, bool]:
    """Return one set of solver settings for all cases of a difference.

    In ground effect the automatic n_chord depends on the attitude. The
    cases of one finite difference must use the same mesh, so the count of
    the case with the smallest gap to the ground (the largest count) is
    used for all of them, reduced to the MAX_TOTAL_PANELS limit if needed.
    Returns the settings and True if the count was reduced to the limit.
    Otherwise (n_chord given, no lattice chord, no ground) *sett* is
    returned unchanged.
    """
    if sett.n_chord is not None or not _uses_lattice_chord(ac, sett):
        return sett, False
    if all(fc.h is None for fc in conditions):
        # Out of ground effect the automatic count does not change with the attitude.
        out = _case_settings(ac, sett, strips, conditions[0])
        return out, out is not sett
    from ventorum.solvers.horseshoe import VortexLatticeSolver

    rp = ac.moment_reference()
    solver = VortexLatticeSolver()
    auto = max(solver.resolve_n_chord(ac, sett, fc, None, rp) for fc in conditions)
    cap = MAX_TOTAL_PANELS // strips
    out = sett.clone()
    out.n_chord = int(min(auto, cap))
    return out, cap < auto


#: Smallest automatic spanwise count per semi-span (one surface half) that
#: :func:`_fit_span` gives [-]. At this floor the automatic n_chord can be
#: reduced instead (the cap of :func:`_case_settings`), or the call is refused.
MIN_AUTO_SPAN_PANELS = 4


@dataclasses.dataclass
class _SpanFit:
    """Record of an automatic spanwise reduction of :func:`_fit_span`.

    Attributes
    ----------
    n_panels_from, n_panels_to : int
        Automatic spanwise panels per semi-span before and after the fit [-].
    strips_from, strips_to : int
        Spanwise strips of all surfaces (both halves) before and after [-].
    n_chord : int or None
        Largest chordwise count that the fitted mesh plans over the cases
        of the call [-], or None for a solver without chordwise panels.
    panels_from : int
        Largest panel count of the automatic mesh before the fit [-].
    work_from : int
        Work estimate of the call before the fit [units].
    floor_reached : bool
        True if the spanwise floor was reached and the call still does not
        fit both limits there.
    kept_surfaces : tuple of str
        Names of the surfaces with their own ``n_panels``. The fit does not
        change their count.
    """

    n_panels_from: int
    n_panels_to: int
    strips_from: int
    strips_to: int
    n_chord: int | None
    panels_from: int
    work_from: int
    floor_reached: bool
    kept_surfaces: tuple[str, ...] = ()


def _span_is_automatic(ac: Aircraft, settings: Any) -> bool:
    """Return True if at least one surface uses the automatic spanwise count.

    The spanwise count is automatic when ``settings`` has no ``n_panels``
    key and at least one surface has no ``n_panels`` of its own. Such a
    surface uses the count of the settings, which :func:`_fit_span` can
    reduce. A surface with its own ``n_panels`` keeps it: :func:`_fit_span`
    never changes a count that the caller set. A surface with non-zero
    node displacements also fixes the count. The displacements belong
    to the spanwise stations of the mesh that the caller got from
    ``ventorum_undeformed_nodes``, and a fitted mesh would not match them.
    """
    if isinstance(settings, dict) and "n_panels" in settings:
        return False
    if any(_has_node_motion(s) for s in ac.surfaces):
        return False
    return any(getattr(s, "n_panels", None) is None for s in ac.surfaces)


def _largest_panels(ac: Aircraft, sett: SolverSettings, cases: list[tuple[Any, Any, Any]]) -> int:
    """Return the largest full automatic panel count over the cases of a call.

    Each case is ``(condition, ground, ref_point)`` as for
    :func:`_planned_panels`. The mesh-limit cap does not apply.
    """
    return max(_planned_panels(ac, sett, fc, ground=gp, ref_point=rp, cap=False) for fc, gp, rp in cases)


def _fit_span(
    ac: Aircraft,
    sett: SolverSettings,
    settings: Any,
    panels: Callable[[SolverSettings], int],
    work: Callable[[SolverSettings], int],
    floor: int = MIN_AUTO_SPAN_PANELS,
    strips: Callable[[SolverSettings], int] | None = None,
) -> tuple[SolverSettings, _SpanFit | None]:
    """Reduce an automatic spanwise count until the call fits the limits.

    When the caller set no spanwise count (see :func:`_span_is_automatic`)
    and the call is above :data:`MAX_TOTAL_PANELS` (the largest planned
    mesh of the cases, with the full automatic n_chord) or above
    :data:`MAX_CALL_WORK` (the work estimate of the tool), the spanwise
    panels per semi-span of the surfaces without their own ``n_panels``
    are reduced (these surfaces use the one settings count), to the
    largest count that fits both limits. A surface with its own
    ``n_panels`` keeps its count. The chordwise count does not change. All the cases
    of the call use this one spanwise count. The count does not go below
    *floor*. At the floor, the cap of :func:`_case_settings` can reduce an
    automatic n_chord, and the work check can refuse the call, as before.
    The work estimate itself does not change.

    Parameters
    ----------
    ac : Aircraft
        The aircraft.
    sett : SolverSettings
        The parsed settings of the call.
    settings : dict or None
        The raw settings input of the call (to know if ``n_panels`` was given).
    panels : callable
        ``panels(s)``: the largest planned panel count of the call with the
        settings ``s``, without the mesh-limit cap [-].
    work : callable
        ``work(s)``: the work estimate of the call with the settings ``s``
        [units], the same estimate as the work check of the tool.
    floor : int, optional
        Smallest spanwise count per semi-span [-]. Default
        :data:`MIN_AUTO_SPAN_PANELS`.
    strips : callable, optional
        Number of strips on the planned mesh. The default uses the lattice.

    Returns
    -------
    tuple
        The settings to use (a copy if the count was reduced, else *sett*)
        and the :class:`_SpanFit` record, or None if nothing changed.
    """
    # The agent owns the parsed aircraft. Check its lattice stations before
    # the first size probe, which can use a different grid from the solve.
    if sett.solver_type != "panel3d":
        _clear_zero_displacements(ac, sett)
    if not _span_is_automatic(ac, settings):
        return sett, None
    n0 = int(sett.n_panels)
    floor = max(1, int(floor))
    p0, w0 = int(panels(sett)), int(work(sett))
    if (p0 <= MAX_TOTAL_PANELS and w0 <= MAX_CALL_WORK) or n0 <= floor:
        return sett, None

    def with_n(n: int) -> SolverSettings:
        out = sett.clone()
        out.n_panels = int(n)
        return out

    def fits(s: SolverSettings) -> bool:
        return int(panels(s)) <= MAX_TOTAL_PANELS and int(work(s)) <= MAX_CALL_WORK

    best = with_n(floor)
    floor_reached = not fits(best)
    if not floor_reached:
        # Largest count in [floor, n0 - 1] that fits (the work grows with the count).
        lo, hi = floor, n0 - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits(with_n(mid)):
                lo = mid
            else:
                hi = mid - 1
        best = with_n(lo)
    count_strips = functools.partial(_strip_count, ac) if strips is None else strips
    strips_to = count_strips(best)
    n_chord = int(panels(best)) // max(strips_to, 1) if _uses_lattice_chord(ac, best) else None
    kept = tuple(str(getattr(s, "name", "")) for s in ac.surfaces if getattr(s, "n_panels", None) is not None)
    return best, _SpanFit(
        n_panels_from=n0, n_panels_to=int(best.n_panels), strips_from=count_strips(sett),
        strips_to=strips_to, n_chord=n_chord, panels_from=p0, work_from=w0, floor_reached=floor_reached,
        kept_surfaces=kept)


def _mesh_note(capped: bool, sett: SolverSettings | None = None,
               fit: _SpanFit | None = None) -> dict[str, Any]:
    """Return the ``mesh_note`` of the settings payload, or an empty dict.

    The note says which automatic count was reduced, the strips and the
    n_chord that the call used, and why.
    """
    if not capped and fit is None:
        return {}
    parts: list[str] = []
    if fit is not None:
        why = []
        panel = sett is not None and sett.solver_type == "panel3d"
        lower = "at least " if panel and fit.panels_from > MAX_TOTAL_PANELS else ""
        if fit.panels_from > MAX_TOTAL_PANELS:
            why.append(f"the automatic mesh had {lower}{fit.panels_from} panels, above the limit of "
                       f"{MAX_TOTAL_PANELS} panels")
        if fit.work_from > MAX_CALL_WORK:
            why.append(f"the estimated work was {lower}{fit.work_from} units, above the budget of "
                       f"{int(MAX_CALL_WORK)} units")
        reason = (f"because {' and '.join(why)}" if why
                  else "because all the candidates of the call use one spanwise count")
        parts.append(
            f"The automatic spanwise count was reduced from n_panels={fit.n_panels_from} to "
            f"n_panels={fit.n_panels_to} per semi-span ({fit.strips_from} to {fit.strips_to} strips "
            f"of all surfaces) {reason}.")
        if fit.kept_surfaces:
            names = ", ".join(repr(n) for n in fit.kept_surfaces)
            parts.append(f"The surfaces with their own n_panels ({names}) kept their spanwise count.")
        if fit.floor_reached:
            parts.append(f"This is the spanwise floor of {fit.n_panels_to} strips per semi-span.")
        if not capped:
            if panel:
                parts.append("The fit kept the scaled chord count.")
            elif sett is not None and sett.n_chord is not None:
                parts.append(f"The chordwise count was kept (n_chord={sett.n_chord}).")
            elif fit.n_chord is not None:
                parts.append(f"The automatic chordwise count was kept (n_chord={fit.n_chord}).")
    if capped:
        used = f" to n_chord={sett.n_chord}" if sett is not None and sett.n_chord is not None else ""
        parts.append(f"The automatic n_chord was reduced{used} to keep the mesh at or below "
                     f"{MAX_TOTAL_PANELS} panels.")
    return {"mesh_note": " ".join(parts)}


def _used_n_chord(res: Any) -> int | None:
    """Return the chordwise panel count that the solve of *res* used, or None."""
    details = getattr(res, "details", None)
    lat = details.get("lattice") if isinstance(details, dict) else None
    if lat is not None and hasattr(lat, "n_chord"):
        return int(lat.n_chord)
    return None


def _apply_axes(
    Cl: float,
    Cm: float,
    Cn: float,
    alpha_deg: float,
    beta_deg: float,
    axes: str,
    *,
    b_ref: float,
    c_ref: float,
) -> tuple[float | None, float | None, float | None]:
    """Return the rounded (Cl, Cm, Cn) triple in the requested axes."""
    if axes in ("body", "all"):
        return rnd(Cl), rnd(Cm), rnd(Cn)
    c, m, n = moments_in_axes(Cl, Cm, Cn, alpha_deg, beta_deg, axes, b_ref=b_ref, c_ref=c_ref)
    return rnd(c), rnd(m), rnd(n)


def _planned_panels(
    ac: Aircraft,
    sett: SolverSettings,
    condition: FlightCondition | None = None,
    ground: Any = None,
    ref_point: np.ndarray | None = None,
    cap: bool = True,
) -> int:
    """Return the panel count of the planned lattice, without solving.

    The count uses the real spanwise strips (including the ``n_panels``
    of each surface) times the chordwise count that the solve will use.
    An automatic ``n_chord`` is resolved without solving; the mesh-limit
    cap of :func:`_case_settings` applies when *cap* is True. With *cap*
    False the count is the full automatic mesh (the mesh fit of
    :func:`_fit_span` uses it).
    """
    strips = _strip_count(ac, sett)
    if not _uses_lattice_chord(ac, sett):
        return int(strips)
    if sett.n_chord is not None:
        return int(strips * int(sett.n_chord))
    if condition is None and ground is None:
        return int(strips * DEFAULT_N_CHORD)
    from ventorum.solvers.horseshoe import VortexLatticeSolver

    rp = ac.moment_reference() if ref_point is None else ref_point
    try:
        n = int(VortexLatticeSolver().resolve_n_chord(ac, sett, condition, ground, rp))
    except Exception:  # noqa: BLE001 - only an estimate
        n = int(DEFAULT_N_CHORD)
    limit = MAX_TOTAL_PANELS // max(int(strips), 1)
    if cap and limit < MAX_AUTO_N_CHORD and n > limit:
        n = max(int(limit), 1)
    return int(strips * n)


def _plan_panels(ac: Aircraft, sett: SolverSettings, condition: FlightCondition | None) -> int | None:
    """Return the panel count of the solved mesh for the parallel plan, or None.

    The count is that of :func:`_planned_panels` with the case condition: it
    includes the automatic ``n_chord`` of ground effect and of a deflected
    control (not the free-air default). The parallel plan uses it to find
    the size class of the cases. None when the count cannot be found; the
    plan then uses its default.
    """
    try:
        return int(_planned_panels(ac, sett, condition))
    except Exception:  # noqa: BLE001 - only an estimate for the plan
        return None


def _condition_value(res: Any) -> float | None:
    """Return the condition estimate of a result for the payload.

    The value is the 1-norm condition estimate [-] of the system matrix
    (``SolverSettings.report_condition``). It is None on the GPU, for the
    solvers that do not give it, for no result, and for a value that is not
    finite (a singular matrix; the trust then has a warning).
    """
    details = getattr(res, "details", None)
    kappa = details.get("condition_number") if isinstance(details, dict) else None
    return float(kappa) if kappa is not None and np.isfinite(kappa) else None


def _condition_fields(res: Any) -> dict[str, Any]:
    """Give the condition estimate [-] and explain a missing value."""
    value = _condition_value(res)
    if value is not None:
        return {"condition_number": value}
    device, precision = result_device_precision(res)
    if res is None:
        reason = "No solve gave a result."
    elif isinstance(res.details, dict) and res.details.get("condition_number") is not None:
        reason = "The condition estimate is not finite."
    elif device == "gpu":
        reason = f"The GPU solve ({precision}) does not compute the CPU condition estimate."
    else:
        reason = f"The {res.solver_type} solver did not give a condition estimate."
    return {"condition_number": None, "condition_number_reason": reason}


def _condition_max(rows: list[dict[str, Any]], axis: str) -> dict[str, Any]:
    """Give the largest estimate [-] and its angle [deg] or height [m] over the valid rows."""
    valid = [row for row in rows if row["status"] == "ok"]
    available = [row for row in valid if row["condition_number"] is not None]
    key = f"condition_number_{axis}_at_max"
    if available:
        top = max(available, key=lambda row: row["condition_number"])
        return {"condition_number_max": top["condition_number"], key: top[axis]}
    reasons = dict.fromkeys(row["condition_number_reason"] for row in valid)
    return {"condition_number_max": None, key: None, "condition_number_reason": " ".join(reasons)}


def _lattice_work(ac: Aircraft, panels: int, sett: SolverSettings, *, extra_onset: bool = False,
                  condition: FlightCondition | None = None) -> int:
    """Count assembly, body momentum samples and refined line pairs for one mesh.

    The full mesh bounds the targets of a symmetry fold. Include all
    points of exposed strips. Removing interior points can only reduce
    the number of targets and the number of interval splits.
    A ground condition adds the image line pairs of the body wash and the
    pairs of the image loads.
    """
    work = panels * panels
    if not ac.bodies or panels > MAX_TOTAL_PANELS:
        # The mesh check rejects an oversized mesh before any solve.
        return work
    from ventorum.aero.loads import leg_segments
    from ventorum.bodies.geometry import _body_gap
    from ventorum.bodies.lattice import _quadrature, bind_bodies

    solver = resolve_solver_type(sett.solver_type)
    if solver not in ("vlm", "linear", "nonlinear"):
        return work  # The solver rejects bodies.
    chord = panels // _strip_count(ac, sett) if solver == "vlm" else 1
    lattice = build_lattice(ac, sett, collocation="vlm" if solver == "vlm" else "llt",
                            n_chord=chord, chord_spacing=sett.chord_spacing)
    bind_bodies(lattice, ac)
    model = lattice.geom_cache["body_model"]
    ground = None
    if condition is not None and condition.h is not None:
        from ventorum.aero.system import ground_plane_from_condition

        ground = ground_plane_from_condition(lattice, condition, ac.moment_reference())
        if any(_body_gap(body, ground) <= 0 for body in model.bodies):
            ground = None  # The solve refuses a body that touches the ground, before the image work.
    work += 3 * sum(len(body.x) - 1 for body in model.bodies)
    if not model.tail.any():
        if ground is not None:
            for body in model.bodies:
                centres = np.zeros_like(body.x) if body.centerline_z is None else body.centerline_z
                stations, _, _ = _quadrature(body, None, centres, ground)
                work += len(stations) * len(stations)  # The image loads
        return work

    strips = lattice.panel_strip
    mask = model.tail[strips]
    half_chord = 0.5 * lattice.chord[:, None] * lattice.chord_dir
    control = lattice.cp if solver == "vlm" else lattice.cp + half_chord[strips]
    # A batch or a separate matrix assembly can use the onset again.
    # The nonlinear solve can also use a linear start and retry from
    # the linear solution and four scaled solutions.
    repeats = (8 if solver == "nonlinear" else 1) + int(extra_onset)
    targets = [(control[mask], repeats), (lattice.force_points[mask], 1),
               (lattice.qc_mid[model.tail], 1), ((lattice.qc_mid + half_chord)[model.tail], 1)]
    if solver == "vlm":
        start, end = leg_segments(lattice)
        legs = 0.5 * (start + end)
        targets.append((legs[np.tile(mask, len(legs) // len(mask))], 1))
    for body in model.bodies:
        origin, axes = body._frame()
        centres = np.zeros_like(body.x) if body.centerline_z is None else body.centerline_z
        for points, count in targets:
            stations, _, _ = _quadrature(body, (points - origin) @ axes, centres, ground)
            work += count * len(points) * len(stations)
            if ground is not None:
                # The image field at the same targets uses the same stations
                # (a reflection keeps the distances).
                work += count * len(points) * len(stations)
        if ground is not None:
            # The image loads differentiate the image field at the stations
            # ahead of the separation station against all image stations.
            stations, _, _ = _quadrature(body, None, centres, ground)
            work += len(stations) * len(stations)
    return work


def _body_summary(ac: Aircraft, result: Any) -> dict[str, Any]:
    """Return the forces [N], moments [N m] and coefficients of the bodies in input order.

    ``body_loads`` has the isolated bodies with their ground images.
    ``body_induced_loads`` has the loads in the field of the surfaces.
    """
    if not ac.bodies or result is None:
        return {}
    summary = {
        key: [
            {"name": body.name, "force_N": load.force.tolist(), "moment_N_m": load.moment.tolist(),
             "CL": load.CL, "CY": load.CY, "Cl": load.Cl, "Cm": load.Cm, "Cn": load.Cn}
            for body, load in zip(ac.bodies, result.details[key], strict=True)
        ]
        for key in ("body_loads", "body_induced_loads")
    }
    return {**summary, "body_wash": result.details["lattice"].geom_cache["body_model"].wash_note}


def _check_call_work(estimate: int, hint: str) -> None:
    """Refuse a call whose estimated work is above MAX_CALL_WORK.

    The work unit is one evaluation of an influence kernel for one
    target and one source element: the assembly of one solve of N panels
    is N^2 units. The unsteady estimates also count the wake kernel
    pairs and the LU factorisations (see :func:`_time_march_work` and
    :func:`_harmonic_work`). The estimate is the sum over all solves of
    the call. The error type is
    ``invalid_input``. The message gives the estimate, the budget and
    the input that reduces the work most.
    """
    if int(estimate) > int(MAX_CALL_WORK):
        raise InputError(
            f"The estimated work is {int(estimate)} units (influence kernel evaluations of all planned solves), "
            f"above the budget {int(MAX_CALL_WORK)} units. "
            f"Reduce the work with {hint}.")


def _jobs(val: Any) -> int | str:
    if val == "auto":
        return "auto"
    return integer(val, "n_jobs", minimum=1, maximum=64)


# ═══════════════════════════════════════════════════════════════════════════════
# Wing analysis
# ═══════════════════════════════════════════════════════════════════════════════

@_tool
def wing_analysis(
    wing: Any = None,
    aircraft: Any = None,
    flight_condition: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    detail_level: str = "standard",
    axes: str = "body",
) -> dict[str, Any]:
    """Aerodynamic coefficients at one flight condition.

    Parameters
    ----------
    wing : dict or None
        One surface spec.
    aircraft : dict or None
        Several surfaces with reference values (see the tool schema).
    flight_condition : dict or None
        ``V_inf_m_s``, ``alpha_deg``, ``beta_deg``, ``rho_kg_m3`` or
        ``altitude_m``, ``h_m`` (ground effect).
    settings : dict or None
        ``solver``, ``n_panels``, ``n_chord``, ``spacing``, ``wake_alignment``,
        ``report_condition``. With ``report_condition`` true,
        ``metrics["condition_number"]`` is the 1-norm condition estimate
        of the system matrix [-]. If it is None, ``condition_number_reason``
        gives the reason.
    detail_level : 'summary', 'standard' or 'full'
        ``full`` adds the spanwise arrays and ``dispatch``: the dispatch
        record of the solve (device, backends, threads, plan and reason),
        or None for a solver without a record (Fourier).
    axes : 'body', 'stability', 'wind' or 'all'
        Axis system of the moment coefficients Cl, Cm and Cn.
        ``"body"`` (default) is fixed to the aircraft. ``"all"`` returns
        the three sets in ``metrics["moments"]``. CL, CD and CY are
        relative to the free stream in every set.
    """
    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    c = parse_condition(flight_condition)
    sett = parse_settings(settings)
    dl = parse_detail_level(detail_level)
    ax = parse_axes(axes)
    _check_method(ac, sett.solver_type, sett.wake_alignment, c["h_m"] is not None)
    fc = make_flight_condition(c)
    sett, fit = _fit_span(ac, sett, settings,
                          lambda s: _planned_panels(ac, s, fc, cap=False),
                          lambda s: _lattice_work(ac, _planned_panels(ac, s, fc), s, condition=fc))
    strips = _check_mesh(ac, sett)

    _check_call_work(
        _lattice_work(ac, _planned_panels(ac, sett, fc), sett, condition=fc),
        "fewer panels (smaller n_panels or n_chord)")
    case_sett = _case_settings(ac, sett, strips, fc)
    res = vt.analyze(ac, fc, case_sett)
    m = metrics_payload(res)
    # Far-field lateral diagnostics (Trefftz plane): CY_farfield in wind axes,
    # Cn_trefftz in stability axes for every 'axes' value; None for the Fourier solver.
    m["CY_farfield"] = rnd(res.totals.CY_farfield)
    m["Cn_trefftz"] = rnd(res.totals.Cn_trefftz)
    b_ref, c_ref = float(res.b_ref), float(res.c_ref)
    m["Cl"], m["Cm"], m["Cn"] = _apply_axes(
        res.totals.Cl, res.totals.Cm, res.totals.Cn, c["alpha_deg"], c["beta_deg"], ax,
        b_ref=b_ref, c_ref=c_ref)
    if ax == "all":
        m["moments"] = moments_all_sets(
            res.totals.Cl, res.totals.Cm, res.totals.Cn, c["alpha_deg"], c["beta_deg"],
            b_ref=b_ref, c_ref=c_ref)
    if sett.report_condition:
        m.update(_condition_fields(res))
    trust = trust_payload(res.totals.trust)
    rp = ac.moment_reference()
    where = "free air" if c["h_m"] is None else f"h={c['h_m']:g} m above the ground"
    device, precision = result_device_precision(res)
    summary = (
        f"[Ventorum RESULT] {ac.name}: CL={fmt(m['CL'], '.4f')}, CDi={fmt(m['CDi'], '.5f')}, "
        f"CD={fmt(m['CD'], '.5f')} ({m['drag_basis']}), L/D={fmt(m['L_over_D'], '.2f')}, "
        f"e={fmt(m['e'], '.3f')}, Cm={fmt(m['Cm'], '.4f')} about {_fmt_point(rp)} m. "
        f"Condition: alpha={c['alpha_deg']:g} deg, beta={c['beta_deg']:g} deg, V={c['V_inf_m_s']:g} m/s, "
        f"{where}. Solver: {res.solver_type}, converged={bool(res.converged)}. "
        f"{device_summary_text(device, precision)}"
    )
    if res.totals.trust is not None:
        t = res.totals.trust
        drag = f", drag {t.drag_rating}" if t.drag_rating != t.rating else ""
        summary += f" Trust {t.score:.2f} ({t.rating}{drag}), {len(t.warnings)} warning(s)."

    out: dict[str, Any] = {
        "status": "success",
        "executive_summary": summary,
        "metrics": m,
        **_body_summary(ac, res),
        "trust": trust,
        "condition_used": condition_payload(c),
        "settings_used": {**settings_payload(sett, res), **_mesh_note(case_sett is not sett, case_sett, fit)},
        "axes": ax,
    }
    if dl in ("standard", "full"):
        out["geometry"] = geometry_payload(ac)
        out["sectional_diagnostics"] = sectional_payload(res)
    if dl == "full":
        out["spanwise_distributions"] = spanwise_payload(res)
        out["dispatch"] = dispatch_payload(res)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# 3D panel analysis
# ═══════════════════════════════════════════════════════════════════════════════

def _check_panel_mesh(n_panels: int) -> None:
    """Refuse a panel mesh larger than MAX_PANEL_PANELS."""
    import ventorum.agent.tools as _tools

    limit = getattr(_tools, "MAX_PANEL_PANELS", MAX_PANEL_PANELS)
    if int(n_panels) > int(limit):
        raise InputError(
            f"The mesh is too large: {int(n_panels)} half-mesh panels. The limit is {int(limit)} "
            f"panels. Use a smaller n_span or n_chord."
        )


def _check_panel_work(estimate: float, n_configs: int, n_panels: int, detail: str | None = None) -> None:
    """Refuse a panel call whose estimated factorization work is above MAX_PANEL_CALL_WORK.

    Parameters
    ----------
    estimate : float
        Estimated work of the call [operations].
    n_configs : int
        Number of solved configurations (meshes) of the call [-].
    n_panels : int
        Solved panel count per configuration [-].
    detail : str or None, optional
        Text that replaces the default description of the work in the
        message (for calls whose configurations have different sizes).
    """
    import ventorum.agent.tools as _tools

    limit = getattr(_tools, "MAX_PANEL_CALL_WORK", MAX_PANEL_CALL_WORK)
    if float(estimate) > float(limit):
        what = (detail if detail is not None
                else f"{n_configs} configuration(s) of {n_panels} panels at N^3 / 3 operations per configuration")
        raise InputError(
            f"The estimated work is {int(estimate)} operations "
            f"({what}), "
            f"above the budget {int(limit)} operations. "
            f"Reduce the work with fewer configurations, or fewer panels (smaller n_span or n_chord)."
        )


def _panel_body_half_supported(body) -> bool:
    """Return True when the plane of symmetry of a body is y = 0."""
    return (
        float(body.position[1]) == 0.0
        and float(body.roll) == 0.0
        and float(body.yaw) == 0.0
        and not bool(body.mirror_y)
    )


def _fit_body_counts(ac: Aircraft) -> tuple[int, int, str] | None:
    """Return smaller body mesh counts when the default mesh of a body is above the body panel cap.

    The 3D panel solver refuses a body mesh above
    :data:`ventorum.core.trust.PANEL3D_BODY_PANEL_CAP` panels. A slender body
    or a body with many stations is above it at the default counts. The
    counts come from the same function as those of the refusal message of the
    solver. For one body on a half mesh they are equal. On a full mesh the
    message can give an odd count around the body, and this function gives an
    even one. One pair of counts applies to all bodies, so it fits the body
    that needs the smallest mesh.

    Parameters
    ----------
    ac : Aircraft
        Case geometry.

    Returns
    -------
    tuple of (int, int, str) or None
        Axial base intervals [-], panels around the body [-] and the note of
        the result. None when the default counts fit, and when no accepted
        counts fit: the solver then refuses the body and gives the reason.
    """
    from ventorum.bodies import check_body_support
    from ventorum.core.trust import PANEL3D_BODY_PANEL_CAP
    from ventorum.panel3d.body_mesh import BODY_N_CIRC, BODY_N_RINGS, mesh_body
    from ventorum.solvers.panel3d import _body_mesh_reduction

    counts, above = (BODY_N_RINGS, BODY_N_CIRC), []
    for body in ac.bodies:
        panels = len(mesh_body(body, *counts).panels)
        if panels > PANEL3D_BODY_PANEL_CAP:
            # An even count for the half mesh. The mesh of a wing on a body needs a multiple of 4.
            step = 4 if ac.surfaces and check_body_support(ac, "panel3d") is not None else 2
            fit = _body_mesh_reduction(body, *counts, half=False, circ_step=step)
            if fit is None:
                return None
            above.append(f"{body.name!r} ({counts[0]} x {counts[1]}: {panels} panels)")
            counts = fit[:2]
    if not above:
        return None
    return *counts, (
        f"Smaller body mesh: the mesh of body {', '.join(above)} is above the cap of {PANEL3D_BODY_PANEL_CAP} "
        f"panels for one body. This call used panel_body_n_rings={counts[0]} and panel_body_n_circ={counts[1]} for "
        "each body. Give the counts in settings to choose another mesh."
    )


def _panel_body_counts(ac: Aircraft, settings: dict[str, Any], where: str) -> tuple[dict[str, int], str | None]:
    """Return the body mesh counts of a 3D panel call and the note on smaller automatic counts.

    Parameters
    ----------
    ac : Aircraft
        Case geometry.
    settings : dict
        Panel settings of the caller. The counts of the caller are never
        changed. When the caller gives none and a default body mesh is above
        the panel cap, the counts are those of :func:`_fit_body_counts`.
    where : str
        Name of the settings argument for the error messages.

    Returns
    -------
    tuple of (dict, str or None)
        ``panel_body_n_rings`` and ``panel_body_n_circ`` [-] for the solver
        settings and the note. Without a body the two counts have no effect:
        the dict then has only the counts of the caller.
    """
    counts: dict[str, int] = {}
    for key in ("panel_body_n_rings", "panel_body_n_circ"):
        if key in settings:
            value, prop = settings[key], PANEL_SETTINGS_PROPS[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) != int(value):
                raise InputError(f"'{where}.{key}' must be a whole number, got {value!r}.")
            counts[key] = integer(int(value), f"{where}.{key}", minimum=prop["minimum"], maximum=prop["maximum"])
    if not ac.bodies:
        return counts, None
    from ventorum.panel3d.body_mesh import BODY_N_CIRC, BODY_N_RINGS

    fit = None if counts else _fit_body_counts(ac)
    rings, circ, note = (BODY_N_RINGS, BODY_N_CIRC, None) if fit is None else fit
    return {"panel_body_n_rings": rings, "panel_body_n_circ": circ, **counts}, note


def _panel_counts(ac: Aircraft, n_span: int, n_chord: int, beta_deg: float,
                  body_counts: tuple[int, int] | None = None) -> tuple[int, int]:
    """Return the half-mesh and the solved panel counts of a 3D panel mesh, without solving.

    The body panels of ``ac.bodies`` (the body mesh of
    :func:`ventorum.panel3d.body_mesh.mesh_body`) are included in both
    counts. A wing on a body has one closed mesh with its own rings at the
    root chord (:mod:`ventorum.panel3d.junction`), and its count comes from
    that mesh.

    Parameters
    ----------
    ac : Aircraft
        Case geometry. A surface with its own ``n_panels`` keeps it.
    n_span : int
        Spanwise panels per semi-span of the surfaces without their own count [-].
    n_chord : int
        Chordwise panels per surface [-].
    beta_deg : float
        Sideslip angle [deg]. A nonzero value solves the full mesh.
    body_counts : tuple of (int, int) or None, optional
        Axial base intervals and panels around the body of each body mesh
        [-]. None uses the default counts.

    Returns
    -------
    tuple of int
        (half-mesh panels, solved panels) [-]. The solver folds the
        symmetry (solves the half mesh) only when every surface is
        symmetric, every body has the plane of symmetry y = 0 and the
        sideslip is zero.

    Raises
    ------
    InputError
        If a surface touches a body outside the envelope of
        :func:`ventorum.panel3d.junction.check_junction`.
    """
    from ventorum.bodies import check_body_support
    from ventorum.panel3d.body_mesh import BODY_N_CIRC, BODY_N_RINGS, mesh_body

    n_rings, n_circ = (BODY_N_RINGS, BODY_N_CIRC) if body_counts is None else body_counts
    if ac.surfaces and check_body_support(ac, "panel3d") is not None:
        from ventorum.panel3d.junction import _half_panel_count

        surface = ac.surfaces[0]
        half = _half_panel_count(surface, ac.bodies[0], int(n_chord),
                                 int(surface.n_panels if surface.n_panels is not None else n_span),
                                 int(n_rings), int(n_circ))
        return half, half if abs(float(beta_deg)) <= 1e-12 else 2 * half
    total_half_panels = sum(
        (2 * int(s.n_panels if s.n_panels is not None else n_span) + 1) * int(n_chord)
        for s in ac.surfaces
    )
    bodies = list(getattr(ac, "bodies", []) or ())
    body_half = 0
    body_full = 0
    for body in bodies:
        full_count = int(np.asarray(mesh_body(body, int(n_rings), int(n_circ), half=False).panels).shape[0])
        body_full += full_count
        body_half += full_count // 2 if _panel_body_half_supported(body) else full_count
    is_symmetric_mesh = (
        all(s.is_symmetric for s in ac.surfaces)
        and abs(float(beta_deg)) <= 1e-12
        and all(_panel_body_half_supported(body) for body in bodies)
    )
    if is_symmetric_mesh:
        total_half_panels += body_half
        return total_half_panels, total_half_panels
    total_half_panels += body_half
    solved_panels = sum(
        (2 * (2 * int(s.n_panels if s.n_panels is not None else n_span) + 1) * int(n_chord))
        if s.is_symmetric
        else ((2 * int(s.n_panels if s.n_panels is not None else n_span) + 2) * int(n_chord))
        for s in ac.surfaces
    )
    solved_panels += body_full
    return total_half_panels, solved_panels


def _panel_component_loads_payload(result: Any) -> list[dict[str, Any]] | None:
    """Return the per-component loads of a 3D panel result as JSON-safe rows."""
    details = getattr(result, "details", None)
    loads = details.get("component_loads") if isinstance(details, dict) else None
    if loads is None:
        return None
    rows: list[dict[str, Any]] = []
    for load in loads:
        rows.append({
            "name": str(load.name),
            "kind": str(load.kind),
            "component": int(load.component),
            "n_panels": int(load.n_panels),
            "force_N": [rnd(float(v)) for v in np.asarray(load.force, dtype=float).reshape(3)],
            "moment_Nm": [rnd(float(v)) for v in np.asarray(load.moment, dtype=float).reshape(3)],
            "CL": rnd(load.CL),
            "CD_pressure": rnd(load.CD_pressure),
            "CY": rnd(load.CY),
            "Cl": rnd(load.Cl),
            "Cm": rnd(load.Cm),
            "Cn": rnd(load.Cn),
        })
    return rows


def _panel_ignored_airfoil_note(wing: Any, aircraft: Any, ac: Aircraft) -> str | None:
    """Return a warning note when the input specifies linear airfoil keys that the 3D panel method ignores."""
    has_airfoil = False
    subkeys: list[str] = []

    def _add(k: str) -> None:
        if k not in subkeys:
            subkeys.append(k)

    surf_dicts: list[dict[str, Any]] = []
    for raw in (wing, aircraft):
        if isinstance(raw, dict):
            if isinstance(raw.get("surfaces"), list):
                surf_dicts.extend(s for s in raw["surfaces"] if isinstance(s, dict))
            else:
                surf_dicts.append(raw)

    for s_dict in surf_dicts:
        if "airfoil" in s_dict:
            has_airfoil = True
            af_val = s_dict["airfoil"]
            if isinstance(af_val, dict):
                for k in af_val:
                    _add(str(k))
        sections = s_dict.get("sections")
        if isinstance(sections, list):
            for sec_dict in sections:
                if isinstance(sec_dict, dict) and "airfoil" in sec_dict:
                    has_airfoil = True
                    af_val = sec_dict["airfoil"]
                    if isinstance(af_val, dict):
                        for k in af_val:
                            _add(str(k))

    if not surf_dicts:
        from ventorum.core.datatypes import LinearAirfoil

        for surf in ac.surfaces:
            for sec in surf.sections:
                af = getattr(sec, "airfoil", None)
                if isinstance(af, LinearAirfoil):
                    if abs(float(af.a0) - 2.0 * np.pi) > 1e-12:
                        has_airfoil = True
                        _add("a0_per_rad")
                    if abs(float(af.alpha_L0)) > 1e-12:
                        has_airfoil = True
                        _add("alpha_L0_deg")
                    if abs(float(af.Cd0)) > 1e-12:
                        has_airfoil = True
                        _add("cd0")
                    if abs(float(af.Cm0)) > 1e-12:
                        has_airfoil = True
                        _add("cm0")
                elif af is not None:
                    has_airfoil = True

    if not has_airfoil:
        return None
    if subkeys:
        keys_txt = "airfoil (" + ", ".join(subkeys) + ")"
    else:
        keys_txt = "airfoil"
    return (
        f"Warning: ignored airfoil input {keys_txt}; the 3D panel method uses the section shape only "
        "(give 'shape' on the surface or sections)."
    )


@_tool
def panel_analysis(
    wing: Any = None,
    aircraft: Any = None,
    flight_condition: dict[str, Any] | None = None,
    n_chord: int | None = None,
    n_span: int | None = None,
    cp: bool = False,
    settings: dict[str, Any] | None = None,
    detail_level: str = "standard",
    axes: str = "body",
    return_mesh: bool = False,
) -> dict[str, Any]:
    """Aerodynamic analysis with the 3D potential-flow panel method (Ventorum-3DP).

    Parameters
    ----------
    wing : dict or None
        One surface specification.
    aircraft : dict or None
        Several surfaces with reference values and moment reference point.
        A body alone is given with an empty or omitted ``surfaces`` list
        and ``bodies``.
    flight_condition : dict or None
        Free-stream flight condition (speed, angles, density, optional ground height).
    n_chord : int or None
        Chordwise panel count per surface [-]. Default 40.
    n_span : int or None
        Spanwise panels per semi-span [-]. Default 80.
    cp : bool, default=False
        True to return panel pressure coefficients Cp [-] and panel centroids [m] in the result.
    settings : dict or None
        Panel solver settings (n_chord, n_panels, spacing, panel_kutta, panel_backend, panel_ground_solver, panel_cache,
        panel_body_n_rings, panel_body_n_circ). Without the two body counts a body whose default mesh is above the
        panel cap gets smaller counts, and a note gives them. An aircraft without bodies does not use the two counts.
    detail_level : 'summary', 'standard' or 'full'
        Detail level of the output.
    axes : 'body', 'stability', 'wind' or 'all'
        Axis system of the moment coefficients.
    return_mesh : bool, default=False
        Include the solved mesh. Its ``nodes_m`` are coordinates [m] in
        geometry axes. Its ``panels`` are zero-based node indices in Cp order.
    """
    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft, allow_bodies_only=True)
    for surf in ac.surfaces:
        if getattr(surf, "controls", None):
            raise InputError(
                "The controls of the panel method are not exposed yet in the agent tools. "
                "Remove 'controls' from the surface definition."
            )

    include_cp = boolean(cp, "cp") if cp is not None else False
    include_mesh = boolean(return_mesh, "return_mesh")
    sett_dict = check_keys({} if settings is None else settings, PANEL_SETTINGS_PROPS, "settings")

    kutta = string(sett_dict.get("panel_kutta", "morino"), "settings.panel_kutta", PANEL_SETTINGS_PROPS["panel_kutta"]["enum"])
    spacing = parse_spacing(sett_dict.get("spacing", "auto"))

    c = parse_condition(flight_condition, allow_mach=False)
    dl = parse_detail_level(detail_level)
    ax = parse_axes(axes)

    def _whole(name: str, value) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) != int(value):
            raise InputError(f"'{name}' must be a whole number, got {value!r}.")
        return int(value)

    if n_chord is not None:
        n_chord = _whole("n_chord", n_chord)
    if n_span is not None:
        n_span = _whole("n_span", n_span)
    if "n_chord" in sett_dict:
        sett_dict["n_chord"] = _whole("settings.n_chord", sett_dict["n_chord"])
    if "n_panels" in sett_dict:
        sett_dict["n_panels"] = _whole("settings.n_panels", sett_dict["n_panels"])
    if n_chord is not None and "n_chord" in sett_dict and int(n_chord) != int(sett_dict["n_chord"]):
        raise InputError(
            f"Top-level 'n_chord' ({n_chord}) differs from 'settings.n_chord' ({sett_dict['n_chord']}). "
            "Give only one or use the same value."
        )
    if n_span is not None and "n_panels" in sett_dict and int(n_span) != int(sett_dict["n_panels"]):
        raise InputError(
            f"Top-level 'n_span' ({n_span}) differs from 'settings.n_panels' ({sett_dict['n_panels']}). "
            "Give only one or use the same value."
        )

    if n_chord is not None:
        nc = integer(n_chord, "n_chord", minimum=4, maximum=200)
    elif "n_chord" in sett_dict:
        nc = integer(sett_dict["n_chord"], "settings.n_chord", minimum=4, maximum=200)
    else:
        nc = 40

    if n_span is not None:
        ns = integer(n_span, "n_span", minimum=4, maximum=400)
    elif "n_panels" in sett_dict:
        ns = integer(sett_dict["n_panels"], "settings.n_panels", minimum=4, maximum=400)
    else:
        ns = 80

    body_counts, mesh_note = _panel_body_counts(ac, sett_dict, "settings")
    total_half_panels, solved_panels = _panel_counts(
        ac, ns, nc, float(c.get("beta_deg", 0.0)),
        (body_counts["panel_body_n_rings"], body_counts["panel_body_n_circ"]) if ac.bodies else None)
    _check_panel_mesh(total_half_panels)

    n_configs = 1
    est_ops = n_configs * (float(solved_panels) ** 3 / 3.0)
    _check_panel_work(est_ops, n_configs, solved_panels)

    backend = string(sett_dict.get("panel_backend", "auto"), "settings.panel_backend", ["auto", "numpy", "numba", "tenuon", "gpu"])
    ground_solver = string(sett_dict.get("panel_ground_solver", "auto"), "settings.panel_ground_solver", ["auto", "direct", "krylov"])
    cache = boolean(sett_dict["panel_cache"], "settings.panel_cache") if "panel_cache" in sett_dict else True

    solver_sett = SolverSettings(
        solver_type="panel3d",
        n_panels=ns,
        n_chord=nc,
        panel_kutta=kutta,
        spacing=spacing,
        panel_backend=backend,
        panel_ground_solver=ground_solver,
        panel_cache=cache,
        **body_counts,
    )

    fc = make_flight_condition(c)
    from ventorum.solvers.factory import make_solver

    solver = make_solver("panel3d")
    res = solver.solve(ac, fc, solver_sett)

    airfoil_note = _panel_ignored_airfoil_note(wing, aircraft, ac)
    notes = list(res.details.get("notes", []))
    if mesh_note is not None:
        notes.insert(0, mesh_note)
    if airfoil_note is not None:
        if airfoil_note not in notes:
            notes.append(airfoil_note)
        res.details.setdefault("notes", [])
        if airfoil_note not in res.details["notes"]:
            res.details["notes"].append(airfoil_note)
        if res.totals.trust is not None and airfoil_note not in res.totals.trust.warnings:
            res.totals.trust.warnings.append(airfoil_note)

    m = metrics_payload(res)
    # CD is the Trefftz-plane induced drag: on a panel mesh it converges
    # faster than the pressure integral (see the theory manual, Ventorum-3DP).
    # L/D uses the same CD. The pressure integral stays as CD_pressure. The
    # panel method has no profile drag, so the payload has no CDp key.
    cd_trefftz = float(res.totals.CDi)
    m.pop("CDp", None)
    m["CD"] = rnd(cd_trefftz, 7)
    m["CD_pressure"] = rnd(res.totals.CDi_nearfield, 7)
    m["CDi"] = rnd(cd_trefftz, 7)
    m["CDi_trefftz"] = rnd(cd_trefftz, 7)
    m["L_over_D"] = rnd(lift_to_drag(res.totals.CL, cd_trefftz), 3)
    m["drag_basis"] = ("CDi (Trefftz plane), potential flow: no profile drag. "
                       "CD_pressure is the surface pressure integral.")

    b_ref, c_ref = float(res.b_ref), float(res.c_ref)
    m["Cl"], m["Cm"], m["Cn"] = _apply_axes(
        res.totals.Cl, res.totals.Cm, res.totals.Cn, c["alpha_deg"], c["beta_deg"], ax,
        b_ref=b_ref, c_ref=c_ref,
    )
    if ax == "all":
        m["moments"] = moments_all_sets(
            res.totals.Cl, res.totals.Cm, res.totals.Cn, c["alpha_deg"], c["beta_deg"],
            b_ref=b_ref, c_ref=c_ref,
        )

    trust = trust_payload(res.totals.trust)
    dispatch = dict(res.details.get("dispatch", {}))

    rp = ac.moment_reference()
    where = "free air" if c["h_m"] is None else f"h={c['h_m']:g} m above the ground"
    device, precision = result_device_precision(res)
    summary = (
        f"[Ventorum RESULT] {ac.name}: CL={fmt(m['CL'], '.4f')}, CD={fmt(m['CD'], '.5f')} (Trefftz CDi, "
        f"no profile drag), CD_pressure={fmt(m['CD_pressure'], '.5f')}, L/D={fmt(m['L_over_D'], '.2f')} "
        f"(CL/CD), "
        f"Cm={fmt(m['Cm'], '.4f')} about {_fmt_point(rp)} m. "
        f"Condition: alpha={c['alpha_deg']:g} deg, beta={c['beta_deg']:g} deg, V={c['V_inf_m_s']:g} m/s, "
        f"{where}. Solver: panel3d, converged={bool(res.converged)}. "
        f"{device_summary_text(device, precision)}"
    )
    if res.totals.trust is not None:
        t = res.totals.trust
        drag = f", drag {t.drag_rating}" if t.drag_rating != t.rating else ""
        summary += f" Trust {t.score:.2f} ({t.rating}{drag}), {len(t.warnings)} warning(s)."

    out: dict[str, Any] = {
        "status": "success",
        "executive_summary": summary,
        "metrics": m,
        "trust": trust,
        "notes": notes,
        "dispatch": dispatch,
        "condition_used": condition_payload(c),
        "settings_used": {
            "solver": "panel3d",
            "n_chord": nc,
            "n_span": ns,
            "spacing": solver_sett.spacing,
            "panel_kutta": solver_sett.panel_kutta,
            "solved_panels": solved_panels,
            "half_mesh_panels": total_half_panels,
            "panel_backend": solver_sett.panel_backend,
            "panel_ground_solver": solver_sett.panel_ground_solver,
            "panel_cache": solver_sett.panel_cache,
            **(body_counts if ac.bodies else {}),
            **({} if mesh_note is None else {"mesh_note": mesh_note}),
        },
        "axes": ax,
    }
    component_loads = _panel_component_loads_payload(res)
    if component_loads is not None:
        out["component_loads"] = component_loads
    if include_mesh:
        mesh = res.details["mesh"]
        nodes = [[rnd(coord, 6) for coord in point] for point in np.asarray(mesh.nodes)]
        out["mesh"] = {"nodes_m": nodes, "panels": np.asarray(mesh.panels).tolist()}
    if include_cp:
        raw_cp = res.details.get("cp")
        out["cp"] = raw_cp.tolist() if hasattr(raw_cp, "tolist") else raw_cp
        mesh = res.details.get("mesh")
        if mesh is not None:
            from ventorum.panel3d.kernels import _precompute_geometry

            corners = np.asarray(mesh.nodes)[np.asarray(mesh.panels)]
            geom = _precompute_geometry(corners)
            centroids_list = [[rnd(coord, 6) for coord in pt] for pt in geom.centroid]
            out["panel_centroids_m"] = centroids_list
    if dl in ("standard", "full"):
        out["geometry"] = geometry_payload(ac)
        out["sectional_diagnostics"] = sectional_payload(res)
    if dl == "full":
        out["spanwise_distributions"] = spanwise_payload(res)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Polar sweep
# ═══════════════════════════════════════════════════════════════════════════════

def _gpu_takes(n_cases: int, n_panels: int) -> bool:
    """Return True if the GPU pipelines take a batch of *n_cases* on a lattice of *n_panels* panels (free air)."""
    from ventorum import gpu

    return gpu.get_device() != "cpu" and gpu.use_gpu(float(n_cases) * float(n_panels) ** 2, "vlm", n_cases, n_panels)


def _batched_polar(ac: Aircraft, sett: SolverSettings, conditions: list[FlightCondition],
                   alphas: list[float]) -> list[tuple]:
    """Solve the angles of a lattice polar out of ground effect as one batch.

    Each angle gets the result of a single solve (``vt.analyze``) to
    round-off: the batch shares the kernel cache of the lattice, so the fixed
    part and the wake part are added in a different order. Returns the items
    ``(alpha, result, None, settings)`` of the polar table.
    """
    from ventorum.solvers.factory import make_solver
    from ventorum.utils.validation import validate_aircraft, validate_flight_condition, validate_solver_settings

    # The same steps as vt.analyze and LatticeSolver.solve, once for all angles.
    for fc in conditions:
        validate_flight_condition(fc)
    validate_solver_settings(sett)
    solver = make_solver(resolve_solver_type(sett.solver_type))
    aircraft = ac.clone()
    validate_aircraft(aircraft)
    fp = lattice_cache.surfaces_fingerprint(aircraft)
    geo = lattice_cache.geometry_info(fp, aircraft)
    aircraft.compute_reference_values(auto=geo["auto_ref"])
    rp = aircraft.moment_reference()
    lattice = solver.build(aircraft, sett, conditions[0], None, rp, fingerprint=fp)
    results = solver.solve_batch(lattice, conditions, sett, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref,
                                 ref_point=rp, main_surface=geo["main"], continuation=False)
    out = []
    for a, fc, res in zip(alphas, conditions, results):
        res.condition = fc
        out.append((a, res, None, sett))
    return out



@_tool
def polar_sweep(
    wing: Any = None,
    aircraft: Any = None,
    alpha_start_deg: float | None = None,
    alpha_end_deg: float | None = None,
    alpha_step_deg: float | None = None,
    flight_condition: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    detail_level: str = "standard",
    axes: str = "body",
    hysteresis: bool = False,
) -> dict[str, Any]:
    """Sweep of the angle of attack with the lift slope and the maximum L/D.

    ``flight_condition`` takes the same keys as :func:`wing_analysis`
    without ``alpha_deg``. In ground effect all angles use one mesh: the
    largest automatic chordwise count over the angles (the angle with the
    smallest gap to the ground), reduced to the mesh limit if needed. The
    ``axes`` input selects the axis
    system of Cm (``"body"`` by default, ``"all"`` adds the three moment
    sets to each row). With ``detail_level="full"``, ``dispatch`` is a list
    with one entry per row of ``polar_table``: the dispatch record of that
    angle, or None for a failed angle or a solver without a record.

    Each row of ``polar_table`` gives ``trust_score``, ``trust_rating``, ``drag_rating`` and
    ``warnings``, the short labels of its trust warnings (at most 3, the
    count of the others in ``warnings_not_shown``). ``polar_summary`` gives
    ``trust_rating_lowest``, ``trust_score_min``,
    ``trust_alpha_deg_at_lowest`` and ``warnings``: each kind of warning
    once, with the full text at the angle of the lowest score and the
    angles that have it (at most 6, the count of the others in
    ``warnings_not_shown``). These keys are at every detail level.

    With ``settings.report_condition`` true, each valid row of
    ``polar_table`` gives ``condition_number``, the 1-norm condition
    estimate of the system matrix of that angle [-] (None when the solve
    does not give it: on the GPU, for the Fourier solver, or for a matrix
    that is singular). ``polar_summary`` then gives
    ``condition_number_max`` and ``condition_number_alpha_deg_at_max``
    at every detail level.

    With ``hysteresis`` true the sweep is the nonlinear lifting-line
    hysteresis sweep: the rows are the up branch and each result carries
    the down branch, which can lower the trust rating. Each row gives
    ``hysteresis`` with ``other_CL``, ``differ`` and ``differing_deg``; the
    row ``warnings`` keeps the ``Hysteresis`` label when the branches
    differ. Only solver ``"nonlinear"`` supports the option.
    """
    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    missing = [k for k, v in (("alpha_start_deg", alpha_start_deg), ("alpha_end_deg", alpha_end_deg),
                              ("alpha_step_deg", alpha_step_deg)) if v is None]
    if missing:
        raise InputError(f"missing required argument(s): {', '.join(missing)}.")
    c = parse_condition(flight_condition,
                        allow=("V_inf_m_s", "beta_deg", "rho_kg_m3", "altitude_m", "h_m", "mach"))
    sett = parse_settings(settings)
    dl = parse_detail_level(detail_level)
    ax = parse_axes(axes)
    hysteresis = boolean(hysteresis, "hysteresis")
    a0 = number(alpha_start_deg, "alpha_start_deg", minimum=-30, maximum=30)
    a1 = number(alpha_end_deg, "alpha_end_deg", minimum=-30, maximum=30)
    da = number(alpha_step_deg, "alpha_step_deg", minimum=MIN_ALPHA_STEP_DEG, maximum=30)
    if a1 < a0:
        raise InputError(f"alpha_end_deg ({a1}) must be >= alpha_start_deg ({a0}).")
    n = int(np.floor((a1 - a0) / da + 1e-9)) + 1
    if n > MAX_POLAR_POINTS:
        raise InputError(f"The sweep has {n} angles; the limit is {MAX_POLAR_POINTS}. Use a larger step.")
    alphas = [round(a0 + k * da, 10) for k in range(n)]
    _check_method(ac, sett.solver_type, sett.wake_alignment, c["h_m"] is not None)
    if hysteresis and resolve_solver_type(sett.solver_type) != "nonlinear":
        raise InputError("hysteresis is available only for the nonlinear lifting line (solver='nonlinear').")

    def _sweep_work(s: SolverSettings) -> int:
        if c["h_m"] is not None:
            # In ground effect all angles use one mesh: the largest automatic
            # n_chord over the angles, capped (see _common_settings).
            pinned, _ = _common_settings(ac, s, _strip_count(ac, s),
                                         [make_flight_condition(c, alpha_deg=a) for a in alphas])
            return len(alphas) * _lattice_work(
                ac, _planned_panels(ac, pinned), pinned,
                condition=make_flight_condition(c, alpha_deg=alphas[0]))
        # Out of ground effect the automatic n_chord does not change with the
        # angle, but it depends on the controls: resolve it with a condition.
        panels = _planned_panels(ac, s, make_flight_condition(c, alpha_deg=alphas[0]))
        return len(alphas) * _lattice_work(ac, panels, s, extra_onset=_uses_lattice_chord(ac, s))

    _mesh_alphas = alphas if c["h_m"] is not None else alphas[:1]
    sett, fit = _fit_span(
        ac, sett, settings,
        lambda s: _largest_panels(ac, s, [(make_flight_condition(c, alpha_deg=a), None, None)
                                          for a in _mesh_alphas]),
        _sweep_work)
    strips = _check_mesh(ac, sett)
    estimate = _sweep_work(sett)
    _check_call_work(
        estimate,
        "fewer angles (smaller range or larger alpha_step_deg) or fewer panels "
        "(smaller n_panels or n_chord)")
    capped: list[SolverSettings] = []
    fixed: SolverSettings | None = None

    def run(a: float, s: SolverSettings | None = None):
        fc = make_flight_condition(c, alpha_deg=a)
        try:
            fresh = s is None
            s = _case_settings(ac, sett, strips, fc) if s is None else s
            if fresh and s is not sett:
                capped.append(s)
            return a, vt.analyze(ac.clone(), fc, s), None, s
        except (GroundStrikeError, ValidityError) as exc:
            return a, None, exc, s

    in_ground = c["h_m"] is not None
    if hysteresis:
        if in_ground:
            fixed, was_capped = _common_settings(ac, sett, strips,
                                                 [make_flight_condition(c, alpha_deg=a) for a in alphas])
            if was_capped:
                capped.append(fixed)
            use_sett = fixed
        else:
            use_sett = sett
        from ventorum.solvers.factory import make_solver

        solver_inst = make_solver(resolve_solver_type(use_sett.solver_type))
        cond0 = make_flight_condition(c, alpha_deg=alphas[0])
        results = solver_inst.solve_sweep(ac.clone(), cond0, use_sett, np.radians(np.asarray(alphas, dtype=float)),
                                          hysteresis=True)
        outputs = [(a, r, None, use_sett) for a, r in zip(alphas, results)]
    elif in_ground:
        # One mesh for all angles: the largest automatic chordwise count over
        # the angles (the angle with the smallest gap to the ground), reduced
        # to the mesh limit if needed. An angle that strikes the ground gives
        # the smallest count, so it does not set the mesh.
        fixed, was_capped = _common_settings(ac, sett, strips,
                                             [make_flight_condition(c, alpha_deg=a) for a in alphas])
        if was_capped:
            capped.append(fixed)
        outputs = list(run_cases(lambda a: run(a, fixed), alphas, estimate_panels(ac, fixed), "auto"))
    elif (resolve_solver_type(sett.solver_type) in ("linear", "nonlinear")
          or (resolve_solver_type(sett.solver_type) == "vlm"
              and (size_class(_plan_panels(ac, sett, make_flight_condition(c, alpha_deg=alphas[0]))) == "small"
                   or _gpu_takes(len(alphas), _planned_panels(ac, sett, make_flight_condition(c, alpha_deg=alphas[0]))))
              and _case_settings(ac, sett, strips, make_flight_condition(c, alpha_deg=alphas[0])) is sett)):
        # Lifting lines, small vortex lattices and batches that the GPU takes:
        # one batch. A larger vortex lattice on the CPU gains more from cases
        # in parallel.
        outputs = _batched_polar(ac, sett, [make_flight_condition(c, alpha_deg=a) for a in alphas], alphas)
    else:
        outputs = run_cases(run, alphas, _plan_panels(ac, sett, make_flight_condition(c, alpha_deg=alphas[0])),
                            "auto")

    table: list[dict[str, Any]] = []
    ok: list[tuple[float, Any]] = []
    table_dispatch: list[dict[str, Any] | None] = []
    for a, res, err, _s in outputs:
        table_dispatch.append(dispatch_payload(res))
        if res is None:
            info = error_info(err)
            table.append({"alpha_deg": a, "status": "ground_strike" if info["type"] == "ground_strike"
                          else "refused", "message": info["message"]})
            continue
        m = metrics_payload(res)
        b_ref, c_ref = float(res.b_ref), float(res.c_ref)
        _, cm_ax, _ = _apply_axes(res.totals.Cl, res.totals.Cm, res.totals.Cn, a, c["beta_deg"],
                                  ax, b_ref=b_ref, c_ref=c_ref)
        device, precision = result_device_precision(res)
        tr = res.totals.trust
        trust_warnings = list(tr.warnings) if tr else []
        labels, n_more = row_warnings(trust_warnings) if tr else ([], 0)
        if hysteresis and tr:
            # Keep the branch-pair note label within the row cap.
            all_labels = list(dict.fromkeys(warning_label(w) for w in trust_warnings))
            priority = list(dict.fromkeys(
                warning_label(w) for w in trust_warnings
                if w.startswith(("Hysteresis:", "Two converged solutions:"))))
            if priority:
                labels = list(dict.fromkeys([*priority, *labels]))[:ROW_WARNINGS_CAP]
                n_more = max(0, len(all_labels) - len(labels))
        row: dict[str, Any] = {
            "alpha_deg": a, "CL": m["CL"], "CDi": m["CDi"], "CD": m["CD"],
            **_body_summary(ac, res),
            "L_over_D": m["L_over_D"], "Cm": cm_ax, "e": m["e"], "converged": m["converged"],
            "trust_score": rnd(tr.score, 3) if tr else None,
            "trust_rating": tr.rating if tr else None,
            "drag_rating": tr.drag_rating if tr else None,
            "warnings": labels,
            "status": "ok", "device": device, "precision": precision}
        if hysteresis:
            entry = res.details.get("hysteresis")
            if entry is not None:
                row["hysteresis"] = {
                    "other_CL": rnd(float(entry["other"]["CL"])),
                    "differ": bool(entry["differ"]),
                    "differing_deg": [float(v) for v in entry["differing_deg"]],
                }
        if n_more:
            row["warnings_not_shown"] = n_more
        if in_ground:
            row["n_chord"] = _used_n_chord(res)
        if sett.report_condition:
            row.update(_condition_fields(res))
        if ax == "all":
            row["moments"] = moments_all_sets(
                res.totals.Cl, res.totals.Cm, res.totals.Cn, a, c["beta_deg"],
                b_ref=b_ref, c_ref=c_ref)
        table.append(row)
        ok.append((a, res))

    if not ok:
        first = table[0]
        etype = "ground_strike" if first["status"] == "ground_strike" else "invalid_method"
        return error_payload(
            etype,
            f"No angle of attack in the sweep gave a result. "
            f"First error at alpha={first['alpha_deg']:g} deg "
            f"({first['status']}): {first['message']}",
            polar_table=table)

    a_ok = np.array([a for a, _ in ok])
    cl_ok = np.array([r.totals.CL for _, r in ok])
    summary: dict[str, Any] = {"n_points": n, "n_ok": len(ok), "n_failed": n - len(ok)}
    if len(ok) >= 2:
        slope, icpt = np.polyfit(np.radians(a_ok), cl_ok, 1)
        resid = cl_ok - (slope * np.radians(a_ok) + icpt)
        summary.update(
            CL_alpha_per_rad=rnd(slope, 4),
            CL_alpha_per_deg=rnd(slope * np.pi / 180.0, 5),
            alpha_zero_lift_deg=rnd(np.degrees(-icpt / slope), 3) if abs(slope) > 1e-9 else None,
            fit_max_abs_residual_CL=rnd(np.max(np.abs(resid)), 5),
            fit_note="Linear least-squares fit of CL over all valid angles. A large residual means CL is "
                     "not linear in this range.",
        )
    else:
        summary["CL_alpha_per_rad"] = None
        summary["fit_note"] = "Only one valid angle; no lift slope."

    profile = all(r.totals.CD_total is not None and r.totals.CDp is not None for _, r in ok)
    best_ld, best_a = None, None
    for a, r in ok:
        cd, _, ld = drag_and_ld(r.totals)
        if ld is not None and r.totals.CL > 0 and (best_ld is None or ld > best_ld):
            best_ld, best_a = ld, a
    summary["max_L_over_D"] = rnd(best_ld, 3)
    summary["alpha_at_max_L_over_D_deg"] = best_a
    summary["drag_basis"] = ("CD_total (induced + profile)" if profile
                             else "CDi only: the airfoils have no profile drag, cd0 = 0")
    if not profile:
        summary["L_over_D_note"] = ("With induced drag only, L/D = 1/(k*CL) increases without limit as CL "
                                    "goes to zero, so the maximum is at the smallest positive CL of the "
                                    "sweep. Give the airfoil a cd0 for a useful maximum L/D.")
    if best_ld is not None and best_a is not None and best_a in (alphas[0], alphas[-1]):
        summary["max_L_over_D_at_sweep_end"] = True

    # Trust of the sweep: the lowest rating and the union of the warnings.
    rated = [(a, r.totals.trust) for a, r in ok
             if r.totals.trust is not None and r.totals.trust.rating in _RATING_ORDER]
    low = min(rated, key=lambda it: (_RATING_ORDER[it[1].rating], it[1].score)) if rated else None
    union, n_more = merge_warnings(
        [(a, r.totals.trust.score, list(r.totals.trust.warnings)) for a, r in ok if r.totals.trust is not None],
        "alpha_deg")
    summary["trust_rating_lowest"] = low[1].rating if low else None
    summary["drag_rating_lowest"] = min((t.drag_rating for _, t in rated), key=_RATING_ORDER.get, default=None)
    summary["trust_score_min"] = rnd(low[1].score, 3) if low else None
    summary["trust_alpha_deg_at_lowest"] = low[0] if low else None
    summary["warnings"] = union
    summary["warnings_not_shown"] = n_more
    if sett.report_condition:
        summary.update(_condition_max(table, "alpha_deg"))
    summary["trust_note"] = ("warnings lists each kind of warning once: the text at the angle with the "
                             "lowest trust score, and every angle that has it. The rows give the short "
                             "labels of their warnings.")

    slope_txt = (f"CL_alpha={fmt(summary['CL_alpha_per_rad'], '.3f')}/rad"
                 if summary.get("CL_alpha_per_rad") is not None else "CL_alpha not available")
    ld_txt = (f"max L/D={best_ld:.2f} at alpha={best_a:g} deg ({summary['drag_basis']})" if best_ld is not None
              else "no positive-lift point for L/D")
    exec_summary = (f"[Ventorum RESULT] Polar of {ac.name} from {a0:g} to {alphas[-1]:g} deg "
                    f"({len(ok)} of {n} angles valid): {slope_txt}, {ld_txt}.")
    if len(ok) < n:
        exec_summary += f" {n - len(ok)} angle(s) failed; see polar_table."
    if low is not None:
        low_labels = list(dict.fromkeys(warning_label(w) for w in low[1].warnings))[:2]
        exec_summary += (f" Lowest trust {low[1].rating} ({low[1].score:.3f}) at alpha={low[0]:g} deg"
                         + (f": {'; '.join(low_labels)}." if low_labels else "."))
    device_all, precision_all = computation_device_precision([r for _, r in ok])
    exec_summary += f" {device_summary_text(device_all, precision_all)}"

    note_sett = capped[0] if capped else fixed
    settings_used = {**settings_payload(sett, ok[0][1]), **_mesh_note(bool(capped), note_sett, fit)}
    settings_used["device"] = device_all
    settings_used["precision"] = precision_all
    out: dict[str, Any] = {
        "status": "success",
        "executive_summary": exec_summary,
        "polar_summary": summary,
        "condition_used": {k: v for k, v in condition_payload(c).items() if k != "alpha_deg"},
        "settings_used": settings_used,
        "axes": ax,
    }
    if dl == "summary":
        failed = [row for row in table if row["status"] != "ok"]
        if failed:
            out["failed_points"] = failed
    else:
        out["polar_table"] = table
        out["geometry"] = geometry_payload(ac)
    if dl == "full":
        out["trust_per_point"] = [{"alpha_deg": a, **trust_payload(r.totals.trust)} for a, r in ok]
        out["dispatch"] = table_dispatch
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Ground effect
# ═══════════════════════════════════════════════════════════════════════════════

def _k_factor(cl: float, cdi: float) -> float | None:
    return cdi / (cl * cl) if abs(cl) > 1e-6 else None


_RATING_ORDER = {"UNRELIABLE": 0, "LOW": 1, "MODERATE": 2, "HIGH": 3}


def _row_trust(res: Any) -> tuple[float | None, str | None, str | None, list[str], bool | None]:
    """Return the score, overall and drag ratings, warnings and convergence of a ground-effect result.

    The trust comes from the solver result of *res*; the library computes it
    with the ground gap (h_min/c), so extreme proximity lowers the rating.
    """
    sol = getattr(res, "solver_result", None)
    trust = getattr(getattr(sol, "totals", None), "trust", None)
    if trust is None:
        return None, None, None, [], bool(getattr(sol, "converged", False)) if sol is not None else None
    return rnd(trust.score, 3), trust.rating, trust.drag_rating, list(trust.warnings), bool(sol.converged)


_IRODOV_DEFINITION = (
    "x_alpha and x_h are the pitch and height aerodynamic centres in metres aft of the moment reference "
    "point (the pivot). irodov_margin = (x_alpha - x_h)/c_ref; height-pitch static stability needs a "
    "margin > 0 (x_h ahead of x_alpha; R. D. Irodov 1970). The criterion applies when the moment "
    "reference point is the centre of gravity.")


#: Rating of the height centre and the Irodov margin of a lifting line in the texts of the tools
#: (see :func:`ventorum.core.trust._lifting_line_height_note`).
_LINE_MARGIN_RATING = "UNRELIABLE for a lifting line: use solver 'vlm'"


def _irodov_verdict(margin: float | None, error: str | None = None) -> str:
    """Return the verdict text of an Irodov margin."""
    if margin is None:
        return f"not available ({error})" if error else "not available"
    return "stable (margin > 0)" if margin > 0 else "unstable (margin <= 0)"


def _irodov_state(ac: Aircraft, condition: FlightCondition, settings: SolverSettings) -> tuple[Any, str | None]:
    """Compute the Irodov margin of one flight state with :func:`ventorum.height_derivatives`.

    The derivatives are local central differences about *condition*: alpha
    +/- 0.5 deg at constant height of the pivot (the moment reference point
    of *ac*) and h +/- 5 % of the smallest clearance at constant attitude,
    on the mesh of *settings*.

    Parameters
    ----------
    ac : Aircraft
        Geometry. Its moment reference point is the pivot.
    condition : FlightCondition
        Flight state. ``condition.h`` [m] is the height of the pivot.
    settings : SolverSettings
        Solver settings of the cases (give a fixed ``n_chord`` for the same
        mesh as the other cases of the tool).

    Returns
    -------
    tuple of (HeightDerivativesResult or None, str or None)
        The result, or None and the reason when a stepped case touches the
        ground or the solver refuses a case.
    """
    try:
        return vt.height_derivatives(ac.clone(), condition, settings), None
    except (GroundStrikeError, ValidityError, ValueError) as exc:
        return None, str(exc) or type(exc).__name__


def _irodov(ac, ok, alpha, phi, beta, V, rho, rp, fixed, c_ref, dl, only_lowest):
    """Irodov height-pitch margins at the valid heights. Return (payload, summary text, case trust).

    The case trust has one entry per solved height with the lowest trust of
    its solved cases. The Irodov rows have the same trust, but the rows of a
    lifting line are UNRELIABLE (see
    :func:`ventorum.core.trust._lifting_line_height_note`).

    The derivatives at each height come from :func:`ventorum.height_derivatives`
    (local central differences with a small step, same mesh), not from the
    height grid of the call. With *only_lowest*, only the lowest valid height
    is computed (the work budget does not allow all heights).
    """
    from ventorum.core.trust import _lifting_line_height_note

    a_rad, b_rad, p_rad = (float(np.radians(v)) for v in (alpha, beta, phi))
    targets = ok[:1] if only_lowest else list(ok)
    height_note = _lifting_line_height_note(ok[0][1].solver_type, "x_h, irodov_margin and Cm_h of the Irodov rows")
    cases: list[dict[str, Any]] = []

    def one(item):
        h, res = item
        fc = FlightCondition(V_inf=V, alpha=a_rad, beta=b_rad, phi=p_rad, rho=rho, h=float(res.h_ref))
        return (h, *_irodov_state(ac, fc, fixed))

    done = {h: (hd, err) for h, hd, err in run_cases(one, targets, estimate_panels(ac, fixed), "auto")}
    irows = []
    for h, res in ok:
        row: dict[str, Any] = {"h_m": h, "h_over_c": rnd(h / c_ref, 5), "pivot_h_m": rnd(res.h_ref, 5),
                               "trust_score": None, "trust_rating": None, "stepped_trust_min": None}
        if h not in done:
            row.update(x_alpha_m=None, x_h_m=None, x_alpha_over_c=None, x_h_over_c=None, irodov_margin=None,
                       verdict="not computed (work budget: only the lowest valid height)", h_step_m=None)
            irows.append(row)
            continue
        hd, err = done[h]
        if hd is not None:
            info = stepped_trust_payload(hd.stepped_trust_min)
            trust = hd.base.totals.trust
            case = {"h_m": h, "trust_score": rnd(info["score"] if info is not None else trust.score, 3),
                    "trust_rating": info["rating"] if info is not None else trust.rating}
            cases.append(case)
            if height_note is None:
                row.update(case)
            else:
                row.update(trust_score=0.0, trust_rating="UNRELIABLE")
            row.update(stepped_trust_min=info)
        iro = hd.irodov if hd is not None else {}
        xa, xh, mg = iro.get("x_alpha_m"), iro.get("x_h_m"), iro.get("margin")
        row.update(x_alpha_m=rnd(xa, 5), x_h_m=rnd(xh, 5),
                   x_alpha_over_c=rnd(xa / c_ref, 5) if xa is not None else None,
                   x_h_over_c=rnd(xh / c_ref, 5) if xh is not None else None,
                   irodov_margin=rnd(mg, 5),
                   verdict=_irodov_verdict(rnd(mg, 12), err if hd is None else "a lift slope is near zero or at the round-off level of the solve"),
                   h_step_m=rnd(hd.steps["h_m"], 6) if hd is not None else None)
        if dl == "full" and hd is not None:
            row["derivatives"] = {"CL_alpha_per_rad": rnd(hd.derivatives["CL_alpha"]),
                                  "Cm_alpha_per_rad": rnd(hd.derivatives["Cm_alpha"]),
                                  "CL_h": rnd(hd.derivatives["CL_h"]), "Cm_h": rnd(hd.derivatives["Cm_h"])}
        irows.append(row)
    notes = [
        f"{_IRODOV_DEFINITION} Pivot: {[rnd(v, 5) for v in rp]} m; give the centre of gravity as ref_point_m.",
        "Derivatives at each height from height_derivatives: local central differences about the flight "
        "state of the row, alpha +/- 0.5 deg at constant height of the pivot and h +/- 5 % of the smallest "
        f"clearance (h_step_m) at constant attitude, with the same chordwise mesh (n_chord={fixed.n_chord}) "
        "as the rows. The height grid of the call gives only the rows; it does not set the difference step, "
        "so the margin does not depend on the spacing of heights_m or on height_ref.",
        f"The Irodov cases use the bank angle ({phi:g} deg) and the sideslip ({beta:g} deg) of the rows. "
        "pivot_h_m is the height of the pivot above the ground in the row state.",
    ]
    if height_note is not None and cases:
        notes.append(f"{height_note} The trust of the aerodynamic rows and of the summary does not include this rating.")
    if only_lowest:
        notes.append("The work budget does not allow the Irodov cases at every height: the margin is computed "
                     "only at the lowest valid height. Give fewer heights or fewer panels for all heights.")
    for row in irows:
        info = row["stepped_trust_min"]
        if info is not None:
            notes.append(f"Irodov at h={row['h_m']:g} m: the stepped case '{info['case']}' has a lower trust "
                         f"({info['rating']}, score {info['score']:.3f}) than the base case "
                         f"({info['base_rating']}, score {info['base_score']:.3f}); see stepped_trust_min. "
                         "The Irodov row trust and the summary include this lower trust; "
                         "the aerodynamic row keeps the base-case trust.")
    failed = [r for r in irows if r["verdict"].startswith("not available")]
    if failed:
        notes.append(f"{len(failed)} height(s) have no margin; the verdict of each row gives the reason.")
    # Headline: the lowest height with a valid margin.
    head = next((r for r in irows if r["irodov_margin"] is not None), None)
    verdicts = {r["verdict"] for r in irows if r["irodov_margin"] is not None}
    payload: dict[str, Any] = {"rows": irows, "c_ref_m": rnd(c_ref, 5), "notes": notes,
                               "pivot_point_m": [rnd(v, 5) for v in rp],
                               "alpha_step_deg": 0.5,
                               "headline_h_m": head["h_m"] if head else None,
                               "trust_rating": head["trust_rating"] if head else None,
                               "computed_at": "lowest valid height" if only_lowest else "every valid height"}
    txt = ""
    if head is not None:
        rating = "" if height_note is None else f", {_LINE_MARGIN_RATING}"
        txt = f" Irodov margin at h={head['h_m']:g} m: {head['irodov_margin']:+.3f} ({head['verdict']}){rating}."
        if len(verdicts) > 1:
            txt += " The Irodov verdict changes with height (see irodov.rows)."
    elif irows:
        txt = " Irodov margin: not available (see irodov.rows)."
    return payload, txt, cases


@_tool
def ground_effect(
    wing: Any = None,
    aircraft: Any = None,
    heights_m: list[float] | None = None,
    alpha_deg: float = 5.0,
    phi_deg: float = 0.0,
    beta_deg: float = 0.0,
    height_ref: str = "ref",
    V_inf_m_s: float = 50.0,
    rho_kg_m3: float = RHO_SL,
    ref_point_m: list[float] | None = None,
    settings: dict[str, Any] | None = None,
    detail_level: str = "standard",
    axes: str = "body",
) -> dict[str, Any]:
    """Ground effect at several heights compared with free air.

    All cases (every height and the free-air reference) use the same
    chordwise panel count: the count that the lowest valid height needs,
    or ``settings.n_chord`` if given. The moments Cl, Cm and Cn are in
    body axes by default (the same axes as :func:`wing_analysis`); the
    ``axes`` input selects ``"stability"``, ``"wind"`` or ``"all"``
    (the three sets are then in each row under ``"moments"``). CL, CD
    and CY are relative to the free stream in every set.

    Parameters
    ----------
    wing : dict or None
        One surface specification (see the schema).
    aircraft : dict or None
        Aircraft specification with surfaces (see the schema).
    heights_m : list of float
        Heights above the ground [m].
    alpha_deg : float
        Angle of attack [deg] (default 5.0).
    phi_deg : float
        Bank angle [deg].
    beta_deg : float
        Sideslip angle [deg].
    height_ref : str
        Point whose height is given (see the MCP schema).
    V_inf_m_s : float
        Free-stream speed [m/s].
    rho_kg_m3 : float
        Air density [kg/m^3].
    ref_point_m : list of float or None
        Moment reference point [m].
    settings, detail_level, axes
        As in the MCP schema. With ``detail_level="full"``, ``dispatch`` is
        ``{"rows": [...], "free_air": ...}``: one dispatch record per entry
        of ``rows`` (None for a failed height) and the record of the
        free-air case. The cases of the Irodov derivatives are not included.
        With ``settings.report_condition`` true, each valid row gives
        ``condition_number``, the 1-norm condition estimate [-] of the
        system matrix at that height (None when the solve does not give it:
        on the GPU, for the Fourier solver, or for a singular matrix).
        ``free_air`` then gives the value of the free-air case, and
        ``summary`` gives ``condition_number_max`` and
        ``condition_number_h_m_at_max`` [m] over the valid heights, at
        every detail level.

    Notes
    -----
    The Irodov margin of each valid height comes from
    :func:`ventorum.height_derivatives` about the flight state of that row
    (local central differences: alpha +/- 0.5 deg, h +/- 5 % of the smallest
    clearance, the same chordwise mesh). The spacing of ``heights_m`` does
    not change it. When the work budget does not allow these 9 solves at
    every height, only the lowest valid height gets a margin, and
    ``irodov.computed_at`` says so.
    Each Irodov row gives ``trust_score`` and ``trust_rating`` of its
    lowest-trust case, and ``stepped_trust_min`` when a stepped case has
    lower trust than its base case. The summary includes this lower trust.
    """
    from ventorum.ground_effect import analyze_ground_effect
    from ventorum.ground_effect.solver import place_ground

    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    if heights_m is None:
        raise InputError("'heights_m' is required.")
    heights = number_list(heights_m, "heights_m", min_len=1, max_len=20, exclusive_min=0)
    if len(set(heights)) != len(heights):
        raise InputError("heights_m has duplicate values.")
    heights = sorted(heights)
    alpha = number(alpha_deg, "alpha_deg", minimum=-30, maximum=30)
    phi = number(phi_deg, "phi_deg", minimum=-60, maximum=60)
    beta = number(beta_deg, "beta_deg", minimum=-30, maximum=30)
    href = string(height_ref, "height_ref", ("ref", "min", "qc", "te"))
    V = number(V_inf_m_s, "V_inf_m_s", minimum=MIN_SPEED_M_S, maximum=340)
    rho = number(rho_kg_m3, "rho_kg_m3", exclusive_min=0, maximum=2)
    rp = vector3(ref_point_m, "ref_point_m") if ref_point_m is not None else ac.moment_reference()
    ac.ref_point = np.array(rp, dtype=float)
    sett = parse_settings(settings)
    dl = parse_detail_level(detail_level)
    ax = parse_axes(axes)
    c_ref = float(ac.c_ref)
    for h_lo, h_hi in zip(heights[:-1], heights[1:]):
        if float(h_hi) - float(h_lo) < 1e-6 * c_ref:
            raise InputError(
                f"heights_m has two heights closer than 1e-6 * c_ref "
                f"({1e-6 * c_ref:.3g} m with c_ref={c_ref:.5g} m): "
                f"{h_lo:g} m and {h_hi:g} m. A height difference below round-off "
                f"gives no valid height derivative. Give distinct heights.")
    _check_method(ac, sett.solver_type, sett.wake_alignment, True)
    a_rad, b_rad, p_rad = (float(np.radians(v)) for v in (alpha, beta, phi))

    # Work budget before any solve. All heights share the mesh fixed at
    # the lowest height (the largest automatic n_chord), plus free air
    # and the Irodov height-pitch cases.
    _fc_free = FlightCondition(V_inf=V, alpha=a_rad, beta=b_rad, rho=rho)

    def _height_panels(s: SolverSettings, cap: bool = True) -> int:
        n_max = 0
        for _h in heights:
            _gp, _ = place_ground(ac, s, _h, a_rad, b_rad, p_rad, rp, href)
            n_max = max(n_max, _planned_panels(ac, s, _fc_free, ground=_gp, ref_point=rp, cap=cap))
        return n_max

    # The smallest work of the call: the Irodov cases at the lowest height only.
    sett, fit = _fit_span(
        ac, sett, settings, lambda s: _height_panels(s, cap=False),
        lambda s: (len(heights) + 1 + HEIGHT_DERIVATIVE_SOLVES) * (_height_panels(s) ** 2))
    strips = _check_mesh(ac, sett)
    _n_fixed = _height_panels(sett)
    # The Irodov cases (height_derivatives, 9 solves per height) run at every
    # height when the budget allows it, else only at the lowest valid height.
    _base_work = (len(heights) + 1) * (_n_fixed ** 2)
    irodov_lowest_only = (
        _base_work + HEIGHT_DERIVATIVE_SOLVES * len(heights) * (_n_fixed ** 2) > MAX_CALL_WORK)
    _check_call_work(
        _base_work + HEIGHT_DERIVATIVE_SOLVES * (1 if irodov_lowest_only else len(heights)) * (_n_fixed ** 2),
        "fewer heights or fewer panels (smaller n_panels or n_chord)")

    def first_settings(h: float):
        # Reduce an automatic n_chord for this height if the mesh is too large.
        gp, _ = place_ground(ac, sett, h, a_rad, b_rad, p_rad, rp, href)
        fc = FlightCondition(V_inf=V, alpha=a_rad, beta=b_rad, rho=rho)
        return _case_settings(ac, sett, strips, fc, ground=gp, ref_point=rp)

    def run(h: float, s):
        try:
            return h, analyze_ground_effect(
                ac.clone(), h, alpha_deg=alpha, phi_deg=phi, beta_deg=beta, V_inf=V, rho=rho,
                ref_point=rp, height_ref=href, settings=s, compute_strike_limit=True), None
        except (GroundStrikeError, ValidityError) as exc:
            return h, None, exc

    # 1. Lowest heights first, until one is valid: it fixes the chordwise mesh.
    outputs: list[tuple[float, Any, Any]] = []
    fixed = None
    remaining = list(heights)
    capped = False
    while remaining:
        h = remaining.pop(0)
        s0 = first_settings(h)
        item = run(h, s0)
        outputs.append(item)
        if item[1] is not None:
            capped = s0 is not sett
            fixed = s0.clone()
            if fixed.n_chord is None:
                fixed.n_chord = int(item[1].n_chord)
            break
    # 2. The other heights with the same mesh.
    if fixed is not None and remaining:
        outputs.extend(run_cases(lambda hh: run(hh, fixed), remaining, estimate_panels(ac, fixed), "auto"))

    # 3. Free air with the same mesh.
    free = None
    if fixed is not None:
        free = vt.analyze(ac.clone(), FlightCondition(V_inf=V, alpha=float(np.radians(alpha)),
                                                       beta=float(np.radians(beta)), rho=rho), fixed)
    cl_f = float(free.totals.CL) if free is not None else None
    k_f = _k_factor(cl_f, float(free.totals.CDi)) if free is not None else None

    rows: list[dict[str, Any]] = []
    ok: list[tuple[float, Any]] = []
    rows_dispatch: list[dict[str, Any] | None] = []
    for h, res, err in sorted(outputs, key=lambda t: t[0]):
        rows_dispatch.append(dispatch_payload(res))
        row: dict[str, Any] = {"h_m": h, "h_over_c": rnd(h / c_ref, 5)}
        if res is None:
            info = error_info(err)
            row.update(status="ground_strike" if info["type"] == "ground_strike" else "refused",
                       message=info["message"],
                       trust_score=None, trust_rating=None, drag_rating=None, warnings=[], converged=None)
            rows.append(row)
            continue
        k = _k_factor(res.CL, res.CDi)
        lim = res.phi_strike_limit
        lim_found = lim is not None and lim < MAX_BANK_DEG
        b_ref, c_ref = float(ac.b_ref), float(ac.c_ref)
        cl_ax, cm_ax, cn_ax = _apply_axes(
            res.Cl_body, res.Cm_body, res.Cn_body, alpha, beta, ax,
            b_ref=b_ref, c_ref=c_ref)
        device, precision = result_device_precision(res)
        t_score, t_rating, drag_rating, t_warn, t_conv = _row_trust(res)
        row.update(
            status="ok",
            h_min_m=rnd(res.h_min, 5),
            h_min_over_c=rnd(res.h_min_over_c, 5),
            CL=rnd(res.CL), CDi=rnd(res.CDi, 7), CD=rnd(res.CD, 7),
            Cm=cm_ax, Cl=cl_ax, Cn=cn_ax,
            CL_ratio=rnd(res.CL / cl_f, 5) if cl_f is not None and abs(cl_f) > 1e-9 else None,
            induced_drag_factor_ratio=rnd(k / k_f, 5) if k is not None and k_f else None,
            L_over_D=rnd(lift_to_drag(res.CL, res.CD), 3),
            e=rnd(res.e, 4),
            phi_strike_limit_deg=rnd(lim, 3) if lim_found else None,
            bank_strike_limit_found=bool(lim_found),
            n_chord=int(res.n_chord),
            device=device,
            precision=precision,
            trust_score=t_score,
            trust_rating=t_rating,
            drag_rating=drag_rating,
            warnings=t_warn,
            converged=t_conv,
        )
        if ax == "all":
            row["moments"] = moments_all_sets(
                res.Cl_body, res.Cm_body, res.Cn_body, alpha, beta,
                b_ref=b_ref, c_ref=c_ref)
        if sett.report_condition:
            row.update(_condition_fields(res.solver_result))
        rows.append(row)
        ok.append((h, res))

    n_strike = sum(r["status"] == "ground_strike" for r in rows)
    n_refused = sum(r["status"] == "refused" for r in rows)
    if not ok:
        etype = "ground_strike" if n_strike else "invalid_method"
        msg = (f"No height gave a result: {n_strike} ground strike(s), {n_refused} refusal(s). "
               "See 'rows' for each height.")
        return error_payload(etype, msg, rows=rows)

    irodov, irodov_txt, irodov_cases = _irodov(ac, ok, alpha, phi, beta, V, rho, rp, fixed, c_ref, dl,
                                               irodov_lowest_only)
    h_low, r_low = ok[0]
    low_row = next(r for r in rows if r["h_m"] == h_low)
    ok_rows = [r for r in rows if r["status"] == "ok"]
    rated = [r for r in ok_rows + irodov_cases if r.get("trust_rating") in _RATING_ORDER]
    lowest = min(rated, key=lambda r: (_RATING_ORDER[r["trust_rating"]], r["trust_score"])) if rated else None
    summary = {
        "n_heights": len(heights), "n_ok": len(ok), "n_ground_strike": n_strike, "n_refused": n_refused,
        "lowest_valid_height_m": h_low,
        "CL_ratio_at_lowest": low_row["CL_ratio"],
        "induced_drag_factor_ratio_at_lowest": low_row["induced_drag_factor_ratio"],
        "phi_strike_limit_deg_at_lowest": low_row["phi_strike_limit_deg"],
        "bank_strike_limit_found_at_lowest": low_row["bank_strike_limit_found"],
        "trust_rating_lowest": lowest["trust_rating"] if lowest else None,
        "drag_rating_lowest": min((r["drag_rating"] for r in ok_rows if r["drag_rating"] is not None),
                                  key=_RATING_ORDER.get, default=None),
        "trust_score_min": lowest["trust_score"] if lowest else None,
        "trust_h_m_at_lowest": lowest["h_m"] if lowest else None,
        "converged_all": bool(all(r.get("converged") for r in ok_rows)) if ok_rows else None,
        "bank_strike_note": (f"phi_strike_limit_deg is the bank angle of the first ground contact. The search "
                             f"stops at {MAX_BANK_DEG:g} deg: if no point touches up to that angle, "
                             "phi_strike_limit_deg is null and bank_strike_limit_found is false."),
        "n_chord_all_cases": int(fixed.n_chord),
        "solver": r_low.solver_type,
        "ratio_definitions": "CL_ratio = CL / CL_free_air. induced_drag_factor_ratio = (CDi/CL^2) / "
                             "(CDi/CL^2)_free_air; below 1 means less induced drag for the same lift.",
    }
    if sett.report_condition:
        summary.update(_condition_max(rows, "h_m"))
    b_ref, c_ref = float(ac.b_ref), float(ac.c_ref)
    _, free_cm, _ = _apply_axes(
        free.totals.Cl, free.totals.Cm, free.totals.Cn, alpha, beta, ax,
        b_ref=b_ref, c_ref=c_ref)
    free_air = {"CL": rnd(cl_f), "CDi": rnd(free.totals.CDi, 7), "Cm": free_cm,
                "L_over_D": rnd(drag_and_ld(free.totals)[2], 3), "e": rnd(free.totals.e, 4),
                "note": "Free air at the same alpha and beta, bank angle 0, same mesh."}
    if sett.report_condition:
        free_air.update(_condition_fields(free))
    if ax == "all":
        free_air["moments"] = moments_all_sets(
            free.totals.Cl, free.totals.Cm, free.totals.Cn, alpha, beta,
            b_ref=b_ref, c_ref=c_ref)

    out: dict[str, Any] = {
        "status": "success",
        "summary": summary,
        "free_air": free_air,
        "rows": rows,
        "axes": ax,
        "condition_used": {"alpha_deg": alpha, "phi_deg": phi, "beta_deg": beta, "V_inf_m_s": V,
                           "rho_kg_m3": rho, "height_ref": href, "ref_point_m": [rnd(v, 5) for v in rp],
                           "heights_meaning": f"heights_m are metres above the ground of the '{href}' point."},
        "settings_used": {**settings_payload(fixed), "n_chord": int(fixed.n_chord),
                          **_mesh_note(capped, fixed, fit)},
    }
    device_all, precision_all = computation_device_precision([r for _, r in ok] + ([free] if free is not None else []))
    out["settings_used"]["device"] = device_all
    out["settings_used"]["precision"] = precision_all
    free_device, free_precision = result_device_precision(free)
    out["free_air"]["device"] = free_device
    out["free_air"]["precision"] = free_precision

    # Irodov height-pitch criterion.
    out["irodov"] = irodov

    fail_txt = ""
    if n_strike or n_refused:
        bad = [f"{r['h_m']:g} m ({r['status']})" for r in rows if r["status"] != "ok"]
        fail_txt = f" Failed heights: {', '.join(bad)}."
    trust_txt = ""
    if lowest is not None:
        trust_txt = (f" Lowest trust {lowest['trust_rating']} ({lowest['trust_score']}) "
                     f"at h={lowest['h_m']:g} m.")
    cr = summary["CL_ratio_at_lowest"]
    kr = summary["induced_drag_factor_ratio_at_lowest"]
    out["executive_summary"] = (
        f"[Ventorum RESULT] Ground effect of {ac.name} at alpha={alpha:g} deg, phi={phi:g} deg: at "
        f"h={h_low:g} m (h/c={h_low / c_ref:.3f}, '{href}' point) CL is "
        f"{fmt(cr, '.3f')} x free air and the induced-drag factor is "
        f"{fmt(kr, '.3f')} x free air. {len(ok)} of {len(heights)} heights valid; "
        f"same chordwise mesh (n_chord={fixed.n_chord}) for all cases.{trust_txt}{fail_txt}{irodov_txt} "
        f"{device_summary_text(device_all, precision_all)}"
    )

    if dl == "summary":
        out["rows"] = [{k: r.get(k) for k in ("h_m", "status", "CL_ratio", "induced_drag_factor_ratio",
                                              "phi_strike_limit_deg", "bank_strike_limit_found", "message",
                                              "device", "precision",
                                              "trust_score", "trust_rating", "drag_rating", "warnings", "converged")
                        if k in r} for r in rows]
    else:
        out["geometry"] = geometry_payload(ac)
    if dl == "full":
        out["dispatch"] = {"rows": rows_dispatch, "free_air": dispatch_payload(free)}
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Stability derivatives
# ═══════════════════════════════════════════════════════════════════════════════

def _stability_trust(t: dict[str, Any], cases: dict[str, tuple[float, float]], CY_b: float,
                     db: float) -> dict[str, Any]:
    """Return the trust payload of a stability calculation from all its cases.

    The payload is the one of the case with the lowest score (the base case
    when the scores are equal). Its ``drag_rating`` is the lowest drag rating
    of all the cases. Its warnings are the warnings of every case:
    a warning of a perturbed case that the base case does not have gets the
    name and the angles of the case. A last warning compares CY_beta with the
    CY_beta of the Trefftz plane by the near/far rule of the trust score
    (5 % relative, and a difference of the side-force change over the step
    above the CY floor).

    Parameters
    ----------
    t : dict
        Totals of each case (``"base"``, ``"a+"``, ``"a-"``, ``"b+"``, ``"b-"``).
    cases : dict
        Angle of attack and sideslip [deg] of each case.
    CY_b : float
        Near-field CY_beta [1/rad].
    db : float
        Sideslip step between the cases ``"b+"`` and ``"b-"`` [rad].

    Returns
    -------
    dict
        The trust payload (see :func:`trust_payload`).
    """
    from ventorum.core.trust import NEAR_FAR_FLOOR_CY, NEAR_FAR_RELATIVE

    trusts = {k: v.trust for k, v in t.items() if v.trust is not None}
    if "base" not in trusts:
        return trust_payload(None)
    worst = min(trusts, key=lambda k: (trusts[k].score, k != "base"))
    payload = trust_payload(trusts[worst])
    # A perturbed case can have a lower drag rating than the case with the lowest score.
    payload["drag_rating"] = min((tr.drag_rating for tr in trusts.values()), key=_RATING_ORDER.get)
    warnings_out = list(trusts["base"].warnings)
    for k, tr in trusts.items():
        if k == "base":
            continue
        aa, bb = cases[k]
        for w in tr.warnings:
            if w not in trusts["base"].warnings:
                warnings_out.append(f"Case {k} (alpha={aa:g} deg, beta={bb:g} deg): {w}")
    far_p, far_m = t["b+"].CY_farfield, t["b-"].CY_farfield
    if far_p is not None and far_m is not None and np.isfinite(far_p) and np.isfinite(far_m):
        CYff_b = (float(far_p) - float(far_m)) / db
        diff = abs(CY_b - CYff_b)
        if diff > NEAR_FAR_RELATIVE * abs(CYff_b) and diff * db > NEAR_FAR_FLOOR_CY:
            warnings_out.append(
                f"CY_beta {CY_b:.5g}/rad of the near field and CY_beta {CYff_b:.5g}/rad of the Trefftz plane "
                "do not agree. The side force of the near field is not reliable: a probable cause is a junction "
                "of surfaces (for example a fin on a tail tip, or a winglet) that the mesh does not resolve.")
    payload["warnings"] = warnings_out
    if worst != "base":
        payload["note"] = f"{payload['note']} The score and the rating are those of the case {worst}."
    return payload


@_tool
def stability_derivatives(
    wing: Any = None,
    aircraft: Any = None,
    flight_condition: dict[str, Any] | None = None,
    x_cg_m: float | None = None,
    settings: dict[str, Any] | None = None,
    detail_level: str = "standard",
    axes: str = "body",
) -> dict[str, Any]:
    """Compute the static stability derivatives about the centre of gravity.

    Central differences: alpha +/- 0.5 deg, beta +/- 1 deg. The moment
    reference point is ``[x_cg_m, y_ref, z_ref]`` (``y_ref`` and ``z_ref``
    from the aircraft reference point). With ``flight_condition.h_m`` the ground is ``h_m``
    below that point for every case, so the derivatives are at constant
    height. The ``axes`` input selects the axis system of the point
    moments and of the moment derivatives (``"body"`` by default,
    ``"all"`` adds the three sets); the derivatives are taken in the
    axes of the reference condition, held fixed while alpha and beta
    change. CL_alpha and CY_beta are relative to the free stream in
    every set. The static margin and the neutral point use the
    body-axis Cm_alpha and keep their values in every set. With
    ``detail_level="full"``, ``dispatch`` maps each case of
    ``perturbed_cases`` (``"base"``, ``"a+"``, ``"a-"``, ``"b+"``,
    ``"b-"``) to its dispatch record; the moments of each entry of
    ``perturbed_cases`` are in the axes of that case, turned by its own
    alpha and beta. The ``trust`` output covers all five
    cases: the score of the weakest case, the warnings of every case, and a
    warning when CY_beta and the CY_beta of the Trefftz plane do not agree
    (see :func:`_stability_trust`). At ``detail_level="summary"`` the
    ``trust`` output is compact: score, rating and the warnings (at most 6,
    the count of the others in ``warnings_not_shown``). The field
    ``stepped_trust_min`` gives the stepped case with the lowest trust when
    a stepped case has a lower trust than the base case (else None), and a
    note in ``notes`` names that case.

    In ground effect (``flight_condition.h_m``) the tool also computes the
    Irodov height-pitch margin of the same state with
    :func:`ventorum.height_derivatives` (9 more solves, the CG as the pivot,
    the same chordwise mesh). The output ``irodov`` gives ``x_alpha_m``,
    ``x_h_m``, ``irodov_margin``, ``verdict`` and the steps. Near the
    ground the static margin alone is not the static stability criterion,
    so the pitch verdict (``stability_assessment.pitch`` and the executive
    summary) is the Irodov verdict, with the static margin as information.
    """
    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    c = parse_condition(flight_condition)
    sett = parse_settings(settings)
    dl = parse_detail_level(detail_level)
    ax = parse_axes(axes)
    base = ac.moment_reference()
    x_cg = number(x_cg_m, "x_cg_m") if x_cg_m is not None else float(base[0])
    ac.ref_point = np.array([x_cg, float(base[1]), float(base[2])])
    ac.compute_reference_values()
    c_ref = float(ac.c_ref)
    _check_method(ac, sett.solver_type, sett.wake_alignment, c["h_m"] is not None)
    in_ground = c["h_m"] is not None
    d_a, d_b = 0.5, 1.0
    a, b = c["alpha_deg"], c["beta_deg"]
    cases = {"base": (a, b), "a+": (a + d_a, b), "a-": (a - d_a, b), "b+": (a, b + d_b), "b-": (a, b - d_b)}

    def _stab_work(s: SolverSettings) -> int:
        # 5 cases, plus the Irodov cases (height_derivatives) in ground effect,
        # all on the shared mesh of the cases (see _common_settings below).
        s_case, _ = _common_settings(
            ac, s, _strip_count(ac, s),
            [make_flight_condition(c, alpha_deg=aa, beta_deg=bb) for aa, bb in cases.values()])
        return ((5 + (HEIGHT_DERIVATIVE_SOLVES if in_ground else 0))
                * _lattice_work(ac, _planned_panels(ac, s_case, make_flight_condition(c)), s_case,
                                 condition=make_flight_condition(c)))

    sett, fit = _fit_span(
        ac, sett, settings,
        lambda s: _largest_panels(ac, s, [(make_flight_condition(c, alpha_deg=aa, beta_deg=bb), None, None)
                                          for aa, bb in cases.values()]),
        _stab_work)
    strips = _check_mesh(ac, sett)
    _check_call_work(_stab_work(sett), "fewer panels (smaller n_panels or n_chord)")
    # All cases use one mesh, so that the differences contain no mesh change.
    case_sett, capped = _common_settings(
        ac, sett, strips, [make_flight_condition(c, alpha_deg=aa, beta_deg=bb) for aa, bb in cases.values()])
    # The shared chordwise count can be larger than the count of the base
    # case: check the work again with the mesh that the cases use.
    _check_call_work(_stab_work(case_sett), "fewer panels (smaller n_panels or n_chord)")

    def run(item):
        key, (aa, bb) = item
        fc = make_flight_condition(c, alpha_deg=aa, beta_deg=bb)
        try:
            return key, vt.analyze(ac.clone(), fc, case_sett)
        except GroundStrikeError as exc:
            raise GroundStrikeError(f"Case alpha={aa:g} deg, beta={bb:g} deg: {exc}") from exc

    res = dict(run_cases(run, list(cases.items()), _plan_panels(ac, case_sett, make_flight_condition(c)), "auto"))

    from ventorum.core.trust import _lifting_line_height_note

    # In ground effect the static margin alone is not the static stability
    # criterion: compute the Irodov height-pitch margin of the same state,
    # with the CG as the pivot and the same chordwise mesh.
    hd = None
    irodov: dict[str, Any] | None = None
    height_note: str | None = None
    if in_ground:
        s_ir = case_sett.clone()
        used = _used_n_chord(res["base"])
        if s_ir.n_chord is None and used is not None:
            s_ir.n_chord = int(used)
        hd, hd_err = _irodov_state(ac, make_flight_condition(c), s_ir)
        iro = hd.irodov if hd is not None else {}
        mg = iro.get("margin")
        irodov = {
            "x_alpha_m": rnd(iro.get("x_alpha_m"), 5), "x_h_m": rnd(iro.get("x_h_m"), 5),
            "irodov_margin": rnd(mg, 5),
            "verdict": _irodov_verdict(rnd(mg, 12), hd_err if hd is None else "a lift slope is near zero or at the round-off level of the solve"),
            "trust_rating": iro.get("trust_rating"),
            "h_step_m": rnd(hd.steps["h_m"], 6) if hd is not None else None,
            "alpha_step_deg": 0.5,
            "pivot_point_m": [rnd(v, 5) for v in ac.moment_reference()],
            "note": f"{_IRODOV_DEFINITION} Here the pivot is the CG point [x_cg_m, y_ref, z_ref]. Local central "
                    "differences of height_derivatives (alpha +/- 0.5 deg at constant height of the CG, h "
                    "+/- 5 % of the smallest clearance at constant attitude), same chordwise mesh.",
        }
        if hd is not None:
            height_note = _lifting_line_height_note(res["base"].solver_type, "x_h, irodov_margin and the pitch verdict")
        if height_note is not None:
            irodov["note"] += f" {height_note}"
    # The rating of a lifting line after a sentence, in brackets and after the verdict.
    rated_sentence, rated_brackets, rated_verdict = ("", "", "") if height_note is None else (
        f". The Irodov margin is {_LINE_MARGIN_RATING}", f" ({_LINE_MARGIN_RATING})", f", {_LINE_MARGIN_RATING}")

    t = {k: r.totals for k, r in res.items()}
    da, db = np.radians(2 * d_a), np.radians(2 * d_b)
    CL_a = (t["a+"].CL - t["a-"].CL) / da
    CY_b = (t["b+"].CY - t["b-"].CY) / db
    d_m_da_body = np.array([(t["a+"].Cl - t["a-"].Cl) / da,
                            (t["a+"].Cm - t["a-"].Cm) / da,
                            (t["a+"].Cn - t["a-"].Cn) / da], dtype=float)
    d_m_db_body = np.array([(t["b+"].Cl - t["b-"].Cl) / db,
                            (t["b+"].Cm - t["b-"].Cm) / db,
                            (t["b+"].Cn - t["b-"].Cn) / db], dtype=float)
    Cm_a_body = float(d_m_da_body[1])

    if abs(CL_a) > 1e-9:
        x_np = x_cg - c_ref * Cm_a_body / CL_a
        sm = (x_np - x_cg) / c_ref
    else:
        x_np = sm = None

    from ventorum.core.axes import moment_axes_matrix

    a0, b0 = float(np.radians(a)), float(np.radians(b))
    b_ref = float(ac.b_ref)
    rotations = {
        name: moment_axes_matrix(a0, b0, to=name, from_axes="body", b_ref=b_ref, c_ref=c_ref)
        for name in ("body", "stability", "wind")
    }

    def _derivs_for(name: str) -> dict[str, Any]:
        """Return the rounded derivatives in the axis system *name*."""
        rot = rotations[name]
        d_m_da = rot @ d_m_da_body
        d_m_db = rot @ d_m_db_body
        cm_a, cl_b, cn_b = float(d_m_da[1]), float(d_m_db[0]), float(d_m_db[2])
        return {
            "CL_alpha_per_rad": rnd(CL_a, 5), "CL_alpha_per_deg": rnd(CL_a * np.pi / 180, 6),
            "Cm_alpha_per_rad": rnd(cm_a, 5), "Cm_alpha_per_deg": rnd(cm_a * np.pi / 180, 6),
            "Cl_beta_per_rad": rnd(cl_b, 6), "Cn_beta_per_rad": rnd(cn_b, 6),
            "CY_beta_per_rad": rnd(CY_b, 6),
            "x_cg_m": rnd(x_cg, 5),
            "neutral_point_x_m": rnd(x_np, 5),
            "static_margin_fraction": rnd(sm, 5),
            "c_ref_m": rnd(c_ref, 5),
        }

    by_axes = {name: _derivs_for(name) for name in ("body", "stability", "wind")}
    derivs = by_axes["body"] if ax == "all" else by_axes[ax]
    rot_sel = rotations["body"] if ax == "all" else rotations[ax]
    d_m_da_sel = rot_sel @ d_m_da_body
    d_m_db_sel = rot_sel @ d_m_db_body
    Cm_a_sel = float(d_m_da_sel[1])
    Cl_b_sel = float(d_m_db_sel[0])
    Cn_b_sel = float(d_m_db_sel[2])

    if irodov is not None:
        mg = irodov["irodov_margin"]
        sm_part = (f"static margin {sm * 100:+.1f} % of c_ref (neutral point {x_np:.4f} m, CG {x_cg:.4f} m)"
                   if sm is not None else "static margin not available (CL_alpha is near zero)")
        if mg is None:
            pitch = (f"not assessed in ground effect: Irodov margin {irodov['verdict']}; {sm_part}. Near "
                     "the ground the static margin alone is not the static stability criterion")
        else:
            word = "statically stable" if mg > 0 else "statically UNSTABLE"
            pitch = (f"{word} in height and pitch (ground effect): Irodov margin {mg:+.4f} (stable needs "
                     f"> 0); {sm_part}. Near the ground the static margin alone is not the static stability "
                     f"criterion{rated_sentence}")
    elif sm is None:
        pitch = "not available (CL_alpha is near zero)"
    elif sm > 0:
        pitch = (f"statically stable: static margin {sm * 100:+.1f} % of c_ref; the neutral point "
                 f"({x_np:.4f} m) is aft of the CG ({x_cg:.4f} m)")
    elif sm < 0:
        pitch = (f"statically UNSTABLE: static margin {sm * 100:+.1f} % of c_ref; the neutral point "
                 f"({x_np:.4f} m) is ahead of the CG ({x_cg:.4f} m)")
    else:
        pitch = "neutral: static margin 0"
    roll = (f"stable (Cl_beta = {Cl_b_sel:.5f}/rad < 0)" if Cl_b_sel < 0
            else f"not stable (Cl_beta = {Cl_b_sel:.5f}/rad >= 0)")
    yaw = (f"stable (Cn_beta = {Cn_b_sel:.5f}/rad > 0)" if Cn_b_sel > 0
           else f"not stable (Cn_beta = {Cn_b_sel:.5f}/rad <= 0)")

    notes = [
        "Moments about the CG point [x_cg_m, y_ref, z_ref]. x is aft. Cl > 0 right wing down, Cm > 0 nose up, "
        "Cn > 0 nose right.",
        "static_margin_fraction = (x_np - x_cg)/c_ref = -Cm_alpha/CL_alpha. Positive = stable.",
        "A wing without a fin has a small Cn_beta; its sign alone says little about directional stability.",
        f"Point moments and moment derivatives use the '{ax}' axes: the axes of the reference condition "
        f"(alpha_0={a:g} deg, beta_0={b:g} deg), held fixed while alpha and beta change, so each moment "
        "derivative vector is R(alpha_0, beta_0) times the body-axis vector. CL_alpha and CY_beta are "
        "relative to the free stream in every set. The static margin and the neutral point use the "
        "body-axis Cm_alpha and keep their values in every set. The moments of each entry of perturbed_cases "
        "(detail_level 'full') are in the axes of that case, turned by its own alpha and beta.",
    ]
    if c["h_m"] is not None:
        notes.append(f"In ground effect: the CG stays {c['h_m']:g} m above the ground in every case (alpha "
                     "and beta change at constant height). The static margin uses only the pitch derivative; "
                     "near the ground the lift also changes with height, so the pitch verdict uses the Irodov "
                     "height-pitch margin (see irodov). Use the ventorum_ground_effect tool for several "
                     "heights.")
    if height_note is not None:
        notes.append(height_note)

    from ventorum.core.trust import TRUST_RATING_ORDER, stepped_trust_minimum, stepped_trust_note

    stepped = stepped_trust_minimum(
        [res["base"], res["a+"], res["a-"], res["b+"], res["b-"]],
        ("base", "alpha +", "alpha -", "beta +", "beta -"),
    )
    if hd is not None and hd.stepped_trust_min is not None:
        if stepped is None:
            stepped = dict(hd.stepped_trust_min)
        else:
            s_key = (TRUST_RATING_ORDER.index(stepped["rating"]), float(stepped["score"]))
            h_key = (TRUST_RATING_ORDER.index(hd.stepped_trust_min["rating"]), float(hd.stepped_trust_min["score"]))
            if h_key < s_key:
                stepped = dict(hd.stepped_trust_min)
    if stepped is not None:
        note_stepped = stepped_trust_note(stepped)
        if note_stepped not in notes:
            notes.append(note_stepped)

    derivs = by_axes["body"] if ax == "all" else by_axes[ax]
    sm_txt = f"{sm * 100:+.1f} %" if sm is not None else "n/a"
    if irodov is None:
        pitch_txt = f"Pitch: {pitch.split(':')[0]}."
    elif irodov["irodov_margin"] is None:
        pitch_txt = (f"Pitch in ground effect: Irodov margin {irodov['verdict']}; the static margin alone is "
                     "not the static stability criterion near the ground.")
    else:
        pitch_txt = (f"Pitch in ground effect: {pitch.split(' (')[0]}, Irodov margin "
                     f"{irodov['irodov_margin']:+.3f}{rated_brackets}; the static margin alone is not the static stability "
                     "criterion near the ground.")
    xnp_txt = f"{x_np:.4f} m" if x_np is not None else "n/a"
    h_txt = "" if c["h_m"] is None else f", h={c['h_m']:g} m"
    device_all, precision_all = computation_device_precision(list(res.values()))
    exec_summary = (
        f"[Ventorum RESULT] Stability of {ac.name} at alpha={a:g} deg, beta={b:g} deg{h_txt}: "
        f"CL_alpha={CL_a:.3f}/rad, Cm_alpha={Cm_a_sel:.4f}/rad about x_cg={x_cg:.4f} m, neutral point "
        f"{xnp_txt}, static margin {sm_txt} of c_ref. {pitch_txt} "
        f"Roll (Cl_beta): {roll.split(' (')[0]}. Yaw (Cn_beta): {yaw.split(' (')[0]}. "
        f"{device_summary_text(device_all, precision_all)}"
    )
    _, base_cm, _ = _apply_axes(t["base"].Cl, t["base"].Cm, t["base"].Cn, a, b, ax,
                                b_ref=b_ref, c_ref=c_ref)
    base_point: dict[str, Any] = {
        "CL": rnd(t["base"].CL), "Cm_about_cg": base_cm, "CDi": rnd(t["base"].CDi, 7)}
    if ax == "all":
        base_point["moments"] = moments_all_sets(
            t["base"].Cl, t["base"].Cm, t["base"].Cn, a, b,
            b_ref=b_ref, c_ref=c_ref)
    settings_used = {**settings_payload(sett, res["base"]), **_mesh_note(capped, case_sett, fit)}
    settings_used["device"] = device_all
    settings_used["precision"] = precision_all
    out: dict[str, Any] = {
        "status": "success",
        "executive_summary": exec_summary,
        "stability_derivatives": derivs,
        "stability_assessment": {"pitch": pitch, "roll_Cl_beta": roll, "yaw_Cn_beta": yaw},
        "base_point": base_point,
        **_body_summary(ac, res["base"]),
        "notes": notes,
        "condition_used": condition_payload(c),
        "settings_used": settings_used,
        "trust": _stability_trust(t, cases, CY_b, db),
        "stepped_trust_min": stepped_trust_payload(stepped),
        "axes": ax,
    }
    if irodov is not None:
        out["irodov"] = irodov
        out["stability_assessment"]["height_pitch_irodov"] = (
            irodov["verdict"] + (rated_verdict if irodov["irodov_margin"] is not None else ""))
    if ax == "all":
        out["derivatives_by_axes"] = by_axes
    if dl == "summary":
        out["trust"] = compact_trust(out["trust"])
    else:
        out["geometry"] = geometry_payload(ac)
    if dl == "full":
        out["perturbed_cases"] = {}
        for k, v in t.items():
            aa, bb = cases[k]
            cl_p, cm_p, cn_p = _apply_axes(v.Cl, v.Cm, v.Cn, aa, bb, ax,
                                           b_ref=b_ref, c_ref=c_ref)
            device_k, precision_k = result_device_precision(res[k])
            case: dict[str, Any] = {"alpha_deg": aa, "beta_deg": bb, "CL": rnd(v.CL),
                                    "Cm": cm_p, "Cl": cl_p, "Cn": cn_p, "CY": rnd(v.CY),
                                    "device": device_k, "precision": precision_k}
            if ax == "all":
                case["moments"] = moments_all_sets(v.Cl, v.Cm, v.Cn, aa, bb,
                                                   b_ref=b_ref, c_ref=c_ref)
            out["perturbed_cases"][k] = case
        out["dispatch"] = {k: dispatch_payload(res[k]) for k in t}
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Batch evaluation
# ═══════════════════════════════════════════════════════════════════════════════

_OBJECTIVES = ("max_L_over_D", "min_CDi", "max_CL")


@_tool
def batch_evaluate(
    candidates: list[Any],
    flight_condition: dict[str, Any] | None = None,
    objective: str = "max_L_over_D",
    settings: dict[str, Any] | None = None,
    n_jobs: int | str = "auto",
    axes: str = "body",
) -> dict[str, Any]:
    """Analyse several candidates at one condition and rank the valid ones.

    A candidate that fails (bad input or solver refusal) is listed in
    ``failed`` with its error. It is never dropped silently. Each ranking
    reports the ``n_chord`` that the solve used, with a ``mesh_note``
    when the automatic value was reduced to the mesh limit. The ``axes``
    input selects the axis system of Cm (``"body"`` by default,
    ``"all"`` adds the three moment sets to each ranking).
    """
    if not isinstance(candidates, list) or not (1 <= len(candidates) <= 50):
        raise InputError("'candidates' must be a list of 1 to 50 candidate objects.")
    c = parse_condition(flight_condition)
    sett = parse_settings(settings)
    obj = string(objective, "objective", _OBJECTIVES)
    workers = _jobs(n_jobs)
    ax = parse_axes(axes)
    in_ground = c["h_m"] is not None
    if in_ground and sett.wake_alignment == "body":
        raise InputError("settings.wake_alignment 'body' is not allowed in ground effect. Use 'freestream'.")
    fc = make_flight_condition(c)

    failed: list[dict[str, Any]] = []
    geoms: list[tuple[int, str, Any]] = []
    for i, cand in enumerate(candidates):
        where = f"candidates[{i}]"
        name = f"candidate_{i + 1}"
        try:
            if isinstance(cand, (Aircraft, LiftingSurface)):
                # Python callers can give instances (decision 6 of the card).
                if cand.name:
                    name = cand.name
                ac_i = build_aircraft_from_spec(aircraft=cand, where=where)
            else:
                d = check_keys(cand, _CANDIDATE_SCHEMA["properties"], where)
                key = "wing" if "wing" in d else "aircraft"
                geom = d.get(key)
                if isinstance(geom, dict) and isinstance(geom.get("name"), str):
                    name = geom["name"]
                if ("wing" in d) == ("aircraft" in d):
                    raise InputError(f"{where}: Give exactly one of 'wing' (one surface) or 'aircraft' "
                                     "(several surfaces, with 'surfaces').")
                ac_i = build_aircraft_from_spec(**{key: geom}, where=f"{where}.{key}")
            _check_method(ac_i, sett.solver_type, sett.wake_alignment, in_ground)
            _clear_zero_displacements(ac_i, sett)
            _strip_count(ac_i, sett)  # a geometry that gives no lattice fails here
            geoms.append((i, name, ac_i))
        except Exception as exc:  # noqa: BLE001
            failed.append({"index": i, "name": name, "error": error_info(exc)})

    # One automatic spanwise count for all candidates with an automatic
    # spanwise mesh; a candidate with a count that the caller set keeps it.
    auto_geoms = [g for g in geoms if _span_is_automatic(g[2], settings)]
    fixed_geoms = [g for g in geoms if not _span_is_automatic(g[2], settings)]
    fit = None
    s_auto = sett
    if auto_geoms:
        def _fixed_work() -> int:
            total = 0
            for _, _, ac_i in fixed_geoms:
                try:
                    total += _lattice_work(ac_i, _planned_panels(ac_i, sett, fc), sett, condition=fc)
                except Exception:  # noqa: BLE001 - the candidate fails later with its own error
                    pass
            return total

        _w_fixed = _fixed_work()
        s_auto, fit = _fit_span(
            auto_geoms[0][2], sett, settings,
            lambda s: max(_planned_panels(g[2], s, fc, cap=False) for g in auto_geoms),
            lambda s: _w_fixed + sum(_lattice_work(g[2], _planned_panels(g[2], s, fc), s, condition=fc)
                                     for g in auto_geoms))
    built: list[tuple[int, str, Any, int, SolverSettings]] = []
    for i, name, ac_i in geoms:
        s_i = s_auto if _span_is_automatic(ac_i, settings) else sett
        try:
            built.append((i, name, ac_i, _check_mesh(ac_i, s_i), s_i))
        except Exception as exc:  # noqa: BLE001
            failed.append({"index": i, "name": name, "error": error_info(exc)})

    def run(item):
        i, name, ac, strips, s_i = item
        try:
            s = _case_settings(ac, s_i, strips, fc)
            return i, name, ac, vt.analyze(ac, fc, s), None, s, s_i
        except Exception as exc:  # noqa: BLE001
            return i, name, ac, None, exc, None, s_i

    if built:
        _check_call_work(
            sum(_lattice_work(ac_i, _planned_panels(ac_i, s_i, fc), s_i, condition=fc) for _, _, ac_i, _, s_i in built),
            "fewer candidates or fewer panels (smaller n_panels or n_chord)")
    outputs = []
    if built:
        outputs = run_cases(run, built, max((_plan_panels(b[2], b[4], fc) or 0) for b in built) or None, workers)

    ranked: list[dict[str, Any]] = []
    ok_results: list[Any] = []
    for i, name, ac, res, err, s_used, s_cand in outputs:
        if res is None:
            failed.append({"index": i, "name": name, "error": error_info(err)})
            continue
        tot = res.totals
        cd, basis, ld = drag_and_ld(tot)
        S, b = float(ac.S_ref), float(ac.b_ref)
        b_ref, c_ref = float(ac.b_ref), float(ac.c_ref)
        _, cm_ax, _ = _apply_axes(tot.Cl, tot.Cm, tot.Cn, c["alpha_deg"], c["beta_deg"], ax,
                                  b_ref=b_ref, c_ref=c_ref)
        device, precision = result_device_precision(res)
        row: dict[str, Any] = {
            "index": i, "name": name,
            **_body_summary(ac, res),
            "CL": rnd(tot.CL), "CDi": rnd(tot.CDi, 7), "CD": rnd(cd, 7), "drag_basis": basis,
            "L_over_D": rnd(ld, 3), "e": rnd(tot.e, 4), "Cm": cm_ax,
            "S_ref_m2": rnd(S, 5), "b_ref_m": rnd(b, 5), "aspect_ratio": rnd(b * b / S, 4) if S > 0 else None,
            "converged": bool(res.converged),
            "trust_score": rnd(tot.trust.score, 3) if tot.trust else None,
            "trust_rating": tot.trust.rating if tot.trust else None,
            "drag_rating": tot.trust.drag_rating if tot.trust else None,
            "warnings": list(tot.trust.warnings) if tot.trust else [],
            "device": device, "precision": precision,
            # Unrounded objective values for the ranking (removed before the payload is returned).
            "_objective": {"CL": float(tot.CL), "CDi": float(tot.CDi),
                           "L_over_D": None if ld is None else float(ld)},
        }
        ok_results.append(res)
        used_chord = _used_n_chord(res)
        if used_chord is None and s_used is not None and s_used.n_chord is not None:
            used_chord = int(s_used.n_chord)
        if used_chord is not None:
            row["n_chord"] = int(used_chord)
        cand_fit = None
        if fit is not None and s_cand is not sett:
            cand_fit = dataclasses.replace(
                fit, strips_from=_strip_count(ac, sett), strips_to=_strip_count(ac, s_cand),
                panels_from=_planned_panels(ac, sett, fc, cap=False),
                n_chord=used_chord if used_chord is not None else fit.n_chord)
        if s_used is not None and (s_used is not s_cand or cand_fit is not None):
            row.update(_mesh_note(s_used is not s_cand, s_used, cand_fit))
        if ax == "all":
            row["moments"] = moments_all_sets(
                tot.Cl, tot.Cm, tot.Cn, c["alpha_deg"], c["beta_deg"],
                b_ref=b_ref, c_ref=c_ref)
        ranked.append(row)
    failed.sort(key=lambda f: f["index"])

    if not ranked:
        return error_payload(failed[0]["error"]["type"],
                             f"All {len(candidates)} candidates failed. See 'failed' for each error.",
                             failed=failed)

    def key(row):
        # Sort with the unrounded values: rounded display values can tie and leave the
        # winner to the input order.
        o = row["_objective"]
        v = o["L_over_D"] if obj == "max_L_over_D" else o["CDi"] if obj == "min_CDi" else o["CL"]
        if v is None or not math.isfinite(v):
            return float("inf")
        return v if obj == "min_CDi" else -v

    ranked.sort(key=key)
    for row in ranked:
        del row["_objective"]
    for r, row in enumerate(ranked, 1):
        row["rank"] = r

    notes = []
    if len({row["drag_basis"] for row in ranked}) > 1:
        notes.append("Some candidates have profile drag and some do not; their L/D values are not comparable.")
    if obj == "max_L_over_D" and all(row["drag_basis"].startswith("CDi only") for row in ranked):
        notes.append("L/D uses induced drag only (no airfoil cd0). The ranking favours low CL and high span.")
    best = ranked[0]
    device_all, precision_all = computation_device_precision(ok_results)
    summary = (f"[Ventorum RESULT] Batch of {len(candidates)} candidates ({len(ranked)} valid, "
               f"{len(failed)} failed), objective {obj}: best is '{best['name']}' with L/D={best['L_over_D']}, "
               f"CL={best['CL']}, CDi={best['CDi']}. "
               f"{device_summary_text(device_all, precision_all)}")
    if failed:
        summary += " Failed: " + ", ".join(f"'{f['name']}' ({f['error']['type']})" for f in failed) + "."
    settings_used = settings_payload(s_auto if not fixed_geoms else sett)
    settings_used["device"] = device_all
    settings_used["precision"] = precision_all
    return {
        "status": "success",
        "executive_summary": summary,
        "objective": obj,
        "n_candidates": len(candidates),
        "n_succeeded": len(ranked),
        "n_failed": len(failed),
        "rankings": ranked,
        "failed": failed,
        "notes": notes,
        "condition_used": condition_payload(c),
        "settings_used": settings_used,
        "axes": ax,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Mesh convergence
# ═══════════════════════════════════════════════════════════════════════════════

@_tool
def mesh_convergence(
    wing: Any = None,
    aircraft: Any = None,
    flight_condition: dict[str, Any] | None = None,
    tolerance_pct: float = 0.5,
    target_metric: str = "both",
    panel_counts: list[int] | None = None,
    spacing_schemes: list[str] | None = None,
    alpha_sweep_deg: list[float] | None = None,
    ref_n_panels: int = 160,
    solver: str | None = None,
    detail_level: str = "standard",
) -> dict[str, Any]:
    """Spanwise mesh convergence study (wraps ``run_mesh_convergence_study``).

    With ``detail_level="full"``, ``dispatch`` is
    ``{"points": [...], "reference": ...}``: one dispatch record per entry
    of ``all_evaluated_points`` (None for a point without a result) and
    the record of the reference mesh.
    """
    from ventorum.geometry.mesh_convergence import run_mesh_convergence_study

    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    c = parse_condition(flight_condition)
    dl = parse_detail_level(detail_level)
    tol = number(tolerance_pct, "tolerance_pct", exclusive_min=0, maximum=50)
    metric = string(target_metric, "target_metric", ("both", "CL", "CDi", "circulation"))
    counts = None
    if panel_counts is not None:
        if not isinstance(panel_counts, list) or not (2 <= len(panel_counts) <= 12):
            raise InputError("'panel_counts' must be a list of 2 to 12 integers.")
        counts = [integer(v, f"panel_counts[{i}]", minimum=4, maximum=400) for i, v in enumerate(panel_counts)]
    schemes: tuple[str, ...] = ("auto", "half-cosine", "cosine", "uniform")
    if spacing_schemes is not None:
        if not isinstance(spacing_schemes, list) or not (1 <= len(spacing_schemes) <= 5):
            raise InputError("'spacing_schemes' must be a list of 1 to 5 strings.")
        schemes = tuple(string(v, f"spacing_schemes[{i}]", ("auto", "half-cosine", "cosine", "uniform", "root"))
                        for i, v in enumerate(spacing_schemes))
    alphas = (number_list(alpha_sweep_deg, "alpha_sweep_deg", min_len=1, max_len=15, minimum=-30, maximum=30)
              if alpha_sweep_deg is not None else None)
    ref_n = integer(ref_n_panels, "ref_n_panels", minimum=20, maximum=400)
    # The tested levels. Without panel_counts, run_mesh_convergence_study
    # tests the default levels below ref_n_panels, so the finest tested
    # mesh is the largest of these. Given panel_counts must all be below
    # ref_n_panels (the study would drop a larger level without a note).
    if counts is None:
        _tested = [n for n in (10, 15, 20, 30, 40, 60, 80) if n < ref_n] or [10, 20, 40]
    else:
        _tested = list(counts)
    finest = max(_tested)
    if ref_n <= finest:
        raise InputError(f"ref_n_panels ({ref_n}) must be larger than the finest tested mesh ({finest}).")
    solver_type = (string(solver, "solver", ("auto", "vlm", "linear", "nonlinear", "fourier"))
                   if solver is not None else None)
    _check_method(ac, solver_type, "freestream", c["h_m"] is not None)
    # Every level uses the scaled aircraft (a surface with its own
    # n_panels is scaled with the level). Check each planned mesh
    # against the per-mesh limit, then the total work against the budget.
    from ventorum.geometry.mesh_convergence import _level_aircraft

    _n_base = 80
    _clear_zero_displacements(ac, SolverSettings(solver_type=solver_type or "auto", n_panels=_n_base,
                                                proportional_panels=True))
    _levels = list(dict.fromkeys(int(n) for n in _tested)) + [int(ref_n)]
    _level_work = 0
    for _n_level in _levels:
        _lvl_ac = _level_aircraft(ac, int(_n_level), _n_base)
        _lvl_sett = SolverSettings(solver_type=solver_type or "auto", n_panels=int(_n_level),
                                   proportional_panels=True)
        _cond_alphas = [c["alpha_deg"], *(alphas or [])]
        _n_level_panels = 0
        # The strip count does not depend on the angle: build the lattice once per level.
        _strips_a = build_lattice(_lvl_ac, _lvl_sett, collocation="vlm", n_chord=1).n_strips
        for _a in _cond_alphas:
            _fc_a = make_flight_condition(c, alpha_deg=_a)
            if _lvl_sett.n_chord is not None:
                _n_a = int(_strips_a * int(_lvl_sett.n_chord))
            elif resolve_solver_type(_lvl_sett.solver_type) != "vlm":
                _n_a = int(_strips_a)
            else:
                from ventorum.solvers.horseshoe import VortexLatticeSolver

                try:
                    _nc = int(VortexLatticeSolver().resolve_n_chord(
                        _lvl_ac, _lvl_sett, _fc_a, None, _lvl_ac.moment_reference()))
                except Exception:  # noqa: BLE001 - only an estimate
                    _nc = int(DEFAULT_N_CHORD)
                _n_a = int(_strips_a * _nc)
            _n_level_panels = max(_n_level_panels, _n_a)
        if _n_level_panels > MAX_TOTAL_PANELS:
            raise InputError(
                f"The mesh at level N={_n_level} is too large: {_n_level_panels} panels. "
                f"The limit is {MAX_TOTAL_PANELS} panels. Use a smaller ref_n_panels, "
                "smaller panel_counts, or fewer surface n_panels.")
        for spacing in (("auto",) if _n_level == ref_n else schemes):
            _lvl_sett.spacing = spacing
            _level_work += _lattice_work(_lvl_ac, _n_level_panels, _lvl_sett, extra_onset=True,
                                         condition=make_flight_condition(c))
    if alphas:
        _match = any(abs(float(a) - float(c["alpha_deg"])) < 1e-9 for a in alphas)
        _solves_per_level = len(alphas) if _match else len(alphas) + 1
    else:
        _solves_per_level = 1
    _estimate = _solves_per_level * _level_work
    _check_call_work(
        _estimate,
        "fewer panel_counts levels, fewer spacing_schemes, fewer alpha_sweep_deg angles, "
        "a smaller ref_n_panels, or fewer panels")

    study = run_mesh_convergence_study(
        case=ac,
        condition=make_flight_condition(c),
        tolerance_pct=tol,
        target_metric=metric,
        spacing_schemes=schemes,
        panel_counts=counts,
        ref_n_panels=ref_n,
        alpha_sweep_deg=alphas,
        evaluate_sweep=True if alphas else None,
        solver_type=solver_type,
    )
    rec, mn = study.recommended_mesh, study.minimal_mesh
    do_sweep = len(study.alpha_tested_deg) > 1
    from ventorum.geometry.mesh_convergence import smallest_reached_error_pct

    smallest_err = smallest_reached_error_pct(study.points, metric, do_sweep)
    study_results = [p.result for p in study.points if p.result is not None]
    if study.reference_result is not None:
        study_results.append(study.reference_result)
    device_all, precision_all = computation_device_precision(study_results) if study_results else ("cpu", "float64")
    if study.converged:
        executive_summary = (
            f"[Ventorum RESULT] Mesh convergence of {ac.name} (tolerance {tol:g} % on {metric}, reference "
            f"N={ref_n}): smallest mesh within tolerance N={mn.panels_solved} panels solved "
            f"(spanwise setting {mn.n_panels} {mn.spacing}); recommended N="
            f"{rec.panels_solved} panels solved (spanwise setting {rec.n_panels} {rec.spacing}) "
            f"(CL error {rec.error_cl_pct:.3f} %, CDi error "
            f"{rec.error_cdi_pct:.3f} %). Errors are relative to the reference mesh, not to experiment. "
            f"{device_summary_text(device_all, precision_all)}"
        )
    else:
        executive_summary = (
            f"[Ventorum RESULT] Mesh convergence of {ac.name}: not converged within tolerance "
            f"{tol:g} % on {metric} (reference N={ref_n}); smallest error reached {smallest_err:.3f} %. "
            f"No level meets the tolerance, so no mesh is recommended and no scaling guideline is given. "
            f"Finest evaluated mesh N={rec.panels_solved} panels solved "
            f"(spanwise setting {rec.n_panels} {rec.spacing}) "
            f"(CL error {rec.error_cl_pct:.3f} %, CDi error "
            f"{rec.error_cdi_pct:.3f} %). Errors are relative to the reference mesh, not to experiment. "
            f"{device_summary_text(device_all, precision_all)}"
        )
        if study.diagnosis:
            executive_summary += f" Likely cause: {study.diagnosis}"
    if study.converged:
        minimal_out: dict[str, Any] | None = mn.to_dict()
        recommended_out: dict[str, Any] | None = rec.to_dict()
        settings_out: dict[str, Any] | None = {
            "n_panels": study.recommended_settings.n_panels,
            "spacing": study.recommended_settings.spacing,
        }
        generalization_out: dict[str, Any] | None = study.generalization.to_dict()
    else:
        minimal_out = None
        recommended_out = None
        settings_out = None
        generalization_out = None
    out: dict[str, Any] = {
        "status": "success",
        "executive_summary": executive_summary,
        "case_name": study.case_name,
        "converged": bool(study.converged),
        "tolerance_pct": tol,
        "target_metric": metric,
        "alpha_tested_deg": [float(a) for a in study.alpha_tested_deg],
        "diagnosis": study.diagnosis,
        "minimal_mesh": minimal_out,
        "recommended_mesh": recommended_out,
        "recommended_settings": settings_out,
        "generalization": generalization_out,
        "condition_used": condition_payload(c),
        "device": device_all,
        "precision": precision_all,
    }
    # Trust of the recommended mesh (when the study converged), else of the
    # reference mesh. The physical warnings (stall, ground) are the same at
    # every level.
    trust_res = rec.result if (study.converged and rec.result is not None) else study.reference_result
    out.update(_body_summary(ac, trust_res))
    out["trust"] = trust_payload(trust_res.totals.trust if trust_res is not None else None)
    out["trust_of"] = ("recommended_mesh" if (study.converged and rec.result is not None)
                       else "reference mesh")
    if dl == "summary":
        out["trust"] = compact_trust(out["trust"])
    if dl in ("standard", "full"):
        out["summary_markdown"] = study.summary(as_markdown=True)
    if dl == "full":
        out["all_evaluated_points"] = [p.to_dict() for p in study.points]
        out["dispatch"] = {"points": [dispatch_payload(p.result) for p in study.points],
                           "reference": dispatch_payload(study.reference_result)}
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Undeformed nodes
# ═══════════════════════════════════════════════════════════════════════════════

@_tool
def undeformed_nodes(
    wing: Any = None,
    aircraft: Any = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strip-edge stations and undeformed lattice nodes of each surface.

    Returns the ``eta`` stations and the leading-edge and trailing-edge node
    coordinates of the mesh that the solver builds with these settings, for
    the ``node_displacements`` input. The Fourier solver has no lattice
    nodes and is refused. No solve runs, so the work budget does not
    apply.

    Parameters
    ----------
    wing : dict or None
        One surface spec.
    aircraft : dict or None
        Several surfaces with reference values (see the tool schema).
    settings : dict or None
        ``solver``, ``n_panels``, ``n_chord``, ``spacing``, ``wake_alignment``. The solver
        selects the station rule (``"fourier"`` is refused).
    """
    from ventorum.geometry.deformation import undeformed_nodes as _geom_undeformed_nodes

    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    sett = parse_settings(settings)
    if resolve_solver_type(sett.solver_type) == "fourier":
        raise ValidityError("The Fourier solver has no lattice nodes. Use solver='vlm', 'linear' "
                            "or 'nonlinear'.")
    _clear_zero_displacements(ac, sett)
    _check_mesh(ac, sett)
    nodes = _geom_undeformed_nodes(ac, sett, solver=sett.solver_type)
    surfaces: dict[str, Any] = {}
    for name, nd in nodes.items():
        eta = np.asarray(nd["eta"], dtype=float)
        surfaces[name] = {
            "eta": eta.tolist(),
            "le_m": np.asarray(nd["le"], dtype=float).tolist(),
            "te_m": np.asarray(nd["te"], dtype=float).tolist(),
            "n_edges": int(eta.size),
        }
    summary = (
        f"[Ventorum RESULT] Undeformed nodes of {ac.name}: {len(surfaces)} surface(s) "
        f"({', '.join(sorted(surfaces))}). Solver: {resolve_solver_type(sett.solver_type)}. "
        "No solve ran, so the work budget does not apply."
    )
    return {
        "status": "success",
        "executive_summary": summary,
        "settings_used": settings_payload(sett),
        "surfaces": surfaces,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Trim
# ═══════════════════════════════════════════════════════════════════════════════

def _trim_passes(ac: Aircraft, sett: SolverSettings, condition: FlightCondition) -> int:
    """Return the largest number of passes of a trim.

    A trim in ground effect with the automatic chordwise count of the vortex
    lattice can do up to ``GROUND_N_CHORD_MAX_PASSES`` passes (see
    :func:`ventorum.solvers.trimming.trim`). All other trims do one pass.
    """
    from ventorum.solvers.trimming import GROUND_N_CHORD_MAX_PASSES

    if condition.h is not None and sett.n_chord is None and _uses_lattice_chord(ac, sett):
        return int(GROUND_N_CHORD_MAX_PASSES)
    return 1


def _trim_solve_count(max_iterations: int, n_unknowns: int, passes: int) -> int:
    """Return the largest number of solves of a trim.

    Each evaluated point of a pass costs one solve and a central-difference
    Jacobian of ``2 n_unknowns`` solves (also the last point, for the
    Jacobian of the result). A pass with k Newton steps evaluates k + 1
    points, and the steps of all passes total at most *max_iterations*. Thus
    the count is at most ``(max_iterations + passes) (1 + 2 n_unknowns)``.
    """
    return int((int(max_iterations) + int(passes)) * (1 + 2 * int(n_unknowns)))


def _trim_planned_panels(ac: Aircraft, sett: SolverSettings, condition: FlightCondition) -> int:
    """Return the largest panel count [-] that any trim pass can use."""
    if _trim_passes(ac, sett, condition) > 1:
        return int(_strip_count(ac, sett) * MAX_AUTO_N_CHORD)
    return _planned_panels(ac, sett, condition, cap=False)


@_tool
def trim(
    wing: Any = None,
    aircraft: Any = None,
    CL_target: float | None = None,
    pitch_control: str | None = None,
    roll_control: str | None = None,
    yaw_control: str | None = None,
    flight_condition: dict[str, Any] | None = None,
    alpha_bounds_deg: list[float] | None = None,
    max_iterations: int = 20,
    settings: dict[str, Any] | None = None,
    detail_level: str = "standard",
    axes: str = "body",
) -> dict[str, Any]:
    """Angle of attack and control deflections for a target lift with zero moments.

    Newton's method (Etkin and Reid; Dennis and Schnabel). The start point is
    the angle of attack of ``flight_condition`` and the current deflections of
    the wing. Give ``roll_control`` and ``yaw_control`` together for lateral
    trim, or neither for longitudinal trim. A target that is not reached is not
    an error: the payload gives ``"trim_status"`` and ``"trimmed"`` false.
    The solves run on the selected device; the payload states the device
    and the precision (in float32 the tolerances are at least 1e-6).

    Parameters
    ----------
    wing : dict or None
        One surface spec.
    aircraft : dict or None
        Aircraft spec with several surfaces (see the tool schema).
    CL_target : float
        Target lift coefficient [-].
    pitch_control : str
        Name of the pitch control.
    roll_control, yaw_control : str or None
        Names of the roll and yaw controls. Give both or neither.
    flight_condition : dict or None
        ``V_inf_m_s``, ``alpha_deg`` (start point of the iteration),
        ``beta_deg``, ``rho_kg_m3`` or ``altitude_m``, ``h_m``.
    alpha_bounds_deg : list of float or None
        Lower and upper bounds of the angle of attack [deg]. Default [-10, 20].
    max_iterations : int
        Maximum Newton iterations, the total over all passes of a trim in
        ground effect with the automatic chordwise count. Default 20.
    settings : dict or None
        ``solver``, ``n_panels``, ``n_chord``, ``spacing``, ``wake_alignment``,
        ``report_condition``. With ``report_condition`` true, the payload
        gives ``condition_number``, the 1-norm condition estimate [-] of
        the system matrix of the solve of the reported trim point (None
        when no solve succeeded or the solve does not give it).
    detail_level : 'summary', 'standard' or 'full'
        ``standard`` and ``full`` add ``residual_history`` (all passes
        joined) and ``pass_residual_histories`` (one list per pass); ``full`` adds
        ``jacobian`` and ``dispatch``: the dispatch record of the solve of
        the final trim point (None when no solve succeeded).
    axes : 'body', 'stability', 'wind' or 'all'
        Axis system of the moment coefficients Cl, Cm and Cn.
    """
    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    if CL_target is None:
        raise InputError("'CL_target' is required.")
    if pitch_control is None:
        raise InputError("'pitch_control' is required.")
    cl_t = number(CL_target, "CL_target", minimum=-3, maximum=5)
    pitch = string(pitch_control, "pitch_control")
    roll = string(roll_control, "roll_control") if roll_control is not None else None
    yaw = string(yaw_control, "yaw_control") if yaw_control is not None else None
    c = parse_condition(flight_condition)
    if alpha_bounds_deg is None:
        lo, hi = -10.0, 20.0
    else:
        bounds = number_list(alpha_bounds_deg, "alpha_bounds_deg", min_len=2, max_len=2,
                              minimum=-30, maximum=30)
        lo, hi = float(bounds[0]), float(bounds[1])
        if hi <= lo:
            raise InputError(f"'alpha_bounds_deg' must increase, got [{lo:g}, {hi:g}].")
    max_iter = integer(max_iterations, "max_iterations", minimum=1, maximum=50) \
        if max_iterations is not None else 20
    sett = parse_settings(settings)
    dl = parse_detail_level(detail_level)
    ax = parse_axes(axes)
    _check_method(ac, sett.solver_type, sett.wake_alignment, c["h_m"] is not None)
    fc = make_flight_condition(c)
    n_unknowns = 4 if (roll is not None or yaw is not None) else 2

    def _trim_work(s: SolverSettings) -> int:
        # The passes depend only on an automatic n_chord, not on the spanwise count.
        n_here = _trim_planned_panels(ac, s, fc)
        return (_trim_solve_count(max_iter, n_unknowns, _trim_passes(ac, s, fc))
                * _lattice_work(ac, n_here, s, condition=fc))

    sett, fit = _fit_span(ac, sett, settings, lambda s: _trim_planned_panels(ac, s, fc), _trim_work)
    strips = _check_mesh(ac, sett)
    case_sett = sett if _trim_passes(ac, sett, fc) > 1 else _case_settings(ac, sett, strips, fc)
    n_panels = _trim_planned_panels(ac, case_sett, fc)
    if n_panels > MAX_TOTAL_PANELS:
        raise InputError(f"A trim pass can use {n_panels} panels; the limit is {MAX_TOTAL_PANELS}. "
                         "Use fewer spanwise panels or an explicit n_chord.")
    _check_call_work(
        _trim_solve_count(max_iter, n_unknowns, _trim_passes(ac, case_sett, fc))
        * _lattice_work(ac, n_panels, case_sett, condition=fc),
        "fewer panels (smaller n_panels or n_chord) or a smaller max_iterations")
    tr = vt.trim(ac, fc, case_sett, CL_target=cl_t, pitch_control=pitch, roll_control=roll,
                 yaw_control=yaw, alpha_bounds_deg=(lo, hi), max_iterations=max_iter)

    if ac.b_ref is None or ac.c_ref is None:
        ac.compute_reference_values()
    b_ref, c_ref = float(ac.b_ref), float(ac.c_ref)
    vals = (tr.Cl, tr.Cm, tr.Cn)
    if ax in ("body", "all") or not all(np.isfinite(v) for v in vals):
        cl_ax, cm_ax, cn_ax = (float(v) for v in vals)
    else:
        cl_ax, cm_ax, cn_ax = moments_in_axes(tr.Cl, tr.Cm, tr.Cn, tr.alpha_deg, c["beta_deg"], ax,
                                             b_ref=b_ref, c_ref=c_ref)
    trimmed = tr.status == "trimmed"
    # Device and precision of the trim solves (trim uses the selected device).
    if tr.device in ("none", "", None):
        device, precision = result_device_precision(tr.result)
    else:
        device, precision = str(tr.device), str(tr.precision)
    dev_txt = device_summary_text(device, precision)
    settings_text = [f"{k}={v:+.3f} deg" for k, v in sorted(tr.deflections_deg.items())]
    settings_text.extend(
        f"{row['surface']}.{row['control']}={row['deflection_deg']:+.3f} deg" for row in tr.surface_deflections
    )
    defl_txt = ", ".join(settings_text)
    if trimmed:
        summary = (
            f"[Ventorum RESULT] Trimmed {ac.name}: alpha={tr.alpha_deg:.4f} deg, {defl_txt}, "
            f"CL={fmt(tr.CL, '.5f')}, Cm={fmt(tr.Cm, '.3e')} in {tr.iterations} iteration(s). "
            f"{dev_txt}"
        )
    else:
        summary = (
            f"[Ventorum RESULT] Not trimmed: {ac.name} (trim_status={tr.status}): target "
            f"CL={cl_t:g} not reached; alpha={fmt(tr.alpha_deg, '.4f')} deg, {defl_txt}, "
            f"CL={fmt(tr.CL, '.5f')}, Cm={fmt(tr.Cm, '.3e')}. "
            f"Notes: {'; '.join(tr.notes) if tr.notes else 'none'}. {dev_txt}"
        )
    out: dict[str, Any] = {
        "status": "success",
        "executive_summary": summary,
        "trim_status": tr.status,
        **_body_summary(ac, tr.result),
        "trimmed": bool(trimmed),
        "alpha_deg": float(tr.alpha_deg),
        "deflections_deg": {k: float(v) for k, v in tr.deflections_deg.items()},
        "surface_deflections": tr.surface_deflections,
        "CL": float(tr.CL),
        "CD": float(tr.CD),
        "drag_basis": tr.drag_basis,
        "CY": float(tr.CY),
        "Cl": cl_ax,
        "Cm": cm_ax,
        "Cn": cn_ax,
        "iterations": int(tr.iterations),
        "notes": list(tr.notes),
        "trust": None if tr.result is None else trust_payload(tr.result.totals.trust),
        "device": device,
        "precision": precision,
        "condition_used": condition_payload(c),
        "settings_used": {**settings_payload(sett, tr.result), **_mesh_note(case_sett is not sett, case_sett, fit),
                          "device": device, "precision": precision},
        "axes": ax,
    }
    if sett.report_condition:
        out.update(_condition_fields(tr.result))
    if ax == "all" and all(np.isfinite(v) for v in vals):
        out["moments"] = moments_all_sets(tr.Cl, tr.Cm, tr.Cn, tr.alpha_deg, c["beta_deg"],
                                          b_ref=b_ref, c_ref=c_ref)
    if dl in ("standard", "full"):
        out["residual_history"] = [float(v) for v in tr.residual_history]
        out["pass_residual_histories"] = [[float(v) for v in h] for h in tr.pass_residual_histories]
    if dl == "full":
        out["jacobian"] = [[float(v) for v in row] for row in tr.jacobian]
        out["dispatch"] = dispatch_payload(tr.result)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Numerical error bars
# ═══════════════════════════════════════════════════════════════════════════════

#: Agent key of a layer-2 flow uncertainty: (key of input_error_bars, factor to its unit).
_UNC_FLOW_KEYS = {
    "alpha_deg": ("alpha", math.pi / 180.0),
    "beta_deg": ("beta", math.pi / 180.0),
    "phi_deg": ("phi", math.pi / 180.0),
    "V_inf_m_s": ("V_inf", 1.0),
    "rho_kg_m3": ("rho", 1.0),
    "h_m": ("h", 1.0),
}

#: Agent key of a layer-2 section uncertainty: (key of input_error_bars, factor to its unit).
_UNC_SECTION_KEYS = {
    "a0_per_rad": ("a0", 1.0),
    "alpha_L0_deg": ("alpha_L0", math.pi / 180.0),
    "Cd0": ("Cd0", 1.0),
    "Cm0": ("Cm0", 1.0),
}
assert set(_UNC_FLOW_KEYS) == set(INPUT_UNCERTAINTY_FLOW_PROPS)
assert set(_UNC_SECTION_KEYS) == set(INPUT_UNCERTAINTY_SECTION_PROPS)


def _parse_input_uncertainties(raw: Any, ac: Aircraft, in_ground: bool) -> dict[str, Any]:
    """Check the agent input uncertainties and return them in the units of input_error_bars.

    The checks run on the values in the units of the agent input, so an
    error message gives the value as the user wrote it. Angles in degrees
    become rad; the other values keep their SI units.
    """
    obj = check_keys(raw, list(_UNC_FLOW_KEYS) + ["sections"], "input_uncertainties")
    out: dict[str, Any] = {}
    for key, val in obj.items():
        if key == "sections":
            continue
        target, factor = _UNC_FLOW_KEYS[key]
        out[target] = number(val, f"input_uncertainties.{key}", minimum=0.0) * factor
    if "h" in out and not in_ground:
        raise InputError("input_uncertainties.h_m needs ground effect: give flight_condition.h_m.")
    if "sections" in obj:
        sections = obj["sections"]
        if not isinstance(sections, dict):
            raise InputError("input_uncertainties.sections must be a JSON object of surface name to "
                             f"uncertainties, got {type(sections).__name__}.")
        names = [surf.name for surf in ac.surfaces]
        parsed: dict[str, dict[str, float]] = {}
        for surf, props in sections.items():
            if surf not in names:
                raise InputError(f"input_uncertainties.sections: unknown surface name {surf!r}. "
                                 f"Known surface names: {', '.join(names)}.")
            where = f"input_uncertainties.sections.{surf}"
            p = check_keys(props, list(_UNC_SECTION_KEYS), where)
            parsed[surf] = {
                _UNC_SECTION_KEYS[k][0]: number(v, f"{where}.{k}", minimum=0.0) * _UNC_SECTION_KEYS[k][1]
                for k, v in p.items()
            }
        out["sections"] = parsed
    if not any(k != "sections" for k in out) and not any(out.get("sections", {}).values()):
        raise InputError("input_uncertainties has no uncertain input: give at least one of "
                         f"{', '.join(list(_UNC_FLOW_KEYS) + ['sections'])}.")
    return out


@_tool
def error_bars(
    wing: Any = None,
    aircraft: Any = None,
    flight_condition: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    axes: str = "body",
    detail_level: str = "standard",
    input_uncertainties: dict[str, Any] | None = None,
    method: str = "lattice",
    panel_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Layer-1 numerical error bars of the six force and moment coefficients.

    Lattice solvers (``method="lattice"``, the default): three spanwise
    mesh levels (the user mesh is the fine level); Grid Convergence Index
    (Roache) with the observed order (Celik et al.). With
    ``input_uncertainties``, layer-2 input uncertainty is combined by root
    sum of squares.

    3D panel solver (``method="panel3d"``): the mesh error estimate of the
    user mesh from a chordwise and a spanwise refinement (see
    :func:`ventorum.panel3d.convergence.panel_mesh_convergence`). Only the
    mesh part is given; the model-form error is not implemented.

    Parameters
    ----------
    wing : dict or None
        One surface spec.
    aircraft : dict or None
        Aircraft spec with several surfaces (see the tool schema).
    flight_condition : dict or None
        ``V_inf_m_s``, ``alpha_deg``, ``beta_deg``, ``rho_kg_m3`` or
        ``altitude_m``, ``h_m``.
    settings : dict or None
        ``solver``, ``n_panels`` (the fine level N1; at least 16),
        ``n_chord``, ``wake_alignment``.
    axes : 'body', 'stability' or 'wind'
        Moment axis system of the Cl, Cm and Cn bars. ``"all"`` is refused.
    detail_level : 'summary', 'standard' or 'full'
        The bar content is the same at every level. ``full`` adds
        ``dispatch``: the dispatch record of the solve of the fine level
        (the user mesh), or None.
    input_uncertainties : dict or None
        Optional layer-2 standard uncertainties: ``alpha_deg``,
        ``beta_deg``, ``phi_deg`` [deg], ``V_inf_m_s`` [m/s],
        ``rho_kg_m3`` [kg/m^3], ``h_m`` [m] (ground effect only), and
        ``sections`` (surface name to ``a0_per_rad`` [1/rad],
        ``alpha_L0_deg`` [deg], ``Cd0`` [-], ``Cm0`` [-]). The angles are
        converted to rad for :func:`ventorum.input_error_bars`. Lattice
        method only.
    method : 'lattice' or 'panel3d'
        Solver family. ``"lattice"`` (default) uses ``settings``.
        ``"panel3d"`` uses ``panel_settings`` and refuses ``settings``
        and ``input_uncertainties``.
    panel_settings : dict or None
        Settings of the 3D panel solver (``n_chord``, ``n_panels``,
        ``panel_kutta``, ``panel_backend``, ``panel_ground_solver``,
        ``panel_cache``, ``panel_body_n_rings``, ``panel_body_n_circ``), as in
        the panel analysis tool. Only with ``method="panel3d"``.
    """
    meth = string(method, "method", ("lattice", "panel3d")) if method is not None else "lattice"
    if meth == "panel3d":
        if settings is not None:
            raise InputError("'settings' is for the lattice solvers. With method 'panel3d', "
                             "give the panel settings in 'panel_settings'.")
        if input_uncertainties is not None:
            raise InputError("'input_uncertainties' is not available with method 'panel3d': the input "
                             "layer is implemented for the lattice solvers only.")
        return _panel_error_bars(wing, aircraft, flight_condition, panel_settings, axes, detail_level)
    if panel_settings is not None:
        raise InputError("'panel_settings' is only for method 'panel3d'. Use 'settings' for the lattice solvers.")

    from ventorum.core.error_bars import MIN_FINE_PANELS, _interval_format
    from ventorum.core.error_bars import mesh_levels as _mesh_levels

    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    c = parse_condition(flight_condition)
    sett = parse_settings(settings)
    dl = parse_detail_level(detail_level)  # The bar content is the same at every level.
    ax = string(axes, "axes", ("body", "stability", "wind")) if axes is not None else "body"
    _check_method(ac, sett.solver_type, sett.wake_alignment, c["h_m"] is not None)
    fc = make_flight_condition(c)
    parsed_unc = (None if input_uncertainties is None
                  else _parse_input_uncertainties(input_uncertainties, ac, c["h_m"] is not None))

    def _bars_work(s: SolverSettings, s_case: SolverSettings | None = None) -> int:
        s_case = s if s_case is None else s_case
        total = 0
        for n_level in _mesh_levels(int(s.n_panels)):
            s_level = s_case.clone()
            s_level.n_panels = int(n_level)
            n_here = _planned_panels(ac, s_level, fc)
            total += _lattice_work(ac, n_here, s_level, condition=fc)
        if parsed_unc is not None:
            # Input layer: one production solve on the fine level, then the
            # gradients: the adjoint (a forward and an adjoint solve) or central
            # differences (two solves per flow input). The larger count is used.
            n_fine = _planned_panels(ac, s_case, fc)
            n_flow = sum(1 for k in parsed_unc if k != "sections")
            total += (1 + 2 * max(1, n_flow)) * _lattice_work(ac, n_fine, s_case, condition=fc)
        return total

    # The spanwise count is the fine level: it stays at or above the smallest fine level.
    sett, fit = _fit_span(ac, sett, settings, lambda s: _planned_panels(ac, s, fc, cap=False), _bars_work,
                          floor=MIN_FINE_PANELS)
    strips = _check_mesh(ac, sett)
    case_sett = _case_settings(ac, sett, strips, fc)
    _check_call_work(_bars_work(sett, case_sett), "fewer panels (smaller n_panels)")
    res = vt.numerical_error_bars(ac, condition=fc, settings=case_sett, axes=ax)
    levels = res.levels

    status_of_bars = "numerical_only"
    if parsed_unc is not None:
        inp_bars = vt.input_error_bars(ac, condition=fc, settings=case_sett, uncertainties=parsed_unc, axes=ax)
        res = vt.combine_error_bars(res, inp_bars)
        status_of_bars = "numerical_and_input"

    device, precision = result_device_precision(res.results[0] if res.results else None)
    lines = []
    for name in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        bar = res.bars.get(name)
        if bar is None:
            lines.append(f"{name}: no bar (the drag basis is not the same at the three levels)")
            continue
        state = bar.layers["numerical"].state if "numerical" in bar.layers else None
        spec = _interval_format(bar.interval_low, bar.interval_high)
        lines.append(f"{name}={fmt(bar.value, spec)} [{fmt(bar.interval_low, spec)}, "
                     f"{fmt(bar.interval_high, spec)}] ({state})")

    layer_note = (
        "Numerical and input layers included (combined by root sum of squares)."
        if status_of_bars == "numerical_and_input"
        else "Only the numerical (spanwise discretisation) layer is included; the other layers are not implemented."
    )
    summary_prefix = (
        f"[Ventorum RESULT] Combined numerical and input error bars of {ac.name} "
        if status_of_bars == "numerical_and_input"
        else f"[Ventorum RESULT] Numerical error bars of {ac.name} "
    )
    summary = (
        f"{summary_prefix}(spanwise levels {levels[0]}/{levels[1]}/{levels[2]}):\n"
        + "\n".join(lines) + f"\n{layer_note} "
        f"{device_summary_text(device, precision)}"
    )
    out: dict[str, Any] = {
        "status": "success",
        "executive_summary": summary,
        "error_bars": res.to_dict(),
        **_body_summary(ac, res.results[0] if res.results else None),
        "levels": [int(n) for n in levels],
        "notes": list(res.notes),
        "status_of_bars": status_of_bars,
        "trust": trust_payload(res.results[0].totals.trust if res.results else None),
        "device": device,
        "precision": precision,
        "condition_used": condition_payload(c),
        "settings_used": {**settings_payload(sett), **_mesh_note(case_sett is not sett, case_sett, fit)},
        "axes": ax,
    }
    if dl == "full":
        out["dispatch"] = dispatch_payload(res.results[0] if res.results else None)
    return out


#: Mesh levels per direction and refinement ratio of the panel error bars.
PANEL_BAR_LEVELS = 3
PANEL_BAR_RATIO = 1.5

#: Method text of the panel mesh error bars.
PANEL_BAR_METHOD = (
    "Directional mesh refinement (chordwise and spanwise, 3 levels each, ratio 1.5); "
    "GCI, Roache (1998); observed order, Celik et al. (2008); separable error model"
)

#: Note of every panel error-bar result.
PANEL_BAR_NOTE = (
    "Mesh part only: chordwise plus spanwise discretisation error of the user mesh "
    "(the coarsest level of the study). The model-form error is not implemented. "
    "It is not an error against experiment."
)
#: Second note of the panel bars, for an aircraft with bodies.
PANEL_BAR_BODY_NOTE = (
    "The bars do not include the error of the body mesh: the study refines the lifting surfaces only and keeps the two "
    "counts of the body mesh. The trust factor body_resolution rates the body mesh."
)


def _panel_error_bars(
    wing: Any,
    aircraft: Any,
    flight_condition: dict[str, Any] | None,
    panel_settings: dict[str, Any] | None,
    axes: str | None,
    detail_level: str,
) -> dict[str, Any]:
    """Mesh error bars of the six coefficients of the 3D panel solver.

    The user mesh is the base (coarsest) level. The study refines the
    chordwise and the spanwise panel count separately (3 levels each,
    ratio 1.5, 5 solved meshes) and gives, per coefficient, the error
    estimate of the user mesh: the sum of the chordwise and the spanwise
    estimates (:func:`ventorum.panel3d.convergence.directional_estimate`).
    CD is the induced drag of the Trefftz plane, as in the panel analysis
    tool. The work budget is the sum of ``N^3 / 3`` over the 5 meshes; the
    mesh limit applies to each mesh.

    Parameters
    ----------
    wing : dict or None
        One surface specification.
    aircraft : dict or None
        Several surfaces with reference values and moment reference point.
    flight_condition : dict or None
        Flight condition (speed [m/s], angles [deg], density [kg/m^3] or
        altitude [m], optional height [m]).
    panel_settings : dict or None
        Panel settings (see ``PANEL_BAR_SETTINGS_PROPS``).
    axes : 'body', 'stability' or 'wind'
        Moment axis system of the Cl, Cm and Cn bars.
    detail_level : 'summary', 'standard' or 'full'
        ``full`` adds the dispatch record of the user-mesh solve.

    Returns
    -------
    dict
        Tool payload with the same fields as the lattice error bars, plus
        ``chord_levels``, ``meshes`` and ``mesh_convergence``.
    """
    from ventorum.core.error_bars import ErrorBar, ErrorBarResult, LayerContribution, _interval_format, _level_precision
    from ventorum.geometry.mesh_convergence import _level_aircraft
    from ventorum.panel3d.convergence import _directional_estimate, level_counts, panel_mesh_convergence

    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    for surf in ac.surfaces:
        if getattr(surf, "controls", None):
            raise InputError(
                "The controls of the panel method are not exposed yet in the agent tools. "
                "Remove 'controls' from the surface definition."
            )
    sett_dict = check_keys({} if panel_settings is None else panel_settings, PANEL_BAR_SETTINGS_PROPS,
                           "panel_settings")
    kutta = string(sett_dict.get("panel_kutta", "morino"), "panel_settings.panel_kutta",
                   ["morino", "pressure"]).lower()
    if kutta == "pressure":
        raise InputError(
            "The pressure Kutta condition is not exposed yet for panel error bars. "
            "Use the default Morino Kutta condition."
        )
    c = parse_condition(flight_condition, allow_mach=False)
    dl = parse_detail_level(detail_level)
    ax = string(axes, "axes", ("body", "stability", "wind")) if axes is not None else "body"

    def _whole(name: str, value) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) != int(value):
            raise InputError(f"'{name}' must be a whole number, got {value!r}.")
        return int(value)

    nc = (integer(_whole("panel_settings.n_chord", sett_dict["n_chord"]), "panel_settings.n_chord",
                  minimum=4, maximum=200)
          if "n_chord" in sett_dict else 40)
    ns = (integer(_whole("panel_settings.n_panels", sett_dict["n_panels"]), "panel_settings.n_panels",
                  minimum=4, maximum=400)
          if "n_panels" in sett_dict else 80)
    backend = string(sett_dict.get("panel_backend", "auto"), "panel_settings.panel_backend",
                     ["auto", "numpy", "numba", "tenuon", "gpu"])
    ground_solver = string(sett_dict.get("panel_ground_solver", "auto"), "panel_settings.panel_ground_solver",
                           ["auto", "direct", "krylov"])
    cache = boolean(sett_dict["panel_cache"], "panel_settings.panel_cache") if "panel_cache" in sett_dict else True
    # The study refines the lifting surfaces. The two counts of the body mesh are the same in each solve.
    body_counts, mesh_note = _panel_body_counts(ac, sett_dict, "panel_settings")

    # Mesh limit per mesh and work budget of the whole study, before any solve.
    spans = level_counts(ns, PANEL_BAR_RATIO, PANEL_BAR_LEVELS)
    chords = level_counts(nc, PANEL_BAR_RATIO, PANEL_BAR_LEVELS)
    meshes = [(spans[0], chords[0])]
    meshes += [(spans[0], n) for n in chords[1:]]
    meshes += [(n, chords[0]) for n in spans[1:]]
    solved_counts: list[int] = []
    half_counts: list[int] = []
    for n_span, n_chord in meshes:
        half, solved = _panel_counts(
            _level_aircraft(ac, n_span, max(ns, 1)), n_span, n_chord, float(c.get("beta_deg", 0.0)),
            (body_counts["panel_body_n_rings"], body_counts["panel_body_n_circ"]) if ac.bodies else None)
        _check_panel_mesh(half)
        half_counts.append(int(half))
        solved_counts.append(int(solved))
    est_ops = float(sum(float(n) ** 3 / 3.0 for n in solved_counts))
    _check_panel_work(
        est_ops, len(meshes), max(solved_counts),
        detail=(f"a mesh study of {len(meshes)} meshes of {', '.join(str(n) for n in solved_counts)} solved "
                f"panels at N^3 / 3 operations per mesh"),
    )

    solver_sett = SolverSettings(
        solver_type="panel3d",
        n_panels=ns,
        n_chord=nc,
        panel_kutta="morino",
        panel_backend=backend,
        panel_ground_solver=ground_solver,
        panel_cache=cache,
        **body_counts,
    )
    fc = make_flight_condition(c)
    report = panel_mesh_convergence(ac, fc, solver_sett, levels=PANEL_BAR_LEVELS, ratio=PANEL_BAR_RATIO,
                                    quantities=("CL", "CDi"))
    results = list(report.results)
    spans = report.n_span_levels
    meshes = report.meshes
    precisions = [_level_precision(res) for res in results]

    # Per mesh the six coefficients, the moments in the requested axes.
    series: list[dict[str, float]] = []
    for res in results:
        mom = res.moments(ax)
        series.append({
            "CL": float(res.totals.CL),
            "CD": float(res.totals.CDi),
            "CY": float(res.totals.CY),
            "Cl": float(mom["Cl"]),
            "Cm": float(mom["Cm"]),
            "Cn": float(mom["Cn"]),
        })
    n_lv = PANEL_BAR_LEVELS
    chord_idx = list(range(0, n_lv))
    span_idx = [0] + list(range(n_lv, 2 * n_lv - 1))

    bars: dict[str, Any] = {}
    estimates: dict[str, Any] = {}
    lines = []
    for name in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        est = _directional_estimate(
            [series[i][name] for i in chord_idx], chords,
            [series[i][name] for i in span_idx], spans, name,
            [precisions[i] for i in chord_idx], [precisions[i] for i in span_idx],
        )
        estimates[name] = est
        err = est.base_abs_error
        value = float(est.base_value)
        low = None if err is None else value - float(err)
        high = None if err is None else value + float(err)
        bars[name] = ErrorBar(
            name=name,
            value=value,
            interval_low=low,
            interval_high=high,
            status="numerical_only",
            layers={"numerical": LayerContribution(
                layer="numerical",
                half_width=None if err is None else float(err),
                method={
                    "monotonic": PANEL_BAR_METHOD,
                    "estimate": "Sum of the chordwise and spanwise error estimates",
                    "no_estimate": "Incomplete directional estimates, no interval",
                }[est.state],
                state=str(est.state),
                f_extrapolated=est.f_extrapolated,
            )},
            notes=[str(est.note)],
        )
        spec = _interval_format(low, high)
        lines.append(f"{name}={fmt(value, spec)} [{fmt(low, spec)}, {fmt(high, spec)}] ({est.state})")

    from ventorum.gpu.memory import is_memory_note

    notes = [PANEL_BAR_NOTE, *([PANEL_BAR_BODY_NOTE] if ac.bodies else []), *([] if mesh_note is None else [mesh_note]),
             *report.notes[:1]]
    notes += [note for note in report.notes[1:] if is_memory_note(note)]
    airfoil_note = _panel_ignored_airfoil_note(wing, aircraft, ac)
    if airfoil_note is not None:
        notes.append(airfoil_note)
    res_bars = ErrorBarResult(
        bars=bars,
        axes=ax,
        drag_basis="CDi (Trefftz plane), potential flow: no profile drag",
        solver="panel3d",
        levels=[int(n) for n in spans],
        results=results,
        notes=notes,
    )
    base = results[0] if results else None
    device, precision = result_device_precision(base)
    summary = (
        f"[Ventorum RESULT] Mesh error bars of {ac.name} with the 3D panel method (user mesh "
        f"{spans[0]} span x {chords[0]} chord panels; span levels {spans[0]}/{spans[1]}/{spans[2]}, "
        f"chord levels {chords[0]}/{chords[1]}/{chords[2]}):\n"
        + "\n".join(lines)
        + "\nOnly the mesh (chordwise and spanwise discretisation) part is included; the model-form error "
        f"is not implemented. {'The error of the body mesh is not included. ' if ac.bodies else ''}"
        f"{device_summary_text(device, precision)}"
    )
    out: dict[str, Any] = {
        "status": "success",
        "executive_summary": summary,
        "error_bars": res_bars.to_dict(),
        "levels": [int(n) for n in spans],
        "chord_levels": [int(n) for n in chords],
        "meshes": [[int(a), int(b)] for a, b in meshes],
        "notes": list(notes),
        "status_of_bars": "numerical_only",
        "trust": trust_payload(base.totals.trust if base is not None else None),
        "device": device,
        "precision": precision,
        "condition_used": condition_payload(c),
        "settings_used": {
            "solver": "panel3d",
            "n_chord": nc,
            "n_span": ns,
            "solved_panels": solved_counts,
            "half_mesh_panels": half_counts,
            "panel_backend": solver_sett.panel_backend,
            "panel_ground_solver": solver_sett.panel_ground_solver,
            "panel_cache": solver_sett.panel_cache,
            **(body_counts if ac.bodies else {}),
            **({} if mesh_note is None else {"mesh_note": mesh_note}),
        },
        "mesh_convergence": {
            "method": "directional",
            "quantities": {k: v.to_dict() for k, v in estimates.items()},
            "cost_factor": float(report.cost_factor),
        },
        "axes": ax,
    }
    if dl == "full":
        out["dispatch"] = dispatch_payload(base)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Derivative matrix
# ═══════════════════════════════════════════════════════════════════════════════

@_tool
def derivative_matrix(
    wing: Any = None,
    aircraft: Any = None,
    flight_condition: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    groups: list[str] | tuple[str, ...] | None = None,
    controls: list[str] | None = None,
    axes: str = "body",
    x_cg_m: float | None = None,
    detail_level: str = "standard",
) -> dict[str, Any]:
    """Full aerodynamic derivative matrix of one flight state.

    Computes the derivatives of the six force and moment coefficients
    (CL, CD, CY, Cl, Cm, Cn) with respect to static angles (alpha, beta,
    and in ground effect phi and h/c), control deflections (per control name),
    and nondimensional body rates (p_hat, q_hat, r_hat).

    All the cases of one call use one mesh: an automatic chordwise count is
    resolved once over all the cases and reduced to the panel limit if
    needed. The work estimate counts the real solves: in free air 5 static
    solves, 1 + 2 n control solves (n controls) and 7 rate solves; in
    ground effect 9 static and height solves instead of 5.

    With ``detail_level="full"``, ``dispatch`` is the dispatch record of
    the base case (the solve of ``base_result``), or None. The field
    ``stepped_trust_min`` gives the stepped case with the lowest trust over
    all groups when it is lower than the base case (else None), and a note
    in ``notes`` names that case.
    """
    from ventorum.solvers.derivative_matrix import _mesh_probe_cases, effective_groups_of

    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    c = parse_condition(flight_condition)
    sett = parse_settings(settings)
    dl = parse_detail_level(detail_level)
    ax = parse_axes(axes)
    base = ac.moment_reference()
    x_cg = number(x_cg_m, "x_cg_m") if x_cg_m is not None else float(base[0])
    ac.ref_point = np.array([x_cg, float(base[1]), float(base[2])])
    ac.compute_reference_values()
    in_ground = c["h_m"] is not None
    _check_method(ac, sett.solver_type, sett.wake_alignment, in_ground)

    raw_groups = ["static", "control", "rate"] if groups is None else groups
    if isinstance(raw_groups, str) or not isinstance(raw_groups, (list, tuple)):
        raise InputError("'groups' must be an array of group names.")
    try:
        eff_groups = effective_groups_of(list(raw_groups), in_ground)
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    known = list(ac.control_names())
    if controls is not None:
        if isinstance(controls, str) or not isinstance(controls, (list, tuple)):
            raise InputError("'controls' must be an array of control names.")
        unknown = [n for n in controls if n not in known]
        if unknown:
            raise InputError(f"Unknown control name(s) {unknown}; known control names: {known}.")
    ctrl_list = (known if controls is None else list(controls)) if "control" in eff_groups else []

    fc = make_flight_condition(c)
    # Work budget: the real number of solves of the source functions.
    n_solves = 0
    if in_ground and ({"static", "height"} & set(eff_groups)):
        n_solves += 9                       # height_derivatives: base and 8 steps
    elif "static" in eff_groups:
        n_solves += 5                       # static_derivatives: base and 4 steps
    if ctrl_list:
        n_solves += 1 + 2 * len(ctrl_list)  # control_derivatives: base and 2 per control
    if "rate" in eff_groups:
        n_solves += 7                       # rate_derivatives: base and 6 steps
    rp_dm = np.asarray(ac.moment_reference(), dtype=float)

    def _dm_settings(s: SolverSettings) -> tuple[SolverSettings, bool]:
        cases = _mesh_probe_cases(ac, fc, s, eff_groups, rp_dm, ctrl_list)
        strips = _strip_count(ac, s)
        planned = [_common_settings(a, s, strips, [cond]) for a, cond in cases]
        common = max((s_case for s_case, _ in planned), key=lambda s_case: s_case.n_chord or 0)
        return common, any(capped for _, capped in planned)

    def _dm_panels(s: SolverSettings) -> int:
        return max(_planned_panels(a, s, cond, cap=False)
                   for a, cond in _mesh_probe_cases(ac, fc, s, eff_groups, rp_dm, ctrl_list))

    def _dm_work(s: SolverSettings, s_case: SolverSettings | None = None) -> int:
        # A control step can move a wash target on the common mesh.
        if s_case is None:
            s_case, _ = _dm_settings(s)
        panels = _planned_panels(ac, s_case, fc)
        base_work = _lattice_work(ac, panels, s_case, extra_onset=True, condition=fc)
        if not ac.bodies or not ctrl_list:
            return n_solves * base_work
        from ventorum.solvers.control_derivatives import _deflections, _difference_plan, _shifted

        total = (n_solves - 2 * len(ctrl_list)) * base_work
        for name in ctrl_list:
            _, steps = _difference_plan(_deflections(ac, name), math.radians(1.0), 1.0, name)
            for step in steps:
                total += _lattice_work(_shifted(ac, name, step), panels, s_case, condition=fc)
        return total

    sett, fit = _fit_span(ac, sett, settings, _dm_panels, _dm_work)
    _check_mesh(ac, sett)
    case_sett, capped = _dm_settings(sett)
    _check_call_work(
        _dm_work(sett, case_sett),
        "fewer panels (smaller n_panels or n_chord), fewer groups or fewer controls",
    )

    dm_res = vt.derivative_matrix(
        ac, fc, case_sett,
        groups=eff_groups,
        controls=ctrl_list if "control" in eff_groups else None,
        axes=ax,
    )

    def _format_matrix(res: vt.DerivativeMatrixResult) -> dict[str, Any]:
        out_dict: dict[str, Any] = {}
        for i, row_name in enumerate(res.rows):
            row_map: dict[str, Any] = {}
            for j, col_name in enumerate(res.columns):
                unit = res.units[j]
                key_name = f"{col_name}_per_rad" if unit == "1/rad" else col_name
                row_map[key_name] = rnd(res.matrix[i, j])
            out_dict[row_name] = row_map
        return out_dict

    if ax == "all":
        matrix_payload = _format_matrix(dm_res.results["body"])
        matrices_payload = {name: _format_matrix(dm_res.results[name]) for name in ("body", "stability", "wind")}
    else:
        matrix_payload = _format_matrix(dm_res)
        matrices_payload = None
    dev, prec = dm_res.device, dm_res.precision
    base_sol = dm_res.base
    cols, rows = dm_res.columns, dm_res.rows
    raw_diag = dm_res.diagnostics

    # Diagnostics with the unit in each key name, as the other tools.
    diags: dict[str, Any] = {}
    if "static_margin" in raw_diag:
        diags["static_margin_fraction"] = rnd(raw_diag["static_margin"], 5)
        diags["neutral_point_x_m"] = rnd(raw_diag["neutral_point_x"], 5)
    if "irodov" in raw_diag:
        iro = raw_diag["irodov"]
        diags["irodov_margin"] = rnd(iro.get("margin"), 5)
        diags["irodov"] = {"x_alpha_m": rnd(iro.get("x_alpha_m"), 5), "x_h_m": rnd(iro.get("x_h_m"), 5),
                           "irodov_margin": rnd(iro.get("margin"), 5), "verdict": iro.get("verdict"),
                           "trust_rating": iro.get("trust_rating")}
    if "controls" in raw_diag:
        diags["controls"] = {
            name: {"CY_farfield_delta_per_rad": rnd(d["CY_farfield"]),
                   "Cn_trefftz_delta_per_rad": rnd(d["Cn_trefftz"]),
                   "warnings": list(d["warnings"])}
            for name, d in raw_diag["controls"].items()
        }

    dev_txt = device_summary_text(dev, prec)
    summary = (
        f"[Ventorum RESULT] Derivative matrix of {ac.name} in {ax} axes: "
        f"{len(cols)} columns ({', '.join(cols)}). "
        f"{dev_txt}"
    )
    settings_used = {**settings_payload(sett, base_sol), **_mesh_note(capped, case_sett, fit)}
    out: dict[str, Any] = {
        "status": "success",
        "executive_summary": summary,
        "matrix": matrix_payload,
        **_body_summary(ac, base_sol),
        "columns": list(cols),
        "rows": list(rows),
        "units": {col: u for col, u in zip(cols, dm_res.units)},
        "methods": {col: m for col, m in zip(cols, dm_res.methods)},
        "axes": ax,
        "diagnostics": diags,
        "notes": list(dm_res.notes),
        "trust": trust_payload(base_sol.totals.trust) if base_sol is not None else None,
        "stepped_trust_min": stepped_trust_payload(dm_res.stepped_trust_min),
        "condition_used": condition_payload(c),
        "settings_used": settings_used,
        "device": dev,
        "precision": prec,
    }
    if matrices_payload is not None:
        out["matrices"] = matrices_payload
    if dl == "full" and base_sol is not None:
        out["base_result"] = {
            "metrics": metrics_payload(base_sol),
            "trust": trust_payload(base_sol.totals.trust) if base_sol.totals.trust is not None else None,
        }
    if dl == "full":
        out["dispatch"] = dispatch_payload(base_sol)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Dynamic derivatives (harmonic vortex-ring lattice)
# ═══════════════════════════════════════════════════════════════════════════════

@_tool
def dynamic_derivatives(
    wing: Any = None,
    aircraft: Any = None,
    flight_condition: dict[str, Any] | None = None,
    x_cg_m: float | None = None,
    k: list[float] | None = None,
    wake_chords: float = 5.0,
    settings: dict[str, Any] | None = None,
    detail_level: str = "standard",
    axes: str = "body",
    controls: list[str] | None = None,
) -> dict[str, Any]:
    """Compute frequency-dependent longitudinal dynamic derivatives via harmonic vortex rings.

    Uses the same geometry, flight condition and centre-of-gravity input
    pattern as :func:`stability_derivatives`, plus the reduced frequency list
    *k* and discrete wake length *wake_chords*. Returns a JSON-safe dictionary
    built from :meth:`ventorum.DynamicDerivativesResult.to_dict`.

    Parameters
    ----------
    wing : dict or None
        One surface specification.
    aircraft : dict or None
        Multi-surface aircraft specification.
    flight_condition : dict or None
        Mean flight condition (``V_inf_m_s``, ``alpha_deg``, ``beta_deg``,
        ``rho_kg_m3`` or ``altitude_m``, optional ``h_m`` for ground effect).
    x_cg_m : float or None
        Centre-of-gravity x coordinate [m], geometry axes (x aft). Default:
        the aircraft ``ref_point_m`` x coordinate, else 0.
    k : list of float or None
        Reduced frequencies ``k = omega c_ref / (2 V_inf)`` [-], all finite
        and ``>= 0``. Default ``[0.0]`` (the ``k -> 0`` limit only).
    wake_chords : float
        Discrete harmonic wake length in reference chords [-]. Default 5.0.
    settings : dict or None
        Solver settings. Only the vortex-lattice solver (``"vlm"`` or
        ``"auto"``) is supported.
    detail_level : {'summary', 'standard', 'full'}
        Verbosity of the payload. ``"summary"`` omits ``geometry`` and
        ``responses`` and returns compact trust metadata.
    axes : {'body', 'stability'}
        Moment axes of the mean state, held fixed. Force coefficients
        ``CL``, ``CD`` and ``CY`` are relative to the free stream.
    controls : list of str or None
        Control-surface names for the harmonic control mode of
        :func:`ventorum.dynamic_derivatives` (``"<C>_delta_<name>"`` and
        ``"<C>_delta_dot_<name>"`` [1/rad]). Default: none.

    Returns
    -------
    dict
        JSON-safe payload with ``"status"``, ``"executive_summary"``,
        ``"k"``, ``"k0"``, ``"derivatives"``, ``"mean_state"``, ``"CL0"``,
        ``"Cm0"``, ``"mesh"``, ``"trust"``, ``"trust_notes"``, ``"notes"``,
        ``"condition_used"``, ``"settings_used"`` and ``"axes"``.
    """
    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    _check_unsteady_bodies(ac)
    c = parse_condition(flight_condition)
    sett = parse_settings(settings)
    dl = parse_detail_level(detail_level)
    ax = string(axes, "axes", ("body", "stability"))
    base_rp = ac.moment_reference()
    x_cg = number(x_cg_m, "x_cg_m") if x_cg_m is not None else float(base_rp[0])
    ac.ref_point = np.array([x_cg, float(base_rp[1]), float(base_rp[2])])
    ac.compute_reference_values()

    k_list = [0.0] if k is None else number_list(k, "k", min_len=1, max_len=50, minimum=0.0)
    wc = number(wake_chords, "wake_chords", exclusive_min=0.0, maximum=100.0)
    ctrl_list: list[str] = []
    if controls is not None:
        if isinstance(controls, str) or not isinstance(controls, (list, tuple)):
            raise InputError("'controls' must be an array of control names.")
        ctrl_list = [string(n, "controls[]") for n in controls]
        known = list(ac.control_names())
        unknown = [n for n in ctrl_list if n not in known]
        if unknown:
            raise InputError(f"Unknown control name(s) {unknown}; known control names: {known}.")

    if resolve_solver_type(sett.solver_type) != "vlm":
        raise InputError(
            f"dynamic_derivatives supports only solver 'vlm' (or 'auto'), got {sett.solver_type!r}."
        )
    _check_method(ac, sett.solver_type, sett.wake_alignment, c["h_m"] is not None)
    fc = make_flight_condition(c)

    def _dd_work(s: SolverSettings) -> int:
        return _harmonic_work(ac, s, fc, n_k=len(k_list), wake_chords=wc, n_controls=len(ctrl_list))

    sett, fit = _fit_span(
        ac,
        sett,
        settings,
        lambda s: _planned_panels(ac, s, fc, cap=False),
        _dd_work,
    )
    strips = _check_mesh(ac, sett)
    _check_call_work(
        _dd_work(sett),
        "fewer reduced frequencies k, a shorter wake_chords, fewer controls or fewer panels (smaller n_panels or n_chord)",
    )
    case_sett = _case_settings(ac, sett, strips, fc)

    res = vt.dynamic_derivatives(ac, fc, case_sett, k=k_list, wake_chords=wc, axes=ax, controls=tuple(ctrl_list))
    data = res.to_dict()

    where = "free air" if c["h_m"] is None else f"h={c['h_m']:g} m (h/c={c['h_m'] / res.c_ref:.3f})"
    k0 = res.k0
    summary = (
        f"[Ventorum RESULT] Dynamic derivatives of {ac.name} at alpha={c['alpha_deg']:g} deg, "
        f"V={c['V_inf_m_s']:g} m/s, {where} ({ax} axes, {len(k_list)} k value(s)): "
        f"k->0 CL_alpha={fmt(k0['CL_alpha'], '.4f')}/rad, Cm_alpha={fmt(k0['Cm_alpha'], '.4f')}/rad, "
        f"CL_q={fmt(k0['CL_q'], '.4f')}, Cm_q={fmt(k0['Cm_q'], '.4f')}, "
        f"CL_alpha_dot={fmt(k0['CL_alpha_dot'], '.4f')}, Cm_alpha_dot={fmt(k0['Cm_alpha_dot'], '.4f')}, "
        f"CL_h={fmt(k0['CL_h'], '.4f')}, CL_h_dot={fmt(k0['CL_h_dot'], '.4f')} "
        f"about x_cg={x_cg:.4f} m."
    )
    for cname in ctrl_list:
        summary += (
            f" Control {cname}: CL_delta={fmt(k0[f'CL_delta_{cname}'], '.4f')}/rad, "
            f"Cm_delta={fmt(k0[f'Cm_delta_{cname}'], '.4f')}/rad, "
            f"Cm_delta_dot={fmt(k0[f'Cm_delta_dot_{cname}'], '.4f')}/rad."
        )
    if res.trust is not None:
        summary += f" Trust {res.trust.score:.2f} ({res.trust.rating}), {len(res.trust.warnings)} warning(s)."

    trust_out = trust_payload(res.trust)
    if dl == "summary":
        trust_out = compact_trust(trust_out)

    settings_used = {
        **settings_payload(sett, res.base),
        **_mesh_note(case_sett is not sett, case_sett, fit),
    }
    out: dict[str, Any] = {
        "status": "success",
        "executive_summary": summary,
        **data,
        "condition_used": condition_payload(c),
        "settings_used": settings_used,
        "trust": trust_out,
    }
    if dl == "summary":
        out.pop("responses", None)
    else:
        out["geometry"] = geometry_payload(ac)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Time-domain response and indicial response (prescribed-wake vortex rings)
# ═══════════════════════════════════════════════════════════════════════════════

_MOTION_AGENT_AXES: dict[str, tuple[str, float]] = {
    "x_m": ("x", 1.0),
    "y_m": ("y", 1.0),
    "z_m": ("z", 1.0),
    "roll_deg": ("roll", math.pi / 180.0),
    "pitch_deg": ("pitch", math.pi / 180.0),
    "yaw_deg": ("yaw", math.pi / 180.0),
}


@dataclasses.dataclass(frozen=True, slots=True)
class _NamedWaveform:
    """Identify an agent waveform that the planner can sample without side effects."""

    evaluate: Callable[[float], float]

    def __call__(self, t: float) -> float:
        """Return the displacement [m] or angle [rad] at time t [s]."""
        return self.evaluate(t)


def _parse_waveform(spec: Any, where: str, *, scale: float) -> np.ndarray | Callable[[float], float]:
    """Parse an explicit sample array or named waveform object into SI units."""
    if isinstance(spec, (list, tuple, np.ndarray)):
        vals = number_list(spec, where, min_len=2, max_len=100_000)
        return np.asarray(vals, dtype=np.float64) * scale
    if not isinstance(spec, dict):
        raise InputError(f"'{where}' must be an array of numbers or a named waveform object.")
    d = check_keys(
        spec,
        ("kind", "amplitude", "frequency_hz", "phase_deg", "t_start_s", "duration_s", "offset", "values"),
        where,
    )
    if "kind" not in d:
        raise InputError(f"{where}: 'kind' is required ('harmonic', 'step', 'ramp' or 'samples').")
    kind = string(d["kind"], f"{where}.kind", ("harmonic", "step", "ramp", "samples"))
    if kind == "samples":
        extra = sorted(k for k in d if k not in ("kind", "values"))
        if extra:
            raise InputError(f"{where}: {extra} not allowed for kind='samples' (give only 'values').")
        if "values" not in d:
            raise InputError(f"{where}: 'values' is required for kind='samples'.")
        vals = number_list(d["values"], f"{where}.values", min_len=2, max_len=100_000)
        return np.asarray(vals, dtype=np.float64) * scale
    if "values" in d:
        raise InputError(f"{where}: 'values' is allowed only for kind='samples'.")
    if "amplitude" not in d:
        raise InputError(f"{where}: 'amplitude' is required.")
    amp = number(d["amplitude"], f"{where}.amplitude") * scale
    offset = number(d["offset"], f"{where}.offset") * scale if "offset" in d else 0.0

    if kind == "harmonic":
        for bad in ("t_start_s", "duration_s"):
            if bad in d:
                raise InputError(f"{where}: '{bad}' is not allowed for kind='harmonic'.")
        if "frequency_hz" not in d:
            raise InputError(f"{where}: 'frequency_hz' is required for kind='harmonic'.")
        freq = number(d["frequency_hz"], f"{where}.frequency_hz", exclusive_min=0.0)
        phase = math.radians(number(d["phase_deg"], f"{where}.phase_deg")) if "phase_deg" in d else 0.0
        omega = 2.0 * math.pi * freq

        def _harm(t: float, _o: float = offset, _a: float = amp, _w: float = omega, _p: float = phase) -> float:
            return _o + _a * math.sin(_w * t + _p)

        return _NamedWaveform(_harm)

    if kind == "step":
        for bad in ("frequency_hz", "phase_deg", "duration_s"):
            if bad in d:
                raise InputError(f"{where}: '{bad}' is not allowed for kind='step'.")
        t_start = number(d["t_start_s"], f"{where}.t_start_s", minimum=0.0) if "t_start_s" in d else 0.0

        def _step(t: float, _o: float = offset, _a: float = amp, _ts: float = t_start) -> float:
            return _o + (_a if t >= _ts else 0.0)

        return _NamedWaveform(_step)

    for bad in ("frequency_hz", "phase_deg"):
        if bad in d:
            raise InputError(f"{where}: '{bad}' is not allowed for kind='ramp'.")
    if "duration_s" not in d:
        raise InputError(f"{where}: 'duration_s' is required for kind='ramp'.")
    dur = number(d["duration_s"], f"{where}.duration_s", exclusive_min=0.0)
    t_start = number(d["t_start_s"], f"{where}.t_start_s", minimum=0.0) if "t_start_s" in d else 0.0

    def _ramp(t: float, _o: float = offset, _a: float = amp, _ts: float = t_start, _d: float = dur) -> float:
        if t <= _ts:
            return _o
        if t >= _ts + _d:
            return _o + _a
        return _o + _a * ((t - _ts) / _d)

    return _NamedWaveform(_ramp)


def _parse_gust_direction(raw: Any, default: str) -> str | np.ndarray:
    """Parse a gust direction (string or 3-vector) for agent input."""
    if raw is None:
        return default
    if isinstance(raw, str):
        return raw
    return vector3(raw, "gust.direction")


def _parse_gust_spec(spec: Any) -> Callable[[np.ndarray, float], np.ndarray]:
    """Build a Ventorum gust callable from a strict agent gust dictionary."""
    d = check_keys(
        spec,
        (
            "kind",
            "direction",
            "amplitude_m_s",
            "length_m",
            "x_front_m",
            "profile",
            "u0_m_s",
            "du_dz_per_s",
            "u_ref_m_s",
            "z_ref_m",
            "z0_m",
        ),
        "gust",
    )
    if "kind" not in d:
        raise InputError("gust: 'kind' is required ('sharp_edged', 'one_minus_cosine' or 'wind_shear').")
    kind = string(d["kind"], "gust.kind", ("sharp_edged", "one_minus_cosine", "wind_shear"))

    if kind == "sharp_edged":
        check_keys(d, ("kind", "direction", "amplitude_m_s", "x_front_m"), "gust")
        if "amplitude_m_s" not in d:
            raise InputError("gust: 'amplitude_m_s' is required for kind='sharp_edged'.")
        amp = number(d["amplitude_m_s"], "gust.amplitude_m_s")
        xf = number(d["x_front_m"], "gust.x_front_m") if "x_front_m" in d else 0.0
        direction = _parse_gust_direction(d.get("direction"), "vertical")
        return vt.sharp_edged(amp, direction=direction, x_front=xf)

    if kind == "one_minus_cosine":
        check_keys(d, ("kind", "direction", "amplitude_m_s", "length_m", "x_front_m"), "gust")
        if "amplitude_m_s" not in d:
            raise InputError("gust: 'amplitude_m_s' is required for kind='one_minus_cosine'.")
        if "length_m" not in d:
            raise InputError("gust: 'length_m' is required for kind='one_minus_cosine'.")
        amp = number(d["amplitude_m_s"], "gust.amplitude_m_s")
        length = number(d["length_m"], "gust.length_m", exclusive_min=0.0)
        xf = number(d["x_front_m"], "gust.x_front_m") if "x_front_m" in d else 0.0
        direction = _parse_gust_direction(d.get("direction"), "vertical")
        return vt.one_minus_cosine(amp, length=length, direction=direction, x_front=xf)

    if "profile" not in d:
        raise InputError("gust: 'profile' ('linear' or 'logarithmic') is required for kind='wind_shear'.")
    prof_kind = string(d["profile"], "gust.profile", ("linear", "logarithmic"))
    direction = _parse_gust_direction(d.get("direction"), "head")
    if prof_kind == "linear":
        check_keys(d, ("kind", "profile", "direction", "u0_m_s", "du_dz_per_s", "z_ref_m"), "gust")
        if "du_dz_per_s" not in d:
            raise InputError("gust: 'du_dz_per_s' is required for wind_shear profile='linear'.")
        u0 = number(d["u0_m_s"], "gust.u0_m_s") if "u0_m_s" in d else 0.0
        grad = number(d["du_dz_per_s"], "gust.du_dz_per_s")
        zr = number(d["z_ref_m"], "gust.z_ref_m") if "z_ref_m" in d else 0.0
        return vt.wind_shear(vt.linear_shear(u0=u0, du_dz=grad, z_ref=zr), direction=direction)

    check_keys(d, ("kind", "profile", "direction", "u_ref_m_s", "z_ref_m", "z0_m"), "gust")
    for req_k in ("u_ref_m_s", "z_ref_m", "z0_m"):
        if req_k not in d:
            raise InputError(f"gust: '{req_k}' is required for wind_shear profile='logarithmic'.")
    u_ref = number(d["u_ref_m_s"], "gust.u_ref_m_s")
    z_ref = number(d["z_ref_m"], "gust.z_ref_m", exclusive_min=0.0)
    z0 = number(d["z0_m"], "gust.z0_m", exclusive_min=0.0)
    return vt.wind_shear(vt.logarithmic_shear(u_ref=u_ref, z_ref=z_ref, z0=z0), direction=direction)


def _parse_initial_wake(
    initial_wake: Any,
    initial_wake_length_m: Any,
) -> tuple[str, float | None]:
    """Validate agent *initial_wake* and *initial_wake_length_m* [m]."""
    mode = string(initial_wake, "initial_wake", ("impulsive", "steady"))
    length_val = (
        None
        if initial_wake_length_m is None
        else number(initial_wake_length_m, "initial_wake_length_m", exclusive_min=0.0)
    )
    if mode != "steady" and length_val is not None:
        raise InputError("'initial_wake_length_m' is allowed only when initial_wake='steady'.")
    return mode, length_val


#: Floating-point operations of one ring-pair evaluation of the vortex-ring
#: kernels (four Biot-Savart segments of about 50 operations each). It
#: converts the cost of an LU factorisation (N^3 / 3 operations) into the
#: work unit of the budget (one kernel pair evaluation, see
#: :func:`_check_call_work`).
_RING_PAIR_FLOPS = 200.0

#: Kernel pair evaluations of one time step per bound ring per active wake
#: ring (wake on the collocation points, the load points and the trailing
#: edge). Counted once from the kernel calls of the time march.
_TIME_MARCH_PAIRS_PER_RING = 3.5
#: Extra pair evaluations per bound ring per active wake ring of one time
#: step when the aircraft has a control surface (the flap rig kernels).
_TIME_MARCH_CONTROL_PAIRS = 1.5
#: Kernel pair evaluations per bound ring pair when the bound influences are
#: evaluated again (the bound matrix and the bound velocity at the load
#: points). This happens once, or at each step in ground effect or with a
#: control surface.
_TIME_MARCH_BOUND_PAIRS = 4.0
#: Factor of the ground images on the kernel pair evaluations of a time
#: march (the image wake and the image bound rings).
_TIME_MARCH_GROUND_FACTOR = 2.3

#: Kernel pair evaluations of the harmonic solver per bound ring per
#: discrete wake ring at a loaded mean state (wake influence, wake load
#: matrices and loaded-mean-state geometry derivatives). An unloaded state
#: needs about 1.2; the estimate assumes a loaded state (an upper bound).
_HARMONIC_LOADED_PAIRS = 40.0
#: Extra harmonic pair evaluations per control mode per bound ring per wake
#: ring at a loaded mean state.
_HARMONIC_CONTROL_PAIRS = 45.0
#: Factor of the ground images on the harmonic pair evaluations.
_HARMONIC_GROUND_FACTOR = 2.1
#: Harmonic pair evaluations per bound ring pair that do not depend on the
#: wake length (bound matrices, load and geometry derivatives of the mean
#: state), plus the same per control mode. Counted from short-wake calls
#: (one wake row), where they dominate; times the ground factor.
_HARMONIC_BOUND_PAIRS = 10.0
_HARMONIC_BOUND_CONTROL_PAIRS = 12.0
#: Harmonic pair evaluations in ground effect that grow with the bound ring
#: pairs times the chordwise count, per mode (the motion plus each control
#: mode). Counted from short-wake ground calls with the numpy and the
#: compiled kernels: the work above the other terms was 0.48 to 0.61 times
#: n_bound^2 n_chord (n_chord 4 and 8, 4 to 12 strips per half), so 0.75
#: covers it with a margin.
_HARMONIC_GROUND_CHORD_PAIRS = 0.75
#: Pair evaluations per bound ring pair of the steady start of a time march
#: (the steady imbalance and the steady wake set-up), plus the same per
#: control surface rig; times the ground factor. Counted from one-step runs.
_TIME_MARCH_STEADY_START_PAIRS = 4.0
_TIME_MARCH_STEADY_START_CONTROL_PAIRS = 18.0


def _lu_work(n: int) -> float:
    """Return the budget work of one LU factorisation of an *n* x *n* matrix."""
    return float(n) ** 3 / (3.0 * _RING_PAIR_FLOPS)


def _has_controls(ac: Aircraft) -> bool:
    """Return True when a surface of *ac* has a control surface."""
    return any(getattr(srf, "controls", None) for srf in ac.surfaces)


def _work_lattice(ac, sett, n_chord):
    """Get the planned lattice for the time grid and control geometry."""
    chord_spacing = getattr(sett, "chord_spacing", "uniform")
    key = lattice_cache.lattice_key(ac, sett, "vlm", int(n_chord), chord_spacing)
    return lattice_cache.get_or_build(key, lambda: build_lattice(
        ac, sett, collocation="vlm", n_chord=int(n_chord), chord_spacing=chord_spacing,
    ))


def _mean_te_panel_length(ac: Aircraft, sett: SolverSettings, n_chord: int) -> float:
    """Return the strip-width-weighted mean trailing-edge panel length [m] of the planned lattice.

    This is the length that the time march uses for its default time step
    and for its wake row length.
    """
    from ventorum.unsteady.rings import build_ring_lattice

    lat = _work_lattice(ac, sett, n_chord)
    rings = build_ring_lattice(lat)
    dx_te = np.asarray(lat.panel_length[rings.te_indices], dtype=np.float64)
    width = np.asarray(rings.strip_width, dtype=np.float64)
    return float(np.sum(width * dx_te) / np.sum(width))


def _harmonic_work(
    ac: Aircraft,
    sett: SolverSettings,
    fc: FlightCondition,
    *,
    n_k: int,
    wake_chords: float,
    n_controls: int,
) -> int:
    """Estimate the work of a harmonic dynamic-derivative call in budget units (kernel pair evaluations).

    The discrete wake has ``n_rows = wake_chords * c_ref / dx_w`` rows of
    ``n_strips`` rings, with ``dx_w`` the mean trailing-edge panel length of
    the planned lattice [m]. The wake influence, the wake load matrices and
    the loaded-mean-state geometry derivatives take about
    ``_HARMONIC_LOADED_PAIRS`` pairs per bound ring per wake ring, plus
    ``_HARMONIC_CONTROL_PAIRS`` per control mode; ground effect multiplies
    them by ``_HARMONIC_GROUND_FACTOR``. The estimate assumes a loaded mean
    state (an upper bound). In ground effect a further term,
    ``_HARMONIC_GROUND_CHORD_PAIRS`` per mode times ``n_bound^2 n_chord``,
    covers the image work that grows with the chordwise count. Each reduced
    frequency, the ``k = 0`` limit and
    the small-frequency probe add a solve (``N^2``), and two LU
    factorisations of the bound matrix are made once.
    """
    n_strips = _strip_count(ac, sett)
    n_bound = _planned_panels(ac, sett, fc)
    n_chord = max(1, n_bound // max(n_strips, 1))
    dx_w = _mean_te_panel_length(ac, sett, n_chord)
    n_rows = max(1, int(round(float(wake_chords) * float(ac.c_ref) / dx_w)))
    n_wake = n_rows * n_strips
    g = _HARMONIC_GROUND_FACTOR if fc.h is not None else 1.0
    per_ring = _HARMONIC_LOADED_PAIRS + _HARMONIC_CONTROL_PAIRS * int(n_controls)
    pairs = g * per_ring * float(n_bound) * n_wake
    # Work that does not shrink with the wake length (it dominates short wakes).
    pairs += g * (_HARMONIC_BOUND_PAIRS + _HARMONIC_BOUND_CONTROL_PAIRS * int(n_controls)) * float(n_bound) ** 2
    if fc.h is not None:
        pairs += _HARMONIC_GROUND_CHORD_PAIRS * (1 + int(n_controls)) * float(n_bound) ** 2 * n_chord
    solves = (int(n_k) + 2) * float(n_bound) ** 2 + 2.0 * _lu_work(n_bound)
    return int(math.ceil(pairs + solves))


def _panel_march_size(ac, sett, fc, controls, resolution):
    """Return the full panel count, strip count and tied step [s] before dense assembly."""
    from ventorum.unsteady._panel import prepare_panel

    setup = prepare_panel(ac, fc, sett, controls=controls, resolution=resolution)
    return setup.n_panels, setup.n_strips, setup.dt_default


def _panel_pressure_work(n: int, strips: int) -> dict[str, tuple[int, int]]:
    """Return three times the extra operation counts for one sample and one steady solve.

    Each item is one part of the pressure Kutta work. Its first value is
    for one march sample and its second value is for one steady solve.
    """
    from ventorum.panel3d.kutta import MAX_ITERATIONS

    # _newton_pressure forms two velocity dot products per Jacobian entry.
    # Allow the rate difference too. Factor the strip matrix and solve one RHS.
    jacobian = 2 * (2 * 3 + 1) * strips**2
    newton = strips**3 + 3 * (2 * strips**2 + jacobian)
    # The singularity check computes the singular values of the square
    # strip Jacobian, 8 n^3 / 3 flops. A least-squares step is at most the
    # full SVD with both vector sets, 21 n^3 flops. These are the
    # Golub-Reinsch counts in Golub and Van Loan, Matrix Computations,
    # 4th ed., section 8.6.3. Reserve both at each iteration.
    svd = 3 * (3 + 21) * strips**3
    # Allow the full step, ten halvings and the accepted update. Each trial
    # updates doublets, three gradient components and rates on both sides.
    updates = 1 + 10 + 1
    edge = 2 * (2 * strips) * strips * (1 + 3 + 1)
    body = 2 * n * strips
    # _PanelStepper._solve already has the Morino body columns. Solve the
    # strip system for the identity and multiply the body columns by it.
    # Reserve this work at each iteration even when the columns are reused.
    sensitivity = 2 * (strips + n) * strips**2
    # A steady solve applies the sparse surface gradient once to the strip
    # columns and then at each evaluation. The stencil is not known before
    # the operator is built, so bound the (3 n, n) operator by a dense one.
    gradient = 2 * 3 * n * n * (strips + 1 + MAX_ITERATIONS * updates)
    return {
        "newton": (MAX_ITERATIONS * newton, MAX_ITERATIONS * newton),
        "svd": (MAX_ITERATIONS * svd, MAX_ITERATIONS * svd),
        # A steady solve finds one body RHS per strip once.
        "sensitivity": (MAX_ITERATIONS * 3 * sensitivity, 3 * n * body),
        # The steady trial doublets cover the full body, not the edge rows.
        "edge": (MAX_ITERATIONS * 3 * (body + updates * edge), MAX_ITERATIONS * 3 * updates * body),
        "gradient": (0, 3 * gradient),
    }


def _panel_march_work(
    size: tuple[int, int, float],
    *,
    ground: bool,
    moving: bool,
    steady: bool,
    n_steps: int | None,
    t_end_s: float | None,
    dt_s: float | None,
    n_marches: int,
    panel_kutta: str = "morino",
    coupled: bool = False,
) -> int:
    """Count panel kernel pairs, factorizations and triangular solves in work units.

    Use the full geometry, including hinge and transition stations. A folded
    solve needs fewer target rows. Bound a partial update by all panel pairs.
    The steady starting sheet has one long row, independent of its length.
    """
    n, strips, dt_default = size
    if n_steps is None:
        dt = dt_default if dt_s is None else dt_s
        steps = float(t_end_s) / float(dt)
        if not math.isfinite(steps):
            raise InputError("The requested time step gives too many steps for the work budget.")
        n_steps = max(1, math.ceil(steps - 1.0e-12))
    # Step zero has no attached row for an impulsive start. A steady
    # start can also solve the mean pose before motion at step zero.
    calls = n_steps + 1 + int(steady)
    attached = n_steps + 2 * int(steady)
    rows = n_steps * (n_steps + 1) // 2
    if steady:
        # Starting sheet, then long row, released row and attached row.
        rows += 1 + 3 * (n_steps + 1)
    body = 1 + (n_steps + 1 if moving else 0)
    images = calls if ground else 0
    factors = calls if ground else body
    pairs = (body + images) * n**2 + (1 + ground) * rows * n * strips
    if coupled and moving:
        # Each trial can restore the accepted control mesh before it moves.
        pairs += (n_steps + 1) * n**2
    # Each attached row adds one RHS per strip and one small dense solve.
    rhs = calls + attached * strips
    # Keep integer counts until the final division. A very small dt can
    # give a pair count larger than the largest finite float.
    unit = 3 * int(_RING_PAIR_FLOPS)
    march = pairs * unit + factors * n**3 + attached * strips**3 + 6 * n**2 * rhs
    # The steady base uses up to six unit onsets. Include the steady trim
    # probe or the two steady perturbations of an indicial response.
    base = (1 + ground) * n * (n + strips) * unit + n**3 + 36 * n**2
    probes = 3 if n_marches == 2 else 1 + int(steady or (coupled and moving))
    total = n_marches * march + probes * base
    if panel_kutta == "pressure":
        # The edge fit runs even at an impulsive step zero with no attached row.
        # In free flight the steady trim probe uses the stepper. A gust
        # field can require a separate initial sheet for that probe too.
        trim = int(coupled and steady)
        for sample, probe in _panel_pressure_work(n, strips).values():
            total += (n_marches * calls + 2 * trim) * sample + (probes - trim) * probe
    return (total + unit - 1) // unit


@dataclasses.dataclass(frozen=True, slots=True)
class _LatticeSteps:
    """Count the startup solves, trials per later step and later LU replacements."""

    start: int
    trials: int
    changes: int


def _lattice_steps(ac, sett, n_chord, ns, dt, ground, steady, case, coupled, iterations):
    """Plan a case on the solver grid with time step dt [s].

    The Python estimate without case data retains the bound for unknown
    histories. Agent waveforms use the motion sampler of the march. This
    includes the grid rates at jumps. Do not call an opaque function.
    """
    from ventorum.aero.loads import leg_force_rules
    from ventorum.unsteady.rings import build_ring_lattice
    from ventorum.unsteady.timedomain import _build_control_rig, _sample_motion

    if case is not None:
        coupled = bool(case.get("dofs"))
    trials = iterations if coupled else 1
    if case is None:
        start = 1 if not steady else 2 * (1 + int(coupled))
        return _LatticeSteps(start, trials, ns * trials if ground or _has_controls(ac) else 0)

    trim = steady and "dofs" in case
    disturbed = case.get("gust") is not None or any((case.get("initial_state") or {}).values())
    motion = case.get("motion") or {}
    controls = case.get("controls") or {}
    # A free pose in ground effect can change on every coupling trial.
    # A prescribed flap has the same deflection throughout a trial loop.
    moving_ground = ground and coupled
    changes = np.zeros(ns, dtype=bool)
    time = np.arange(ns + 1, dtype=np.float64) * dt

    def unresolved(history):
        if callable(history):
            return not isinstance(history, _NamedWaveform)
        # A trial span can have a different grid from the selected mesh.
        return len(history) != ns + 1

    for axis, history in motion.items():
        if unresolved(history):
            disturbed = True
            if ground:
                changes[:] = True
            continue
        values, rates = _sample_motion(history, time, dt, axis)
        disturbed |= bool(values[0] or rates[0])
        if ground:
            changes |= values[1:] != values[:-1]
    # An indicial control is a constant increment in the first history.
    # The second history has no command. Both keep the same LU.
    if controls and isinstance(controls, dict):
        if any(unresolved(history) for history in controls.values()):
            disturbed = True
            changes[:] = True
        else:
            lattice = _work_lattice(ac, sett, n_chord)
            rig, _, rates = _build_control_rig(
                lattice, build_ring_lattice(lattice), leg_force_rules(lattice)[0], controls, time, dt,
            )
            disturbed |= any(rate[0] != 0 for rate in rates.values())
            if rig is not None and rig.deflections_vary:
                changes |= np.any(rig.dd_edges[1:] != rig.dd_edges[:-1], axis=(1, 2))

    start = 1 if not steady else 2 * (1 + int(trim and disturbed))
    return _LatticeSteps(start, trials, ns * trials if moving_ground else int(np.count_nonzero(changes)))


def _strip_march_work(n, strips, samples, factors, polar, model, *, start=0):
    """Estimate strip work in ring pairs. The first *start* samples have no previous state."""
    from ventorum.unsteady.dynamic_stall import _MAX_HALVINGS, _NEWTON_ITERATIONS, _strip_step

    # Each mode has one unknown per strip. The chord and normal
    # responses each need a triangular solve pair per unknown and LU.
    # The agent supplies one polar for all strips. The mode count is
    # constant, so group the steps by startup and LU reuse.
    chord = n // strips
    has_cm = polar.Cm_data is not None
    first = _strip_step(0, model, chord, has_cm, same_lu=False, previous_two=None)
    changed = _strip_step(1, model, chord, has_cm, same_lu=False, previous_two=first.two)
    held = _strip_step(1, model, chord, has_cm, same_lu=True, previous_two=first.two)
    # A basis can also be priced on its own, without a Newton sample.
    new = min(factors, samples)
    groups = ((start, first), (new - start, changed), (samples - new, held))
    size = strips * (1 + int(first.two))
    builds = factors - new + sum(count for count, step in groups if step.rebuild)
    basis = builds * 2 * size * 2 * n**2
    # Allow a restart, the first evaluation and every line search trial.
    solves = 2 * _NEWTON_ITERATIONS
    trials = 2 + solves * (1 + _MAX_HALVINGS)
    # Each trial reads the current polar. Only samples after startup
    # have a previous state for the delay or the relaxation quadrature.
    reads = sum(count * step.reads for count, step in groups)
    lookup = reads * strips * len(polar.alpha)
    # Two matrix-vector products and the row scale and subtraction
    # for the Jacobian. Include the final bound strength correction.
    trial = 4 * strips * size + 2 * size**2
    sample = trials * trial + solves * (size**3 / 3 + 2 * size**2) + 2 * n * size
    return (basis + samples * sample + trials * lookup) / _RING_PAIR_FLOPS


def _time_march_work(
    ac: Aircraft,
    sett: SolverSettings,
    fc: FlightCondition,
    *,
    n_steps: int | None,
    t_end_s: float | None,
    dt_s: float | None,
    initial_wake: str = "impulsive",
    initial_wake_length_m: float | None = None,
    n_marches: int = 1,
    controls: tuple[str, ...] = (),
    resolution: float = 1.0,
    polars: vt.TabulatedAirfoil | None = None,
    dynamic_stall: Any = None,
    coupled: bool = False,
    iterations: int = 1,
    free_flight_case: dict[str, Any] | None = None,
    case: dict[str, Any] | None = None,
) -> int:
    """Estimate the work of a time march in budget units (kernel pair evaluations).

    The panel method uses :func:`_panel_march_work`. For the lattice,
    each step evaluates the active wake (``n0 + step`` rows of ``n_strips``
    rings) on the bound rings, the load points and the trailing edge:
    ``_TIME_MARCH_PAIRS_PER_RING`` pairs per bound ring per wake ring, plus
    ``_TIME_MARCH_CONTROL_PAIRS`` when the aircraft has a control surface.
    The sum over the steps is ``n_bound * n_strips * (ns * n0 +
    ns (ns + 1) / 2)``. Ground effect multiplies the pairs by
    ``_TIME_MARCH_GROUND_FACTOR`` (the images). A steady starting wake adds
    its ``n0`` rows once. Bound velocity kernels can run at each sample
    in ground effect or with a control surface. Reuse the bound LU and
    strip basis until the control geometry or ground pose changes. With
    a polar, include the strip response and Newton solves at every
    sample and each steady start. Only the steps after time zero repeat
    the wake and strip work in a coupled case.
    The result is for *n_marches* marches (two for an indicial response at a
    loaded mean state).

    The default time step is the one of the solver: the strip-width-weighted
    mean trailing-edge panel length of the planned lattice [m] divided by
    the speed [m/s]. Thus the step count of *t_end_s* and the number of
    steady starting-wake rows agree with the march, also for a chordwise
    spacing that is not uniform.
    """
    if sett.solver_type == "panel3d":
        return _panel_march_work(
            _panel_march_size(ac, sett, fc, controls, resolution),
            ground=fc.h is not None, moving=bool(controls), steady=initial_wake == "steady",
            n_steps=n_steps, t_end_s=t_end_s, dt_s=dt_s, n_marches=n_marches, panel_kutta=sett.panel_kutta,
        )
    n_strips = _strip_count(ac, sett)
    n_bound = _planned_panels(ac, sett, fc)
    n_chord = max(1, n_bound // max(n_strips, 1))
    dt_est = (
        float(dt_s) if dt_s is not None else _mean_te_panel_length(ac, sett, n_chord) / float(fc.V_inf)
    )
    if n_steps is not None:
        ns = int(n_steps)
    else:
        assert t_end_s is not None
        ns = max(1, int(math.ceil(float(t_end_s) / dt_est - 1.0e-12)))
    from ventorum.unsteady.timedomain import _resolve_initial_wake

    _, n0, _ = _resolve_initial_wake(
        initial_wake, initial_wake_length_m, c_ref=ac.c_ref, b_ref=ac.b_ref, dx_w=float(fc.V_inf) * dt_est,
    )
    has_controls = _has_controls(ac)
    ground = fc.h is not None
    per_ring = _TIME_MARCH_PAIRS_PER_RING + (_TIME_MARCH_CONTROL_PAIRS if has_controls else 0.0)
    g = _TIME_MARCH_GROUND_FACTOR if ground else 1.0
    wake_ring_steps = n_strips * (ns * n0 + ns * (ns + 1) // 2)
    # Reject an excessive grid before sampling a waveform or building
    # control histories. Even a single trial per step exceeds the limit.
    if case is None:
        case = free_flight_case
    minimum = math.ceil(n_marches * g * n_bound * per_ring * wake_ring_steps)
    if case is not None and minimum > MAX_CALL_WORK:
        return minimum
    plan = _lattice_steps(ac, sett, n_chord, ns, dt_est, ground, bool(n0), case, coupled, iterations)
    steps = ns * plan.trials
    n_bound_loads = 1 + (steps if ground or has_controls else 0)
    wake = plan.trials * wake_ring_steps + n0 * n_strips
    pairs = g * float(n_bound) * (
        per_ring * wake + _TIME_MARCH_BOUND_PAIRS * n_bound_loads * float(n_bound)
    )
    if initial_wake == "steady":
        steady_pairs = _TIME_MARCH_STEADY_START_PAIRS + (_TIME_MARCH_STEADY_START_CONTROL_PAIRS if has_controls else 0.0)
        pairs += g * steady_pairs * float(n_bound) ** 2
    work = n_marches * (pairs + (1 + plan.changes) * _lu_work(n_bound))
    if polars is not None:
        work += n_marches * _strip_march_work(
            n_bound, n_strips, plan.start + steps, plan.start + plan.changes, polars, dynamic_stall, start=plan.start,
        )
    return math.ceil(work)


def _march_plan(
    ac: Aircraft,
    fc: FlightCondition,
    sett: SolverSettings,
    settings: Any,
    cases: list[dict[str, Any]],
    *,
    n_steps: int | None,
    t_end_s: float | None,
    dt_s: float | None,
    resolution: float,
    n_marches: int = 1,
    iterations: int = 1,
    viscous: dict[str, Any],
) -> tuple[SolverSettings, SolverSettings, _SpanFit | None]:
    """Fit an automatic span count and check the total work before any solve."""
    _check_unsteady_bodies(ac)
    _check_method(ac, sett.solver_type, sett.wake_alignment, fc.h is not None)
    factor = number(resolution, "resolution", exclusive_min=0.0)
    grid = dict(n_steps=n_steps, t_end_s=t_end_s, dt_s=dt_s, n_marches=n_marches)
    panel = sett.solver_type == "panel3d"
    if panel:
        from ventorum.unsteady._panel import panel_n_chord

        nc = panel_n_chord(sett, factor)
        controls = [tuple(sorted(case.get("controls") or ())) for case in cases]

        @functools.cache
        def size(span, names):
            # Reject excessive resolution before even allocating the mesh.
            strips = sum((surf.n_panels or span) * (2 if surf.is_symmetric else 1) for surf in ac.surfaces)
            lower = 2 * nc * strips
            if lower > MAX_TOTAL_PANELS:
                return lower, strips, None
            s = sett.clone()
            s.n_panels = span
            return _panel_march_size(ac, s, fc, names, factor)

        def panels(s):
            return max(size(s.n_panels, names)[0] for names in controls)

        def strips(s):
            return max(size(s.n_panels, names)[1] for names in controls)

        def work(s):
            count = panels(s)
            if count > MAX_TOTAL_PANELS:
                # The fit already excludes this count. Report a lower bound
                # from one assembly and one factorization without a mesh.
                return count**2 + count**3 // (3 * int(_RING_PAIR_FLOPS))
            return iterations * sum(
                _panel_march_work(size(s.n_panels, names), ground=fc.h is not None, coupled="dofs" in case,
                                  moving=bool(names), steady=case.get("initial_wake") == "steady",
                                  panel_kutta=s.panel_kutta, **grid)
                for case, names in zip(cases, controls)
            )

        sett, fit = _fit_span(ac, sett, settings, panels, work, strips=strips)
        count = panels(sett)
        if count > MAX_TOTAL_PANELS:
            raise InputError(f"The mesh is too large. It needs at least {count} panels. "
                             f"The limit is {MAX_TOTAL_PANELS}. Reduce n_panels, n_chord or resolution.")
        case_sett = sett
    else:
        if factor != 1.0:
            raise InputError("Use resolution with settings.solver='panel3d'.")

        def work(s):
            total = 0
            for case in cases:
                total += _time_march_work(
                    ac, s, fc, initial_wake=case.get("initial_wake", "impulsive"),
                    initial_wake_length_m=case.get("initial_wake_length"), case=case,
                    iterations=iterations, **viscous, **grid,
                )
            return total

        sett, fit = _fit_span(ac, sett, settings, lambda s: _planned_panels(ac, s, fc, cap=False), work)
        case_sett = _case_settings(ac, sett, _check_mesh(ac, sett), fc)
    hint = "smaller s_end" if n_marches == 2 else "fewer time steps (smaller n_steps or t_end_s)"
    if len(cases) > 1:
        hint = "fewer cases, " + hint
    if not panel and any(case.get("initial_wake") == "steady" for case in cases):
        hint += ", a shorter initial_wake_length_m,"
    _check_call_work(work(case_sett), hint + " or fewer panels (smaller n_panels or n_chord)")
    return sett, case_sett, fit


_TIME_RESPONSE_AGENT_CASE_KEYS = (
    "motion",
    "controls",
    "gust",
    "profile_drag",
    "initial_wake",
    "initial_wake_length_m",
)


def _parse_time_response_case(
    ac: Aircraft,
    *,
    motion: Any = None,
    controls: Any = None,
    gust: Any = None,
    profile_drag: Any = False,
    initial_wake: Any = "impulsive",
    initial_wake_length_m: Any = None,
) -> dict[str, Any]:
    """Parse per-case inputs of :func:`time_response` into Python solver keywords."""
    init_wake_val, init_wake_len_val = _parse_initial_wake(initial_wake, initial_wake_length_m)

    motion_arg: dict[str, Any] | None = None
    if motion is not None:
        m_obj = check_keys(motion, list(_MOTION_AGENT_AXES), "motion")
        motion_arg = {
            _MOTION_AGENT_AXES[k][0]: _parse_waveform(v, f"motion.{k}", scale=_MOTION_AGENT_AXES[k][1])
            for k, v in m_obj.items()
        }

    controls_arg: dict[str, Any] | None = None
    if controls is not None:
        if not isinstance(controls, dict):
            raise InputError(f"'controls' must be a JSON object mapping control names, got {type(controls).__name__}.")
        known = list(ac.control_names())
        controls_arg = {}
        for cname, cspec in controls.items():
            if not isinstance(cname, str) or cname not in known:
                raise InputError(f"Unknown control name {cname!r}; available controls: {known}.")
            if cspec is None:
                raise InputError(f"controls.{cname} is null. Omit the key to keep the default deflection.")
            controls_arg[cname] = _parse_waveform(cspec, f"controls.{cname}", scale=math.pi / 180.0)

    gust_fn = None if gust is None else _parse_gust_spec(gust)

    case_kwargs: dict[str, Any] = {
        "motion": motion_arg,
        "controls": controls_arg,
        "gust": gust_fn,
        "profile_drag": boolean(profile_drag, "profile_drag"),
        "initial_wake": init_wake_val,
        "initial_wake_length": init_wake_len_val,
    }
    return case_kwargs


def _history_payload(res: vt.TimeResponseResult | vt.FreeFlightResult) -> dict[str, Any]:
    """Add units to the history keys of the single and batch tools."""
    data = res.to_dict()
    data["controls_rad"] = data.pop("controls", {})
    data["controls_dot_rad_s"] = data.pop("controls_dot", {})
    data["gust_velocity_m_s"] = data.pop("gust_velocity")
    data["peak_local_mach_time_s"] = data.pop("peak_local_mach_time")
    return data


def _march_settings_payload(res, sett, case_sett, fit):
    """Report the resolved chord count and the device that ran the march."""
    used = settings_payload(sett, res.base)
    if sett.solver_type == "panel3d":
        used.update(
            solver_used="panel3d", n_chord_used=int(res.n_chord),
            panel_kutta=sett.panel_kutta, panel_chord_spacing=sett.panel_chord_spacing,
            panel_backend_requested=sett.panel_backend, device=res.device, precision=res.precision,
        )
        if sett.panel_wake_length is not None:
            used["panel_wake_length_m"] = sett.panel_wake_length
    used.update(_mesh_note(case_sett is not sett, case_sett, fit))
    return used


def _format_time_response_payload(
    res: vt.TimeResponseResult,
    ac: Aircraft,
    c: dict[str, Any],
    x_cg: float,
    sett: SolverSettings,
    case_sett: SolverSettings,
    fit: _SpanFit | None,
    dl: str,
) -> dict[str, Any]:
    """Build the JSON-safe payload for one :class:`ventorum.TimeResponseResult`."""
    data = _history_payload(res)

    where = "free air" if c["h_m"] is None else f"h={c['h_m']:g} m (h/c={c['h_m'] / res.c_ref:.3f})"
    summary = (
        f"[Ventorum RESULT] Time response of {ac.name} at alpha={c['alpha_deg']:g} deg, "
        f"V={c['V_inf_m_s']:g} m/s, {where} ({res.n_steps} steps, t_end={float(res.time[-1]):.4g} s, "
        f"dt={res.dt:.4g} s): CL in [{float(np.min(res.CL)):.4f}, {float(np.max(res.CL)):.4f}] "
        f"(final {float(res.CL[-1]):.4f}), Cm in [{float(np.min(res.Cm)):.4f}, {float(np.max(res.Cm)):.4f}] "
        f"(final {float(res.Cm[-1]):.4f}) about x_cg={x_cg:.4f} m. "
        f"{device_summary_text(res.device, res.precision)}"
    )
    if res.trust is not None:
        summary += f" Trust {res.trust.score:.2f} ({res.trust.rating}), {len(res.trust.warnings)} warning(s)."

    trust_out = trust_payload(res.trust)
    if dl == "summary":
        trust_out = compact_trust(trust_out)

    settings_used = _march_settings_payload(res, sett, case_sett, fit)
    out: dict[str, Any] = {
        "status": "success",
        "executive_summary": summary,
        **data,
        "condition_used": condition_payload(c),
        "settings_used": settings_used,
        "trust": trust_out,
    }
    if dl == "summary":
        out.pop("strip_cl", None)
    else:
        out["geometry"] = geometry_payload(ac)
    return out


@_tool
def time_response(
    wing: Any = None,
    aircraft: Any = None,
    flight_condition: dict[str, Any] | None = None,
    x_cg_m: float | None = None,
    t_end_s: float | None = None,
    n_steps: int | None = None,
    dt_s: float | None = None,
    motion: dict[str, Any] | None = None,
    controls: dict[str, Any] | None = None,
    gust: dict[str, Any] | None = None,
    store: str = "loads",
    initial_wake: str = "impulsive",
    initial_wake_length_m: float | None = None,
    settings: dict[str, Any] | None = None,
    detail_level: str = "standard",
    profile_drag: bool = False,
    resolution: float = 1.0,
    polars: dict[str, Any] | None = None,
    dynamic_stall: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute the time-domain aerodynamic response with vortex rings or source-doublet panels.

    Parameters
    ----------
    wing : dict or None
        One surface specification.
    aircraft : dict or None
        Multi-surface aircraft specification.
    flight_condition : dict or None
        Mean flight condition (``V_inf_m_s``, ``alpha_deg``, ``beta_deg``,
        ``rho_kg_m3`` or ``altitude_m``, optional ``h_m`` for ground effect).
    x_cg_m : float or None
        Centre-of-gravity x coordinate [m], geometry axes (x aft).
    t_end_s : float or None
        End time [s]. Give exactly one of *t_end_s* or *n_steps*.
    n_steps : int or None
        Number of time steps to march [-]. Give exactly one of *t_end_s* or
        *n_steps*.
    dt_s : float or None
        Time step [s]. Use the mean panel length for panel3d or the mean
        trailing-edge panel length for VLM. Divide by the speed [m/s].
    motion : dict or None
        Prescribed six-axis rigid-body motion (``x_m``, ``y_m``, ``z_m`` [m];
        ``roll_deg``, ``pitch_deg``, ``yaw_deg`` [deg]), each a waveform object
        (``harmonic``, ``step``, ``ramp``, or ``samples`` with explicit
        ``values`` of length ``n_steps + 1``) or a bare array of that length.
    controls : dict or None
        Prescribed control deflections [deg] keyed by control name, each a
        waveform object or sample array as for *motion*.
    gust : dict or None
        Named gust specification (``sharp_edged``, ``one_minus_cosine``, or
        ``wind_shear``).
    store : {'loads', 'strengths'}
        ``"loads"`` (default) or ``"strengths"``.
    initial_wake : {'impulsive', 'steady'}
        Start type of the wake: ``"impulsive"`` (default) or ``"steady"``.
    initial_wake_length_m : float or None
        Length ``L0`` [m] of the steady initial wake (allowed only with
        ``initial_wake="steady"``). VLM uses ``max(20 * c_ref, 5 * b_ref)``.
        The panel method uses the length of the steady sheet.
    settings : dict or None
        Solver settings. Use ``"vlm"``, ``"auto"`` or ``"panel3d"``.
        For panels, set ``panel_kutta`` to ``"morino"`` (default) or
        ``"pressure"``. Check ``trust_notes`` for pressure Kutta convergence.
    detail_level : {'summary', 'standard', 'full'}
        Verbosity of the payload.
    resolution : float, optional
        Scale the panel chord count and its inverse time step. Default 1.
    polars : dict, optional
        VLM section polar with alpha_deg [deg], Cl, Cd and optional Cm and Cl_circulation [-].
    dynamic_stall : dict, optional
        Goman-Khrabrov (default) or Sheng-Galbraith-Coton model with polars.
        Give stall angles in deg, reduced rate in rad per semichord time
        and time constants in units of c/(2 V) [-].
    profile_drag : bool, optional
        Include section profile drag and its moment in the march. Default False.

    Returns
    -------
    dict
        JSON-safe payload built from :meth:`ventorum.TimeResponseResult.to_dict`.
    """
    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    c = parse_condition(flight_condition)
    sett = parse_march_settings(settings)
    dl = parse_detail_level(detail_level)
    store_val = string(store, "store", ("loads", "strengths"))
    base_rp = ac.moment_reference()
    x_cg = number(x_cg_m, "x_cg_m") if x_cg_m is not None else float(base_rp[0])
    ac.ref_point = np.array([x_cg, float(base_rp[1]), float(base_rp[2])])
    ac.compute_reference_values()

    if (t_end_s is None) == (n_steps is None):
        raise InputError("Give exactly one of 't_end_s' or 'n_steps'.")
    t_end_val = None if t_end_s is None else number(t_end_s, "t_end_s", exclusive_min=0.0)
    n_steps_val = None if n_steps is None else integer(n_steps, "n_steps", minimum=1)
    dt_val = None if dt_s is None else number(dt_s, "dt_s", exclusive_min=0.0)

    case_kwargs = _parse_time_response_case(
        ac,
        motion=motion,
        controls=controls,
        gust=gust,
        profile_drag=profile_drag,
        initial_wake=initial_wake,
        initial_wake_length_m=initial_wake_length_m,
    )

    fc = make_flight_condition(c)
    viscous = parse_march_polars(polars, dynamic_stall)
    sett, case_sett, fit = _march_plan(
        ac, fc, sett, settings, [case_kwargs],
        viscous=viscous,
        n_steps=n_steps_val, t_end_s=t_end_val, dt_s=dt_val,
        resolution=resolution,
    )

    res = vt.time_response(
        ac,
        fc,
        case_sett,
        resolution=resolution,
        **viscous,
        t_end=t_end_val,
        n_steps=n_steps_val,
        dt=dt_val,
        store=store_val,
        **case_kwargs,
    )
    return _format_time_response_payload(res, ac, c, x_cg, sett, case_sett, fit, dl)


@_tool
def time_response_batch(
    wing: Any = None,
    aircraft: Any = None,
    flight_condition: dict[str, Any] | None = None,
    x_cg_m: float | None = None,
    t_end_s: float | None = None,
    n_steps: int | None = None,
    dt_s: float | None = None,
    cases: list[dict[str, Any]] | None = None,
    store: str = "loads",
    n_jobs: int | str = "auto",
    settings: dict[str, Any] | None = None,
    detail_level: str = "standard",
    resolution: float = 1.0,
    polars: dict[str, Any] | None = None,
    dynamic_stall: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run many time-domain response cases of one aircraft and return per-case outputs in case order.

    Parameters
    ----------
    wing : dict or None
        One surface specification.
    aircraft : dict or None
        Multi-surface aircraft specification.
    flight_condition : dict or None
        Shared mean flight condition (``V_inf_m_s``, ``alpha_deg``, ``beta_deg``,
        ``rho_kg_m3`` or ``altitude_m``, optional ``h_m`` for ground effect).
    x_cg_m : float or None
        Shared centre-of-gravity x coordinate [m], geometry axes (x aft).
    t_end_s : float or None
        Shared end time [s]. Give exactly one of *t_end_s* or *n_steps*.
    n_steps : int or None
        Shared number of time steps to march [-]. Give exactly one of
        *t_end_s* or *n_steps*.
    dt_s : float or None
        Shared time step [s]. Use the mean panel length for panel3d or the mean
        trailing-edge panel length for VLM. Divide by the speed [m/s].
    cases : list of dict
        Non-empty list of per-case objects (``motion``, ``controls``, ``gust``,
        ``profile_drag``, ``initial_wake``, ``initial_wake_length_m``).
    store : {'loads', 'strengths'}
        Shared storage mode: ``"loads"`` (default) or ``"strengths"``.
    n_jobs : int or str
        Parallel worker threads on the CPU (``"auto"`` or 1 to 64). Ignored on
        the GPU, where cases run one after another.
    settings : dict or None
        Shared solver settings. Use ``"vlm"``, ``"auto"`` or ``"panel3d"``.
        For panels, set ``panel_kutta`` to ``"morino"`` (default) or
        ``"pressure"``. Check ``trust_notes`` for pressure Kutta convergence.
    detail_level : {'summary', 'standard', 'full'}
        Verbosity of each per-case payload.
    resolution : float, optional
        Scale the panel chord count and its inverse time step. Default 1.
    polars : dict, optional
        Shared VLM section polar with alpha_deg [deg], Cl, Cd and optional Cm and Cl_circulation [-].
    dynamic_stall : dict, optional
        Shared Goman-Khrabrov (default) or Sheng-Galbraith-Coton model with polars.
        Give stall angles in deg, reduced rate in rad per semichord time
        and time constants in units of c/(2 V) [-].

    Returns
    -------
    dict
        JSON-safe payload with ``"results"`` (list of single-tool outputs in
        case order), ``"n_cases"`` and ``"executive_summary"``.
    """
    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    c = parse_condition(flight_condition)
    sett = parse_march_settings(settings)
    dl = parse_detail_level(detail_level)
    store_val = string(store, "store", ("loads", "strengths"))
    workers = "auto" if n_jobs is None else _jobs(n_jobs)
    base_rp = ac.moment_reference()
    x_cg = number(x_cg_m, "x_cg_m") if x_cg_m is not None else float(base_rp[0])
    ac.ref_point = np.array([x_cg, float(base_rp[1]), float(base_rp[2])])
    ac.compute_reference_values()

    if (t_end_s is None) == (n_steps is None):
        raise InputError("Give exactly one of 't_end_s' or 'n_steps'.")
    t_end_val = None if t_end_s is None else number(t_end_s, "t_end_s", exclusive_min=0.0)
    n_steps_val = None if n_steps is None else integer(n_steps, "n_steps", minimum=1)
    dt_val = None if dt_s is None else number(dt_s, "dt_s", exclusive_min=0.0)

    if not isinstance(cases, (list, tuple)) or len(cases) == 0:
        raise InputError("'cases' must be a non-empty array of case objects.")

    parsed_cases: list[dict[str, Any]] = []
    for idx, raw_case in enumerate(cases):
        where = f"cases[{idx}]"
        d = check_keys(raw_case, _TIME_RESPONSE_AGENT_CASE_KEYS, where)
        try:
            case_kwargs = _parse_time_response_case(
                ac,
                motion=d.get("motion"),
                controls=d.get("controls"),
                gust=d.get("gust"),
                profile_drag=d.get("profile_drag", False),
                initial_wake=d.get("initial_wake", "impulsive"),
                initial_wake_length_m=d.get("initial_wake_length_m"),
            )
        except Exception as exc:
            msg = str(exc)
            if not msg.startswith(f"{where}:"):
                raise type(exc)(f"{where}: {msg}") from exc
            raise
        parsed_cases.append(case_kwargs)

    fc = make_flight_condition(c)
    viscous = parse_march_polars(polars, dynamic_stall)
    sett, case_sett, fit = _march_plan(
        ac, fc, sett, settings, parsed_cases,
        viscous=viscous,
        n_steps=n_steps_val, t_end_s=t_end_val, dt_s=dt_val,
        resolution=resolution,
    )

    results = vt.time_response_batch(
        ac,
        fc,
        case_sett,
        resolution=resolution,
        **viscous,
        cases=parsed_cases,
        t_end=t_end_val,
        n_steps=n_steps_val,
        dt=dt_val,
        store=store_val,
        n_jobs=workers,
    )
    case_payloads = [
        _format_time_response_payload(res, ac, c, x_cg, sett, case_sett, fit, dl)
        for res in results
    ]

    first = results[0]
    where = "free air" if c["h_m"] is None else f"h={c['h_m']:g} m (h/c={c['h_m'] / first.c_ref:.3f})"
    cl_min = min(float(np.min(r.CL)) for r in results)
    cl_max = max(float(np.max(r.CL)) for r in results)
    summary = (
        f"[Ventorum RESULT] Time-response batch of {len(results)} case(s) for {ac.name} at "
        f"alpha={c['alpha_deg']:g} deg, V={c['V_inf_m_s']:g} m/s, {where} ({first.n_steps} steps, "
        f"t_end={float(first.time[-1]):.4g} s, dt={first.dt:.4g} s): CL across cases in "
        f"[{cl_min:.4f}, {cl_max:.4f}]. {device_summary_text(first.device, first.precision)}"
    )
    return {
        "status": "success",
        "executive_summary": summary,
        "n_cases": len(case_payloads),
        "results": case_payloads,
        "condition_used": condition_payload(c),
        "settings_used": case_payloads[0]["settings_used"],
    }


@_tool
def indicial_response(
    wing: Any = None,
    aircraft: Any = None,
    flight_condition: dict[str, Any] | None = None,
    x_cg_m: float | None = None,
    kind: str | None = None,
    s_end: float = 20.0,
    amplitude: float = 1.0e-4,
    control: str | None = None,
    settings: dict[str, Any] | None = None,
    detail_level: str = "standard",
    profile_drag: bool = False,
    resolution: float = 1.0,
    polars: dict[str, Any] | None = None,
    dynamic_stall: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute unit-step indicial aerodynamic responses (Wagner, Kussner, control step).

    Parameters
    ----------
    wing : dict or None
        One surface specification.
    aircraft : dict or None
        Multi-surface aircraft specification.
    flight_condition : dict or None
        Mean flight condition (``V_inf_m_s``, ``alpha_deg``, ``beta_deg``,
        ``rho_kg_m3`` or ``altitude_m``, optional ``h_m`` for ground effect).
    x_cg_m : float or None
        Centre-of-gravity x coordinate [m], geometry axes (x aft).
    kind : {'alpha', 'gust', 'control'}
        Indicial response kind. Required.
    s_end : float
        Final semichord distance ``2 V_inf t / c_ref`` [-]. Default 20.0.
    amplitude : float
        Step amplitude [rad] (or ``w_g / V_inf`` [-] for ``'gust'``). Default 1e-4.
    control : str or None
        Control surface name (required when ``kind='control'``).
    settings : dict or None
        Solver settings. Use ``"vlm"``, ``"auto"`` or ``"panel3d"``.
        For panels, set ``panel_kutta`` to ``"morino"`` (default) or
        ``"pressure"``. Check ``trust_notes`` for pressure Kutta convergence.
    detail_level : {'summary', 'standard', 'full'}
        Verbosity of the payload.
    resolution : float, optional
        Scale the panel chord count and its inverse time step. Default 1.
    polars : dict, optional
        VLM section polar with alpha_deg [deg], Cl, Cd and optional Cm and Cl_circulation [-].
    dynamic_stall : dict, optional
        Goman-Khrabrov (default) or Sheng-Galbraith-Coton model with polars.
        Give stall angles in deg, reduced rate in rad per semichord time
        and time constants in units of c/(2 V) [-].
    profile_drag : bool, optional
        Include section profile drag and its moment in the step response. Default False.

    Returns
    -------
    dict
        JSON-safe payload built from :meth:`ventorum.IndicialResult.to_dict`.
        The time of the peak local Mach number is ``peak_local_mach_time_s`` [s].
    """
    if kind is None:
        raise InputError("missing required argument 'kind' ('alpha', 'gust' or 'control').")
    kind_val = string(kind, "kind", ("alpha", "gust", "control"))
    s_end_val = number(s_end, "s_end", exclusive_min=0.0, maximum=200.0)
    amp_val = number(amplitude, "amplitude", exclusive_min=0.0, maximum=1.0)
    drag_val = boolean(profile_drag, "profile_drag")
    ctrl_val = None if control is None else string(control, "control")
    if kind_val == "control" and (ctrl_val is None or not ctrl_val.strip()):
        raise InputError("kind='control' requires a non-empty 'control' name.")
    if kind_val != "control" and ctrl_val is not None:
        raise InputError(f"'control' is only accepted when kind='control', got {ctrl_val!r}.")

    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    c = parse_condition(flight_condition)
    sett = parse_march_settings(settings)
    dl = parse_detail_level(detail_level)
    base_rp = ac.moment_reference()
    x_cg = number(x_cg_m, "x_cg_m") if x_cg_m is not None else float(base_rp[0])
    ac.ref_point = np.array([x_cg, float(base_rp[1]), float(base_rp[2])])
    ac.compute_reference_values()

    fc = make_flight_condition(c)
    viscous = parse_march_polars(polars, dynamic_stall)
    sett, case_sett, fit = _march_plan(
        ac, fc, sett, settings, [{"controls": (ctrl_val,) if ctrl_val is not None else ()}],
        viscous=viscous,
        n_steps=None, t_end_s=s_end_val * float(ac.c_ref) / (2.0 * float(fc.V_inf)), dt_s=None,
        resolution=resolution, n_marches=2,
    )

    res = vt.indicial_response(
        ac,
        fc,
        case_sett,
        resolution=resolution,
        **viscous,
        kind=kind_val,
        s_end=s_end_val,
        amplitude=amp_val,
        control=ctrl_val,
        profile_drag=drag_val,
    )
    data = res.to_dict()
    data["peak_local_mach_time_s"] = data.pop("peak_local_mach_time")

    where = "free air" if c["h_m"] is None else f"h={c['h_m']:g} m (h/c={c['h_m'] / res.c_ref:.3f})"
    steady_txt = "" if res.steady is None else f" (steady CL={res.steady['CL']:.4f}/rad)"
    summary = (
        f"[Ventorum RESULT] Indicial response ({kind_val}) of {ac.name} at alpha={c['alpha_deg']:g} deg, "
        f"V={c['V_inf_m_s']:g} m/s, {where} (s_end={float(res.s[-1]):.3g}, {res.n_steps} steps): "
        f"CL final={float(res.CL[-1]):.4f}/rad{steady_txt}, Cm final={float(res.Cm[-1]):.4f}/rad "
        f"about x_cg={x_cg:.4f} m. {device_summary_text(res.device, res.precision)}"
    )
    if res.trust is not None:
        summary += f" Trust {res.trust.score:.2f} ({res.trust.rating}), {len(res.trust.warnings)} warning(s)."

    trust_out = trust_payload(res.trust)
    if dl == "summary":
        trust_out = compact_trust(trust_out)

    settings_used = _march_settings_payload(res, sett, case_sett, fit)
    out: dict[str, Any] = {
        "status": "success",
        "executive_summary": summary,
        **data,
        "condition_used": condition_payload(c),
        "settings_used": settings_used,
        "trust": trust_out,
    }
    if dl == "summary":
        out.pop("strip_cl", None)
    else:
        out["geometry"] = geometry_payload(ac)
    return out

_FREE_FLIGHT_DOFS = ("x", "y", "z", "roll", "pitch", "yaw")
_FREE_FLIGHT_STATE_KEYS: dict[str, tuple[str, float]] = {
    "x_m": ("x", 1.0),
    "y_m": ("y", 1.0),
    "z_m": ("z", 1.0),
    "roll_deg": ("roll", math.pi / 180.0),
    "pitch_deg": ("pitch", math.pi / 180.0),
    "yaw_deg": ("yaw", math.pi / 180.0),
    "x_dot_m_s": ("x_dot", 1.0),
    "y_dot_m_s": ("y_dot", 1.0),
    "z_dot_m_s": ("z_dot", 1.0),
    "roll_dot_deg_s": ("roll_dot", math.pi / 180.0),
    "pitch_dot_deg_s": ("pitch_dot", math.pi / 180.0),
    "yaw_dot_deg_s": ("yaw_dot", math.pi / 180.0),
}
# Worst-case number of coupling sub-iterations per step of ventorum.free_flight.
_FREE_FLIGHT_MAX_SUBITERATIONS = 20


def _parse_inertia_tensor(spec: Any) -> np.ndarray:
    """Build the 3 x 3 inertia tensor [kg m^2] from the agent entries xx, yy, zz, xy, xz, yz."""
    d = check_keys(spec, ("xx", "yy", "zz", "xy", "xz", "yz"), "inertia_kg_m2")
    for req_k in ("xx", "yy", "zz"):
        if req_k not in d:
            raise InputError(f"inertia_kg_m2: '{req_k}' is required.")
    v = {k: number(d[k], f"inertia_kg_m2.{k}") if k in d else 0.0 for k in ("xx", "yy", "zz", "xy", "xz", "yz")}
    return np.array(
        [
            [v["xx"], v["xy"], v["xz"]],
            [v["xy"], v["yy"], v["yz"]],
            [v["xz"], v["yz"], v["zz"]],
        ],
        dtype=np.float64,
    )


_FREE_FLIGHT_AGENT_CASE_KEYS = (
    "dofs",
    "initial_state",
    "motion",
    "controls",
    "thrust",
    "gust",
    "profile_drag",
    "initial_wake",
    "initial_wake_length_m",
)


def _parse_free_flight_case(
    ac: Aircraft,
    *,
    dofs: Any = None,
    initial_state: Any = None,
    motion: Any = None,
    controls: Any = None,
    thrust: Any = None,
    gust: Any = None,
    profile_drag: Any = False,
    initial_wake: Any = "impulsive",
    initial_wake_length_m: Any = None,
) -> dict[str, Any]:
    """Parse per-case inputs of :func:`free_flight` into Python solver keywords."""
    init_wake_val, init_wake_len_val = _parse_initial_wake(initial_wake, initial_wake_length_m)

    if dofs is None:
        dofs_val: tuple[str, ...] = _FREE_FLIGHT_DOFS
    else:
        if not isinstance(dofs, (list, tuple)):
            raise InputError(f"'dofs' must be an array of names from {list(_FREE_FLIGHT_DOFS)}.")
        dofs_val = tuple(string(v, "dofs[]", _FREE_FLIGHT_DOFS) for v in dofs)
        if len(set(dofs_val)) != len(dofs_val):
            raise InputError(f"'dofs' has repeated names: {list(dofs_val)}.")

    state_arg: dict[str, float] | None = None
    if initial_state is not None:
        s_obj = check_keys(initial_state, list(_FREE_FLIGHT_STATE_KEYS), "initial_state")
        state_arg = {}
        for k, v in s_obj.items():
            key, scale = _FREE_FLIGHT_STATE_KEYS[k]
            base_dof = key[:-4] if key.endswith("_dot") else key
            if base_dof not in dofs_val:
                raise InputError(f"initial_state.{k} refers to the frozen DOF {base_dof!r}; use 'motion' for it.")
            state_arg[key] = number(v, f"initial_state.{k}") * scale

    motion_arg: dict[str, Any] | None = None
    if motion is not None:
        m_obj = check_keys(motion, list(_MOTION_AGENT_AXES), "motion")
        motion_arg = {}
        for k, v in m_obj.items():
            axis, scale = _MOTION_AGENT_AXES[k]
            if axis in dofs_val:
                raise InputError(
                    f"motion.{k} refers to the free DOF {axis!r}; remove it from 'dofs' or from 'motion'."
                )
            motion_arg[axis] = _parse_waveform(v, f"motion.{k}", scale=scale)

    controls_arg: dict[str, Any] | None = None
    if controls is not None:
        if not isinstance(controls, dict):
            raise InputError(f"'controls' must be a JSON object mapping control names, got {type(controls).__name__}.")
        known = list(ac.control_names())
        controls_arg = {}
        for cname, cspec in controls.items():
            if not isinstance(cname, str) or cname not in known:
                raise InputError(f"Unknown control name {cname!r}; available controls: {known}.")
            if cspec is None:
                raise InputError(f"controls.{cname} is null. Omit the key to keep the default deflection.")
            controls_arg[cname] = _parse_waveform(cspec, f"controls.{cname}", scale=math.pi / 180.0)

    thrust_fn = None
    thrust_point = None
    if thrust is not None:
        t_obj = check_keys(thrust, ("force_N", "moment_Nm", "point_m"), "thrust")
        f_b = vector3(t_obj["force_N"], "thrust.force_N") if "force_N" in t_obj else np.zeros(3)
        m_b = vector3(t_obj["moment_Nm"], "thrust.moment_Nm") if "moment_Nm" in t_obj else np.zeros(3)
        thrust_point = vector3(t_obj["point_m"], "thrust.point_m") if "point_m" in t_obj else None

        def thrust_fn(t: float, _f: np.ndarray = f_b, _m: np.ndarray = m_b) -> tuple[np.ndarray, np.ndarray]:
            return _f, _m

    gust_fn = None if gust is None else _parse_gust_spec(gust)

    case_kwargs: dict[str, Any] = {
        "dofs": dofs_val,
        "initial_state": state_arg,
        "motion": motion_arg,
        "controls": controls_arg,
        "thrust": thrust_fn,
        "thrust_point": thrust_point,
        "gust": gust_fn,
        "profile_drag": boolean(profile_drag, "profile_drag"),
        "initial_wake": init_wake_val,
        "initial_wake_length": init_wake_len_val,
    }
    return case_kwargs


def _format_free_flight_payload(
    res: vt.FreeFlightResult,
    ac: Aircraft,
    c: dict[str, Any],
    x_cg: float,
    sett: SolverSettings,
    case_sett: SolverSettings,
    fit: _SpanFit | None,
    dl: str,
) -> dict[str, Any]:
    """Build the JSON-safe payload for one :class:`ventorum.FreeFlightResult`."""
    data = _history_payload(res)

    where = "free air" if c["h_m"] is None else f"h={c['h_m']:g} m (h/c={c['h_m'] / res.c_ref:.3f})"
    stop_txt = f" Stopped at step {res.ground_contact_step} by ground contact." if res.ground_contact else ""
    sub_mean = float(np.mean(res.subiterations[1:])) if res.n_steps > 0 else 0.0
    summary = (
        f"[Ventorum RESULT] Free flight of {ac.name} at alpha={c['alpha_deg']:g} deg, "
        f"V={c['V_inf_m_s']:g} m/s, {where}, free DOFs {list(res.dofs)} ({res.n_steps} steps, "
        f"t_end={float(res.time[-1]):.4g} s, dt={res.dt:.4g} s): final z={float(res.z[-1]):.4g} m, "
        f"pitch={math.degrees(float(res.pitch[-1])):.4g} deg, CL={float(res.CL[-1]):.4f}. "
        f"Initial imbalance: force {float(np.linalg.norm(res.initial_force_imbalance)):.4g} N, "
        f"moment {float(np.linalg.norm(res.initial_moment_imbalance)):.4g} N m about the CG "
        f"x={x_cg:.4f} m. Coupling sub-iterations: mean {sub_mean:.2f}, max {int(np.max(res.subiterations))}."
        f"{stop_txt} {device_summary_text(res.device, res.precision)}"
    )
    if res.trust is not None:
        summary += f" Trust {res.trust.score:.2f} ({res.trust.rating}), {len(res.trust.warnings)} warning(s)."

    trust_out = trust_payload(res.trust)
    if dl == "summary":
        trust_out = compact_trust(trust_out)

    settings_used = _march_settings_payload(res, sett, case_sett, fit)
    out: dict[str, Any] = {
        "status": "success",
        "executive_summary": summary,
        **data,
        "condition_used": condition_payload(c),
        "settings_used": settings_used,
        "trust": trust_out,
    }
    if dl == "summary":
        out.pop("strip_cl", None)
    else:
        out["geometry"] = geometry_payload(ac)
    return out


@_tool
def free_flight(
    wing: Any = None,
    aircraft: Any = None,
    flight_condition: dict[str, Any] | None = None,
    x_cg_m: float | None = None,
    mass_kg: float | None = None,
    inertia_kg_m2: dict[str, Any] | None = None,
    dofs: list[str] | None = None,
    t_end_s: float | None = None,
    n_steps: int | None = None,
    dt_s: float | None = None,
    initial_state: dict[str, Any] | None = None,
    motion: dict[str, Any] | None = None,
    controls: dict[str, Any] | None = None,
    thrust: dict[str, Any] | None = None,
    gust: dict[str, Any] | None = None,
    gravity_m_s2: float | None = None,
    store: str = "loads",
    max_subiterations: int | None = None,
    coupling_tol: float | None = None,
    initial_wake: str = "impulsive",
    initial_wake_length_m: float | None = None,
    settings: dict[str, Any] | None = None,
    detail_level: str = "standard",
    profile_drag: bool = False,
    resolution: float = 1.0,
    polars: dict[str, Any] | None = None,
    dynamic_stall: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute the free-body flight response with vortex rings or source-doublet panels.

    Parameters
    ----------
    wing : dict or None
        One surface specification.
    aircraft : dict or None
        Multi-surface aircraft specification.
    flight_condition : dict or None
        Mean flight condition (``V_inf_m_s``, ``alpha_deg``, ``beta_deg``,
        ``rho_kg_m3`` or ``altitude_m``, optional ``h_m`` for ground effect).
    x_cg_m : float or None
        Centre-of-gravity x coordinate [m], geometry axes (x aft). The centre
        of gravity, the moment reference and the rotation point are
        ``[x_cg_m, y_ref, z_ref]``, with ``y_ref`` and ``z_ref`` from the
        aircraft reference point.
    mass_kg : float
        Mass [kg].
    inertia_kg_m2 : dict
        Entries of the inertia tensor about the centre of gravity in geometry
        axes [kg m^2]: ``xx``, ``yy``, ``zz`` (required) and ``xy``, ``xz``,
        ``yz`` (the off-diagonal matrix entries, default 0).
    dofs : list of str or None
        Free degrees of freedom (subset of x, y, z, roll, pitch, yaw).
        Default: all six.
    t_end_s : float or None
        End time [s]. Give exactly one of *t_end_s* or *n_steps*.
    n_steps : int or None
        Number of time steps [-]. Give exactly one of *t_end_s* or *n_steps*.
    dt_s : float or None
        Time step [s]. Use the mean panel length for panel3d or the mean
        trailing-edge panel length for VLM. Divide by the speed [m/s].
    initial_state : dict or None
        Initial displacements (``x_m``, ``z_m``, ``pitch_deg``, ...) and rates
        (``x_dot_m_s``, ``pitch_dot_deg_s``, ...) of the free DOFs.
    motion : dict or None
        Prescribed waveforms of the frozen DOFs, as in ``ventorum_time_response``.
    controls : dict or None
        Control deflection waveforms [deg] keyed by control name.
    thrust : dict or None
        Constant thrust in body axes: ``force_N`` [N] and ``moment_Nm`` [N m]
        (3-vectors, default zero) and ``point_m`` [m] (3-vector in geometry
        axes, default the centre of gravity).
    gust : dict or None
        Named gust specification, as in ``ventorum_time_response``.
    gravity_m_s2 : float or None
        Gravitational acceleration [m/s^2]. Default 9.80665.
    store : {'loads', 'strengths'}
        ``"loads"`` (default) or ``"strengths"``.
    max_subiterations : int or None
        Maximum coupling sub-iterations per step, 1 to 100. Default 20. The
        work estimate uses this value.
    coupling_tol : float or None
        Relative state tolerance of the coupling sub-iterations [-], 1e-14
        to 1e-3. Default 1e-10.
    initial_wake : {'impulsive', 'steady'}
        Start type of the wake: ``"impulsive"`` (default) or ``"steady"``.
    initial_wake_length_m : float or None
        Length ``L0`` [m] of the steady initial wake (allowed only with
        ``initial_wake="steady"``). VLM uses ``max(20 * c_ref, 5 * b_ref)``.
        The panel method uses the length of the steady sheet.
    settings : dict or None
        Solver settings. Use ``"vlm"``, ``"auto"`` or ``"panel3d"``.
        For panels, set ``panel_kutta`` to ``"morino"`` (default) or
        ``"pressure"``. Check ``trust_notes`` for pressure Kutta convergence.
    detail_level : {'summary', 'standard', 'full'}
        Verbosity of the payload.
    resolution : float, optional
        Scale the panel chord count and its inverse time step. Default 1.
    polars : dict, optional
        VLM section polar with alpha_deg [deg], Cl, Cd and optional Cm and Cl_circulation [-].
    dynamic_stall : dict, optional
        Goman-Khrabrov (default) or Sheng-Galbraith-Coton model with polars.
        Give stall angles in deg, reduced rate in rad per semichord time
        and time constants in units of c/(2 V) [-].
    profile_drag : bool, optional
        Include section profile drag and its moment in the march and the
        steady imbalance. Default False.

    Returns
    -------
    dict
        JSON-safe payload built from :meth:`ventorum.FreeFlightResult.to_dict`.
    """
    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    c = parse_condition(flight_condition)
    sett = parse_march_settings(settings)
    dl = parse_detail_level(detail_level)
    store_val = string(store, "store", ("loads", "strengths"))
    base_rp = ac.moment_reference()
    x_cg = number(x_cg_m, "x_cg_m") if x_cg_m is not None else float(base_rp[0])
    ac.ref_point = np.array([x_cg, float(base_rp[1]), float(base_rp[2])])
    ac.compute_reference_values()

    if mass_kg is None:
        raise InputError("'mass_kg' is required.")
    mass_val = number(mass_kg, "mass_kg", exclusive_min=0.0)
    if inertia_kg_m2 is None:
        raise InputError("'inertia_kg_m2' is required (entries xx, yy, zz and optional xy, xz, yz).")
    inertia_val = _parse_inertia_tensor(inertia_kg_m2)
    gravity_val = 9.80665 if gravity_m_s2 is None else number(gravity_m_s2, "gravity_m_s2", minimum=0.0)
    max_sub_val = (
        _FREE_FLIGHT_MAX_SUBITERATIONS
        if max_subiterations is None
        else integer(max_subiterations, "max_subiterations", minimum=1, maximum=100)
    )
    tol_val = 1.0e-10 if coupling_tol is None else number(coupling_tol, "coupling_tol", minimum=1.0e-14, maximum=1.0e-3)

    if (t_end_s is None) == (n_steps is None):
        raise InputError("Give exactly one of 't_end_s' or 'n_steps'.")
    t_end_val = None if t_end_s is None else number(t_end_s, "t_end_s", exclusive_min=0.0)
    n_steps_val = None if n_steps is None else integer(n_steps, "n_steps", minimum=1)
    dt_val = None if dt_s is None else number(dt_s, "dt_s", exclusive_min=0.0)

    case_kwargs = _parse_free_flight_case(
        ac,
        dofs=dofs,
        initial_state=initial_state,
        motion=motion,
        controls=controls,
        thrust=thrust,
        gust=gust,
        profile_drag=profile_drag,
        initial_wake=initial_wake,
        initial_wake_length_m=initial_wake_length_m,
    )

    fc = make_flight_condition(c)
    viscous = parse_march_polars(polars, dynamic_stall)
    sett, case_sett, fit = _march_plan(
        ac, fc, sett, settings, [case_kwargs],
        viscous=viscous,
        n_steps=n_steps_val, t_end_s=t_end_val, dt_s=dt_val,
        resolution=resolution, iterations=max_sub_val,
    )

    res = vt.free_flight(
        ac,
        fc,
        case_sett,
        resolution=resolution,
        **viscous,
        mass=mass_val,
        inertia=inertia_val,
        t_end=t_end_val,
        n_steps=n_steps_val,
        dt=dt_val,
        gravity=gravity_val,
        store=store_val,
        coupling_tol=tol_val,
        max_subiterations=max_sub_val,
        **case_kwargs,
    )
    return _format_free_flight_payload(res, ac, c, x_cg, sett, case_sett, fit, dl)


@_tool
def free_flight_batch(
    wing: Any = None,
    aircraft: Any = None,
    flight_condition: dict[str, Any] | None = None,
    x_cg_m: float | None = None,
    mass_kg: float | None = None,
    inertia_kg_m2: dict[str, Any] | None = None,
    t_end_s: float | None = None,
    n_steps: int | None = None,
    dt_s: float | None = None,
    cases: list[dict[str, Any]] | None = None,
    gravity_m_s2: float | None = None,
    store: str = "loads",
    max_subiterations: int | None = None,
    coupling_tol: float | None = None,
    n_jobs: int | str = "auto",
    settings: dict[str, Any] | None = None,
    detail_level: str = "standard",
    resolution: float = 1.0,
    polars: dict[str, Any] | None = None,
    dynamic_stall: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run many free-body flight cases of one aircraft and return per-case outputs in case order.

    Parameters
    ----------
    wing : dict or None
        One surface specification.
    aircraft : dict or None
        Multi-surface aircraft specification.
    flight_condition : dict or None
        Shared mean flight condition (``V_inf_m_s``, ``alpha_deg``, ``beta_deg``,
        ``rho_kg_m3`` or ``altitude_m``, optional ``h_m`` for ground effect).
    x_cg_m : float or None
        Shared centre-of-gravity x coordinate [m], geometry axes (x aft).
    mass_kg : float
        Shared aircraft mass [kg].
    inertia_kg_m2 : dict
        Shared inertia tensor entries about the CG [kg m^2]: ``xx``, ``yy``,
        ``zz`` (required) and optional ``xy``, ``xz``, ``yz``.
    t_end_s : float or None
        Shared end time [s]. Give exactly one of *t_end_s* or *n_steps*.
    n_steps : int or None
        Shared number of time steps [-]. Give exactly one of *t_end_s* or
        *n_steps*.
    dt_s : float or None
        Shared time step [s]. Use the mean panel length for panel3d or the mean
        trailing-edge panel length for VLM. Divide by the speed [m/s].
    cases : list of dict
        Non-empty list of per-case objects (``dofs``, ``initial_state``,
        ``motion``, ``controls``, ``thrust``, ``gust``, ``profile_drag``,
        ``initial_wake``, ``initial_wake_length_m``).
    gravity_m_s2 : float or None
        Shared gravitational acceleration [m/s^2]. Default 9.80665.
    store : {'loads', 'strengths'}
        Shared storage mode: ``"loads"`` (default) or ``"strengths"``.
    max_subiterations : int or None
        Shared maximum coupling sub-iterations per step, 1 to 100. Default 20.
    coupling_tol : float or None
        Shared relative state tolerance [-], 1e-14 to 1e-3. Default 1e-10.
    n_jobs : int or str
        Parallel worker threads on the CPU (``"auto"`` or 1 to 64). Ignored on
        the GPU, where cases run one after another.
    settings : dict or None
        Shared solver settings. Use ``"vlm"``, ``"auto"`` or ``"panel3d"``.
        For panels, set ``panel_kutta`` to ``"morino"`` (default) or
        ``"pressure"``. Check ``trust_notes`` for pressure Kutta convergence.
    detail_level : {'summary', 'standard', 'full'}
        Verbosity of each per-case payload.
    resolution : float, optional
        Scale the panel chord count and its inverse time step. Default 1.
    polars : dict, optional
        Shared VLM section polar with alpha_deg [deg], Cl, Cd and optional Cm and Cl_circulation [-].
    dynamic_stall : dict, optional
        Shared Goman-Khrabrov (default) or Sheng-Galbraith-Coton model with polars.
        Give stall angles in deg, reduced rate in rad per semichord time
        and time constants in units of c/(2 V) [-].

    Returns
    -------
    dict
        JSON-safe payload with ``"results"`` (list of single-tool outputs in
        case order), ``"n_cases"`` and ``"executive_summary"``.
    """
    ac = build_aircraft_from_spec(wing=wing, aircraft=aircraft)
    c = parse_condition(flight_condition)
    sett = parse_march_settings(settings)
    dl = parse_detail_level(detail_level)
    store_val = string(store, "store", ("loads", "strengths"))
    workers = "auto" if n_jobs is None else _jobs(n_jobs)
    base_rp = ac.moment_reference()
    x_cg = number(x_cg_m, "x_cg_m") if x_cg_m is not None else float(base_rp[0])
    ac.ref_point = np.array([x_cg, float(base_rp[1]), float(base_rp[2])])
    ac.compute_reference_values()

    if mass_kg is None:
        raise InputError("'mass_kg' is required.")
    mass_val = number(mass_kg, "mass_kg", exclusive_min=0.0)
    if inertia_kg_m2 is None:
        raise InputError("'inertia_kg_m2' is required (entries xx, yy, zz and optional xy, xz, yz).")
    inertia_val = _parse_inertia_tensor(inertia_kg_m2)
    gravity_val = 9.80665 if gravity_m_s2 is None else number(gravity_m_s2, "gravity_m_s2", minimum=0.0)
    max_sub_val = (
        _FREE_FLIGHT_MAX_SUBITERATIONS
        if max_subiterations is None
        else integer(max_subiterations, "max_subiterations", minimum=1, maximum=100)
    )
    tol_val = 1.0e-10 if coupling_tol is None else number(coupling_tol, "coupling_tol", minimum=1.0e-14, maximum=1.0e-3)

    if (t_end_s is None) == (n_steps is None):
        raise InputError("Give exactly one of 't_end_s' or 'n_steps'.")
    t_end_val = None if t_end_s is None else number(t_end_s, "t_end_s", exclusive_min=0.0)
    n_steps_val = None if n_steps is None else integer(n_steps, "n_steps", minimum=1)
    dt_val = None if dt_s is None else number(dt_s, "dt_s", exclusive_min=0.0)

    if not isinstance(cases, (list, tuple)) or len(cases) == 0:
        raise InputError("'cases' must be a non-empty array of case objects.")

    parsed_cases: list[dict[str, Any]] = []
    for idx, raw_case in enumerate(cases):
        where = f"cases[{idx}]"
        d = check_keys(raw_case, _FREE_FLIGHT_AGENT_CASE_KEYS, where)
        try:
            case_kwargs = _parse_free_flight_case(
                ac,
                dofs=d.get("dofs"),
                initial_state=d.get("initial_state"),
                motion=d.get("motion"),
                controls=d.get("controls"),
                thrust=d.get("thrust"),
                gust=d.get("gust"),
                profile_drag=d.get("profile_drag", False),
                initial_wake=d.get("initial_wake", "impulsive"),
                initial_wake_length_m=d.get("initial_wake_length_m"),
            )
        except Exception as exc:
            msg = str(exc)
            if not msg.startswith(f"{where}:"):
                raise type(exc)(f"{where}: {msg}") from exc
            raise
        parsed_cases.append(case_kwargs)

    fc = make_flight_condition(c)
    viscous = parse_march_polars(polars, dynamic_stall)
    sett, case_sett, fit = _march_plan(
        ac, fc, sett, settings, parsed_cases,
        viscous=viscous,
        n_steps=n_steps_val, t_end_s=t_end_val, dt_s=dt_val,
        resolution=resolution, iterations=max_sub_val,
    )

    results = vt.free_flight_batch(
        ac,
        fc,
        case_sett,
        resolution=resolution,
        **viscous,
        cases=parsed_cases,
        mass=mass_val,
        inertia=inertia_val,
        t_end=t_end_val,
        n_steps=n_steps_val,
        dt=dt_val,
        gravity=gravity_val,
        store=store_val,
        coupling_tol=tol_val,
        max_subiterations=max_sub_val,
        n_jobs=workers,
    )
    case_payloads = [
        _format_free_flight_payload(res, ac, c, x_cg, sett, case_sett, fit, dl)
        for res in results
    ]

    first = results[0]
    where = "free air" if c["h_m"] is None else f"h={c['h_m']:g} m (h/c={c['h_m'] / first.c_ref:.3f})"
    n_contact = sum(1 for r in results if r.ground_contact)
    contact_txt = f" Ground contact in {n_contact} case(s)." if n_contact else ""
    summary = (
        f"[Ventorum RESULT] Free-flight batch of {len(results)} case(s) for {ac.name} at "
        f"alpha={c['alpha_deg']:g} deg, V={c['V_inf_m_s']:g} m/s, {where} "
        f"(dt={first.dt:.4g} s).{contact_txt} {device_summary_text(first.device, first.precision)}"
    )
    return {
        "status": "success",
        "executive_summary": summary,
        "n_cases": len(case_payloads),
        "results": case_payloads,
        "condition_used": condition_payload(c),
        "settings_used": case_payloads[0]["settings_used"],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Machine capabilities and tuning
# ═══════════════════════════════════════════════════════════════════════════════

def _profile_status(hw_fingerprint: str) -> tuple[dict[str, Any], str]:
    """Return the profile status of this process and advice on the profile file.

    The status is ``"disabled"`` (autotuning switched off), ``"none"`` (no
    active profile), ``"old schema"``, ``"other machine"`` or ``"valid"`` (with
    the Ventorum version, creation date and quick flag). Use *hw_fingerprint*
    only to explain why the process rejected a file.
    """
    from ventorum.hardware import profile as _prof

    if _prof.autotune_disabled():
        return ({"status": "disabled"},
                "Autotuning is disabled by VENTORUM_DISABLE_AUTOTUNE, so no tuning profile is used.")
    data = _prof.active_profile()
    newer = _prof._profile_file_newer()
    if data is not None:
        status = {"status": "valid", "created_utc": data.get("created_utc"),
                  "ventorum_version": data.get("ventorum_version"), "quick": bool(data.get("quick", False))}
        advice = "Run ventorum_tune_machine again after a hardware change."
    else:
        status = {"status": "none"}
        advice = "Run ventorum_tune_machine to measure this machine."
        if not newer and (stored := _prof.read_profile()) is not None:
            if stored.get("schema") not in _prof.ACCEPTED_SCHEMAS:
                status["status"] = "old schema"
            elif stored.get("fingerprint") != hw_fingerprint:
                status["status"] = "other machine"
    if newer:
        advice = "The profile file is newer than the state in this process. Restart the server to read it."
    return status, advice


@_tool
def machine_capabilities() -> dict[str, Any]:
    """Hardware capabilities, kernel backends and tuning profile status.

    Takes no input. The hardware data never contains a machine identifier
    or a fingerprint hash. The profile status is ``"none"``,
    ``"valid"``, ``"other machine"``, ``"old schema"`` or ``"disabled"``.
    The profile status describes the loaded state. The advice identifies a
    newer file. The hardware scan can find a GPU that the pipelines cannot
    use. See ``gpu_pipeline.available`` and ``gpu_pipeline.reason``. The key
    ``gpu_pipeline.kernels_reason`` is there only when the selected GPU
    kernels cannot run: GPU solves are then refused.

    Returns
    -------
    dict
        Payload with ``"status"``, ``"executive_summary"``, ``"hardware"``,
        ``"kernel_backends"``, ``"cython_threads"``, ``"torch_device"``,
        ``"gpu"``, ``"gpu_pipeline"``, ``"profile"`` and ``"advice"``.
    """
    from ventorum.hardware import detector as _det
    from ventorum.hardware import tuner as _tuner

    hw = _det.scan_hardware()
    backends = _tuner._available_backends()
    cython_threads = _tuner._cython_threads()
    torch_device = _tuner._torch_device()
    gpu = {
        "available": bool(hw.gpu_available),
        "name": hw.gpu_name,
        "count": int(hw.gpu_count),
        "vram_gb": hw.gpu_vram_gb,
        "cuda_version": hw.cuda_version,
        "compute_capability": (list(hw.cuda_compute_capability)
                               if hw.cuda_compute_capability else None),
    }
    from ventorum import gpu as _gpu

    gpu_pipeline = _gpu.info()
    profile, advice = _profile_status(hw.fingerprint)
    gpu_txt = hw.gpu_name if hw.gpu_available else "no GPU"
    pipeline_txt = "available"
    if gpu_pipeline.get("kernels_reason"):
        pipeline_txt = f"refuses GPU solves with the selected kernels. {gpu_pipeline['kernels_reason']}"
    if not gpu_pipeline["available"]:
        pipeline_txt = f"unavailable. {gpu_pipeline['reason']}"
        if hw.gpu_available:
            gpu_txt = f"{gpu_txt} (not usable by PyTorch for these pipelines)"
    summary = (
        f"[Ventorum RESULT] Machine: {hw.system} {hw.machine}, {hw.logical_cores} threads "
        f"({hw.physical_cores} cores), {hw.total_ram_gb:g} GB RAM, GPU: {gpu_txt}. "
        f"Kernel backends: {', '.join(backends)}. Cython threads: {cython_threads}. "
        f"Torch device: {torch_device}. GPU pipeline: {pipeline_txt.rstrip('.')}. Device {gpu_pipeline['device']}, "
        f"precision {gpu_pipeline['precision']}. Profile: {profile['status']}. {advice}"
    )
    return {
        "status": "success",
        "executive_summary": summary,
        "hardware": hw.public_dict(),
        "kernel_backends": backends,
        "cython_threads": cython_threads,
        "torch_device": torch_device,
        "gpu": gpu,
        "gpu_pipeline": gpu_pipeline,
        "profile": profile,
        "advice": advice,
    }


@_tool
def tune_machine(quick: bool = True, save: bool = True, max_threads: int | None = None,
                 no_gpu: bool = False) -> dict[str, Any]:
    """Measure this machine and return (and by default save) its tuning profile.

    A second call while one runs is refused with ``"invalid_input"``. The
    tuner sets the device, the precision and the machine profile for the
    whole process while it measures. So a call while other tool calls run
    in this process is refused with ``"invalid_input"``, and other tool
    calls are refused while the tuning run is in progress. The tool is
    outside the work budget. Tuning blocks the agent server. A full run
    takes many minutes (more than ten on the reference machine). A quick
    run is shorter. Unset ``VENTORUM_DISABLE_AUTOTUNE`` before tuning.
    Tuning changes the speed. With float32, the GPU results agree with the
    float64 results of the CPU within the parity tolerance of the GPU tests,
    2e-5 relative.

    Parameters
    ----------
    quick : bool
        Skip the large cases. Default True.
    save : bool
        Write the profile to the user configuration folder. Default True.
    max_threads : int or None
        Limit tuning to this many CPU threads [-]. None (default) uses the
        CPU budget of the process. The limit applies only to the tuning run.
    no_gpu : bool
        Run only CPU workloads. The GPU name stays in the machine
        fingerprint. Default False.

    Returns
    -------
    dict
        Payload with ``"status"``, ``"executive_summary"``, the kernel
        choices per size class (``"kernels"``), the thread and batch settings
        (``"single"``, ``"batch"``) and the tuning time
        (``"tuning_seconds"``). When saved, ``"profile_path"`` gives only
        the file name. When the system refuses the file, the summary says so.
    """
    q = boolean(quick, "quick")
    s = boolean(save, "save")
    cap = None if max_threads is None else integer(max_threads, "max_threads", minimum=1)
    cpu_only = boolean(no_gpu, "no_gpu")
    if not _TUNE_LOCK.acquire(blocking=False):
        raise InputError("a tuning run is in progress")
    try:
        with _GATE_LOCK:
            busy = _GATE_STATE["calls"]
            if busy == 0:
                _GATE_STATE["tuning"] = True
        if busy:
            raise InputError(
                f"{busy} other tool call(s) run in this process. The tuner sets the device and the "
                "machine profile for the whole process, so it does not run at the same time as a solve. "
                "Call again when the other calls are done.")
        try:
            from ventorum.hardware.tuner import tune_machine as run_tuner

            profile = run_tuner(quick=q, save=s, verbose=False, max_threads=cap, no_gpu=cpu_only)
        finally:
            with _GATE_LOCK:
                _GATE_STATE["tuning"] = False
    finally:
        _TUNE_LOCK.release()
    settings = profile.get("settings", {})
    kernels = settings.get("kernels", {})
    seconds = profile.get("tuning_seconds")
    saved = s and profile.get("saved", True)
    refused = "" if saved or not s else " The system refused the profile file, so later solves do not use these settings."
    out: dict[str, Any] = {
        "status": "success",
        "executive_summary": (
            f"[Ventorum RESULT] Tuned this machine in {fmt(seconds, '.1f')} s "
            f"(quick={q}, saved={saved}): kernel backends per size class for "
            f"{', '.join(sorted(kernels))}. Tuning changes the speed. With float32, the GPU results agree with "
            f"the float64 results of the CPU within the parity tolerance of the GPU tests, 2e-5 relative.{refused}"
        ),
        "kernels": kernels,
        "single": settings.get("single", {}),
        "batch": settings.get("batch", {}),
        "tuning_seconds": seconds,
        "quick": bool(profile.get("quick", q)),
        "limits": profile.get("measurements", {}).get("limits", {"threads": cap, "no_gpu": cpu_only}),
    }
    if saved:
        from ventorum.hardware.profile import profile_path

        out["profile_path"] = profile_path().name
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Airfoil geometry and polar tools
# ═══════════════════════════════════════════════════════════════════════════════

#: Default iterations per Newton solve for Ventorum-2D and per angle for XFOIL [-].
AIRFOIL_DEFAULT_MAX_ITER = {"ventorum2d": 50, "xfoil": 100}
_AIRFOIL_WAKE_PANELS = 30

#: Convergence tolerance of the Ventorum-2D solves of the polar tool [-]
#: (fixed: not a tool input).
AIRFOIL_V2D_TOL = 1e-4
#: Convergence tolerance [-] of these solves at a closed sharp trailing edge when the
#: two-solution check is on. The check runs only when the tolerance is well below its
#: comparison limit (see :func:`ventorum.panel2d.viscous.two_solution_check_allowed`).
AIRFOIL_V2D_CHECK_TOL = 1e-6


def _prop_number(value: Any, name: str, props: dict[str, dict[str, Any]]) -> float:
    """Return *value* as a number inside the bounds of its schema entry."""
    prop = props[name]
    return number(value, name, minimum=prop.get("minimum"), maximum=prop.get("maximum"))


def _prop_integer(value: Any, name: str, props: dict[str, dict[str, Any]]) -> int:
    """Return *value* as an integer inside the bounds of its schema entry."""
    prop = props[name]
    return integer(value, name, minimum=prop.get("minimum"), maximum=prop.get("maximum"))


def _panel_count(value: Any, props: dict[str, dict[str, Any]]) -> int:
    """Return the panel count, refused above the panel limit of the schema."""
    limit = int(props["n_panels"]["maximum"])
    n = integer(value, "n_panels", minimum=props["n_panels"].get("minimum"))
    if n > limit:
        raise InputError(f"Panel count {n} is above the limit of {limit} panels.")
    return n


def _parse_section(section: Any) -> Any:
    """Parse an airfoil section from a NACA designation or coordinate text.

    Parameters
    ----------
    section : str, AirfoilShape or array
        NACA designation (for example "NACA 2412"), coordinate text in Selig
        or Lednicer format, a shape, or (in a Python call) an array of shape
        (N, 2) [chord units]. The text is parsed here; it never reaches
        XFOIL or the file system.

    Returns
    -------
    AirfoilShape
        The parsed shape.
    """
    from ventorum.airfoil.geometry import AirfoilShape
    from ventorum.airfoil.io import parse_airfoil

    if isinstance(section, AirfoilShape):
        shape = section
    elif isinstance(section, str):
        text = section.strip()
        if not text:
            raise InputError("Airfoil section string is empty.")
        if len(text) > MAX_AIRFOIL_TEXT_CHARS:
            raise InputError(
                f"The section text has {len(text)} characters; the limit is {MAX_AIRFOIL_TEXT_CHARS}."
            )
        shape = None
        if "\n" not in text:
            try:
                shape = AirfoilShape.naca(text)
            except Exception:  # noqa: BLE001 - try the coordinate text next
                shape = None
        if shape is None:
            try:
                shape = parse_airfoil(text)
            except Exception as exc:  # noqa: BLE001 - reported as invalid input
                raise InputError(
                    f"Could not parse airfoil section: {str(exc).rstrip('.')}. Give a NACA designation or "
                    "coordinate text in Selig or Lednicer format."
                ) from exc
    elif isinstance(section, (list, tuple, np.ndarray)):
        arr = np.asarray(section, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise InputError(f"Airfoil coordinates must have shape (N, 2); got {arr.shape}.")
        shape = AirfoilShape(name="airfoil", coords=arr)
    else:
        raise InputError(
            "section must be a NACA designation or coordinate text in Selig or Lednicer "
            f"format; got {type(section).__name__}."
        )
    if int(shape.n_points) > MAX_AIRFOIL_INPUT_POINTS:
        raise InputError(
            f"The section has {int(shape.n_points)} points; the limit is {MAX_AIRFOIL_INPUT_POINTS}."
        )
    return shape


def _parse_flap_spec(flap: Any) -> tuple[float, float, float] | None:
    """Parse the plain-flap object into ``(x_hinge, y_hinge, deflection_deg)``.

    The keys are checked against the flap schema (unknown keys and null
    values are refused) and every value against its bounds. ``y_hinge`` is
    a fraction of the local thickness [-] (default 0.5).
    """
    if flap is None:
        return None
    d = check_keys(flap, AIRFOIL_FLAP_PROPS, "flap")
    missing = [k for k in ("x_hinge", "deflection_deg") if k not in d]
    if missing:
        raise InputError(f"flap: missing required key(s): {', '.join(missing)}.")
    x_hinge = _prop_number(d["x_hinge"], "x_hinge", AIRFOIL_FLAP_PROPS)
    y_hinge = _prop_number(d.get("y_hinge", 0.5), "y_hinge", AIRFOIL_FLAP_PROPS)
    deflection = _prop_number(d["deflection_deg"], "deflection_deg", AIRFOIL_FLAP_PROPS)
    return (x_hinge, y_hinge, deflection)


def _flap_payload(flap: tuple[float, float, float] | None) -> dict[str, float] | None:
    """Return the flap tuple as the object of the tool schema."""
    if flap is None:
        return None
    return {"x_hinge": flap[0], "y_hinge": flap[1], "deflection_deg": flap[2]}


def _parse_moment_ref(value: Any, props: dict[str, dict[str, Any]]) -> tuple[float, float] | None:
    """Return the moment reference point [chord units] inside the bounds of its schema entry, or None."""
    if value is None:
        return None
    prop = props["moment_ref"]
    items = prop["items"]
    pt = number_list(value, "moment_ref", min_len=prop["minItems"], max_len=prop["maxItems"],
                     minimum=items["minimum"], maximum=items["maximum"])
    return (pt[0], pt[1])


def _reference_payload(shape: Any, chord_ref: float | None = None,
                       moment_ref: tuple[float, float] | None = None) -> tuple[float, tuple[float, float], dict]:
    """Return the reference chord, the moment point [chord units] and their payload for a shape.

    Explicit values win; the defaults come from the reference geometry of
    the shape (with a flap, the section before the deflection).
    """
    from ventorum.panel2d.solver import resolve_reference

    chord, point, _ = resolve_reference(shape, chord_ref, moment_ref)
    return chord, point, {"chord_ref": rnd(chord, 7), "moment_ref": [rnd(v, 7) + 0.0 for v in point]}


@_tool
def airfoil_geometry(
    section: Any = None,
    n_panels: int | None = None,
    flap: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Report normalized geometry, thickness, camber, trailing-edge gap and defects of an airfoil section.

    Parameters
    ----------
    section : str
        NACA designation (for example 'NACA 2412') or coordinate text in
        Selig or Lednicer format.
    n_panels : int, optional
        Panel count [-] for repaneling. Default None (keep the points).
    flap : dict, optional
        Plain flap: ``x_hinge`` [-] (fraction of the chord),
        ``deflection_deg`` [deg] (positive down) and optional ``y_hinge``
        [-] (fraction of the local thickness, default 0.5).

    Returns
    -------
    dict
        JSON-safe dictionary with the normalized coordinates (unit chord,
        Selig order), the thickness and camber with their positions, the
        trailing-edge gap [chord], the default reference chord [chord] and
        moment reference point [chord] of a polar of this section (with a
        flap, of the section before the deflection) and the check problems.
    """
    if section is None:
        raise InputError("missing required argument 'section'.")
    pan_val = None if n_panels is None else _panel_count(n_panels, AIRFOIL_GEOMETRY_PROPS)
    flap_tup = _parse_flap_spec(flap)
    shape = _parse_section(section)

    out_shape = shape.normalized()
    if pan_val is not None:
        out_shape = out_shape.repanel(n_panels=pan_val)
    if flap_tup is not None:
        out_shape = out_shape.with_flap(
            x_hinge=flap_tup[0],
            deflection=flap_tup[2],
            y_hinge=flap_tup[1],
        )

    t_max, x_t_max = out_shape.max_thickness()
    c_max, x_c_max = out_shape.max_camber()
    _, _, ref_out = _reference_payload(out_shape)
    return {
        "status": "success",
        "name": str(out_shape.name),
        "coordinates": [[rnd(x, 7), rnd(y, 7)] for x, y in out_shape.coords],
        "n_points": int(out_shape.n_points),
        "max_thickness": rnd(t_max, 6),
        "max_thickness_x": rnd(x_t_max, 6),
        "max_camber": rnd(c_max, 6),
        "max_camber_x": rnd(x_c_max, 6),
        "trailing_edge_gap": rnd(out_shape.te_gap, 7),
        "flap": _flap_payload(flap_tup),
        **ref_out,
        "problems": out_shape.problems(),
    }


def _polar_angles(
    alphas_deg: Any,
    alpha_start_deg: Any,
    alpha_end_deg: Any,
    alpha_step_deg: Any,
) -> list[float]:
    """Return the requested angles [deg] from the list or the range keys."""
    props = AIRFOIL_POLAR_PROPS
    has_range = any(v is not None for v in (alpha_start_deg, alpha_end_deg, alpha_step_deg))
    if alphas_deg is not None:
        if has_range:
            raise InputError("Give alphas_deg or the range keys (alpha_start_deg, alpha_end_deg, "
                             "alpha_step_deg), not both.")
        items = props["alphas_deg"]["items"]
        if isinstance(alphas_deg, (list, tuple, np.ndarray)) and len(alphas_deg) > MAX_AIRFOIL_SOLVES:
            raise InputError(
                f"The request has {len(alphas_deg)} solves, above the budget of {MAX_AIRFOIL_SOLVES} "
                "solves per call. Split the angles into calls of at most "
                f"{MAX_AIRFOIL_SOLVES} angles."
            )
        return number_list(alphas_deg, "alphas_deg", min_len=1, max_len=MAX_AIRFOIL_SOLVES,
                           minimum=items["minimum"], maximum=items["maximum"])
    if not (alpha_start_deg is not None and alpha_end_deg is not None and alpha_step_deg is not None):
        raise InputError("Give alphas_deg, or all three of alpha_start_deg, alpha_end_deg and "
                         "alpha_step_deg.")
    a0 = _prop_number(alpha_start_deg, "alpha_start_deg", props)
    a1 = _prop_number(alpha_end_deg, "alpha_end_deg", props)
    da = _prop_number(alpha_step_deg, "alpha_step_deg", props)
    if a1 < a0:
        raise InputError(f"alpha_end_deg ({a1}) must be >= alpha_start_deg ({a0}).")
    n_a = int(np.floor((a1 - a0) / da + 1e-9)) + 1
    if n_a > MAX_AIRFOIL_SOLVES:
        raise InputError(
            f"The request has {n_a} solves, above the budget of {MAX_AIRFOIL_SOLVES} solves per call. "
            f"Split the range into calls of at most {MAX_AIRFOIL_SOLVES} angles or use a larger "
            "alpha_step_deg."
        )
    return [round(a0 + k * da, 10) for k in range(n_a)]


def _check_airfoil_work(
    n_solves: int, max_iter: int, n_panels: int, *, source: str = "ventorum2d", steps: int = 0,
    sharp: bool = False, passes: int = 1,
) -> None:
    """Check the work at the requested angles, then include the longest continuation path.

    ``sharp`` (a closed sharp trailing edge with the two-solution check on)
    adds the work allowance of the check and of the opened-edge solve,
    which run at every converged angle of such an edge. Together they run
    with a total work limit of
    :func:`ventorum.panel2d.viscous.two_solution_work_limit`
    (two times the work budget plus the warm-path allowance). A
    false-branch restart replaces a flagged row and runs the check again
    with a new limit, so the estimate reserves two such limits per angle.
    The reserved allowance is an upper bound for their work.

    ``passes`` is the number of passes over the angles: 2 with the
    hysteresis option, else 1. The descending pass solves each angle once
    more, with the same budgets of the angle and of its continuation path.
    The restart and the check run in the first pass only.
    """
    if source == "xfoil":
        per_angle = max_iter * n_panels**2
        limit = MAX_CALL_WORK
        method = "angles x max_iter x n_panels^2"
    else:
        from ventorum.panel2d import vii, viscous

        # Each warm path can visit both halves at every subdivision.
        warm = ((1 << (viscous.SUBSTEP_DEPTH + 1)) - 1) * max_iter
        one_pass = viscous.WORK_BUDGET
        if steps:
            # Each of the two wake weights can require a cold start (three
            # initial states) and a separate budget for each path step.
            cold = min(3 * max_iter, viscous.COLD_START_BUDGET)
            one_pass += 2 * (cold + steps * min(warm, viscous.STEP_BUDGET))
        # The false-branch restart has its own angle budget.
        iterations = passes * one_pass + min(warm, viscous.WORK_BUDGET)
        if sharp:
            # The two-solution check and the minimally opened section that it
            # solves after a flag run with a total work limit of
            # two_solution_work_limit; the check long-path cap is inside that
            # limit. A false-branch restart replaces a flagged row and checks
            # the replacement row again with a new limit. The worst case is a
            # flag and a restart at every angle, so reserve two limits.
            iterations += 2 * viscous.two_solution_work_limit(
                max_iter, viscous.StopRules(work_budget=viscous.WORK_BUDGET))
        # Three unknowns at every section node and every wake node.
        size = 3 * (n_panels + 1 + _AIRFOIL_WAKE_PANELS + 1)
        per_angle = iterations * (1 + vii.LM_TRIALS) * _lu_work(size)
        limit = MAX_AIRFOIL_CALL_WORK
        stage = "including continuation" if steps else "before continuation"
        method = f"{n_solves} angles, {iterations} Newton iterations each {stage}, dense LU of size {size}"
    estimate = math.ceil(n_solves * per_angle)
    if estimate > limit:
        per_call = int(limit // per_angle)
        split = f"Split the request into calls of at most {per_call} angles. " if per_call else ""
        if per_call and source == "ventorum2d" and not steps:
            split += "Continuation can lower this limit. "
        raise InputError(
            f"The estimated work is {estimate} units ({method}), above the budget {int(limit)} units. "
            f"{split}Use fewer panels (n_panels) or a smaller max_iter."
        )


def _airfoil_path_steps(shape, alphas, chord_ref, moment_ref, height) -> int:
    """Return the largest step count from the inviscid zero-lift angle.

    Parameters
    ----------
    shape : AirfoilShape
        Section after repaneling and flap deflection.
    alphas : list of float
        Requested angles [deg].
    chord_ref : float
        Reference chord in section chords [-].
    moment_ref : tuple of float
        Moment reference point in section chords [-].
    height : float or None
        Ground height in section chords [-]. None gives free air.

    Returns
    -------
    int
        Steps in the longest continuation path [-].
    """
    from ventorum.panel2d import viscous

    body, chord, moment, pivot = viscous.resolve_body(shape, chord_ref, moment_ref)
    options = dict(chord_ref=chord, moment_ref=moment, pivot=pivot, height=height)
    # The solver skips the path if a probe angle puts the body in the ground.
    if any(viscous.ground_contact(body, a, options) for a in viscous.ZERO_LIFT_PROBE_ANGLES):
        return 0
    a0 = viscous.zero_lift_angle(body, options)
    return max(viscous._continuation_steps(a, a0) for a in alphas)


def _match_angles(requested: list[float], solved_deg: np.ndarray) -> list[int | None]:
    """Return the index of each requested angle [deg] in *solved_deg*, or None.

    Each requested angle takes the closest solved angle within 1e-4 deg. A
    solved row serves one distinct requested angle only: when two requested angles
    match the same row, the angle that is not the closest gets None (no
    result), so it never shows the result of another angle. Repeated requests
    of the same angle share its row.
    """
    solved = np.asarray(solved_deg, dtype=float)
    best: list[int | None] = []
    dist: list[float] = []
    for a in requested:
        d = np.abs(solved - float(a))
        hits = np.flatnonzero(np.isclose(solved, a, atol=1e-4, rtol=0.0))
        if hits.size == 0:
            best.append(None)
            dist.append(math.inf)
            continue
        k = int(hits[np.argmin(d[hits])])
        best.append(k)
        dist.append(float(d[k]))
    out: list[int | None] = list(best)
    for k in {b for b in best if b is not None}:
        users = [j for j, b in enumerate(best) if b == k]
        if len(users) > 1:
            keep = min(users, key=lambda j: dist[j])
            for j in users:
                if requested[j] != requested[keep]:
                    out[j] = None
    return out


def _polar_solver_notes(result, angles, converged) -> list[str]:
    """Read the notes of this call from its result rows. Angles are in deg."""
    reasons = getattr(result, "reason", [])
    notes = []
    for angle, ok, reason in zip(angles, converged, np.atleast_1d(reasons)):
        label = f"solve_viscous: alpha = {angle:g} deg"
        if not ok:
            notes.append(f"{label} did not converge: {reason}")
        else:
            # A validity note can contain several clauses. Keep the full
            # note, including the instruction about use of the loads.
            for part in reason.split("; "):
                if part.startswith(("near-wake sawtooth:", "transition rule:", "two converged solutions",
                                    "not checked for a second converged solution",
                                    "not fully checked for a second converged solution", "hysteresis:",
                                    "Forced transition at ", "chord Re = ")):
                    text = reason[reason.index(part):].rstrip(".")
                    notes.append(f"{label}: {text}.")
                    break
    return list(dict.fromkeys(notes))


def _higher_lift_solution(details, index: int) -> dict[str, Any] | None:
    """Return the second solution of a flagged angle when it has the higher lift, else None.

    *details* is the ``details`` of the polar result and *index* the angle.
    The magnitude of ``Cl`` decides, so the rule also works at negative lift.
    The choice is an engineering rule, not a proof:
    neither the residual nor the wake checks select one of the two solutions
    at a closed sharp trailing edge.
    """
    row = details[index] if isinstance(details, (list, tuple)) and index < len(details) else details
    pair = row.get("two_solutions") if isinstance(row, dict) else None
    if not pair:
        return None
    others = [s for s in (pair.get("other"), *pair.get("others", ())) if s and np.isfinite(s["Cl"])]
    best = max([pair["primary"], *others], key=lambda s: abs(float(s["Cl"])))
    return None if best is pair["primary"] else best


@_tool
def airfoil_polar(
    section: Any = None,
    Re: float | None = None,
    alphas_deg: list[float] | None = None,
    alpha_start_deg: float | None = None,
    alpha_end_deg: float | None = None,
    alpha_step_deg: float | None = None,
    flap: dict[str, Any] | None = None,
    h_c: float | None = None,
    source: str = "ventorum2d",
    n_panels: int = 160,
    ncrit: float = 9.0,
    xtr_top: float = 1.0,
    xtr_bottom: float = 1.0,
    max_iter: int | None = None,
    chord_ref: float | None = None,
    moment_ref: list[float] | None = None,
    base_drag: bool = False,
    check_two_solutions: bool = True,
    hysteresis: bool = False,
) -> dict[str, Any]:
    """Lift, drag and pitching moment polar of an airfoil section.

    Parameters
    ----------
    section : str
        NACA designation or coordinate text in Selig or Lednicer format.
    Re : float
        Reynolds number [-].
    alphas_deg : list of float, optional
        Angles of attack [deg]. Give this list or the three range keys.
    alpha_start_deg, alpha_end_deg, alpha_step_deg : float, optional
        Angle range [deg].
    flap : dict, optional
        Plain flap: ``x_hinge`` [-], ``deflection_deg`` [deg], optional
        ``y_hinge`` [-] (fraction of the local thickness).
    h_c : float, optional
        Height of the quarter chord above the ground in chords [-]. Omit
        for free air. Only with ``source="ventorum2d"``.
    source : {"ventorum2d", "xfoil"}
        Polar solver. Default "ventorum2d". "xfoil" runs the XFOIL of the
        server (``VENTORUM_XFOIL`` or ``xfoil`` on the PATH); the caller
        cannot choose the program.
    n_panels : int
        Panel count [-]. Default 160.
    ncrit : float
        Critical amplification exponent [-]. Default 9.
    xtr_top, xtr_bottom : float
        Forced transition positions as fractions of the section chord [-],
        independent of ``chord_ref``. Default 1 gives free transition.
    max_iter : int, optional
        Iterations per Newton solve [-] for Ventorum-2D (default 50).
        One angle can require several solves. For XFOIL this limits
        viscous iterations per angle (default 100).
    chord_ref : float, optional
        Reference chord of the coefficients and of the Reynolds number,
        in chords of the section [-]. Default: the chord of the section;
        with a flap, the chord before the deflection. Only with
        ``source="ventorum2d"``.
    moment_ref : list of float, optional
        Moment reference point [x, y] in chords [-], in the frame of the
        normalized section. Default: the quarter-chord point on the chord
        line (with a flap, of the section before the deflection). Only
        with ``source="ventorum2d"``.
    base_drag : bool, optional
        Add the base pressure loss of a blunt trailing edge to ``Cd`` [-].
        Transfer this force to ``moment_ref`` for ``Cm`` [-]. Default False.
        Only with ``source="ventorum2d"``.
    check_two_solutions : bool, optional
        Check each converged angle of a closed sharp trailing edge for a
        second converged solution. Default True. The check needs a small
        Newton tolerance: the tool then solves such a section at
        ``tol = 1e-6``. Every other section, and a closed sharp edge with
        the check off, keeps ``tol = 1e-4``. ``options.tol`` gives the
        value used. A second solution gives a note in ``warnings``, and the
        tool then gives the values of the solution with the higher lift
        (magnitude of ``Cl``); with ``hysteresis`` it keeps the first pass. False
        saves the work of the check, and ``warnings`` then says that the
        angle was not checked. The loads with and without the check can
        differ in the last digit, or follow different solutions of a
        flagged pair. Only with ``source="ventorum2d"``.
    hysteresis : bool, optional
        Run the descending hysteresis pass and report the down branch in each
        result. Default False. Only with ``source="ventorum2d"``.

    Returns
    -------
    dict
        JSON-safe payload with ``alpha_deg``, ``Cl``, ``Cd``, ``Cm``,
        ``transition_positions``, ``converged``, ``source``, ``chord_ref``
        and ``moment_ref`` (the values used; null for XFOIL),
        ``options`` and ``warnings``.
        With ``hysteresis=True`` it also gives ``hysteresis``: one entry per
        angle with ``other_Cl``, ``other_Cd``, ``other_Cm``, ``differ``,
        ``differing_deg`` and ``start`` (or null for an angle without an
        entry). Ventorum-2D reports ``options.base_drag`` and uses one
        section chord for the wake. The transition positions are fractions
        of the section chord before flap deflection.
    """
    from ventorum.aero.polar_cache import PolarCache
    from ventorum.aero.polar_source import XfoilPolarSource
    from ventorum.panel2d.solver import panel_layout
    from ventorum.panel2d.viscous import _UnitChordTransition, solve_viscous
    from ventorum.utils.parallel import blas_single_thread

    props = AIRFOIL_POLAR_PROPS
    if section is None:
        raise InputError("missing required argument 'section'.")
    if Re is None:
        raise InputError("missing required argument 'Re'.")
    re_val = _prop_number(Re, "Re", props)
    src_name = string(source, "source", choices=props["source"]["enum"])
    alphas = _polar_angles(alphas_deg, alpha_start_deg, alpha_end_deg, alpha_step_deg)
    h_val = None if h_c is None else _prop_number(h_c, "h_c", props)
    flap_tup = _parse_flap_spec(flap)
    n_pan = _panel_count(n_panels, props)
    ncrit_val = _prop_number(ncrit, "ncrit", props)
    xtr_top_val = _prop_number(xtr_top, "xtr_top", props)
    xtr_bottom_val = _prop_number(xtr_bottom, "xtr_bottom", props)
    iters = AIRFOIL_DEFAULT_MAX_ITER[src_name] if max_iter is None else _prop_integer(
        max_iter, "max_iter", props)
    chord_in = None if chord_ref is None else _prop_number(chord_ref, "chord_ref", props)
    moment_in = _parse_moment_ref(moment_ref, props)
    base_drag = boolean(base_drag, "base_drag")
    check_two_solutions = boolean(check_two_solutions, "check_two_solutions")
    hysteresis = boolean(hysteresis, "hysteresis")

    n_solves = len(alphas)  # one flap and one height per call
    shape = _parse_section(section).normalized()
    solved = None
    hyst_entries: list[Any] | None = None
    if src_name != "xfoil":
        solved = shape.repanel(n_panels=n_pan)
        # The flapped shape holds the reference geometry of the section before the deflection.
        if flap_tup is not None:
            solved = solved.with_flap(x_hinge=flap_tup[0], deflection=flap_tup[2], y_hinge=flap_tup[1])
    # The two-solution check runs at each converged angle of a closed sharp edge. It needs the
    # smaller tolerance, so the estimate reserves its work only when the solve uses that tolerance.
    sharp = solved is not None and check_two_solutions and bool(panel_layout([solved.coords]).sharp[0])
    tol = AIRFOIL_V2D_CHECK_TOL if sharp else AIRFOIL_V2D_TOL
    passes = 2 if hysteresis and n_solves > 1 else 1
    _check_airfoil_work(n_solves, iters, n_pan, source=src_name, sharp=sharp, passes=passes)

    if src_name == "xfoil":
        if hysteresis:
            raise ValidityError("hysteresis applies to source='ventorum2d' only.")
        if base_drag:
            raise ValidityError("base_drag applies to source='ventorum2d' only.")
        if h_val is not None:
            raise ValidityError("XFOIL has no ground effect (h_c). Use source='ventorum2d'.")
        if chord_in is not None or moment_in is not None:
            raise ValidityError("chord_ref and moment_ref apply to source='ventorum2d' only; XFOIL uses its "
                                "own reference values.")
        exe = resolve_xfoil_executable()
        if xfoil_version(exe) == "unknown":
            raise InputError(
                "XFOIL is not available on this server (set VENTORUM_XFOIL or put xfoil on the "
                "PATH). Use source='ventorum2d'."
            )
        options = {
            "n_panels": n_pan,
            "ncrit": ncrit_val,
            "xtr_top": xtr_top_val,
            "xtr_bottom": xtr_bottom_val,
            "max_iter": iters,
            "timeout": AIRFOIL_XFOIL_TIMEOUT_S,
        }
        src = XfoilPolarSource(cache=PolarCache(), **options)
        polar = src.polar(shape.coords, re_val, alphas, flap=flap_tup)
        idx = _match_angles(alphas, np.degrees(np.asarray(polar.alpha, dtype=float)))
        cm_tab = polar.Cm_data
        cl_out = [None if i is None else rnd(polar.Cl_data[i], 6) for i in idx]
        cd_out = [None if i is None else rnd(polar.Cd_data[i], 7) for i in idx]
        cm_out = [None if (i is None or cm_tab is None) else rnd(cm_tab[i], 6) for i in idx]
        conv = [i is not None for i in idx]
        xtr_out: list[Any] = [None] * len(alphas)
        info = src.describe()
        opts_out = {**{k: v for k, v in info["options"].items()
                       if k in ("n_panels", "ncrit", "xtr_top", "xtr_bottom", "max_iter", "sweep",
                                "timeout")},
                    "version": info["version"]}
        warns: list[str] = []
        ref_out: dict[str, Any] = {"chord_ref": None, "moment_ref": None}
    else:
        chord_used, moment_used, ref_out = _reference_payload(shape, chord_in, moment_in)
        # The work estimate also solves a dense system for the zero-lift angle.
        with blas_single_thread():
            steps = _airfoil_path_steps(solved, alphas, chord_used, moment_used, h_val)
            if steps:
                _check_airfoil_work(n_solves, iters, n_pan, steps=steps, sharp=sharp, passes=passes)
            res = solve_viscous(
                solved,
                np.asarray(alphas, dtype=float),
                re_val,
                mach=0.0,
                chord_ref=chord_used,
                moment_ref=moment_used,
                wake_length=1.0 / chord_used,
                n_wake=_AIRFOIL_WAKE_PANELS,
                ncrit=ncrit_val,
                xtr=_UnitChordTransition(xtr_top_val, xtr_bottom_val),
                height=h_val,
                max_iter=iters,
                tol=tol,
                base_drag=base_drag,
                check_two_solutions=check_two_solutions,
                hysteresis=hysteresis,
                backend="numpy",
            )
        res_alpha = np.atleast_1d(np.asarray(res.alpha, dtype=float))
        res_cl = np.atleast_1d(np.asarray(res.Cl, dtype=float))
        res_cd = np.atleast_1d(np.asarray(res.Cd, dtype=float))
        res_cm = np.atleast_1d(np.asarray(res.Cm, dtype=float))
        res_conv = np.atleast_1d(np.asarray(res.converged, dtype=bool))
        res_xtr = res.transition_positions
        if isinstance(res_xtr, tuple):
            res_xtr = [res_xtr]
        idx = _match_angles(alphas, res_alpha)
        conv = [i is not None and bool(res_conv[i]) for i in idx]
        cl_out = [rnd(res_cl[i], 6) if ok else None for i, ok in zip(idx, conv)]
        cd_out = [rnd(res_cd[i], 7) if ok else None for i, ok in zip(idx, conv)]
        cm_out = [rnd(res_cm[i], 6) if ok else None for i, ok in zip(idx, conv)]
        xtr_out = []
        for i, ok in zip(idx, conv):
            pair = res_xtr[i] if (ok and i < len(res_xtr)) else None
            xtr_out.append(None if pair is None else [rnd(pair[0], 5), rnd(pair[1], 5)])
        higher: list[str] = []
        if not hysteresis:
            # With hysteresis the caller asks for the two branches as they are.
            for j, (i, ok) in enumerate(zip(idx, conv)):
                best = _higher_lift_solution(getattr(res, "details", None), i) if ok else None
                if best is None:
                    continue
                cl_out[j], cd_out[j] = rnd(best["Cl"], 6), rnd(best["Cd"], 7)
                cm_out[j] = rnd(best["Cm"], 6)
                xtr_out[j] = [rnd(value, 5) for value in best["transition_positions"]]
                higher.append(f"{alphas[j]:g}")
        opts_out = {
            "n_panels": n_pan,
            "ncrit": ncrit_val,
            "xtr_top": xtr_top_val,
            "xtr_bottom": xtr_bottom_val,
            "max_iter": iters,
            "tol": tol,
            "base_drag": base_drag,
            "check_two_solutions": check_two_solutions,
        }
        if hysteresis:
            opts_out["hysteresis"] = True
            hyst_entries = [None] * len(alphas)
            details = res.details if isinstance(res.details, (list, tuple)) else [res.details] * len(alphas)
            for j, (i, ok) in enumerate(zip(idx, conv)):
                if i is None or not ok or i >= len(details) or not isinstance(details[i], dict):
                    continue
                entry = details[i].get("hysteresis")
                if entry is None:
                    continue
                hyst_entries[j] = {
                    "other_Cl": rnd(float(entry["other"]["Cl"]), 6),
                    "other_Cd": rnd(float(entry["other"]["Cd"]), 7),
                    "other_Cm": rnd(float(entry["other"]["Cm"]), 6),
                    "differ": bool(entry["differ"]),
                    "differing_deg": [float(v) for v in entry["differing_deg"]],
                    "start": str(entry["start"]),
                }
        warns = _polar_solver_notes(res, res_alpha, res_conv)
        if higher:
            warns.append(
                f"airfoil_polar: at alpha = {', '.join(higher)} deg the check found two converged solutions. The values "
                "are those of the solution with the higher lift, which the note of the angle lists as the second "
                "solution; solve_viscous keeps the first. The choice is a provisional rule. Where the rating in the "
                "note is UNRELIABLE, confirm the loads with a second method.")

    n_unconv = sum(1 for c in conv if not c)
    if n_unconv:
        warns.append(f"{n_unconv} of {len(alphas)} angles did not converge; their values are null.")
    payload = {
        "status": "success",
        "source": src_name,
        "alpha_deg": alphas,
        "Cl": cl_out,
        "Cd": cd_out,
        "Cm": cm_out,
        "transition_positions": xtr_out,
        "converged": conv,
        "Re": re_val,
        "h_c": h_val,
        "flap": _flap_payload(flap_tup),
        **ref_out,
        "options": opts_out,
        "warnings": warns,
    }
    if hysteresis:
        payload["hysteresis"] = hyst_entries
    return payload
