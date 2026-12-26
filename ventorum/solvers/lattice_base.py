# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Shared driver for the lattice-based solvers (vortex lattice and lifting line).

A solve has four steps:

1. Build the vortex lattice of the aircraft (body axes).
2. Place the ground plane, if any (``condition.h`` or an explicit plane).
3. Solve for the circulation (done by the subclass).
4. Integrate loads and evaluate the trust score.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import math
import time
import warnings
from collections.abc import Iterator
from typing import Literal

import numpy as np

from ventorum.aero import vortex
from ventorum.aero.loads import compute_loads, compute_loads_batch, max_onset_speed, near_field_shares
from ventorum.aero.section_speed import (
    _GROUND_LINE_SLOPE_FLOOR,
    STEEP_STRIP_LIMIT_DEG,
    ground_polar_points,
    line_without_image,
    polar_ground_heights,
)
from ventorum.aero.vortex import _batch_kernel_record, _tensor_cache_policy, kernel_cache_scope
from ventorum.aero.system import (
    GroundPlane,
    check_ground_clearance,
    ground_plane_from_condition,
    has_rates,
    is_symmetric_condition,
    rotation_velocity,
    wake_direction,
)
from ventorum.core import _thick_wing
from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    LiftingSurface,
    SolverResult,
    SolverSettings,
)
from ventorum.core.errors import ValidityError
from ventorum.core.trust import (
    _BODY_FIELD_PREFIX,
    _VLM_CAMBER_MIN_N_CHORD,
    _CAMBER_JOINT_NOTE,
    _CAMBER_MISMATCH_NOTE,
    _INFLOW_EDGE_NOTE,
    _WAKE_CORE_PREFIX,
    _WAKE_FOLD_NOTE,
    _evaluate_aerodynamic_trust_batch,
    _evaluate_aerodynamic_trust_case,
    _inflow_wake_load,
    _llt_weissinger_mask,
    _may_have_inflow_edge,
    _wake_core_warning,
    body_rate_note,
    _camber_chord_note,
    control_chord_note,
    evaluate_aerodynamic_trust,
    _joint_slit_error,
    _near_field_input,
    lattice_error_inputs,
    lattice_convergence_notes,
    lattice_spanwise_stats,
    _line_section_lift,
    _line_spanwise_stats,
    mean_line_lattice,
    mean_line_strip_jump,
    polar_limits,
    polar_stats,
    spanwise_stats_batch,
    _surface_has_geometric_camber,
    tip_edge_suction_note,
    trailing_edge_clearance,
)
from ventorum.geometry import lattice_cache
from ventorum.geometry.lattice import (
    FITTED_GROUND_PANEL_MAX,
    VortexLattice,
    _check_lattice_size,
    build_lattice,
    fitted_panel_growth,
)
from ventorum.solvers.base import BaseSolver
from ventorum.solvers.core import _LINEAR_LIFT_LIMIT, SolveInfo, _next_start
from ventorum.utils import memory
from ventorum.utils.parallel import solve_threads
from ventorum.utils.validation import (
    _memory_query_scope,
    check_alpha_sweep_values,
    check_flight_condition_values,
    check_solve_memory,
    checked_conditions,
    condition_is_checked,
    dense_work_bytes,
    validate_aircraft,
    validate_flight_condition,
    validate_solver_settings,
)

# Out of ground effect, 4 chordwise panels put the aerodynamic centre within
# about 0.01 c of the converged value, also for aspect ratio 1 (with 1 panel
# the centre is always at c/4, about 0.08 c wrong at aspect ratio 1).
DEFAULT_N_CHORD = 4
MAX_AUTO_N_CHORD = 32

# Smallest automatic chordwise panel count when a surface has a control
# (chordwise mode: vortex lattice, two or more chordwise panels), also at
# zero deflection: control derivatives are differences about zero
# deflection, and all their cases must use one mesh.
# The flap effectiveness of the lattice converges at first order with the
# chordwise count: for a rectangular wing of aspect ratio 40 with a full-span
# flap (hinge at 0.75 c), Glauert's tau is 0.6090 and the lattice gives
# 0.549, 0.578, 0.595 and 0.603 at 4, 8, 16 and 32 chordwise panels (an
# error of about 40/n_chord %). With 16 panels the error is about 2.5 %.
# Use the control floor also for the pitching moment of a section mean line.
CONTROL_MIN_AUTO_N_CHORD = 16

# This limit on the control-point shift is advisory. It does not change a0.
_CLAF_NOTE_DEVIATION = 0.05
_CAMBER_GROUND_NOTE = (
    "camber modelled by a turned normal (no mean line given); near the ground the chordwise "
    "load and the camber height are approximate"
)

# Quarter-chord sweep [deg] above which the numerical lifting lines issue
# their section-point note as a run-time warning. The Phillips and Snyder
# line with quarter-chord section points (section_point="quarter_chord") is
# not grid convergent when the quarter-chord line is swept: the lift keeps
# falling as the mesh is refined. A tapered wing with a straight leading
# edge has a forward-swept quarter-chord line. The Weissinger section points
# (the default) converge with sweep. ``ventorum.solvers.linear`` gives the
# note for the rule in use.
LLT_SWEEP_WARNING_DEG = 2.5

# Lifting line in ground effect: one horseshoe per strip keeps the section
# lift at the quarter chord and does not follow the chordwise variation of the
# image flow. Below h_min/c = 1 the solver is refused. Below h_min/c = 2 a
# note says this and gives the measured difference of the lift increment from
# the vortex lattice.
LLT_GE_MIN_H_OVER_C = 1.0
LLT_GE_WARN_H_OVER_C = 2.0

#: Largest difference of the ground lift increment of the lifting lines from
#: the vortex lattice [% of the free-air CL]. The values hold for sections
#: without camber and the section point at the three-quarter chord. At the
#: quarter chord the ground images give no upwash at the section point, and the
#: difference is several percent. The ground images lower the speed along the
#: chord, and both solvers include this in the section lift. With camber, one
#: vortex per strip puts the lift of the camber at the quarter chord, and both
#: differences can be larger. validation/lifting_line_ground.py measures and
#: checks the values.
_LLT_GE_LIFT_DIFFERENCE_PERCENT = {"linear": 0.4, "nonlinear": 0.4}

# Body rates: above this rotation speed on the geometry, as a fraction of
# V_inf (a local helix angle of about 6 deg), the straight wake of the
# quasi-steady model is a poor approximation and the result gets a note.
LARGE_ROTATION_FRACTION = 0.1


def _lifting_line_ground_note(solver: str, clearance: float, quarter_chord: bool = False) -> str:
    """Return the ground effect note of a numerical lifting line.

    *solver* is ``"linear"`` or ``"nonlinear"``. *clearance* is the smallest
    clearance over the largest physical chord [-]. *quarter_chord* is True when
    a strip has its section point at the quarter chord. The note then states no
    agreement with the VLM.
    """
    claim = ""
    if solver in _LLT_GE_LIFT_DIFFERENCE_PERCENT and not quarter_chord:
        claim = (f" The inviscid lift increment of the {solver} solver agreed with the VLM within "
                 f"{_LLT_GE_LIFT_DIFFERENCE_PERCENT[solver]:g} % of CL on unswept wings without camber "
                 "(AR 4 to 16, alpha 2 to 8 deg, h_min/c 1 to 2). With camber, the difference can be larger.")
    return (f"Lifting line in ground effect at h_min/c = {clearance:.2f}: one horseshoe per strip keeps the section "
            "lift at the quarter chord and does not follow the chordwise variation of the image flow. Use the VLM "
            f"for the pitching moment near the ground.{claim}")


def _ground_polar_note(solver: str, heights: np.ndarray) -> str:
    """Return the note about section polars of a ground height for a case in ground effect.

    Such a polar holds the 2D ground effect of the section, and the ground
    images of a wing hold it too. *solver* is ``"vlm"`` or ``"nonlinear"``
    (see :func:`_line_polar_note` for the linear lifting line). *heights*
    [chord] is the result of
    :func:`ventorum.aero.section_speed.polar_ground_heights` for all strips.
    """
    own = heights[np.isfinite(heights)]
    text = (f"{own.size} of {heights.size} strips have a section polar of a ground height "
            f"(lowest h/c {own.min():.2f}).")
    if solver == "nonlinear":
        return (f"{text} The solver removes the 2D image velocity of this polar from the section relation, so it "
                f"counts the 2D ground effect once (not on a strip steeper than {STEEP_STRIP_LIMIT_DEG:g} deg). The "
                "polar needs its circulation lift, and its height does not follow the height of the strip. Use "
                "free-air section polars, or give the polar table with its height axis to the viscous coupling "
                "(solve_viscous), which reads it at the height of each strip.")
    return (f"{text} The solver takes the lift slope from this polar, and its ground images add the 2D ground effect "
            "a second time, so the lift increment near the ground is too large. Use free-air section polars, or give "
            "the polar table with its height axis to the viscous coupling (solve_viscous).")


#: Largest |1/h_p^2 - 1/h^2| [-] without a note of the linear lifting line about a section polar of the height h_p on
#: a strip at the height h. Both heights are in chords, and h is the height in the section plane. The 2D ground effect
#: of a section is about proportional to 1/h^2, so this difference is about proportional to the error of the lift.
#: The limits are code settings, one for each section point. At the limit, the lift of the thin sections of
#: validation/nonlinear_line_speed.py changes by at most about 0.35 % of CL, and at twice the limit the lift of the
#: section with a mean line changes by more than 0.3 % (tests/test_linear_ground_polar.py checks both). At the
#: quarter chord the upwash stays that of h_p, so the limit is smaller. The limits are for thin sections: a section
#: with thickness can change more below them (the manual gives values for the NACA 2412 section).
_POLAR_HEIGHT_LIMIT, _POLAR_HEIGHT_LIMIT_QUARTER = 0.15, 0.06


def _polars_without_slope(lattice: VortexLattice) -> np.ndarray:
    """Return True for each strip whose ground polar gives the linear lifting line no positive lift slope.

    This is a polar whose circulation lift does not rise with the angle of
    attack, for example with the wrong sign. The line of the polar without its
    image then gets the slope floor, so the strip carries no lift
    (:func:`ventorum.solvers.core._llt_ground_strip_data`).
    """
    rows: dict[int, list] = {}
    for strip, airfoil in enumerate(lattice.airfoils):
        points = ground_polar_points(airfoil)
        if points is not None:
            rows.setdefault(points[0].size, []).append((strip, *points, airfoil.h_over_c))
    out, offset = np.zeros(lattice.n_strips, dtype=bool), 0.5 * _llt_weissinger_mask(lattice)
    # One call for all strips whose fit has the same number of points: blended polars differ from strip to strip.
    for group in rows.values():
        strips, alpha, lift, height = (np.array(values) for values in zip(*group))
        slope, _ = line_without_image(alpha, lift, height[:, None], offset[strips][:, None], np)
        out[strips] = slope < _GROUND_LINE_SLOPE_FLOOR
    return out


def _line_polar_note(lattice: VortexLattice, ground: GroundPlane, heights: np.ndarray,
                     single: np.ndarray, flat: np.ndarray) -> str | None:
    """Return the note of the linear lifting line about section polars of a ground height, or None.

    The solver takes the image of the section out of such a polar, so it
    counts the 2D ground effect once
    (:func:`ventorum.aero.section_speed.line_without_image`). Three cases need
    a note: a polar whose circulation lift does not rise with the angle of
    attack, a polar without circulation lift, which keeps its image, and a
    polar of another height than its strip. With the section point at the
    quarter chord, the upwash of the ground effect stays that of the height of
    the polar, and the note says so.

    Parameters
    ----------
    lattice : VortexLattice
        Lifting-line lattice.
    ground : GroundPlane
        Ground plane of the case.
    heights : numpy.ndarray
        Heights of the section polars [chord], NaN for the other airfoils
        (:func:`ventorum.aero.section_speed.polar_ground_heights`).
    single : numpy.ndarray
        True for the strips whose polar has lost its image.
    flat : numpy.ndarray
        True for the strips whose line has no positive lift slope
        (:func:`_polars_without_slope`).
    """
    notes = []
    if np.any(flat):
        notes.append(
            f"{np.count_nonzero(flat)} of {heights.size} strips have a section polar of a ground height whose "
            "circulation lift does not rise with the angle of attack. The solver gives these strips a lift slope of "
            "about zero, so they carry no lift. Check the sign of Cl_circulation_data of the polar.")
    twice = np.isfinite(heights) & ~single
    if np.any(twice):
        notes.append(
            f"{np.count_nonzero(twice)} of {heights.size} strips have a section polar of a ground height without "
            f"circulation lift (lowest h/c {heights[twice].min():.2f}). The solver takes the lift slope from this "
            "polar, and its ground images add the 2D ground effect a second time. Use a polar with its circulation "
            "lift or free-air section polars, or give the polar table with its height axis to the viscous coupling "
            "(solve_viscous).")
    # The height of a polar is the distance of the bound vortex from the ground line in the section plane.
    across = np.hypot(lattice.chord_dir @ ground.normal, lattice.normal @ ground.normal)
    strip_height = ground.height(lattice.qc_mid) / (lattice.chord * across)   # [chord]
    weissinger = _llt_weissinger_mask(lattice)
    limit = np.where(weissinger, _POLAR_HEIGHT_LIMIT, _POLAR_HEIGHT_LIMIT_QUARTER)
    other = single & ~flat & (np.abs(heights ** -2 - strip_height ** -2) > limit)   # A flat strip has no lift.
    if np.any(other):
        count = np.count_nonzero(other)
        # At the quarter chord, the image of the bound vortex of a strip gives only a loss of speed, and no upwash.
        quarter = np.count_nonzero(other & ~weissinger)
        if quarter == 0:
            once = "The solver counts the 2D ground effect of a thin section once, at the height of the strip."
        else:
            which = "these strips" if quarter == count else f"{quarter} of these strips"
            once = (f"The solver counts the 2D ground effect of a thin section once. On {which}, the section point is "
                    "at the quarter chord. There only the loss of speed is at the height of the strip, and the upwash "
                    "stays that of the height of the polar.")
            if quarter < count:
                once += " On the others, both are at the height of the strip."
        notes.append(
            f"{count} of {heights.size} strips have a section polar of a ground height that is not the height of the "
            f"strip (lowest h/c {heights[other].min():.2f}). {once} The effects of the mean line, the thickness and "
            "the viscosity stay those of the height of the polar. They can be large for a polar made below one chord. "
            "Use polars of the height of each strip, or give the polar table with its height axis to the viscous "
            "coupling (solve_viscous).")
    return " ".join(notes) or None


#: Start of the note of :func:`_onset_speed_note`.
_ONSET_SPEED_PREFIX = "Section relation of the nonlinear lifting line"


def _onset_speed_note(lattice: VortexLattice, strips: np.ndarray) -> str:
    """Return the note about the strips that took the speed of the free stream in the section relation.

    *strips* are the strips of ``SolveInfo.onset_speed_strips``. See
    :func:`ventorum.solvers.core._llt_onset_speed_strips`.
    """
    share = 100.0 * float(np.sum(lattice.area[strips]) / np.sum(lattice.area))
    return (f"{_ONSET_SPEED_PREFIX}: {len(strips)} of {lattice.n_strips} strips ({share:.2g} % of the area) took the "
            "chordwise speed of the free stream, without the induced velocity. On these strips, the bound vortex has a "
            "large sweep, and the induced velocity can make the local chordwise speed too low or negative. The load of "
            "these strips is less accurate.")


#: Note of a state with the full relation on all strips, although strips of a tip met the onset-speed rule.
_RULE_GIVEN_UP_NOTE = (f"{_ONSET_SPEED_PREFIX}: strips of a tip met the rule of the free-stream chordwise speed, but a "
                       "strip without it is past its stall. The solver used the full relation on all strips.")


#: Start of the note of :func:`_last_solve_note`.
_LAST_SOLVE_PREFIX = "Solve of the nonlinear lifting line"


def _last_solve_note(strip_steps: int) -> str:
    """Return the note about a state of the last solve that the strip rule does not explain.

    The note is for a state with strip steps (*strip_steps* > 0, from
    ``SolveInfo.strip_steps``) and for a state without marked strips. Such a
    state without a strip step comes from the solution of the case before it
    in a sweep. The usual solves did not find these states. See
    :func:`ventorum.solvers.core.solve_llt_nonlinear`.
    """
    how = ("The last solve moved single strips." if strip_steps
           else "The last solve found this state from the solution of the case before.")
    return f"{_LAST_SOLVE_PREFIX}: the usual solves did not converge. {how} The solution may not be unique."


def _far_from_linear_note(distance: float) -> str:
    """Return the note about a state that is too far from the linear lifting line to be a solution.

    *distance* [-] is ``SolveInfo.far_from_linear``. See
    :func:`ventorum.solvers.core._llt_distance_from_linear`.
    """
    return (f"{_LAST_SOLVE_PREFIX}: the state that it reached is no solution. The lift of a strip differs from that of "
            f"the linear lifting line by {distance:.2g} times the largest strip lift of that line (limit "
            f"{_LINEAR_LIFT_LIMIT:g}).")


def _result_start(result: SolverResult) -> np.ndarray | None:
    """Return the start of the next case of a sweep from *result*, or None (see ``ventorum.solvers.core._next_start``)."""
    info = SolveInfo(converged=result.converged, onset_speed_strips=result.details.get("onset_speed_strips"))
    return _next_start(info, result.details["gamma"])


def _unknown_count(lattice: VortexLattice, condition: FlightCondition,
                   ground: GroundPlane | None, settings: SolverSettings) -> int:
    """Return the number of unknowns of one case after symmetry [-], for the memory check.

    The count is the one of the solve. A slender body changes the onset, not
    the unknowns: the map is the one of the lifting surfaces alone (see
    :func:`ventorum.bodies.coupling.case_lattice`), and the symmetry of the
    body limits the fold. A body in ground effect is bound to the case plane
    there, so the check must not refuse it.

    The estimate reads an existing cached map but stores no new one
    (``store=False``): a check must not add records to the stored history of
    the lattice.
    """
    from ventorum.solvers.core import _unknown_map

    use_symmetry = bool(getattr(settings, "use_symmetry", True))
    model = lattice.geom_cache.get("body_model")
    if model is None:
        return _unknown_map(lattice, condition, ground, use_symmetry, store=False).n
    from ventorum.bodies.coupling import surface_lattice

    return _unknown_map(surface_lattice(lattice), condition, ground,
                        use_symmetry and bool(model.symmetric), store=False).n


def _batch_unknown_count(lattice: VortexLattice, conditions, grounds, settings: SolverSettings, ref_point) -> int:
    """Return the largest unknown count of the cases of a batch [-], for the memory check.

    A case with sideslip, rates or a banked ground plane does not fold the
    symmetry. The count depends only on this, so one case of each kind is
    counted (:func:`_unknown_count`) and not each case of a sweep.
    """
    kinds: dict = {}
    for condition, ground in zip(conditions, grounds):
        ground = _memory_ground(lattice, condition, ground, ref_point)
        kinds.setdefault(is_symmetric_condition(condition, ground), (condition, ground))
    return max(_unknown_count(lattice, condition, ground, settings) for condition, ground in kinds.values())


def _nonlinear_low_memory(settings: SolverSettings, solver_name: str) -> bool:
    """Return True when the nonlinear lifting-line low-memory option is on.

    Only the nonlinear lifting line reads ``settings.nonlinear_low_memory``;
    the other solvers ignore the option.
    """
    return solver_name == "nonlinear" and bool(getattr(settings, "nonlinear_low_memory", False))


def _full_tensor_case(lattice: VortexLattice, ground: GroundPlane | None) -> bool:
    """Return True when the nonlinear solve of a case builds the full velocity tensor.

    A body with a washed tail in ground effect assembles the surface
    influence and the image system as one full velocity tensor
    (:func:`ventorum.bodies.coupling.ground_circulation`), whatever
    ``SolverSettings.nonlinear_low_memory``. The memory check then uses the
    default estimate of the nonlinear lifting line, and the warning does
    not name the low-memory option. *ground* is the ground plane of the case
    (see :func:`_memory_ground`).
    """
    model = lattice.geom_cache.get("body_model")
    return model is not None and ground is not None and bool(np.any(model.tail))


def _full_tensor_batch(lattice: VortexLattice, conditions, grounds, ref_point) -> bool:
    """Return True when a case of a batch builds the full velocity tensor (see :func:`_full_tensor_case`)."""
    model = lattice.geom_cache.get("body_model")
    if model is None or not np.any(model.tail):
        return False
    return any(_memory_ground(lattice, c, g, ref_point) is not None for c, g in zip(conditions, grounds))


def _memory_ground(lattice: VortexLattice, condition: FlightCondition,
                   ground: GroundPlane | None, ref_point: np.ndarray | None) -> GroundPlane | None:
    """Return the ground plane of the memory check, as the solve derives it.

    ``condition.h`` builds the plane of the case (with its bank angle
    ``phi``), so the check folds the symmetry only when the solve does. A
    banked ground plane has no symmetry plane.
    """
    if ground is not None or condition.h is None:
        return ground
    return ground_plane_from_condition(lattice, condition, ref_point)


def _ground_chord(lattice: VortexLattice) -> float:
    """Return the largest physical chord [m], including the root and tip."""
    return max(float(np.max(surface.edge_chord)) for surface in lattice.surfaces)


def _thick_wing_input(
    lattice: VortexLattice,
    ground: GroundPlane | None,
    h_over_c: float | None,
    totals,
    b_ref: float,
    uses_height: np.ndarray | None = None,
) -> dict | None:
    """Return the trust input ``thick_wing`` of one vortex-lattice case, or None.

    See :mod:`ventorum.core._thick_wing`. *h_over_c* [-] is the clearance
    ratio of the trust score, *totals* the integrated result and *b_ref* its
    reference span [m]. *uses_height* has one flag [-] per strip of a viscous
    coupling: True when the section polar holds the height above the ground.
    """
    wing = lattice.geom_cache.get("thick_main_wing")
    if wing is None or ground is None or h_over_c is None or not h_over_c < _thick_wing.HEIGHTS["vlm"][0]:
        return None
    on = _thick_wing.on_main_wing(wing, lattice.strip_surface)
    lowest = ground.height(lattice.le_left)
    for points in (lattice.le_right, lattice.te_left, lattice.te_right):
        lowest = np.minimum(lowest, ground.height(points))
    width = lattice.width[on]
    share = 1.0 if uses_height is None else float(np.average(~uses_height[on], weights=lattice.area[on]))
    return _thick_wing.case(wing, float(lowest[on] @ width / np.sum(width)), totals.CL, b_ref**2 / totals.AR, share)


def _has_control(aircraft: Aircraft) -> bool:
    """Return True if a surface of *aircraft* has a control surface (any deflection)."""
    return any(getattr(s, "controls", None) for s in aircraft.surfaces)


def _has_mean_line(aircraft: Aircraft) -> bool:
    """Return True if a surface gives a shape at every section.

    The vortex lattice with two or more chordwise panels then puts that
    surface on the mean line of the shapes (see
    :func:`ventorum.geometry.lattice.build_lattice`).
    """
    return any(s.sections and all(sec.shape is not None for sec in s.sections) for s in aircraft.surfaces)


#: Note of a vortex-lattice result that asks for fixed control points on a
#: one-row lattice: that lattice keeps the control-point shift.
FIXED_POINTS_ONE_ROW_NOTE = (
    "Fixed control points need n_chord > 1; the control-point shift was used."
)


def _section_margin(lattice: VortexLattice, condition, ground, wd, ref_point) -> float | None:
    """Return the feedback margin [-] of a fixed-point lattice in ground effect, else None.

    The assembly keeps the margin of each ground plane in the lattice cache.
    If the case has no stored value, assemble the real full system again.
    """
    if not lattice.fixed_control_points or ground is None:
        return None
    from ventorum.aero.section_slope import check_ground, margin_key, steady_rows
    from ventorum.solvers.core import assemble_vlm

    key = margin_key(ground.normal, ground.offset)
    value = lattice.geom_cache.get("section_feedback_margin", {}).get(key)
    if value is None:
        raw = dataclasses.replace(lattice, fixed_control_points=False)
        if "body_model" in raw.geom_cache:
            from ventorum.bodies.coupling import surface_lattice

            raw = surface_lattice(raw)
        matrix = assemble_vlm(raw, condition, ground, False, wd, ref_point)[0]
        value = check_ground(matrix, steady_rows(lattice))
        lattice.geom_cache.setdefault("section_feedback_margin", {})[key] = value
    return float(value)


def _chordwise_notes(lattice: VortexLattice, main_surface: int = 0) -> list[str]:
    """Return trust notes for the coarse cambered mesh and the control-point shift."""
    if lattice.collocation != "vlm" or lattice.n_chord < 2:
        return []
    controls = {info["surface_index"] for info in lattice.control_info if info["mode"] == "chordwise"}
    main_index = int(main_surface)
    notes = []
    for surface in lattice.surfaces:
        strips = surface.strips
        shaped = lattice.geometric_camber is not None and np.any(lattice.geometric_camber[strips])
        cambered = _surface_has_geometric_camber(lattice, surface.index)
        # The automatic count is at least 16 on a surface with a mean line,
        # so a smaller count on a cambered surface is explicit.
        if cambered:
            if surface.index == main_index:
                if lattice.n_chord < _VLM_CAMBER_MIN_N_CHORD:
                    notes.append(_camber_chord_note(lattice.n_chord, surface.name))
            elif lattice.n_chord < CONTROL_MIN_AUTO_N_CHORD:
                notes.append(
                    f"[{surface.name}] The mean line has {lattice.n_chord} chordwise panels. "
                    f"Use at least {CONTROL_MIN_AUTO_N_CHORD} to resolve the camber moment. "
                    "The lattice replaces the polar Cm0 with the moment of the panel loads."
                )
        if not lattice.fixed_control_points and (shaped or surface.index in controls):
            claf = lattice.a0[strips] / (2.0 * np.pi)
            if np.any((claf < 1.0 - _CLAF_NOTE_DEVIATION) | (claf > 1.0 + _CLAF_NOTE_DEVIATION)):
                notes.append(
                    f"[{surface.name}] CLAF = a0/(2 pi) differs from 1 by more than {_CLAF_NOTE_DEVIATION:g}. "
                    "The control point shift can change camber lift, flap effectiveness and the "
                    "aerodynamic centre. Check the sensitivity to the section lift slope."
                )
    return notes


def ground_probe_count(aircraft: Aircraft, settings: SolverSettings, chordwise: bool | None = None) -> int:
    """Return the chordwise count of the lattice that gives the ground clearance.

    The probe lattice must have the geometry of the solve. A flat lattice
    without a control has its lowest points on the leading and trailing
    edges for every chordwise count, so one chordwise panel is sufficient.
    A control or a mean line puts points between the edges, and a lattice
    with one chordwise panel does not have these points. For such an
    aircraft the probe uses ``settings.n_chord`` (the solve lattice), or
    ``DEFAULT_N_CHORD`` when the count is automatic.

    With an automatic count the solve lattice can have more chordwise
    panels (up to ``MAX_AUTO_N_CHORD``) than the probe. The automatic count
    itself comes from this probe (:meth:`LatticeSolver.resolve_n_chord`),
    so every caller that takes the count from the same probe (the sweeps,
    the derivative functions) gets the count of the solver. The clearance
    of the solve lattice can differ from the probe clearance: with a
    deflected chordwise control, the hinge nodes depend on the chordwise
    count (a few millimetres on a 1 m chord with a 15 deg flap). The solve
    checks the clearance of its own lattice, so a strike that the probe
    does not see is still refused.

    Parameters
    ----------
    aircraft : Aircraft
        The aircraft.
    settings : SolverSettings
        Solver settings.
    chordwise : bool or None, optional
        True if the solve has chordwise panels (vortex lattice). If None,
        ``settings.solver_type`` sets it.

    Returns
    -------
    int
        Number of chordwise panels of the probe lattice.
    """
    if chordwise is None:
        from ventorum.solvers.factory import resolve_solver_type

        chordwise = resolve_solver_type(settings.solver_type) == "vlm"
    if not chordwise or not (_has_control(aircraft) or _has_mean_line(aircraft)):
        return 1
    return max(1, int(settings.n_chord)) if settings.n_chord is not None else DEFAULT_N_CHORD


def ground_probe_lattice(
    aircraft: Aircraft,
    settings: SolverSettings,
    chordwise: bool | None = None,
    fingerprint: object = None,
) -> VortexLattice:
    """Return the lattice that gives the ground clearance (see :func:`ground_probe_count`).

    Parameters
    ----------
    aircraft : Aircraft
        The aircraft.
    settings : SolverSettings
        Solver settings.
    chordwise : bool or None, optional
        True if the solve has chordwise panels. If None,
        ``settings.solver_type`` sets it.
    fingerprint : object, optional
        Surfaces fingerprint if the caller computed it.

    Returns
    -------
    VortexLattice
        Probe lattice (vortex-lattice collocation), from the lattice cache.
    """
    count = ground_probe_count(aircraft, settings, chordwise)
    chord_spacing = getattr(settings, "chord_spacing", "uniform")
    key = lattice_cache.lattice_key(aircraft, settings, "vlm", count, chord_spacing, fingerprint=fingerprint)
    probe = lattice_cache.get_or_build(key, lambda: build_lattice(
        aircraft, settings, collocation="vlm", n_chord=count, chord_spacing=chord_spacing,
    ))
    if aircraft.bodies:
        from ventorum.bodies.clearance import body_probe

        return body_probe(probe, aircraft.bodies)
    return probe


def _out_of_memory_note(results: list, reason: str | None) -> list:
    """Add the memory note to CPU results after a GPU memory fallback (*reason*).

    Two GPU out-of-memory errors give :data:`ventorum.gpu.pipeline.NOTE_OUT_OF_MEMORY`.
    A short device memory at the device check of the GPU path, and one GPU
    out-of-memory error after it, give the note of
    :func:`ventorum.gpu.memory.device_memory_note` with the device reason.
    Other reasons add no note.
    """
    if reason is None or ("out of memory" not in reason and "device memory short" not in reason):
        return results
    from ventorum.gpu import memory as gpu_memory
    from ventorum.gpu import pipeline

    if reason == pipeline.REASON_OUT_OF_MEMORY:
        pipeline.add_out_of_memory_note(results)
    elif gpu_memory.is_memory_fallback_reason(reason):
        gpu_memory.add_device_memory_note(results, reason)
    return results


def _cpu_dispatch(n_panels: int, batch: int, reason: str | None, family: str | None = None, batched=(),
                  bodies: bool = False) -> dict:
    """Return the dispatch record of a CPU solve, for all cases of one batch.

    Call it inside :func:`ventorum.utils.parallel.solve_threads`, so that the
    kernel threads are those of the solve.

    Parameters
    ----------
    n_panels : int
        Panel count of the lattice.
    batch : int
        Number of cases that the solve computes together.
    reason : str or None
        Reason of the CPU path (the GPU fallback reason). None gives
        ``"CPU path selected"``.
    family : str or None, optional
        Solver family (``"vlm"``, ``"linear"`` or ``"nonlinear"``); it selects
        the tuned ``batch_threads`` entry with the size class. None uses all
        cores.
    batched : collection of str, optional
        The kernels that ran as one batched Numba call for several cases of
        the solve (see :func:`ventorum.aero.vortex._batch_kernel_record`).
        Their backend in the record is ``"numba-batch"``.

    Returns
    -------
    dict
        The keys ``device``, ``precision``, ``backends``, ``threads``,
        ``workers``, ``plan_source``, ``profile`` and ``reason``.
    """
    from ventorum.aero.vortex import _kernel_backends_for
    from ventorum.hardware.profile import active_profile
    from ventorum.utils.parallel import _dispatch_plan

    prof = active_profile()
    workers, threads, plan_source = _dispatch_plan(n_panels, batch, family)
    backends = _kernel_backends_for(n_panels, batched)
    if bodies:
        from ventorum.bodies import aerodynamics as _body_aero

        if _body_aero.consume_tenuon_run():
            backends["bodies"] = "tenuon"
    return {
        "device": "cpu",
        "precision": "float64",
        "backends": backends,
        "threads": threads,
        "workers": workers,
        "plan_source": plan_source,
        "profile": prof is not None,
        "reason": reason or "CPU path selected",
    }


@contextlib.contextmanager
def _batch_lattice(collocation: str, lattice: VortexLattice, grounds: list) -> Iterator[VortexLattice]:
    """Yield the lattice for the circulation and the loads of a CPU batch.

    A vortex-lattice batch with a free-air case gets a kernel cache of its
    own when *lattice* has none (see :meth:`LatticeSolver.solve_batch`).
    The cache is set on a shallow copy of *lattice*: the copy shares the
    arrays and ``geom_cache``, and the lattice of the caller does not
    change. The cache is freed at the end of the block. The lifting-line
    batches keep the bits of their single solves, so they get no cache. A
    batch whose cases are all in ground effect gets no cache here: the
    ground cases take the cached real fixed part of the influence and load
    kernels from the short-lived caches of ``core.solve_vlm_batch`` and of
    the loads batch, and agree with a single solve to round-off.

    Parameters
    ----------
    collocation : str
        Collocation rule of the solver (``"vlm"`` or ``"llt"``).
    lattice : VortexLattice
        Lattice of the batch.
    grounds : list of GroundPlane or None
        Ground plane of each case (None for free air).

    Yields
    ------
    VortexLattice
        *lattice* itself, or its shallow copy with the kernel cache of the batch.
    """
    if collocation != "vlm" or lattice.kernel_cache is not None or all(g is not None for g in grounds):
        yield lattice
        return
    work = copy.copy(lattice)
    with kernel_cache_scope(work):
        yield work


def as_aircraft(geometry: Aircraft | LiftingSurface) -> Aircraft:
    """Return *geometry* as an aircraft; wrap a single surface in a new aircraft."""
    if isinstance(geometry, LiftingSurface):
        return Aircraft(name="SingleWing", surfaces=[geometry])
    return geometry


def main_surface_strip_count(lattice: VortexLattice, index: int = 0) -> int:
    """Spanwise strips per semi-span on surface *index* (for the trust score).

    On a symmetric surface only the right half is counted. A surface that is
    not symmetric (also a mirror copy, which has no right half) counts all
    its strips.
    """
    on_surf = lattice.strip_surface == index
    n_right = int(np.sum(on_surf & lattice.strip_is_right))
    return n_right if n_right > 0 else int(np.sum(on_surf))


def quarter_chord_sweep_deg(lattice: VortexLattice, main_surface: int | None = None) -> float:
    """Return the area-weighted mean of abs(sweep) of the bound-vortex line [deg].

    The mean is over the bound-vortex segments of the strips, each
    weighted by its strip area. The sweep of a segment is the angle
    between the segment and the y-z plane.
    The trust score uses this value as the "sweep" of the main wing in the
    error model and in the lifting-line sweep warning of the lattice
    solvers.

    Parameters
    ----------
    lattice : VortexLattice
        Vortex lattice geometry. Lengths in m.
    main_surface : int or None, optional
        Index of the main surface in ``lattice.surfaces``. The mean then
        uses only the strips of this surface. Reason: the error model
        describes the main wing, so a swept tail or fin must not change
        its sweep. A mirror copy of the main surface has the same
        abs(sweep), so it does not change the mean. None (or an index with
        no strips) uses the strips of all surfaces.

    Returns
    -------
    float
        Mean quarter-chord sweep [deg].
    """
    dl = lattice.dl
    w = lattice.area
    if main_surface is not None:
        on_main = np.asarray(lattice.strip_surface) == int(main_surface)
        if np.any(on_main):
            dl = dl[on_main]
            w = w[on_main]
    lam = np.degrees(np.arctan2(np.abs(dl[:, 0]), np.sqrt(dl[:, 1] ** 2 + dl[:, 2] ** 2)))
    return float(np.sum(lam * w) / max(np.sum(w), 1e-300))


def _batch_spanwise_stats(lattice: VortexLattice, loads: list) -> list:
    """Return the spanwise statistics of the trust score of the cases of a CPU batch, or None for each case.

    :func:`ventorum.core.trust.spanwise_stats_batch` gives the values of all
    cases at once (the values that :func:`evaluate_aerodynamic_trust`
    computes from the spanwise results of each case, with the control-edge
    rule of :func:`ventorum.core.trust.lattice_spanwise_stats`). A case
    whose results do not match the surfaces of the lattice or contain a
    non-finite value gets None. The result build then uses the case alone.
    """
    surfaces = lattice.surfaces
    strips = [sf.strips for sf in surfaces]
    n_s = lattice.n_strips
    sizes = [len(range(*sl.indices(n_s))) for sl in strips]
    if not loads or any(len(ld.spanwise) != len(surfaces)
                        or any(np.size(sw.gamma) != m for sw, m in zip(ld.spanwise, sizes)) for ld in loads):
        return [None] * len(loads)
    arrays: dict[str, np.ndarray | None] = {"control_edge_step": getattr(lattice, "control_edge_step", None)}
    finite = np.ones(len(loads), dtype=bool)
    for name in ("gamma", "Cl", "Cd_i", "alpha_eff", "alpha_i", "local_lift", "Cd_profile", "Cm_section"):
        parts = [[getattr(sw, name) for sw in ld.spanwise] for ld in loads]
        if any(p is None for case in parts for p in case):
            # Check each present array before this field is omitted from the batch.
            finite &= [all(np.isfinite(p).all() for p in case if p is not None) for case in parts]
            arrays[name] = None
        else:
            arrays[name] = np.stack([np.concatenate(case) for case in parts])
    return [stats if valid else None for stats, valid in zip(spanwise_stats_batch(strips, arrays), finite)]


class _TrustBatch:
    """Collect trust inputs while the CPU or GPU builds the result objects.

    The adapter delegates the solve to the original solver. Only the
    result builder gets a collector. No state is added to the solver or
    lattice, so concurrent batches have separate inputs. A GPU retry can
    leave discarded results in the collector; finish uses only the results
    that the pipeline returns.
    """

    def __init__(self, solver):
        self.solver = solver
        self.inputs: dict[int, dict] = {}

    def __getattr__(self, name):
        return getattr(self.solver, name)

    def _case_result(self, *args, **kwargs):
        """Build one result and keep its trust inputs for the batch."""
        return self.solver._case_result(*args, **kwargs, _trust_inputs=self.inputs)

    def finish(self, results: list[SolverResult]) -> list[SolverResult]:
        """Set the trust objects of the returned results in one batch call."""
        trusts = _evaluate_aerodynamic_trust_batch([self.inputs[id(r.totals)] for r in results])
        for result, trust in zip(results, trusts):
            result.totals.trust = trust
        return results


class LatticeSolver(BaseSolver):
    """Base class of the vortex-lattice and lifting-line solvers."""

    collocation: Literal["vlm", "llt"] = "vlm"
    name: str = "lattice"

    # ------------------------------------------------------------------ setup
    def resolve_n_chord(
        self,
        aircraft: Aircraft,
        settings: SolverSettings,
        condition: FlightCondition,
        ground: GroundPlane | None,
        ref_point: np.ndarray | None = None,
        fingerprint: object = None,
    ) -> int:
        """Return the number of chordwise panels.

        The lifting-line solvers use 1. A value in *settings* is used as
        given. Out of ground effect the default is used. In ground effect a
        chordwise panel is not longer than the smallest gap to the ground,
        within the default and the maximum automatic count. When a surface
        has a control surface (any deflection, zero included), the
        automatic count is at least ``CONTROL_MIN_AUTO_N_CHORD`` (16), for a
        flap effectiveness within about 2.5 % of the converged value and one
        mesh for all cases of a control derivative. A surface with a mean
        line needs the same minimum count to resolve the camber moment.

        The automatic count is an integer, so CL(h) and the other results
        jump at the heights (and attitudes) where the count changes. For a
        derivative by finite differences (for example dCL/dh), set
        ``settings.n_chord`` so that all cases use one mesh.

        Parameters
        ----------
        aircraft : Aircraft
            The aircraft.
        settings : SolverSettings
            Solver settings.
        condition : FlightCondition
            Flight condition. ``condition.h`` [m] sets the ground if
            *ground* is None.
        ground : GroundPlane or None
            Ground plane, or None.
        ref_point : numpy.ndarray or None, optional
            Moment reference point [m], shape (3,). If None, the aircraft
            reference point is used.
        fingerprint : object, optional
            Surfaces fingerprint if the caller computed it.

        Returns
        -------
        int
            Number of chordwise panels.
        """
        if self.collocation == "llt":
            return 1
        if settings.n_chord is not None:
            return max(1, int(settings.n_chord))
        # A control needs more chordwise panels for its flap effectiveness
        # (see CONTROL_MIN_AUTO_N_CHORD), also at zero deflection.
        needs_resolution = _has_control(aircraft) or _has_mean_line(aircraft)
        floor = CONTROL_MIN_AUTO_N_CHORD if needs_resolution else DEFAULT_N_CHORD
        if ground is None and condition.h is None:
            return floor
        # Refuse an oversized minimum mesh before the ground probe.
        _check_lattice_size(aircraft, settings, floor)
        # In ground effect a chordwise panel should not be longer than the gap.
        # The gap comes from the geometry of the solve: the mean line of
        # sections with a shape and the deflected controls.
        probe = ground_probe_lattice(aircraft, settings, chordwise=True, fingerprint=fingerprint)
        rp = aircraft.moment_reference() if ref_point is None else ref_point
        gp = ground if ground is not None else ground_plane_from_condition(probe, condition, rp)
        h_min = float(np.min(gp.height(probe.all_points())))
        if aircraft.bodies:
            from ventorum.bodies.clearance import probe_gap

            h_min = probe_gap(probe, gp, h_min)
        if h_min <= 0.0:
            return floor  # the strike is reported later
        n = int(np.ceil(float(np.max(probe.chord)) / h_min))
        return int(np.clip(n, floor, MAX_AUTO_N_CHORD))

    def build(
        self,
        aircraft: Aircraft,
        settings: SolverSettings,
        condition: FlightCondition,
        ground: GroundPlane | None = None,
        ref_point: np.ndarray | None = None,
        fingerprint: object = None,
    ) -> VortexLattice:
        """Build the vortex lattice of the aircraft for this solver.

        The arguments are the same as for :meth:`resolve_n_chord`;
        *fingerprint* is the surfaces fingerprint if the caller computed it.
        When the aircraft has bodies, the solver keeps a copy with this
        lattice for :meth:`solve_lattice` and :meth:`solve_batch`.
        """
        n_chord = self.resolve_n_chord(aircraft, settings, condition, ground, ref_point,
                                       fingerprint=fingerprint)
        chord_spacing = getattr(settings, "chord_spacing", "uniform")
        # The lattice depends only on the geometry and the mesh settings: reuse
        # it for repeated solves (see ventorum.geometry.lattice_cache).
        key = lattice_cache.lattice_key(aircraft, settings, self.collocation, n_chord, chord_spacing,
                                        fingerprint=fingerprint)
        lattice = lattice_cache.get_or_build(key, lambda: build_lattice(
            aircraft, settings, collocation=self.collocation,
            n_chord=n_chord, chord_spacing=chord_spacing,
        ))
        # The memory limit can be lower now than when the lattice was cached.
        # The ground plane is the one of the solve (condition.h with its bank).
        # The GPU path checks the device memory itself (host_only).
        low_memory = _nonlinear_low_memory(settings, self.name)
        if not low_memory:
            # Before the body binding, the path of a body in ground effect is
            # not known: the warning then does not name the low-memory option.
            memory_ground = _memory_ground(lattice, condition, ground, ref_point)
            check_solve_memory(
                _unknown_count(lattice, condition, memory_ground, settings), self.name,
                full_tensor=self.name == "nonlinear" and bool(aircraft.bodies) and memory_ground is not None,
                host_only=True)
        if aircraft.bodies:
            from ventorum.bodies.lattice import bind_bodies

            bind_bodies(lattice, aircraft)
        if low_memory:
            # The bound body model tells if a washed tail in ground effect
            # builds the full velocity tensor (see _full_tensor_case).
            memory_ground = _memory_ground(lattice, condition, ground, ref_point)
            check_solve_memory(
                _unknown_count(lattice, condition, memory_ground, settings), self.name,
                low_memory=True, full_tensor=_full_tensor_case(lattice, memory_ground), host_only=True)
        if ground is not None or condition.h is not None:
            # The ground clearance rule uses the base grid. A fitted hinge
            # row can make a chord panel longer than the gap allows.
            growth = fitted_panel_growth(lattice, chord_spacing)
            if growth > FITTED_GROUND_PANEL_MAX:
                warnings.warn(
                    f"In ground effect, a fitted chord panel is {growth:.3g} times the longest base panel "
                    f"(n_chord = {lattice.n_chord}). The chordwise count of the ground clearance rule does "
                    "not include this. Use a larger n_chord.", RuntimeWarning, stacklevel=3)
        return lattice

    # ------------------------------------------------------------------ solve
    def solve_circulation(
        self,
        lattice: VortexLattice,
        condition: FlightCondition,
        settings: SolverSettings,
        ground: GroundPlane | None,
        wake_dir: np.ndarray | None = None,
        gamma0: np.ndarray | None = None,
        ref_point: np.ndarray | None = None,
    ):
        """Return ``(gamma_panel, alpha_eff_strip or None, SolveInfo)``.

        *gamma0* is a start value (used by the nonlinear solver in sweeps).
        *ref_point* [m] is the moment reference point, the centre of the
        body rates of *condition* (the origin if None).
        """
        raise NotImplementedError

    def solve_lattice(
        self,
        lattice: VortexLattice,
        condition: FlightCondition,
        settings: SolverSettings,
        S_ref: float,
        b_ref: float,
        c_ref: float,
        ground: GroundPlane | None = None,
        ref_point: np.ndarray | None = None,
        gamma0: np.ndarray | None = None,
        main_surface: int = 0,
    ) -> SolverResult:
        """Solve a lattice that is already built.

        *ref_point* is the moment reference point and, for ``condition.h``,
        the point whose height is ``h`` (the origin if None). *main_surface*
        is the index of the main surface (see
        :meth:`Aircraft.main_surface_index`), used for the panel count of
        the trust score.

        In the result, ``totals.CDi`` is the induced drag from the Trefftz
        plane (the reference value). ``totals.CDi_nearfield`` comes from the
        surface forces; it is a diagnostic and is not reliable on swept wings.
        """
        validate_solver_settings(settings)
        memory_ground = _memory_ground(lattice, condition, ground, ref_point)
        n_unknowns = _unknown_count(lattice, condition, memory_ground, settings)
        low_memory = _nonlinear_low_memory(settings, self.name)
        full_tensor = self.name == "nonlinear" and _full_tensor_case(lattice, memory_ground)
        with _memory_query_scope():
            check_solve_memory(n_unknowns, self.name, low_memory=low_memory, full_tensor=full_tensor,
                               host_only=True)
            with solve_threads(lattice.n_panels), memory.allocation_guard(
                    "dense lattice solve",
                    dense_work_bytes(n_unknowns, self.name, low_memory=low_memory and not full_tensor)):
                return self._solve_lattice(
                    lattice, condition, settings, S_ref, b_ref, c_ref,
                    ground=ground, ref_point=ref_point, gamma0=gamma0, main_surface=main_surface,
                )

    def _solve_lattice(
        self,
        lattice: VortexLattice,
        condition: FlightCondition,
        settings: SolverSettings,
        S_ref: float,
        b_ref: float,
        c_ref: float,
        ground: GroundPlane | None = None,
        ref_point: np.ndarray | None = None,
        gamma0: np.ndarray | None = None,
        main_surface: int = 0,
    ) -> SolverResult:
        t0 = time.perf_counter()
        gpu_results, gpu_reason = self._gpu_batch(
            lattice, [condition], settings, S_ref, b_ref, c_ref, ref_point,
            main_surface, False, t0, gamma0=gamma0,
            grounds=None if ground is None else [ground],
            return_reason=True,
        )
        if gpu_results is not None:
            return _report_condition(gpu_results, None, settings)[0]
        setup = self._case_setup(lattice, condition, settings, c_ref, ground, ref_point)
        return self._solve_prepared(lattice, condition, settings, S_ref, b_ref, c_ref, ref_point,
                                    gamma0, main_surface, setup, t0, gpu_reason)

    def _solve_prepared(self, lattice, condition, settings, S_ref, b_ref, c_ref, ref_point,
                        gamma0, main_surface, setup, t0, gpu_reason):
        """Solve one checked CPU case with its own image plane and body onset."""
        ground, h_min, notes, wd = setup
        model = lattice.geom_cache.get("body_model")
        if model is not None:
            from ventorum.bodies import aerodynamics as _body_aero

            _body_aero.reset_tenuon_run()
        case = lattice
        if model is not None and ground is not None:
            from ventorum.bodies.coupling import case_lattice, ground_circulation

            # Use the image for circulation and loads only. Keep the
            # lattice in the result reusable for a direct free-air solve.
            case = case_lattice(lattice, ground)
            gamma, alpha_eff, info = ground_circulation(
                self, case, condition, settings, ground, wd, gamma0, ref_point)
        else:
            gamma, alpha_eff, info = self.solve_circulation(lattice, condition, settings, ground, wd, gamma0=gamma0,
                                                            ref_point=ref_point)
        loads = compute_loads(
            case, gamma, condition, S_ref, b_ref, c_ref,
            ground=ground, ref_point=ref_point, alpha_eff_strip=alpha_eff, wake_dir=wd,
            v_control=getattr(info, "v_control", None), section_speed=getattr(info, "section_speed", None),
        )
        res = self._case_result(
            lattice, condition, loads, info, gamma, ground, h_min, notes, wd,
            b_ref, c_ref, main_surface, t0, ref_point=ref_point,
            dispatch=_cpu_dispatch(lattice.n_panels, 1, gpu_reason,
                                    bodies="body_model" in lattice.geom_cache),
        )
        return _out_of_memory_note(_report_condition([res], [info], settings), gpu_reason)[0]

    def _case_setup(
        self,
        lattice: VortexLattice,
        condition: FlightCondition,
        settings: SolverSettings,
        c_ref: float,
        ground: GroundPlane | None,
        ref_point: np.ndarray | None,
    ) -> tuple[GroundPlane | None, float | None, list[str], np.ndarray]:
        """Return the ground plane, the smallest ground clearance [m], the notes and the wake direction of one case.

        Raises the errors of the validity checks (ground strike, lifting line
        too near the ground, a Mach number at or above 0.7, a Mach number in
        ground effect). Every solve path (single case, sweep, batch,
        CPU and GPU) passes here, so the flight condition of each case is
        checked here: :func:`ventorum.utils.validation.check_flight_condition_values`
        refuses for example a zero or negative ``V_inf`` with
        :class:`~ventorum.core.errors.InputError` (a ValueError). It
        gives no warnings, so a condition that an entry point has checked
        already does not give its warnings again. A sweep that has checked
        its cases already (:func:`ventorum.utils.validation.checked_conditions`)
        does not check them again here.
        """
        if not condition_is_checked(condition):
            check_flight_condition_values(condition)
        model = lattice.geom_cache.get("body_model")
        if ground is None and condition.h is not None:
            ground = ground_plane_from_condition(lattice, condition, ref_point)
        if getattr(condition, "mach", None) is not None and condition.mach > 0.0:
            if self.collocation == "llt":
                raise ValidityError(
                    f"Lifting-line solver '{self.name}' does not support compressibility (mach > 0). Use solver='vlm'."
                )
            if ground is not None or condition.h is not None:
                raise ValidityError(
                    "Compressibility correction (mach > 0) is not supported in ground effect."
                )
        h_min = check_ground_clearance(lattice, ground)
        if model is not None and ground is not None:
            from ventorum.bodies import check_body_clearance

            for body in model.bodies:
                h_min = min(h_min, check_body_clearance(body, ground))
        hc = None
        if self.collocation == "llt" and h_min is not None:
            hc = h_min / _ground_chord(lattice)
            if hc < LLT_GE_MIN_H_OVER_C:
                raise ValidityError(
                    f"Lifting-line solver '{self.name}' is not valid in ground effect below "
                    f"h_min/c = {LLT_GE_MIN_H_OVER_C} (here {hc:.3f}). Use solver='vlm'."
                )
        notes: list[str] = list(lattice.join_warnings)
        if model is not None:
            notes.extend(model.warnings)
            notes.extend(model.field_notes(condition, ground))
        # The mesh warnings (build_lattice issues them, and the lattice cache
        # again on a cached lattice) are notes of the trust score too.
        notes += [m for m in getattr(lattice, "mesh_warnings", ()) if m not in notes]
        if ground is not None and lattice.camber_fallback:
            notes.append(_CAMBER_GROUND_NOTE)
        if (self.collocation == "vlm" and getattr(settings, "fixed_control_points", False)
                and not lattice.fixed_control_points):
            notes.append(FIXED_POINTS_ONE_ROW_NOTE)
        # A deflected control in chordwise mode with fewer panels than the
        # automatic minimum (only a count that the user set can be below it).
        if (self.collocation == "vlm" and 2 <= lattice.n_chord < CONTROL_MIN_AUTO_N_CHORD
                and any(info["mode"] == "chordwise" and info["deflection_rad"] != 0.0
                        for info in lattice.control_info)):
            notes.append(control_chord_note(lattice.n_chord))
        if hc is not None and hc < LLT_GE_WARN_H_OVER_C:
            notes.append(_lifting_line_ground_note(self.name, hc, not np.all(_llt_weissinger_mask(lattice))))
        # Without body rates there is no rotation velocity: do not stack the points.
        w_rot = rotation_velocity(condition, lattice.all_points(), ref_point) if has_rates(condition) else None
        if w_rot is not None:
            w_max = float(np.max(np.linalg.norm(w_rot, axis=1))) / float(condition.V_inf)
            if w_max > LARGE_ROTATION_FRACTION:
                notes.append(
                    f"Body rates: the rotation speed reaches {w_max:.3f} V_inf on the geometry (above "
                    f"{LARGE_ROTATION_FRACTION:g}). The quasi-steady model keeps the wake straight along the free "
                    "stream; with this rotation the real wake is a helix, so the result is less reliable."
                )
            notes.append(body_rate_note())
            if self.collocation == "vlm" and (float(condition.p) != 0.0 or float(condition.r) != 0.0):
                notes.append(tip_edge_suction_note())
        wd = wake_direction(condition, ground, getattr(settings, "wake_alignment", "freestream"))
        if self.collocation == "vlm":
            # Keep the note with this case and its actual wake direction.
            # The CPU and GPU share this setup. Other cases share only the lattice.
            if _may_have_inflow_edge(lattice, wd):
                try:
                    vortex._check_wake_outflow(lattice.te_left, lattice.te_right, wd, lattice.normal, lattice.strip_surface)
                except ValidityError:
                    notes.append(_WAKE_FOLD_NOTE)
            note = _wake_core_warning(lattice, wd)
            if note is not None:
                notes.append(note)
        return ground, h_min, notes, wd

    @staticmethod
    def _cached(lattice: VortexLattice, key, compute):
        """Return the lattice-only value *key* from ``lattice.geom_cache``; compute it on the first use."""
        cache = lattice.geom_cache
        if key not in cache:
            # A None value is cached too (for example no polar limits for linear airfoils).
            cache[key] = compute()
        return cache[key]

    def _case_constants(self, lattice: VortexLattice, main_surface: int) -> dict:
        """Return the values of :meth:`_case_result` that depend only on the lattice geometry.

        A batch computes them once per lattice (``lattice.geom_cache``). The
        keys are ``sweep_deg`` (mean quarter-chord sweep of the main surface [deg]),
        ``max_sweep_rad`` (the same [rad]), ``sweep_note`` (the lifting-line
        sweep note, or None), ``polar_heights`` (the ground heights of the
        section polars, or None), ``polar_single`` (True for each strip whose
        ground polar loses its image in the linear lifting line, or None),
        ``polar_flat`` (the result of :func:`_polars_without_slope` for the
        lifting lines, or None),
        ``convergence`` (the warnings, then the notes
        of :func:`lattice_convergence_notes`), ``quiet`` (the trust notes
        that are not run-time warnings: the convergence notes, the body-rate
        note and the tip edge suction note), ``polar_limits``,
        ``main_strip_count``, ``max_chord`` [m], ``mean_line`` (True when
        :func:`mean_line_strip_jump` applies) and ``error_inputs`` (the
        geometry inputs of the error model).
        """
        sweep_deg = quarter_chord_sweep_deg(lattice, main_surface)
        sweep_note = None
        if self.collocation == "llt" and sweep_deg > LLT_SWEEP_WARNING_DEG:
            # A marker only: the numerical lifting lines replace it with the
            # trust note of their section rule (ventorum.solvers.linear).
            sweep_note = (
                f"Lifting line with {sweep_deg:.1f} deg mean quarter-chord sweep (a tapered wing with a "
                "straight leading edge also has it). Check lift and induced drag with more strips."
            )
        conv_notes, conv_warnings = lattice_convergence_notes(lattice, self.collocation == "llt", main_surface)
        conv_notes.extend(_chordwise_notes(lattice, main_surface))
        heights = polar_ground_heights(lattice.airfoils)
        return {
            "sweep_deg": sweep_deg,
            "max_sweep_rad": np.radians(sweep_deg),
            "sweep_note": sweep_note,
            "polar_heights": heights,
            "polar_single": None if heights is None else np.array(
                [ground_polar_points(airfoil) is not None for airfoil in lattice.airfoils]),
            "polar_flat": (None if heights is None or self.collocation != "llt"
                           else _polars_without_slope(lattice)),
            "convergence": tuple(conv_warnings + conv_notes),
            "quiet": frozenset([*conv_notes, body_rate_note(), tip_edge_suction_note()]),
            "polar_limits": polar_limits(lattice.airfoils),
            "main_strip_count": main_surface_strip_count(lattice, main_surface),
            "max_chord": _ground_chord(lattice),
            "mean_line": mean_line_lattice(lattice),
            "error_inputs": lattice_error_inputs(lattice, main_surface),
        }

    @staticmethod
    def _cn_stability(totals, condition: FlightCondition, b_ref: float, c_ref: float) -> float | None:
        """Return the near-field ``Cn`` in stability axes (the axes of ``Cn_trefftz``), or None.

        None when the result has no ``Cn_trefftz`` or the reference lengths
        [m] are not positive. The value is the third row of the body to
        stability map of :func:`ventorum.core.axes.transform_moments`:
        ``Cn_s = -sin(alpha) Cl + cos(alpha) Cn``. Cl and Cn both use
        ``b_ref``, so the reference lengths cancel (see
        :mod:`ventorum.core.axes`). The closed form avoids the matrix set-up
        of ``transform_moments`` on every case of a batch.
        """
        if totals.Cn_trefftz is None or not (b_ref and c_ref and b_ref > 0.0 and c_ref > 0.0):
            return None
        a = float(condition.alpha)
        return -math.sin(a) * float(totals.Cl) + math.cos(a) * float(totals.Cn)

    def _case_result(
        self,
        lattice: VortexLattice,
        condition: FlightCondition,
        loads,
        info,
        gamma: np.ndarray,
        ground: GroundPlane | None,
        h_min: float | None,
        notes: list[str],
        wd: np.ndarray,
        b_ref: float,
        c_ref: float,
        main_surface: int,
        t0: float,
        execution_time: float | None = None,
        spanwise_stats: dict | None = None,
        ref_point: np.ndarray | None = None,
        dispatch: dict | None = None,
        _trust_inputs: dict | None = None,
    ) -> SolverResult:
        """Return the result object of one case: trust score, details and warnings.

        *ref_point* [m] is the moment reference point of the solve (the
        centre of the body rates), kept in ``details["ref_point"]`` (None is
        the origin).

        *execution_time* [s] replaces the time since *t0* when given (a
        batch gives each case its share of the batch time). *spanwise_stats*
        are the statistics of the spanwise results for the trust score, if
        the caller computed them for a batch
        (:func:`ventorum.core.trust.spanwise_stats_batch`).

        *dispatch* is the dispatch record of the solve (``details["dispatch"]``),
        made once per batch (:func:`_cpu_dispatch` on the CPU, the GPU
        pipeline on the GPU). Each case gets its own copy. None makes a CPU
        record of a single case.

        *_trust_inputs* collects the trust keyword arguments by the identity
        of each totals object. The batch sets trust after result assembly.
        None evaluates this case directly.
        """
        # The values that depend only on the lattice geometry: computed once per lattice.
        cst = self._cached(lattice, ("case_constants", self.collocation, main_surface),
                           lambda: self._case_constants(lattice, main_surface))
        sweep_deg = cst["sweep_deg"]
        if cst["sweep_note"] is not None:
            notes.append(cst["sweep_note"])
        if ground is not None and cst["polar_heights"] is not None:
            note = (_line_polar_note(lattice, ground, cst["polar_heights"], cst["polar_single"], cst["polar_flat"])
                    if self.name == "linear" else _ground_polar_note(self.name, cst["polar_heights"]))
            if note is not None:
                notes.append(note)
        onset_strips = getattr(info, "onset_speed_strips", None)
        if onset_strips is not None:
            if len(onset_strips):
                notes.append(_onset_speed_note(lattice, onset_strips))
            strip_steps = getattr(info, "strip_steps", 0)
            if strip_steps or not len(onset_strips):
                notes.append(_last_solve_note(strip_steps))
            if getattr(info, "far_from_linear", None) is not None:
                notes.append(_far_from_linear_note(info.far_from_linear))
        if getattr(info, "rule_given_up", False):
            notes.append(_RULE_GIVEN_UP_NOTE)
        # Measured mesh-convergence limits of the geometry (no penalty). The
        # notes are trust notes only; the warnings are also run-time warnings.
        quiet = cst["quiet"]
        notes += [m for m in cst["convergence"] if m not in notes]
        h_over_c = None if h_min is None else h_min / cst["max_chord"]
        totals = loads.totals
        # Tabulated section polars: compare the section results with the
        # table range and the stall of each polar (None for linear sections).
        limits = cst["polar_limits"]
        polar = None
        # The stall rules of a lifting line read the section lift on the speed |W_s| of its section relation.
        line_cl = _line_section_lift(self.name, lattice, loads.spanwise) if lattice.collocation == "llt" else None
        if limits is not None:
            cl_strip = np.empty(lattice.n_strips)
            ae_strip = np.empty(lattice.n_strips)
            for surf, sw in zip(lattice.surfaces, loads.spanwise):
                cl_strip[surf.strips] = sw.Cl
                ae_strip[surf.strips] = sw.alpha_eff
            polar = polar_stats(limits, cl_strip if line_cl is None else line_cl, ae_strip)
        if spanwise_stats is None:
            spanwise_stats = lattice_spanwise_stats(lattice, loads.spanwise)
        if line_cl is not None:
            spanwise_stats = _line_spanwise_stats(spanwise_stats, lattice, loads.spanwise, line_cl)
        margin = _section_margin(lattice, condition, ground, wd, ref_point)
        inflow = _inflow_wake_load(lattice, loads.spanwise, wd)
        if inflow is not None and inflow["rating"] == "LOW":
            notes.append(_INFLOW_EDGE_NOTE)
        trust_inputs = dict(
            AR=lattice.geom_cache.get("main_aspect_ratio", totals.AR),
            surfaces=None,
            condition=condition,
            spanwise_list=loads.spanwise,
            CL=totals.CL,
            CDi=totals.CDi,
            CD_total=totals.CD_total,
            converged=info.converged,
            n_panels=cst["main_strip_count"],
            max_sweep_rad=cst["max_sweep_rad"],
            solver_type=self.name,
            h_over_c=h_over_c,
            n_chord=lattice.n_chord,
            notes=notes,
            spanwise_stats=spanwise_stats,
            polar=polar,
            CDp=totals.CDp,
            Cl=totals.Cl,
            Cm=totals.Cm,
            Cn=totals.Cn,
            CY=totals.CY,
            CY_farfield=totals.CY_farfield,
            Cn_stability=self._cn_stability(totals, condition, b_ref, c_ref),
            Cn_trefftz=totals.Cn_trefftz,
            te_clearance=trailing_edge_clearance(lattice, ground),
            mean_line_jump=mean_line_strip_jump(lattice, loads.spanwise) if cst["mean_line"] else None,
            condition_number=getattr(info, "condition_number", None),
            section_feedback_margin=margin,
            # Body rates raise the local onset speed; the Mach rule uses the largest one.
            local_speed_max=(max_onset_speed(lattice, condition, ref_point)
                             if has_rates(condition) else None),
            **cst["error_inputs"],
        )
        evaluate = evaluate_aerodynamic_trust
        thick = _thick_wing_input(lattice, ground, h_over_c, totals, b_ref) if self.collocation == "vlm" else None
        # The public trust entry does not take these inputs.
        if thick is not None:
            trust_inputs["thick_wing"] = thick
            evaluate = _evaluate_aerodynamic_trust_case
        if inflow is not None:
            trust_inputs["inflow_wake"] = inflow
            evaluate = _evaluate_aerodynamic_trust_case
        slit = _joint_slit_error(lattice, gamma)
        if slit:
            trust_inputs["joint_slit"] = slit
            evaluate = _evaluate_aerodynamic_trust_case
        near = _near_field_input(near_field_shares(lattice, condition, loads), trust_inputs["AR"], h_over_c)
        if near is not None:
            trust_inputs["near_field"] = near
            evaluate = _evaluate_aerodynamic_trust_case
        if _trust_inputs is None:
            totals.trust = evaluate(**trust_inputs)
        else:
            _trust_inputs[id(totals)] = trust_inputs
        res = SolverResult(
            spanwise=loads.spanwise,
            totals=totals,
            solver_type=self.name,
            converged=info.converged,
            iterations=info.iterations,
            residual_history=list(info.residual_history),
            condition=condition,
            execution_time=(time.perf_counter() - t0) if execution_time is None else execution_time,
            symmetry_used=info.symmetric,
            b_ref=float(b_ref),
            c_ref=float(c_ref),
        )
        if dispatch is None:
            dispatch = _cpu_dispatch(lattice.n_panels, 1, None,
                                     bodies="body_model" in lattice.geom_cache)
        # Kept for advanced use (plots, diagnostics, ground-effect post-processing).
        res.details = {
            "lattice": lattice,
            "loads": loads,
            "ground": ground,
            "h_min": h_min,
            "sweep_deg": sweep_deg,
            "notes": notes,
            "gamma": gamma,
            "wake_dir": wd,
            "ref_point": None if ref_point is None else np.asarray(ref_point, dtype=float),
            "dispatch": {**dispatch, "backends": dict(dispatch["backends"])},
        }
        if "body_loads" in loads.extras:
            for key in ("body_loads", "body_induced_loads"):
                if key in loads.extras:
                    res.details[key] = loads.extras[key]
            # Report the selection separately from the trust warnings.
            res.details["notes"] = [*notes, lattice.geom_cache["body_model"].wash_note]
        if margin is not None:
            res.details["section_feedback_margin"] = margin
        if onset_strips is not None:
            res.details["onset_speed_strips"] = onset_strips
        mesh = getattr(lattice, "mesh_warnings", ())
        for msg in notes:
            if (msg in (_CAMBER_GROUND_NOTE, _CAMBER_JOINT_NOTE, _CAMBER_MISMATCH_NOTE, _INFLOW_EDGE_NOTE, _WAKE_FOLD_NOTE)
                    or msg in quiet
                    or msg.startswith((_WAKE_CORE_PREFIX, _BODY_FIELD_PREFIX, _ONSET_SPEED_PREFIX, _LAST_SOLVE_PREFIX))):
                continue  # This is a result trust note, not a run-time warning.
            if msg in mesh:
                continue  # Issued by build_lattice or by the lattice cache.
            warnings.warn(msg, RuntimeWarning, stacklevel=4)
        return res

    def solve(
        self,
        aircraft: Aircraft | LiftingSurface,
        condition: FlightCondition,
        settings: SolverSettings,
        *,
        ground: GroundPlane | None = None,
        ref_point: np.ndarray | None = None,
        _condition_checked: bool = False,
    ) -> SolverResult:
        """Solve one flight condition.

        The flight condition gets the same check as in
        :func:`ventorum.analyze` (:func:`ventorum.utils.validation.validate_flight_condition`):
        for example V_inf below the minimum speed raises ValueError with
        the same text. :meth:`solve_sweep`, :meth:`solve_batch` and
        :meth:`solve_lattice` refuse the same values (without the
        warnings of the check).

        Parameters
        ----------
        aircraft : Aircraft or LiftingSurface
            Geometry definition.
        condition : FlightCondition
            Free-stream conditions.
        settings : SolverSettings
            Discretisation and convergence parameters.
        ground : GroundPlane or None, optional
            Ground plane. If None, ``condition.h`` sets the ground.
        ref_point : numpy.ndarray or None, optional
            Moment reference point [m], shape (3,). If None, the aircraft
            reference point is used.
        _condition_checked : bool, optional
            Internal: True when the caller has checked *condition* already
            (:func:`ventorum.analyze`), so the check and its warnings are
            not repeated.

        Returns
        -------
        SolverResult
            Spanwise and integrated results.

        Raises
        ------
        ValueError
            The flight condition is not valid.
        """
        validate_solver_settings(settings)
        if not _condition_checked:
            validate_flight_condition(condition)
        aircraft = as_aircraft(aircraft)
        validate_aircraft(aircraft)
        # The main surface and the automatic reference values depend only on
        # the surfaces: computed once per geometry (same fingerprint as the
        # lattice cache).
        fp = lattice_cache.surfaces_fingerprint(aircraft)
        geo = lattice_cache.geometry_info(fp, aircraft)
        aircraft.compute_reference_values(auto=geo["auto_ref"])
        rp = aircraft.moment_reference() if ref_point is None else np.asarray(ref_point, dtype=float)
        with _memory_query_scope():
            lattice = self.build(aircraft, settings, condition, ground, rp, fingerprint=fp)
            # This entry point or analyze already checked the condition.
            # Share that check with case setup and loads as in a sweep.
            with checked_conditions((condition,)):
                return self.solve_lattice(
                    lattice, condition, settings,
                    aircraft.S_ref, aircraft.b_ref, aircraft.c_ref,
                    ground=ground, ref_point=rp, main_surface=geo["main"],
                )

    def solve_sweep(
        self,
        aircraft: Aircraft | LiftingSurface,
        condition: FlightCondition,
        settings: SolverSettings,
        alpha_range: np.ndarray,
        ref_point: np.ndarray | None = None,
    ) -> list[SolverResult]:
        """Angle-of-attack sweep.

        The angles are solved in batches (see :meth:`solve_batch`). The
        lifting-line solvers solve all angles as one batch, and each angle
        gets the same result as a single solve; the nonlinear solver starts
        each angle from the circulation of the previous one out of ground
        effect (continuation), which helps near the maximum lift. The vortex
        lattice out of ground effect solves all angles as one batch and keeps
        the influence of the bound vortices and the chordwise legs between
        the angles. In ground effect, when ``settings.n_chord`` is automatic,
        all angles use one chordwise count: the count of the angle with the
        smallest gap to the ground. Each angle then gets the same result as
        a single solve with that ``n_chord``.

        Each condition of the sweep gets the error checks of
        :func:`ventorum.utils.validation.check_flight_condition_values`
        (ValueError, for example for a zero or negative ``V_inf``) before
        the lattice is built.
        """
        validate_solver_settings(settings)
        aircraft = as_aircraft(aircraft)
        validate_aircraft(aircraft)
        alphas = np.asarray(alpha_range, dtype=float)
        conds = [dataclasses.replace(condition, alpha=float(a)) for a in alphas]
        check_alpha_sweep_values(condition, alphas)
        # The cases are checked: the solve does not check them again for each case.
        with checked_conditions(conds), _memory_query_scope():
            return self._solve_sweep_checked(aircraft, condition, settings, conds, ref_point)

    def _solve_sweep_checked(
        self,
        aircraft: Aircraft,
        condition: FlightCondition,
        settings: SolverSettings,
        conds: list[FlightCondition],
        ref_point: np.ndarray | None,
    ) -> list[SolverResult]:
        """Solve the checked cases *conds* of :meth:`solve_sweep` (see there)."""
        aircraft.compute_reference_values()
        rp = aircraft.moment_reference() if ref_point is None else np.asarray(ref_point, dtype=float)
        S, b, c = aircraft.S_ref, aircraft.b_ref, aircraft.c_ref
        main = aircraft.main_surface_index()
        if self.collocation == "llt":
            # The lifting-line lattice does not depend on the attitude (one
            # chordwise panel), also in ground effect.
            lattice = self.build(aircraft, settings, condition, None, rp)
            return self.solve_batch(lattice, conds, settings, S, b, c, ref_point=rp, main_surface=main,
                                    continuation=condition.h is None)
        if condition.h is None:
            # Vortex lattice out of ground effect: one lattice for all angles.
            # The bound vortices and the chordwise legs do not change with the
            # angle of attack: their influence is computed once (kernel cache).
            # The sweep owns the kernel cache: the results keep the lattice,
            # but not the cache (see ventorum.aero.vortex.kernel_cache_scope).
            # The loads velocity tensor of the cache pays only when more than
            # one case reads it, so a sweep of one angle does not keep it
            # (ventorum.aero.vortex._tensor_cache_policy).
            lattice = self.build(aircraft, settings, condition, None, rp)
            with kernel_cache_scope(lattice), _tensor_cache_policy(len(conds) > 1):
                return self.solve_batch(lattice, conds, settings, S, b, c, ref_point=rp, main_surface=main)
        # In ground effect the automatic chordwise count depends on the
        # attitude. All angles use the count of the angle with the smallest
        # gap to the ground (the largest count), so that the results of the
        # sweep (and differences between them) do not contain a mesh change.
        if settings.n_chord is None:
            settings = settings.clone()
            settings.n_chord = max(self.resolve_n_chord(aircraft, settings, cond, None, rp)
                                   for cond in conds)
        lattice = self.build(aircraft, settings, condition, None, rp)
        return self.solve_batch(lattice, conds, settings, S, b, c, ref_point=rp, main_surface=main)

    def solve_batch(
        self,
        lattice: VortexLattice,
        conditions: list[FlightCondition],
        settings: SolverSettings,
        S_ref: float,
        b_ref: float,
        c_ref: float,
        ref_point: np.ndarray | None = None,
        main_surface: int = 0,
        continuation: bool = True,
        grounds: list[GroundPlane | None] | None = None,
        _cpu_only: bool = False,
        _cpu_reason: str | None = None,
    ) -> list[SolverResult]:
        """Solve several flight conditions on one lattice that is already built.

        The cases are solved together where the solver allows it
        (:meth:`solve_circulation_batch`), and the loads of all cases are
        computed together (:func:`ventorum.aero.loads.compute_loads_batch`).
        Each case gets the result of :meth:`solve_lattice` for that case;
        with *continuation*, a case starts from the converged circulation of
        the case before it (used by the nonlinear solver). The lifting-line
        solvers give the same bits as :meth:`solve_lattice`.

        The vortex lattice computes the influence of the bound vortices and
        the chordwise legs (the part that does not change with the wake
        direction) once for the free-air cases of each unknown map. When
        *lattice* has no kernel cache, the batch uses a cache of its own on a
        shallow copy of *lattice* (see
        :func:`ventorum.aero.vortex.kernel_cache_scope`): the lattice of the
        caller does not change, and the results do not keep the cache. These
        cases agree with :meth:`solve_lattice` to round-off, because the fixed
        part and the wake part are added in a different order. A lattice
        that has a kernel cache (for example in a sweep) keeps it, and the
        batch uses it.
        The ground plane of each case comes from ``condition.h``, or from
        *grounds* (one plane or None per case, the explicit ground of
        :meth:`solve`) when it is given.

        The private flag *_cpu_only* skips the GPU check. The CPU branch does
        not read or change the device setting of :mod:`ventorum.gpu`, so a
        caller that must stay on the CPU (for example the ground-effect
        sweeps) can use it from several threads at the same time. The flag
        keeps the CPU branch in this method, so the warnings of the solve
        point to the same caller frame on both paths. The private
        *_cpu_reason* is the reason of the CPU path that the caller found
        (for example the reason of :func:`ventorum.gpu.use_gpu`); it goes
        into the dispatch record. None gives ``"caller requested cpu only"``.

        Returns
        -------
        list of SolverResult
            One result per condition, in order. ``execution_time`` is the
            share of each case in the batch time.
        """
        t0 = time.perf_counter()
        validate_solver_settings(settings)
        if not conditions:
            return []
        with _memory_query_scope():
            explicit = [None] * len(conditions) if grounds is None else list(grounds)
            # The ground plane is the one of the solve (condition.h with its bank).
            check_solve_memory(
                _batch_unknown_count(lattice, conditions, explicit, settings, ref_point),
                self.name, batch=True, low_memory=_nonlinear_low_memory(settings, self.name),
                full_tensor=self.name == "nonlinear" and _full_tensor_batch(lattice, conditions, explicit,
                                                                            ref_point),
                host_only=True)
            gpu_reason = None
            if not _cpu_only:
                gpu_results, gpu_reason = self._gpu_batch(
                    lattice, conditions, settings, S_ref, b_ref, c_ref, ref_point,
                    main_surface, continuation, t0, grounds=grounds, return_reason=True,
                )
                if gpu_results is not None:
                    return _report_condition(gpu_results, None, settings)
            else:
                gpu_reason = _cpu_reason or "caller requested cpu only"
            with solve_threads(lattice.n_panels, batch=len(conditions), family=self.name):
                setups = [self._case_setup(lattice, c, settings, c_ref, g, ref_point) for c, g in zip(conditions, explicit)]
                grounds = [st[0] for st in setups]
                model = lattice.geom_cache.get("body_model")
                if model is not None:
                    from ventorum.bodies import aerodynamics as _body_aero

                    _body_aero.reset_tenuon_run()
                if model is not None and (model.ground is not None or any(g is not None for g in grounds)):
                    # The same condition can occur with different explicit planes.
                    # Bind the image for both the circulation and the force points.
                    results = []
                    previous = None
                    for condition, setup in zip(conditions, setups):
                        case = self._solve_prepared(lattice, condition, settings, S_ref, b_ref, c_ref, ref_point,
                                                    previous, main_surface, setup, time.perf_counter(), gpu_reason)
                        results.append(case)
                        previous = _result_start(case) if continuation else None
                    return results
                wds = np.array([st[3] for st in setups], dtype=float).reshape(len(conditions), 3)
                # The record names the kernels that ran as one batched Numba call.
                with _batch_lattice(self.collocation, lattice, grounds) as work, _batch_kernel_record() as batched:
                    with memory.allocation_guard("dense lattice batch", 8 * lattice.n_panels**2 * len(conditions)):
                        sols = self.solve_circulation_batch(work, conditions, settings, grounds, wds, continuation,
                                                            ref_point=ref_point)
                    gammas = np.array([g for g, _, _ in sols], dtype=float)
                    alpha_effs = None if any(a is None for _, a, _ in sols) else np.array([a for _, a, _ in sols])
                    vcs = [getattr(info, "v_control", None) for _, _, info in sols]
                    loads = compute_loads_batch(
                        work, gammas, conditions, S_ref, b_ref, c_ref, grounds=grounds, ref_point=ref_point,
                        alpha_eff_strips=alpha_effs, wake_dirs=wds,
                        v_controls=None if any(v is None for v in vcs) else np.array(vcs),
                        section_speeds=[getattr(info, "section_speed", None) for _, _, info in sols],
                    )
                dispatch = _cpu_dispatch(lattice.n_panels, len(conditions), gpu_reason, self.name, batched,
                                         bodies="body_model" in lattice.geom_cache)
                share = (time.perf_counter() - t0) / len(conditions)
                stats = _batch_spanwise_stats(lattice, loads)
                trust_batch = _TrustBatch(self)
                results = [
                    trust_batch._case_result(
                        lattice, cond, ld, info, g, st[0], st[1], st[2], st[3], b_ref, c_ref, main_surface,
                        t0, execution_time=share, spanwise_stats=sw_stats, ref_point=ref_point, dispatch=dispatch,
                    )
                    for cond, ld, (g, _, info), st, sw_stats in zip(conditions, loads, sols, setups, stats)
                ]
                trust_batch.finish(results)
                return _out_of_memory_note(_report_condition(results, [info for _, _, info in sols], settings),
                                           gpu_reason)

    def _gpu_batch(
        self,
        lattice,
        conditions,
        settings,
        S_ref,
        b_ref,
        c_ref,
        ref_point,
        main_surface,
        continuation,
        t0,
        gamma0=None,
        grounds=None,
        return_reason: bool = False,
    ) -> tuple[list[SolverResult] | None, str] | list[SolverResult] | None:
        """Solve the cases with the GPU pipelines, or return None (CPU path).

        See :mod:`ventorum.gpu`: the device setting and the size of the solve
        select the GPU; unsupported cases return None.

        Parameters
        ----------
        return_reason : bool, optional
            If False (default), return only the results (or None). If True,
            return the tuple ``(results, reason)``. The other parameters are
            those of :meth:`solve_batch`.

        Returns
        -------
        results : list of SolverResult or None
            One result per condition, or None for the CPU path. This is the
            only return value when *return_reason* is False.
        reason : str
            One plain sentence that gives the reason of the GPU decision or
            of the fallback (see :func:`ventorum.gpu.pipeline.solve_batch`).
            Returned only when *return_reason* is True.
        """
        from ventorum import gpu

        if gpu.get_device() == "cpu":
            return (None, gpu._REASON_DEVICE_CPU) if return_reason else None
        from ventorum.gpu.pipeline import solve_batch as gpu_solve_batch

        trust_batch = _TrustBatch(self) if len(conditions) > 1 else None
        outcome = gpu_solve_batch(
            self if trust_batch is None else trust_batch,
            lattice,
            conditions,
            settings,
            S_ref,
            b_ref,
            c_ref,
            ref_point,
            main_surface,
            continuation,
            t0,
            gamma0=gamma0,
            grounds=grounds,
            return_reason=return_reason,
        )
        results = outcome[0] if return_reason else outcome
        if trust_batch is not None and results is not None:
            trust_batch.finish(results)
        return outcome

    def solve_circulation_batch(
        self,
        lattice: VortexLattice,
        conditions: list[FlightCondition],
        settings: SolverSettings,
        grounds: list[GroundPlane | None],
        wake_dirs: np.ndarray,
        continuation: bool = True,
        ref_point: np.ndarray | None = None,
    ) -> list[tuple]:
        """Return ``(gamma_panel, alpha_eff_strip or None, SolveInfo)`` for each case.

        The default solves the cases one by one with :meth:`solve_circulation`.
        With *continuation*, a case starts from the converged circulation of
        the case before it. *ref_point* [m] is the centre of the body rates.
        """
        out = []
        g_prev = None
        for cond, ground, wd in zip(conditions, grounds, wake_dirs):
            sol = self.solve_circulation(lattice, cond, settings, ground, wd,
                                         gamma0=g_prev if continuation else None, ref_point=ref_point)
            g_prev = _next_start(sol[2], sol[0])
            out.append(sol)
        return out


#: Note of a GPU result when ``SolverSettings.report_condition`` is True.
CONDITION_GPU_NOTE = (
    "Condition number: the estimate (settings.report_condition) is CPU-only. The GPU pipelines do not "
    "give it, so details['condition_number'] is None. Select the CPU device to get the estimate."
)


def _report_condition(results: list[SolverResult], infos: list | None, settings: SolverSettings) -> list[SolverResult]:
    """Add the condition estimate to the details of the results when the settings ask for it.

    Nothing changes when ``settings.report_condition`` is False. Otherwise
    ``details["condition_number"]`` of each result gets
    ``SolveInfo.condition_number`` of its case (None for a solver that does
    not give it). *infos* None marks the results of a GPU pipeline: the
    value is None and ``details["notes"]`` gets ``CONDITION_GPU_NOTE``.
    """
    if not getattr(settings, "report_condition", False):
        return results
    for k, res in enumerate(results):
        if infos is None:
            res.details["condition_number"] = None
            notes = res.details.setdefault("notes", [])
            if CONDITION_GPU_NOTE not in notes:
                notes.append(CONDITION_GPU_NOTE)
        else:
            res.details["condition_number"] = getattr(infos[k], "condition_number", None)
    return results


def assemble_system_matrix(
    aircraft: Aircraft | LiftingSurface,
    condition: FlightCondition,
    settings: SolverSettings,
) -> np.ndarray:
    """Return the linear-system matrix that the selected solver uses (for conditioning checks).

    The Fourier solver and the nonlinear lifting line report the matrix of the
    linear lifting line (the start of the Newton iteration).
    The panel3d solver has no matrix builder for these inputs and raises
    :class:`~ventorum.core.errors.ValidityError`.
    """
    from ventorum.solvers.core import assemble_llt_linear, assemble_vlm
    from ventorum.solvers.factory import resolve_solver_type

    aircraft = as_aircraft(aircraft)
    aircraft.compute_reference_values()
    canonical = resolve_solver_type(settings.solver_type)
    if aircraft.bodies:
        from ventorum.bodies import check_body_support

        check_body_support(aircraft, canonical)
    if canonical == "panel3d":
        raise ValidityError(
            "The panel3d system matrix is not available through assemble_system_matrix. "
            "The panel3d solver has no matrix builder for an aircraft and flight condition."
        )
    collocation = "vlm" if canonical == "vlm" else "llt"
    if collocation == "vlm":
        from ventorum.solvers.horseshoe import VortexLatticeSolver
        lattice = VortexLatticeSolver().build(aircraft, settings, condition)
    else:
        lattice = build_lattice(aircraft, settings, collocation="llt")
        if aircraft.bodies:
            from ventorum.bodies.lattice import bind_bodies

            bind_bodies(lattice, aircraft)
    ground = ground_plane_from_condition(lattice, condition, aircraft.moment_reference()) if condition.h is not None else None
    wd = wake_direction(condition, ground, getattr(settings, "wake_alignment", "freestream"))
    use_sym = getattr(settings, "use_symmetry", True)
    if aircraft.bodies:
        if ground is not None:
            from ventorum.bodies.coupling import ground_matrix

            return ground_matrix(lattice, condition, settings, ground, wd, aircraft.moment_reference())
        assemble = assemble_vlm if collocation == "vlm" else assemble_llt_linear
        return assemble(lattice, condition, ground, use_sym, wd, aircraft.moment_reference())[0]
    if collocation == "vlm":
        A, _, _ = assemble_vlm(lattice, condition, ground, use_sym, wd)
    else:
        A, _, _ = assemble_llt_linear(lattice, condition, ground, use_sym, wd)
    return A
