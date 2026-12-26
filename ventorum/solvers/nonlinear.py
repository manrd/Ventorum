# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Nonlinear numerical lifting line with section polars.

The strips are coupled as in the lifting line of Phillips and Snyder (2000).
The section lift comes from the section polar at the local speed and the
local angle of attack, with the induced velocity::

    R_i = 2 G_i - c_i |W_s,i| Cl_i(alpha_i) = 0
    W_i = V_inf + sum_j v_ij G_j,   alpha_i = atan2(W_i . n_i, W_i . a_s,i)
    |W_s,i|^2 = (W_i . n_i)^2 + (W_i . a_s,i)^2

The axis ``a_s,i`` lies in the plane of the strip, normal to its bound
vortex. :mod:`ventorum.aero.section_speed` defines it and gives the sources of
the relation. The system is solved by Newton's method with a backtracking
line search, starting from the linear form of the relation. Convergence is
tested on the error of the section lift coefficient
(``SolverSettings.tolerance``).

The linear lifting line (:mod:`ventorum.solvers.linear`) solves the linear form
of this relation. The two solvers agree for a linear section at small angles.

By default (``section_point="weissinger"``) the section equations use
the three-quarter-chord point of J. Weissinger (1947) on every surface.
``LLTSettings.section_point="quarter_chord"`` keeps the classical
quarter-chord line. ``"auto"`` uses Weissinger points only on surfaces
with more than 1 deg of quarter-chord sweep. See
``ventorum.solvers.linear.LLTSettings``.

The polar already includes the two-dimensional bound vortex. Remove
its velocity before the polar lookup (O. Cayon, M. Gaunaa and R. Schmehl
2023, eq. 3). The forces still act on the quarter chord.

Limitations
-----------
* Newton convergence measures the section lift error on one mesh.
  Check the change in lift and drag with the strip count.
* Past the maximum lift the solution may not be unique; the solver reports
  ``converged=False`` when Newton's method does not reach the tolerance.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np

from ventorum.aero.system import GroundPlane, UnknownMap, freestream_direction
from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, SolverResult, SolverSettings
from ventorum.core.errors import ValidityError
from ventorum.core.trust import (
    _TWO_SOLUTION_LATTICE_ABSOLUTE_LIMIT,
    _apply_two_solution_trust,
    _grade_two_solutions,
)
from ventorum.geometry.lattice import VortexLattice
from ventorum.solvers.core import (
    _LINEAR_LIFT_LIMIT,
    SolveInfo,
    _LastSolveStart,
    _linear_llt_from_blocks,
    _llt_distance_from_linear,
    _llt_onset_speed_strips,
    _llt_past_stall,
    _llt_rule_start,
    _llt_stalled_strips,
    _llt_strip_data,
    _llt_tip_stall,
    _LLTInfluenceBlocks,
    _llt_velocity_blocks,
    _next_start,
    _unknown_map,
    check_asymmetric_seed,
    linear_llt_from_tensor,
    llt_batch_chunk_size,
    llt_velocity_tensors,
    remove_polar_images,
    solve_llt_nonlinear,
)
from ventorum.solvers.linear import _NumericalLLTSolver, _section_lattice
from ventorum.solvers.lattice_base import _result_start, as_aircraft
from ventorum.utils.validation import (
    check_alpha_sweep_values,
    checked_conditions,
    validate_aircraft,
    validate_solver_settings,
)

# Smallest |CL difference| between the up and the down branch that counts as a
# hysteresis loop [-], at the default tolerance. The limit of a sweep is
# max(HYSTERESIS_CL_DIFFERENCE, 1000 * settings.tolerance): two converged
# states of the same branch, reached from different starts, agree much closer
# than this. Measured on the fold wing (16 panels, 6 to 20 deg): same-branch
# difference at most 3.1e-10, branch difference at least 0.037. Measured with V1
# (stall polar, 8 panels, 10 to 20 deg): same-branch difference 4.4e-11,
# branch difference 0.12 to 0.52. Both numbers are code settings.
HYSTERESIS_CL_DIFFERENCE = 1.0e-3
#: Smallest asymmetry measure max|G - G_mirror| / max|G| [-] of a converged
#: seeded result that counts as an asymmetric root for the two-solution trust
#: rule. A seeded start can decay to the symmetric root: on the fold wing (16
#: panels, 6 deg, seed 0.02) the asymmetry is below 1e-6, while the measured
#: asymmetric roots of the review cases are 0.22 to 0.52 on the fold wing
#: (10 to 19 deg, seed 0.1 to 0.5) and 0.019 to 0.56 with V1. The limit 1e-3
#: sits in this gap.
_ASYMMETRIC_ROOT_LIMIT = 1.0e-3


#: Largest number of times that a solve with the onset-speed rule runs again,
#: because its converged state shows more strips for the rule [-]. This is a
#: code setting.
_ONSET_SPEED_RECHECKS = 3
#: Factors of the linear solution in the restarts of a solve that does not
#: converge [-]. These are code settings.
_RESTART_SCALES = (0.85, 0.7, 0.55, 1.15)


class _SeededStart(np.ndarray):
    """Hold a seeded start of all panels [m^2/s] and the parts that the solves with the onset-speed rule need.

    The array is the seeded start of the full relation: the linear solution,
    or the state of the case before it, times the seed factor. ``factor``
    holds that factor of every panel [-], and ``continued`` is True for a
    start from the case before. ``rule_start`` is the seeded linear solution
    with the rule (:func:`ventorum.solvers.core._llt_rule_start`) when the
    start is the linear solution and the two differ, else None.
    """

    factor: np.ndarray | None = None
    continued: bool = True
    rule_start: np.ndarray | None = None


def _grown(
    lattice: VortexLattice,
    condition: FlightCondition,
    umap: UnknownMap,
    strips: np.ndarray,
    result: tuple[np.ndarray, np.ndarray, SolveInfo],
    options: dict,
) -> np.ndarray | None:
    """Return the mask with the strips that the state of *result* adds, or None.

    None also when the strips of the new mask have too much area.
    """
    more = _llt_onset_speed_strips(lattice, condition, umap, options["Vt"], result[0][umap.unknown_panels],
                                   options["ref_point"], strips, velocity=result[2].velocity)
    return None if more is None or np.array_equal(more, strips) else more


def _rechecked(
    lattice: VortexLattice,
    condition: FlightCondition,
    ground: GroundPlane | None,
    umap: UnknownMap,
    strips: np.ndarray,
    result: tuple[np.ndarray, np.ndarray, SolveInfo],
    options: dict,
) -> tuple[np.ndarray, np.ndarray, SolveInfo]:
    """Test the converged state of *result* against the onset-speed rule again.

    When a strip with the full relation meets the rule there, it joins the mask
    *strips* of the unknowns, and the solve runs again from this state, at most
    ``_ONSET_SPEED_RECHECKS`` times. The converged state before it stays when
    the new solve does not converge, or when the strips of the new mask have
    too much area. The strip steps of the result count those of all these
    solves. *options* are the other arguments of the solver.
    """
    steps = result[2].strip_steps
    for _ in range(_ONSET_SPEED_RECHECKS):
        more = _grown(lattice, condition, umap, strips, result, options)
        if more is None:
            break
        # The converged state is the start. The seed is in it already.
        again = solve_llt_nonlinear(lattice, condition, ground, gamma0=result[0],
                                    **dict(options, _onset_strips=more, asymmetric_seed=0.0))
        if not again[2].converged:
            break
        result, strips, steps = again, more, steps + again[2].strip_steps
    result[2].strip_steps = steps
    return result


def _linear_rule_start(
    lattice: VortexLattice,
    condition: FlightCondition,
    umap: UnknownMap,
    strips: np.ndarray,
    g_linear: np.ndarray,
    options: dict,
) -> np.ndarray:
    """Return the linear solution with the onset-speed rule on *strips*, of all panels [m^2/s].

    Without camber on these strips it is the linear solution *g_linear* itself.
    *options* are the arguments of the solver.
    """
    if not np.any(_llt_strip_data(lattice, umap)["alpha_L0"][strips]):
        return g_linear
    return _llt_rule_start(lattice, condition, umap, options["Vt"], strips, options["ref_point"])[umap.panel_column]


def _rule_solve(
    lattice: VortexLattice,
    condition: FlightCondition,
    ground: GroundPlane | None,
    umap: UnknownMap,
    strips: np.ndarray,
    g_linear: np.ndarray,
    g_rule: np.ndarray,
    start: np.ndarray | None,
    seed: float,
    options: dict,
) -> tuple[np.ndarray, np.ndarray, SolveInfo] | None:
    """Return the converged state of the solves with the onset-speed rule on *strips*, or None.

    The strips of the mask *strips* of the unknowns take the chordwise speed of
    their onset from the first solve on. The first solve starts from *start*
    (circulation of all panels [m^2/s], in a sweep that of the case before it),
    or from the linear solution with the same rule, *g_rule*
    (:func:`_linear_rule_start`). When it does not converge,
    the solve starts again from that linear solution and from scaled values of
    it, and then the last solve (:func:`_last_solve`, with strip steps) runs
    from *start*, from that linear solution and from *g_linear* [m^2/s] of all
    panels. A converged state is tested again (:func:`_rechecked`). *options*
    are the other arguments of the solver, and *seed* [-] is the asymmetric
    seed of the first solve and of the last solve.
    """
    kw = dict(options, _onset_strips=strips, _strip_steps=False)
    first = g_rule if start is None else np.asarray(start)
    result = solve_llt_nonlinear(lattice, condition, ground, gamma0=first, asymmetric_seed=seed, **kw)
    if not result[2].converged:
        starts = ([] if start is None else [g_rule]) + [f * g_rule for f in _RESTART_SCALES]
        for g_start in starts:
            result = solve_llt_nonlinear(lattice, condition, ground, gamma0=g_start, **kw)
            if result[2].converged:
                break
    if result[2].converged:
        return _rechecked(lattice, condition, ground, umap, strips, result, kw)
    starts = ([] if start is None else [first]) + [g_rule] + ([] if g_rule is g_linear else [g_linear])
    return _last_solve(lattice, condition, ground, umap, g_linear, starts, dict(options, asymmetric_seed=seed))


def _full_solve(
    lattice: VortexLattice,
    condition: FlightCondition,
    ground: GroundPlane | None,
    umap: UnknownMap,
    g_linear: np.ndarray,
    gamma0: np.ndarray | None,
    last_start: np.ndarray | None,
    seed: float,
    options: dict,
    first_result: tuple[np.ndarray, np.ndarray, SolveInfo] | None = None,
) -> tuple[np.ndarray, np.ndarray, SolveInfo]:
    """Solve with the full section relation, and with the last solve when no start converges.

    The first solve starts from *gamma0* [m^2/s] or from the linear solution
    *g_linear* [m^2/s] of all panels. When it does not converge, the solve starts
    again from the linear solution (if *gamma0* was given) and from scaled values
    of it, and keeps the result with the smallest finite residual. Then the last
    solve follows (:func:`_last_solve`). It starts from *last_start*, the start of
    the case before it, and from the linear solution. *first_result* is the
    result of the first solve, when the caller has it.
    """
    if first_result is None:
        first = g_linear if gamma0 is None else gamma0
        first_result = solve_llt_nonlinear(lattice, condition, ground, gamma0=first, asymmetric_seed=seed, **options)
    gamma, alpha_eff, info = first_result
    if not info.converged:
        # Past the maximum lift Newton's method can stop in a local minimum of
        # the residual. Start again from the linear solution (if a start value
        # was given) and from scaled linear solutions, and keep the best result.
        starts = ([None] if gamma0 is not None else []) + [f * g_linear for f in _RESTART_SCALES]
        for g_start in starts:
            g2, a2, i2 = solve_llt_nonlinear(lattice, condition, ground, gamma0=g_start, **options)
            candidate = i2.residual_history[-1]
            best = info.residual_history[-1]
            if np.isfinite(candidate) and (not np.isfinite(best) or candidate < best):
                gamma, alpha_eff, info = g2, a2, i2
            if info.converged:
                break
    if not info.converged:
        last = _last_solve(lattice, condition, ground, umap, g_linear,
                           [g_linear] if last_start is None else [last_start, g_linear],
                           dict(options, asymmetric_seed=seed))
        if last is not None:
            gamma, alpha_eff, info = last
    return gamma, alpha_eff, info


def _far_from_linear(
    lattice: VortexLattice,
    condition: FlightCondition,
    umap: UnknownMap,
    g_linear: np.ndarray,
    result: tuple[np.ndarray, np.ndarray, SolveInfo],
) -> float | None:
    """Return the distance of *result* from the linear line *g_linear* [m^2/s] when it is above the limit, or None.

    *g_linear* holds the circulation of the unknowns. See
    :func:`ventorum.solvers.core._llt_distance_from_linear`.
    """
    distance = _llt_distance_from_linear(lattice, condition, umap, result[0][umap.unknown_panels], g_linear)
    return distance if distance > _LINEAR_LIFT_LIMIT else None


def _last_solve(
    lattice: VortexLattice,
    condition: FlightCondition,
    ground: GroundPlane | None,
    umap: UnknownMap,
    g_linear: np.ndarray,
    starts: list[np.ndarray],
    options: dict,
) -> tuple[np.ndarray, np.ndarray, SolveInfo] | None:
    """Return the converged result of the last solve of a case, or None.

    The last solve (:func:`ventorum.solvers.core.solve_llt_nonlinear` with a
    mask of strips) runs when the other solves do not converge. The strips of
    the onset-speed rule take the chordwise speed of their onset
    (:func:`ventorum.solvers.core._llt_onset_speed_strips`), and the last solve
    also has strip steps. The linear solution *g_linear* [m^2/s] of all panels
    gives these strips. When the solve does not converge, its last state can
    add strips, and the solve runs again. A converged state is tested too
    (:func:`_rechecked`).

    *starts* are the start circulations of all panels [m^2/s], in order.
    *options* are the other arguments of the solver.
    """
    first = _llt_onset_speed_strips(lattice, condition, umap, options["Vt"], g_linear[umap.unknown_panels],
                                    options["ref_point"])
    for start in starts:
        strips = first
        while strips is not None:
            result = solve_llt_nonlinear(lattice, condition, ground, gamma0=start, _onset_strips=strips, **options)
            if result[2].converged:
                return _rechecked(lattice, condition, ground, umap, strips, result, options)
            strips = _grown(lattice, condition, umap, strips, result, options)
    return None


def _solve_case(
    lattice: VortexLattice,
    condition: FlightCondition,
    ground: GroundPlane | None,
    umap: UnknownMap,
    g_lin: np.ndarray,
    gamma0: np.ndarray | None,
    seed: float,
    options: dict,
) -> tuple[np.ndarray, np.ndarray, SolveInfo]:
    """Solve one case from the start *gamma0* (:meth:`NonlinearLLTSolver.solve_circulation`, without warnings).

    *g_lin* [m^2/s] is the linear solution of the unknowns, *seed* [-] the
    asymmetric seed, and *options* are the other arguments of the solver.
    """
    Vt, ref_point = options["Vt"], options["ref_point"]
    g_panels = g_lin[umap.panel_column]
    last_start = gamma0
    # A seeded linear start gives the solves with the rule their own linear start.
    rule_from = getattr(gamma0, "rule_start", None)
    if isinstance(gamma0, _LastSolveStart):
        gamma0 = None
    # The strips of the rule from the linear solution (None: too much area).
    found: list[np.ndarray | None] = []

    def has_strips(velocity: np.ndarray | None) -> bool:
        found.append(_llt_onset_speed_strips(lattice, condition, umap, Vt, g_lin, ref_point, velocity=velocity))
        return found[0] is not None and bool(found[0].any())

    first = None
    if gamma0 is None and seed == 0.0:
        # The first solve with the full relation starts from the linear solution: the velocity of its start
        # state tests the strips, and it stops there when there are strips.
        first = solve_llt_nonlinear(lattice, condition, ground, gamma0=g_panels, _start_test=has_strips, **options)
    else:
        has_strips(None)
    strips = found[0]
    rule = None
    if strips is not None and strips.any():
        g_rule = _linear_rule_start(lattice, condition, umap, strips, g_panels, options)
        rule = _rule_solve(lattice, condition, ground, umap, strips, g_panels, g_rule,
                           last_start if rule_from is None else rule_from, seed, options)
        if rule is not None and _far_from_linear(lattice, condition, umap, g_lin, rule) is not None:
            rule = None
        if rule is not None and not _llt_past_stall(lattice, rule[1], rule[2].onset_speed_strips):
            return rule
    gamma, alpha_eff, info = _full_solve(lattice, condition, ground, umap, g_panels, gamma0, last_start, seed,
                                         options, first)
    if strips is not None and not strips.any() and info.converged and info.onset_speed_strips is None:
        # The linear solution gives no strip. Test the converged state too.
        tested = _rechecked(lattice, condition, ground, umap, strips, (gamma, alpha_eff, info),
                            dict(options, _strip_steps=False))
        if (tested[2].onset_speed_strips is not None
                and _far_from_linear(lattice, condition, umap, g_lin, tested) is None
                and not _llt_past_stall(lattice, tested[1], tested[2].onset_speed_strips)):
            gamma, alpha_eff, info = tested
    if info.converged and info.onset_speed_strips is not None:
        distance = _far_from_linear(lattice, condition, umap, g_lin, (gamma, alpha_eff, info))
        if distance is not None:
            info.converged, info.far_from_linear = False, distance
    if rule is not None:
        if not info.converged:
            gamma, alpha_eff, info = rule
        elif info.onset_speed_strips is None or not len(info.onset_speed_strips):
            info.rule_given_up = True
    return gamma, alpha_eff, info


def _single_start(
    lattice: VortexLattice,
    condition: FlightCondition,
    umap: UnknownMap,
    g_lin: np.ndarray,
    gamma0: np.ndarray,
    options: dict,
) -> np.ndarray | None:
    """Return the start of a single solve of the case whose continued start is *gamma0* [m^2/s], or None.

    Without a seed it is None (the linear solution). A seeded start gives the
    seeded linear solution, with the seeded start of the rule.
    """
    factor = getattr(gamma0, "factor", None)
    if factor is None:
        return None
    g_panels = g_lin[umap.panel_column]
    start = (g_panels * factor).view(_SeededStart)
    start.factor, start.continued = factor, False
    strips = _llt_onset_speed_strips(lattice, condition, umap, options["Vt"], g_lin, options["ref_point"])
    if strips is not None and strips.any():
        g_rule = _linear_rule_start(lattice, condition, umap, strips, g_panels, options)
        if g_rule is not g_panels:
            start.rule_start = g_rule * factor
    return start


class NonlinearLLTSolver(_NumericalLLTSolver):
    """Nonlinear lifting line with tabulated (or linear) section polars."""

    name = "nonlinear"

    def solve_circulation(
        self,
        lattice: VortexLattice,
        condition: FlightCondition,
        settings: SolverSettings,
        ground: GroundPlane | None,
        wake_dir: np.ndarray | None = None,
        gamma0: np.ndarray | None = None,
        Vt: np.ndarray | _LLTInfluenceBlocks | None = None,
        ref_point: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, SolveInfo]:
        """Solve for the panel circulation with Newton's method.

        At a round wing tip, the section relation can have no solution, or a
        state with a false section angle of the tip strips. The strips of the
        onset-speed rule (:func:`ventorum.solvers.core._llt_onset_speed_strips`,
        from the linear solution) therefore take the chordwise speed of their
        onset from the first solve on (:func:`_rule_solve`). This state stays
        unless a strip without the rule is past the stall of its polar
        (:func:`ventorum.solvers.core._llt_past_stall`). Then, and when the
        solves with the rule do not converge, the solver solves with the full
        relation (:func:`_full_solve`). If this does not converge, the state of
        the rule stays. When the linear solution gives no strip, a converged
        state of the full relation is tested against the rule too.
        ``info.onset_speed_strips`` holds the strips of the rule.

        In a sweep, a case starts from the case before it (*gamma0*). Its state
        can keep a false section angle at a tip strip that a solve of this case
        alone does not reach. When only strips at the ends of the surfaces are
        past their stall (:func:`ventorum.solvers.core._llt_tip_stall`), the
        solver also solves the case alone (from the linear solution, with the
        seed of a seeded start). It takes that state if it converges and, when
        the state from the case before converges too, if no strip is past its
        stall. A stall of the wing that reaches farther from the ends keeps the
        state from the case before: the branch of a hysteresis sweep stays.

        The solve with the full relation starts from *gamma0*. If it does not
        converge, it starts again from the solution of the linear form of the
        section relation and from scaled values of it. It keeps the result with
        the smallest finite residual. A last solve follows when no start
        converges (:func:`_last_solve`). The last solve also moves a single
        strip that stops the iteration.

        A converged state with strips of the rule, or of the last solve, is no
        solution when its strip lift is far from that of the linear lifting
        line (:func:`ventorum.solvers.core._llt_distance_from_linear`):
        ``info.converged`` is then False and ``info.far_from_linear`` holds the
        distance. The influence (*Vt*, a velocity tensor or the blockwise
        influence, built here if None) is shared by all solves. With
        ``settings.nonlinear_low_memory=True`` the built influence is blockwise
        and no full velocity tensor is kept; the default builds the full
        velocity tensor. *ref_point* [m] is the moment reference point, the
        centre of the body rates of *condition* (the origin if None).

        ``settings.asymmetric_seed`` (dimensionless, default 0 = off) starts
        the solve from a state with a left-right difference (see
        :func:`ventorum.solvers.core.solve_llt_nonlinear`). A non-zero seed
        turns the symmetry fold off for this solve.

        Returns
        -------
        gamma : numpy.ndarray
            Circulation of each panel [m^2/s].
        alpha_eff : numpy.ndarray
            Effective angle of attack of each strip [rad].
        info : SolveInfo
            Convergence information.
        """
        if getattr(condition, "mach", None) is not None and condition.mach > 0.0:
            raise ValidityError("Lifting-line solver 'nonlinear' does not support compressibility (mach > 0). Use solver='vlm'.")
        seed = check_asymmetric_seed(getattr(settings, "asymmetric_seed", 0.0))
        lattice = _section_lattice(lattice, settings)
        use_sym = getattr(settings, "use_symmetry", True)
        if seed > 0.0:
            use_sym = False
        umap = _unknown_map(lattice, condition, ground, use_sym)
        if wake_dir is None:
            wake_dir = freestream_direction(condition.alpha, condition.beta)
        low_memory = bool(getattr(settings, "nonlinear_low_memory", False))
        if Vt is None:
            if low_memory:
                Vt = _llt_velocity_blocks(lattice, umap, np.asarray(wake_dir, dtype=float), ground)
            else:
                Vt, = remove_polar_images(
                    llt_velocity_tensors(lattice, umap, np.asarray(wake_dir, dtype=float)[None, :], [ground]),
                    lattice, umap, [ground])
        kw = dict(
            use_symmetry=use_sym,
            max_iterations=int(settings.max_iterations),
            tolerance=float(settings.tolerance),
            wake_dir=wake_dir,
            Vt=Vt,
            ref_point=ref_point,
            low_memory=low_memory,
        )
        if isinstance(Vt, np.ndarray):
            g_lin = linear_llt_from_tensor(lattice, condition, umap, Vt, ref_point)
        else:
            g_lin = _linear_llt_from_blocks(Vt, lattice, condition, umap, ref_point)
        gamma, alpha_eff, info = _solve_case(lattice, condition, ground, umap, g_lin, gamma0, seed, kw)
        # A state that continues from the case before it can keep a false section angle at a tip strip: compare
        # it with the state of a single solve.
        if gamma0 is not None and getattr(gamma0, "continued", True) and _llt_tip_stall(lattice, alpha_eff):
            start = _single_start(lattice, condition, umap, g_lin, gamma0, kw)
            single = _solve_case(lattice, condition, ground, umap, g_lin, start, seed, kw)
            if single[2].converged and not (info.converged and _llt_stalled_strips(lattice, single[1]).any()):
                gamma, alpha_eff, info = single
        if info.far_from_linear is not None:
            warnings.warn(
                f"NonlinearLLTSolver found no solution: the lift of a strip differs from that of the linear lifting "
                f"line by {info.far_from_linear:.2g} times the largest strip lift of that line (limit "
                f"{_LINEAR_LIFT_LIMIT:g}). The result is not reliable.",
                RuntimeWarning,
                stacklevel=4,
            )
        elif not info.converged:
            last = info.residual_history[-1] if info.residual_history else float("nan")
            warnings.warn(
                f"NonlinearLLTSolver did not converge in {info.iterations} Newton iterations "
                f"(section Cl error {last:.2e}). The result is not reliable; this is common "
                "past the maximum lift.",
                RuntimeWarning,
                stacklevel=4,
            )
        return gamma, alpha_eff, info

    def solve_circulation_batch(
        self,
        lattice: VortexLattice,
        conditions: list[FlightCondition],
        settings: SolverSettings,
        grounds: list[GroundPlane | None],
        wake_dirs: np.ndarray,
        continuation: bool = True,
        ref_point: np.ndarray | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray, SolveInfo]]:
        """Solve the cases in order; one kernel call gives the velocity tensors of one chunk.

        The velocity tensors of the cases are kept for one chunk only, the
        same chunk of the lifting-line batch (see
        :func:`ventorum.solvers.core.llt_batch_chunk_size`): the peak of the
        sweep does not grow with the number of cases. Each case gets the same
        result, to the last bit, as :meth:`solve_circulation` with the same
        start value, whatever the chunk size, because each tensor is computed
        with the same operations as a single evaluation. With
        ``settings.nonlinear_low_memory=True`` the solver builds one blockwise
        influence per case instead, with no full velocity tensor.
        """
        lattice = _section_lattice(lattice, settings)
        if not conditions:
            return []
        seed = check_asymmetric_seed(getattr(settings, "asymmetric_seed", 0.0))
        use_sym = bool(getattr(settings, "use_symmetry", True)) and seed == 0.0
        umaps = [_unknown_map(lattice, c, g, use_sym) for c, g in zip(conditions, grounds)]
        if any(u is not umaps[0] for u in umaps):
            return super().solve_circulation_batch(lattice, conditions, settings, grounds, wake_dirs, continuation,
                                                   ref_point=ref_point)
        step = llt_batch_chunk_size(umaps[0].n, len(conditions))
        low_memory = bool(getattr(settings, "nonlinear_low_memory", False))
        out = []
        g_prev = None
        for k0 in range(0, len(conditions), step):
            k1 = min(len(conditions), k0 + step)
            if low_memory:
                for k in range(k0, k1):
                    influence = _llt_velocity_blocks(lattice, umaps[0], wake_dirs[k], grounds[k])
                    sol = self.solve_circulation(lattice, conditions[k], settings, grounds[k], wake_dirs[k],
                                                 gamma0=g_prev if continuation else None, Vt=influence,
                                                 ref_point=ref_point)
                    g_prev = _next_start(sol[2], sol[0])
                    out.append(sol)
            else:
                Vts = remove_polar_images(llt_velocity_tensors(lattice, umaps[0], wake_dirs[k0:k1], grounds[k0:k1]),
                                          lattice, umaps[0], grounds[k0:k1])
                for j, k in enumerate(range(k0, k1)):
                    sol = self.solve_circulation(lattice, conditions[k], settings, grounds[k], wake_dirs[k],
                                                 gamma0=g_prev if continuation else None, Vt=Vts[j],
                                                 ref_point=ref_point)
                    g_prev = _next_start(sol[2], sol[0])
                    out.append(sol)
        return out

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
        """Solve a lattice that is already built; seed the start when settings ask for it.

        A non-zero ``settings.asymmetric_seed`` turns the symmetry fold off and
        starts from the given *gamma0* (or the linear circulation) times
        ``1 + s sign(y)``. The seeded start is built on the host and passed as
        ``gamma0`` with a clone of the settings that has ``use_symmetry`` False
        and the seed cleared. The result reports ``details["asymmetry"]`` and
        a note.
        """
        validate_solver_settings(settings)
        seed = check_asymmetric_seed(getattr(settings, "asymmetric_seed", 0.0))
        if seed == 0.0:
            return super().solve_lattice(
                lattice, condition, settings, S_ref, b_ref, c_ref, ground=ground,
                ref_point=ref_point, gamma0=gamma0, main_surface=main_surface,
            )
        local = settings.clone()
        local.use_symmetry = False
        local.asymmetric_seed = 0.0
        base = None if gamma0 is None or isinstance(gamma0, _LastSolveStart) else np.asarray(gamma0, dtype=float)
        continued = base is not None
        if base is None:
            base = self._linear_start_full(lattice, condition, local, ref_point, c_ref, ground)
        gamma = np.asarray(base, dtype=float).copy()
        sign = np.where(lattice.qc_mid[:, 1] >= 0.0, 1.0, -1.0)
        gamma = _seeded(base, gamma * (1.0 + seed * sign), 1.0 + seed * sign, continued)
        res = super().solve_lattice(
            lattice, condition, local, S_ref, b_ref, c_ref, ground=ground,
            ref_point=ref_point, gamma0=gamma, main_surface=main_surface,
        )
        self._report_seeded_result(
            res, seed, lattice, condition, settings, S_ref, b_ref, c_ref,
            ground=ground, ref_point=ref_point, main_surface=main_surface,
        )
        return res

    def _solve_unseeded_root(
        self,
        lattice: VortexLattice,
        condition: FlightCondition,
        settings: SolverSettings,
        S_ref: float,
        b_ref: float,
        c_ref: float,
        ground: GroundPlane | None,
        ref_point: np.ndarray | None,
        main_surface: int,
    ) -> SolverResult:
        """Solve the same condition from the unseeded start on the allowed symmetry map."""
        sym_settings = settings.clone()
        sym_settings.asymmetric_seed = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return super().solve_lattice(
                lattice, condition, sym_settings, S_ref, b_ref, c_ref,
                ground=ground, ref_point=ref_point, gamma0=None, main_surface=main_surface,
            )

    def _report_seeded_result(
        self,
        res: SolverResult,
        seed: float,
        lattice: VortexLattice,
        condition: FlightCondition,
        settings: SolverSettings,
        S_ref: float,
        b_ref: float,
        c_ref: float,
        *,
        ground: GroundPlane | None = None,
        ref_point: np.ndarray | None = None,
        main_surface: int = 0,
        cache: dict | None = None,
    ) -> None:
        """Record the asymmetry and apply the graded pair rule when the symmetric root converges.

        A seeded result that converged with an asymmetry measure above
        :data:`_ASYMMETRIC_ROOT_LIMIT` gives the same evidence as a
        hysteresis pair when the unseeded (symmetric) root of the same
        condition also converges. The unseeded solve runs once for each
        condition when it is needed and is cached in *cache* for the other
        branch of a seeded sweep.
        """
        measure = _report_asymmetry(res, seed)
        if not (res.converged and measure > _ASYMMETRIC_ROOT_LIMIT):
            return
        key = (float(condition.alpha), float(condition.V_inf), float(condition.beta),
               condition.h, condition.mach)
        if cache is not None and key in cache:
            symmetric = cache[key]
        else:
            symmetric = self._solve_unseeded_root(
                lattice, condition, settings, S_ref, b_ref, c_ref, ground, ref_point, main_surface)
            if cache is not None:
                cache[key] = symmetric
        if symmetric is None or not symmetric.converged:
            return
        if _asymmetry_measure(symmetric) > _ASYMMETRIC_ROOT_LIMIT:
            return
        seeded = {"CL": float(res.totals.CL), "CDi": float(res.totals.CDi), "Cm": float(res.totals.Cm)}
        other = {"CL": float(symmetric.totals.CL), "CDi": float(symmetric.totals.CDi),
                 "Cm": float(symmetric.totals.Cm)}
        comparison = _grade_two_solutions(
            other, seeded, ("CL", "CDi", "Cm"), _TWO_SOLUTION_LATTICE_ABSOLUTE_LIMIT)
        spread = comparison["spread"]
        if comparison["unreliable"]:
            level = ("Trust rating UNRELIABLE: a load differs by more than its limit, so the loads depend on "
                     "the start route.")
        else:
            level = ("Trust rating MODERATE: each load difference is within its limit, so the loads are usable "
                     f"with the spread as an uncertainty (dCL = {spread['CL']:.3g}, dCDi = {spread['CDi']:.3g}, "
                     f"dCm = {spread['Cm']:.3g}).")
        note = (
            "Two converged solutions: the asymmetric-seed root and the symmetric root of the same condition "
            f"both converged (dCL = {seeded['CL'] - other['CL']:+.3g}, "
            f"dCDi = {seeded['CDi'] - other['CDi']:+.3g}, dCm = {seeded['Cm'] - other['Cm']:+.3g}). "
            f"The steady solution is not unique at this angle. {level}"
        )
        tolerance = max(float(HYSTERESIS_CL_DIFFERENCE), 1000.0 * float(settings.tolerance))
        record = _pair_record(comparison, tolerance, "asymmetric seed", note)
        _merge_pair_evidence(res, comparison, record, note)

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
        """Solve several flight conditions; a non-zero seed seeds every case."""
        validate_solver_settings(settings)
        seed = check_asymmetric_seed(getattr(settings, "asymmetric_seed", 0.0))
        if seed == 0.0:
            return super().solve_batch(
                lattice, conditions, settings, S_ref, b_ref, c_ref, ref_point=ref_point,
                main_surface=main_surface, continuation=continuation, grounds=grounds,
                _cpu_only=_cpu_only, _cpu_reason=_cpu_reason,
            )
        if not conditions:
            return []
        explicit = [None] * len(conditions) if grounds is None else list(grounds)
        out: list[SolverResult] = []
        previous = None
        for cond, g in zip(conditions, explicit):
            res = self.solve_lattice(
                lattice, cond, settings, S_ref, b_ref, c_ref, ground=g, ref_point=ref_point,
                gamma0=previous if continuation else None, main_surface=main_surface,
            )
            out.append(res)
            previous = _result_start(res) if continuation else None
        return out

    def _linear_start_full(
        self,
        lattice: VortexLattice,
        condition: FlightCondition,
        settings: SolverSettings,
        ref_point: np.ndarray,
        c_ref: float,
        ground: GroundPlane | None = None,
    ) -> np.ndarray:
        """Return the linear lifting-line circulation of every panel on the full map.

        When the strips of the onset-speed rule have camber, the result is a
        :class:`_SeededStart` without a seed, which holds the start with the rule too.
        """
        from ventorum.bodies.coupling import surface_lattice

        lat = _section_lattice(lattice, settings)
        model = lattice.geom_cache.get("body_model")
        ground, _, _, wd = self._case_setup(lattice, condition, settings, c_ref, ground, ref_point)
        if model is not None and ground is not None:
            lat = surface_lattice(lat)
            ground_map = None
        else:
            ground_map = ground
        umap = _unknown_map(lat, condition, ground_map, False)
        if bool(getattr(settings, "nonlinear_low_memory", False)):
            Vt = _llt_velocity_blocks(lat, umap, np.asarray(wd, dtype=float), ground)
            g = _linear_llt_from_blocks(Vt, lat, condition, umap, ref_point)
        else:
            Vt, = remove_polar_images(llt_velocity_tensors(lat, umap, np.asarray(wd, dtype=float)[None, :], [ground]),
                                      lat, umap, [ground])
            g = linear_llt_from_tensor(lat, condition, umap, Vt, ref_point)
        start = g[umap.panel_column]
        strips = _llt_onset_speed_strips(lat, condition, umap, Vt, g, ref_point)
        if strips is None or not np.any(_llt_strip_data(lat, umap)["alpha_L0"][strips]):
            return start
        start = start.view(_SeededStart)
        start.rule_start = _llt_rule_start(lat, condition, umap, Vt, strips, ref_point)[umap.panel_column]
        return start

    def _seeded_start(
        self,
        lattice: VortexLattice,
        condition: FlightCondition,
        settings: SolverSettings,
        ref_point: np.ndarray,
        c_ref: float,
        base: np.ndarray | None,
        seed: float,
    ) -> np.ndarray:
        """Return the seeded full-panel start: base or linear circulation times 1 + s sign(y)."""
        continued = base is not None
        if base is None:
            base = self._linear_start_full(lattice, condition, settings, ref_point, c_ref)
        gamma = np.asarray(base, dtype=float).copy()
        sign = np.where(lattice.qc_mid[:, 1] >= 0.0, 1.0, -1.0)
        return _seeded(base, gamma * (1.0 + seed * sign), 1.0 + seed * sign, continued)

    def _ordered_pass(
        self,
        aircraft: Aircraft,
        condition: FlightCondition,
        settings: SolverSettings,
        alphas: np.ndarray,
        ref_point: np.ndarray | None,
        start: np.ndarray | None = None,
        asymmetric_seed: float = 0.0,
        seed_exempt_first: bool = False,
        seed_cache: dict | None = None,
    ) -> list[SolverResult]:
        """Solve *alphas* in order, each case by continuation from the case before it.

        Each case goes through :meth:`solve_lattice` with ``gamma0`` set to
        the converged circulation of the case before it, so the selected
        device and every single-case check are used. The first case starts
        from *start* (None: the linear solution). With a non-zero seed every
        case is seeded, except the first case when *seed_exempt_first* is
        True: then it starts exactly from *start* without a seed. The seeded
        start is built on the host and the symmetry fold stays off for every
        case of a seeded pass.
        """
        rp = aircraft.moment_reference() if ref_point is None else np.asarray(ref_point, dtype=float)
        S, b, c = aircraft.S_ref, aircraft.b_ref, aircraft.c_ref
        main = aircraft.main_surface_index()
        base_settings = settings
        if asymmetric_seed > 0.0:
            # Keep the symmetry fold off for the whole pass, not only the
            # first case: a folded map cannot hold an asymmetric branch. The
            # seeded start is already built here, so clear the settings seed.
            settings = settings.clone()
            settings.use_symmetry = False
            settings.asymmetric_seed = 0.0
            if seed_cache is None:
                seed_cache = {}
        conds = [dataclasses.replace(condition, alpha=float(a)) for a in alphas]
        out = []
        with checked_conditions(conds):
            lattice = self.build(aircraft, settings, condition, None, rp)
            previous = start
            for k, cond in enumerate(conds):
                exempt = k == 0 and seed_exempt_first and previous is not None
                if asymmetric_seed > 0.0 and not exempt:
                    if isinstance(previous, _LastSolveStart):
                        previous = None
                    gamma0 = self._seeded_start(lattice, cond, settings, rp, c, previous, asymmetric_seed)
                else:
                    gamma0 = previous
                res = self.solve_lattice(lattice, cond, settings, S, b, c, ref_point=rp, gamma0=gamma0,
                                         main_surface=main)
                if asymmetric_seed > 0.0:
                    self._report_seeded_result(
                        res, asymmetric_seed, lattice, cond, base_settings, S, b, c,
                        ref_point=rp, main_surface=main, cache=seed_cache,
                    )
                out.append(res)
                previous = _result_start(res)
        return out

    def solve_sweep(
        self,
        aircraft: Aircraft | LiftingSurface,
        condition: FlightCondition,
        settings: SolverSettings,
        alpha_range: np.ndarray,
        ref_point: np.ndarray | None = None,
        hysteresis: bool = False,
    ) -> list[SolverResult]:
        """Angle-of-attack sweep, with an optional hysteresis sweep.

        The default sweep is the batch sweep of the base solver. With a
        non-zero ``settings.asymmetric_seed`` every case is a seeded solve
        (see :meth:`solve_lattice`). With *hysteresis* True the solver
        returns the up branch in the input order; each result carries
        ``details["hysteresis"]`` with the keys ``branch``, ``other`` (the
        CL, CDi, Cm, convergence and angle of the other branch),
        ``difference`` (signed other minus this branch), ``differ``,
        ``tolerance``, ``range_deg``, ``differing_deg`` (the list of
        differing angles), ``start`` (``"top"`` or ``"cold"``) and
        ``other_result`` (the full result of the other branch). The down
        branch starts at the top angle from the converged top circulation,
        then continues downward; when the top angle did not converge it
        starts from the highest converged lower angle and ``start`` is
        ``"cold"``. In ground effect the up branch is also a continuation
        pass.
        """
        if not isinstance(hysteresis, (bool, np.bool_)):
            raise TypeError(f"hysteresis must be True or False, got {hysteresis!r}.")
        validate_solver_settings(settings)
        if hysteresis:
            return self._solve_hysteresis(aircraft, condition, settings, alpha_range, ref_point=ref_point)
        seed = check_asymmetric_seed(getattr(settings, "asymmetric_seed", 0.0))
        if seed == 0.0:
            return super().solve_sweep(aircraft, condition, settings, alpha_range, ref_point=ref_point)
        aircraft = as_aircraft(aircraft)
        validate_aircraft(aircraft)
        aircraft.compute_reference_values()
        alphas = np.asarray(alpha_range, dtype=float)
        if alphas.ndim != 1:
            raise ValueError("alpha_range must be a 1D sequence of angles [rad].")
        if alphas.size == 0:
            return []
        check_alpha_sweep_values(condition, alphas)
        return self._ordered_pass(aircraft, condition, settings, alphas, ref_point, asymmetric_seed=seed)

    def _solve_hysteresis(
        self,
        aircraft: Aircraft | LiftingSurface,
        condition: FlightCondition,
        settings: SolverSettings,
        alpha_range: np.ndarray,
        ref_point: np.ndarray | None = None,
    ) -> list[SolverResult]:
        """Solve the up branch and the down branch and return the up branch in input order."""
        validate_solver_settings(settings)
        seed = check_asymmetric_seed(getattr(settings, "asymmetric_seed", 0.0))
        aircraft = as_aircraft(aircraft)
        validate_aircraft(aircraft)
        aircraft.compute_reference_values()
        alphas = np.asarray(alpha_range, dtype=float)
        if alphas.ndim != 1 or alphas.size == 0:
            raise ValueError("alpha_range must be a non-empty 1D sequence of angles [rad].")
        check_alpha_sweep_values(condition, alphas)
        order = np.argsort(alphas, kind="stable")
        up_alphas = alphas[order]
        seed_cache: dict | None = {} if seed > 0.0 else None
        if seed == 0.0 and condition.h is None:
            # The default free-air sweep path (batch, GPU when selected).
            up = super().solve_sweep(aircraft, condition, settings, up_alphas, ref_point=ref_point)
        else:
            # In ground effect the default sweep is not a continuation pass,
            # and a seeded pass needs a start vector for every case.
            up = self._ordered_pass(aircraft, condition, settings, up_alphas, ref_point,
                                    asymmetric_seed=seed, seed_cache=seed_cache)
        top_converged = bool(up[-1].converged)
        start_vec = _result_start(up[-1])
        if not top_converged:
            for prev_res in reversed(up[:-1]):
                if prev_res.converged:
                    start_vec = _result_start(prev_res)
                    break
        if seed > 0.0:
            down = self._ordered_pass(aircraft, condition, settings, up_alphas[::-1], ref_point,
                                      start=start_vec, asymmetric_seed=seed,
                                      seed_exempt_first=top_converged, seed_cache=seed_cache)
        else:
            down = self._ordered_pass(aircraft, condition, settings, up_alphas[::-1], ref_point,
                                      start=start_vec, asymmetric_seed=seed,
                                      seed_exempt_first=top_converged)
        down_by_angle = down[::-1]
        tolerance = max(float(HYSTERESIS_CL_DIFFERENCE), 1000.0 * float(settings.tolerance))
        angles_deg = [_clean_deg(np.degrees(a)) for a in up_alphas]
        pairs = []
        for u, d in zip(up, down_by_angle):
            cu = {"CL": float(u.totals.CL), "CDi": float(u.totals.CDi), "Cm": float(u.totals.Cm)}
            cd = {"CL": float(d.totals.CL), "CDi": float(d.totals.CDi), "Cm": float(d.totals.Cm)}
            diff = {key: cd[key] - cu[key] for key in ("CL", "CDi", "Cm")}
            differ = bool(u.converged and d.converged and abs(diff["CL"]) > tolerance)
            pairs.append((cu, cd, diff, differ))
        differing_angles = sorted({angles_deg[j] for j in range(len(pairs)) if pairs[j][3]})
        range_deg = [differing_angles[0], differing_angles[-1]] if differing_angles else None
        start_label = "top" if top_converged else "cold"
        # Record both branches on every result. A differing pair gives the
        # graded two-solution trust rating to both branches and its note goes
        # into the trust warnings.
        for j, (u, d, (cu, cd, diff, differs)) in enumerate(zip(up, down_by_angle, pairs)):
            angle = angles_deg[j]
            u.details["hysteresis"] = _branch_entry(
                "up", d, diff, differs, tolerance, range_deg, differing_angles, start_label, angle)
            back = {key: -value for key, value in diff.items()}
            d.details["hysteresis"] = _branch_entry(
                "down", u, back, differs, tolerance, range_deg, differing_angles, start_label, angle)
            if differs:
                comparison = _grade_two_solutions(cu, cd, ("CL", "CDi", "Cm"),
                                                 _TWO_SOLUTION_LATTICE_ABSOLUTE_LIMIT)
                if comparison["unreliable"]:
                    level = ("Trust rating UNRELIABLE: a load differs by more than its limit, so the loads "
                             "depend on the start route.")
                else:
                    sp = comparison["spread"]
                    level = ("Trust rating MODERATE: each load difference is within its limit, so the loads "
                             f"are usable with the spread as an uncertainty (dCL = {sp['CL']:.3g}, "
                             f"dCDi = {sp['CDi']:.3g}, dCm = {sp['Cm']:.3g}).")
                note = (
                    f"Hysteresis: the up and down sweeps differ in CL at this angle "
                    f"(dCL = {diff['CL']:+.3g}, threshold {tolerance:g}). The steady solution is not "
                    f"unique there. {level} Both branches are in details['hysteresis']."
                )
                for res, route in ((u, "hysteresis ascending pass"), (d, "hysteresis descending pass")):
                    pair_entry = _pair_record(comparison, tolerance, route, note)
                    _merge_pair_evidence(res, comparison, pair_entry, note)
        out: list[SolverResult | None] = [None] * len(alphas)
        for j, input_index in enumerate(order):
            out[int(input_index)] = up[j]
        return out  # type: ignore[return-value]


def _asymmetry_measure(res: SolverResult) -> float:
    """Return ``max|G - G_mirror| / max|G|`` of a result on its own lattice."""
    gamma = np.asarray(res.details["gamma"], dtype=float)
    mirror = np.asarray(res.details["lattice"].panel_mirror, dtype=int)
    ok = mirror >= 0
    scale = float(np.max(np.abs(gamma))) if gamma.size else 0.0
    if scale == 0.0 or not np.any(ok):
        return 0.0
    return float(np.max(np.abs(gamma[ok] - gamma[mirror[ok]])) / scale)


def _seeded(base: np.ndarray, start: np.ndarray, factor: np.ndarray, continued: bool) -> np.ndarray:
    """Return the seeded *start* [m^2/s] with its *factor* [-] and the start of the rule of *base* times *factor*.

    *continued* is True when *base* is the state of the case before.
    """
    rule = getattr(base, "rule_start", None)
    start = start.view(_SeededStart)
    start.factor, start.continued = factor, continued
    if rule is not None:
        start.rule_start = rule * factor
    return start


def _report_asymmetry(res: SolverResult, seed: float) -> float:
    """Record the asymmetry measure and a note on a result of a seeded pass; return the measure."""
    measure = _asymmetry_measure(res)
    res.details["asymmetry"] = measure
    note = (
        f"Asymmetric seed s={seed:g}: the start state has a left-right part. The result asymmetry "
        f"max|G - G_mirror| / max|G| is {measure:.3g}. A seed selects a root; it cannot prove that no "
        "asymmetric root exists."
    )
    notes = res.details.setdefault("notes", [])
    if note not in notes:
        notes.append(note)
    trust = getattr(getattr(res, "totals", None), "trust", None)
    if trust is not None and note not in trust.warnings:
        trust.warnings.append(note)
    return measure


_PAIR_NOTE_PREFIXES = ("Hysteresis:", "Two converged solutions:")


def _pair_record(comparison: dict, tolerance: float, route: str, note: str) -> dict:
    """Return the ``details["two_solutions"]`` record of one pair comparison."""
    record = {
        "trust_rating": comparison["rating"],
        "tolerance": float(tolerance),
        "limits": dict(comparison["limits"]),
        "spread": dict(comparison["spread"]),
        "selected_route": route,
        "note": note,
    }
    if not comparison["unreliable"]:
        record["uncertainty"] = dict(comparison["spread"])
    return record


def _combine_pair_notes(old: str | None, new: str) -> str:
    """Return one consolidated pair note for two detectors of the same root."""
    if not old:
        return new
    if new in old:
        return old
    if old in new:
        return new
    return f"{old} {new}"


def _replace_pair_note(res: SolverResult, note: str) -> None:
    """Keep one pair note in the details and the trust warnings of *res*."""
    notes = [n for n in res.details.get("notes", []) if not n.startswith(_PAIR_NOTE_PREFIXES)]
    notes.append(note)
    res.details["notes"] = notes
    trust = getattr(getattr(res, "totals", None), "trust", None)
    if trust is not None:
        warnings_ = [w for w in trust.warnings if not w.startswith(_PAIR_NOTE_PREFIXES)]
        warnings_.append(note)
        trust.warnings[:] = warnings_


def _merge_pair_evidence(res: SolverResult, comparison: dict, record: dict, note: str) -> None:
    """Apply a graded pair comparison to *res* and keep one record and one note.

    When the result already carries a pair record from another detector (the
    hysteresis pair or the asymmetric-seed pair), the record merges the
    evidence. The trust rating is lowered one band once for a MODERATE
    comparison and set to UNRELIABLE for an UNRELIABLE comparison. The worst
    spread and limit of the pairs stay in the one record, and one consolidated
    note stays in the details and the trust warnings.
    """
    existing = res.details.get("two_solutions")
    if existing is None:
        totals = res.totals
        res.totals.trust = _apply_two_solution_trust(
            totals.trust, comparison, float(totals.CL), float(totals.CDi), totals.CD_total)
        res.details["two_solutions"] = record
        _replace_pair_note(res, note)
        return
    old_note = existing.get("note")
    old_unreliable = existing.get("trust_rating") == "UNRELIABLE"
    new_unreliable = bool(comparison["unreliable"])
    if new_unreliable and not old_unreliable:
        totals = res.totals
        res.totals.trust = _apply_two_solution_trust(
            totals.trust, comparison, float(totals.CL), float(totals.CDi), totals.CD_total)
    if new_unreliable and not old_unreliable:
        chosen = record
    elif old_unreliable and not new_unreliable:
        chosen = existing
    else:
        chosen = dict(existing)
        chosen["spread"] = {key: max(float(existing["spread"][key]), float(record["spread"][key]))
                            for key in record["spread"]}
        chosen["limits"] = {key: max(float(existing["limits"][key]), float(record["limits"][key]))
                            for key in record["limits"]}
    merged = dict(chosen)
    merged["trust_rating"] = "UNRELIABLE" if (old_unreliable or new_unreliable) else "MODERATE"
    merged["selected_route"] = record.get("selected_route", existing.get("selected_route"))
    if merged["trust_rating"] != "UNRELIABLE":
        merged["uncertainty"] = dict(merged["spread"])
    else:
        merged.pop("uncertainty", None)
    merged_note = _combine_pair_notes(old_note, note)
    merged["note"] = merged_note
    res.details["two_solutions"] = merged
    _replace_pair_note(res, merged_note)


def _clean_deg(angle_deg: float) -> float:
    """Return an angle [deg] rounded to remove the radian conversion noise."""
    return float(round(float(angle_deg), 12)) + 0.0


def _branch_entry(branch: str, other: SolverResult, difference: dict, differs: bool, tolerance: float,
                  range_deg: list | None, differing_deg: list, start: str, alpha_deg: float) -> dict:
    """Return the ``details["hysteresis"]`` entry of one branch of the common schema."""
    return {
        "branch": branch,
        "other": {
            "CL": float(other.totals.CL),
            "CDi": float(other.totals.CDi),
            "Cm": float(other.totals.Cm),
            "converged": bool(other.converged),
            "alpha_deg": _clean_deg(alpha_deg),
        },
        "difference": {key: float(value) for key, value in difference.items()},
        "differ": bool(differs),
        "tolerance": float(tolerance),
        "range_deg": None if range_deg is None else list(range_deg),
        "differing_deg": list(differing_deg),
        "start": start,
        "other_result": other,
    }


def __getattr__(name: str):
    """Return the old class name with a deprecation warning."""
    if name == "NonlinearSolver":
        from ventorum.utils.deprecation import warn_deprecated_class

        warn_deprecated_class("NonlinearSolver", "NonlinearLLTSolver")
        return NonlinearLLTSolver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
