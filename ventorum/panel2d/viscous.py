# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Ventorum-2D viscous panel solver (fully simultaneous viscous-inviscid coupling).

The solver couples the inviscid panel method of
:mod:`ventorum.panel2d.solver` with the integral boundary layer of
:mod:`ventorum.ibl2d` on both surfaces and along the wake, through wall
and wake transpiration sources, and solves the whole system with one global
Newton iteration (see :mod:`ventorum.panel2d.vii`).

* Wake: the boundary layer is marched along a wake line that follows the
  inviscid streamline from the trailing edge (see
  :mod:`ventorum.panel2d.coupling`), with the wake closures (no wall
  friction, doubled dissipation) and a start from the sum of the two
  trailing-edge layers plus the trailing-edge gap.
* Drag: ``Cd`` is the Squire-Young drag at the wake end (Squire and Young
  1938). The sum of ``Cd_friction`` and ``Cd_pressure`` gives a separate
  estimate from the wall loads. The option ``base_drag=True`` adds the
  base loss of a blunt edge of S. F. Hoerner (1965), as applied by
  F. Grasso (2014, AIAA 2014-0168, eq. 1), to ``Cd`` and to
  ``Cd_pressure``. It is off by default.
* Ground effect: the image method of the inviscid solver; the image body
  carries the mirror image of the real boundary layer and wake (equal
  source strengths), and there is no boundary layer on the ground. There is
  no height limit: a large height gives the free-air result by computation.
  ``Cl`` is the surface pressure lift in free air and in ground effect
  (Coulliette and Plotkin 1996, eq. 30). ``Cl_circulation`` keeps 2 Gamma / c.
* Alpha sweeps: the angles are solved from the angle closest to zero
  upwards and downwards; each solve starts from the converged solution of
  the previous angle (warm start), with the angle step halved (up to
  SUBSTEP_DEPTH times) when the warm start does not converge. A cold start
  begins from direct marches on the inviscid edge velocity at the inviscid
  zero-lift angle and continues to the angle in steps of at most
  CONTINUATION_STEP (start values only).
* A case that does not converge returns ``converged=False`` with a reason
  and a warning; its loads and distributions are NaN (the last iterate is
  not a solution), its residual and work counters are given. A singular
  linear system never raises an exception: the angle fails with a reason
  that names it.
* A converged solution can still have large changes between stations at
  transition. One warning per call gives the affected angles, sides and
  chord intervals so the user can check the drag on a finer mesh.
* Fail fast: a Newton solve stops early by stagnation or divergence (see
  :func:`ventorum.panel2d.vii.newton_solve`); an angle has a work budget
  in Newton iterations over all its attempts (WORK_BUDGET); a failed
  quasi-simultaneous cold-start attempt far from convergence ends the cold
  start; a stagnation stop at an intermediate angle ends the halving of
  the angle step; the cold start at the zero-lift angle is solved once per
  sweep. Each intermediate stage has its own budget. The solver
  reuses a failed angle probe when a retry cannot change its
  result. Each early stop is named in the reason. The result counts the
  work of each angle (Newton iterations, linear solves and Newton solves).

Only one body is supported (a plain flap is part of the single-element
geometry); more bodies raise ValueError.

References
----------
M. Drela and M. B. Giles, Viscous-inviscid analysis of transonic and low
Reynolds number airfoils, AIAA Journal 25(10), 1987, pp. 1347-1355.
M. Drela, XFOIL: An analysis and design system for low Reynolds number
airfoils, Lecture Notes in Engineering 54, Springer, 1989, pp. 1-12.
M. J. Lighthill, On displacement thickness, Journal of Fluid Mechanics 4,
1958, pp. 383-392.
H. B. Squire and A. D. Young, The calculation of the profile drag of
aerofoils, ARC R and M 1838, 1938.
C. Coulliette and A. Plotkin, Aerofoil ground effect revisited,
The Aeronautical Journal 100, 1996.
"""

from __future__ import annotations

import contextlib
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np

from ventorum.airfoil.geometry import AirfoilShape
from ventorum.core.errors import InputError
from ventorum.core.trust import (
    _TWO_SOLUTION_ABSOLUTE_LIMIT as _TRUST_TWO_SOLUTION_ABSOLUTE_LIMIT,
    _TWO_SOLUTION_RELATIVE_LIMIT as _TRUST_TWO_SOLUTION_RELATIVE_LIMIT,
    _grade_two_solutions,
)
from ventorum.panel2d import coupling as cp
from ventorum.panel2d import kernels_tenuon as _ktn
from ventorum.panel2d import vii
from ventorum.panel2d._conditioning import _sparse_mesh, _viscous_input
from ventorum.panel2d.solver import (SHARP_TE_GAP, panel_layout, place_in_ground_effect, resolve_reference,
                                     section_chord, section_reference)
from ventorum.utils.parallel import _panel2d_lu, blas_single_thread

__all__ = ["ViscousResult", "StopRules", "solve_viscous", "solve_viscous_flapped", "trace_wake_streamline", "prepare_case", "warm_state",
           "finish_angle", "restart_false_branches", "row_from_result", "sweep_order", "check_chord_ref", "resolve_body", "wake_length_note",
           "warn_long_wake", "wake_sawtooth_index", "wake_sawtooth_note", "warn_wake_sawtooth",
           "transition_rule_note", "warn_transition_rule", "warn_two_solutions", "TransitionResolutionWarning",
           "WAKE_LENGTH_LIMIT", "WAKE_SAWTOOTH_LIMIT", "WAKE_SAWTOOTH_STATIONS", "WORK_BUDGET", "COLD_START_BUDGET", "STEP_BUDGET"]

#: Largest accepted tolerance for the Newton residual and output changes [-].
MAX_TOL = 1e-3
#: Number of times the angle step of a warm start may be halved.
SUBSTEP_DEPTH = 3
#: Largest angle step of the continuation from the zero-lift angle [deg].
CONTINUATION_STEP = 2.0
#: Work budget of one angle: largest sum of Newton iterations of the attempts at the angle itself (warm
#: start, halved angle steps from a converged neighbour, the solve at the angle in the last continuation
#: step and the cold start at the angle) [-]. Intermediate stages have separate budgets.
#: Set 0 to remove all budgets.
WORK_BUDGET = 250
#: Work budget of the cold start at the zero-lift angle of the continuation path [-]. Measured: at most
#: 65 Newton iterations (NACA 4412, Re 1e6, 4 deg, 161 to 401 points, free air and h/c 2). The cold start
#: tries at most three first estimates, each up to its stage limit (max_iter, 50 by default), so it uses
#: at most 150 Newton iterations at the default limit; the budget is above that value, so it never cuts
#: a cold start at the default limit.
COLD_START_BUDGET = 200
#: Work budget of one continuation step (from one angle of the path to the next, halved steps
#: included, without the solves at the angle itself) [-]. Measured: at most 225 Newton iterations in
#: the sample of COLD_START_BUDGET (whole cases up to 378 in free air and 490 at h/c 2). The budget is
#: that value with a margin of about 1.3. It is also above the former budget of the whole angle (250),
#: so a step that the former budget allowed is not cut.
STEP_BUDGET = 300
#: Cap of the total work of the continuation path of one angle: PATH_STEP_ITERATIONS per step plus
#: PATH_ITERATIONS_BASE [-]. Each step of the path has its own budget, so a far angle (a path to
#: 89 deg has 45 steps) can spend a new STEP_BUDGET on every step. The cap allows 25 Newton
#: iterations per step on average, above the free-air sample of far angles and sections: the
#: largest converging path used 434 iterations (NACA 2412, 200 panels, 24 deg, 22 steps), the
#: largest path of the sample 1334 (NACA 2412, 200 panels, 40 deg, does not converge). It is a code
#: setting, like the factor 20 of the deflection path of :func:`solve_viscous_flapped`. Zero in
#: both constants removes it.
PATH_STEP_ITERATIONS = 25
PATH_ITERATIONS_BASE = 250
# Keep the former shared limit as a private control for the failure-cost tests.
# It can stop a converging path. No solver setting selects it.
_SHARE_PATH_BUDGET = False
#: Chord Reynolds number [-] below which convergence is uncertain in the section sweeps.
_LOW_RE_WARNING = vii._FULL_LU_RE
#: Largest wake length over the chord [-] without a warning. The far-wake model drives the wake shape
#: factor H to 1 at a finite distance behind the trailing edge, so no state exists beyond, and a longer
#: wake does not converge. Measured at Re 1e6 with the default settings (NACA 0012 and 4412, 0, 4 and
#: 8 deg, wakes up to 3 chords): H reaches 1 at about 1.8 chords (NACA 4412, 4 deg) to more than 3
#: chords (8 deg); see test_wake_shape_factor_reaches_one_behind_the_limit. The limit is below the
#: smallest of these distances. The Squire-Young drag is already converged at a wake length of 0.5
#: chords (within 0.1 % up to 1.5 chords at 4 deg).
WAKE_LENGTH_LIMIT = 1.5
#: Number of wake stations behind the trailing edge that the near-wake sawtooth check reads [-].
WAKE_SAWTOOTH_STATIONS = 10
#: Largest near-wake sawtooth index (see :func:`wake_sawtooth_index`) of a converged solution without
#: a warning [-]. A converged solution can hold a false odd-even (sawtooth) pattern of theta, ue and
#: the wake sources behind the trailing edge. That pattern lowers the trailing-edge ue and, through the
#: Kutta condition, the circulation (Cl about half of the correct value). Measured (NACA 0012, sharp
#: trailing edge, Re 1e6, 0 to 4 deg, 160 to 320 panels, both start paths): index 0.004 to 0.009 on the
#: correct solutions, 0.42 to 0.94 on the false ones. XFOIL 6.99 on the same nodes (black box) gives a
#: smooth wake with index 0.03 to 0.05. Survey of other converged solutions (NACA 0012,
#: 0018, 2412, 4412, blunt and sharp trailing edge, -4 to 12 deg, 160 and 240 panels, Re 1e6; also
#: Re 2e5 and 3e6, ground effect): at most 0.08 with a blunt trailing edge; with a sharp trailing edge,
#: values from 0.05 to 0.23 occur (NACA 4412, 2 to 12 deg) and 0.39 in ground effect (NACA 4412, h/c
#: 0.3, 0 deg). The limit 0.3 is a code setting between the largest free-air value of the survey and
#: the smallest false value; it flags the gross cases only. Sharp-trailing-edge solutions with an
#: index from about 0.05 to 0.3 can also have a lower Cl (NACA 4412, 160 panels, 8 deg: index 0.11,
#: Cl about 5 % below the 240-panel value); the check does not flag them.
WAKE_SAWTOOTH_LIMIT = 0.3
#: Two angles closer than this are the same angle [deg]: for the work budgets, the best attempt at the angle
#: and the number of continuation steps (a round-off tolerance).
ANGLE_MATCH_DEG = 1e-9
#: A failed quasi-simultaneous cold-start attempt that stops above this residual ends the cold start [-].
COLD_SKIP_RESIDUAL = 1e-2
#: Largest number of start angles of the retry after a rejected sharp-edge candidate (see
#: :func:`_rejection_retry`) [-].
REJECTION_RETRY_STARTS = 3
REJECTION_RETRY_NOTE = ("sharp-edge retry: a candidate with an excessive wake source was rejected; the angle "
                        "was solved by a warm start from a cold start at a smaller angle")
#: Smallest absolute difference of Cl, Cd or Cm [-] between two converged solutions of the same
#: closed sharp-edge case that still counts as two solutions. Two solves of one route agree to about
#: the round-off of the solver: measured 3e-11 or less on the sample of the two-solution tests
#: (NACA 0012, 2412 and 4412, 160 and 240 panels, Re 5e5 and 1e6, 4 to 8 deg). Two discrete
#: solutions differ much more: 2.7e-2 to 9.2e-2 in Cl on the four cases reproduced here (the
#: recorded study reports paired differences up to 9.2e-2). The limit is 100 times the default
#: Newton tolerance (1e-6), far above the same-route round-off and far below the branch
#: differences. It does not scale with the Newton tolerance: the check runs only when the
#: tolerance is well below the limit, 100 * tol <= TWO_SOLUTION_TOL (see
#: :func:`two_solution_check_allowed`). In float32 the check uses a larger limit (see
#: :func:`two_solution_tolerance`).
TWO_SOLUTION_TOL = 1e-4
#: Angle steps [deg] of the seed solves of the two-solution check: the solver solves
#: at this distance below the angle, then warm starts the angle. Both the sweep
#: (warm-primary) and the single-angle (cold-primary) entries try these seeds; a
#: step below 0 deg for a positive angle uses the 0 deg seed, and a sweep also
#: tries its previous converged angle. The branch that a warm start reaches
#: depends on the seed: at a closed NACA 4412 (160 panels, Re 1e6, 8 deg) the
#: 1 deg seed keeps the cold solution and the 2 deg seed reaches the sweep
#: solution; at 240 panels and 6 deg it is the reverse. The check tries each
#: seed until one finds a second solution.
TWO_SOLUTION_SEED_STEPS = (1.0, 2.0, 3.0, 4.0)
#: Factor [-] on the float32 tolerance floor below which the two-solution check uses a float32
#: solve that did not meet the stop tests (see :func:`_stalled_in_float32`). It covers the stalls
#: of the float32 test workload (largest residual up to 5.4e-6 at a floor of 2e-6).
TWO_SOLUTION_STALL_FACTOR = 3.0
#: Start of the reason note of an angle with two converged solutions.
TWO_SOLUTION_NOTE = "two converged solutions"
#: Note of a converged angle of a closed sharp edge when the two-solution check is off
#: (``check_two_solutions=False``) or refused because the Newton tolerance is too large.
TWO_SOLUTION_UNCHECKED_NOTE = "not checked for a second converged solution"
#: Note of a converged angle of a closed sharp edge when the Newton tolerance is not well
#: below the comparison limit (see :func:`two_solution_check_allowed`).
TWO_SOLUTION_TOLERANCE_NOTE = (f"{TWO_SOLUTION_UNCHECKED_NOTE}: "
                               "the Newton tolerance is too large for the comparison limit")
#: Start of the note of a converged angle whose two-solution check stopped before its last route
#: (for example at its work limit or at a singular linear system).
TWO_SOLUTION_STOPPED_NOTE = "not fully checked for a second converged solution"
#: Gap of the minimally opened section of the two-solution check, as a fraction of the section
#: chord [-]. It is 1 % above :data:`ventorum.panel2d.solver.SHARP_TE_GAP`, so the layout takes the
#: blunt-edge path (one gap panel, a regular inviscid system).
OPENED_EDGE_GAP = 1.01 * SHARP_TE_GAP


class TransitionResolutionWarning(Warning):
    """A converged solution has a large station change at or after transition."""


@dataclass(frozen=True)
class StopRules:
    """Early-stop rules of the viscous solver (fail fast).

    Attributes
    ----------
    stall_window : int
        Stagnation stop of a Newton solve: the solve stops when its
        smallest residual has not fallen by the factor ``stall_factor`` in
        the last ``stall_window`` iterations (window restarted when omega
        changes and, at omega = 1, when the structure changes) [-]. 0
        switches the stagnation stops off, and also the end of the cold
        start after a failed quasi-simultaneous first estimate.
    stall_factor : float
        Factor of the stagnation stop [-], in (0, 1).
    divergence_factor : float
        Divergence stop of a Newton solve: the solve stops when, at
        omega = 1, the residual exceeds this factor times its smallest
        earlier value [-]. 0 switches the rule off.
    work_budget : int
        Largest sum of Newton iterations of the attempts at one angle
        (warm start, halved angle steps from a converged neighbour, the
        solve at the angle in the last step of the continuation path and
        the cold start at the angle) [-]. The length of the continuation
        path does not change this limit. 0 removes all budgets.
    cold_start_budget : int
        Largest sum of Newton iterations of the cold start at the
        zero-lift angle of the continuation path [-] (see
        :data:`COLD_START_BUDGET`). 0 means no budget.
    step_budget : int
        Largest sum of Newton iterations of one step of the continuation
        path, halved steps included, without the solves at the angle
        itself [-] (see :data:`STEP_BUDGET`). 0 means no budget.
    lm_trials : int
        Largest number of damping values (one linear solve each) of a
        Levenberg-Marquardt fallback step of a Newton iteration after a
        fallback step of the same Newton solve found no decrease of the
        residual above the stagnation floor [-], at least 1 (the fallback
        steps before that try :data:`ventorum.panel2d.vii.LM_TRIALS`
        values; see :func:`ventorum.panel2d.vii.newton_solve`).
    """

    stall_window: int = vii.STALL_WINDOW
    stall_factor: float = vii.STALL_FACTOR
    divergence_factor: float = vii.DIVERGENCE_FACTOR
    work_budget: int = WORK_BUDGET
    lm_trials: int = vii.LM_RETRY_TRIALS
    cold_start_budget: int = COLD_START_BUDGET
    step_budget: int = STEP_BUDGET

    def __post_init__(self):
        if int(self.stall_window) != self.stall_window or self.stall_window < 0:
            raise ValueError(f"stall_window must be an integer >= 0, got {self.stall_window}.")
        if not 0.0 < self.stall_factor < 1.0:
            raise ValueError(f"stall_factor must lie in (0, 1), got {self.stall_factor}.")
        if not (self.divergence_factor == 0.0 or self.divergence_factor > 1.0):
            raise ValueError(f"divergence_factor must be 0 (off) or larger than 1, got {self.divergence_factor}.")
        if int(self.work_budget) != self.work_budget or self.work_budget < 0:
            raise ValueError(f"work_budget must be an integer >= 0, got {self.work_budget}.")
        if int(self.lm_trials) != self.lm_trials or self.lm_trials < 1:
            raise ValueError(f"lm_trials must be an integer >= 1, got {self.lm_trials}.")
        for name in ("cold_start_budget", "step_budget"):
            value = getattr(self, name)
            if int(value) != value or value < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {value}.")


class _BudgetUsedUp(Exception):
    """The work budget of an angle is used up."""


class _StageBudgetUsedUp(Exception):
    """The work budget of a stage of the continuation path is used up."""


class _Stage:
    """A stage of the continuation path: its name, its work budget and its work."""

    def __init__(self, name: str, kind: str, budget: int):
        self.name = name
        self.kind = kind
        self.budget = int(budget)
        self.iterations = 0

    def label(self) -> str:
        """Return the name of the budget of the stage."""
        return f"{self.kind} budget of {self.budget} Newton iterations"


class _AngleWork:
    """Work counters, work budgets and early-stop notes of one angle.

    ``iterations`` counts the Newton iterations charged to the work
    budget of the angle (the solves at the angle itself, and all solves
    outside the continuation path). ``path_iterations`` counts the Newton
    iterations of the continuation path at other angles (the cold start at
    the zero-lift angle and the solves of its steps), which are charged to
    the budget of their stage. The result gives the sum of the two actual
    counts. A reused solve reserves the same allowance as before, so it
    cannot give a later attempt more iterations.

    ``edge_iterations`` counts the Newton iterations of the sharp-edge
    retry (see :func:`_retry_edge`). While ``edge_active`` is True, a
    solve uses the separate allowance of one angle work budget, and its
    iterations do not use the budget of the angle. The work counters of
    the result include them.

    ``cut`` is True when the budget of the angle stopped a solve before its
    own iteration limit.
    """

    def __init__(self, alpha, rules: StopRules):
        self.alpha = float(alpha)
        self.rules = rules
        self.iterations = 0
        self.path_iterations = 0
        self.long_path = False
        self.reused_iterations = 0
        self.targets = {}
        self.probe = None
        self.edge_split = None
        self.edge_active = False
        self.edge_iterations = 0
        self.linear_solves = 0
        self.solves = 0
        self.notes = []
        self.retry_notes = []
        self.best = None
        self.stage = None
        self.rejected = False
        self.cut = False

    def _stage_of(self, alpha):
        """Return the stage that a solve at ``alpha`` [deg] is charged to, or None (the angle budget).

        The last continuation step ends at the angle up to round-off (``a0 + (alpha - a0) * n / n``), so
        a solve within ANGLE_MATCH_DEG of the angle is a solve at the angle.
        """
        if self.stage is None or (alpha is not None and abs(float(alpha) - self.alpha) <= ANGLE_MATCH_DEG):
            return None
        return self.stage

    def cap(self, max_iter: int, alpha=None) -> int:
        """Return the iteration limit of the next Newton solve (at ``alpha`` [deg], None: the angle)."""
        if self.rules.work_budget <= 0:
            return int(max_iter)
        if self.edge_active:
            return int(min(max_iter, self.rules.work_budget - self.edge_iterations))
        stage = self._stage_of(alpha)
        if stage is not None and stage.budget > 0:
            max_iter = min(max_iter, stage.budget - stage.iterations)
        if stage is None or self.long_path:
            max_iter = min(max_iter, self.remaining())
        return int(max_iter)

    def remaining(self) -> int:
        """Return the iterations left in the angle budget when it is on."""
        used = self.iterations + self.reused_iterations
        if self.long_path:
            used += self.path_iterations
        return int(self.rules.work_budget - used)

    def check(self, max_iter: int, alpha=None) -> int:
        """Return the iteration limit of the next Newton solve; raise when its budget is used up."""
        cap = self.cap(max_iter, alpha)
        if cap <= 0:
            if self.long_path and self.remaining() <= 0:
                raise _BudgetUsedUp()
            raise _StageBudgetUsedUp() if self._stage_of(alpha) is not None else _BudgetUsedUp()
        return cap

    def add(self, setup, res, cap: int, max_iter: int):
        """Count a Newton solve; mark a stop at a limit below max_iter as a budget stop."""
        stage = self._stage_of(setup.sys.alpha)
        if self.edge_active:
            if res.status == "max_iter" and cap < max_iter:
                res.status = "budget"
                res.reason = (f"edge retry allowance of {self.rules.work_budget} Newton iterations used up. "
                              f"{res.reason}")
            self.edge_iterations += int(res.iterations)
            self.linear_solves += int(res.linear_solves)
            self.solves += 1 + bool(res._first_stop) + getattr(res, "_station_solves", 0)
            return
        if res.status == "max_iter" and cap < max_iter:
            res.status = "budget"
            angle_limit = stage is None or (self.long_path and cap == self.remaining())
            self.cut = self.cut or angle_limit
            if angle_limit:
                label = f"work budget of {self.rules.work_budget} Newton iterations per angle"
            else:
                label = f"{stage.label()} ({stage.name})"
            # Keep the Newton diagnosis, also when only the outputs failed the test.
            res.reason = f"{label} used up. {res.reason}"
            if angle_limit:
                self.note(f"{label} used up")
        if stage is None:
            self.iterations += int(res.iterations)
        else:
            stage.iterations += int(res.iterations)
            self.path_iterations += int(res.iterations)
        self.linear_solves += int(res.linear_solves)
        self.solves += 1 + bool(res._first_stop) + getattr(res, "_station_solves", 0)
        self.rejected = self.rejected or getattr(res, "_rejected", False)
        if res._first_stop:
            self.retry_notes.append(f"stage at alpha = {setup.sys.alpha:g} deg: {res.reason}")
        # Only a solve of the discretisation of the solver can be the result of the angle: a solve of the
        # wake-weight continuation with the mean weights at the first interior station is a path step.
        if (abs(float(setup.sys.alpha) - self.alpha) <= ANGLE_MATCH_DEG
                and getattr(setup, "wake_weights", "length") == "length"
                and (self.best is None or res.residual < self.best[1].residual)):
            self.best = (setup, res)

    def note(self, text: str):
        """Record an early stop of the chain of attempts."""
        if text not in self.notes:
            self.notes.append(text)

    def counters(self) -> dict:
        """Return the work counters of the angle (continuation path included)."""
        return {"newton_iterations": self.iterations + self.path_iterations + self.edge_iterations,
                "linear_solves": self.linear_solves, "newton_solves": self.solves}


@dataclass
class ViscousResult:
    """Results of the 2D viscous panel solver.

    For an array of angles every field is an array (or a list) with one
    entry per angle, in the input order. The coefficients use the
    reference chord (see :func:`solve_viscous`, ``chord_ref``). The loads
    and distributions of an angle that did not converge are NaN.

    Attributes
    ----------
    alpha : float or np.ndarray
        Angle of attack [deg].
    Cl : float or np.ndarray
        Surface pressure lift coefficient [-] in free air and in ground effect.
    Cl_circulation : float or np.ndarray
        Lift coefficient from the total circulation (2 Gamma / c) [-].
    Cd : float or np.ndarray
        Profile drag coefficient, Squire-Young at the wake end [-]. With
        ``base_drag=True`` it includes the base drag of a blunt edge.
    Cd_friction : float or np.ndarray
        Skin-friction drag coefficient from the surface integration [-].
    Cd_pressure : float or np.ndarray
        Wall pressure drag coefficient [-]. With ``base_drag=True`` it
        includes the base drag of a blunt edge.
    Cm : float or np.ndarray
        Pitching moment coefficient about the moment reference point
        (pressure only) [-]: ``moment_ref`` of :func:`solve_viscous`, by
        default the quarter-chord point on the chord line of the
        reference geometry. With ``base_drag=True`` the base drag changes
        only the transfer of the moment from the quarter chord of the
        solved contour.
    transition_positions : tuple of float or list of tuple
        Transition x/c on the upper and lower side [-] (1.0 when the layer
        stays laminar to the trailing edge). x/c is the projection on the
        chord line of the reference geometry, the same measure as the
        forced transition ``xtr`` of :func:`solve_viscous`.
    separation_flags : tuple of bool or list of tuple
        Check ``converged`` for each angle first. For a converged angle,
        each flag is True if skin friction is negative at a station on
        that side (upper, lower). For a failed angle, the flags
        ``(False, False)`` have no meaning. See ``reason`` for the cause.
    Cp : np.ndarray or list of np.ndarray
        Pressure coefficient at the nodes [-].
    H : np.ndarray or list of np.ndarray
        Shape factor at the nodes [-].
    theta : np.ndarray or list of np.ndarray
        Momentum thickness at the nodes [m].
    Cf : np.ndarray or list of np.ndarray
        Skin-friction coefficient (based on ue) at the nodes [-].
    iterations : int or np.ndarray
        Newton iterations [-].
    residual : float or np.ndarray
        Largest absolute residual of the final iterate [-].
    converged : bool or np.ndarray
        True when the residual, structure and output tests pass at full coupling.
    coordinates : np.ndarray or list of np.ndarray
        Node coordinates of the returned distributions [m]. See
        ``return_solve_mesh`` in :func:`solve_viscous`.
    reason : str or list of str
        Convergence status or failure reason. A station comparison gives
        the absolute gaps in Cl, Cd and Cm [-] or states why they are unavailable.
    Cl_pressure : float or np.ndarray
        Lift coefficient from the surface pressure integration [-].
    delta_star : np.ndarray or list of np.ndarray
        Displacement thickness at the nodes [m].
    ue : np.ndarray or list of np.ndarray
        Edge velocity over the free-stream speed at the nodes [-].
    wake : dict or list of dict
        Wake line coordinates [m], theta [m], H [-] and ue [-].
    newton_iterations : int or np.ndarray
        Work of the angle: sum of the Newton iterations of all its Newton
        solves (warm start, halved angle steps, cold start and continuation,
        failed attempts included) [-].
    linear_solves : int or np.ndarray
        Newton directions and damping trials over all attempts [-].
        Refinement and a full LU retry count as part of the same direction.
    newton_solves : int or np.ndarray
        Number of Newton solves (attempts) of the angle [-].
    details : dict or list of dict
        Continuation details (reached deflection and step history). For an
        array of angles it is always a list of dicts with one entry per
        angle, in the input order (an empty dict for an angle without
        details); for one angle it is a dict. After
        an internal mesh of a sparse section, ``"internal_mesh"`` gives the
        node counts of the solve mesh and of a finer check mesh, and the
        differences of Cl, Cd and Cm [-] (finer minus solve, NaN when the
        check did not converge). ``"near_wake"`` gives the near-wake
        source-oscillation diagnostic of a converged angle: A4 of the first
        wake sources, of theta and of ue (see
        :func:`ventorum.panel2d.vii.near_wake_oscillation`) and the three
        station traces. It is evidence for a mesh review: it changes no
        load, flag or trust score. After a closed sharp trailing edge with two
        converged solutions, ``"two_solutions"`` gives ``trust_rating``
        ("UNRELIABLE" when a load difference is above its ``limits`` entry,
        else "MODERATE": one step below the highest rating), the
        ``tolerance`` of the comparison [-], the ``limits`` and the
        ``spread`` of Cl, Cd and Cm [-], the ``selected_route``, the
        ``note`` (the reason text), the full results of both starts
        (``primary``, which the public loads keep, and ``other``: row dicts
        with the fields of this class, the array fields included), the
        minimally opened section (``opened_edge``: its Cl, Cd and Cm [-], the
        ``gap`` [fraction of the chord], the ``route``, ``converged``, the
        ``nearest_branch`` ("primary" or "other") and the ``distances`` to
        both, each the largest absolute difference of Cl, Cd or Cm; a failed
        solve has a ``reason`` instead of the loads) and the
        work of the check (``check_work``: the ``route`` of the other start
        and its ``newton_iterations``, ``linear_solves`` and
        ``newton_solves`` [-], which are not in the public counters; the work
        of the opened section is added to them). A
        spread within the limits also gives ``uncertainty``: the same
        differences as an uncertainty of the loads.
        ``"rejected_other"`` records an other start whose converged solution
        failed an acceptance test of the solver (so it is not a second
        solution and no note is added): its ``route``, ``reason``, Cl, Cd and
        Cm [-] and its work counters. ``"two_solution_check"`` records a
        check that did not try all its routes: ``stopped`` gives the reason
        (for example its work limit or a singular linear system), with the
        ``route`` of the stop and the work counters, and the reason of the
        angle has a note. ``skipped`` gives the reason of a comparison that
        was not possible. See :data:`TWO_SOLUTION_TOL` and
        :func:`_two_solution_check`. When numbers of the result come from a
        2D panel Tenuon kernel, also through a cached matrix that a Tenuon
        kernel assembled earlier, each details dict also holds
        ``"dispatch": {"backend": "tenuon"}``.
    transition_H_drop : tuple of float or list of tuple
        Largest drop of the shape factor H between two successive stations
        from the last laminar station to the trailing edge, on the upper
        and lower side [-]. NaN when a side stays laminar or the angle did
        not converge. The panel density guidance of the XFOIL user primer
        is a drop of at most 1 per station.
    transition_ue_change : tuple of float or list of tuple
        Largest absolute change of ue/Vinf between two successive stations
        in the same interval, on the upper and lower side [-]. NaN as for
        ``transition_H_drop``. The guidance is at most 0.05 per station.
    edge_retry : bool or np.ndarray
        True when the result of the angle comes from the sharp-edge retry
        on a mesh with the last panel of one side bisected (see the
        theory manual). The reason of the angle names the side and the
        panel count. Check the loads of these angles on a finer mesh.
    trip_diagnostics : dict or list of dict
        For each side (upper, lower), requested and achieved x/c, side_min,
        last_station and raw_fraction [-]. The status is free, forced,
        displaced, earlier_natural, unused or failed. The achieved position
        and fraction are NaN without transition or on failure.
    load_suitability : dict or list of dict
        Evidence for load checks on the solve mesh. An empty dict means
        failure. See reason. Each side gives recovery, open tail extent,
        displacement thickness over chord and local Re_theta [-]. The row
        also gives wake Re_theta [-], the warm start angle [deg] and the
        available history, station and mesh comparisons of Cl, Cd, Cm [-].
        An empty comparison means that no difference is available.
    """

    alpha: float | np.ndarray
    Cl: float | np.ndarray
    Cd: float | np.ndarray
    Cd_friction: float | np.ndarray
    Cd_pressure: float | np.ndarray
    Cm: float | np.ndarray
    transition_positions: tuple | list
    separation_flags: tuple | list
    Cp: np.ndarray | list
    H: np.ndarray | list
    theta: np.ndarray | list
    Cf: np.ndarray | list
    iterations: int | np.ndarray
    residual: float | np.ndarray
    converged: bool | np.ndarray
    coordinates: np.ndarray | list
    reason: str | list = ""
    Cl_pressure: float | np.ndarray = 0.0
    delta_star: np.ndarray | list = field(default_factory=list)
    ue: np.ndarray | list = field(default_factory=list)
    wake: dict | list = field(default_factory=dict)
    newton_iterations: int | np.ndarray = 0
    linear_solves: int | np.ndarray = 0
    newton_solves: int | np.ndarray = 0
    Cl_circulation: float | np.ndarray = 0.0
    details: dict | list = field(default_factory=dict)
    transition_H_drop: tuple | list = (float("nan"), float("nan"))
    transition_ue_change: tuple | list = (float("nan"), float("nan"))
    edge_retry: bool | np.ndarray = False
    trip_diagnostics: dict | list = field(default_factory=dict)
    load_suitability: dict | list = field(default_factory=dict)

    @property
    def reached_deflection(self):
        """Return the reached flap deflection [deg]."""
        if isinstance(self.details, list):
            return [d.get("reached_deflection") if isinstance(d, dict) else None for d in self.details]
        return self.details.get("reached_deflection") if isinstance(self.details, dict) else None

    @property
    def step_history(self):
        """Return the continuation step history (deflection, converged, iterations)."""
        if isinstance(self.details, list):
            return [d.get("step_history") if isinstance(d, dict) else None for d in self.details]
        return self.details.get("step_history") if isinstance(self.details, dict) else None

    @property
    def x_transition(self):
        """Return the transition positions (alias of transition_positions)."""
        return self.transition_positions

    @property
    def separated(self):
        """Return separation_flags. Use them only where converged is True."""
        return self.separation_flags


def trace_wake_streamline(bodies, alpha_deg: float, wake_length: float = 1.0, n_wake_panels: int = 30,
                          height=None) -> np.ndarray:
    """Return the wake line of the viscous solver for one body.

    The line starts at the trailing edge along the bisector of the two
    trailing-edge panels and follows the inviscid streamline (see
    :mod:`ventorum.panel2d.coupling`).

    Parameters
    ----------
    bodies : np.ndarray, AirfoilShape, or list of one of them
        Airfoil coordinates in Selig order [m] (one body), or a shape.
    alpha_deg : float
        Angle of attack [deg].
    wake_length : float
        Wake length over the chord [-].
    n_wake_panels : int
        Number of wake panels.
    height : float or None
        Height above the ground [m], or None for free air.

    Returns
    -------
    np.ndarray
        Wake node coordinates, shape (n_wake_panels + 1, 2) [m].
    """
    body = _single_body(bodies)
    cp.check_wake_inputs(n_wake_panels, wake_length)
    cp.check_flow_inputs(alpha_deg, height)
    return cp.build_coupling_system(body, alpha_deg, height=height, wake_length=wake_length,
                                    n_wake=n_wake_panels).wake_nodes


def _single_body(bodies):
    """Return the only body (an (N, 2) array or an AirfoilShape), or raise ValueError for several bodies."""
    if isinstance(bodies, (list, tuple)):
        if len(bodies) != 1:
            raise ValueError(
                f"solve_viscous supports one body (a plain flap is part of the single-element geometry); "
                f"got {len(bodies)} bodies."
            )
        bodies = bodies[0]
    if isinstance(bodies, AirfoilShape):
        return bodies
    arr = np.asarray(bodies, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"The body must be an (N, 2) array, got shape {arr.shape}.")
    return arr


def resolve_body(bodies, chord_ref=None, moment_ref=None):
    """Return the coordinates and the reference values of the one body of a viscous solve.

    Parameters
    ----------
    bodies : np.ndarray, AirfoilShape, or list of one of them
        Airfoil coordinates in Selig order [m], or a shape.
    chord_ref : float or None
        Explicit reference chord [m], or None for the default.
    moment_ref : tuple of float or None
        Explicit moment reference point (x, y) [m], or None for the
        default.

    Returns
    -------
    body : np.ndarray
        Coordinates, shape (N, 2) [m].
    chord_ref : float
        Reference chord [m] (see
        :func:`ventorum.panel2d.solver.resolve_reference`).
    moment_ref : tuple of float
        Moment reference point (x, y) [m].
    pivot : tuple of float
        Default pivot of the ground-effect placement [m]: the quarter-chord
        point on the chord line of the reference geometry.
    """
    body = _single_body(bodies)
    chord, moment, pivot = resolve_reference(body, check_chord_ref(chord_ref), moment_ref)
    coords = body.coords if isinstance(body, AirfoilShape) else body
    from ventorum.panel2d.solver import _check_body_geometry

    _check_body_geometry(coords)
    return coords, chord, moment, pivot


def _finite_real(value):
    """Return True for a finite real scalar that is not a boolean."""
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def check_base_drag(base_drag):
    """Raise a TypeError when *base_drag* is not True or False."""
    if not isinstance(base_drag, (bool, np.bool_)):
        raise TypeError(f"base_drag must be True or False, got {base_drag!r}.")


def _check_viscous_inputs(*, ncrit=9.0, xtr=(1.0, 1.0), tol=1e-6, max_iter=50, step_deg=2.5):
    """Check transition, Newton settings and the flap step [deg] before a solve."""
    if not _finite_real(ncrit) or ncrit <= 0:
        raise InputError(f"ncrit must be finite and positive, got {ncrit!r}.")
    if (not isinstance(xtr, (Sequence, np.ndarray)) or isinstance(xtr, (str, bytes))
            or (isinstance(xtr, np.ndarray) and xtr.ndim != 1) or len(xtr) != 2
            or not all(_finite_real(x) and 0 <= x <= 1 for x in xtr)):
        raise InputError(f"Give xtr as a pair (upper, lower) of finite values in [0, 1], got {xtr!r}.")
    if not _finite_real(tol) or not 0 < tol <= MAX_TOL:
        raise InputError(f"tol must be finite and in (0, {MAX_TOL:g}], got {tol!r}.")
    if not isinstance(max_iter, Integral) or isinstance(max_iter, bool) or max_iter < 1:
        raise InputError(f"max_iter must be an integer of at least 1, got {max_iter!r}.")
    if not _finite_real(step_deg) or step_deg <= 0:
        raise InputError(f"step_deg must be finite and positive [deg], got {step_deg!r}.")


class _UnitChordTransition(NamedTuple):
    """Trip positions [-] on the normalized section of the airfoil tool."""

    upper: float
    lower: float


def prepare_case(body, alpha, re, *, ncrit, xtr, height, height_reference, wake_length, n_wake, chord_ref=None,
                 moment_ref=None, pivot=None, reference=None, wake_weights="length", base_drag=False):
    """Return the CaseSetup of one angle, or raise a ValueError with the reason.

    *reference* is the stored reference geometry of an AirfoilShape input
    (or None). When it is given, the coupling system gets the coordinates
    with this reference geometry, so that the x/c of transition uses the
    chord line of the undeflected section of a flapped shape, as when the
    shape itself is given. *wake_weights* is the map of the interior wake
    stations (see :class:`ventorum.panel2d.vii.CaseSetup`); only the
    wake-weight continuation of :func:`finish_angle` uses "first_mean".
    *base_drag* adds the base loss of a blunt edge to the outputs (see
    :class:`ventorum.panel2d.vii.CaseSetup`).
    """
    _check_viscous_inputs(ncrit=ncrit, xtr=xtr)
    if reference is not None and not isinstance(body, AirfoilShape):
        body = AirfoilShape(coords=body, reference=reference)
    sys_ = cp.build_coupling_system(body, alpha, height=height, height_reference=height_reference, pivot=pivot,
                                    chord_ref=chord_ref, moment_ref=moment_ref, wake_length=wake_length,
                                    n_wake=n_wake)
    if isinstance(xtr, _UnitChordTransition):
        # Convert the station coordinates once for both the input and the
        # output. This keeps 1 as the free-transition flag even when the
        # trip is aft of a short coefficient reference chord.
        sys_.x_over_c *= sys_.chord_ref
    else:
        xtr = (float(xtr[0]), float(xtr[1]))
    return vii.CaseSetup(sys_, float(re), float(ncrit), xtr, wake_weights=wake_weights, base_drag=bool(base_drag))


def _attempt_setup(body, alpha, re, kw, ctl):
    """Reuse the coupling system at exactly the requested angle [deg] within one case."""
    if ctl is None or alpha != ctl.alpha:
        return prepare_case(body, alpha, re, **kw)
    weights = kw.get("wake_weights", "length")
    if weights not in ctl.targets:
        if ctl.targets:
            # Only the wake map changes. Build its own structure cache and trip diagnostics.
            ctl.targets[weights] = replace(next(iter(ctl.targets.values())), wake_weights=weights)
        else:
            ctl.targets[weights] = prepare_case(body, alpha, re, **kw)
    return ctl.targets[weights]


def warm_state(setup: vii.CaseSetup, prev_setup: vii.CaseSetup, prev: vii.CaseState) -> vii.CaseState:
    """Return a first estimate for a case from the converged state of a neighbouring angle.

    theta, delta_star and c are taken node by node and wake station by wake
    station (they change smoothly with the angle; the mass defect does not
    near the stagnation point). The mass defects follow from the edge
    velocity of the new case with the old sources. The structure
    (stagnation panel, transition intervals) is then updated.
    """
    _, ds_prev, _ = vii.host_edge(prev_setup, prev)
    st = prev.copy()
    xd = st.x.copy()
    xd[:, 1] = ds_prev
    ue_est, _, _ = vii.host_edge(setup, prev)
    vii.to_mixed(setup, st, xd, ue_est)
    vii._update_structure(setup, st)
    return st


_NUMPY = {"xp": np, "device": None, "dtype": None}


def _solve_one(setup, start, tol, max_iter, omega0, bk=None, ctl=None, *, retry_window=False):
    """Run the Newton solve of one case from a start state.

    With ``ctl`` (the work record of the angle) the solve uses its stop
    rules, its iteration limit is cut to the work budget that is left (the
    budget of the angle, or the budget of the stage of the continuation
    path), and its work is counted. _BudgetUsedUp (_StageBudgetUsedUp for
    a stage) is raised when no budget is left.
    """
    bk = _NUMPY if bk is None else bk
    rules = StopRules() if ctl is None else ctl.rules
    cap = int(max_iter) if ctl is None else ctl.check(max_iter, setup.sys.alpha)
    res = vii.newton_solve([setup], [start], tol=tol, max_iter=cap, omega0=[omega0], stall_window=rules.stall_window,
                           stall_factor=rules.stall_factor, divergence_factor=rules.divergence_factor,
                           lm_trials=rules.lm_trials, retry_window=retry_window, **bk)[0]
    if ctl is not None:
        ctl.add(setup, res, cap, max_iter)
    return res


def _cold_solve(setup, tol, max_iter, bk=None, ctl=None, *, retry=True):
    """Solve a case from a cold start.

    Three first estimates are tried in turn until one converges:

    1. direct marches on the inviscid edge velocity, with the coupling
       factor omega starting at 1/64 (see
       :func:`ventorum.panel2d.vii.newton_solve`);
    2. quasi-simultaneous marches (up to :data:`ventorum.panel2d.vii.QS_SWEEPS`
       under-relaxed sweeps, see :func:`ventorum.panel2d.vii.initial_state`),
       which pass a separation point, with omega = 1. A setup with the
       "first_mean" wake weights (the wake-weight continuation of
       :func:`finish_angle`) uses the :data:`ventorum.panel2d.vii.QS_PLAIN_SWEEPS`
       plain sweeps of the former first estimate instead: with the relaxed
       sweeps the continuation did not rescue a 15 deg flapped section;
    3. the direct marches with omega = 1.

    The attempt with the smallest residual is returned when none converges.
    A first estimate whose marches meet a singular linear system is
    skipped; when no first estimate exists, the result has the status
    "singular". With ``ctl`` (the work record of the angle) and the stagnation stops
    on, a failed attempt from the quasi-simultaneous marches that stopped
    by stagnation, divergence or a non-finite residual with a residual
    above COLD_SKIP_RESIDUAL ends the cold start: the third first estimate
    did not rescue such a case in the test sample. A failure of the first
    estimate does not end the cold start (the quasi-simultaneous marches
    often rescue it).
    Only the quasi-simultaneous estimate may retry once after a
    residual-window stop, within the same stage limit and angle budget.
    ``retry=False`` removes this retry. The cold start at the zero-lift
    angle of a continuation uses it: in the test sample no retry there
    converged, and each one used its full stage limit.

    The angle probe has the same first estimate and the same Newton
    steps as the second attempt until a residual-window stop, with one
    difference: the probe extends an unusable sweep set (up to
    :data:`ventorum.panel2d.vii.QS_EXTRA_SWEEPS` more sweeps, see
    :func:`ventorum.panel2d.vii.initial_state`), while the cold start and
    the restart pass ``extend=False``. Reuse the probe result only if that
    stop did not occur and the remaining allowance reaches the same
    stopping test. Otherwise repeat the solve from a copy of the initial
    state to keep the full retry history.
    """
    best = None
    direct = None
    if getattr(setup, "wake_weights", "length") == "first_mean":
        qs_sweeps, relax = vii.QS_PLAIN_SWEEPS, 1.0
    else:
        qs_sweeps, relax = vii.QS_SWEEPS, vii.QS_RELAX
    for sweeps, omega0 in ((0, 1.0 / 64.0), (qs_sweeps, 1.0), (0, 1.0)):
        res = None
        try:
            if ctl is not None:
                cap = ctl.check(max_iter, setup.sys.alpha)
            if sweeps and ctl is not None and ctl.probe is not None and ctl.probe[0] is setup:
                _, init, probe = ctl.probe
                # At the iteration limit Newton reports max_iter before it reports stagnation or divergence.
                same_stop = cap > probe.iterations or (cap == probe.iterations and probe.status in
                                                       ("max_iter", "not_finite"))
                if same_stop and not probe._window_stop:
                    res = probe
                    ctl.reused_iterations += int(res.iterations)
            elif not sweeps and direct is not None:
                init = direct
            else:
                try:
                    # No extension of an unusable sweep set: the third estimate follows.
                    init = vii.initial_state(setup, sweeps=sweeps, relax=relax, extend=False)
                except np.linalg.LinAlgError:
                    continue
                if not sweeps and ctl is not None:
                    # Newton changes its input in place. Both direct attempts start from the same march.
                    direct = init.copy()
            if res is None:
                res = _solve_one(setup, init, tol, max_iter, omega0, bk, ctl, retry_window=retry and sweeps > 0)
        except _StageBudgetUsedUp:
            # The budget of the stage of the continuation path is used up: keep the best attempt.
            if best is None:
                raise
            break
        if res.converged:
            return res
        if best is None or res.residual < best.residual:
            best = res
        if (ctl is not None and ctl.rules.stall_window > 0 and sweeps > 0
                and res.status in ("stagnation", "divergence", "not_finite") and not res.residual <= COLD_SKIP_RESIDUAL):
            ctl.note(f"cold start ended after a stop ({res.status.replace('_', '-')}) of the quasi-simultaneous "
                     f"first estimate with a residual above {COLD_SKIP_RESIDUAL:g}")
            break
    if best is None:
        best = vii.NewtonResult(None, None, False, 0, float("inf"),
                                "singular: the marches of every first estimate of the cold start meet a singular "
                                "linear system", 0, "singular")
    return best


def solve_viscous(
    bodies,
    alpha_deg,
    Re: float,
    *,
    mach: float = 0.0,
    ncrit: float = 9.0,
    xtr: tuple = (1.0, 1.0),
    height=None,
    max_iter: int = 50,
    tol: float = 1e-6,
    wake_length: float = 1.0,
    n_wake: int = 30,
    height_reference: str = "pivot",
    backend: str = "numpy",
    stall_window: int = vii.STALL_WINDOW,
    stall_factor: float = vii.STALL_FACTOR,
    divergence_factor: float = vii.DIVERGENCE_FACTOR,
    work_budget: int = WORK_BUDGET,
    lm_trials: int = vii.LM_RETRY_TRIALS,
    chord_ref: float | None = None,
    moment_ref: tuple[float, float] | None = None,
    check_input: bool = True,
    return_solve_mesh: bool = False,
    base_drag: bool = False,
    check_two_solutions: bool = True,
    hysteresis: bool = False,
) -> ViscousResult:
    """Solve 2D viscous flow with fully simultaneous boundary-layer coupling.

    The solver checks for local curvature errors and sparse nose spacing
    before the first march (see ``check_input``). A warning and the result
    reason identify each change. The original section sets the reference
    values and does not change.

    Parameters
    ----------
    bodies : np.ndarray, AirfoilShape, or list of one of them
        Airfoil coordinates in Selig order [m or chord units], or an
        :class:`ventorum.airfoil.AirfoilShape`. The reference geometry of
        the section (:func:`ventorum.panel2d.solver.section_reference`)
        gives the default reference chord, moment reference point and
        pivot; a shape with a deflected plain flap holds the geometry of
        the section before the deflection.
    alpha_deg : float or array_like
        Angle of attack [deg].
    Re : float
        Reynolds number of the reference chord [-]. Values below 1e5 give a warning.
    mach : float
        Free-stream Mach number [-]; only 0 is supported.
    ncrit : float
        Positive finite critical amplification exponent of the e^N method [-]. The default
        9 is the usual value of the e^N method for a low-disturbance wind
        tunnel. It is a code setting: no source in this repository
        confirms it yet.
    xtr : tuple of float
        Forced transition x/c pair (upper, lower) in [0, 1] [-].
        A value of 1.0 means free transition only. A value of zero
        requests a trip at the leading edge. Low Re_theta at the trip
        can prevent convergence of the turbulent layer.
        x/c is the projection of the
        point on the chord line of the reference geometry (see
        :func:`ventorum.panel2d.solver.section_reference`), from the
        leading edge le towards the trailing-edge midpoint te, over the
        reference chord: ``x/c = (p - le) . (te - le) / (|te - le| c)``, with
        c the reference chord (``chord_ref``). The divisor is c, not
        ``|te - le|``: with an explicit ``chord_ref`` other than ``|te - le|``,
        the trailing-edge midpoint is at ``x/c = |te - le| / c``. It does not
        change when the section is rotated, and the reported
        ``transition_positions`` use the same measure. For a deflected
        plain flap the input type matters: an
        :class:`ventorum.airfoil.AirfoilShape` gives the stored leading
        and trailing edges of the undeflected section, while a point
        array gives the leading edge and the trailing-edge midpoint of
        the deflected points. The same xtr can then give a different
        transition point (and a different Cd) for the two inputs.
    height : float or None
        Height above the ground [m] (of the pivot, the quarter-chord point
        on the chord line of the reference geometry, by default), or None
        for free air.
    max_iter : int
        Largest number of iterations per Newton solve [-], at least 1.
        One angle can require several solves.
    tol : float
        Positive limit on the largest absolute residual and the absolute
        changes in Cl, Cd, Cm and both transition positions x/c [-].
        The default is 1e-6. The upper limit is :data:`MAX_TOL` (1e-3).
    wake_length : float
        Wake length over the reference chord [-]. The default 1 is a code setting,
        not from a source. Measured reason: the Squire-Young drag changes
        by less than 0.1 % from 0.5 to 1.5 chords (NACA 4412, Re 1e6,
        4 deg; tests/test_panel2d_viscous_wake.py). A wake longer than
        :data:`WAKE_LENGTH_LIMIT` (1.5 section chords) gives a UserWarning and a note in
        the reason of each angle: it does not converge, because the wake
        shape factor of the wake model reaches 1 at a finite distance
        behind the trailing edge (see ``docs/theory/panel2d_viscous.md``).
    n_wake : int
        Number of wake panels.
    height_reference : {"pivot", "trailing_edge"}
        Reference point of the height.
    backend : {"numpy"}
        Backend of the sequential solver (the batch solver
        :func:`ventorum.panel2d.viscous_batch.solve_viscous_batch` runs on
        torch).
    stall_window : int
        Stagnation stop of each Newton solve: it stops when its smallest
        residual has not fallen by the factor ``stall_factor`` in the last
        ``stall_window`` iterations (window restarted when omega changes
        and, at omega = 1, when the structure changes), or when, at
        omega = 1, the line search and the Levenberg-Marquardt fallback
        both fail twice on the same state [-]. 0 switches both rules off,
        and also the end of the cold start after a failed
        quasi-simultaneous first estimate.
    stall_factor : float
        Factor of the stagnation stop [-], in (0, 1).
    divergence_factor : float
        Divergence stop of each Newton solve: it stops when, at omega = 1,
        the residual exceeds this factor times its smallest earlier value
        [-]. 0 switches the rule off.
    work_budget : int
        Largest sum of Newton iterations of the attempts at one angle
        [-]. The continuation path from the zero-lift angle has its own
        budgets (:data:`COLD_START_BUDGET` for its cold start and
        :data:`STEP_BUDGET` for each step, see :class:`StopRules`).
        0 removes all budgets.
    lm_trials : int
        Largest number of damping values (one linear solve each) of a
        Levenberg-Marquardt fallback step of a Newton iteration after a
        fallback step of the same Newton solve found no decrease of the
        residual above the stagnation floor [-], at least 1 (the fallback
        steps before that try :data:`ventorum.panel2d.vii.LM_TRIALS`
        values; see :func:`ventorum.panel2d.vii.newton_solve`). The angles
        that converge do not depend on it in the test sample; it cuts the
        linear solves of failed attempts.
    chord_ref : float or None
        Reference chord [m] of the coefficients, of the Reynolds number,
        of x/c and of the wake length, positive. It wins over the
        reference geometry. Default: the reference chord of the section
        (see :func:`ventorum.panel2d.solver.section_reference`): for a
        flapped shape the chord of the section before the deflection, as
        in thin-airfoil theory (Glauert 1927); else the chord of the
        section as given, the distance from the leading edge to the
        trailing-edge midpoint (see
        :func:`ventorum.panel2d.solver.section_chord`). A flapped section
        given as an array has a shorter chord than the undeflected
        section: give ``chord_ref``, or give the flapped shape.
    moment_ref : tuple of float or None
        Moment reference point (x, y) [m] in the section frame. It wins
        over the reference geometry. Default: the quarter-chord point on
        the chord line of the reference geometry, 0.25 of the way from
        its leading edge to its trailing-edge midpoint (see
        :func:`ventorum.panel2d.solver.reference_point`). It does not move
        the pivot.
    check_input : bool
        True (default) checks the section for an isolated coordinate
        error near the leading edge and corrects it locally before the
        solve. It also checks sparse sections for uneven nose spacing
        (see the theory manual). In free air it permits one local
        bisection if the energy equation stalls at a sharp trailing
        edge. False solves the section as given.
    return_solve_mesh : bool
        True returns the coordinates and distributions on the solve
        mesh. By default the solver returns one value per input node.
        After a trailing-edge bisection it omits the added midpoint.
        After redistribution it interpolates each surface field linearly
        in the spline parameter [m]. The loads, wake, transition and
        convergence data always come from the solve mesh. After
        redistribution the solver also solves a finer internal mesh and
        reports the load differences as an uncertainty of the fixed
        internal mesh (``details`` and ``reason``).
    base_drag : bool
        True adds the base pressure loss of a blunt trailing edge to
        ``Cd`` and ``Cd_pressure`` (S. F. Hoerner 1965, as applied by
        F. Grasso 2014, eq. 1) and transfers this force to the moment
        reference point. False (default) reports the uncorrected values.
        The option does not change the solution. The correlation is for
        a fully separated turbulent base. It can give too much drag for a
        gap smaller than the boundary-layer thickness at the trailing
        edge, as on the default open NACA sections. See the theory
        manual.
    check_two_solutions : bool
        True (default) runs the two-solution check at each converged
        angle of a closed sharp trailing edge (see
        :func:`_two_solution_check`): the same case is solved once more
        from the other start route, and a second converged solution gives
        a note and a trust flag. The check runs only when the Newton
        tolerance ``tol`` is well below the comparison limit
        (``100 * tol <= TWO_SOLUTION_TOL``, see
        :func:`two_solution_check_allowed`); a looser tolerance refuses
        the check and notes that. False skips the check. In both cases the
        reason of each converged angle of a closed sharp edge then ends
        with "not checked for a second converged solution" (not where the
        descending pass of ``hysteresis`` found one). An open or
        blunt edge is never checked and gets no note. The check adds work
        but does not change the returned loads.
    hysteresis : bool
        False (default): one pass over the angles, as today. True: after
        that pass, a second pass solves every angle again from the highest
        one downward, started from the solution at the highest angle, or
        from the highest converged lower angle when the top did not
        converge, and keeps it as the down branch. For negative angles the
        first pass already runs downward from 0 deg, so the descending pass
        does not explore a negative-stall loop. The returned loads stay
        those of the first pass. Each row, up and down, has
        ``details["hysteresis"]`` with the common schema: ``branch``,
        ``other`` (Cl, Cd, Cm, converged and alpha_deg), signed
        ``difference`` (other minus this branch), ``differ`` (True when the
        two branches converged and a difference is above
        :data:`TWO_SOLUTION_TOL` in Cl, Cd or Cm), ``tolerance``,
        ``range_deg``, ``differing_deg`` (the list of differing angles
        [deg]), ``start`` (``"top"`` or ``"cold"``) and ``other_result``
        (the full other row). A differing pair gets the graded
        two-solution rating on both rows in ``details["two_solutions"]``
        and merges with an existing pair for the same root; one note per
        root stays in the reason. The two-solution check of the first pass
        is not repeated in the second pass. The option needs two distinct
        angles and costs one more solve per angle.

    Returns
    -------
    ViscousResult
        Loads, distributions, convergence data and work counters per angle.
        The loads and distributions of an angle that did not converge are
        NaN.

    Warns
    -----
    TransitionResolutionWarning
        One warning per call lists the converged angles with large changes
        in H or edge speed at transition on the solve mesh. The fields
        ``transition_H_drop`` and ``transition_ue_change`` give the values
        of each angle. Check Cd on a finer mesh.
    """
    _ktn.reset_tenuon_run()
    _check_viscous_inputs(ncrit=ncrit, xtr=xtr, tol=tol, max_iter=max_iter)
    cp.check_wake_inputs(n_wake, wake_length)
    cp.check_flow_inputs(alpha_deg, height)
    if not np.isfinite(mach) or abs(mach) > 1e-12:
        raise ValueError(f"Only mach=0.0 is supported in solve_viscous, got mach={mach}.")
    if backend != "numpy":
        raise ValueError(f"backend '{backend}' is not supported by solve_viscous; use 'numpy' "
                         "(solve_viscous_batch runs on torch).")
    if not isinstance(return_solve_mesh, (bool, np.bool_)):
        raise TypeError(f"return_solve_mesh must be True or False, got {return_solve_mesh!r}.")
    check_base_drag(base_drag)
    if not isinstance(check_two_solutions, (bool, np.bool_)):
        raise TypeError(f"check_two_solutions must be True or False, got {check_two_solutions!r}.")
    if not isinstance(hysteresis, (bool, np.bool_)):
        raise TypeError(f"hysteresis must be True or False, got {hysteresis!r}.")
    if not np.isfinite(Re) or Re <= 0.0:
        raise ValueError(f"Reynolds number must be positive, got {Re}.")
    rules = StopRules(stall_window=stall_window, stall_factor=stall_factor, divergence_factor=divergence_factor,
                      work_budget=work_budget, lm_trials=lm_trials)
    original, chord_ref, moment_ref, pivot = resolve_body(bodies, chord_ref, moment_ref)
    reference = getattr(_single_body(bodies), "reference", None)
    surface, input_note = _viscous_input(original, reference, check=check_input)
    mesh = _sparse_mesh(surface) if check_input and reference is None else None
    body = surface
    mesh_note = None
    if mesh is not None:
        body, stations, samples = mesh
        mesh_note = (f"The viscous solver used {len(body)} spline nodes for a sparse section "
                     f"with {len(surface)} input points.")
        warnings.warn(mesh_note, UserWarning, stacklevel=2)
    if input_note is not None or mesh is not None:
        reference = section_reference(original)
    wake_note = warn_long_wake(_wake_in_chords(_single_body(bodies), chord_ref, wake_length), "solve_viscous")
    is_scalar = np.ndim(alpha_deg) == 0
    alphas = np.atleast_1d(np.asarray(alpha_deg, dtype=np.float64))
    order_up, order_dn = sweep_order(alphas)
    kw = dict(ncrit=ncrit, xtr=xtr, height=height, height_reference=height_reference,
              wake_length=wake_length, n_wake=n_wake, chord_ref=chord_ref, moment_ref=moment_ref, pivot=pivot,
              reference=reference, base_drag=bool(base_drag))

    def sweep(nodes, detect=True, hysteresis_pass=True):
        """Solve all angles on one mesh and return the rows by angle.

        *detect* runs the two-solution check; *hysteresis_pass* runs the
        descending pass of the hysteresis option. The internal mesh check
        turns both off: it only needs the loads of the finer mesh.
        """
        rows_by_angle: dict[float, dict] = {}
        down_by_angle: dict[float, dict] = {}
        cache: dict = {"smoothed": input_note is not None,
                       "refine_edge": check_input and mesh is None and height is None,
                       "return_solve_mesh": return_solve_mesh,
                       "detect_two_solutions": detect}
        if mesh is not None and height is not None:
            cache["input_surface"] = surface
        states: dict = {}
        lu = _panel2d_lu() if Re > vii._FULL_LU_RE else contextlib.nullcontext()
        with lu, blas_single_thread():
            first_state = None
            prev = None
            for a in order_up:
                rows_by_angle[a], state = _solve_angle(nodes, a, Re, prev, tol, max_iter, kw, rules, cache)
                if rows_by_angle[a]["converged"]:
                    prev = states[a] = state
                    if first_state is None:
                        first_state = state
            prev = first_state
            for a in order_dn:
                rows_by_angle[a], state = _solve_angle(nodes, a, Re, prev, tol, max_iter, kw, rules, cache)
                if rows_by_angle[a]["converged"]:
                    prev = states[a] = state
            restart_false_branches(rows_by_angle, states, nodes, Re, tol, max_iter, kw, rules=rules,
                                   cache=cache)
            if hysteresis and hysteresis_pass and len(rows_by_angle) > 1:
                # Down branch: every angle again, from the highest one downward,
                # started from the solution at the highest angle. The two-solution
                # check of the first pass is not repeated.
                cache["detect_two_solutions"] = False
                top_angle = max(rows_by_angle)
                prev = states.get(top_angle)
                start_label = "top" if prev is not None else "cold"
                if prev is None and states:
                    prev = states[max(states)]
                for a in sorted(rows_by_angle, reverse=True):
                    down_by_angle[a], state = _solve_angle(nodes, a, Re, prev, tol, max_iter, kw, rules, cache)
                    if down_by_angle[a]["converged"]:
                        prev = state
                _attach_hysteresis(rows_by_angle, down_by_angle, start_label)
        return rows_by_angle

    out = sweep(body, detect=bool(check_two_solutions))
    if mesh is not None:
        # Give the input notes before the uncertainty note.
        add_note(list(out.values()), input_note)
        add_note(list(out.values()), mesh_note)
        _internal_mesh_check(out, surface, len(body), sweep)
    if mesh is not None and not return_solve_mesh:
        for row in out.values():
            coords = surface
            if height is not None and row["wake"]:
                coords = place_in_ground_effect([surface], row["alpha"], height, height_reference, pivot)[0]
            row["coordinates"] = coords
            for field_name in ("Cp", "ue", "H", "Cf", "theta", "delta_star"):
                row[field_name] = np.interp(samples, stations, row[field_name])
    rows = [out[float(a)] for a in alphas]
    add_note(rows, input_note)
    add_note(rows, mesh_note)
    add_note(rows, wake_note)
    _warn_low_re(rows, Re, "solve_viscous")
    bad = [r for r in rows if not r["converged"]]
    for r in bad:
        warnings.warn(f"solve_viscous: alpha = {r['alpha']:g} deg did not converge: {r['reason']}",
                      UserWarning, stacklevel=2)
    warn_wake_sawtooth(rows, "solve_viscous")
    warn_transition_rule(rows, "solve_viscous")
    warn_two_solutions(rows, "solve_viscous")
    if not check_two_solutions:
        _unchecked_two_solution_note(rows, body)
    elif not two_solution_check_allowed(tol):
        _unchecked_two_solution_note(rows, body, TWO_SOLUTION_TOLERANCE_NOTE)
    _warn_transition_resolution(rows, "solve_viscous")
    # The details of each angle: the near-wake diagnostic of a converged angle, and the continuation
    # or internal-mesh data when there is one. The two-solution entries ride in the same dicts.
    if _ktn.consume_tenuon_run():
        def _details(row):
            return {**row.get("details", {}), "dispatch": {"backend": "tenuon"}}
        details_value = _details(rows[0]) if is_scalar else [_details(r) for r in rows]
    else:
        details_value = rows[0].get("details", {}) if is_scalar else [r.get("details", {}) for r in rows]
    extra = {"details": details_value}
    if is_scalar:
        r = rows[0]
        return ViscousResult(**{k: r[k] for k in _FIELDS}, **extra)
    return ViscousResult(
        **extra,
        alpha=alphas,
        Cl=np.array([r["Cl"] for r in rows]),
        Cl_circulation=np.array([r["Cl_circulation"] for r in rows]),
        Cd=np.array([r["Cd"] for r in rows]),
        Cd_friction=np.array([r["Cd_friction"] for r in rows]),
        Cd_pressure=np.array([r["Cd_pressure"] for r in rows]),
        Cm=np.array([r["Cm"] for r in rows]),
        transition_positions=[r["transition_positions"] for r in rows],
        separation_flags=[r["separation_flags"] for r in rows],
        Cp=[r["Cp"] for r in rows],
        H=[r["H"] for r in rows],
        theta=[r["theta"] for r in rows],
        Cf=[r["Cf"] for r in rows],
        iterations=np.array([r["iterations"] for r in rows], dtype=int),
        residual=np.array([r["residual"] for r in rows]),
        converged=np.array([r["converged"] for r in rows], dtype=bool),
        coordinates=[r["coordinates"] for r in rows],
        reason=[r["reason"] for r in rows],
        Cl_pressure=np.array([r["Cl_pressure"] for r in rows]),
        delta_star=[r["delta_star"] for r in rows],
        ue=[r["ue"] for r in rows],
        wake=[r["wake"] for r in rows],
        newton_iterations=np.array([r["newton_iterations"] for r in rows], dtype=int),
        linear_solves=np.array([r["linear_solves"] for r in rows], dtype=int),
        newton_solves=np.array([r["newton_solves"] for r in rows], dtype=int),
        transition_H_drop=[r["transition_H_drop"] for r in rows],
        transition_ue_change=[r["transition_ue_change"] for r in rows],
        edge_retry=np.array([r["edge_retry"] for r in rows], dtype=bool),
        trip_diagnostics=[r["trip_diagnostics"] for r in rows],
        load_suitability=[r["load_suitability"] for r in rows],
    )


def check_chord_ref(chord_ref):
    """Return the reference chord as a float, or None; raise ValueError when it is not positive and finite.

    Parameters
    ----------
    chord_ref : float or None
        Reference chord [m], or None for the chord of the section.

    Returns
    -------
    float or None
        The reference chord [m].
    """
    if chord_ref is None:
        return None
    c = float(chord_ref)
    if not np.isfinite(c) or c <= 0.0:
        raise ValueError(f"chord_ref must be a positive length, got {chord_ref}.")
    return c


def _wake_in_chords(body, chord_ref, wake_length):
    """Return the physical wake length over the section chord [-]."""
    ref = section_reference(body)
    dx, dy = np.subtract(ref.trailing_edge, ref.leading_edge)
    return float(wake_length) * (chord_ref / np.hypot(dx, dy))


def wake_length_note(wake_length) -> str | None:
    """Return the note of a wake longer than :data:`WAKE_LENGTH_LIMIT`, or None.

    Parameters
    ----------
    wake_length : float
        Wake length over the section chord [-].

    Returns
    -------
    str or None
        The reason text of a long wake, None for a wake length up to the
        limit.
    """
    if not float(wake_length) > WAKE_LENGTH_LIMIT:
        return None
    return (f"wake length {float(wake_length):g} chords is above {WAKE_LENGTH_LIMIT:g} chords: the far-wake model "
            "drives the wake shape factor H to 1 at a finite distance behind the trailing edge (about 1.8 chords or "
            "more in the measured sample), so a longer "
            "wake does not converge; the Squire-Young drag is converged at a wake length of 0.5 chords")


def warn_long_wake(wake_length, solver: str, stacklevel: int = 3) -> str | None:
    """Give a UserWarning for a wake longer than :data:`WAKE_LENGTH_LIMIT`; return its note or None.

    Parameters
    ----------
    wake_length : float
        Wake length over the section chord [-].
    solver : str
        Name of the calling solver (for the message).
    stacklevel : int
        Stack level of the warning.

    Returns
    -------
    str or None
        The note (see :func:`wake_length_note`).
    """
    note = wake_length_note(wake_length)
    if note is not None:
        warnings.warn(f"{solver}: {note}.", UserWarning, stacklevel=stacklevel)
    return note


def wake_sawtooth_index(theta) -> float:
    """Return the near-wake sawtooth index of a wake momentum thickness distribution [-].

    The index is the largest absolute second difference of theta over the
    first :data:`WAKE_SAWTOOTH_STATIONS` wake stations, each divided by the
    theta of the middle station. A smooth wake gives a small value; an
    odd-even pattern gives a value near 1.

    Parameters
    ----------
    theta : array_like
        Wake momentum thickness [m] from the trailing edge downstream.

    Returns
    -------
    float
        The index [-]; NaN when there are fewer than three finite stations.
    """
    t = np.asarray(theta, dtype=np.float64)[:WAKE_SAWTOOTH_STATIONS]
    if t.size < 3 or not np.all(np.isfinite(t)):
        return float("nan")
    return float(np.max(np.abs(t[2:] - 2.0 * t[1:-1] + t[:-2]) / np.abs(t[1:-1])))


def wake_sawtooth_note(row) -> str | None:
    """Return the note of a converged row whose near wake has a sawtooth pattern, or None.

    Parameters
    ----------
    row : dict
        Result row (see :func:`row_from_result`).

    Returns
    -------
    str or None
        The reason text when the row converged and its index (see
        :func:`wake_sawtooth_index`) is above :data:`WAKE_SAWTOOTH_LIMIT`.
    """
    if not row.get("converged") or "theta" not in row.get("wake", {}):
        return None
    idx = wake_sawtooth_index(row["wake"]["theta"])
    if not idx > WAKE_SAWTOOTH_LIMIT:
        return None
    return (f"near-wake sawtooth: the wake momentum thickness alternates behind the trailing edge (index {idx:.2f}, "
            f"limit {WAKE_SAWTOOTH_LIMIT:g}); this converged solution is probably a false numerical branch with too "
            "little circulation (Cl can be about half of the correct value); do not use its loads; another panel "
            "count can avoid it")


def warn_wake_sawtooth(rows, solver: str, stacklevel: int = 3):
    """Give a UserWarning for each converged row with a near-wake sawtooth note.

    Parameters
    ----------
    rows : iterable of dict
        Result rows (see :func:`row_from_result`).
    solver : str
        Name of the calling solver (for the message).
    stacklevel : int
        Stack level of the warning.
    """
    for r in rows:
        if r.get("converged") and "near-wake sawtooth" in r.get("reason", ""):
            warnings.warn(f"{solver}: alpha = {r['alpha']:g} deg: {wake_sawtooth_note(r)}.", UserWarning,
                          stacklevel=stacklevel)


#: Panel density guidance of the XFOIL user primer per station [-]: result field, label and limit.
_RESOLUTION_CHECKS = (("transition_H_drop", "H drop", 1.0), ("transition_ue_change", "Ue/Vinf change", 0.05))


def _transition_resolution(setup, state, h, ue) -> dict:
    """Return the largest station changes at and after transition on each surface.

    M. Drela and H. Youngren, XFOIL 6.9 User Primer, Numerical accuracy,
    Panel density requirements. In incompressible flow Hk equals H [-].
    Include the interval that contains transition. A coarse panel can
    contain most of the drop. Use the station order of the final state
    before any interpolation to the input nodes.

    Returns
    -------
    dict
        ``transition_H_drop`` and ``transition_ue_change``: the largest drop
        of H and the largest absolute change of ue/Vinf between successive
        stations, on the upper and lower side [-] (NaN for a side that
        stays laminar). ``_transition_intervals``: the x/c interval of each
        of these values [-] (None for a side that stays laminar).
    """
    values = {key: [np.nan, np.nan] for key, _, _ in _RESOLUTION_CHECKS}
    intervals = {key: [None, None] for key, _, _ in _RESOLUTION_CHECKS}
    for s, (nodes, last) in enumerate(zip(vii._sides(setup, state), state.itr)):
        g = nodes[last:]
        if len(g) < 2:
            continue
        for key, changes in (("transition_H_drop", -np.diff(h[g])), ("transition_ue_change", np.abs(np.diff(ue[g])))):
            i = int(np.argmax(changes))
            a, b = setup.sys.x_over_c[g[i:i + 2]]
            values[key][s] = float(changes[i])
            intervals[key][s] = (float(a), float(b))
    out = {key: tuple(v) for key, v in values.items()}
    out["_transition_intervals"] = intervals
    return out


def _transition_resolution_note(rows) -> str | None:
    """Return one summary note of the converged rows that exceed the guidance, or None.

    The note lists the affected angles and, for each side and check, the
    largest value above its limit with its angle and x/c interval.
    """
    rows = list({id(r): r for r in rows}.values())
    hits, worst = [], {}
    for row in rows:
        if not row.get("converged"):
            continue
        hit = False
        for s, side in enumerate(("upper", "lower")):
            for key, _, limit in _RESOLUTION_CHECKS:
                value = row.get(key, (np.nan, np.nan))[s]
                if value > limit:
                    hit = True
                    if (side, key) not in worst or value > worst[(side, key)][0]:
                        worst[(side, key)] = (value, row["alpha"], row["_transition_intervals"][key][s])
        if hit:
            hits.append(row["alpha"])
    if not hits:
        return None
    largest = []
    for side in ("upper", "lower"):
        for key, label, limit in _RESOLUTION_CHECKS:
            if (side, key) in worst:
                value, alpha, (a, b) = worst[(side, key)]
                largest.append(f"{side} side {label} {value:.4g} (limit {limit:g}) at alpha = {alpha:g} deg, "
                               f"x/c {a:.5g} to {b:.5g}")
    angles = ", ".join(f"{a:g}" for a in sorted(hits))
    return (f"transition resolution: {len(hits)} of {len(rows)} angles exceed the panel density guidance "
            f"at alpha = {angles} deg. Largest values: " + "; ".join(largest)
            + ". Cd can be sensitive to panel spacing. Refine these intervals and check Cd again. "
            "The result fields transition_H_drop and transition_ue_change give the values of each angle.")


def _warn_transition_resolution(rows, solver, stacklevel=3):
    """Give one warning per call for the final mesh and solution of each angle after any retries."""
    note = _transition_resolution_note(rows)
    if note:
        warnings.warn(f"{solver}: {note}", TransitionResolutionWarning, stacklevel=stacklevel)


def transition_rule_note(fractions) -> str | None:
    """Return the note of a converged state whose transition point lies outside its interval, or None.

    The solve converges only when the transition rule moves no interval, so
    the transition fraction w of each side (see
    :func:`ventorum.panel2d.vii.case_outputs`) lies in [0, 1] to within the
    band :data:`ventorum.panel2d.vii.EPS_W`. This check makes sure that a
    state that breaks this condition is never returned without a sign.

    Parameters
    ----------
    fractions : tuple of float
        Unclipped transition fraction per side (upper, lower) [-]; NaN when
        the side has no transition.

    Returns
    -------
    str or None
        The reason text when a fraction is outside [-EPS_W, 1 + EPS_W].
    """
    bad = [(name, w) for name, w in zip(("upper", "lower"), fractions)
           if np.isfinite(w) and not -vii.EPS_W <= w <= 1.0 + vii.EPS_W]
    if not bad:
        return None
    text = ", ".join(f"{name} side w = {w:.4g}" for name, w in bad)
    return (f"transition rule: the transition point lies outside its interval ({text}, it must be in [0, 1]): "
            "the transition position and the loads of this state are not consistent with the e^N rule")


def warn_transition_rule(rows, solver: str, stacklevel: int = 3):
    """Give a UserWarning for each converged row with a transition rule note.

    Parameters
    ----------
    rows : iterable of dict
        Result rows (see :func:`row_from_result`).
    solver : str
        Name of the calling solver (for the message).
    stacklevel : int
        Stack level of the warning.
    """
    for r in rows:
        if r.get("converged"):
            for part in r.get("reason", "").split("; "):
                if part.startswith("transition rule:"):
                    warnings.warn(f"{solver}: alpha = {r['alpha']:g} deg: {part}.", UserWarning,
                                  stacklevel=stacklevel)


def warn_two_solutions(rows, solver: str, stacklevel: int = 3):
    """Give a UserWarning for each converged row with two converged solutions.

    Parameters
    ----------
    rows : iterable of dict
        Result rows (see :func:`row_from_result`).
    solver : str
        Name of the calling solver (for the message).
    stacklevel : int
        Stack level of the warning.
    """
    for r in rows:
        reason = r.get("reason", "")
        if r.get("converged") and TWO_SOLUTION_NOTE in reason:
            note = reason[reason.index(TWO_SOLUTION_NOTE):].rstrip(".")
            warnings.warn(f"{solver}: alpha = {r['alpha']:g} deg: {note}.", UserWarning, stacklevel=stacklevel)


def _unchecked_two_solution_note(rows, body, note: str = TWO_SOLUTION_UNCHECKED_NOTE) -> None:
    """Add an unchecked note to the converged rows of a closed sharp edge (in place).

    The check is off (``check_two_solutions=False``) or refused because the
    Newton tolerance is not well below the comparison limit (see
    :func:`two_solution_check_allowed`). An open or blunt edge is never
    checked, so it gets no note. The note says that the loads were not
    tested for a second solution. A row with a two-solution record keeps
    only that record: the descending pass of the hysteresis option found a
    second solution there, so the note would contradict it.

    Parameters
    ----------
    rows : iterable of dict
        Result rows (see :func:`row_from_result`).
    body : np.ndarray
        Section coordinates of the solve [m].
    note : str, optional
        Text added to the reason. Default :data:`TWO_SOLUTION_UNCHECKED_NOTE`.
    """
    layout = panel_layout([np.asarray(body, dtype=np.float64)])
    if not layout.sharp[0]:
        return
    for row in rows:
        if not row.get("converged") or TWO_SOLUTION_UNCHECKED_NOTE in row.get("reason", ""):
            continue
        if "two_solutions" in row.get("details", {}):
            continue
        row["reason"] = f"{row['reason']}; {note}" if row["reason"] else note


def _warn_low_re(rows, re: float, solver: str):
    """Warn once per sweep and keep the chord Reynolds number [-] warning on each row."""
    if re < _LOW_RE_WARNING:
        value = np.format_float_positional(float(re), trim="-")
        note = (f"chord Re = {value} is below {_LOW_RE_WARNING:g}. Convergence is uncertain "
                "and the boundary layer can separate over much of the chord")
        add_note(rows, note)
        warnings.warn(f"{solver}: {note}.", UserWarning, stacklevel=3)


def add_note(rows, note: str | None):
    """Append ``note`` to the reason of each result row (no change when ``note`` is None)."""
    if note is None:
        return
    for r in rows:
        if note not in r["reason"]:
            r["reason"] = f"{r['reason']}; {note}" if r["reason"] else note


def sweep_order(alphas):
    """Return the solve order of a sweep: angles >= 0 upwards, then angles < 0 downwards.

    Parameters
    ----------
    alphas : array_like
        Angles of attack [deg].

    Returns
    -------
    tuple of list
        The upward and the downward sequence [deg] (unique values).
    """
    a = np.atleast_1d(np.asarray(alphas, dtype=np.float64))
    return sorted({float(v) for v in a if v >= 0.0}), sorted({float(v) for v in a if v < 0.0}, reverse=True)


_FIELDS = ("alpha", "Cl", "Cd", "Cd_friction", "Cd_pressure", "Cm", "transition_positions", "separation_flags",
           "Cp", "H", "theta", "Cf", "iterations", "residual", "converged", "coordinates", "reason",
           "Cl_pressure", "delta_star", "ue", "wake", "newton_iterations", "linear_solves", "newton_solves",
           "Cl_circulation", "transition_H_drop", "transition_ue_change", "edge_retry",
           "trip_diagnostics", "load_suitability")


def _warm_path(body, alpha, re, prev, tol, max_iter, kw, depth, bk=None, first=None, ctl=None, mid_step=False,
               smoothed=False):
    """Solve one angle from the converged state of another angle.

    When the solve from ``prev`` does not converge, the angle step is halved
    (intermediate angles solved first), up to SUBSTEP_DEPTH times. The
    intermediate solutions only serve as start values. ``first`` holds the
    first attempt (setup, result) when the caller already ran it. With
    ``ctl`` (the work record of the angle), the solve at an intermediate
    angle (``mid_step``) that stops by stagnation is not halved again; the
    halving at that level then ends. The second half-step (from the
    intermediate angle to the angle) is always halved again: in the test
    sample such halvings rescued angles down to the last depth.

    After a failed large step on a smoothed section, try the intermediate
    angles in order first. This avoids a second jump over the same change
    of transition. Use at most the subdivisions of the halving rule.
    All attempts use the same angle budget.
    """
    if first is None:
        if ctl is not None:
            ctl.check(max_iter, alpha)
        setup = _attempt_setup(body, alpha, re, kw, ctl)
        res = _solve_one(setup, warm_state(setup, prev[0], prev[1]), tol, max_iter, 1.0, bk, ctl)
    else:
        setup, res = first
    if res.converged or depth >= SUBSTEP_DEPTH:
        return setup, res
    if ctl is not None and mid_step and res.status == "stagnation":
        ctl.note("halving of the angle step ended after a stagnation stop at an intermediate angle")
        return setup, res
    if smoothed and abs(alpha - prev[0].sys.alpha) > CONTINUATION_STEP:
        start = prev[0].sys.alpha
        steps = min(2 ** SUBSTEP_DEPTH, math.ceil(abs(alpha - start) / (0.5 * CONTINUATION_STEP)))
        used_depth = math.ceil(math.log2(steps))
        seed = prev
        for j in range(1, steps):
            angle = start + (alpha - start) * j / steps
            s, r = _warm_path(body, angle, re, seed, tol, max_iter, kw, used_depth, bk, ctl=ctl)
            if not r.converged:
                break
            seed = s, r.state
        else:
            s, r = _warm_path(body, alpha, re, seed, tol, max_iter, kw, used_depth, bk, ctl=ctl)
            if r.converged:
                return s, r
    mid = 0.5 * (prev[0].sys.alpha + alpha)
    s_mid, r_mid = _warm_path(body, mid, re, prev, tol, max_iter, kw, depth + 1, bk, ctl=ctl, mid_step=True)
    if not r_mid.converged:
        return setup, res
    s_end, r_end = _warm_path(body, alpha, re, (s_mid, r_mid.state), tol, max_iter, kw, depth + 1, bk, ctl=ctl)
    return (s_end, r_end) if r_end.converged or r_end.residual < res.residual else (setup, res)


def finish_angle(body, alpha, re, prev, tol, max_iter, kw, bk=None, first=None, rules=None, cache=None):
    """Complete the solve of one angle; return the result row and (setup, final state).

    Start values: the converged state of the previous angle (with halved
    angle steps when needed, see :func:`_warm_path`); a cold start from
    direct marches (see :func:`_cold_path`) when there is no previous state
    or the warm path fails. ``first`` (setup, result) is the first warm
    attempt when the caller already ran it (batched solver); the remaining
    steps are then the same as in the sequential solver. ``rules``
    (:class:`StopRules`, default values when None) sets the early stops
    and the work budget of the angle. When the budget is used up (or a
    linear system outside the Newton solves is singular), the attempt at
    the angle with the smallest residual gives the convergence data of the
    row. The loads and distributions of a failed angle are NaN (see
    :func:`row_from_result`). The row holds the work counters, and its
    reason names each early stop of a failed angle. ``cache`` (a dict, one
    per sweep) keeps the cold start at the zero-lift angle for the next
    angles (see :func:`_cold_path`). An angle where the section touches
    the ground (see :func:`ground_contact`) gives a failed row without a
    solve.

    Wake-weight continuation: when these attempts do not converge, the
    angle is solved again (the same attempts) with the plain mean of the
    two midpoint velocities at the first interior wake station
    (``wake_weights="first_mean"``, see
    :class:`ventorum.panel2d.vii.CaseSetup`); the quasi-simultaneous first
    estimate of these attempts has the plain sweeps of the former first
    estimate (see :func:`_cold_solve`). A solution of that map is
    the start of one more Newton solve with the length weights at omega = 1
    (see :func:`warm_state`). The result is always a solve with the length
    weights; the reason of a converged angle names the continuation. All
    these solves count in the work and the budgets of the angle.

    False-branch restart: when the converged solution has a near-wake
    sawtooth (see :func:`wake_sawtooth_note`), the angle is solved again
    from the quasi-simultaneous first estimate (see
    :func:`ventorum.panel2d.vii.initial_state`) at omega = 1. A converged
    solution without the sawtooth replaces the first one, and the reason
    names the restart; else the first solution and its sawtooth note stay.
    The callers then try a warm start from a lower angle (see
    :func:`restart_false_branches`).
    """
    _check_viscous_inputs(tol=tol, max_iter=max_iter)
    ctl = _AngleWork(alpha, StopRules() if rules is None else rules)
    if cache is None:
        cache = {}
    if first is not None:
        ctl.add(first[0], first[1], ctl.cap(max_iter), max_iter)
        if first[0].sys.alpha == ctl.alpha:
            ctl.targets[first[0].wake_weights] = first[0]
    contact = ground_contact(body, alpha, kw)
    if contact is not None:
        row = _failed_row(alpha, body, contact, xtr=kw.get("xtr"))
        row.update(ctl.counters())
        return row, None
    notes = []
    warm_from = None
    try:
        if prev is not None:
            setup, res = _warm_path(body, alpha, re, prev, tol, max_iter, kw, 0, bk, first, ctl=ctl,
                                    smoothed=cache.get("smoothed", False))
            warm_from = float(prev[0].sys.alpha)
            if not res.converged:
                cold_setup, cold = _cold_path(body, alpha, re, tol, max_iter, kw, bk, ctl=ctl, cache=cache)
                if cold.converged or cold.residual < res.residual:
                    setup, res = cold_setup, cold
                    warm_from = None
        else:
            setup, res = _cold_path(body, alpha, re, tol, max_iter, kw, bk, ctl=ctl, cache=cache)
        if not res.converged and ctl.rejected:
            retry = _rejection_retry(body, alpha, re, tol, max_iter, kw, bk, ctl, cache)
            if retry is not None and (retry[1].converged or retry[1].residual < res.residual):
                setup, res = retry
                warm_from = None
                if res.converged:
                    notes.append(REJECTION_RETRY_NOTE)
        if not res.converged:
            setup, res, used = _weight_continuation(body, alpha, re, prev, tol, max_iter, kw, bk, ctl, cache,
                                                    (setup, res))
            if used:
                warm_from = None
                notes.append(WEIGHT_CONTINUATION_NOTE)
    except (_BudgetUsedUp, *vii.linalg_errors((bk or _NUMPY)["xp"])) as exc:
        if isinstance(exc, _BudgetUsedUp):
            ctl.note(f"work budget of {ctl.rules.work_budget} Newton iterations per angle used up")
        else:
            ctl.note(f"singular: a linear system of the angle setup is singular ({exc})")
        if ctl.best is None:
            reason = "; ".join(ctl.notes + ctl.retry_notes) + " before a solve at this angle"
            row = _failed_row(alpha, body, reason, xtr=kw.get("xtr"))
            row.update(ctl.counters())
            return row, None
        setup, res = ctl.best
    except cp.WakeGroundError as exc:
        row = _failed_row(alpha, body, str(exc), xtr=kw.get("xtr"))
        row.update(ctl.counters())
        return row, None
    row = row_from_result(setup, res, alpha)
    if wake_sawtooth_note(row) is not None:
        setup, res, row, note = _qs_restart(setup, res, row, alpha, tol, max_iter, bk, ctl)
        notes.append(note)
        warm_from = None if note.startswith(RESTART_NOTE + ": the first") else warm_from
    row.update(ctl.counters())
    row["_warm_from"] = warm_from
    if warm_from is not None and row["converged"]:
        row["load_suitability"]["warm_from_deg"] = warm_from
    row["_reused_iterations"] = ctl.reused_iterations
    retry_notes = [n for n in ctl.retry_notes if res.reason not in n or not res._first_stop]
    if retry_notes:
        row["reason"] += "; " + "; ".join(retry_notes)
    if not res.converged and ctl.notes:
        stops = [n for n in ctl.notes if n not in row["reason"]]
        if stops:
            row["reason"] += "; " + "; ".join(stops)
    for note in notes:
        row["reason"] = f"{row['reason']}; {note}" if row["reason"] else note
    # The next angle starts from the first-pass state when the station check
    # changed the set. A corrected state was a worse start in the review grid
    # (warm starts failed where the first-pass state converged). The result
    # of the next angle is checked again.
    seed = getattr(res, "_seed", None)
    if ctl.edge_split is not None:
        coarse, index = ctl.edge_split
        row["edge_retry"] = True
        if not cache.get("return_solve_mesh"):
            for key in ("coordinates", "Cp", "ue", "H", "Cf", "theta", "delta_star"):
                row[key] = np.delete(row[key], index, axis=0)
        # The next angle starts on the input mesh. Only the start values
        # return to that mesh. All loads and checks use the refined solve.
        seed = _transfer_edge(setup, coarse, res.state if seed is None else seed, index)
        next_state = (coarse, seed)
    else:
        next_state = (setup, res.state if seed is None else seed)
    # Diagnostic work on the final solution only, after any edge retry. It
    # adds no note unless a second converged solution exists, and it does not
    # change this result.
    _two_solution_check(setup, row, warm_from, body, re, tol, max_iter, kw, bk, ctl.rules, cache)
    return row, next_state


#: Reason note of an angle solved by the wake-weight continuation (see :func:`finish_angle`).
WEIGHT_CONTINUATION_NOTE = ("wake-weight continuation: the solves with the length weights of the interior wake "
                            "stations did not converge; the angle was solved with the mean weights at the first "
                            "interior wake station, and the solve with the length weights from that solution "
                            "converged")
#: Start of the reason note of a false-branch restart (see :func:`finish_angle` and
#: :func:`restart_false_branches`).
RESTART_NOTE = "false-branch restart"


def _rejection_retry(body, alpha, re, tol, max_iter, kw, bk, ctl, cache):
    """Solve an angle once more after a rejected sharp-edge candidate; return (setup, result) or None.

    The sharp-edge wake check (see :func:`ventorum.panel2d.vii.newton_solve`)
    can reject the only candidate that the usual attempts find. The retry
    tries a cold start at the angles CONTINUATION_STEP, 2 CONTINUATION_STEP
    and so on nearer to the zero-lift angle, up to REJECTION_RETRY_STARTS
    angles. It stops at the last angle more than one step from the
    zero-lift angle. From the first converged start it continues to the
    angle in steps of CONTINUATION_STEP (each step with the halving of
    :func:`_warm_path`). Each cold start and each step
    has the budget of its stage, as in :func:`_cold_path`. The solve at
    the angle counts in the work budget of the angle. The retry runs at
    most once per angle. None is returned when no start converges or the
    angle is within one step of the zero-lift angle.

    Reason: the first estimate decides which discrete solution Newton finds.
    Measured with a sharp NACA 4412 (160 panels, Re 1e6, 8 deg): the cold
    starts at 8 and 6 deg converge on rejected candidates, the cold start
    at the zero-lift angle fails, and a cold start at 4 deg with a warm
    path to 8 deg gives the sweep value. A smaller coupling factor at the
    angle itself, or a restart from the rejected state with a reset wake,
    did not select the other solution reliably. The selection of the cold
    start is sensitive: a change of the reference chord in the fifth digit
    changed it.
    """
    ctl.rejected = False
    if "zero_lift" not in cache:
        cache["zero_lift"] = zero_lift_angle(body, kw)
    a0 = cache["zero_lift"]
    step = math.copysign(CONTINUATION_STEP, alpha - a0)
    if _continuation_steps(alpha, a0) < 2:
        return None
    rules = ctl.rules
    for k in range(1, REJECTION_RETRY_STARTS + 1):
        start = alpha - k * step
        if _continuation_steps(start, a0) == 0:
            break
        name = f"sharp-edge retry: cold start at {start:.4g} deg"
        _enter_stage(ctl, name, "cold-start", rules.cold_start_budget)
        try:
            s0 = prepare_case(body, start, re, **kw)
            r0 = _cold_solve(s0, tol, max_iter, bk, ctl, retry=False)
        except (_StageBudgetUsedUp, cp.WakeGroundError):
            r0 = None
        finally:
            _leave_stage(ctl)
        if r0 is None or not r0.converged:
            continue
        prev = (s0, r0.state)
        setup, res = s0, r0
        for j in range(k - 1, -1, -1):
            a = alpha - j * step
            if j > 0:
                _enter_stage(ctl, f"sharp-edge retry: step to {a:.4g} deg", "continuation-step", rules.step_budget)
            try:
                setup, res = _warm_path(body, a, re, prev, tol, max_iter, kw, 0, bk, ctl=ctl)
            except _StageBudgetUsedUp:
                res = None
            finally:
                _leave_stage(ctl)
            if res is None or not res.converged:
                break
            prev = (setup, res.state)
        if res is not None and abs(setup.sys.alpha - alpha) <= ANGLE_MATCH_DEG:
            return setup, res
        break
    ctl.note("sharp-edge retry: no warm start from a smaller angle reached the angle")
    return None


def _weight_continuation(body, alpha, re, prev, tol, max_iter, kw, bk, ctl, cache, failed):
    """Solve an angle by the continuation in the wake weights; return (setup, result, used).

    ``failed`` is the (setup, result) of the attempts with the length
    weights. The attempts of :func:`finish_angle` are repeated with the
    mean weights at the first interior wake station; their solution starts
    one Newton solve with the length weights at omega = 1. ``used`` is True
    when that solve converged. Otherwise the attempt with the smaller
    residual (with the length weights) is returned and the reason of the
    angle gets a note.
    """
    kw_mean = dict(kw, wake_weights="first_mean")
    if prev is not None:
        s_mean, r_mean = _warm_path(body, alpha, re, prev, tol, max_iter, kw_mean, 0, bk, ctl=ctl)
        if not r_mean.converged:
            s_mean, r_mean = _cold_path(body, alpha, re, tol, max_iter, kw_mean, bk, ctl=ctl, cache=cache)
    else:
        s_mean, r_mean = _cold_path(body, alpha, re, tol, max_iter, kw_mean, bk, ctl=ctl, cache=cache)
    if not r_mean.converged:
        ctl.note("wake-weight continuation: the solve with the mean weights at the first interior wake station "
                 "did not converge")
        return (*failed, False)
    setup = _attempt_setup(body, alpha, re, kw, ctl)
    res = _solve_one(setup, warm_state(setup, s_mean, r_mean.state), tol, max_iter, 1.0, bk, ctl)
    if res.converged:
        return setup, res, True
    ctl.note("wake-weight continuation: the solve with the length weights from the solution with the mean weights "
             f"at the first interior wake station did not converge ({res.reason})")
    if res.residual < failed[1].residual:
        return setup, res, False
    return (*failed, False)


def _restart_difference(first, restart):
    """Record the change of loads [-] between two converged starts at one angle."""
    difference = {"d" + k: restart[k] - first[k] for k in ("Cl", "Cd", "Cm")}
    # Either solution can be the one that the solver keeps.
    first["load_suitability"]["history"] = difference
    restart["load_suitability"]["history"] = difference


def _qs_restart(setup, res, row, alpha, tol, max_iter, bk, ctl):
    """Solve a flagged angle again from the quasi-simultaneous first estimate; return (setup, res, row, note).

    The new solution replaces the flagged one only when it converges without
    the near-wake sawtooth. The note names the outcome.
    """
    idx = wake_sawtooth_index(row["wake"]["theta"])
    new = None
    try:
        # No extension of an unusable sweep set: the flagged solution stays if this fails.
        start = vii.initial_state(setup, sweeps=vii.QS_SWEEPS, extend=False)
        new = _solve_one(setup, start, tol, max_iter, 1.0, bk, ctl)
    except (_BudgetUsedUp, *vii.linalg_errors((bk or _NUMPY)["xp"])):
        new = None
    if new is not None and new.converged:
        new_row = row_from_result(setup, new, alpha)
        _restart_difference(row, new_row)
        if wake_sawtooth_note(new_row) is None:
            note = (f"{RESTART_NOTE}: the first converged solution was flagged (sawtooth index {idx:.2f}, "
                    f"Cl {row['Cl']:.4g}); the solve from the quasi-simultaneous first estimate replaced it")
            return setup, new, new_row, note
    outcome = "no convergence" if new is None or not new.converged else "the sawtooth again"
    note = f"{RESTART_NOTE}: the solve from the quasi-simultaneous first estimate gave {outcome}"
    return setup, res, row, note


def restart_false_branches(rows, states, body, re, tol, max_iter, kw, bk=None, rules=None, cache=None):
    """Solve again the flagged angles of a sweep by a warm start from an angle closer to 0 deg (in place).

    A converged angle with a near-wake sawtooth (see
    :func:`wake_sawtooth_note`; the restart from the quasi-simultaneous
    first estimate of :func:`finish_angle` did not remove it) is solved
    again by a warm start (with the halved steps of :func:`_warm_path`)
    from the converged solution without the sawtooth at the next angle of
    the same sweep in the direction of 0 deg: the nearest lower angle for
    an angle of 0 deg or more, the nearest higher angle for a negative
    angle (the mirror rule, as in the warm starts of the sweep). The
    angles are taken in the order of the sweep (see :func:`sweep_order`:
    upwards from the first angle of 0 deg or more, then downwards from the
    first negative angle), so a replaced angle can be the start of the
    next one. A converged solution
    without the sawtooth replaces the flagged one; the reason names the
    restart. Else the flagged solution and its sawtooth note stay, with a
    note of the outcome. No restart is made when there is no such lower
    angle, or when the flagged solution came from a warm start from that
    same angle (the solve would repeat itself). The work of a restart is
    added to the work counters of the angle; it has the work budget of
    one angle (see :class:`StopRules`).

    Parameters
    ----------
    rows : dict
        Result rows of the sweep by angle [deg] (see :func:`finish_angle`);
        changed in place.
    states : dict
        (setup, state) of the converged angles by angle [deg]; changed in
        place.
    body : np.ndarray or AirfoilShape
        Section of the sweep.
    re : float
        Reynolds number [-].
    tol : float
        Convergence limit [-].
    max_iter : int
        Stage limit of one Newton solve.
    kw : dict
        Case settings of :func:`prepare_case`.
    bk : dict, optional
        Array backend of the Newton solves (numpy when None).
    rules : StopRules, optional
        Stop rules (default values when None).
    cache : dict, optional
        Sweep cache of the solve (see :func:`finish_angle`). The check of a
        replaced row uses a copy of it; when ``cache["detect_two_solutions"]``
        is False, the replacement row is not checked. None checks the
        replacement row.
    """
    _check_viscous_inputs(tol=tol, max_iter=max_iter)
    rules = StopRules() if rules is None else rules
    check_cache = {"detect_two_solutions": True} if cache is None else dict(cache)
    angles = sorted(rows)
    up, down = sweep_order(angles)
    for a in up + down:
        row = rows[a]
        if not row["converged"] and "xtr" in kw:
            # A failed setup has no Newton result. Keep its input in batch rows too.
            row["trip_diagnostics"] = _failed_trips(kw["xtr"])
        if wake_sawtooth_note(row) is None:
            continue
        # The start is the nearest angle on the side of 0 deg: lower for a >= 0, higher for a < 0.
        near = [b for b in (angles if a >= 0.0 else angles[::-1]) if (b < a if a >= 0.0 else b > a)
                and states.get(b) is not None and rows[b]["converged"] and wake_sawtooth_note(rows[b]) is None]
        if not near or row.get("_warm_from") == near[-1]:
            continue
        b = near[-1]
        idx = wake_sawtooth_index(row["wake"]["theta"])
        ctl = _AngleWork(a, rules)
        try:
            setup, res = _warm_path(body, a, re, states[b], tol, max_iter, kw, 0, bk, ctl=ctl)
        except (_BudgetUsedUp, cp.WakeGroundError, *vii.linalg_errors((bk or _NUMPY)["xp"])):
            setup, res = None, None
        work = ctl.counters()
        new_row = None
        if res is not None and res.converged:
            new_row = row_from_result(setup, res, a)
            _restart_difference(row, new_row)
            if wake_sawtooth_note(new_row) is not None:
                new_row = None
        if new_row is None:
            outcome = "no convergence" if res is None or not res.converged else "the sawtooth again"
            row["reason"] += f"; {RESTART_NOTE}: the warm start from {b:g} deg gave {outcome}"
            for k, v in work.items():
                row[k] += v
            continue
        for k, v in work.items():
            new_row[k] = row[k] + v
        new_row["_warm_from"] = b
        new_row["load_suitability"]["warm_from_deg"] = b
        new_row["reason"] += (f"; {RESTART_NOTE}: the first converged solution was flagged (sawtooth index "
                              f"{idx:.2f}, Cl {row['Cl']:.4g}); the warm start from {b:g} deg replaced it")
        if "details" in row:
            # The details of the replaced row describe its solution. Keep the
            # other entries, but not those of the two-solution check of the
            # old row; the entries of the new row win over the old ones.
            old = {k: v for k, v in row["details"].items() if k not in _TWO_SOLUTION_DETAILS}
            new_row["details"] = {**old, **new_row.get("details", {})}
        # The old row was checked before the restart. Check the replacement row
        # again (the old entries of the check were dropped above).
        _two_solution_check(setup, new_row, b, body, re, tol, max_iter, kw, bk, rules, check_cache)
        rows[a] = new_row
        states[a] = (setup, res.state)


#: Entries of the row details that the two-solution check writes.
_TWO_SOLUTION_DETAILS = ("two_solutions", "rejected_other", "two_solution_check")

#: Angles of the two inviscid solves of :func:`zero_lift_angle` [deg].
ZERO_LIFT_PROBE_ANGLES = (0.0, 4.0)


def _start_route(warm_from) -> str:
    """Return the name of the start route of a converged angle."""
    return "cold start at the angle" if warm_from is None else f"warm start from {float(warm_from):g} deg"


def _set_details(row, entries: dict) -> None:
    """Set entries in the details of a row and keep the existing entries.

    A new dict replaces the old one, so the details of a row are never shared
    with another row or with a cached row.
    """
    row["details"] = {**row.get("details", {}), **entries}


def two_solution_tolerance(dtype=None) -> float:
    """Return the comparison limit of Cl, Cd and Cm [-] of the check for a precision.

    The limit is :data:`TWO_SOLUTION_TOL` (1e-4) in float64. It does not
    scale with the requested Newton tolerance. The check runs only when that
    tolerance is well below the limit, 100 * tol <= TWO_SOLUTION_TOL (see
    :func:`two_solution_check_allowed`). A looser tolerance could make two
    solves of one route differ by more than the limit, so the solver refuses
    the check instead of raising the limit.

    In float32 a Newton solve stops at
    :data:`ventorum.panel2d.vii.FLOAT32_TOL_FLOOR` (2e-6), above a requested
    tolerance of 1e-6. Two solves of one solution can then differ by more
    than 1e-4: measured 1.2e-4 in Cl on closed NACA 0012 (160 panels, Re
    5e5, 8 deg). The limit in float32 is 100 times this floor (2e-4). A
    smaller spread counts as the same solution, and the check goes on with
    the next route. A route that stalls near the floor has a larger
    tolerance and a larger limit by the same factor (see
    :func:`_solve_stalled_route`).

    Parameters
    ----------
    dtype : numpy or torch dtype, optional
        Precision of the Newton solves. None means float64.

    Returns
    -------
    float
        Comparison limit of Cl, Cd and Cm [-].
    """
    if vii._is_float32(dtype):
        return max(TWO_SOLUTION_TOL, 100.0 * vii.FLOAT32_TOL_FLOOR)
    return TWO_SOLUTION_TOL


def two_solution_check_allowed(tol: float) -> bool:
    """Return True when the Newton tolerance *tol* [-] is well below the two-solution limit.

    The condition is ``100 * tol <= TWO_SOLUTION_TOL``. At the default
    tolerance (1e-6) the check runs. At a looser tolerance the solver
    refuses the check and adds :data:`TWO_SOLUTION_TOLERANCE_NOTE` to the
    converged angles of a closed sharp edge.

    Parameters
    ----------
    tol : float
        Newton tolerance [-].

    Returns
    -------
    bool
        True when the two-solution check runs for *tol*.
    """
    return 100.0 * float(tol) <= TWO_SOLUTION_TOL


def two_solution_work_limit(max_iter: int, rules: StopRules) -> int:
    """Return the largest total Newton work of one angle's check and opened-edge solve [-].

    The limit is the allowance that the agent work estimate reserves for
    the two-solution check and the opened-edge solve together:
    ``2 * (rules.work_budget + min(warm, rules.work_budget))`` with
    ``warm = ((1 << (SUBSTEP_DEPTH + 1)) - 1) * max_iter``. The check runs
    with this work limit (all stages included), and the opened-edge solve
    gets the part that the check left. Their total work therefore stays
    inside the reserved allowance. A zero work budget removes the limits
    and gives 0.

    Parameters
    ----------
    max_iter : int
        Stage iteration limit of one Newton solve [-].
    rules : StopRules
        Stop rules of the solve (its work budget is used).

    Returns
    -------
    int
        Largest total Newton iterations of one check and one opened-edge
        solve at one angle [-], or 0 when the work budget is off.
    """
    budget = int(rules.work_budget)
    if budget <= 0:
        return 0
    warm = ((1 << (SUBSTEP_DEPTH + 1)) - 1) * int(max_iter)
    return 2 * (budget + min(warm, budget))


def _limited_rules(rules, limit: int):
    """Return (rules with work_budget=limit, True) or (rules, False) when limit is off."""
    return (rules, False) if int(limit) <= 0 else (replace(rules, work_budget=int(limit)), True)


def _solutions_differ(first, second, tolerance: float) -> bool:
    """Return True when one of Cl, Cd or Cm differs by more than *tolerance* [-]."""
    gap = [abs(float(second[key]) - float(first[key])) for key in ("Cl", "Cd", "Cm")]
    return all(np.isfinite(gap)) and max(gap) > float(tolerance)


def _te_bisector(coords) -> tuple[np.ndarray, np.ndarray]:
    """Return the unit bisector at the trailing edge and its outward normal.

    The bisector points aft (the mean of the two trailing-edge panel
    directions). The normal points to the upper side: its dot product with
    the outward normal of the first panel is positive. At a closed edge the
    gap vector is zero, so it cannot orient the normal.

    Parameters
    ----------
    coords : np.ndarray
        Section coordinates in Selig order [m].

    Returns
    -------
    tuple of numpy.ndarray
        The unit bisector and the unit normal [-], each of shape (2,).
    """
    b = np.asarray(coords, dtype=np.float64)
    tu = b[0] - b[1]
    tl = b[-1] - b[-2]
    t = tu / np.hypot(*tu) + tl / np.hypot(*tl)
    t = t / np.hypot(*t)
    n = np.array([t[1], -t[0]])
    d = b[1] - b[0]
    outward = np.array([d[1], -d[0]])
    if n @ outward < 0.0:
        n = -n
    return t, n


def open_trailing_edge(nodes, gap: float = OPENED_EDGE_GAP) -> np.ndarray:
    """Return a copy of the section with a minimal trailing-edge opening.

    The two trailing-edge nodes first go to their mean (the solver closes a
    sharp edge the same way), then the upper node (index 0, Selig order)
    moves along the outward normal of the trailing-edge bisector. The
    resulting gap is ``gap`` times the section chord [m].

    Parameters
    ----------
    nodes : np.ndarray
        Section coordinates in Selig order [m], closed at the trailing edge.
    gap : float
        Gap as a fraction of the section chord [-]. The default is just
        above ``SHARP_TE_GAP``, so the layout takes the blunt-edge path.

    Returns
    -------
    np.ndarray
        Coordinates of the opened section, shape (N, 2) [m].
    """
    coords = np.array(nodes, dtype=np.float64)
    chord = section_chord(coords)
    mid = 0.5 * (coords[0] + coords[-1])
    coords[0] = coords[-1] = mid
    _, normal = _te_bisector(coords)
    coords[0] += float(gap) * chord * normal
    return coords


def _acceptance_note(row) -> str | None:
    """Return the note of an acceptance test of the solver that a row fails, or None.

    The solver applies these tests to its own rows before it keeps a
    solution; the two-solution check applies the same functions to the row
    of the other start. A solution that the solver would restart or sign is
    not a second solution.

    - The near-wake sawtooth of the false-branch detection (see
      :func:`wake_sawtooth_note`, used by :func:`_qs_restart` and
      :func:`restart_false_branches`). It is applied to the wake momentum
      thickness (as in the solver) and to the wake mass defect (the second
      variable of the solved wake state). An odd-even pattern of the mass
      defect can leave the momentum thickness smooth: measured on the
      warm start from 1 deg of NACA 0012 (160 panels, Re 1e6, 2 deg), the
      momentum thickness index is 0.04 and the mass-defect index is 0.54.
    - The transition rule (see :func:`transition_rule_note`) with the
      unclipped fractions of ``trip_diagnostics``.

    The checks inside the Newton solve (stagnation station rule, sharp-edge
    wake source) have already passed for a converged result.

    Parameters
    ----------
    row : dict
        Result row (see :func:`row_from_result`).

    Returns
    -------
    str or None
        The reason text of the first failed test, or None.
    """
    note = wake_sawtooth_note(row)
    if note is not None:
        return note
    wake = row.get("wake") or {}
    if all(key in wake for key in ("theta", "H", "ue")):
        mass = (np.asarray(wake["theta"], dtype=np.float64) * np.asarray(wake["H"], dtype=np.float64)
                * np.asarray(wake["ue"], dtype=np.float64))
        index = wake_sawtooth_index(mass)
        if index > WAKE_SAWTOOTH_LIMIT:
            return (f"near-wake sawtooth of the mass defect: the wake mass defect alternates behind the trailing "
                    f"edge (index {index:.2f}, limit {WAKE_SAWTOOTH_LIMIT:g}); this converged solution is probably "
                    "a false numerical branch, do not use its loads")
    trips = row.get("trip_diagnostics") or {}
    fractions = tuple(trips.get(side, {}).get("raw_fraction", np.nan) for side in ("upper", "lower"))
    return transition_rule_note(fractions)


#: Relative part of the graded limit of Cl, Cd and Cm [-] of a two-solution pair. Above
#: ``max(relative * |value|, absolute)`` the trust rating of the flag is UNRELIABLE. The
#: relative part is 1 % of the coefficient. The shared rule is in
#: :data:`ventorum.core.trust._TWO_SOLUTION_RELATIVE_LIMIT`.
TWO_SOLUTION_RELATIVE_LIMIT = _TRUST_TWO_SOLUTION_RELATIVE_LIMIT
#: Absolute part of the graded limit of Cl, Cd and Cm [-]; the shared rule is in
#: :data:`ventorum.core.trust._TWO_SOLUTION_ABSOLUTE_LIMIT`.
TWO_SOLUTION_ABSOLUTE_LIMIT = dict(_TRUST_TWO_SOLUTION_ABSOLUTE_LIMIT)


def two_solution_spread(first, second) -> dict[str, float]:
    """Return the absolute differences of Cl, Cd and Cm [-] between two solutions."""
    return {key: abs(float(second[key]) - float(first[key])) for key in ("Cl", "Cd", "Cm")}


def two_solution_limits(row) -> dict[str, float]:
    """Return the graded limit of Cl, Cd and Cm [-] of a flagged row.

    The limit of a coefficient is ``max(TWO_SOLUTION_RELATIVE_LIMIT * |value|,
    TWO_SOLUTION_ABSOLUTE_LIMIT)``. A spread above the limit gives the trust
    rating UNRELIABLE. A smaller spread gives a rating one step lower and an
    uncertainty.

    Parameters
    ----------
    row : dict
        Result row of the kept solution (see :func:`row_from_result`).

    Returns
    -------
    dict
        ``{"Cl": ..., "Cd": ..., "Cm": ...}`` [-].
    """
    return {key: max(TWO_SOLUTION_RELATIVE_LIMIT * abs(float(row[key])),
                     TWO_SOLUTION_ABSOLUTE_LIMIT[key])
            for key in ("Cl", "Cd", "Cm")}


def _hysteresis_clean_deg(angle_deg: float) -> float:
    """Return an angle [deg] rounded to remove the radian conversion noise."""
    return float(round(float(angle_deg), 12)) + 0.0


def _append_reason(row: dict, note: str) -> None:
    """Append *note* to the row reason once (in place)."""
    if not note:
        return
    reason = row.get("reason", "")
    if note in reason:
        return
    row["reason"] = f"{reason}; {note}" if reason else note


def _attach_hysteresis(up_rows: dict, down_rows: dict, start: str = "top") -> None:
    """Add the down branch of a hysteresis sweep to the rows (in place).

    Each row, up and down, gets ``details["hysteresis"]`` with the common
    schema: ``branch``, ``other`` (the Cl, Cd, Cm, convergence and angle
    [deg] of the other branch), ``difference`` (signed other minus this
    branch), ``differ``, ``tolerance``, ``range_deg``, ``differing_deg``,
    ``start`` (``"top"`` or ``"cold"``) and ``other_result`` (the full other
    row). A differing pair gets the graded two-solution rating
    (:func:`_grade_two_solutions`) on both rows in ``details["two_solutions"]``
    (merged with an existing entry when there is one). The reason of a
    differing angle gets a note; an existing identical pair keeps its one
    record and one note. The public loads of the rows do not change.

    Parameters
    ----------
    up_rows : dict
        Rows of the first pass by angle [deg] (see :func:`row_from_result`).
    down_rows : dict
        Rows of the descending pass by angle [deg].
    start : str, optional
        ``"top"`` when the down branch started from the converged top row,
        else ``"cold"``.
    """
    angles = sorted(up_rows)
    pair_data = {}
    for angle in angles:
        up, down = up_rows[angle], down_rows[angle]
        diff = {key: float(down[key]) - float(up[key]) for key in ("Cl", "Cd", "Cm")}
        differ = bool(up["converged"] and down["converged"]
                      and any(abs(v) > TWO_SOLUTION_TOL for v in diff.values()))
        pair_data[angle] = (diff, differ)
    differing_angles = sorted({_hysteresis_clean_deg(a) for a in angles if pair_data[a][1]})
    range_deg = [differing_angles[0], differing_angles[-1]] if differing_angles else None

    def _entry(branch: str, other: dict, difference: dict, differs: bool, angle: float) -> dict:
        return {
            "branch": branch,
            "other": {
                "Cl": float(other["Cl"]),
                "Cd": float(other["Cd"]),
                "Cm": float(other["Cm"]),
                "converged": bool(other["converged"]),
                "alpha_deg": _hysteresis_clean_deg(other.get("alpha", angle)),
            },
            "difference": {key: float(value) for key, value in difference.items()},
            "differ": differs,
            "tolerance": TWO_SOLUTION_TOL,
            "range_deg": None if range_deg is None else list(range_deg),
            "differing_deg": list(differing_angles),
            "start": start,
            "other_result": other,
        }

    for angle in angles:
        up, down = up_rows[angle], down_rows[angle]
        diff, differ = pair_data[angle]
        clean_angle = _hysteresis_clean_deg(angle)
        up.setdefault("details", {})["hysteresis"] = _entry("up", down, diff, differ, clean_angle)
        down.setdefault("details", {})["hysteresis"] = _entry(
            "down", up, {key: -value for key, value in diff.items()}, differ, clean_angle)
        if differ:
            comparison = _grade_two_solutions(up, down, ("Cl", "Cd", "Cm"), TWO_SOLUTION_ABSOLUTE_LIMIT)
            spread, limits = comparison["spread"], comparison["limits"]
            rating, unreliable = comparison["rating"], comparison["unreliable"]
            level = _two_solution_level(rating, spread)
            clean_up = {k: v for k, v in up.items() if not k.startswith("_") and k != "details"}
            clean_down = {k: v for k, v in down.items() if not k.startswith("_") and k != "details"}
            existing = up["details"].get("two_solutions")
            if existing is not None:
                known = [existing.get("primary"), existing.get("other"), *existing.get("others", [])]
                same = any(row is not None and max(abs(float(down[key]) - float(row[key]))
                                                   for key in ("Cl", "Cd", "Cm")) <= TWO_SOLUTION_TOL
                           for row in known)
                if same:
                    # The descending root is already in the existing record:
                    # keep its one record and its one note, and put the pair
                    # note on the down row reason too.
                    down["details"]["two_solutions"] = existing
                    _append_reason(down, str(existing.get("note", "")))
                else:
                    existing.setdefault("others", []).append(clean_down)
                    if rating == "UNRELIABLE":
                        existing["trust_rating"] = "UNRELIABLE"
                        existing.pop("uncertainty", None)
                        existing["limits"] = limits
                        existing["spread"] = spread
                    elif existing.get("trust_rating") != "UNRELIABLE":
                        # A worse MODERATE pair keeps the worst spread on the
                        # one record as the uncertainty.
                        old_spread = existing.get("spread", {})
                        old_limits = existing.get("limits", {})
                        worst_spread = {key: max(float(old_spread.get(key, 0.0)), float(spread[key]))
                                        for key in ("Cl", "Cd", "Cm")}
                        worst_limits = {key: max(float(old_limits.get(key, 0.0)), float(limits[key]))
                                        for key in ("Cl", "Cd", "Cm")}
                        existing["spread"] = worst_spread
                        existing["limits"] = worst_limits
                        existing["trust_rating"] = "MODERATE"
                        existing["uncertainty"] = dict(worst_spread)
                    down["details"]["two_solutions"] = existing
                    note = (f"hysteresis: another descending root is a new converged solution "
                            f"(dCl = {diff['Cl']:+.3g}, dCd = {diff['Cd']:+.3g}, dCm = {diff['Cm']:+.3g}; "
                            f"tolerance {TWO_SOLUTION_TOL:g}). The steady solution is not unique at this "
                            f"angle. {level}")
                    _append_reason(up, note)
                    _append_reason(down, note)
            else:
                note = (f"hysteresis: the descending pass found a different solution "
                        f"(dCl = {diff['Cl']:+.3g}, dCd = {diff['Cd']:+.3g}, dCm = {diff['Cm']:+.3g}; "
                        f"tolerance {TWO_SOLUTION_TOL:g}). The steady solution is not unique at this angle. "
                        f"{level}")
                up["reason"] = f"{up['reason']}; {note}" if up["reason"] else note
                for row, primary, other, route in (
                        (up, clean_up, clean_down, "hysteresis ascending pass"),
                        (down, clean_down, clean_up, "hysteresis descending pass")):
                    pair_note = (f"{TWO_SOLUTION_NOTE}: {route}: "
                                 f"Cl = {primary['Cl']:.6g}, Cd = {primary['Cd']:.6g}, Cm = {primary['Cm']:.6g}; "
                                 f"other: Cl = {other['Cl']:.6g}, Cd = {other['Cd']:.6g}, Cm = {other['Cm']:.6g}. "
                                 + level)
                    pair_entry = {
                        "trust_rating": rating,
                        "tolerance": TWO_SOLUTION_TOL,
                        "limits": limits,
                        "spread": spread,
                        "selected_route": route,
                        "note": pair_note,
                        "primary": primary,
                        "other": other,
                    }
                    if not unreliable:
                        pair_entry["uncertainty"] = dict(spread)
                    row.setdefault("details", {})["two_solutions"] = pair_entry


def _two_solution_level(rating: str, spread: dict) -> str:
    """Return the trust text of a graded two-solution pair of rating *rating*."""
    if rating == "UNRELIABLE":
        return ("Trust rating UNRELIABLE: a load differs by more than its limit, so the loads depend on "
                "the start route, and the wake checks do not select one solution.")
    return ("Trust rating MODERATE: each load difference is within its limit, so the loads are usable "
            f"with the spread as an uncertainty (dCl = {spread['Cl']:.3g}, dCd = {spread['Cd']:.3g}, "
            f"dCm = {spread['Cm']:.3g}).")


def _flag_two_solutions(row, other_row, primary_route: str, other_route: str, work: dict,
                        tolerance: float) -> None:
    """Add the two-solution note and both full results to a row (in place).

    The public loads of the row do not change: the row keeps the solution of
    the start route that the solver used. The note and
    ``details["two_solutions"]`` give the two solutions and their routes.
    The trust rating is UNRELIABLE when the spread of Cl, Cd or Cm is above
    its graded limit (:func:`two_solution_limits`). A smaller spread gives
    MODERATE (one step below the highest rating) and the spread as an
    uncertainty in the details. ``tolerance`` is the comparison limit of
    Cl, Cd and Cm [-] that the check used (:func:`two_solution_tolerance`).
    """
    comparison = _grade_two_solutions(row, other_row, ("Cl", "Cd", "Cm"), TWO_SOLUTION_ABSOLUTE_LIMIT)
    spread = comparison["spread"]
    limits = comparison["limits"]
    unreliable = comparison["unreliable"]
    rating = comparison["rating"]
    level = _two_solution_level(rating, spread)
    note = (f"{TWO_SOLUTION_NOTE} at this closed sharp trailing edge: {primary_route}: "
            f"Cl = {row['Cl']:.6g}, Cd = {row['Cd']:.6g}, Cm = {row['Cm']:.6g}; {other_route}: "
            f"Cl = {other_row['Cl']:.6g}, Cd = {other_row['Cd']:.6g}, Cm = {other_row['Cm']:.6g}. "
            f"The result keeps the solution of the {primary_route}. {level}")
    row["reason"] = f"{row['reason']}; {note}" if row["reason"] else note
    primary = {k: v for k, v in row.items() if not k.startswith("_") and k != "details"}
    other = {k: v for k, v in other_row.items() if not k.startswith("_") and k != "details"}
    entry = {
        "trust_rating": rating,
        "tolerance": float(tolerance),
        "limits": limits,
        "spread": spread,
        "selected_route": primary_route,
        "note": note,
        "primary": primary,
        "other": other,
        "check_work": dict(work, route=other_route),
    }
    if not unreliable:
        entry["uncertainty"] = dict(spread)
    row.setdefault("details", {})["two_solutions"] = entry


def _two_solution_seed_angles(alpha: float, warm_from) -> list[float]:
    """Return the seed angles [deg] of the check, nearest to *alpha* first.

    The steps of :data:`TWO_SOLUTION_SEED_STEPS` below the angle; a step
    below 0 deg for a positive angle uses the 0 deg seed. The previous
    converged angle of a sweep (``warm_from``) is also a seed when given.

    Parameters
    ----------
    alpha : float
        Angle of the row [deg].
    warm_from : float or None
        Start angle of the warm start of the primary row [deg], or None for
        a cold start.

    Returns
    -------
    list of float
        Seed angles [deg], nearest first, without repeated values.
    """
    alpha = float(alpha)
    seeds: list[float] = []
    for step in TWO_SOLUTION_SEED_STEPS:
        seed_angle = alpha - float(step)
        if alpha > 0.0 and seed_angle <= 0.0:
            seed_angle = 0.0
        if seed_angle != alpha and seed_angle not in seeds:
            seeds.append(seed_angle)
    if warm_from is not None:
        previous = float(warm_from)
        if previous != alpha and previous not in seeds:
            seeds.append(previous)
    seeds.sort(key=lambda a: abs(alpha - a))
    return seeds


def _same_mesh(first, second) -> bool:
    """Return True when two setups solve the same node coordinates [m]."""
    a = np.asarray(first.sys.nodes_ref, dtype=np.float64)
    b = np.asarray(second.sys.nodes_ref, dtype=np.float64)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=0.0, atol=1e-12))


def _stalled_in_float32(result, bk) -> bool:
    """Return True for a float32 solve of the check that stalled near the tolerance floor.

    Such a solve normally ends at its iteration limit with a residual near
    :data:`ventorum.panel2d.vii.FLOAT32_TOL_FLOOR`: at most
    :data:`TWO_SOLUTION_STALL_FACTOR` times the floor (6e-6). The state is a
    solution to the round-off of float32, but it does not meet the stop
    tests. (A state with a small residual that fails only an acceptance test,
    the wake source test or the stagnation station rule, also counts.) The
    check uses it as a start value, because a start value need
    not meet them, and solves a stalled route on (see
    :func:`_solve_stalled_route`). In float64 the round-off is far below the
    tolerance, so a solve that stops above the tolerance is not such a stall.

    Parameters
    ----------
    result : ventorum.panel2d.vii.NewtonResult
        Result of a Newton solve.
    bk : dict or None
        Linear-algebra backend.

    Returns
    -------
    bool
        True when the solve stalled near the float32 floor.
    """
    if result.converged or not vii._is_float32((bk or _NUMPY)["dtype"]) or result.state is None:
        return False
    return bool(result.residual <= TWO_SOLUTION_STALL_FACTOR * vii.FLOAT32_TOL_FLOOR)


def _solve_stalled_route(setup, result, max_iter, bk, ctl):
    """Solve a stalled float32 route of the check on; return (result, factor on the comparison limit [-]).

    A second solution at a state of :func:`_stalled_in_float32` would be
    lost, because the solve did not converge. More iterations with the same
    tolerance gave the same state in the measured case: no step reduces the
    residual there. The check therefore starts one more Newton solve from
    the state with :data:`TWO_SOLUTION_STALL_FACTOR` times the floor (6e-6)
    as the tolerance. This solve applies all acceptance tests of the solver.
    Its solution is less accurate, so the comparison limit grows by the same
    factor (6e-4): it stays 100 times the tolerance. The solver does not use
    this tolerance for its own rows. Every other result comes back unchanged
    with the factor 1.

    Parameters
    ----------
    setup : ventorum.panel2d.vii.CaseSetup
        Setup of the route at the angle.
    result : ventorum.panel2d.vii.NewtonResult
        Result of the last solve of the route.
    max_iter : int
        Iterations per Newton solve [-].
    bk : dict or None
        Linear-algebra backend.
    ctl : _AngleWork
        Work record of the check.

    Returns
    -------
    tuple
        The result of the route and the factor on the comparison limit [-].
    """
    if not _stalled_in_float32(result, bk):
        return result, 1.0
    tolerance = TWO_SOLUTION_STALL_FACTOR * vii.FLOAT32_TOL_FLOOR
    stalled = float(result.residual)
    result = _solve_one(setup, result.state.copy(), tolerance, max_iter, 1.0, bk, ctl)
    result.reason += (f"{'' if result.reason.endswith('.') else '.'} Float32 route of the two-solution check: the solve "
                      f"at the tolerance floor {vii.FLOAT32_TOL_FLOOR:g} stalled at a largest residual of "
                      f"{stalled:.3g}. A second solve from that state used the tolerance {tolerance:g}")
    return result, TWO_SOLUTION_STALL_FACTOR


def _two_solution_check(setup, row, warm_from, body, re, tol, max_iter, kw, bk, rules, cache,
                        start_route: str | None = None) -> None:
    """Look for a second converged solution at a closed sharp trailing edge (in place).

    The check runs only for a converged angle of a closed sharp edge (the
    layout marks it sharp), only when ``cache["detect_two_solutions"]`` is
    not False, and only when the Newton tolerance is well below the
    comparison limit (:func:`two_solution_check_allowed`). It does not
    change the returned solution. The sweep (warm-primary) entry tries a
    cold start at the angle first (the angle probe from the
    quasi-simultaneous first estimate, then the cold path). Both entries
    also try warm seeds below the angle: each seed angle of
    :func:`_two_solution_seed_angles` is solved cold, then warm started to the
    angle. The first route that gives a different converged solution is the
    other route. A solution is different when one of Cl, Cd or Cm differs by
    more than the comparison limit of the precision
    (:func:`two_solution_tolerance`: 1e-4, in float32 2e-4). A smaller
    spread is the same solution, and the check tries the next route. A
    float32 seed that stalls near the tolerance floor is still a start
    value, and a float32 route that stalls there is solved on (see
    :func:`_stalled_in_float32` and :func:`_solve_stalled_route`). If the
    other solution passes the acceptance tests that the solver applies to
    its own rows (see :func:`_acceptance_note`), the check adds the note
    and ``details["two_solutions"]`` (see :func:`_flag_two_solutions`). The
    trust rating of the flag is UNRELIABLE when a difference is above its
    graded limit (:func:`two_solution_limits`), else MODERATE with the
    spread as an uncertainty. An other solution that fails these tests is
    not a second solution: it is recorded in ``details["rejected_other"]``
    (route, reason, loads and work) and no note is added. The work of the
    check is in these entries and not in the public counters.

    The other route solves the primary node coordinates (``setup.sys.nodes_ref``)
    without the sharp-edge retry, so the comparison uses one mesh. The check
    and the opened-edge solve together run with a total work limit of
    :func:`two_solution_work_limit` (the allowance that the agent work
    estimate reserves); the opened-edge solve gets the part that the check
    left. This limit, a singular linear system or a wake that reaches the
    ground can stop the check before its last route. The row then gets a
    note (:data:`TWO_SOLUTION_STOPPED_NOTE`) and
    ``details["two_solution_check"]`` with the reason of the stop, the route
    and the work. The check finds a second solution when the tried
    route reaches it. It cannot prove that a solution is unique. It works on
    a copy of the sweep cache, so it cannot store a start value that the
    next primary angle reuses.

    ``start_route`` names the start route of the primary row in the note and
    in ``selected_route``. None names it from ``warm_from`` (a cold start at
    the angle, or a warm start from that angle). The final row of a flap
    deflection continuation gives its own name: it comes from neither. The
    opened-edge solve does not repeat the deflection path. It starts cold at
    the angle there, and its record names that route.
    """
    cache = dict(cache)
    if not row.get("converged") or not cache.get("detect_two_solutions", True):
        return
    if not two_solution_check_allowed(tol):
        return
    layout = getattr(setup.sys, "layout", None)
    if layout is None or not layout.sharp[0]:
        return
    alpha = float(row["alpha"])
    limit = two_solution_tolerance((bk or _NUMPY)["dtype"])
    total_limit = two_solution_work_limit(max_iter, rules)
    check_rules, bounded = _limited_rules(rules, total_limit)
    ctl = _AngleWork(alpha, check_rules)
    ctl.long_path = bounded
    check_body = np.asarray(getattr(setup.sys, "nodes_ref", body), dtype=np.float64)
    # The other route stays on the primary mesh: no sharp-edge bisection.
    cache["refine_edge"] = False
    other_setup = other_row = None
    other_route = None
    tolerance = limit
    found = False
    stopped = None
    try:
        if warm_from is not None:
            other_route = "cold start at the angle"
            probe = _angle_probe(check_body, alpha, re, tol, max_iter, kw, bk, ctl)
            if probe is not None and probe[1].converged:
                other_setup, other = probe
            else:
                other_setup, other = _cold_path(check_body, alpha, re, tol, max_iter, kw, bk, ctl=ctl,
                                                cache=cache)
            other, factor = _solve_stalled_route(other_setup, other, max_iter, bk, ctl)
            tolerance = factor * limit
            if other.converged:
                other_row = row_from_result(other_setup, other, alpha)
                found = _solutions_differ(row, other_row, tolerance)
        if not found:
            for seed_angle in _two_solution_seed_angles(alpha, warm_from):
                if ground_contact(check_body, seed_angle, kw) is not None:
                    continue
                other_route = f"warm start from {seed_angle:g} deg"
                seed_setup = prepare_case(check_body, seed_angle, re, **kw)
                seed = _cold_solve(seed_setup, tol, max_iter, bk, ctl)
                if not seed.converged and not _stalled_in_float32(seed, bk):
                    continue
                other_setup = setup
                other = _solve_one(setup, warm_state(setup, seed_setup, seed.state), tol, max_iter, 1.0,
                                   bk, ctl)
                other, factor = _solve_stalled_route(setup, other, max_iter, bk, ctl)
                tolerance = factor * limit
                if not other.converged:
                    continue
                other_row = row_from_result(setup, other, alpha)
                found = _solutions_differ(row, other_row, tolerance)
                if found:
                    break
    except (_BudgetUsedUp, _StageBudgetUsedUp):
        ctl.cut = True
    except cp.WakeGroundError as exc:
        stopped = str(exc)
    except vii.linalg_errors((bk or _NUMPY)["xp"]) as exc:
        stopped = f"a linear system of this route is singular ({exc})"
    if not found:
        if ctl.cut:
            # Also when the limit cut the last solve and no further attempt asked for work.
            stopped = f"its work limit of {check_rules.work_budget} Newton iterations was used up"
        if stopped is not None:
            _set_details(row, {"two_solution_check": dict(ctl.counters(), stopped=stopped, route=other_route)})
            _append_reason(row, f"{TWO_SOLUTION_STOPPED_NOTE}: the check stopped at the {other_route}: {stopped}")
        return
    if not _same_mesh(setup, other_setup):
        _set_details(row, {"two_solution_check": {"skipped": "the other solution is on another mesh",
                                                  "route": other_route}})
        return
    rejection = _acceptance_note(other_row)
    if rejection is not None:
        # The solver would restart or sign this solution. Keep it visible
        # (route, reason and loads), but do not count it as a second solution.
        _set_details(row, {"rejected_other": dict(ctl.counters(), route=other_route, reason=rejection,
                                                 Cl=float(other_row["Cl"]), Cd=float(other_row["Cd"]),
                                                 Cm=float(other_row["Cm"]))})
        return
    _flag_two_solutions(row, other_row, start_route or _start_route(warm_from), other_route, ctl.counters(),
                        tolerance)
    spent = int(ctl.counters()["newton_iterations"])
    opened_limit = None if total_limit <= 0 else max(0, total_limit - spent)
    _opened_edge_solve(setup, row, other_row, warm_from, re, tol, max_iter, kw, bk, rules, cache,
                       work_limit=opened_limit)


def _opened_edge_solve(setup, row, other_row, warm_from, re, tol, max_iter, kw, bk, rules, cache,
                       work_limit: int | None = None) -> None:
    """Solve the minimally opened section of a flagged angle and record it (in place).

    The minimally opened section has a gap just above
    :data:`ventorum.panel2d.solver.SHARP_TE_GAP` (see
    :func:`open_trailing_edge`), so its edge is blunt and the inviscid system
    is regular. The entry is information only: it does not change the public
    loads, the trust rating, the spread or the V1 trust. The solve repeats
    the start route of the primary row: a cold start at the angle, or a cold
    start at the warm-start angle and a warm start to the angle. The final
    row of a flap deflection continuation is the exception: its opened
    section starts cold at the angle. Its work is
    added to ``details["two_solutions"]["check_work"]``, not to the public
    counters. A failure of the opened solve (no convergence, ground contact,
    a work budget) is recorded with ``converged=False`` and its reason, and
    never changes the primary result. The opened solve runs inside the
    combined work limit of :func:`two_solution_work_limit` and does not
    reuse the closed-section seed entries of the sweep cache.

    Parameters
    ----------
    setup : ventorum.panel2d.vii.CaseSetup
        Setup of the final row.
    row : dict
        Result row of the kept solution, already flagged with
        ``details["two_solutions"]``.
    other_row : dict
        Result row of the other closed-edge solution.
    warm_from : float or None
        Start angle [deg] of the warm start of the primary row, or None for
        a cold start.
    re : float
        Reynolds number [-].
    tol : float
        Newton tolerance [-].
    max_iter : int
        Iterations per Newton solve [-].
    kw : dict
        Case settings (see :func:`prepare_case`).
    bk : dict or None
        Linear-algebra backend.
    rules : StopRules
        Stop rules and work budgets.
    cache : dict
        Copy of the sweep cache of the primary solve. The opened solves use it
        and cannot store a start value for the next primary angle.
    work_limit : int or None, optional
        Newton-iteration limit of the opened solve [-]. None uses
        :func:`two_solution_work_limit` of the given rules. Zero records a
        failed opened solve (the check used the combined allowance).
    """
    entry = row["details"]["two_solutions"]
    alpha = float(row["alpha"])
    opened = open_trailing_edge(setup.sys.nodes_ref)
    route = _start_route(warm_from)
    skip_reason = None
    if int(rules.work_budget) <= 0:
        limit = 0
    elif work_limit is None:
        limit = two_solution_work_limit(max_iter, rules)
    else:
        limit = max(0, int(work_limit))
    if int(rules.work_budget) > 0 and limit <= 0:
        opened_rules, bounded = rules, False
        skip_reason = "the two-solution check allowance was used up before the opened-edge solve"
    else:
        opened_rules, bounded = _limited_rules(rules, limit)
    ctl = _AngleWork(alpha, opened_rules)
    ctl.long_path = bounded
    # A closed-section start value of the sweep cache is not valid for the
    # opened body. Drop the seed entries; the opened solve writes its own.
    opened_cache = {
        key: value for key, value in cache.items()
        if key != "zero_lift" and not (
            isinstance(key, tuple) and len(key) == 2 and key[1] in ("length", "first_mean"))
    }
    opened_cache["refine_edge"] = False
    record = {"gap": OPENED_EDGE_GAP, "route": route}
    result = opened_setup = None
    reason = skip_reason
    try:
        if skip_reason is not None:
            raise _BudgetUsedUp()
        contact = ground_contact(opened, alpha, kw)
        if contact is not None:
            reason = contact
        elif warm_from is None:
            opened_setup, result = _cold_path(opened, alpha, re, tol, max_iter, kw, bk, ctl=ctl,
                                              cache=opened_cache)
        else:
            seed_angle = float(warm_from)
            contact = ground_contact(opened, seed_angle, kw)
            if contact is not None:
                reason = contact
            else:
                seed_setup = prepare_case(opened, seed_angle, re, **kw)
                seed = _cold_solve(seed_setup, tol, max_iter, bk, ctl)
                if not seed.converged:
                    reason = f"the seed at {seed_angle:g} deg did not converge: {seed.reason}"
                else:
                    opened_setup = prepare_case(opened, alpha, re, **kw)
                    result = _solve_one(opened_setup, warm_state(opened_setup, seed_setup, seed.state),
                                        tol, max_iter, 1.0, bk, ctl)
    except (_BudgetUsedUp, _StageBudgetUsedUp):
        if skip_reason is None:
            reason = f"the work budget of {opened_rules.work_budget} Newton iterations was used up"
    except (cp.WakeGroundError, ValueError, *vii.linalg_errors((bk or _NUMPY)["xp"])) as exc:
        reason = str(exc) or type(exc).__name__
    if result is not None and result.converged:
        opened_row = row_from_result(opened_setup, result, alpha)
        distances = {name: max(two_solution_spread(opened_row, ref).values())
                     for name, ref in (("primary", row), ("other", other_row))}
        nearest = "primary" if distances["primary"] <= distances["other"] else "other"
        record.update(converged=True, Cl=float(opened_row["Cl"]), Cd=float(opened_row["Cd"]),
                      Cm=float(opened_row["Cm"]), nearest_branch=nearest, distances=distances)
        far = "other" if nearest == "primary" else "primary"
        sentence = (
            f"The minimally opened section (gap {OPENED_EDGE_GAP:.2e} chord, {route}) gives "
            f"Cl = {opened_row['Cl']:.6g}, Cd = {opened_row['Cd']:.6g}, Cm = {opened_row['Cm']:.6g}, nearer the "
            f"{nearest} solution (distance {distances[nearest]:.3g} against {distances[far]:.3g}). This is "
            "information only: a small gap gives one solution, but it does not decide which closed-edge "
            "solution is reliable."
        )
    else:
        if reason is None:
            reason = result.reason if result is not None else "no result"
        record.update(converged=False, reason=str(reason))
        sentence = (f"The minimally opened section (gap {OPENED_EDGE_GAP:.2e} chord, {route}) did not converge: "
                    f"{str(reason).rstrip('.')}. This is information only.")
    entry["opened_edge"] = record
    entry["note"] = f"{entry['note']} {sentence}"
    row["reason"] = f"{row['reason']} {sentence}"
    for key, value in ctl.counters().items():
        entry["check_work"][key] = int(entry["check_work"].get(key, 0)) + int(value)


def ground_contact(body, alpha, kw) -> str | None:
    """Return the reason when the section touches the ground at an angle, else None.

    The section is rotated and placed as in the solves (see
    :func:`ventorum.panel2d.solver.place_in_ground_effect`). A free-air
    case (height None) or an unknown height reference gives None: the
    solve itself then gives the result or the error.

    Parameters
    ----------
    body : np.ndarray or AirfoilShape
        Airfoil coordinates [m].
    alpha : float
        Angle of attack [deg].
    kw : dict
        Case settings (height, height reference, pivot, reference chord
        and moment reference point are used).

    Returns
    -------
    str or None
        The reason of the failed angle, or None when the section is above
        the ground.
    """
    from ventorum.panel2d import solver as sv

    h = kw.get("height")
    ref = kw.get("height_reference", "pivot")
    if h is None or ref not in ("pivot", "trailing_edge"):
        return None
    pivot = kw.get("pivot")
    if pivot is None:
        pivot = resolve_reference(body, kw.get("chord_ref"), kw.get("moment_ref"))[2]
    coords = body.coords if isinstance(body, AirfoilShape) else body
    try:
        sv.place_in_ground_effect([np.asarray(coords, dtype=np.float64)], float(alpha), h, ref, pivot)
    except ValueError:
        return (f"the section is under or touches the ground at alpha = {float(alpha):g} deg "
                f"(height {h:g} m, height reference {ref})")
    return None


def zero_lift_angle(body, kw) -> float:
    """Estimate the inviscid zero-lift angle [deg] for the cold start.

    Keep the original continuation path. Use zero circulation in free
    air and zero pressure lift in ground effect for this estimate only.

    Parameters
    ----------
    body : np.ndarray
        Airfoil coordinates [m].
    kw : dict
        Case settings (height, height reference, reference chord and
        pivot are used).

    Returns
    -------
    float
        Angle where the inviscid lift is zero [deg], from two inviscid
        solves (at :data:`ZERO_LIFT_PROBE_ANGLES`, 0 and 4 deg).

    Raises
    ------
    ValueError
        If the section touches the ground at a probe angle (see
        :func:`ground_contact`).
    """
    from ventorum.panel2d.solver import _solve_inviscid

    h = kw.get("height")
    opts = {} if h is None else {"height": h, "height_reference": kw.get("height_reference", "pivot"),
                                 "pivot": kw.get("pivot")}
    a_hi = ZERO_LIFT_PROBE_ANGLES[1]
    # The probe needs the lift only: the solver does not compute Cp, Cd and Cm.
    cl_circulation, cl_pressure = _solve_inviscid(body, list(ZERO_LIFT_PROBE_ANGLES), chord_ref=kw.get("chord_ref"),
                                                  _lift_only=True, **opts)
    cl = cl_circulation if h is None else cl_pressure
    # The first probe angle is 0 deg.
    return float(-a_hi * cl[0] / (cl[1] - cl[0]))


def _transfer_edge(source, target, state, index):
    """Transfer a Newton start across a bisection of the last turbulent panel.

    Insert or remove the midpoint. The stagnation indices move with
    the old nodes. The first wake length changes, so interpolate the
    wake variables at the new distances [m] from the edge.
    """
    start = state.copy()
    shift = target.n - source.n
    if shift > 0:
        mid = 0.5 * (state.x[index - 1] + state.x[index])
        start.x = np.insert(state.x, index, mid, axis=0)
    else:
        start.x = np.delete(state.x, index, axis=0)
        # The added midpoint can become laminar during the retry.
        side = int(index != 1)
        if state.itr[side] >= len(vii._sides(source, state)[side]) - 2:
            start.itr[side] -= 1
    if index == 1:
        start.i_s += shift
        start.panel += shift
        if start.drop >= 0:
            start.drop += shift
    old = np.r_[0., np.cumsum(source.sys.wake_len)]
    new = np.r_[0., np.cumsum(target.sys.wake_len)]
    for j in range(3):
        start.x[target.n:, j] = np.interp(new, old, state.x[source.n:, j])
    return start


def _retry_edge(setup, failed, tol, max_iter, kw, bk, ctl):
    """Resolve the last panel on the side of a stalled sharp-edge energy equation.

    The common edge speed depends on the last two intervals of each
    side. Bisect the last panel on the affected side without changing
    the polygon. Retain the sharp-edge equations and all acceptance
    checks. Only interpolate between two turbulent stations. The solve
    has its own allowance of one angle work budget (see
    :class:`_AngleWork`), so a sweep that used the angle budget on its
    warm path can still use the retry.

    Only the angle probe of :func:`_cold_path` with the length weights
    calls this function. The wake-weight continuation must not call it:
    its solution starts a solve on the input mesh (see
    :func:`warm_state`), which needs a state on the same mesh.
    """
    if kw.get("wake_weights", "length") != "length":
        return None
    side = failed._edge_stall
    state = failed.state
    nodes = vii._sides(setup, state)[side]
    if state.itr[side] >= len(nodes) - 2:
        return None
    index = 1 if side == 0 else setup.n - 1
    xy = setup.sys.nodes_ref
    body = np.insert(xy, index, 0.5 * (xy[index - 1] + xy[index]), axis=0)
    # The retry has its own allowance of one angle work budget. Count
    # this work. Do not report a failed iterate on another mesh as the
    # best failed attempt on the input mesh.
    best = ctl.best
    ctl.edge_active = True
    try:
        ctl.check(max_iter, setup.sys.alpha)
        fine = prepare_case(body, setup.sys.alpha, setup.re, **kw)
        start = _transfer_edge(setup, fine, state, index)
        trial = _solve_one(fine, start, tol, max_iter, 1.0, bk, ctl)
    finally:
        ctl.edge_active = False
        ctl.best = best
    if not trial.converged or wake_sawtooth_index(trial.state.x[fine.n:, 0]) > WAKE_SAWTOOTH_LIMIT:
        return None
    ctl.edge_split = (setup, index)
    surface = "upper" if side == 0 else "lower"
    trial.reason = (f"{trial.reason.rstrip('.')}. The sharp-edge energy equation stalled. "
                    f"The solver bisected the last {surface} panel and used {fine.n - 1} panels. "
                    "Check the loads on a finer mesh.")
    return fine, trial


def _cold_path(body, alpha, re, tol, max_iter, kw, bk=None, ctl=None, cache=None):
    """Solve an angle without a converged neighbour.

    A cold start (first estimate by direct marches) is reliable near the
    zero-lift angle, where the edge velocity has no strong suction peak.
    When the angle is more than CONTINUATION_STEP from the inviscid
    zero-lift angle, the solver starts cold at the zero-lift angle and
    continues to the angle in steps of at most CONTINUATION_STEP (each with
    the halving of :func:`_warm_path`; both tests have the round-off
    tolerance ANGLE_MATCH_DEG, see :func:`_continuation_steps`); the intermediate solutions serve as
    start values only. When that start fails, a cold start at the angle
    itself is the last attempt. ``cache`` (a dict per sweep) keeps the cold
    start at the zero-lift angle, which is the same for every angle of a
    sweep; a later angle reuses it instead of solving it again.

    Angle probe: before the continuation path, one Newton solve at the
    angle itself starts from the quasi-simultaneous first estimate (see
    :func:`ventorum.panel2d.vii.initial_state`) at omega = 1, without the
    retry after a residual-window stop (see :func:`_angle_probe`). When it
    converges, the path is not used. Reason (measured, NACA 4412, 161
    nodes, 4 deg, Re 1e6, ground heights h/c 0.3 to 3.0): with the relaxed
    quasi-simultaneous sweeps the cold start at the zero-lift angle
    converges, the path then often stops in a late step, and the cold start
    at the angle converges after it; the probe converges there in 10 to 15
    Newton iterations, against 115 to 360 for the path. The solves with
    the "first_mean" wake weights (the wake-weight continuation) have no
    probe.

    Work budgets (with ``ctl``): the cold start at the zero-lift angle has
    the budget ``cold_start_budget`` and each continuation step the budget
    ``step_budget`` of the stop rules; the solves at the angle itself use
    the budget of the angle. A stage of the path that fails (budget used
    up, or no convergence) is named in a note of the angle, and the cold
    start at the angle follows. The whole path has a total work cap of
    PATH_STEP_ITERATIONS per step plus PATH_ITERATIONS_BASE: a far angle
    would otherwise spend a new step budget on every step. The cap counts
    every stage solve of the angle, not one path: the cold start at the
    zero-lift angle, the steps, the sharp-edge retry and both wake-weight
    paths add to the same counter (``ctl.path_iterations``), which is not
    reset between them. A heavy first path therefore leaves less cap for
    the second (mean-weight) path.

    Even a long path needs only its final solve to fit the remaining
    angle budget. The number of intermediate steps gives no lower bound
    on the work at the target. Skip the path when no target solve is left.

    Only the failure-cost tests set ``_SHARE_PATH_BUDGET``. This private
    control repeats the former shared limit on long paths. It charges
    intermediate solves to the target and can lose a convergent angle.
    The solver has no option to enable it.

    Ground contact: when the section touches the ground at a probe angle
    of :func:`zero_lift_angle`, at the zero-lift angle or at a step of the
    path (see :func:`ground_contact`), the path and the angle probe are not
    used: the cold start at the angle is the only attempt, and a note of
    the angle names the reason.
    """
    contact = next(filter(None, (ground_contact(body, a, kw) for a in ZERO_LIFT_PROBE_ANGLES)), None)
    n = 0
    if contact is None:
        if cache is not None and "zero_lift" in cache:
            a0 = cache["zero_lift"]
        else:
            a0 = zero_lift_angle(body, kw)
            if cache is not None:
                cache["zero_lift"] = a0
        n = _continuation_steps(alpha, a0)
        if _SHARE_PATH_BUDGET and ctl is not None and ctl.rules.work_budget > 0:
            ctl.long_path = n * vii.STALL_WINDOW > WORK_BUDGET
        if n > 0 and kw.get("height") is not None:
            path = (a0 if k == 0 else a0 + (alpha - a0) * k / n for k in range(n + 1))
            contact = next(filter(None, (ground_contact(body, a, kw) for a in path)), None)
    if contact is not None:
        n = 0
        _path_note(ctl, f"not used, because {contact}; cold start at the angle")
    if n > 0 and kw.get("wake_weights", "length") == "length":
        probe = _angle_probe(body, alpha, re, tol, max_iter, kw, bk, ctl)
        if probe is not None and probe[1].converged:
            return probe
        # The probe and thus this retry run only with the length weights.
        # The wake-weight continuation cannot get a solution on another mesh.
        if (probe is not None and ctl is not None and cache and cache.get("refine_edge")
                and probe[1]._edge_stall is not None and probe[1].residual <= COLD_SKIP_RESIDUAL):
            retry = _retry_edge(*probe, tol, max_iter, kw, bk, ctl)
            if retry is not None:
                return retry
    if n > 0 and ctl is not None and ctl.long_path and ctl.remaining() < n:
        _path_note(ctl, f"the work budget cannot cover {n} steps even at one Newton iteration per step")
        n = 0
    if n > 0:
        if ctl is not None:
            # No budget left at the angle: the continuation path cannot end in a solve at the angle.
            ctl.check(max_iter, alpha)
        rules = StopRules() if ctl is None else ctl.rules
        cold_name = f"cold start at the zero-lift angle {a0:.4g} deg"
        key = (a0, kw.get("wake_weights", "length"))
        if cache is not None and key in cache:
            s0, r0 = cache[key]
        else:
            s0, r0 = None, None
            stage = _enter_stage(ctl, cold_name, "cold-start", rules.cold_start_budget)
            try:
                s0 = prepare_case(body, a0, re, **kw)
                r0 = _cold_solve(s0, tol, max_iter, bk, ctl, retry=False)
            except cp.WakeGroundError:
                s0, r0 = None, None
            except _StageBudgetUsedUp:
                r0 = None
                _path_note(ctl, f"{cold_name} stopped: {stage.label()} used up")
            finally:
                _leave_stage(ctl)
            # The independent cold-start limit is the same for every target.
            if cache is not None and not (ctl is not None and ctl.long_path):
                cache[key] = (s0, r0)
        if r0 is not None and not r0.converged:
            _path_note(ctl, f"{cold_name} did not converge: {r0.reason}")
        if r0 is not None and r0.converged:
            prev = (s0, r0.state)
            setup, res = s0, r0
            # Total work cap of the path (see PATH_STEP_ITERATIONS). It counts the work of the
            # zero-lift cold start and of the steps. A cap before a step keeps a converged last step.
            path_cap = PATH_STEP_ITERATIONS * n + PATH_ITERATIONS_BASE if ctl is not None else 0
            for k in range(1, n + 1):
                if path_cap and ctl.path_iterations >= path_cap:
                    _path_note(ctl, f"the continuation path reached its work cap of {path_cap} "
                               "Newton iterations")
                    res = None
                    break
                if ctl is not None and ctl.long_path and ctl.remaining() < n - k + 1:
                    _path_note(ctl, f"the work budget cannot cover the remaining {n - k + 1} steps "
                               "even at one Newton iteration per step")
                    res = None
                    break
                a = a0 + (alpha - a0) * k / n
                step_name = f"continuation step {k} of {n}, from {prev[0].sys.alpha:.4g} deg to {a:.4g} deg"
                stage = _enter_stage(ctl, step_name, "continuation-step", rules.step_budget)
                try:
                    setup, res = _warm_path(body, a, re, prev, tol, max_iter, kw, 0, bk, ctl=ctl)
                except _StageBudgetUsedUp:
                    res = None
                finally:
                    _leave_stage(ctl)
                if res is None or not res.converged:
                    if stage is not None and ctl.rules.work_budget > 0 and 0 < stage.budget <= stage.iterations:
                        _path_note(ctl, f"{step_name} stopped: {stage.label()} used up")
                    else:
                        _path_note(ctl, f"{step_name} did not converge: {res.reason}")
                    break
                prev = (setup, res.state)
            if res is not None and res.converged:
                return setup, res
    if ctl is not None:
        ctl.check(max_iter, alpha)
    setup = _attempt_setup(body, alpha, re, kw, ctl)
    return setup, _cold_solve(setup, tol, max_iter, bk, ctl)


def _angle_probe(body, alpha, re, tol, max_iter, kw, bk=None, ctl=None):
    """Solve an angle once from the quasi-simultaneous first estimate; return (setup, result) or None.

    The Newton solve starts at omega = 1 from the relaxed quasi-simultaneous
    sweeps (:data:`ventorum.panel2d.vii.QS_SWEEPS`, :data:`ventorum.panel2d.vii.QS_RELAX`)
    and has no retry after a residual-window stop, so a failed probe costs
    about one stagnation window. It counts in the work budget of the angle.
    None is returned when the marches of the first estimate meet a singular
    linear system.
    """
    if ctl is not None:
        ctl.check(max_iter, alpha)
    setup = _attempt_setup(body, alpha, re, kw, ctl)
    try:
        init = vii.initial_state(setup, sweeps=vii.QS_SWEEPS, relax=vii.QS_RELAX)
    except np.linalg.LinAlgError:
        return None
    start = init.copy() if ctl is not None else init
    result = _solve_one(setup, init, tol, max_iter, 1.0, bk, ctl, retry_window=False)
    if ctl is not None and not result.converged:
        ctl.probe = (setup, start, result)
    return setup, result


def _continuation_steps(alpha, a0) -> int:
    """Return the number of continuation steps from the zero-lift angle to an angle (0: no continuation path).

    The path is used when the angle is more than CONTINUATION_STEP from the zero-lift angle, and its
    steps are at most CONTINUATION_STEP long. Both tests use the round-off tolerance ANGLE_MATCH_DEG, so
    an angle a whole number of steps from the zero-lift angle gives the same steps on every platform
    (for a symmetric section the zero-lift angle is 0 deg only up to a round-off of either sign).

    Parameters
    ----------
    alpha : float
        Angle of attack [deg].
    a0 : float
        Inviscid zero-lift angle [deg] (see :func:`zero_lift_angle`).

    Returns
    -------
    int
        Number of continuation steps, 0 when the angle is within CONTINUATION_STEP (plus the tolerance)
        of the zero-lift angle.
    """
    distance = abs(float(alpha) - float(a0))
    if distance <= CONTINUATION_STEP + ANGLE_MATCH_DEG:
        return 0
    return int(np.ceil((distance - ANGLE_MATCH_DEG) / CONTINUATION_STEP))


def _enter_stage(ctl, name: str, kind: str, budget: int):
    """Start a stage of the continuation path in the work record ``ctl``; return the stage (None without ctl)."""
    if ctl is None:
        return None
    ctl.stage = _Stage(name, kind, budget)
    return ctl.stage


def _leave_stage(ctl):
    """End the stage of the continuation path in the work record ``ctl``."""
    if ctl is not None:
        ctl.stage = None


def _path_note(ctl, text: str):
    """Record the failed stage of the continuation path in the notes of the angle."""
    if ctl is not None:
        ctl.note("continuation path: " + text)


#: Panel count ratio of the second internal mesh of a sparse section [-].
_MESH_CHECK_RATIO = 1.6


def _internal_mesh_check(out, surface, n_nodes, sweep):
    """Compare the loads of a sparse section with a finer internal mesh (in place).

    Solve the sweep again on the same spline with ``_MESH_CHECK_RATIO``
    times the panel count. Each row gets ``details["internal_mesh"]`` with
    the node counts and the signed differences (finer minus solve) of Cl,
    Cd and Cm [-]. A converged row also gets a note with the absolute
    differences, or a note that the check is not available.

    Parameters
    ----------
    out : dict
        Result rows of the solve mesh by angle [deg]; changed in place.
    surface : np.ndarray
        Checked input points [m].
    n_nodes : int
        Node count of the solve mesh [-].
    sweep : callable
        Solves all angles on given nodes [m] and returns rows by angle.
    """
    check = _sparse_mesh(surface, refine=_MESH_CHECK_RATIO)
    fine = None
    if check is not None:
        # The notes below report the outcome of the second sweep.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fine = sweep(check[0], detect=False, hysteresis_pass=False)
    n_check = None if check is None else len(check[0])
    advice = "Check the section with repanel() and return_solve_mesh=True."
    nan = float("nan")
    for a, row in out.items():
        info = {"solve_nodes": int(n_nodes), "check_nodes": n_check, "check_converged": False,
                "dCl": nan, "dCd": nan, "dCm": nan}
        other = None if fine is None else fine[a]
        if other is not None and other["converged"]:
            info.update(check_converged=True, dCl=other["Cl"] - row["Cl"], dCd=other["Cd"] - row["Cd"],
                        dCm=other["Cm"] - row["Cm"])
            note = (f"Uncertainty of the fixed internal mesh: a second internal mesh with {n_check} nodes "
                    f"gives |dCl| = {abs(info['dCl']):.3g}, |dCd| = {abs(info['dCd']):.3g}, "
                    f"|dCm| = {abs(info['dCm']):.3g}. {advice}")
        elif check is None:
            note = f"No second internal mesh is available, so the uncertainty of the internal mesh is unknown. {advice}"
        else:
            note = (f"The second internal mesh with {n_check} nodes did not converge, so the uncertainty "
                    f"of the internal mesh is unknown. {advice}")
        _set_details(row, {"internal_mesh": info})
        if row["converged"]:
            row["load_suitability"]["mesh"] = info.copy()
            add_note([row], note)


def _solve_angle(body, alpha, re, prev, tol, max_iter, kw, rules=None, cache=None):
    """Solve one angle with the numpy backend (see :func:`finish_angle`)."""
    if cache is not None and "input_surface" in cache:
        # A panel between two new stations can miss a contact at an input node.
        contact = ground_contact(cache["input_surface"], alpha, kw)
        if contact is not None:
            return _failed_row(alpha, body, contact), None
    return finish_angle(body, alpha, re, prev, tol, max_iter, kw, rules=rules, cache=cache)


def _trip_failure_reason(setup, res, reason: str) -> str:
    """Show the trip diagnostic before a possibly long solver message."""
    trip = vii._failed_trip_note(setup, res)
    return f'{trip}. The solver reported "{reason}"' if trip else reason


def _failed_trips(xtr):
    """Keep the input x/c [-] without a position from the last iterate."""
    return {name: dict(requested=float(x), achieved=np.nan, side_min=np.nan, last_station=np.nan,
                       raw_fraction=np.nan, status="failed") for name, x in zip(("upper", "lower"), xtr)}


def _side_diagnostics(setup, res, out, side, nodes):
    """Report trip placement and load checks in flow order on the final surface.

    Use the station equations of M. Drela and M. B. Giles (1987). As in
    the transition residual, interpolate theta [m] and edge speed ratio
    [-] separately at onset. Only the turbulent stations use closure C4.
    All output quantities are dimensionless.
    """
    last = res.state.itr[side]
    x = setup.sys.x_over_c[nodes]
    minimum = float(x.min())
    xf = float(setup.xtr[side])
    w = out["transition_fraction"][side]
    jf, wf = vii._forced_interval(setup, side, nodes)
    if xf >= 1.:
        status = "free"
    elif jf is None:
        status = "unused"
    elif last < jf or (last == jf and w < wf):
        status = "earlier_natural"
    else:
        status = "displaced" if xf < minimum else "forced"
    trip = dict(requested=xf, achieved=out["xtr"][side] if np.isfinite(w) else np.nan,
                side_min=minimum, last_station=float(x[-1]), raw_fraction=w, status=status)

    # A positive Cf after reversal indicates recovery. Another reversal
    # can extend to the trailing edge. Do not infer recovery from H alone.
    cf = out["Cf"][nodes]
    reverse = np.flatnonzero(cf < 0.)
    positive = np.flatnonzero(cf > 0.)
    recovered = bool(reverse.size and positive.size and reverse[0] < positive[-1])
    tail = reverse[reverse > positive[-1]] if positive.size else reverse
    start, length = np.nan, 0.
    if tail.size:
        start = float(x[tail[0]])
        s = setup.sys.s
        length = float(abs(s[nodes[-1]] - s[nodes[tail[0]]]) / setup.sys.chord_ref)

    theta = out["theta"][nodes]
    ue = res.ue[nodes]
    rt = ue * theta * setup.re_l
    turbulent = np.arange(len(nodes)) > last
    onset = rt_min = np.nan
    if last + 1 < len(nodes):
        wc = min(max(w, 0.), 1.)
        th = theta[last] + wc * (theta[last + 1] - theta[last])
        u = ue[last] + wc * (ue[last + 1] - ue[last])
        onset = float(u * th * setup.re_l)
        rt_min = float(rt[turbulent].min())
    delta = out["delta_star"][nodes] / setup.sys.chord_ref
    loads = dict(closed_recovery=recovered, open_tail=bool(tail.size), tail_start=start, tail_length_over_c=length,
                 x_over_c=x, delta_star_over_c=delta, max_delta_star_over_c=float(delta.max()),
                 te_delta_star_over_c=float(delta[-1]), Re_theta=rt, turbulent=turbulent,
                 onset_Re_theta=onset, min_turbulent_Re_theta=rt_min)
    return trip, loads


def row_from_result(setup, res, alpha) -> dict:
    """Return the output row of a Newton result.

    The last iterate of a result that did not converge is not a solution:
    its loads (Cl, Cl_circulation, Cl_pressure, Cd, Cd_friction, Cd_pressure, Cm), its
    transition positions and its node and wake distributions are NaN. The
    convergence flag, the reason, the residual and the iteration count
    stay.
    """
    if not res.converged:
        reason = _trip_failure_reason(setup, res, res.reason)
        row = _failed_row(alpha, setup.sys.nodes, reason, wake_x=setup.sys.wake_nodes, xtr=getattr(setup, "xtr", None))
        row.update(iterations=int(res.iterations), residual=float(res.residual))
        _add_trip_notes(setup, row)
        return row
    o = vii.case_outputs(setup, res.state, res.ue)
    trips = {}
    loads = dict(wake_Re_theta=o["wake_ue"] * o["wake_theta"] * setup.re_l, warm_from_deg=np.nan,
                 history={}, mesh={}, station_gap=res._station_gap.copy())
    for side, nodes in enumerate(vii._sides(setup, res.state)):
        name = ("upper", "lower")[side]
        trips[name], loads[name] = _side_diagnostics(setup, res, o, side, nodes)
    row = {
        "alpha": float(alpha),
        "Cl": o["Cl"],
        "Cl_circulation": o["Cl_circulation"],
        "Cd": o["Cd"],
        "Cd_friction": o["Cd_friction"],
        "Cd_pressure": o["Cd_pressure"],
        "Cm": o["Cm"],
        "transition_positions": o["xtr"],
        "trip_diagnostics": trips,
        "load_suitability": loads,
        "separation_flags": o["separated"],
        "Cp": o["Cp"],
        "H": o["H"],
        "theta": o["theta"],
        "Cf": o["Cf"],
        "iterations": int(res.iterations),
        "residual": float(res.residual),
        "converged": bool(res.converged),
        "coordinates": setup.sys.nodes,
        "reason": res.reason,
        "Cl_pressure": o["Cl_pressure"],
        "delta_star": o["delta_star"],
        "ue": o["ue"],
        "wake": {"x": o["wake_x"], "theta": o["wake_theta"], "H": o["wake_H"], "ue": o["wake_ue"]},
        **_transition_resolution(setup, res.state, o["H"], o["ue"]),
        "edge_retry": False,
        "details": {"near_wake": o["near_wake"]},
    }
    for note in (wake_sawtooth_note(row), transition_rule_note(o["transition_fraction"])):
        if note is not None:
            row["reason"] = f"{row['reason']}; {note}" if row["reason"] else note
    _add_trip_notes(setup, row)
    return row


def _add_trip_notes(setup, row):
    """Keep the unused trip warnings in the airfoil tool's result row."""
    warnings_by_side = getattr(setup, "_xtr_warned", {})
    if warnings_by_side and isinstance(setup.xtr, _UnitChordTransition):
        for note in warnings_by_side.values():
            add_note([row], note)


def _failed_row(alpha, body, reason, wake_x=None, xtr=None) -> dict:
    """Return the output row of a failed angle: NaN loads and distributions.

    ``wake_x`` holds the wake line [m] when the case was set up; the wake
    distributions are then NaN arrays, else the wake dict is empty.
    ``xtr`` gives the requested upper and lower trip positions x/c [-] when known.
    """
    nan = float("nan")
    coords = body.coords if hasattr(body, "coords") else body
    n = len(coords)

    def arr(k=n):
        return np.full(k, nan)

    wake = {} if wake_x is None else {"x": wake_x, "theta": arr(len(wake_x)), "H": arr(len(wake_x)),
                                      "ue": arr(len(wake_x))}
    return {
        "alpha": float(alpha), "Cl": nan, "Cl_circulation": nan, "Cd": nan, "Cd_friction": nan,
        "Cd_pressure": nan, "Cm": nan,
        "transition_positions": (nan, nan), "separation_flags": (False, False), "Cp": arr(), "H": arr(),
        "theta": arr(), "Cf": arr(), "iterations": 0, "residual": nan, "converged": False,
        "coordinates": coords, "reason": reason, "Cl_pressure": nan, "delta_star": arr(), "ue": arr(), "wake": wake,
        "newton_iterations": 0, "linear_solves": 0, "newton_solves": 0,
        "transition_H_drop": (nan, nan), "transition_ue_change": (nan, nan), "edge_retry": False,
        "trip_diagnostics": _failed_trips((nan, nan) if xtr is None else xtr), "load_suitability": {},
    }


def solve_viscous_flapped(
    shape,
    alpha_deg,
    Re: float,
    *,
    x_hinge: float,
    deflection_deg: float,
    y_hinge: float | None = None,
    step_deg: float = 2.5,
    mach: float = 0.0,
    **options,
) -> ViscousResult:
    """Solve 2D viscous flow of a flapped airfoil by deflection continuation.

    The solver steps the flap deflection from 0 deg to ``deflection_deg``
    in steps of at most ``step_deg`` [deg]. Each step starts from the
    converged state of the previous deflection (warm start). Every step
    solves the section of :meth:`ventorum.airfoil.AirfoilShape.with_flap`,
    also the step at 0 deg and a zero ``deflection_deg``: with the hinge
    treatments "repanel" and "merge" that section has the hinge node of
    each surface, so the geometry is continuous in the deflection. With
    "none" the section at 0 deg is the input section. A step that
    fails is halved (down to 0.25 deg). When that also fails, the solver
    returns a result with ``converged=False`` and the reached deflection
    in its details (loads set to NaN).

    Parameters
    ----------
    shape : AirfoilShape or array_like
        Airfoil section coordinates [m or chord units] in Selig order, or
        an :class:`ventorum.airfoil.AirfoilShape`.
    alpha_deg : float or array_like
        Angle of attack [deg].
    Re : float
        Reynolds number of the reference chord [-]. Values below 1e5 give a warning.
    x_hinge : float
        Hinge chord station [chord units], in (0.05, 0.98).
    deflection_deg : float
        Final flap deflection [deg], positive when the trailing edge moves
        down.
    y_hinge : float or None
        Hinge height as a fraction [-] of local thickness at ``x_hinge``,
        from lower (0) to upper (1) surface. Default None selects 0.5
        (mid-thickness).
    step_deg : float
        Largest deflection step of the continuation [deg], positive.
        Default 2.5.
    mach : float
        Free-stream Mach number [-]; only 0 is supported.
    **options
        Options passed to :func:`solve_viscous` (such as ``tol``,
        ``max_iter``, ``ncrit``, ``xtr``, ``height``, ``chord_ref``,
        ``moment_ref``, ``base_drag``, ``check_two_solutions``, etc.).
        ``work_budget`` (int, default :data:`WORK_BUDGET`) sets the
        iteration budget per continuation step [-]. The whole continuation
        has a total cap of 20 times the per-step budget.
        ``check_two_solutions=False`` skips the two-solution check at each
        continuation step (see :func:`solve_viscous`).

    Returns
    -------
    ViscousResult
        Loads, distributions, convergence status and work counters at the
        final deflection.
    """
    _ktn.reset_tenuon_run()
    cp.check_wake_inputs(options.get("n_wake", 30), options.get("wake_length", 1.0))
    cp.check_flow_inputs(alpha_deg, options.get("height"))
    if not np.isfinite(mach) or abs(mach) > 1e-12:
        raise ValueError(f"Only mach=0.0 is supported in solve_viscous_flapped, got mach={mach}.")
    if not np.isfinite(Re) or Re <= 0.0:
        raise ValueError(f"Reynolds number must be positive, got {Re}.")
    ncrit = options.pop("ncrit", 9.0)
    xtr = options.pop("xtr", (1.0, 1.0))
    max_iter = options.pop("max_iter", 50)
    tol = options.pop("tol", 1e-6)
    _check_viscous_inputs(ncrit=ncrit, xtr=xtr, tol=tol, max_iter=max_iter, step_deg=step_deg)

    hinge_treatment = options.pop("hinge_treatment", "repanel")
    n_arc = options.pop("n_arc", None)
    n_panels = options.pop("n_panels", None)

    if isinstance(shape, AirfoilShape):
        base_shape = shape
    else:
        arr = np.asarray(shape, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"shape must be an (N, 2) array or AirfoilShape, got shape {arr.shape}.")
        base_shape = AirfoilShape(coords=arr)

    chord_ref_opt = options.pop("chord_ref", None)
    moment_ref_opt = options.pop("moment_ref", None)
    _, chord_ref, moment_ref, pivot = resolve_body(base_shape, chord_ref_opt, moment_ref_opt)

    height = options.pop("height", None)
    wake_length = options.pop("wake_length", 1.0)
    n_wake = options.pop("n_wake", 30)
    height_reference = options.pop("height_reference", "pivot")
    backend = options.pop("backend", "numpy")
    stall_window = options.pop("stall_window", vii.STALL_WINDOW)
    stall_factor = options.pop("stall_factor", vii.STALL_FACTOR)
    divergence_factor = options.pop("divergence_factor", vii.DIVERGENCE_FACTOR)
    work_budget = options.pop("work_budget", WORK_BUDGET)
    lm_trials = options.pop("lm_trials", vii.LM_RETRY_TRIALS)
    base_drag = options.pop("base_drag", False)
    check_base_drag(base_drag)
    check_two_solutions = options.pop("check_two_solutions", True)
    if not isinstance(check_two_solutions, (bool, np.bool_)):
        raise TypeError(f"check_two_solutions must be True or False, got {check_two_solutions!r}.")
    detect_cache = {"detect_two_solutions": bool(check_two_solutions)}

    if backend != "numpy":
        raise ValueError(f"backend '{backend}' is not supported by solve_viscous_flapped; use 'numpy'.")
    if options:
        raise TypeError(f"solve_viscous_flapped got unexpected keyword argument(s): {list(options.keys())}")

    rules = StopRules(stall_window=stall_window, stall_factor=stall_factor, divergence_factor=divergence_factor,
                      work_budget=work_budget, lm_trials=lm_trials)
    wake_note = warn_long_wake(_wake_in_chords(base_shape, chord_ref, wake_length), "solve_viscous_flapped")
    # Work cap of the whole deflection path: 20 angle budgets. A code
    # setting, not from a source; no measurement in the code or its tests
    # supports the factor 20.
    total_cap = 20 * work_budget if work_budget > 0 else 0

    yh = 0.5 if y_hinge is None else float(y_hinge)
    # Deflected shapes of this call, by the exact deflection value. The continuation of each
    # angle steps through the same deflections; the shape of a deflection does not change.
    shapes: dict = {}

    def _deflect(d: float) -> AirfoilShape:
        # Also at a zero deflection: "repanel" and "merge" then add the hinge
        # node of each surface, so the geometry is continuous in the deflection.
        key = float(d).hex()
        if key not in shapes:
            shapes[key] = base_shape.with_flap(
                x_hinge=x_hinge,
                deflection=d,
                y_hinge=yh,
                hinge_treatment=hinge_treatment,
                n_arc=n_arc,
                n_panels=n_panels,
            )
        return shapes[key]

    target_shape = _deflect(float(deflection_deg))
    kw = dict(ncrit=ncrit, xtr=xtr, height=height, height_reference=height_reference,
              wake_length=wake_length, n_wake=n_wake, chord_ref=chord_ref, moment_ref=moment_ref, pivot=pivot,
              reference=getattr(target_shape, "reference", None), base_drag=bool(base_drag))

    def _continue_deflection(alpha: float) -> tuple[dict, tuple | None]:
        total_iterations = 0
        budget_iterations = 0
        total_linear_solves = 0
        total_solves = 0
        step_history: list[tuple[float, bool, int]] = []

        step0_budget = work_budget if work_budget > 0 else 0
        if total_cap > 0 and step0_budget > 0:
            step0_budget = min(step0_budget, total_cap)
        step0_rules = StopRules(
            stall_window=rules.stall_window,
            stall_factor=rules.stall_factor,
            divergence_factor=rules.divergence_factor,
            work_budget=step0_budget,
            lm_trials=rules.lm_trials,
        )
        # The row at 0 deg deflection only starts the path of another deflection. Check it only when
        # it is the result.
        start_cache = dict(detect_cache) if zero_shape is target_shape else {"detect_two_solutions": False}
        try:
            row0, state0 = finish_angle(zero_shape, alpha, Re, None, tol, max_iter, kw, rules=step0_rules,
                                       cache=start_cache)
        except (_BudgetUsedUp, *vii.linalg_errors(np), cp.WakeGroundError, ValueError) as exc:
            if isinstance(exc, _BudgetUsedUp):
                reason = "work budget used up at 0 deg (reached 0 deg)"
            else:
                reason = f"continuation failed at deflection 0 deg (reached 0 deg): {exc}"
            row = _failed_row(alpha, zero_shape.coords, reason)
            _set_details(row, {
                "reached_deflection": 0.0,
                "step_history": [(0.0, False, 0)],
            })
            return row, None

        iters0 = int(row0["newton_iterations"])
        total_iterations += iters0
        # Reuse saves work but must not extend the total deflection budget.
        budget_iterations += iters0 + row0.get("_reused_iterations", 0)
        total_linear_solves += int(row0["linear_solves"])
        total_solves += int(row0["newton_solves"])
        step_history.append((0.0, bool(row0["converged"]), iters0))

        if not row0["converged"]:
            reason_0 = row0["reason"]
            if "work budget" in reason_0 or row0.get("reason") == "budget":
                row0["reason"] = f"work budget used up at 0 deg (reached 0 deg): {reason_0}"
            else:
                row0["reason"] = f"continuation did not converge at deflection 0 deg (reached 0 deg): {reason_0}"
            _set_details(row0, {
                "reached_deflection": 0.0,
                "step_history": step_history,
            })
            return row0, None

        target_d = float(deflection_deg)
        if abs(target_d) < 1e-12:
            _set_details(row0, {
                "reached_deflection": 0.0,
                "step_history": step_history,
            })
            return row0, state0
        step_max = float(step_deg)
        # Smallest deflection step [deg] of the halving. A code setting, not
        # from a source; no measurement in the code or its tests supports it.
        min_step = 0.25
        sgn = 1.0 if target_d > 0.0 else -1.0

        current_d = 0.0
        prev = state0
        current_step = step_max
        last_setup = prev[0]
        last_res = None

        while abs(target_d - current_d) > 1e-9:
            step_to_try = min(current_step, abs(target_d - current_d))
            next_d = current_d + sgn * step_to_try

            if total_cap > 0 and budget_iterations >= total_cap:
                reason = f"work budget used up at {current_d:g} deg (reached {current_d:g} deg)"
                nodes = last_setup.sys.nodes if last_setup is not None and hasattr(last_setup, "sys") else base_shape.coords
                wake_nodes = last_setup.sys.wake_nodes if last_setup is not None and hasattr(last_setup, "sys") else None
                row = _failed_row(alpha, nodes, reason, wake_x=wake_nodes)
                row["newton_iterations"] = total_iterations
                row["linear_solves"] = total_linear_solves
                row["newton_solves"] = total_solves
                _set_details(row, {
                    "reached_deflection": float(current_d),
                    "step_history": step_history,
                })
                return row, None

            step_budget = work_budget if work_budget > 0 else 0
            if total_cap > 0 and step_budget > 0:
                step_budget = min(step_budget, total_cap - budget_iterations)

            step_rules = StopRules(
                stall_window=rules.stall_window,
                stall_factor=rules.stall_factor,
                divergence_factor=rules.divergence_factor,
                work_budget=step_budget,
                lm_trials=rules.lm_trials,
            )
            step_ctl = _AngleWork(alpha, step_rules)

            setup = None
            try:
                shape_next = _deflect(next_d)
                setup = prepare_case(shape_next, alpha, Re, **kw)
                if prev is not None and setup.n_st == prev[0].n_st and len(setup.sys.nodes) == len(prev[0].sys.nodes):
                    start = warm_state(setup, prev[0], prev[1])
                    res = _solve_one(setup, start, tol, max_iter, 1.0, bk=_NUMPY, ctl=step_ctl)
                else:
                    res = _cold_solve(setup, tol, max_iter, bk=_NUMPY, ctl=step_ctl)
            except _BudgetUsedUp:
                res = vii.NewtonResult(
                    None, None, False, step_ctl.iterations, float("nan"),
                    f"work budget used up at {next_d:g} deg", step_ctl.linear_solves, "budget"
                )
            except (*vii.linalg_errors(np), cp.WakeGroundError, ValueError) as exc:
                res = vii.NewtonResult(
                    None, None, False, step_ctl.iterations, float("nan"),
                    f"exception during solve ({exc})", step_ctl.linear_solves, "error"
                )

            # A cold start can make several Newton attempts, including retries.
            step_iters = step_ctl.iterations + step_ctl.path_iterations
            total_iterations += step_iters
            # Keep the existing stop decisions. This change only corrects the counters.
            budget_iterations += int(res.iterations) if res is not None else step_ctl.iterations
            total_linear_solves += step_ctl.linear_solves
            total_solves += step_ctl.solves
            step_history.append((float(next_d), bool(res.converged) if res is not None else False, step_iters))

            if res is not None and res.converged:
                current_d = next_d
                prev = (setup, res.state)
                last_setup = setup
                last_res = res
                current_step = step_max
            else:
                half = step_to_try * 0.5
                if half >= min_step - 1e-9:
                    current_step = half
                elif step_to_try > min_step + 1e-9:
                    current_step = min_step
                else:
                    res_reason = res.reason if res is not None else "step failed"
                    if res is not None and (res.status == "budget" or "work budget" in res_reason):
                        reason = (
                            f"continuation did not converge at deflection {next_d:g} deg "
                            f"(reached {current_d:g} deg): work budget used up at {next_d:g} deg"
                        )
                    else:
                        reason = (
                            f"continuation did not converge at deflection {next_d:g} deg "
                            f"(reached {current_d:g} deg): {res_reason}"
                        )
                    wake_nodes = setup.sys.wake_nodes if setup is not None and hasattr(setup, "sys") else None
                    if setup is not None and res is not None:
                        reason = _trip_failure_reason(setup, res, reason)
                    nodes = setup.sys.nodes if setup is not None and hasattr(setup, "sys") else base_shape.coords
                    row = _failed_row(alpha, nodes, reason, wake_x=wake_nodes)
                    row["newton_iterations"] = total_iterations
                    row["linear_solves"] = total_linear_solves
                    row["newton_solves"] = total_solves
                    row["residual"] = float(res.residual) if res is not None else float("nan")
                    _set_details(row, {
                        "reached_deflection": float(current_d),
                        "step_history": step_history,
                    })
                    return row, None

        row = row_from_result(last_setup, last_res, alpha)
        row["newton_iterations"] = total_iterations
        row["linear_solves"] = total_linear_solves
        row["newton_solves"] = total_solves
        row["iterations"] = int(last_res.iterations)
        row["residual"] = float(last_res.residual)
        row["converged"] = True
        _set_details(row, {
            "reached_deflection": float(current_d),
            "step_history": step_history,
        })
        # The final row of the deflection continuation is a converged row of
        # the target shape; it needs the same two-solution check as a row of
        # finish_angle.
        _two_solution_check(last_setup, row, None, target_shape.coords, Re, tol, max_iter, kw, _NUMPY,
                            rules, dict(detect_cache),
                            start_route=f"flap deflection continuation from 0 to {float(deflection_deg):g} deg")
        return row, (last_setup, last_res.state)

    is_scalar = np.ndim(alpha_deg) == 0
    alphas = np.atleast_1d(np.asarray(alpha_deg, dtype=np.float64))
    order_up, order_dn = sweep_order(alphas)
    out: dict[float, dict] = {}
    states: dict = {}

    lu = _panel2d_lu() if Re > vii._FULL_LU_RE else contextlib.nullcontext()
    with lu, blas_single_thread():
        first_state = None
        prev = None
        zero_shape = target_shape if abs(float(deflection_deg)) < 1e-12 else _deflect(0.0)
        for a in order_up:
            if prev is not None:
                row, state = finish_angle(target_shape, a, Re, prev, tol, max_iter, kw, rules=rules,
                                          cache=dict(detect_cache))
                if not row["converged"]:
                    failed_work = {key: row[key] for key in ("newton_iterations", "linear_solves", "newton_solves")}
                    row, state = _continue_deflection(a)
                    for key, value in failed_work.items():
                        row[key] += value
                else:
                    _set_details(row, {
                        "reached_deflection": float(deflection_deg),
                        "step_history": [(float(deflection_deg), True, int(row["iterations"]))],
                    })
            else:
                row, state = _continue_deflection(a)
            out[a] = row
            if row["converged"]:
                prev = states[a] = state
                if first_state is None:
                    first_state = state

        prev = first_state
        for a in order_dn:
            if prev is not None:
                row, state = finish_angle(target_shape, a, Re, prev, tol, max_iter, kw, rules=rules,
                                          cache=dict(detect_cache))
                if not row["converged"]:
                    failed_work = {key: row[key] for key in ("newton_iterations", "linear_solves", "newton_solves")}
                    row, state = _continue_deflection(a)
                    for key, value in failed_work.items():
                        row[key] += value
                else:
                    _set_details(row, {
                        "reached_deflection": float(deflection_deg),
                        "step_history": [(float(deflection_deg), True, int(row["iterations"]))],
                    })
            else:
                row, state = _continue_deflection(a)
            out[a] = row
            if row["converged"]:
                prev = states[a] = state
        restart_false_branches(out, states, target_shape, Re, tol, max_iter, kw, rules=rules,
                               cache=dict(detect_cache))

    rows = [out[float(a)] for a in alphas]
    add_note(rows, wake_note)
    _warn_low_re(rows, Re, "solve_viscous_flapped")
    bad = [r for r in rows if not r["converged"]]
    for r in bad:
        warnings.warn(f"solve_viscous_flapped: alpha = {r['alpha']:g} deg did not converge: {r['reason']}",
                      UserWarning, stacklevel=2)
    warn_wake_sawtooth(rows, "solve_viscous_flapped")
    warn_transition_rule(rows, "solve_viscous_flapped")
    warn_two_solutions(rows, "solve_viscous_flapped")
    if not check_two_solutions:
        _unchecked_two_solution_note(rows, target_shape.coords)
    elif not two_solution_check_allowed(tol):
        _unchecked_two_solution_note(rows, target_shape.coords, TWO_SOLUTION_TOLERANCE_NOTE)
    _warn_transition_resolution(rows, "solve_viscous_flapped")
    if _ktn.consume_tenuon_run():
        def _details(row):
            return {**row.get("details", {}), "dispatch": {"backend": "tenuon"}}
        details_scalar = _details(rows[0])
        details_list = [_details(r) for r in rows]
    else:
        details_scalar = rows[0].get("details", {})
        details_list = [r.get("details", {}) for r in rows]
    if is_scalar:
        r = rows[0]
        return ViscousResult(**{k: r[k] for k in _FIELDS}, details=details_scalar)
    return ViscousResult(
        alpha=alphas,
        Cl=np.array([r["Cl"] for r in rows]),
        Cl_circulation=np.array([r["Cl_circulation"] for r in rows]),
        Cd=np.array([r["Cd"] for r in rows]),
        Cd_friction=np.array([r["Cd_friction"] for r in rows]),
        Cd_pressure=np.array([r["Cd_pressure"] for r in rows]),
        Cm=np.array([r["Cm"] for r in rows]),
        transition_positions=[r["transition_positions"] for r in rows],
        separation_flags=[r["separation_flags"] for r in rows],
        Cp=[r["Cp"] for r in rows],
        H=[r["H"] for r in rows],
        theta=[r["theta"] for r in rows],
        Cf=[r["Cf"] for r in rows],
        iterations=np.array([r["iterations"] for r in rows], dtype=int),
        residual=np.array([r["residual"] for r in rows]),
        converged=np.array([r["converged"] for r in rows], dtype=bool),
        coordinates=[r["coordinates"] for r in rows],
        reason=[r["reason"] for r in rows],
        Cl_pressure=np.array([r["Cl_pressure"] for r in rows]),
        delta_star=[r["delta_star"] for r in rows],
        ue=[r["ue"] for r in rows],
        wake=[r["wake"] for r in rows],
        newton_iterations=np.array([r["newton_iterations"] for r in rows], dtype=int),
        linear_solves=np.array([r["linear_solves"] for r in rows], dtype=int),
        newton_solves=np.array([r["newton_solves"] for r in rows], dtype=int),
        transition_H_drop=[r["transition_H_drop"] for r in rows],
        transition_ue_change=[r["transition_ue_change"] for r in rows],
        edge_retry=np.array([r["edge_retry"] for r in rows], dtype=bool),
        trip_diagnostics=[r["trip_diagnostics"] for r in rows],
        load_suitability=[r["load_suitability"] for r in rows],
        details=details_list,
    )
