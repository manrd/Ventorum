# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Batched Ventorum-2D viscous solves on the CPU or on a CUDA GPU (torch).

The batch solver runs the same algorithm as the sequential solver
:func:`ventorum.panel2d.viscous.solve_viscous`, with the same residual and
Jacobian code (:mod:`ventorum.panel2d.vii` and
:mod:`ventorum.ibl2d.equations`):

* Cases with the same geometry, Reynolds number, height and transition
  settings form a sequence; its angles are solved in the order of the
  sequential solver (the angles >= 0 upwards, then the angles < 0 downwards,
  each from the converged state of the previous angle).
* On the compiled CPU float64 path, a machine profile can instead run
  independent sequences in parallel. A worker follows the sequential
  solver through both legs and all restart attempts. The full tuner
  measures workers and threads per worker together.
* On the other paths, pass p takes the p-th angle of every sequence. Within a pass, the cases
  with the same node, wake and source counts are solved together in one batched
  Newton iteration whose edge velocities, mass-defect influence matrices
  and linear solves (``torch.linalg.solve`` on the batch) run on the chosen
  device. The residuals and Jacobians of the equations are computed on the
  host by the compiled kernels of :mod:`ventorum.panel2d.viscous_numba`
  (float64); on a device only their nonzero entries are copied. On the CPU
  in float64 the batch runs on numpy arrays (the arithmetic of the
  sequential solver). Converged cases leave the active set.
* A case whose first attempt fails continues with the fallback steps of
  the sequential solver (halved angle steps, then a cold start), one case
  at a time on the same device. The early stops and the work budget of
  the sequential solver apply (fields of :class:`ViscousCase`), and the
  work counters include the batched first attempt. The first angle of each sequence has no
  converged neighbour; it follows the cold path of the sequential solver
  (continuation from the zero-lift angle), one case at a time.

Host work per case: the inviscid setup of each angle (panel matrices and
their factorization, numpy float64), the first estimate of a cold start
(direct march, numpy float64), the bookkeeping of the structure
(stagnation point and transition intervals, from vectors copied from the
device) and the rare Levenberg-Marquardt fallback steps.

Precision: float64 gives the results of the sequential solver. float32 is
allowed on the device; the residual of the equations then stops near the
float32 round-off level, and the tolerance gets a floor at that level (see
:data:`ventorum.panel2d.vii.FLOAT32_TOL_FLOOR`): a case that does not reach
the tolerance is reported with ``converged=False`` and its reached residual
(there is no switch to float64).
"""

from __future__ import annotations

import contextlib
import copy
import warnings
from dataclasses import dataclass, replace

import numpy as np
import torch

from ventorum.airfoil.geometry import AirfoilShape
from ventorum.core.errors import InputError
from ventorum.panel2d import coupling as cp
from ventorum.panel2d import kernels_tenuon as _ktn
from ventorum.panel2d import vii
from ventorum.panel2d import viscous as vs
from ventorum.utils import parallel as par
from ventorum.utils.parallel import blas_single_thread

__all__ = ["ViscousCase", "ViscousBatchResult", "solve_viscous_batch"]


@dataclass
class ViscousCase:
    """One case of the batched viscous solver.

    Attributes
    ----------
    coordinates : np.ndarray or AirfoilShape
        Airfoil coordinates in Selig order, shape (N, 2) [m or chord
        units], or a shape (its reference geometry gives the default
        reference chord, moment reference point and pivot, see
        :func:`ventorum.panel2d.viscous.solve_viscous`).
    alpha : float
        Angle of attack [deg].
    Re : float
        Reynolds number of the chord [-]. Values below 1e5 give a warning.
    mach : float
        Mach number [-]; only 0 is supported.
    ncrit : float
        Critical amplification exponent [-].
    xtr : tuple of float
        Forced transition x/c on the upper and lower side [-] (1.0: free),
        on the chord line of the reference geometry (the same measure as
        ``xtr`` of :func:`ventorum.panel2d.viscous.solve_viscous`).
    height : float or None
        Height above the ground [m], or None for free air.
    max_iter : int
        Largest number of iterations per Newton solve [-].
    tol : float
        Positive limit on the largest absolute residual and the absolute
        changes in Cl, Cd, Cm and both transition positions x/c [-].
        The upper limit is :data:`ventorum.panel2d.viscous.MAX_TOL` (1e-3).
        In float32 the stop tests use at least
        :data:`ventorum.panel2d.vii.FLOAT32_TOL_FLOOR` (the measured
        round-off floor of the float32 residual), and the result reason
        says when the floor applies.
    wake_length : float
        Wake length over the reference chord [-]. The warning limit
        uses the section chord.
    n_wake : int
        Number of wake panels.
    stall_window : int
        Stagnation stop of each Newton solve [-] (0: off); see
        :func:`ventorum.panel2d.viscous.solve_viscous`.
    stall_factor : float
        Factor of the stagnation stop [-], in (0, 1).
    divergence_factor : float
        Divergence stop of each Newton solve [-] (0: off).
    work_budget : int
        Largest sum of Newton iterations over all attempts of one angle
        [-] (0: no budget).
    lm_trials : int
        Largest number of damping values (one linear solve each) of a
        Levenberg-Marquardt fallback step after a fallback step of the same
        Newton solve found no decrease [-], at least 1.
    chord_ref : float or None
        Reference chord [m] (None: the reference chord of the section);
        see :func:`ventorum.panel2d.viscous.solve_viscous`.
    moment_ref : tuple of float or None
        Moment reference point (x, y) [m] (None: the quarter-chord point
        on the chord line of the reference geometry); see
        :func:`ventorum.panel2d.viscous.solve_viscous`.
    height_reference : {"pivot", "trailing_edge"}
        Reference point of ``height`` (default "pivot"); see
        :func:`ventorum.panel2d.viscous.solve_viscous`.
    check_input : bool
        True (default) corrects an isolated coordinate error near the
        leading edge and permits a local sharp-edge bisection in free
        air after an energy equation stall. False solves the section as
        given. See :func:`ventorum.panel2d.viscous.solve_viscous`.
    base_drag : bool
        True adds the base drag of a blunt trailing edge to ``Cd`` and
        ``Cd_pressure``; False (default) reports the uncorrected values.
        See :func:`ventorum.panel2d.viscous.solve_viscous`.
    check_two_solutions : bool
        True (default) runs the two-solution check at each converged angle
        of a closed sharp trailing edge. False skips it and the reason of
        each converged angle of such an edge ends with "not checked for a
        second converged solution". See
        :func:`ventorum.panel2d.viscous.solve_viscous`. In float32 the
        comparison limit is larger than in float64 (see
        :func:`ventorum.panel2d.viscous.two_solution_tolerance`).
    """

    coordinates: np.ndarray
    alpha: float
    Re: float
    mach: float = 0.0
    ncrit: float = 9.0
    xtr: tuple = (1.0, 1.0)
    height: float | None = None
    max_iter: int = 50
    tol: float = 1e-6
    wake_length: float = 1.0
    n_wake: int = 30
    stall_window: int = vii.STALL_WINDOW
    stall_factor: float = vii.STALL_FACTOR
    divergence_factor: float = vii.DIVERGENCE_FACTOR
    work_budget: int = vs.WORK_BUDGET
    lm_trials: int = vii.LM_RETRY_TRIALS
    chord_ref: float | None = None
    moment_ref: tuple | None = None
    height_reference: str = "pivot"
    check_input: bool = True
    base_drag: bool = False
    check_two_solutions: bool = True


class ViscousBatchResult(list):
    """List of :class:`ventorum.panel2d.viscous.ViscousResult`, one per case.

    The properties return arrays over the cases, in input order.
    """

    def _arr(self, name, dtype=float):
        return np.array([getattr(r, name) for r in self], dtype=dtype)

    @property
    def alpha(self) -> np.ndarray:
        """Return the angles of attack [deg]."""
        return self._arr("alpha")

    @property
    def Cl(self) -> np.ndarray:
        """Return the surface pressure lift coefficients [-]."""
        return self._arr("Cl")

    @property
    def Cd(self) -> np.ndarray:
        """Return the Squire-Young drag coefficients (plus base drag when the case asks for it) [-]."""
        return self._arr("Cd")

    @property
    def Cd_friction(self) -> np.ndarray:
        """Return the friction drag coefficients [-]."""
        return self._arr("Cd_friction")

    @property
    def Cd_pressure(self) -> np.ndarray:
        """Return the wall pressure drag coefficients (plus base drag when the case asks for it) [-]."""
        return self._arr("Cd_pressure")

    @property
    def Cm(self) -> np.ndarray:
        """Return the pitching moment coefficients [-]."""
        return self._arr("Cm")

    @property
    def converged(self) -> np.ndarray:
        """Return the convergence flags."""
        return self._arr("converged", bool)

    @property
    def residual(self) -> np.ndarray:
        """Return the final residuals [-]."""
        return self._arr("residual")

    @property
    def iterations(self) -> np.ndarray:
        """Return the Newton iteration counts."""
        return self._arr("iterations", int)

    @property
    def newton_iterations(self) -> np.ndarray:
        """Return the work per case: Newton iterations of all attempts."""
        return self._arr("newton_iterations", int)

    @property
    def linear_solves(self) -> np.ndarray:
        """Return the work per case: solves of the Newton or Levenberg-Marquardt linear system."""
        return self._arr("linear_solves", int)

    @property
    def edge_retry(self) -> np.ndarray:
        """Return True for each case whose result comes from the sharp-edge retry."""
        return self._arr("edge_retry", bool)

    @property
    def transition_positions(self) -> list:
        """Return the transition x/c pairs [-]."""
        return [r.transition_positions for r in self]

    @property
    def transition_H_drop(self) -> list:
        """Return the largest H drop per station at and after transition, upper and lower side [-]."""
        return [r.transition_H_drop for r in self]

    @property
    def transition_ue_change(self) -> list:
        """Return the largest ue/Vinf change per station at and after transition, upper and lower side [-]."""
        return [r.transition_ue_change for r in self]

    @property
    def separation_flags(self) -> list:
        """Return the separation flag pairs.

        Check ``converged`` for each case first. The flags of a failed
        case have no meaning. See ``reason`` for the cause.
        """
        return [r.separation_flags for r in self]

    @property
    def reason(self) -> list:
        """Return the convergence status texts."""
        return [r.reason for r in self]


def _case(c) -> ViscousCase:
    """Return a ViscousCase from a ViscousCase, a dict or an object with the same fields."""
    if isinstance(c, ViscousCase):
        out = c
    elif isinstance(c, dict):
        out = ViscousCase(**c)
    else:
        out = ViscousCase(**{k: getattr(c, k) for k in ViscousCase.__dataclass_fields__ if hasattr(c, k)})
    vs._check_viscous_inputs(ncrit=out.ncrit, xtr=out.xtr, tol=out.tol, max_iter=out.max_iter)
    cp.check_wake_inputs(out.n_wake, out.wake_length)
    cp.check_flow_inputs(out.alpha, out.height)
    if not np.isfinite(out.mach) or abs(out.mach) > 1e-12:
        raise ValueError(f"Only mach=0.0 is supported, got mach={out.mach}.")
    if not np.isfinite(out.Re) or out.Re <= 0.0:
        raise ValueError(f"Reynolds number must be positive, got {out.Re}.")
    if out.height_reference not in ("pivot", "trailing_edge"):
        raise ValueError(f"height_reference must be 'pivot' or 'trailing_edge', got {out.height_reference!r}.")
    if not isinstance(out.check_input, (bool, np.bool_)):
        raise TypeError(f"check_input must be True or False, got {out.check_input!r}.")
    if not isinstance(out.check_two_solutions, (bool, np.bool_)):
        raise TypeError(f"check_two_solutions must be True or False, got {out.check_two_solutions!r}.")
    vs.check_base_drag(out.base_drag)
    _reference(out)
    _rules(out)
    return out


def _reference(c: ViscousCase):
    """Return the coordinates [m], reference chord [m], moment reference point [m] and default pivot [m] of a case."""
    body = c.coordinates if isinstance(c.coordinates, AirfoilShape) else np.asarray(c.coordinates, dtype=np.float64)
    return vs.resolve_body(body, c.chord_ref, c.moment_ref)


def _stored_reference(c: ViscousCase):
    """Return the stored reference geometry of an AirfoilShape case (it sets the x/c of transition), or None."""
    return c.coordinates.reference if isinstance(c.coordinates, AirfoilShape) else None


def _reference_key(c: ViscousCase):
    """Return the stored reference geometry of a case as a hashable tuple, or None."""
    ref = _stored_reference(c)
    if ref is None:
        return None
    return (*map(float, ref.leading_edge), *map(float, ref.trailing_edge), float(ref.chord_ref))


def _rules(c: ViscousCase) -> vs.StopRules:
    """Return the stop rules of a case (ValueError for values out of range)."""
    return vs.StopRules(stall_window=c.stall_window, stall_factor=c.stall_factor,
                        divergence_factor=c.divergence_factor, work_budget=c.work_budget, lm_trials=c.lm_trials)


def _resolve(device, dtype):
    """Return the torch device and dtype (CUDA when available, else the CPU; float64 by default)."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if dtype is None:
        return device, torch.float64
    for names, scalar, precision in ((("float32", "float"), np.float32, torch.float32),
                                     (("float64", "double"), np.float64, torch.float64)):
        if (dtype is precision or dtype is scalar or (isinstance(dtype, str) and dtype in names)
                or (isinstance(dtype, np.dtype) and dtype.type is scalar)):
            return device, precision
    raise InputError(f"dtype must be float32 or float64, got {dtype!r}.")


def _seq_key(c: ViscousCase, reference=None):
    """Return the key of the sequence of a case (with the resolved reference chord, moment point and pivot).

    ``reference`` is the resolved ``(body, chord, moment, pivot)`` of the case
    when the caller already has it (the same values for every angle of a
    sequence).
    """
    body, chord, moment, pivot = _reference(c) if reference is None else reference
    coords = np.ascontiguousarray(body)
    xtr = (float(c.xtr[0]), float(c.xtr[1]))
    return (coords.tobytes(), coords.shape, float(c.Re), c.height, float(c.ncrit), xtr, float(c.wake_length),
            int(c.n_wake), int(c.max_iter), float(c.tol), int(c.stall_window), float(c.stall_factor),
            float(c.divergence_factor), int(c.work_budget), int(c.lm_trials), chord, moment, pivot,
            c.height_reference, _reference_key(c), bool(c.check_input), bool(c.base_drag),
            bool(c.check_two_solutions))


def _resolve_key(c: ViscousCase):
    """Return the cache key of the resolved reference values of a case.

    The reference resolution checks the points again, and it gives the same
    values for every angle of a sequence with the same coordinates and the
    same reference settings.
    """
    return (id(c.coordinates), c.chord_ref, repr(c.moment_ref))


def solve_viscous_batch(cases, *, backend: str = "torch", device=None, dtype=None,
                        check_two_solutions: bool | None = None) -> ViscousBatchResult:
    """Solve many viscous cases with batched Newton iterations (CPU or CUDA).

    Parameters
    ----------
    cases : list of ViscousCase or dict
        The cases (geometry, angle, Reynolds number, height, transition and
        solver settings).
    backend : {"torch"}
        Array backend.
    device : str or torch.device, optional
        "cpu", "cuda" or "cuda:k". Default: CUDA when available, else the
        CPU.
    dtype : torch.dtype, numpy dtype or str, optional
        float64 (default) or float32.
    check_two_solutions : bool or None, optional
        None (default) keeps the value of each case (``ViscousCase``
        field). True or False sets the two-solution check of every case:
        with False, a closed sharp edge gets no check and the reason of
        each converged angle says that it was not checked. See
        :func:`ventorum.panel2d.viscous.solve_viscous`.

    Returns
    -------
    ViscousBatchResult
        One :class:`ventorum.panel2d.viscous.ViscousResult` per case, in
        input order. Each result holds its own arrays, also when two cases
        are the same. As in :func:`ventorum.panel2d.viscous.solve_viscous`,
        an angle that did not converge gives a UserWarning with its reason
        (one per angle of a sequence). The same input check applies once
        per sequence. A warning and each result reason report any smoothing.
        A sequence with large changes in H or edge speed at transition
        gives one TransitionResolutionWarning that lists its affected
        angles. The fields ``transition_H_drop`` and
        ``transition_ue_change`` of each result give the values.
    """
    _ktn.reset_tenuon_run()
    if backend != "torch":
        raise ValueError(f"backend '{backend}' is not supported; solve_viscous_batch runs on 'torch'.")
    if check_two_solutions is not None and not isinstance(check_two_solutions, (bool, np.bool_)):
        raise TypeError(f"check_two_solutions must be None, True or False, got {check_two_solutions!r}.")
    dev, dt = _resolve(device, dtype)
    parsed = [_case(c) for c in cases]
    if not parsed:
        return ViscousBatchResult([])
    if check_two_solutions is not None:
        parsed = [replace(c, check_two_solutions=bool(check_two_solutions)) for c in parsed]
    bk = {"xp": torch, "device": dev, "dtype": dt}
    if dev.type == "cpu" and dt == torch.float64 and vii._FAST:
        # On the CPU in float64 the batch runs on numpy arrays: the same code and the same arithmetic
        # (compiled equations, LU solves of torch), without the overhead of small torch operations.
        bk = {"xp": np, "device": None, "dtype": None}
    seqs: dict = {}
    refs: dict = {}
    for i, c in enumerate(parsed):
        # Resolve the reference values (a geometry check of the points) once
        # per coordinate object and reference settings, not once per angle.
        key = _resolve_key(c)
        if key not in refs:
            refs[key] = _reference(c)
        seqs.setdefault(_seq_key(c, refs[key]), []).append(i)
    plans = []
    for idx in seqs.values():
        c0 = parsed[idx[0]]
        up, dn = vs.sweep_order([parsed[i].alpha for i in idx])
        original, chord, moment, pivot = refs[_resolve_key(c0)]
        reference = _stored_reference(c0)
        body, input_note = vs._viscous_input(original, reference, check=c0.check_input)
        if input_note is not None:
            reference = vs.section_reference(original)
        kw = dict(ncrit=c0.ncrit, xtr=tuple(c0.xtr), height=c0.height, height_reference=c0.height_reference,
                  wake_length=c0.wake_length, n_wake=c0.n_wake, chord_ref=chord, moment_ref=moment, pivot=pivot,
                  reference=reference, base_drag=bool(c0.base_drag))
        plans.append({"idx": idx, "up": up, "dn": dn, "kw": kw, "body": body, "case": c0, "prev": None,
                      "first": None, "rows": {}, "states": {}, "rules": _rules(c0),
                      "cache": {"smoothed": input_note is not None, "refine_edge": c0.check_input and c0.height is None,
                                "detect_two_solutions": bool(c0.check_two_solutions)},
                      "input_note": input_note})
    ordered = plans
    if bk["xp"] is np:
        # A sensitive sequence needs the original LU thread count. Run
        # it outside the pool limit, even when it shares a grid with
        # ordinary sequences. Keep the original order for the reports.
        plans = []
        with blas_single_thread():
            for p in ordered:
                if p["case"].Re <= vii._FULL_LU_RE:
                    p["rows"] = _cpu_sequence(p)
                else:
                    plans.append(p)
    split = par._panel2d_plan(len(plans)) if bk["xp"] is np and len(plans) > 1 else None
    if split is not None and split.source == "profile":
        for p, rows in zip(plans, par._run_panel2d_cases(_cpu_sequence, plans, split)):
            p["rows"] = rows
    elif plans:
        # The torch CPU paths use the same single-thread LU context as the
        # numpy path: a multithreaded MKL LU can return invalid pivots for
        # the float32 batch (see _panel2d_lu). The CUDA path does not use
        # the CPU LU.
        lu = par._panel2d_lu() if dev.type == "cpu" else contextlib.nullcontext()
        with lu, blas_single_thread():
            n_up = max(len(p["up"]) for p in plans)
            for k in range(n_up):
                _pass([(p, p["up"][k]) for p in plans if k < len(p["up"])], bk, upward=True)
            for p in plans:
                p["prev"] = p["first"]
            n_dn = max(len(p["dn"]) for p in plans)
            for k in range(n_dn):
                _pass([(p, p["dn"][k]) for p in plans if k < len(p["dn"])], bk, upward=False)
            for p in plans:
                # Flagged angles: a warm start from the next angle closer to 0 deg without a sawtooth (sequential rule).
                c = p["case"]
                vs.restart_false_branches(p["rows"], p["states"], p["body"], c.Re, c.tol, c.max_iter, p["kw"], bk,
                                          rules=p["rules"], cache=p["cache"])
    used_batch = _ktn.consume_tenuon_run()
    for p in ordered:
        for row in p["rows"].values():
            if isinstance(row, dict) and row.pop("_tenuon_run", False):
                used_batch = True
    out = [None] * len(parsed)
    for p in ordered:
        c = p["case"]
        length = vs._wake_in_chords(c.coordinates, p["kw"]["chord_ref"], c.wake_length)
        note = vs.warn_long_wake(length, "solve_viscous_batch")
        vs.add_note(p["rows"].values(), p["input_note"])
        vs.add_note(p["rows"].values(), note)
        vs._warn_low_re(p["rows"].values(), c.Re, "solve_viscous_batch")
        vs.warn_wake_sawtooth(p["rows"].values(), "solve_viscous_batch")
        vs.warn_transition_rule(p["rows"].values(), "solve_viscous_batch")
        vs.warn_two_solutions(p["rows"].values(), "solve_viscous_batch")
        if not c.check_two_solutions:
            vs._unchecked_two_solution_note(p["rows"].values(), p["body"])
        elif not vs.two_solution_check_allowed(c.tol):
            vs._unchecked_two_solution_note(p["rows"].values(), p["body"],
                                            vs.TWO_SOLUTION_TOLERANCE_NOTE)
        vs._warn_transition_resolution(p["rows"].values(), "solve_viscous_batch")
        for a in dict.fromkeys(float(parsed[i].alpha) for i in p["idx"]):
            r = p["rows"][a]
            if not r["converged"]:
                warnings.warn(f"solve_viscous_batch: alpha = {r['alpha']:g} deg did not converge: {r['reason']}",
                              UserWarning, stacklevel=2)
        for i in p["idx"]:
            r = p["rows"][float(parsed[i].alpha)]
            # A copy per case: two cases with the same sequence and angle must not share arrays.
            details = copy.deepcopy(r.get("details", {}))
            if used_batch:
                details["dispatch"] = {"backend": "tenuon"}
            out[i] = vs.ViscousResult(**{f: copy.deepcopy(r[f]) for f in vs._FIELDS}, details=details)
    return ViscousBatchResult(out)


def _cpu_sequence(plan):
    """Solve one sequence on the CPU. Release its states before the next sequence."""
    _ktn.reset_tenuon_run()
    c = plan["case"]
    body, kw, rules = plan["body"], plan["kw"], plan["rules"]
    rows, states, cache = {}, {}, plan["cache"].copy()
    first = None
    for leg in (plan["up"], plan["dn"]):
        prev = first
        for a in leg:
            rows[a], state = vs._solve_angle(body, a, c.Re, prev, c.tol, c.max_iter, kw, rules, cache)
            if rows[a]["converged"]:
                prev = states[a] = state
                if first is None:
                    first = state
    vs.restart_false_branches(rows, states, body, c.Re, c.tol, c.max_iter, kw, rules=rules,
                              cache=plan["cache"])
    used = _ktn.consume_tenuon_run()
    for row in rows.values():
        if isinstance(row, dict):
            row["_tenuon_run"] = used
    return rows


def _pass(items, bk, upward):
    """Solve one angle of each sequence: a batched first attempt, then the fallbacks per case."""
    groups: dict = {}
    for plan, alpha in items:
        c = plan["case"]
        if plan["prev"] is None:
            # No converged neighbour: the cold path of the sequential solver, one case at a time.
            row, state = vs.finish_angle(plan["body"], alpha, c.Re, None, c.tol, c.max_iter, plan["kw"], bk,
                                         rules=plan["rules"], cache=plan["cache"])
            _store(plan, alpha, row, state, upward)
            continue
        contact = vs.ground_contact(plan["body"], alpha, plan["kw"])
        if contact is not None:
            plan["rows"][float(alpha)] = vs._failed_row(alpha, plan["body"], contact)
            continue
        try:
            setup = vs.prepare_case(plan["body"], alpha, c.Re, **plan["kw"])
            start = vs.warm_state(setup, plan["prev"][0], plan["prev"][1])
        except cp.WakeGroundError as exc:
            plan["rows"][float(alpha)] = vs._failed_row(alpha, plan["body"], str(exc))
            continue
        except vii.linalg_errors(bk["xp"]) as exc:
            reason = f"singular: a linear system of the angle setup is singular ({exc}) before a solve at this angle"
            plan["rows"][float(alpha)] = vs._failed_row(alpha, plan["body"], reason)
            continue
        # A blunt edge adds a gap source panel without adding a node.
        shape = (setup.n, setup.nw, setup.n_src)
        key = (shape, c.tol, c.max_iter, plan["rules"])
        groups.setdefault(key, []).append((plan, alpha, setup, start))
    for (_, tol, max_iter, rules), grp in groups.items():
        # The first attempt of the angle: the iteration limit is cut to the work budget.
        cap = max_iter if rules.work_budget <= 0 else min(max_iter, rules.work_budget)
        results = vii.newton_solve([w[2] for w in grp], [w[3] for w in grp], tol=tol, max_iter=cap,
                                   omega0=[1.0] * len(grp), stall_window=rules.stall_window,
                                   stall_factor=rules.stall_factor, divergence_factor=rules.divergence_factor,
                                   lm_trials=rules.lm_trials, **bk)
        for w, res in zip(grp, results):
            plan, alpha, setup, _ = w
            c = plan["case"]
            row, state = vs.finish_angle(plan["body"], alpha, c.Re, plan["prev"], tol, max_iter, plan["kw"], bk,
                                         first=(setup, res), rules=rules, cache=plan["cache"])
            _store(plan, alpha, row, state, upward)


def _store(plan, alpha, row, state, upward):
    """Store the result of one angle and keep a converged state as the next start."""
    plan["rows"][float(alpha)] = row
    if row["converged"]:
        plan["states"][float(alpha)] = state
        plan["prev"] = state
        if upward and plan["first"] is None:
            plan["first"] = state
