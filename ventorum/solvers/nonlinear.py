# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Nonlinear numerical lifting line with section polars.

The equations are those of the linear lifting line (Phillips & Snyder 2000),
but the section lift comes from the section polar at the local angle of
attack, and the local velocity includes the induced velocity::

    R_i = 2 |W_i x dl_i| G_i - V_inf^2 dA_i Cl_i(alpha_i) = 0
    W_i = V_inf + sum_j v_ij G_j,   alpha_i = atan2(W_i . n_i, W_i . a_i)

The system is solved by Newton's method with a backtracking line search,
starting from the linear solution. Convergence is tested on the error of
the section lift coefficient (``SolverSettings.tolerance``).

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
from dataclasses import dataclass

import numpy as np

from ventorum.aero.system import GroundPlane, freestream_direction
from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, SolverResult, SolverSettings
from ventorum.core.errors import ValidityError
from ventorum.core.trust import (
    TWO_SOLUTION_LATTICE_ABSOLUTE_LIMIT,
    apply_two_solution_trust,
    grade_two_solutions,
)
from ventorum.geometry.lattice import VortexLattice
from ventorum.solvers.core import (
    SolveInfo,
    _unknown_map,
    check_asymmetric_seed,
    linear_llt_from_tensor,
    llt_velocity_tensors,
    solve_llt_nonlinear,
)
from ventorum.solvers.linear import _NumericalLLTSolver, _section_lattice
from ventorum.solvers.lattice_base import as_aircraft
from ventorum.utils.validation import (
    check_alpha_sweep_values,
    checked_conditions,
    validate_aircraft,
    validate_solver_settings,
)

# Smallest |CL difference| between the up and the down branch that counts as a
# hysteresis loop [-]. It is 1000 times the solver tolerance (1e-6 on the
# section Cl): two converged states of the same branch, reached from different
# starts, agree much closer than this. Measured on the fold wing (16 panels,
# 6 to 20 deg): same-branch difference at most 7.7e-8, branch difference at
# least 0.22. Measured with V1 (stall polar, 8 panels, 10 to 20 deg):
# same-branch difference 4.4e-11, branch difference 0.12 to 0.52. It is a
# code setting.
HYSTERESIS_CL_DIFFERENCE = 1.0e-3


@dataclass
class HysteresisSweep:
    """Both branches of a hysteresis sweep (see :meth:`NonlinearLLTSolver.solve_hysteresis`).

    Attributes
    ----------
    up : list of SolverResult
        Ascending sweep, in ascending angle order.
    down : list of SolverResult
        Descending sweep, in descending angle order (the same angles).
    differing_deg : tuple of float or None
        Lowest and highest angle [deg] where both branches converged and
        their CL differ by more than :data:`HYSTERESIS_CL_DIFFERENCE`.
        None when no angle differs.
    max_delta_cl : float
        Largest absolute CL difference of the branches at the angles where
        both branches converged [-].
    """

    up: list
    down: list
    differing_deg: tuple[float, float] | None = None
    max_delta_cl: float = 0.0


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
        Vt: np.ndarray | None = None,
        ref_point: np.ndarray | None = None,
        asymmetric_seed: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, SolveInfo]:
        """Solve for the panel circulation with Newton's method.

        If the solve does not converge, the method starts again from the
        linear solution and from scaled linear solutions. It keeps the
        result with the smallest finite residual. The velocity tensor per unknown
        (*Vt*, computed here if None) is shared by all starts. *ref_point*
        [m] is the moment reference point, the centre of the body rates of
        *condition* (the origin if None).

        *asymmetric_seed* (dimensionless, default 0 = off) starts the solve
        from a state with a left-right difference (see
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
        seed = check_asymmetric_seed(asymmetric_seed)
        lattice = _section_lattice(lattice, settings)
        use_sym = getattr(settings, "use_symmetry", True)
        if seed > 0.0:
            use_sym = False
        umap = _unknown_map(lattice, condition, ground, use_sym)
        if wake_dir is None:
            wake_dir = freestream_direction(condition.alpha, condition.beta)
        if Vt is None:
            Vt = llt_velocity_tensors(lattice, umap, np.asarray(wake_dir, dtype=float)[None, :], [ground])[0]
        kw = dict(
            use_symmetry=use_sym,
            max_iterations=int(settings.max_iterations),
            tolerance=float(settings.tolerance),
            wake_dir=wake_dir,
            Vt=Vt,
            ref_point=ref_point,
        )
        gamma, alpha_eff, info = solve_llt_nonlinear(lattice, condition, ground, gamma0=gamma0,
                                                     asymmetric_seed=seed, **kw)
        if not info.converged:
            # Past the maximum lift Newton's method can stop in a local
            # minimum of the residual. Start again from the linear solution
            # (if a start value was given) and from scaled linear solutions,
            # and keep the best result.
            g_lin = linear_llt_from_tensor(lattice, condition, umap, Vt, ref_point)[umap.panel_column]
            starts = ([None] if gamma0 is not None else []) + [f * g_lin for f in (0.85, 0.7, 0.55, 1.15)]
            for g_start in starts:
                g2, a2, i2 = solve_llt_nonlinear(lattice, condition, ground, gamma0=g_start, **kw)
                candidate = i2.residual_history[-1]
                best = info.residual_history[-1]
                if np.isfinite(candidate) and (not np.isfinite(best) or candidate < best):
                    gamma, alpha_eff, info = g2, a2, i2
                if info.converged:
                    break
        if not info.converged:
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
        """Solve the cases in order; one kernel call gives the velocity tensors of all cases.

        Each case gets the same result, to the last bit, as
        :meth:`solve_circulation` with the same start value.
        """
        lattice = _section_lattice(lattice, settings)
        use_sym = getattr(settings, "use_symmetry", True)
        umaps = [_unknown_map(lattice, c, g, use_sym) for c, g in zip(conditions, grounds)]
        if any(u is not umaps[0] for u in umaps):
            return super().solve_circulation_batch(lattice, conditions, settings, grounds, wake_dirs, continuation,
                                                   ref_point=ref_point)
        Vts = llt_velocity_tensors(lattice, umaps[0], wake_dirs, grounds)
        out = []
        g_prev = None
        for k, (cond, ground) in enumerate(zip(conditions, grounds)):
            sol = self.solve_circulation(lattice, cond, settings, ground, wake_dirs[k],
                                         gamma0=g_prev if continuation else None, Vt=Vts[k], ref_point=ref_point)
            g_prev = sol[0] if sol[2].converged else None
            out.append(sol)
        return out

    def _linear_start_full(
        self,
        lattice: VortexLattice,
        condition: FlightCondition,
        settings: SolverSettings,
        ref_point: np.ndarray,
        c_ref: float,
    ) -> np.ndarray:
        """Return the linear lifting-line circulation of every panel on the full map."""
        from ventorum.bodies.coupling import surface_lattice

        lat = _section_lattice(lattice, settings)
        model = lattice.geom_cache.get("body_model")
        ground, _, _, wd = self._case_setup(lattice, condition, settings, c_ref, None, ref_point)
        if model is not None and ground is not None:
            lat = surface_lattice(lat)
            ground_map = None
        else:
            ground_map = ground
        umap = _unknown_map(lat, condition, ground_map, False)
        Vt = llt_velocity_tensors(lat, umap, np.asarray(wd, dtype=float)[None, :], [ground])[0]
        g = linear_llt_from_tensor(lat, condition, umap, Vt, ref_point)
        return g[umap.panel_column]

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
        if base is None:
            base = self._linear_start_full(lattice, condition, settings, ref_point, c_ref)
        gamma = np.asarray(base, dtype=float).copy()
        sign = np.where(lattice.qc_mid[:, 1] >= 0.0, 1.0, -1.0)
        return gamma * (1.0 + seed * sign)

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
        if asymmetric_seed > 0.0:
            # Keep the symmetry fold off for the whole pass, not only the
            # first case: a folded map cannot hold an asymmetric branch.
            settings = settings.clone()
            settings.use_symmetry = False
        conds = [dataclasses.replace(condition, alpha=float(a)) for a in alphas]
        out = []
        with checked_conditions(conds):
            lattice = self.build(aircraft, settings, condition, None, rp)
            previous = start
            for k, cond in enumerate(conds):
                exempt = k == 0 and seed_exempt_first and previous is not None
                if asymmetric_seed > 0.0 and not exempt:
                    gamma0 = self._seeded_start(lattice, cond, settings, rp, c, previous, asymmetric_seed)
                else:
                    gamma0 = previous
                res = self.solve_lattice(lattice, cond, settings, S, b, c, ref_point=rp, gamma0=gamma0,
                                         main_surface=main)
                if asymmetric_seed > 0.0:
                    _report_asymmetry(res, asymmetric_seed)
                out.append(res)
                previous = res.details["gamma"] if res.converged else None
        return out

    def solve_hysteresis(
        self,
        aircraft: Aircraft | LiftingSurface,
        condition: FlightCondition,
        settings: SolverSettings,
        alpha_range: np.ndarray,
        ref_point: np.ndarray | None = None,
        asymmetric_seed: float = 0.0,
    ) -> HysteresisSweep:
        """Solve an angle sweep up and then down and return both branches.

        The up branch solves the angles in ascending order. Out of ground
        effect with a zero seed it uses :meth:`solve_sweep` (one batch). In
        ground effect, or with a non-zero seed, it solves the cases one at a
        time with continuation through :meth:`solve_lattice`, so each angle
        starts from the converged circulation of the angle before it. The
        down branch solves them in descending order, the highest angle
        started from the converged circulation of the top of the up branch
        (when it converged; else the down branch starts as a first case),
        then by continuation from case to case. Each case runs on the
        selected device. A seeded pass keeps the symmetry fold off for
        every case. Both branches are reported for every angle. With one
        angle the two branches are the same solve.

        Parameters
        ----------
        aircraft : Aircraft or LiftingSurface
            Geometry definition.
        condition : FlightCondition
            Free-stream conditions; its angle is replaced by each angle.
        settings : SolverSettings
            Discretisation and convergence parameters.
        alpha_range : numpy.ndarray
            Angles of attack [rad]; duplicates are solved in each pass.
        ref_point : numpy.ndarray or None, optional
            Moment reference point [m], shape (3,).
        asymmetric_seed : float, optional
            Relative left-right part of the start state [-], default 0 (off),
            in [0, 1). It is applied to every case of the up branch and to
            every case of the down branch except the top case, which starts
            exactly from the converged top circulation when it converged.
            Each result of a seeded pass gives ``details["asymmetry"]`` =
            ``max|G - G_mirror| / max|G|`` and a note. A seed selects a root;
            it cannot prove that no asymmetric root exists. See
            :func:`ventorum.solvers.core.solve_llt_nonlinear`.

        Returns
        -------
        HysteresisSweep
            The two branches, the angle range where they differ and the
            largest CL difference.
        """
        validate_solver_settings(settings)
        seed = check_asymmetric_seed(asymmetric_seed)
        aircraft = as_aircraft(aircraft)
        validate_aircraft(aircraft)
        aircraft.compute_reference_values()
        alphas = np.asarray(alpha_range, dtype=float)
        if alphas.ndim != 1 or alphas.size == 0:
            raise ValueError("alpha_range must be a non-empty 1D sequence of angles [rad].")
        check_alpha_sweep_values(condition, alphas)
        order = np.argsort(alphas, kind="stable")
        up_alphas = alphas[order]
        if seed == 0.0 and condition.h is None:
            # The default free-air sweep path (batch, GPU when selected).
            up = self.solve_sweep(aircraft, condition, settings, up_alphas, ref_point=ref_point)
        else:
            # In ground effect the default sweep is not a continuation pass,
            # and a seeded pass needs a start vector for every case.
            up = self._ordered_pass(aircraft, condition, settings, up_alphas, ref_point,
                                    asymmetric_seed=seed)
        top_converged = bool(up[-1].converged)
        start = up[-1].details["gamma"] if top_converged else None
        down = self._ordered_pass(aircraft, condition, settings, up_alphas[::-1], ref_point,
                                  start=start, asymmetric_seed=seed, seed_exempt_first=top_converged)
        down_by_angle = down[::-1]
        diffs = []
        for u, d in zip(up, down_by_angle):
            if u.converged and d.converged:
                diffs.append(abs(float(u.totals.CL) - float(d.totals.CL)))
            else:
                diffs.append(float("nan"))
        finite = [x for x in diffs if np.isfinite(x)]
        max_diff = max(finite) if finite else 0.0
        differ = [bool(np.isfinite(x) and x > HYSTERESIS_CL_DIFFERENCE) for x in diffs]
        differing_deg = None
        if any(differ):
            angles = np.degrees(up_alphas)
            differing_deg = (float(angles[differ].min()), float(angles[differ].max()))
        # Record both branches on every result. A differing pair gives the
        # graded two-solution trust rating to both branches and its note goes
        # into the trust warnings.
        for u, d, x, differs in zip(up, down_by_angle, diffs, differ):
            u.details["hysteresis"] = _branch_entry("up", d, x, differs)
            d.details["hysteresis"] = _branch_entry("down", u, x, differs)
            if differs:
                cu = {"CL": float(u.totals.CL), "CDi": float(u.totals.CDi), "Cm": float(u.totals.Cm)}
                cd = {"CL": float(d.totals.CL), "CDi": float(d.totals.CDi), "Cm": float(d.totals.Cm)}
                comparison = grade_two_solutions(cu, cd, ("CL", "CDi", "Cm"),
                                                 TWO_SOLUTION_LATTICE_ABSOLUTE_LIMIT)
                for res, totals in ((u, u.totals), (d, d.totals)):
                    res.totals.trust = apply_two_solution_trust(
                        totals.trust, comparison, float(totals.CL), float(totals.CDi), totals.CD_total)
                if comparison["unreliable"]:
                    level = ("Trust rating UNRELIABLE: a load differs by more than its limit, so the loads "
                             "depend on the start route.")
                else:
                    sp = comparison["spread"]
                    level = ("Trust rating MODERATE: each load difference is within its limit, so the loads "
                             f"are usable with the spread as an uncertainty (dCL = {sp['CL']:.3g}, "
                             f"dCDi = {sp['CDi']:.3g}, dCm = {sp['Cm']:.3g}).")
                signed = cd["CL"] - cu["CL"]
                note = (
                    f"Hysteresis: the up and down sweeps differ in CL at this angle "
                    f"(dCL = {signed:+.3g}, threshold {HYSTERESIS_CL_DIFFERENCE:g}). The steady solution is not "
                    f"unique there. {level} Both branches are in details['hysteresis']."
                )
                for res, route in ((u, "hysteresis ascending pass"), (d, "hysteresis descending pass")):
                    notes = res.details.setdefault("notes", [])
                    if note not in notes:
                        notes.append(note)
                    trust = res.totals.trust
                    if trust is not None and note not in trust.warnings:
                        trust.warnings.append(note)
                    pair_entry = {
                        "trust_rating": comparison["rating"],
                        "tolerance": HYSTERESIS_CL_DIFFERENCE,
                        "limits": dict(comparison["limits"]),
                        "spread": dict(comparison["spread"]),
                        "selected_route": route,
                        "note": note,
                    }
                    if not comparison["unreliable"]:
                        pair_entry["uncertainty"] = dict(comparison["spread"])
                    res.details["two_solutions"] = pair_entry
        return HysteresisSweep(up=up, down=down, differing_deg=differing_deg, max_delta_cl=max_diff)


def _asymmetry_measure(res: SolverResult) -> float:
    """Return ``max|G - G_mirror| / max|G|`` of a result on its own lattice."""
    gamma = np.asarray(res.details["gamma"], dtype=float)
    mirror = np.asarray(res.details["lattice"].panel_mirror, dtype=int)
    ok = mirror >= 0
    scale = float(np.max(np.abs(gamma))) if gamma.size else 0.0
    if scale == 0.0 or not np.any(ok):
        return 0.0
    return float(np.max(np.abs(gamma[ok] - gamma[mirror[ok]])) / scale)


def _report_asymmetry(res: SolverResult, seed: float) -> None:
    """Record the asymmetry measure and a note on a result of a seeded pass."""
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


def _branch_entry(branch: str, other: SolverResult, delta_cl: float, differs: bool) -> dict:
    """Return the ``details["hysteresis"]`` entry of one branch (no solver objects)."""
    return {
        "branch": branch,
        "other": {
            "CL": float(other.totals.CL),
            "CDi": float(other.totals.CDi),
            "Cm": float(other.totals.Cm),
            "converged": bool(other.converged),
            "alpha_deg": float(np.degrees(other.condition.alpha)) if other.condition is not None else float("nan"),
        },
        "delta_cl": float(delta_cl),
        "differ": bool(differs),
    }


def __getattr__(name: str):
    """Return the old class name with a deprecation warning."""
    if name == "NonlinearSolver":
        from ventorum.utils.deprecation import warn_deprecated_class

        warn_deprecated_class("NonlinearSolver", "NonlinearLLTSolver")
        return NonlinearLLTSolver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
