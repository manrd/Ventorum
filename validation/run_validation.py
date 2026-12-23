# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Run the Markdown reference cases and write a validation report.

Each case file gives reference values with their source. For each case and
quantity the runner solves Ventorum at each angle of attack and writes a table:
alpha, reference value, its uncertainty, Ventorum value, difference, and
whether the difference is inside the uncertainty. A result with its own
``h_m`` list solves each point at its own height (the table then shows a
``h [m]`` column); else every point uses the case height ``[conditions]
h_m``.

A derivative quantity (for example ``Cl_beta``) is computed by central
differences (alpha 0.5 deg, beta 1 deg, one mesh for the cases of one
point) and given in the ``derivative_unit`` of the result; a moment
derivative uses the ``axes`` of the result. A result with the ``CL``
abscissa finds the angle of attack where Ventorum gives each lift
coefficient (alpha sweep from -10 to 20 deg and linear interpolation) and
evaluates the quantity there; the table then shows the CL and the alpha
found. A lift coefficient outside the CL range of the sweep is reported as
"not reached" and is not counted. A slope entry (``slope_of = "CL"``)
evaluates the quantity at 5 equally spaced lift coefficients of
``CL_range``, fits a straight line by least squares, and reports the
fitted slope and the largest residual.

A result with ``component = "surfaces"`` or ``"bodies"`` compares with the
loads of all lifting surfaces or of all slender bodies. With a lattice
solver (``vlm``, ``linear``, ``nonlinear``) the bodies have slender-body
loads without the upwash of the wing and without drag, and the surfaces have
the rest of the total. The solver ``panel3d`` gives the surface pressure
loads of each part in the presence of the other parts, but no drag of a part
that compares with the drag of the result. The report shows a component that
the solver does not give as "refused", with the reason.

A geometry with bodies and no surface has two methods. ``panel3d`` solves the
surface pressure of the bodies. The lattice solvers need a surface, so the
runner uses the isolated slender-body loads of each body
(``ventorum.bodies.isolated_loads``). These are for free air: a result with a
height is "refused". A drag is "refused" with each solver. The report names
the method. A closed body has no lift in free air, so the ``CL`` abscissa
cannot select its angle of attack.

With ``panel3d`` the drag has no profile drag: ``CD`` is ``CDi`` and has this
mark. This solver reads the section shape (``shape``) and not the section data
(``airfoil``). The report names each surface without a shape.

Each case ends with the trust notes of the solves that gave its values, each
note once. When a solver refuses each angle of the alpha sweep, the report
gives its error. A ``README.md`` in the folder is ignored.

Synthetic cases are marked and are never counted in the summary statistics.
Theory cases are shown in their own section "Theory cases (verification,
not counted)" and are never counted: they are verification, not validation.
Cases above Mach 0.3 are listed as "outside the envelope" and are not run.

Usage:
    python validation/run_validation.py --db FOLDER --out REPORT.md [--solver vlm] [--panels 40]

``--panels`` is the number of panels per semi-span of all cases. Use a smaller
number when a case has more panels than a solver accepts.

The folder can also come from the environment variable VENTORUM_REFERENCE_DB.
The default output path is outside the repository (--out is required). The
runner prints a warning if the output path is inside the repository folder.
"""

from __future__ import annotations

import argparse
import datetime
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import ventorum as vt
from ventorum.aero.system import ground_normal
from ventorum.bodies import isolated_loads
from ventorum.reference.database import MACH_LIMIT, ReferenceError, case_files, load_case
from ventorum.reference.derivatives import (
    CL_SWEEP_ALPHA_DEG,
    SLOPE_POINTS,
    alpha_for_cl,
    central_difference,
    coefficient,
    is_derivative,
    per_rad_to_unit,
    slope_fit,
    split_derivative,
)
from ventorum.solvers.factory import resolve_solver_type

ROOT = Path(__file__).resolve().parents[1]

SPEED_OF_SOUND_M_S = 340.3
RHO_KG_M3 = 1.225
N_PANELS = 40
SOLVERS = ("auto", "vlm", "linear", "nonlinear", "fourier", "panel3d")


def table(header, rows):
    """Format a Markdown table."""
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


#: Start of the error text of a lift coefficient that the alpha sweep does not reach.
NOT_REACHED = "not reached"
#: Start of the error text of a result that the solver does not give.
REFUSED = "refused"
#: Largest range [-] of the total lift coefficient over the alpha sweep of a body without lift (round-off).
CONSTANT_CL = 1e-9
#: Coefficients of the loads of a component (each solver with bodies gives them).
COMPONENT_LOADS = ("CL", "CY", "Cl", "Cm", "Cn")
#: A number in a trust note, but not a digit in a name (for example ``wing2``).
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.IGNORECASE)


def ventorum_value(totals, quantity):
    """Read one coefficient from integrated totals (CD falls back to CDi)."""
    return coefficient(totals, quantity)


def refusal(case, result, solver):
    """Reason why *solver* does not give the loads of *result* (an empty string when it gives them)."""
    bodies_alone = not case.aircraft.surfaces
    if result.component == "total" and not bodies_alone:
        return ""
    if result.component == "surfaces" and bodies_alone:
        return "the geometry has no lifting surface"
    if result.component == "bodies" and not case.aircraft.bodies:
        return "the geometry has no body"
    if not case.aircraft.bodies:
        return ""  # the surfaces are the complete configuration
    kind = resolve_solver_type(solver)
    drag = result.quantity.split("_")[0] in ("CD", "CDi")
    if kind == "fourier":
        return "the solver `fourier` does not support bodies"
    if kind == "panel3d":
        if drag and bodies_alone:
            return ("the solver `panel3d` gives no drag of a body alone: a body has no wake, and this solve has no "
                    "profile drag")
        if drag and result.component != "total":
            return ("the solver `panel3d` gives only the near-field pressure drag of a component, "
                    "and this does not compare with the drag of the result")
        if bodies_alone and case.h_m is None and result.h_m is None and (result.CL is not None or result.slope_of):
            # Potential flow without circulation: the lift that the solver gives is the error of its mesh.
            return "a body alone has no lift in potential flow in free air, so a lift coefficient gives no angle of attack"
        return ""
    if drag and result.component != "surfaces":
        return f"the slender-body loads of the solver `{solver}` have no drag"
    if bodies_alone and (case.h_m is not None or result.h_m is not None):
        return ("the isolated slender-body loads are for free air, and the result has a height; "
                "the solver `panel3d` solves a body above the ground")
    return ""


def solver_settings(solver, n_panels=None):
    """Settings of all cases: *n_panels* panels per semi-span (``N_PANELS`` when it is None)."""
    return vt.SolverSettings(solver_type=solver, n_panels=N_PANELS if n_panels is None else n_panels)


def solve_case(aircraft, *, condition, settings):
    """Solve one condition.

    A lattice solver needs a surface. A geometry without one uses the sum of
    the isolated free-air loads of the bodies, with the reference values and
    the moment reference point of the aircraft.
    """
    if aircraft.surfaces or resolve_solver_type(settings.solver_type) == "panel3d":
        return vt.analyze(aircraft, condition=condition, settings=settings)
    loads = [isolated_loads(body, condition, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref,
                            aircraft.moment_reference()) for body in aircraft.bodies]
    totals = {name: float(sum(getattr(load, name) for load in loads)) for name in COMPONENT_LOADS}
    return SimpleNamespace(totals=SimpleNamespace(**totals), b_ref=aircraft.b_ref, c_ref=aircraft.c_ref,
                           details={"body_loads": loads})


def component_result(aircraft, res, component):
    """Loads of one component of a solver result, with the reference values of the configuration.

    The 3D panel solver gives the pressure loads of each part. The totals of
    a lattice solver are the loads of the surfaces plus the slender-body
    loads of each body. These have no drag, so the drag belongs to the
    surfaces.
    """
    if component == "total" or not aircraft.bodies:
        return res
    if "component_loads" in res.details:
        kind = "surface" if component == "surfaces" else "body"
        parts = [part for part in res.details["component_loads"] if part.kind == kind]
    else:
        parts = res.details["body_loads"]
    totals = {name: float(sum(getattr(part, name) for part in parts)) for name in COMPONENT_LOADS}
    if component == "surfaces" and "component_loads" not in res.details:
        totals = {name: getattr(res.totals, name) - body for name, body in totals.items()}
        totals.update(CDi=res.totals.CDi, CD_total=res.totals.CD_total)
    return SimpleNamespace(totals=SimpleNamespace(**totals), b_ref=res.b_ref, c_ref=res.c_ref)


def point_height(case, result, h_point, alpha_deg):
    """Height [m] of the solve reference point for one result point.

    The listed height ``h_point`` [m] is the height of ``height_point`` (or
    of the moment reference point of the solve when the result has no
    ``height_point``). The returned height is the height of the moment
    reference point of the solve: ``h_ref = h_point + dot(ref - anchor, k)``
    with the ground normal ``k`` at the alpha and beta of the point.
    """
    if result.moment_point is not None:
        solve_ref = np.array(result.moment_point, dtype=float)
    else:
        solve_ref = case.aircraft.moment_reference()
    if result.height_point is not None:
        anchor = np.array(result.height_point, dtype=float)
    else:
        anchor = solve_ref
    k = ground_normal(float(np.radians(alpha_deg)), float(np.radians(case.beta_deg)))
    return float(h_point + float((solve_ref - anchor) @ k))


def solve_aircraft(case, result):
    """Return the aircraft of one result (a copy with the moment point when it has one)."""
    if result.moment_point is None:
        return case.aircraft
    aircraft = case.aircraft.clone()
    aircraft.ref_point = np.array(result.moment_point, dtype=float)
    return aircraft


def condition_factory(case, h_ref):
    """Return ``make(alpha_deg, beta_deg)``, a flight condition at the height ``h_ref`` [m] or in free air."""

    def make(alpha_deg, beta_deg):
        return vt.FlightCondition(
            V_inf=case.mach * SPEED_OF_SOUND_M_S,
            alpha=float(np.radians(alpha_deg)),
            beta=float(np.radians(beta_deg)),
            rho=RHO_KG_M3,
            h=h_ref,
        )

    return make


def evaluate(case, result, aircraft, alpha_deg, h_ref, settings, notes=None):
    """Ventorum value of the quantity of *result* at one angle of attack [deg].

    A plain quantity comes from one solve. A derivative quantity comes from
    central differences (``ventorum.reference.derivatives.central_difference``)
    at the constant height ``h_ref`` [m] of the solve reference point, and
    is converted to ``result.derivative_unit``. The loads are those of
    ``result.component``. The list *notes* gets the trust notes of each
    solve. Returns ``(value, note)``.
    """
    make = condition_factory(case, h_ref)

    def solve(aircraft, *, condition, settings):
        res = solve_case(aircraft, condition=condition, settings=settings)
        trust = getattr(res.totals, "trust", None)
        if notes is not None and trust is not None:
            notes.append(list(trust.warnings))
        return component_result(aircraft, res, result.component)

    if is_derivative(result.quantity):
        value = central_difference(
            aircraft, result.quantity, alpha_deg, case.beta_deg, make, settings, axes=result.axes, solve=solve
        )
        return per_rad_to_unit(value, result.derivative_unit), ""
    totals = solve(aircraft, condition=make(alpha_deg, case.beta_deg), settings=settings).totals
    return ventorum_value(totals, result.quantity)


class NotReached(Exception):
    """A lift coefficient outside the Ventorum CL range of the alpha sweep."""


def value_at_cl(case, result, aircraft, settings, cl_target, h_point, notes=None):
    """Find the alpha where Ventorum gives *cl_target* and evaluate the quantity there.

    The alpha sweep and the search use one mesh. With a listed height
    ``h_point`` [m], each sweep angle uses the converted height of the
    solve reference point (``point_height``); sweep angles where that
    height is not > 0 are left out. A plain quantity is evaluated with the
    mesh of the sweep; a derivative uses one mesh for its own cases. The list
    *notes* gets the trust notes of these cases and not those of the sweep.
    Returns ``(alpha_deg, value, note)``. Raises ``NotReached`` when the
    target is outside the CL range of the sweep (no extrapolation), and
    ``ValueError`` when a body alone has the same lift at each angle or when
    no sweep angle has a height > 0. When the solver refuses each angle, its
    error goes to the caller.
    """
    if h_point is None:
        grid = list(CL_SWEEP_ALPHA_DEG)
        make_sweep = condition_factory(case, None)
    else:
        grid = [a for a in CL_SWEEP_ALPHA_DEG if point_height(case, result, h_point, a) > 0.0]

        def make_sweep(alpha_deg, beta_deg):
            h_ref = point_height(case, result, h_point, alpha_deg)
            return condition_factory(case, h_ref)(alpha_deg, beta_deg)

    if not grid:
        raise ValueError(f"the reference point of the solve is not above the ground at any angle of the alpha sweep "
                         f"for the listed height {h_point:g} m")
    alpha_deg, (cl_lo, cl_hi), sweep_settings = alpha_for_cl(
        aircraft, cl_target, case.beta_deg, make_sweep, settings, alpha_grid_deg=grid, solve=solve_case
    )
    if not aircraft.surfaces and cl_hi - cl_lo <= CONSTANT_CL:
        raise ValueError("the body has the same total lift coefficient at each angle of the alpha sweep, "
                         "so a lift coefficient gives no angle of attack")
    if np.isnan(cl_lo):
        # The sweep leaves out an angle that the solver refuses. Here it refused all of them: show its error
        # at the smallest angle, because a wing can strike the ground at a large one.
        solve_case(aircraft.clone(), condition=make_sweep(min(grid, key=abs), case.beta_deg), settings=sweep_settings)
    if alpha_deg is None:
        raise NotReached(
            f"{NOT_REACHED}: CL {cl_target:g} is outside the Ventorum CL range of the alpha sweep "
            f"({cl_lo:.4f} to {cl_hi:.4f}); no extrapolation"
        )
    h_ref = None if h_point is None else point_height(case, result, h_point, alpha_deg)
    point_settings = settings if is_derivative(result.quantity) else sweep_settings
    value, note = evaluate(case, result, aircraft, alpha_deg, h_ref, point_settings, notes)
    return alpha_deg, value, note


def run_cl_result(case, result, solver, n_panels=None, notes=None):
    """Rows of a result with the ``CL`` abscissa.

    Each row is ``(CL, reference, uncertainty, Ventorum, difference,
    inside, note, error, alpha_deg)``. A lift coefficient that the alpha
    sweep does not reach gives an error text that starts with
    ``not reached``.
    """
    heights = list(result.h_m) if result.h_m is not None else [case.h_m] * len(result.values)
    uncs = result.abs_uncertainty if result.abs_uncertainty is not None else [None] * len(result.values)
    aircraft = solve_aircraft(case, result)
    settings = solver_settings(solver, n_panels)
    rows = []
    for h_point, cl_target, ref, unc in zip(heights, result.CL, result.values, uncs):
        try:
            alpha_deg, got, note = value_at_cl(case, result, aircraft, settings, cl_target, h_point, notes)
        except NotReached as exc:
            rows.append((cl_target, ref, unc, None, None, "n/a", "", str(exc), None))
            continue
        except Exception as exc:  # noqa: BLE001 - one bad point must not stop the report
            rows.append((cl_target, ref, unc, None, None, "n/a", "", f"{type(exc).__name__}: {exc}", None))
            continue
        diff = got - ref
        inside = "n/a" if unc is None else ("yes" if abs(diff) <= unc else "no")
        rows.append((cl_target, ref, unc, got, diff, inside, note, None, alpha_deg))
    return rows


def run_slope_result(case, result, solver, n_panels=None, notes=None):
    """Row of a slope entry (``slope_of = "CL"``).

    The quantity is evaluated at 5 equally spaced lift coefficients of
    ``CL_range`` and a straight line is fitted (least squares). The single
    row is ``(CL_range, reference, uncertainty, fitted slope, difference,
    inside, note, error, largest residual)``; the residual is in the unit
    of the quantity.
    """
    h_point = result.h_m[0] if result.h_m is not None else case.h_m
    unc = result.abs_uncertainty[0] if result.abs_uncertainty is not None else None
    ref = result.values[0]
    lo, hi = result.CL_range
    aircraft = solve_aircraft(case, result)
    settings = solver_settings(solver, n_panels)
    targets = [float(c) for c in np.linspace(lo, hi, SLOPE_POINTS)]
    values = []
    marks = set()
    try:
        for cl_target in targets:
            _, value, note = value_at_cl(case, result, aircraft, settings, cl_target, h_point, notes)
            values.append(value)
            if note:
                marks.add(note)
    except NotReached as exc:
        return [((lo, hi), ref, unc, None, None, "n/a", "", str(exc), None)]
    except Exception as exc:  # noqa: BLE001 - one bad entry must not stop the report
        return [((lo, hi), ref, unc, None, None, "n/a", "", f"{type(exc).__name__}: {exc}", None)]
    slope, residual = slope_fit(targets, values)
    diff = slope - ref
    inside = "n/a" if unc is None else ("yes" if abs(diff) <= unc else "no")
    return [((lo, hi), ref, unc, slope, diff, inside, "; ".join(sorted(marks)), None, residual)]


def refused_rows(result, reason):
    """Rows of a result that the solver does not give: one row for each reference value."""
    if result.slope_of is not None:
        points = [tuple(result.CL_range)]
    else:
        points = result.alpha_deg if result.CL is None else result.CL
    uncs = result.abs_uncertainty if result.abs_uncertainty is not None else [None] * len(result.values)
    return [(point, ref, unc, None, None, "n/a", "", f"{REFUSED}: {reason}", None)
            for point, ref, unc in zip(points, result.values, uncs)]


def run_result(case, result, solver, n_panels=None, notes=None):
    """Solve Ventorum at each alpha of one result. Returns rows for the report.

    The mesh has *n_panels* panels per semi-span (``N_PANELS`` when it is
    None). The list *notes* gets the trust notes of each solve behind a value.

    A result with the ``CL`` abscissa goes to ``run_cl_result`` and a slope
    entry to ``run_slope_result``. A derivative quantity is computed by
    central differences and given in its ``derivative_unit``.

    A result with its own ``h_m`` list solves each point at its own height;
    else every point uses ``case.h_m``. A listed height is the height of
    ``height_point`` (or of the moment reference point of the solve when the
    result has no ``height_point``); it is converted to the height of the
    solve reference point with the ground normal. A point whose converted
    height is not > 0 is reported as an error; the other points still run.

    A result that the solver does not give (``refusal``) is not solved: each
    row has the error text ``refused`` with the reason.
    """
    reason = refusal(case, result, solver)
    if reason:
        return refused_rows(result, reason)
    if result.slope_of is not None:
        return run_slope_result(case, result, solver, n_panels, notes)
    if result.CL is not None:
        return run_cl_result(case, result, solver, n_panels, notes)
    if result.h_m is not None:
        heights = list(result.h_m)
    else:
        heights = [case.h_m] * len(result.values)
    rows = []
    for h_point, alpha_deg, ref, unc in zip(
        heights,
        result.alpha_deg,
        result.values,
        result.abs_uncertainty if result.abs_uncertainty is not None else [None] * len(result.values),
    ):
        h_ref = None
        if h_point is not None:
            h_ref = point_height(case, result, h_point, alpha_deg)
            if h_ref <= 0.0:
                rows.append(
                    (
                        alpha_deg,
                        ref,
                        unc,
                        None,
                        None,
                        "n/a",
                        "",
                        f"ReferenceError: converted height of the solve reference point "
                        f"({h_ref:g} m) is not > 0 for listed height {h_point:g} m",
                    )
                )
                continue
        aircraft = solve_aircraft(case, result)
        settings = solver_settings(solver, n_panels)
        try:
            got, note = evaluate(case, result, aircraft, alpha_deg, h_ref, settings, notes)
            diff = got - ref
            inside = "n/a" if unc is None else ("yes" if abs(diff) <= unc else "no")
            rows.append((alpha_deg, ref, unc, got, diff, inside, note, None))
        except Exception as exc:  # noqa: BLE001 - one bad point must not stop the report
            rows.append((alpha_deg, ref, unc, None, None, "n/a", "", f"{type(exc).__name__}: {exc}"))
    return rows


def case_section(case, solver, counted, heading="##", n_panels=None):
    """Report section of one case inside the envelope. Appends to counted.

    A theory case is shown with heading level 3 under the theory section
    and is never counted in the statistics.
    """
    grade_text = f" Grade: {case.grade}." if case.grade is not None else ""
    parts = [
        f"{heading} {case.id}",
        "",
        f"File: `{case.file}`. Title: {case.title}.",
        "",
        f"Source: {case.citation} ({case.location}). Type: {case.source_type}.{grade_text}",
        "",
        f"Conditions: Mach {case.mach:g}, Re {case.reynolds:g}, beta {case.beta_deg:g} deg"
        + (f", h {case.h_m:g} m" if case.h_m is not None else "")
        + f". Corrections: {case.corrections}.",
        "",
    ]
    if case.synthetic:
        parts += ["This is a synthetic case: it is shown but never counted in summary statistics.", ""]
    if not case.aircraft.surfaces and resolve_solver_type(solver) != "fourier":
        parts += [method_text(solver), ""]
    shape = shape_text(case, solver)
    if shape:
        parts += [shape, ""]
    notes = []
    for result in case.results:
        moment = (
            f", moment point [{', '.join(f'{v:g}' for v in result.moment_point)}] m"
            if result.moment_point is not None
            else ""
        )
        anchor = (
            f", height point [{', '.join(f'{v:g}' for v in result.height_point)}] m"
            if result.height_point is not None
            else ""
        )
        parts += [f"### {result_heading(result)} ({result.extraction}{moment}{anchor}{derivative_text(result)})", ""]
        rows = run_result(case, result, solver, n_panels, notes)
        reason = refusal(case, result, solver)
        if not reason and result.component != "total" and case.aircraft.surfaces:
            parts += [component_text(case, result, solver), ""]
        h_head = ["h [m]"] if result.h_m is not None else []
        fv = value_format(result)
        if result.slope_of is not None:
            header = ["CL range"] + h_head + [
                "reference", "uncertainty", "fitted slope", "difference", "inside", "largest residual"]
        elif result.CL is not None:
            header = ["CL", "alpha [deg]"] + h_head + [
                "reference", "uncertainty", "Ventorum", "difference", "inside"]
        else:
            header = ["alpha [deg]"] + h_head + ["reference", "uncertainty", "Ventorum", "difference", "inside"]
        table_rows = []
        for point_index, row in enumerate(rows):
            abscissa, ref, unc, got, diff, inside, note, error = row[:8]
            h_cell = [f"{result.h_m[point_index]:g}"] if result.h_m is not None else []
            if result.slope_of is not None:
                first = [f"{abscissa[0]:g} to {abscissa[1]:g}"]
            elif result.CL is not None:
                first = [f"{abscissa:g}", "-" if row[8] is None else f"{row[8]:.4f}"]
            else:
                first = [f"{abscissa:g}"]
            plain = result.derivative_unit is None and result.slope_of is None
            unc_cell = _fmt_unc(unc) if plain or unc is None else fv(unc)
            if error is not None:
                status = next((s for s in (NOT_REACHED, REFUSED) if error.startswith(s)), "error")
                cells = first + h_cell + [fv(ref), unc_cell, status, "-", "n/a"]
                if result.slope_of is not None:
                    cells.append("-")
            else:
                mark = f"{fv(got)} ({note})" if note else fv(got)
                cells = first + h_cell + [fv(ref), unc_cell, mark, fv(diff, sign=True), inside]
                if result.slope_of is not None:
                    cells.append(f"{row[8]:.3e}")
            table_rows.append(cells)
            if error is None:
                if not case.synthetic and case.source_type != "theory":
                    counted["points"] += 1
                    if unc is not None:
                        counted["with_uncertainty"] += 1
                        if inside == "yes":
                            counted["inside"] += 1
                if case.synthetic:
                    counted["synthetic_points"] += 1
                if case.source_type == "theory":
                    counted["theory_points"] += 1
        parts += [
            table(header, table_rows),
            "",
        ]
        if result.slope_of is not None:
            parts += [
                f"The fitted slope is the least-squares line through {SLOPE_POINTS} equally spaced CL "
                "of the range; the largest residual is in the unit of the quantity.",
                "",
            ]
        if reason:
            parts += [f"Not compared: {reason}.", ""]
            continue
        errors = [(r[0], r[7]) for r in rows if r[7] is not None]
        for abscissa, message in errors:
            if message.startswith(NOT_REACHED):
                where = "slope" if result.slope_of is not None else f"point at CL {abscissa:g}"
                parts += [f"The {where} is {message}.", ""]
            elif result.slope_of is not None:
                parts += [f"Slope over CL {abscissa[0]:g} to {abscissa[1]:g} failed: {message}.", ""]
            elif result.CL is not None:
                parts += [f"Point at CL {abscissa:g} failed: {message}.", ""]
            else:
                parts += [f"Point at alpha {abscissa:g} deg failed: {message}.", ""]
    parts += trust_lines(notes)
    if case.notes:
        parts += [f"Quality notes: {case.notes}", ""]
    return "\n".join(parts)


def _fmt_unc(unc):
    return "n/a" if unc is None else f"{unc:.6f}"


def result_heading(result):
    """Heading text of one result: the quantity, or d(quantity)/dCL for a slope entry, and the component."""
    part = "" if result.component == "total" else f" of the {result.component}"
    if result.slope_of is not None:
        return f"d({result.quantity})/d{result.slope_of}{part}"
    return f"{result.quantity}{part}"


def method_text(solver):
    """Sentence of the report on the method of a geometry with bodies and no surface."""
    if resolve_solver_type(solver) == "panel3d":
        text = "The solver `panel3d` solves the surface pressure of the bodies."
    else:
        text = (f"The solver `{solver}` needs a surface, so the values are the isolated slender-body loads in free air "
                "(`ventorum.bodies.isolated_loads`).")
    return f"Method: the geometry has bodies and no lifting surface. {text}"


def shape_text(case, solver):
    """Sentence of the report on the surfaces without a section shape (empty for a solver that does not need one)."""
    names = [surface.name for surface in case.aircraft.surfaces if any(s.shape is None for s in surface.sections)]
    if not names or resolve_solver_type(solver) != "panel3d":
        return ""
    return (f"Section shape: the case gives no `shape` for the surface{'s' if len(names) > 1 else ''} {', '.join(names)}. "
            "The solver `panel3d` uses NACA 0012 there and does not read the section data of `airfoil`.")


def trust_lines(notes):
    """Lines of the report with the trust notes of one case, each note once.

    *notes* holds the trust notes of each solve behind a value of the case.
    Notes that differ only in their numbers are one note. The line has the
    text of its first solve and the number of the solves that gave the note.
    """
    once = {}
    for solve in notes:
        own = {}
        for note in solve:
            own.setdefault(NUMBER.sub("#", note), note)
        for key, text in own.items():
            first, count = once.get(key, (text, 0))
            once[key] = (first, count + 1)
    if not once:
        return []
    lines = [f"- {' '.join(text.split())} ({count} of {len(notes)} solves)" for text, count in once.values()]
    return ["### Trust notes of the solver", "",
            "Each note is here once, with the numbers of the first solve that gave it.", "", *lines, ""]


def component_text(case, result, solver):
    """Sentence of the report that says what the loads of a component hold."""
    if not case.aircraft.bodies:
        text = "the total loads, because the geometry has no body"
    elif resolve_solver_type(solver) == "panel3d":
        text = {"surfaces": "the surface pressure loads of all lifting surfaces in the presence of the bodies",
                "bodies": "the surface pressure loads of all bodies in the presence of the other parts"}[result.component]
    else:
        text = {"surfaces": "the loads of all lifting surfaces, with the lift that the wing carries over a body and "
                            "the wash of the bodies on an exposed tail",
                "bodies": "the slender-body loads of all bodies, without the upwash of the wing on a body"}[result.component]
    return f"Component `{result.component}`: {text}."


def derivative_text(result):
    """Heading text of the unit and the axes of a derivative quantity (empty for others)."""
    if result.derivative_unit is None:
        return ""
    parts = split_derivative(result.quantity)
    axes = f", {result.axes} axes" if parts is not None and parts[0] in ("Cl", "Cm", "Cn") else ""
    return f"{axes}, {result.quantity} in {result.derivative_unit}"


def value_format(result):
    """Return the number format of one result.

    Plain quantities keep 6 decimals. Derivative quantities and slopes use
    6 significant digits, because their values per degree are small.
    """
    small = result.derivative_unit is not None or result.slope_of is not None

    def fmt(value, sign=False):
        if small:
            return f"{value:+.6g}" if sign else f"{value:.6g}"
        return f"{value:+.6f}" if sign else f"{value:.6f}"

    return fmt


def build_report(db_folder, cases, outside, errors, solver, n_panels=None):
    """Assemble the full report text. Returns (text, counted)."""
    counted = {
        "cases": 0,
        "points": 0,
        "with_uncertainty": 0,
        "inside": 0,
        "synthetic_points": 0,
        "theory_points": 0,
    }
    n_synthetic = 0
    n_theory = 0
    parts = [
        "# Ventorum validation report",
        "",
        f"Generated by `validation/run_validation.py` on {datetime.date.today().isoformat()}. "
        f"Database: `{db_folder}`. Solver: `{solver}` ({solver_settings(solver, n_panels).n_panels} panels per semi-span). "
        f"Free-stream speed follows the case Mach number with {SPEED_OF_SOUND_M_S:g} m/s "
        f"for the speed of sound (15 C, ISA sea level); coefficients do not depend on it. "
        + ("CD is CDi: the solver `panel3d` has no profile drag here." if resolve_solver_type(solver) == "panel3d"
           else "CD uses CD_total (with profile drag when the geometry gives cd0, else CDi)."),
        "",
    ]
    theory_cases = [case for case in cases if case.source_type == "theory"]
    for case in cases:
        if case.source_type == "theory":
            continue  # theory cases are shown in their own section below
        if not case.synthetic:
            counted["cases"] += 1
        else:
            n_synthetic += 1
        parts.append(case_section(case, solver, counted, n_panels=n_panels))
    if theory_cases:
        parts += ["## Theory cases (verification, not counted)", ""]
        for case in theory_cases:
            if case.synthetic:
                n_synthetic += 1
            n_theory += 1
            parts.append(case_section(case, solver, counted, heading="###", n_panels=n_panels))
    parts += [
        "## Summary",
        "",
        f"Reference points counted: {counted['points']} "
        f"({counted['inside']} of {counted['with_uncertainty']} with uncertainty inside it). "
        f"Cases counted: {counted['cases']}. Synthetic cases shown: {n_synthetic} "
        f"({counted['synthetic_points']} points, not counted). "
        f"Theory cases shown: {n_theory} ({counted['theory_points']} points, not counted).",
        "",
    ]
    if outside:
        parts += ["## Outside the envelope (not run)", ""]
        parts += [
            table(
                ["case", "mach", "reason"],
                [
                    [c.id, f"{c.mach:g}", f"Mach above {MACH_LIMIT:g} (outside the envelope), not run"]
                    for c in outside
                ],
            )
            + "\n"
        ]
        parts += [""]
    if errors:
        parts += ["## Files that could not be read", ""]
        parts += [table(["file", "error"], [[f, m] for f, m in errors]), ""]
    return "\n".join(parts) + "\n", counted


def main(argv=None):
    """Run the validation and write the report. Returns the report path."""
    parser = argparse.ArgumentParser(description="Run the Markdown reference cases and write a report.")
    parser.add_argument("--db", default=os.environ.get("VENTORUM_REFERENCE_DB"),
                        help="Folder with the <case-id>.md files (or VENTORUM_REFERENCE_DB).")
    parser.add_argument("--out", required=True, help="Output report path (outside the repository).")
    parser.add_argument("--solver", default="vlm", choices=list(SOLVERS), help="Solver to run.")
    parser.add_argument("--panels", type=int, default=N_PANELS, metavar="N",
                        help="Panels per semi-span of all cases (default %(default)s).")
    args = parser.parse_args(argv)
    if args.panels < 1:
        parser.error("--panels must be at least 1.")
    if not args.db:
        parser.error("no database folder: give --db or set VENTORUM_REFERENCE_DB.")
    db_folder = Path(args.db)
    if not db_folder.is_dir():
        parser.error(f"database folder {db_folder} does not exist.")
    out = Path(args.out)
    try:
        if out.resolve() == ROOT or ROOT in out.resolve().parents:
            print(f"Warning: output path {out} is inside the repository folder.", file=sys.stderr)
    except OSError:
        pass

    cases, outside, errors = [], [], []
    for path in case_files(db_folder):
        try:
            case = load_case(path)
        except ReferenceError as exc:
            errors.append((path.name, str(exc)))
            continue
        if case.in_envelope:
            cases.append(case)
        else:
            outside.append(case)

    text, _ = build_report(db_folder, cases, outside, errors, args.solver, args.panels)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(str(out))
    return out


if __name__ == "__main__":
    main()
