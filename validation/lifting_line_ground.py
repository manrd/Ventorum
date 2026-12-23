# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Compare the ground lift increment of the lifting lines and of the vortex lattice.

Run from the repository root::

    python validation/lifting_line_ground.py

The numerical lifting lines (``solver_type="linear"`` and ``"nonlinear"``)
have one horseshoe per strip. One horseshoe does not follow the chordwise
variation of the image flow. The solvers are refused below ``h_min/c = 1``
and give a note below ``h_min/c = 2``. The script measures the lift
difference that the note states. It extends the verification case V7
(``validation/run_verification.py``) to other aspect ratios, taper ratios,
angles of attack and to the nonlinear solver.

Cases
-----
* Geometry: unswept wings (straight quarter-chord line) without twist and
  camber. The root chord is 1 m. The quarter-chord line is the y axis, and
  the reference point is the origin.
* Height: ``h_min`` [m] is the smallest clearance of the lattice, here at the
  root trailing edge. ``c`` is the root chord, the largest physical chord.
  All solvers have the same height. The lowest height is a round-off margin
  above the limit of the lifting lines.
* Difference, in per cent of the free-air CL of the lattice::

      100 * (dCL_line - dCL_lattice) / CL_lattice(free air)

  with ``dCL = CL(h) - CL(free air)`` of each solver. A positive value means
  that the lifting line gives the larger ground increment.
* Height centre: ``x_h = -dCm/dCL`` between two neighbouring heights at
  constant angle of attack, in reference chords aft of the quarter chord. A
  lifting line keeps the section lift at the quarter chord, so its ``x_h`` is
  zero. The lattice moves the lift aft near the ground.
* Irodov margin: ``(x_alpha - x_h) / c`` of ``ventorum.height_derivatives``
  for a straight wing, a swept wing and a straight wing with a tail. The
  missing shift of the lift makes the margin of the lifting lines larger in
  these cases.
* Mesh: the same strips per semi-span for all solvers, and chordwise panels
  for the lattice only. The lifting lines use the default section points.
* Device: the CPU. The script restores the device setting.

``main`` compares the values of the notes
(``ventorum.solvers.lattice_base``) with the measurement and returns a
nonzero status when they differ.

The lifting lines solve the system of W. F. Phillips and D. O. Snyder,
"Modern adaptation of Prandtl's classic lifting-line theory", Journal of
Aircraft 37(4), 2000, pp. 662-670. The nonlinear line takes the section lift
at the local speed (``ventorum.aero.section_speed``).
"""

from __future__ import annotations

import itertools
import math
import warnings

import ventorum as vt
from ventorum.solvers import lattice_base

#: Aspect ratios [-].
AR_VALUES = (4.0, 8.0, 16.0)
#: Tip chord over root chord [-].
TAPER_VALUES = (1.0, 0.5)
#: Angles of attack [deg].
ALPHA_VALUES_DEG = (2.0, 4.0, 8.0)
#: Smallest clearance over the root chord [-], from the refusal limit to the end of the note.
GAP_RATIOS = (lattice_base.LLT_GE_MIN_H_OVER_C, 1.25, 1.5, lattice_base.LLT_GE_WARN_H_OVER_C)
#: Lifting lines measured.
SOLVERS = ("linear", "nonlinear")
#: Strips per semi-span of all solvers and chordwise panels of the lattice [-].
MESH = (32, 8)
#: Wings of the Irodov margin: name, quarter-chord sweep [deg] and distance of the tail [m] (None is no tail).
MARGIN_WINGS = (("Straight wing", 0.0, None), ("Swept wing", 30.0, None), ("Straight wing with a tail", 0.0, 4.0))
#: Smallest clearance over the root chord [-] of the Irodov margin, below and above the note of the lifting lines.
MARGIN_GAPS = (1.2, 1.6, 2.5)
#: Aspect ratio [-], angle of attack [deg] and mesh of the Irodov margin.
MARGIN_AR, MARGIN_ALPHA_DEG, MARGIN_MESH = 8.0, 4.0, (16, 8)
#: Aspect ratio [-] and chord [m] of the tail.
TAIL_AR, TAIL_CHORD = 4.0, 0.6
#: Free-stream speed [m/s].
V_INF = 30.0
#: Round-off margin of the height [-], so that the lowest height is not refused.
_MARGIN = 1.0e-9


def make_aircraft(ar: float, taper: float, airfoil: vt.LinearAirfoil | None = None,
                  shape: str | None = None) -> vt.Aircraft:
    """Return an unswept wing with a root chord of 1 m.

    Parameters
    ----------
    ar : float
        Aspect ratio [-].
    taper : float
        Tip chord over root chord [-].
    airfoil : LinearAirfoil or None, optional
        Section of the wing. None is a linear section without camber.
    shape : str or None, optional
        Shape that gives the vortex lattice its mean line (for example
        ``"4402"``). None turns the normal of the lattice by the zero-lift
        angle of the section.

    Returns
    -------
    vt.Aircraft
        Aircraft with the wing and its computed reference values.
    """
    semi_span = 0.25 * float(ar) * (1.0 + float(taper))
    section = {} if airfoil is None else {"airfoil": airfoil}
    wing = vt.LiftingSurface(semi_span=semi_span, sections=[
        vt.WingSection(eta, chord, x_le=-0.25 * chord, shape=shape, **section)
        for eta, chord in ((0.0, 1.0), (1.0, float(taper)))
    ])
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    return aircraft


def _solve(aircraft: vt.Aircraft, solver: str, alpha: float, h: float | None,
           mesh: tuple[int, int]) -> vt.SolverResult:
    """Solve one case: angle of attack [rad], height [m] of the quarter-chord line (None is free air)."""
    n_panels, n_chord = mesh
    settings = vt.SolverSettings(solver_type=solver, n_panels=n_panels, n_chord=n_chord if solver == "vlm" else None)
    return vt.analyze(aircraft, vt.FlightCondition(V_inf=V_INF, alpha=alpha, h=h), settings)


def measure(ar_values: tuple[float, ...] = AR_VALUES, taper_values: tuple[float, ...] = TAPER_VALUES,
            alphas_deg: tuple[float, ...] = ALPHA_VALUES_DEG, gaps: tuple[float, ...] = GAP_RATIOS,
            mesh: tuple[int, int] = MESH, airfoil: vt.LinearAirfoil | None = None,
            shape: str | None = None) -> list[dict]:
    """Return one row per wing, angle of attack and height.

    Parameters
    ----------
    ar_values, taper_values : tuple of float, optional
        Aspect ratios and taper ratios [-].
    alphas_deg : tuple of float, optional
        Angles of attack [deg].
    gaps : tuple of float, optional
        Smallest clearance over the root chord [-].
    mesh : tuple of (int, int), optional
        Strips per semi-span and chordwise panels of the lattice [-].
    airfoil, shape : optional
        Section and mean line of the wings (see :func:`make_aircraft`). The
        default is a section without camber, as in the notes.

    Returns
    -------
    list of dict
        The keys ``ar``, ``taper``, ``alpha_deg`` and ``gap`` give the case.
        ``lattice_cl`` [-] is the free-air CL of the lattice, and
        ``lattice_increment`` [%] is its ground increment. ``linear`` and
        ``nonlinear`` [%] are the differences of the two lifting lines. All
        percentages are relative to ``lattice_cl``. ``cl`` and ``cm`` [-]
        hold the CL and the Cm about the quarter chord near the ground, per
        solver. ``device`` is the device of the solves.
    """
    rows = []
    previous = vt.gpu.get_device()
    vt.gpu.set_device("cpu")
    try:
        with warnings.catch_warnings():
            # The notes of the lifting lines are the subject of the script.
            warnings.simplefilter("ignore", RuntimeWarning)
            for ar, taper, alpha_deg in itertools.product(ar_values, taper_values, alphas_deg):
                aircraft, alpha = make_aircraft(ar, taper, airfoil, shape), math.radians(alpha_deg)
                free = {name: _solve(aircraft, name, alpha, None, mesh).totals.CL for name in ("vlm", *SOLVERS)}
                for gap in gaps:
                    clearance = gap * (1.0 + _MARGIN)
                    # The root trailing edge is 0.75 m aft of the reference point.
                    h = clearance + 0.75 * math.sin(alpha)
                    increment, devices, cl, cm = {}, set(), {}, {}
                    for name in free:
                        result = _solve(aircraft, name, alpha, h, mesh)
                        # The mean line of a shape ends at the chord line within the accuracy of its coordinates.
                        if not math.isclose(result.details["h_min"], clearance, rel_tol=0.0,
                                            abs_tol=1.0e-9 if shape is None else 1.0e-5):
                            raise RuntimeError(f"Height mismatch for {name}: expected {clearance!r} m, "
                                               f"got {result.details['h_min']!r} m.")
                        cl[name], cm[name] = float(result.totals.CL), float(result.totals.Cm)
                        increment[name] = 100.0 * (cl[name] - free[name]) / free["vlm"]
                        devices.add(result.details["dispatch"]["device"])
                    device, = devices
                    rows.append({
                        "ar": float(ar), "taper": float(taper), "alpha_deg": float(alpha_deg), "gap": float(gap),
                        "lattice_cl": float(free["vlm"]), "lattice_increment": increment["vlm"],
                        **{name: increment[name] - increment["vlm"] for name in SOLVERS},
                        "cl": cl, "cm": cm, "device": device,
                    })
    finally:
        vt.gpu.set_device(previous)
    return rows


def difference_range(rows: list[dict], solver: str) -> tuple[float, float]:
    """Return the smallest and the largest difference [%] of one lifting line in *rows*."""
    values = [row[solver] for row in rows]
    return min(values), max(values)


def height_centres(rows: list[dict], solver: str) -> list[float]:
    """Return ``x_h`` [% of the reference chord] of one solver, between neighbouring heights of each case.

    *solver* is ``"vlm"`` or a lifting line. A positive value is aft of the
    quarter chord.
    """
    pairs = zip(rows, rows[1:])
    return [-100.0 * (low["cm"][solver] - high["cm"][solver]) / (low["cl"][solver] - high["cl"][solver])
            for low, high in pairs if all(low[key] == high[key] for key in ("ar", "taper", "alpha_deg"))]


def irodov_margins(wings: tuple = MARGIN_WINGS, gaps: tuple[float, ...] = MARGIN_GAPS,
                   mesh: tuple[int, int] = MARGIN_MESH) -> list[dict]:
    """Return the Irodov margin of the three solvers, one row per wing and height.

    Parameters
    ----------
    wings : tuple, optional
        Entries (name, quarter-chord sweep [deg], distance of the tail [m]
        or None). The wing has the aspect ratio ``MARGIN_AR`` and a chord of
        1 m. The tail is in the plane of the wing.
    gaps : tuple of float, optional
        Smallest clearance over the root chord [-].
    mesh : tuple of (int, int), optional
        Strips per semi-span and chordwise panels of the lattice [-].

    Returns
    -------
    list of dict
        ``name`` and ``gap`` give the case. ``vlm``, ``linear`` and
        ``nonlinear`` are the margins [-] about the root quarter chord.
    """
    def surface(name, ar, chord, x_qc, sweep_deg=0.0):
        semi_span = 0.5 * ar * chord
        tip = x_qc + semi_span * math.tan(math.radians(sweep_deg))
        return vt.LiftingSurface(name=name, semi_span=semi_span, sections=[
            vt.WingSection(eta, chord, x_le=x - 0.25 * chord) for eta, x in ((0.0, x_qc), (1.0, tip))])

    alpha = math.radians(MARGIN_ALPHA_DEG)
    n_panels, n_chord = mesh
    rows = []
    previous = vt.gpu.get_device()
    vt.gpu.set_device("cpu")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for (name, sweep_deg, tail), gap in itertools.product(wings, gaps):
                surfaces = [surface("wing", MARGIN_AR, 1.0, 0.0, sweep_deg)]
                aft = surfaces[0].sections[-1].x_le + 1.0
                if tail is not None:
                    surfaces.append(surface("tail", TAIL_AR, TAIL_CHORD, tail))
                    aft = tail + 0.75 * TAIL_CHORD
                # The lowest point is the most aft trailing edge.
                condition = vt.FlightCondition(V_inf=V_INF, alpha=alpha, h=gap + aft * math.sin(alpha))
                row = {"name": name, "gap": float(gap)}
                for solver in ("vlm", *SOLVERS):
                    settings = vt.SolverSettings(solver_type=solver, n_panels=n_panels,
                                                 n_chord=n_chord if solver == "vlm" else None)
                    result = vt.height_derivatives(vt.Aircraft(surfaces=surfaces), condition, settings)
                    if not math.isclose(result.h_min_m, gap, rel_tol=0.0, abs_tol=1.0e-9):
                        raise RuntimeError(f"Height mismatch for {name}: expected {gap!r} m, got {result.h_min_m!r} m.")
                    row[solver] = float(result.irodov["margin"])
                rows.append(row)
    finally:
        vt.gpu.set_device(previous)
    return rows


def margin_excess(rows: list[dict]) -> tuple[float, float]:
    """Return the smallest and the largest margin of a lifting line minus that of the lattice [-]."""
    values = [row[solver] - row["vlm"] for row in rows for solver in SOLVERS]
    return min(values), max(values)


def margin_table(rows: list[dict]) -> str:
    """Return the Irodov margins as a Markdown table."""
    lines = ["| Wing | h_min/c | Vortex lattice | Linear solver | Nonlinear solver |", "| --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {row['name']} | {row['gap']:g} | " + " | ".join(
        f"{round(row[solver], 3) + 0.0:.3f}" for solver in ("vlm", *SOLVERS)) + " |" for row in rows]
    return "\n".join(lines)


def stated_values(rows: list[dict]) -> dict[str, float]:
    """Return the values [% of CL] for the notes of the two lifting lines.

    Each value is the largest magnitude, rounded up to 0.1 %.
    """
    return {solver: math.ceil(10.0 * max(map(abs, difference_range(rows, solver)))) / 10.0 for solver in SOLVERS}


def summary_table(rows: list[dict]) -> str:
    """Return the range of the difference per height as a Markdown table."""
    lines = ["| h_min/c | Linear solver [% of CL] | Nonlinear solver [% of CL] |", "| ---: | ---: | ---: |"]
    for gap in sorted({row["gap"] for row in rows}):
        at_gap = [row for row in rows if row["gap"] == gap]
        cells = [" to ".join(f"{value:+.2f}" for value in difference_range(at_gap, solver)) for solver in SOLVERS]
        lines.append(f"| {gap:g} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    """Print all cases and the ranges, and check the values of the notes."""
    print("ventorum:", vt.__file__)
    print(f"Mesh: {MESH[0]} strips per semi-span, {MESH[1]} chordwise panels of the lattice.")
    print()
    print("| AR | taper | alpha [deg] | h_min/c | CL free vlm | dCL vlm [% of CL] | linear - vlm [% of CL] "
          "| nonlinear - vlm [% of CL] |")
    print("|" + " ---: |" * 8)
    rows = measure()
    for row in rows:
        print(f"| {row['ar']:g} | {row['taper']:g} | {row['alpha_deg']:g} | {row['gap']:g} | {row['lattice_cl']:.4f} | "
              f"{row['lattice_increment']:+.2f} | {row['linear']:+.2f} | {row['nonlinear']:+.2f} |")
    print()
    print(summary_table(rows))
    print()
    print("Height centre aft of the quarter chord [% of the reference chord]: " + ", ".join(
        f"{name} {min(values) + 0.0:.1f} to {max(values) + 0.0:.1f}"
        for name, values in ((name, height_centres(rows, name)) for name in ("vlm", *SOLVERS))) + ".")
    print()
    print("Irodov margin (x_alpha - x_h) / c:")
    print(margin_table(irodov_margins()))
    print()
    stated, measured = lattice_base._LLT_GE_LIFT_DIFFERENCE_PERCENT, stated_values(rows)
    print(f"Values of the notes [% of CL]: {stated}. Measured: {measured}.")
    return int(stated != measured)


if __name__ == "__main__":
    raise SystemExit(main())
