# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Measure the steady ground increment of the 3D panel method and the vortex lattice.

The script measures the steady ground increment ``CL(h) - CL(free air)`` of
the 3D panel solver (``solver_type="panel3d"``) and of the thin-surface
vortex lattice (``solver_type="vlm"``) on a rectangular NACA 0012 wing of
aspect ratio 4 and 8 at ``alpha = 4 deg``. It evaluates the gaps
``h/c = 1.0, 0.6, 0.45, 0.3, 0.2 and 0.12`` at two panel levels and prints
the relative difference per gap.

The thickness of a real section reduces the lift in ground effect at all
heights (S. Tomotika, Z. Hasimoto and K. Urano, "The forces acting on an
aerofoil of approximate Joukowski type in a stream bounded by a plane wall",
Quarterly Journal of Mechanics and Applied Mathematics 4, 289-307, 1951;
C. Coulliette and A. Plotkin, "Aerofoil ground effect revisited", The
Aeronautical Journal 100, 1996). The thin solvers (vortex lattice and
lifting line) model the wing as a sheet without thickness. They over-predict
the ground lift gain of real thick sections at small clearance.

Case, reference point and height definitions
--------------------------------------------
* Geometry: rectangular wing, chord ``c = 1 m``, semi-span ``b/2 = AR c / 2``,
  NACA 0012 section at the root and the tip. The leading edge is at ``x = 0``
  and the wing lies on the chord plane ``z = 0`` [m].
* Reference point: the aircraft moment reference point ``Aircraft.ref_point``
  (the origin ``(0, 0, 0)`` [m]). ``FlightCondition.h`` [m] is the height of
  this reference point above the ground plane. The ground plane is parallel
  to the free stream at ``alpha = 4 deg``, as :func:`ventorum.analyze` uses.
* Height definitions: the script gives both height definitions and prints a
  separate table for each one.

  (a) ``min_clearance``: the same minimum clearance ``h_min / c_max`` [-].
  The lowest point of the complete panel skin (3D panel method, full mesh
  nodes) and the lowest point of the lattice sheet (vortex lattice) have the
  same height above the ground. This is the ratio ``h_over_c`` of the trust
  score. Because the lower skin of the thick section is the lowest point,
  the chord line (mid-surface) of the 3D panel wing sits higher above the
  ground than the lattice sheet at the same minimum clearance.

  (b) ``chord_line``: the same chord-line height ``h_ch / c_max`` [-]. The
  panel chord line lies at the height of the lattice sheet (both wings use
  the same reference height ``h``). The NACA 0012 section has no camber, so
  the lattice sheet lies on the chord plane. The skin of the panel wing is
  then closer to the ground than the lattice sheet.

  ``h_min`` [m] is the smallest clearance of the complete panel skin or of
  the lattice nodes above the ground plane. ``c_max`` [m] is the largest
  physical chord. For each listed gap the script sets ``condition.h`` for
  the selected definition, and it checks the achieved clearance ratio.
* Meshes: two levels, each given as ``(n_panels, n_chord)``: level 1 is
  ``(16, 16)`` and level 2 is ``(32, 32)``. ``n_panels`` is the spanwise
  panel count per semi-span and ``n_chord`` the chordwise panel count.
  Both solvers use their default spacings: cosine chordwise spacing for the
  3D panel method (``panel_chord_spacing="cosine"``) and uniform chordwise
  spacing for the vortex lattice (``chord_spacing="uniform"``). The 3D panel
  backend is ``"numba"`` in float64 on the CPU; the vortex lattice runs on
  the CPU in float64 (the script saves and restores the device setting).
* Relative difference::

      rel(h) = 100 * (dCL_panel(h) - dCL_lattice(h)) / dCL_lattice(h) [%]

  where ``dCL(h) = CL(h) - CL(free air)`` is the ground increment at the
  same mesh and solver. A negative value means that the panel ground
  increment is smaller than the vortex-lattice ground increment.
* The summary for the documentation uses the main mesh
  ``SUMMARY_MESH = (32, 32)`` and the gaps from 0.3 to 0.12.
"""

from __future__ import annotations

import contextlib
import math

import ventorum as vt

#: Aspect ratios of the rectangular wing [-].
AR_VALUES = (4.0, 8.0)
#: Gaps of the measurement [-].
GAP_RATIOS = (1.0, 0.6, 0.45, 0.3, 0.2, 0.12)
#: Angle of attack [deg].
ALPHA_DEG = 4.0
#: Free-stream speed [m/s].
V_INF = 30.0
#: Wing chord [m].
CHORD = 1.0
#: Panel levels (n_panels per semi-span, n_chord) [-].
PANEL_LEVELS = ((16, 16), (32, 32))
#: Solvers measured [-].
SOLVERS = ("panel3d", "vlm")
#: Height definitions of the two tables.
HEIGHT_DEFINITIONS = ("min_clearance", "chord_line")
#: Main mesh of the summary: (n_panels, n_chord) [-].
SUMMARY_MESH = (32, 32)
#: Gaps of the summary range [-].
SUMMARY_GAPS = (0.3, 0.2, 0.12)
#: Height [m] of the probe solve that gives the offset between h and h_min.
_PROBE_H = 2.0 * max(GAP_RATIOS) * CHORD


@contextlib.contextmanager
def _cpu_device():
    """Run the block on the CPU and restore the device setting after it."""
    previous = vt.gpu.get_device()
    vt.gpu.set_device("cpu")
    try:
        yield
    finally:
        vt.gpu.set_device(previous)


def make_aircraft(ar: float) -> vt.Aircraft:
    """Return the rectangular NACA 0012 aircraft of aspect ratio *ar*.

    Parameters
    ----------
    ar : float
        Aspect ratio of the wing [-].

    Returns
    -------
    vt.Aircraft
        Aircraft with one rectangular wing of chord 1 m and the computed
        reference values.
    """
    semi_span = 0.5 * float(ar) * CHORD
    wing = vt.LiftingSurface(
        name=f"Rectangular AR {ar:g}",
        semi_span=semi_span,
        sections=[
            vt.WingSection(y_frac=0.0, chord=CHORD, shape="0012"),
            vt.WingSection(y_frac=1.0, chord=CHORD, shape="0012"),
        ],
    )
    aircraft = vt.Aircraft(name=f"Wing AR {ar:g}", surfaces=[wing])
    aircraft.compute_reference_values()
    return aircraft


def _settings(solver: str, level: tuple[int, int]) -> vt.SolverSettings:
    """Return the solver settings of one solver and panel level.

    Parameters
    ----------
    solver : str
        Solver name: ``"panel3d"`` or ``"vlm"``.
    level : tuple of (int, int)
        Spanwise panels per semi-span and chordwise panels [-].

    Returns
    -------
    vt.SolverSettings
        Solver settings with the stated mesh counts.
    """
    n_panels, n_chord = level
    return vt.SolverSettings(
        solver_type=solver,
        n_panels=int(n_panels),
        n_chord=int(n_chord),
        panel_backend="numba" if solver == "panel3d" else "auto",
    )


def _solve(aircraft: vt.Aircraft, solver: str, level: tuple[int, int],
           alpha: float, h: float | None) -> vt.SolverResult:
    """Solve one condition on the given mesh.

    Parameters
    ----------
    aircraft : vt.Aircraft
        Aircraft geometry.
    solver : str
        Solver name: ``"panel3d"`` or ``"vlm"``.
    level : tuple of (int, int)
        Spanwise panels per semi-span and chordwise panels [-].
    alpha : float
        Angle of attack [rad].
    h : float or None
        Height of the reference point above the ground plane [m], or None
        for free air.

    Returns
    -------
    vt.SolverResult
        Solver result of the case.
    """
    condition = vt.FlightCondition(V_inf=V_INF, alpha=alpha, h=h)
    return vt.analyze(aircraft, condition, _settings(solver, level))


def _max_chord(aircraft: vt.Aircraft) -> float:
    """Return the largest physical chord [m] of the aircraft."""
    return max(float(section.chord) for surface in aircraft.surfaces for section in surface.sections)


def _chord_line_offset(alpha: float) -> float:
    """Return the height [m] of the chord plane below the reference point.

    The reference point is the leading edge of the chord plane at ``z = 0``.
    The ground normal has the body-x component ``-sin(alpha)``, so the
    trailing edge of the chord line is lower than the reference point by
    ``CHORD * sin(alpha)`` [m] for a positive angle of attack *alpha* [rad].
    """
    return float(CHORD * math.sin(float(alpha)))


def _measure_base(ar: float, solver: str, level: tuple[int, int],
                  alpha: float) -> tuple[vt.Aircraft, float, float, float]:
    """Return the geometry, chord, free-air CL and height offset of one solver.

    Parameters
    ----------
    ar : float
        Aspect ratio of the wing [-].
    solver : str
        Solver name: ``"panel3d"`` or ``"vlm"``.
    level : tuple of (int, int)
        Spanwise panels per semi-span and chordwise panels [-].
    alpha : float
        Angle of attack [rad].

    Returns
    -------
    tuple
        Aircraft, largest chord [m], free-air lift coefficient [-] and the
        offset ``h - h_min`` [m] between the reference point height and the
        smallest clearance.
    """
    aircraft = make_aircraft(ar)
    c_max = _max_chord(aircraft)
    cl_free = float(_solve(aircraft, solver, level, alpha, None).totals.CL)
    # The clearance is linear in condition.h: h_min(h) = h - h_offset.
    probe = _solve(aircraft, solver, level, alpha, _PROBE_H)
    h_offset = float(_PROBE_H) - float(probe.details["h_min"])
    return aircraft, c_max, cl_free, h_offset


def _measure_from_base(aircraft: vt.Aircraft, solver: str, level: tuple[int, int],
                       alpha: float, c_max: float, cl_free: float, h_offset: float,
                       gaps: tuple[float, ...], height_definition: str) -> dict:
    """Measure the gaps of one solver with the already computed base values."""
    chord_offset = _chord_line_offset(alpha)
    measured = {}
    for gap in gaps:
        if height_definition == "min_clearance":
            h = float(gap) * c_max + h_offset
        else:
            h = float(gap) * c_max + chord_offset
        result = _solve(aircraft, solver, level, alpha, h)
        achieved = float(result.details["h_min"]) / c_max
        chord_ratio = (h - chord_offset) / c_max
        if height_definition == "min_clearance":
            if not math.isclose(achieved, float(gap), rel_tol=0.0, abs_tol=1.0e-12):
                raise RuntimeError(
                    f"Height definition mismatch for {solver}, AR {aircraft.name}, mesh {level}: "
                    f"target h_min/c_max={gap:g}, achieved h_min/c_max={achieved!r}."
                )
        else:
            expected = float(gap) + (chord_offset - h_offset) / c_max
            if not math.isclose(achieved, expected, rel_tol=0.0, abs_tol=1.0e-12):
                raise RuntimeError(
                    f"Chord-line height mismatch for {solver}, AR {aircraft.name}, mesh {level}: "
                    f"expected h_min/c_max={expected!r}, achieved h_min/c_max={achieved!r}."
                )
            if not math.isclose(chord_ratio, float(gap), rel_tol=0.0, abs_tol=1.0e-12):
                raise RuntimeError(
                    f"Chord-line height mismatch for {solver}, AR {aircraft.name}, mesh {level}: "
                    f"target h_ch/c_max={gap:g}, achieved h_ch/c_max={chord_ratio!r}."
                )
        measured[float(gap)] = {
            "h_m": h,
            "h_min_over_c": achieved,
            "h_chord_over_c": chord_ratio,
            "CL": float(result.totals.CL),
            "increment": float(result.totals.CL) - cl_free,
        }
    return {
        "height_definition": height_definition,
        "cl_free": cl_free,
        "h_offset": h_offset,
        "gaps": measured,
    }


def measure_solver(ar: float, solver: str, level: tuple[int, int],
                   alpha_deg: float = ALPHA_DEG, gaps: tuple[float, ...] = GAP_RATIOS,
                   height_definition: str = "min_clearance") -> dict:
    """Measure the ground increment of one solver, aspect ratio and mesh level.

    Parameters
    ----------
    ar : float
        Aspect ratio of the wing [-].
    solver : str
        Solver name: ``"panel3d"`` or ``"vlm"``.
    level : tuple of (int, int)
        Spanwise panels per semi-span and chordwise panels [-].
    alpha_deg : float, optional
        Angle of attack [deg].
    gaps : tuple of float, optional
        Gap ratios ``h_min / c_max`` [-] for ``height_definition="min_clearance"``,
        or chord-line ratios ``h_ch / c_max`` [-] for
        ``height_definition="chord_line"``.
    height_definition : str, optional
        Height definition: ``"min_clearance"`` (the same minimum clearance
        of the panel skin and of the lattice sheet) or ``"chord_line"``
        (the panel chord line at the height of the lattice sheet).

    Returns
    -------
    dict
        Dictionary with ``height_definition``, ``cl_free`` [-], ``h_offset``
        [m] and ``gaps``: a dictionary per gap ratio with the reference
        height ``h_m`` [m], the achieved ratios ``h_min_over_c`` [-] and
        ``h_chord_over_c`` [-], the lift coefficient ``CL`` [-] and the
        ground increment ``increment`` [-] of CL.
    """
    if height_definition not in HEIGHT_DEFINITIONS:
        raise ValueError(
            f"Unknown height_definition {height_definition!r}. "
            f"Expected one of {', '.join(HEIGHT_DEFINITIONS)}."
        )
    alpha = math.radians(float(alpha_deg))
    with _cpu_device():
        aircraft, c_max, cl_free, h_offset = _measure_base(ar, solver, level, alpha)
        return _measure_from_base(aircraft, solver, level, alpha, c_max, cl_free,
                                  h_offset, gaps, height_definition)


def relative_difference(panel: dict, lattice: dict, gap: float) -> float:
    """Return the relative difference [%] of the two ground increments.

    The difference is ``100 * (dCL_panel - dCL_lattice) / dCL_lattice``,
    with the ground increments from :func:`measure_solver`.
    """
    panel_inc = panel["gaps"][float(gap)]["increment"]
    lattice_inc = lattice["gaps"][float(gap)]["increment"]
    return 100.0 * (panel_inc - lattice_inc) / lattice_inc


def measure_level(level: tuple[int, int], ar_values: tuple[float, ...] = AR_VALUES,
                  gaps: tuple[float, ...] = GAP_RATIOS,
                  alpha_deg: float = ALPHA_DEG) -> dict:
    """Measure both solvers at both height definitions on one mesh level.

    Parameters
    ----------
    level : tuple of (int, int)
        Spanwise panels per semi-span and chordwise panels [-].
    ar_values : tuple of float, optional
        Aspect ratios of the wing [-].
    gaps : tuple of float, optional
        Gap ratios of both height definitions [-].
    alpha_deg : float, optional
        Angle of attack [deg].

    Returns
    -------
    dict
        Dictionary with one entry per key of :data:`HEIGHT_DEFINITIONS`. Each
        entry has ``panel3d`` and ``vlm`` dictionaries of aspect ratio to the
        output of :func:`measure_solver`, and ``relative``: aspect ratio to
        gap ratio to the relative difference [%] of the ground increments.
    """
    alpha = math.radians(float(alpha_deg))
    data = {definition: {"panel3d": {}, "vlm": {}, "relative": {}}
            for definition in HEIGHT_DEFINITIONS}
    with _cpu_device():
        for ar in ar_values:
            bases = {}
            for solver in SOLVERS:
                bases[solver] = _measure_base(float(ar), solver, level, alpha)
            for definition in HEIGHT_DEFINITIONS:
                for solver in SOLVERS:
                    aircraft, c_max, cl_free, h_offset = bases[solver]
                    data[definition][solver][float(ar)] = _measure_from_base(
                        aircraft, solver, level, alpha, c_max, cl_free, h_offset,
                        gaps, definition)
                data[definition]["relative"][float(ar)] = {
                    float(gap): relative_difference(data[definition]["panel3d"][float(ar)],
                                                    data[definition]["vlm"][float(ar)], gap)
                    for gap in gaps
                }
    return data


def below_range(definition_data: dict, gaps: tuple[float, ...] = SUMMARY_GAPS) -> tuple[float, float]:
    """Return the low and high values [%] below the lattice increment.

    The values are positive percentages by which the 3D panel ground
    increment is below the vortex-lattice ground increment, over all aspect
    ratios and all given gaps of one height definition of *definition_data*
    (one entry of the output of :func:`measure_level`).
    """
    below = [
        -definition_data["relative"][ar][float(gap)]
        for ar in definition_data["relative"]
        for gap in gaps
    ]
    return float(min(below)), float(max(below))


def _print_table(level: tuple[int, int], data: dict, gaps: tuple[float, ...],
                 height_definition: str) -> None:
    """Print the measurement table of one mesh level and height definition."""
    if height_definition not in HEIGHT_DEFINITIONS:
        raise ValueError(
            f"Unknown height_definition {height_definition!r}. "
            f"Expected one of {', '.join(HEIGHT_DEFINITIONS)}."
        )
    n_panels, n_chord = level
    print()
    print(f"### Mesh level {n_panels} x {n_chord} (spanwise panels per semi-span x chordwise panels)")
    if height_definition == "min_clearance":
        print("Height definition: (a) same minimum clearance h_min/c_max of the lowest point")
        print("of the panel skin and of the lattice sheet (the trust-score definition).")
    else:
        print("Height definition: (b) same chord-line height h_chord/c_max (the panel chord line")
        print("at the height of the lattice sheet).")
    print()
    for ar in data["relative"]:
        print(f"Aspect ratio {ar:g}: free-air CL panel3d {data['panel3d'][ar]['cl_free']:.6f}, "
              f"vlm {data['vlm'][ar]['cl_free']:.6f}")
        print()
        if height_definition == "min_clearance":
            print("| Gap h_min/c_max (both) | h panel3d [m] | h vlm [m] | h_chord/c_max panel3d "
                  "| dCL panel3d [-] | dCL vlm [-] | Relative difference [%] |")
            print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        else:
            print("| Gap h_chord/c_max (both) | h panel3d [m] | h vlm [m] | h_min/c_max panel3d "
                  "| h_min/c_max vlm | dCL panel3d [-] | dCL vlm [-] | Relative difference [%] |")
            print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for gap in gaps:
            panel = data["panel3d"][ar]["gaps"][float(gap)]
            lattice = data["vlm"][ar]["gaps"][float(gap)]
            rel = data["relative"][ar][float(gap)]
            if height_definition == "min_clearance":
                print(f"| {float(gap):g} | {panel['h_m']:.6f} | {lattice['h_m']:.6f} | "
                      f"{panel['h_chord_over_c']:.4f} | "
                      f"{panel['increment']:+.6f} | {lattice['increment']:+.6f} | {rel:+.1f} |")
            else:
                print(f"| {float(gap):g} | {panel['h_m']:.6f} | {lattice['h_m']:.6f} | "
                      f"{panel['h_min_over_c']:.4f} | {lattice['h_min_over_c']:.4f} | "
                      f"{panel['increment']:+.6f} | {lattice['increment']:+.6f} | {rel:+.1f} |")
        print()


def main() -> None:
    """Measure both solvers at both panel levels and both height definitions."""
    print(f"ventorum: {vt.__file__}")
    print()
    print("Rectangular NACA 0012 wing, AR 4 and 8, alpha 4 deg, V_inf 30 m/s, chord 1 m.")
    print("Reference point: Aircraft.ref_point (origin). FlightCondition.h is the height of the")
    print("reference point above the ground plane, which is parallel to the free stream.")
    print("Height definitions: each table names its definition.")
    print("(a) same minimum clearance h_min/c_max: lowest point of the panel skin and of the")
    print("lattice sheet at the same height (the trust-score definition).")
    print("(b) same chord-line height h_chord/c_max: the panel chord line at the height of the")
    print("lattice sheet. The NACA 0012 section has no camber, so the lattice sheet lies on the")
    print("chord plane.")
    print("Relative difference: 100 * (dCL_panel3d - dCL_vlm) / dCL_vlm, with dCL = CL(h) - CL(free air).")
    print("Meshes: 16 x 16 and 32 x 32 (spanwise panels per semi-span x chordwise panels).")
    print("panel3d: panel_backend='numba', float64 CPU, cosine chord spacing; vlm: float64 CPU,")
    print("uniform chord spacing. Both solvers use the default symmetry folding.")
    results = {}
    for level in PANEL_LEVELS:
        results[level] = measure_level(level)
        for definition in HEIGHT_DEFINITIONS:
            _print_table(level, results[level][definition], GAP_RATIOS, definition)
    summary = results[SUMMARY_MESH]
    print("Summary on the main mesh "
          f"{SUMMARY_MESH[0]} x {SUMMARY_MESH[1]} for gaps "
          f"{', '.join(f'{gap:g}' for gap in SUMMARY_GAPS)}, "
          f"AR {', '.join(f'{ar:g}' for ar in AR_VALUES)}:")
    for definition, label in (("min_clearance", "(a) same minimum clearance"),
                              ("chord_line", "(b) same chord-line height")):
        low, high = below_range(summary[definition], gaps=SUMMARY_GAPS)
        print(f"under {label}: the panel ground increment is {low:.1f} % to {high:.1f} % "
              "below the lattice ground increment.")


if __name__ == "__main__":
    main()
