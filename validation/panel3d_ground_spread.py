# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Measure the steady ground increment of the 3D panel method and the vortex lattice.

The script measures the steady ground increment ``CL(h) - CL(free air)`` of
the 3D panel solver (``solver_type="panel3d"``) and of the thin-surface
vortex lattice (``solver_type="vlm"``) on a rectangular NACA 0012 wing of
aspect ratio 4 and 8 at ``alpha = 4 deg``. It evaluates the gaps
``h/c = 1.0, 0.6, 0.45, 0.3, 0.2 and 0.12`` at two panel levels and prints
the relative difference per gap.

Case, reference point and height definition
-------------------------------------------
* Geometry: rectangular wing, chord ``c = 1 m``, semi-span ``b/2 = AR c / 2``,
  NACA 0012 section at the root and the tip. The leading edge is at ``x = 0``
  and the wing lies on the chord plane ``z = 0`` [m].
* Reference point: the aircraft moment reference point ``Aircraft.ref_point``
  (the origin ``(0, 0, 0)`` [m]). ``FlightCondition.h`` [m] is the height of
  this reference point above the ground plane. The ground plane is parallel
  to the free stream at ``alpha = 4 deg``, as :func:`ventorum.analyze` uses.
* Height definition: the gap ratio is ``h/c = h_min / c_max`` [-], the same
  ratio as the ``h_over_c`` input of the trust score. ``h_min`` [m] is the
  smallest clearance of the complete panel skin (3D panel method, full mesh
  nodes) or of the lattice nodes (vortex lattice) above the ground plane.
  ``c_max`` [m] is the largest physical chord. For each listed gap the
  script sets ``condition.h`` so that ``details["h_min"] / c_max`` equals
  that gap, and it checks the achieved ratio.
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
* The constants of the trust note (see :mod:`ventorum.core.trust`) use the
  stated mesh ``PANEL_GROUND_NOTE_MESH = (32, 32)`` and the gaps from 0.3 to
  0.12. The function :func:`note_spread` recomputes the range on that mesh;
  the slow test in ``tests/test_panel3d_ground_note.py`` checks it.
"""

from __future__ import annotations

import contextlib
import math

import ventorum as vt

#: Aspect ratios of the rectangular wing [-].
AR_VALUES = (4.0, 8.0)
#: Gaps h_min / c_max of the measurement [-].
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
#: Stated mesh of the trust-note constants: (n_panels, n_chord) [-].
PANEL_GROUND_NOTE_MESH = (32, 32)
#: Gaps of the trust-note range: the gaps at and below the 0.3 threshold [-].
PANEL_GROUND_NOTE_GAPS = tuple(gap for gap in GAP_RATIOS if gap <= 0.3)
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


def measure_solver(ar: float, solver: str, level: tuple[int, int],
                   alpha_deg: float = ALPHA_DEG, gaps: tuple[float, ...] = GAP_RATIOS) -> dict:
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
        Gap ratios ``h_min / c_max`` [-] to measure.

    Returns
    -------
    dict
        Dictionary with ``cl_free`` [-], ``h_offset`` [m] and ``gaps``: a
        dictionary per gap ratio with the reference height ``h_m`` [m], the
        achieved ratio ``h_min_over_c`` [-], the lift coefficient ``CL`` [-]
        and the ground increment ``increment`` [-] of CL.
    """
    alpha = math.radians(float(alpha_deg))
    aircraft = make_aircraft(ar)
    c_max = _max_chord(aircraft)
    cl_free = float(_solve(aircraft, solver, level, alpha, None).totals.CL)
    # The clearance is linear in condition.h: h_min(h) = h - h_offset.
    probe = _solve(aircraft, solver, level, alpha, _PROBE_H)
    h_offset = float(_PROBE_H) - float(probe.details["h_min"])
    measured = {}
    for gap in gaps:
        h = float(gap) * c_max + h_offset
        result = _solve(aircraft, solver, level, alpha, h)
        achieved = float(result.details["h_min"]) / c_max
        if not math.isclose(achieved, float(gap), rel_tol=0.0, abs_tol=1.0e-12):
            raise RuntimeError(
                f"Height definition mismatch for {solver}, AR {ar:g}, mesh {level}: "
                f"target h/c={gap:g}, achieved h_min/c_max={achieved!r}."
            )
        measured[float(gap)] = {
            "h_m": h,
            "h_min_over_c": achieved,
            "CL": float(result.totals.CL),
            "increment": float(result.totals.CL) - cl_free,
        }
    return {"cl_free": cl_free, "h_offset": h_offset, "gaps": measured}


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
    """Measure both solvers on one mesh level for all aspect ratios and gaps.

    Parameters
    ----------
    level : tuple of (int, int)
        Spanwise panels per semi-span and chordwise panels [-].
    ar_values : tuple of float, optional
        Aspect ratios of the wing [-].
    gaps : tuple of float, optional
        Gap ratios ``h_min / c_max`` [-] to measure.
    alpha_deg : float, optional
        Angle of attack [deg].

    Returns
    -------
    dict
        Dictionary with ``panel3d`` and ``vlm`` entries, each a dictionary
        of aspect ratio to the output of :func:`measure_solver`, and
        ``relative``: aspect ratio to gap ratio to the relative difference
        [%] of the ground increments.
    """
    data = {"panel3d": {}, "vlm": {}, "relative": {}}
    with _cpu_device():
        for ar in ar_values:
            for solver in SOLVERS:
                data[solver][float(ar)] = measure_solver(
                    float(ar), solver, level, alpha_deg=alpha_deg, gaps=gaps)
            data["relative"][float(ar)] = {
                float(gap): relative_difference(data["panel3d"][float(ar)],
                                                data["vlm"][float(ar)], gap)
                for gap in gaps
            }
    return data


def note_range_from_level(level_data: dict,
                          gaps: tuple[float, ...] = PANEL_GROUND_NOTE_GAPS) -> tuple[float, float]:
    """Return the low and high measured values [%] of the trust note.

    The values are positive percentages by which the 3D panel ground
    increment is below the vortex-lattice ground increment, over all aspect
    ratios and all given gaps of *level_data*.
    """
    below = [
        -level_data["relative"][ar][float(gap)]
        for ar in level_data["relative"]
        for gap in gaps
    ]
    return float(min(below)), float(max(below))


def note_spread(mesh: tuple[int, int] = PANEL_GROUND_NOTE_MESH,
                ar_values: tuple[float, ...] = AR_VALUES,
                gaps: tuple[float, ...] = PANEL_GROUND_NOTE_GAPS,
                alpha_deg: float = ALPHA_DEG) -> tuple[float, float]:
    """Recompute the trust-note range [%] on the stated mesh.

    Parameters
    ----------
    mesh : tuple of (int, int), optional
        Mesh level ``(n_panels, n_chord)`` [-]. The default is the stated
        mesh of the trust-note constants.
    ar_values : tuple of float, optional
        Aspect ratios of the wing [-].
    gaps : tuple of float, optional
        Gap ratios ``h_min / c_max`` [-] of the note range.
    alpha_deg : float, optional
        Angle of attack [deg].

    Returns
    -------
    tuple of float
        Low and high values [%] by which the panel increment is below the
        lattice increment.
    """
    data = measure_level(mesh, ar_values=ar_values, gaps=gaps, alpha_deg=alpha_deg)
    return note_range_from_level(data, gaps=gaps)


def _print_table(level: tuple[int, int], data: dict, gaps: tuple[float, ...]) -> None:
    """Print the measurement table of one mesh level."""
    n_panels, n_chord = level
    print()
    print(f"### Mesh level {n_panels} x {n_chord} (spanwise panels per semi-span x chordwise panels)")
    print()
    for ar in data["relative"]:
        print(f"Aspect ratio {ar:g}: free-air CL panel3d {data['panel3d'][ar]['cl_free']:.6f}, "
              f"vlm {data['vlm'][ar]['cl_free']:.6f}")
        print()
        print("| Gap h_min/c_max | h panel3d [m] | h vlm [m] | dCL panel3d [-] | dCL vlm [-] | Relative difference [%] |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: |")
        for gap in gaps:
            panel = data["panel3d"][ar]["gaps"][float(gap)]
            lattice = data["vlm"][ar]["gaps"][float(gap)]
            rel = data["relative"][ar][float(gap)]
            print(f"| {float(gap):g} | {panel['h_m']:.6f} | {lattice['h_m']:.6f} | "
                  f"{panel['increment']:+.6f} | {lattice['increment']:+.6f} | {rel:+.1f} |")
        print()


def main() -> None:
    """Measure both solvers at both panel levels and print the tables."""
    print(f"ventorum: {vt.__file__}")
    print()
    print("Rectangular NACA 0012 wing, AR 4 and 8, alpha 4 deg, V_inf 30 m/s, chord 1 m.")
    print("Reference point: Aircraft.ref_point (origin). FlightCondition.h is the height of the")
    print("reference point above the ground plane, which is parallel to the free stream.")
    print("Height definition: h_min / c_max, the same ratio as h_over_c of the trust score:")
    print("h_min is the smallest clearance of the full panel skin (panel3d) or of the lattice")
    print("nodes (vlm); c_max is the largest physical chord. Each solve sets h for that ratio.")
    print("Relative difference: 100 * (dCL_panel3d - dCL_vlm) / dCL_vlm, with dCL = CL(h) - CL(free air).")
    print("Meshes: 16 x 16 and 32 x 32 (spanwise panels per semi-span x chordwise panels).")
    print("panel3d: panel_backend='numba', float64 CPU, cosine chord spacing; vlm: float64 CPU,")
    print("uniform chord spacing. Both solvers use the default symmetry folding.")
    results = {}
    with _cpu_device():
        for level in PANEL_LEVELS:
            results[level] = measure_level(level)
            _print_table(level, results[level], GAP_RATIOS)
    low, high = note_range_from_level(results[PANEL_GROUND_NOTE_MESH], gaps=PANEL_GROUND_NOTE_GAPS)
    n_panels, n_chord = PANEL_GROUND_NOTE_MESH
    print(f"Trust-note range on the stated mesh {n_panels} x {n_chord} for gaps "
          f"{', '.join(f'{gap:g}' for gap in PANEL_GROUND_NOTE_GAPS)}:")
    print(f"the panel ground increment is {low:.1f} % to {high:.1f} % below the lattice ground increment.")


if __name__ == "__main__":
    main()
