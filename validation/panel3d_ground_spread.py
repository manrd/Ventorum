# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Compare the ground lift gain of the 3D panel method and of the vortex lattice.

Run from the repository root::

    python validation/panel3d_ground_spread.py

The vortex lattice (``solver_type="vlm"``) models the wing as a sheet
without thickness. The 3D panel method (``solver_type="panel3d"``) includes
the section thickness. The script measures the steady ground increment
``dCL = CL(h) - CL(free air)`` of both methods on rectangular NACA 0012
wings of aspect ratio 4 and 8. The angles of attack of 2, 4 and 8 deg give
three lift coefficients. Each table gives the free-air CL of both methods.

Near the ground, section thickness adds speed in the gap below the wing and
lowers the pressure on the lower surface. A sheet does not show this effect.
At small clearance and low lift coefficient, the vortex lattice therefore
gives a larger ground increment than the 3D panel method. The difference
decreases when the lift coefficient increases. The control case is a wing
with the NACA 0001 section, which is almost a sheet. Wind-tunnel tests of
thick wings show a loss of lift very near the ground at low angle of attack
(the first source below). Two-dimensional theory also gives less ground lift
for a thicker section:

* J. W. Paulson, Jr. and S. O. Kjelgaard, "An experimental and theoretical
  investigation of thick wings at various sweep angles in and out of ground
  effect", NASA TP-2068, 1982, https://ntrs.nasa.gov/citations/19830001746.
* S. Tomotika, Z. Hasimoto and K. Urano, "The forces acting on an aerofoil
  of approximate Joukowski type in a stream bounded by a plane wall",
  Quarterly Journal of Mechanics and Applied Mathematics 4, 1951,
  pp. 289-307.
* C. Coulliette and A. Plotkin, "Aerofoil ground effect revisited", The
  Aeronautical Journal 100, 1996, pp. 65-74.

Both methods are inviscid. The script compares two models. It does not
compare a model with a measurement. Neither method models the viscous flow in
the gap, so neither gives the true lift near the ground.

Case, reference point and height definitions
--------------------------------------------
* Geometry: rectangular wing, chord ``c = 1 m``, semi-span ``b/2 = AR c / 2``,
  one symmetric section. The leading edge is at ``x = 0`` and the chord
  plane is ``z = 0`` [m]. The lattice sheet is the chord plane.
* Reference point: the aircraft moment reference point ``Aircraft.ref_point``
  (the origin ``(0, 0, 0)`` [m]). ``FlightCondition.h`` [m] is the height of
  this point above the ground plane. The ground plane is parallel to the
  free stream.
* Chord-line height ``h_te`` [m]: the height of the trailing edge of the
  chord line above the ground. At a positive angle of attack this is the
  lowest point of the chord line and of the lattice sheet.
* Minimum clearance ``h_min`` [m]: the height of the lowest point of the
  complete panel skin or of the lattice sheet. ``h_min / c_max`` is the
  ratio ``h_over_c`` of the trust score, with the largest physical chord
  ``c_max`` [m].
* Height definitions: the script prints a separate table for each one.

  (a) ``min_clearance``: both wings have the same ``h_min / c_max`` [-]. The
  lower skin of a thick wing can be lower than its trailing edge. The chord
  line of the panel wing is then higher than the lattice sheet.

  (b) ``chord_line``: both wings have the same ``h_te / c_max`` [-]. The two
  chord lines are at the same place above the ground. The lower skin of the
  thick wing can then be closer to the ground than the lattice sheet.

* Meshes: two levels ``(n_panels, n_chord)``: ``(16, 16)`` and ``(32, 32)``.
  ``n_panels`` is the spanwise panel count per semi-span and ``n_chord`` the
  chordwise panel count (per side of the section for the 3D panel method).
  Both solvers use their default spacings: cosine chordwise spacing for the
  3D panel method (``panel_chord_spacing="cosine"``) and uniform chordwise
  spacing for the vortex lattice (``chord_spacing="uniform"``).
* Device: both solvers run on the CPU in float64. The script sets the device
  for each measurement and restores the setting after it. The 3D panel
  backend is ``"numba"``.
* Relative difference::

      rel(h) = 100 * (dCL_panel(h) - dCL_lattice(h)) / dCL_lattice(h) [%]

  Each increment uses the free-air CL of its own method on the same mesh. A
  negative value means that the 3D panel method has the smaller ground
  increment. Below -100 % it has less lift than in free air.
* The table for the documentation uses the main mesh ``SUMMARY_MESH`` and
  the gaps ``SUMMARY_GAPS``. It gives whole per cent, because the mesh error
  has this order.
"""

from __future__ import annotations

import contextlib
import math

import ventorum as vt

#: Aspect ratios of the rectangular wing [-].
AR_VALUES = (4.0, 8.0)
#: Gaps of the measurement [-].
GAP_RATIOS = (1.0, 0.6, 0.45, 0.3, 0.2, 0.12)
#: Angles of attack [deg], in increasing order.
ALPHA_VALUES_DEG = (2.0, 4.0, 8.0)
#: NACA section of the wing.
SHAPE = "0012"
#: NACA section of the control case with almost no thickness.
THIN_SHAPE = "0001"
#: Free-stream speed [m/s].
V_INF = 30.0
#: Wing chord [m].
CHORD = 1.0
#: Panel levels (n_panels per semi-span, n_chord) [-].
PANEL_LEVELS = ((16, 16), (32, 32))
#: Solvers measured.
SOLVERS = ("panel3d", "vlm")
#: Height definitions: the key of the results and the text of the tables.
HEIGHT_DEFINITIONS = {
    "min_clearance": "(a) same minimum clearance",
    "chord_line": "(b) same chord-line height",
}
#: Main mesh of the documentation: (n_panels, n_chord) [-].
SUMMARY_MESH = (32, 32)
#: Gaps of the documentation [-].
SUMMARY_GAPS = (0.3, 0.2, 0.12)


@contextlib.contextmanager
def _cpu_device():
    """Run the block on the CPU and restore the device setting after it."""
    previous = vt.gpu.get_device()
    vt.gpu.set_device("cpu")
    try:
        yield
    finally:
        vt.gpu.set_device(previous)


def _check_definition(height_definition: str) -> None:
    """Refuse an unknown height definition."""
    if height_definition not in HEIGHT_DEFINITIONS:
        raise ValueError(
            f"Unknown height_definition {height_definition!r}. "
            f"Expected one of {', '.join(HEIGHT_DEFINITIONS)}."
        )


def make_aircraft(ar: float, shape: str = SHAPE) -> vt.Aircraft:
    """Return the rectangular wing of aspect ratio *ar* with a NACA section.

    Parameters
    ----------
    ar : float
        Aspect ratio of the wing [-].
    shape : str, optional
        NACA designation of the symmetric section.

    Returns
    -------
    vt.Aircraft
        Aircraft with one rectangular wing of chord 1 m and the computed
        reference values.
    """
    wing = vt.LiftingSurface(
        name=f"Rectangular AR {ar:g}",
        semi_span=0.5 * float(ar) * CHORD,
        sections=[vt.WingSection(y_frac=y, chord=CHORD, shape=shape) for y in (0.0, 1.0)],
    )
    aircraft = vt.Aircraft(name=f"Wing AR {ar:g}", surfaces=[wing])
    aircraft.compute_reference_values()
    return aircraft


def _settings(solver: str, level: tuple[int, int]) -> vt.SolverSettings:
    """Return the settings of one solver and mesh level (spanwise and chordwise panels [-])."""
    n_panels, n_chord = level
    return vt.SolverSettings(
        solver_type=solver,
        n_panels=int(n_panels),
        n_chord=int(n_chord),
        panel_backend="numba" if solver == "panel3d" else "auto",
    )


def _solve(aircraft: vt.Aircraft, solver: str, level: tuple[int, int],
           alpha: float, h: float | None) -> vt.SolverResult:
    """Solve one condition: angle of attack [rad] and reference height [m] (None is free air)."""
    condition = vt.FlightCondition(V_inf=V_INF, alpha=alpha, h=h)
    return vt.analyze(aircraft, condition, _settings(solver, level))


def _max_chord(aircraft: vt.Aircraft) -> float:
    """Return the largest physical chord [m] of the aircraft."""
    return max(float(section.chord) for surface in aircraft.surfaces for section in surface.sections)


class _WingCase:
    """One wing, solver, mesh and angle of attack: the free-air CL and the ground solves.

    Each height is solved once. The two height definitions of the lattice
    are the same height, and also those of a thick wing whose trailing edge
    is its lowest point.
    """

    def __init__(self, ar: float, shape: str, solver: str, level: tuple[int, int], alpha: float) -> None:
        self.aircraft = make_aircraft(ar, shape)
        self.solver, self.level, self.alpha = solver, level, float(alpha)
        self.c_max = _max_chord(self.aircraft)
        self.cl_free = float(_solve(self.aircraft, solver, level, self.alpha, None).totals.CL)
        #: Depth [m] of the trailing edge of the chord line below the reference
        #: point (the leading edge), normal to the ground.
        self.te_offset = CHORD * math.sin(self.alpha)
        self._solved: dict[float, tuple[float, float]] = {}
        # The clearance is linear in the reference height: h_min = h - h_offset.
        probe = 0.3 * self.c_max + self.te_offset
        #: Depth [m] of the lowest point below the reference point.
        self.h_offset = probe - self.ground(probe)[1]

    def ground(self, h: float) -> tuple[float, float]:
        """Return CL [-] and the smallest clearance [m] at the reference height *h* [m]."""
        key = round(float(h), 12)
        if key not in self._solved:
            result = _solve(self.aircraft, self.solver, self.level, self.alpha, h)
            self._solved[key] = float(result.totals.CL), float(result.details["h_min"])
        return self._solved[key]

    def measure(self, gaps: tuple[float, ...], height_definition: str) -> dict:
        """Return the measurement of all *gaps* [-]; see :func:`measure_solver`."""
        offset = self.h_offset if height_definition == "min_clearance" else self.te_offset
        measured = {}
        for gap in gaps:
            h = float(gap) * self.c_max + offset
            cl, h_min = self.ground(h)
            # Check the achieved clearance against the geometry.
            expected = (h - self.h_offset) / self.c_max
            if not math.isclose(h_min / self.c_max, expected, rel_tol=0.0, abs_tol=1.0e-12):
                raise RuntimeError(
                    f"Height mismatch for {self.solver}, {self.aircraft.name}, mesh {self.level}: "
                    f"expected h_min/c_max={expected!r}, achieved h_min/c_max={h_min / self.c_max!r}."
                )
            measured[float(gap)] = {
                "h_m": h,
                "h_min_over_c": h_min / self.c_max,
                "h_chord_over_c": (h - self.te_offset) / self.c_max,
                "CL": cl,
                "increment": cl - self.cl_free,
            }
        return {
            "height_definition": height_definition,
            "cl_free": self.cl_free,
            "h_offset": self.h_offset,
            "gaps": measured,
        }


def measure_solver(ar: float, solver: str, level: tuple[int, int], alpha_deg: float = 4.0,
                   gaps: tuple[float, ...] = GAP_RATIOS, height_definition: str = "min_clearance",
                   shape: str = SHAPE) -> dict:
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
        or chord-line ratios ``h_te / c_max`` [-] for
        ``height_definition="chord_line"``.
    height_definition : str, optional
        A key of :data:`HEIGHT_DEFINITIONS`.
    shape : str, optional
        NACA designation of the symmetric section.

    Returns
    -------
    dict
        The keys are ``height_definition``, ``cl_free``, ``h_offset`` and
        ``gaps``. ``cl_free`` [-] is the free-air lift coefficient.
        ``h_offset`` [m] is the depth of the lowest point below the reference
        point. ``gaps`` has one dictionary per gap ratio. It holds the
        reference height ``h_m`` [m], the ratios ``h_min_over_c`` [-] and
        ``h_chord_over_c`` [-], the lift coefficient ``CL`` [-] and the
        ground increment ``increment`` [-].
    """
    _check_definition(height_definition)
    with _cpu_device():
        case = _WingCase(ar, shape, solver, level, math.radians(float(alpha_deg)))
        return case.measure(gaps, height_definition)


def relative_difference(panel: dict, lattice: dict, gap: float) -> float:
    """Return the relative difference [%] of the two ground increments.

    The difference is ``100 * (dCL_panel - dCL_lattice) / dCL_lattice``,
    with the ground increments from :func:`measure_solver`. It is negative
    when the 3D panel method has the smaller increment.
    """
    panel_inc = panel["gaps"][float(gap)]["increment"]
    lattice_inc = lattice["gaps"][float(gap)]["increment"]
    return 100.0 * (panel_inc - lattice_inc) / lattice_inc


def measure_level(level: tuple[int, int], ar_values: tuple[float, ...] = AR_VALUES,
                  gaps: tuple[float, ...] = GAP_RATIOS, alpha_deg: float = 4.0,
                  shape: str = SHAPE) -> dict:
    """Measure both solvers at both height definitions at one angle of attack.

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
    shape : str, optional
        NACA designation of the symmetric section.

    Returns
    -------
    dict
        One entry per key of :data:`HEIGHT_DEFINITIONS`. Its dictionaries
        ``panel3d`` and ``vlm`` map the aspect ratio to the output of
        :func:`measure_solver`. Its dictionary ``relative`` maps the aspect
        ratio and the gap ratio to the relative difference [%].
    """
    data = {definition: {"panel3d": {}, "vlm": {}, "relative": {}} for definition in HEIGHT_DEFINITIONS}
    with _cpu_device():
        for ar in map(float, ar_values):
            cases = {solver: _WingCase(ar, shape, solver, level, math.radians(float(alpha_deg)))
                     for solver in SOLVERS}
            for definition, entry in data.items():
                for solver, case in cases.items():
                    entry[solver][ar] = case.measure(gaps, definition)
                entry["relative"][ar] = {
                    float(gap): relative_difference(entry["panel3d"][ar], entry["vlm"][ar], gap) for gap in gaps
                }
    return data


def measure(level: tuple[int, int], gaps: tuple[float, ...] = GAP_RATIOS,
            alphas_deg: tuple[float, ...] = ALPHA_VALUES_DEG,
            ar_values: tuple[float, ...] = AR_VALUES, shape: str = SHAPE) -> dict:
    """Return the output of :func:`measure_level` per angle of attack [deg]."""
    return {float(alpha): measure_level(level, ar_values, gaps, alpha, shape) for alpha in alphas_deg}


def differences(data: dict, height_definition: str | None = None) -> list[float]:
    """Return all relative differences [%] of :func:`measure` (one height definition or both)."""
    names = HEIGHT_DEFINITIONS if height_definition is None else (height_definition,)
    return [value for level in data.values() for name in names
            for row in level[name]["relative"].values() for value in row.values()]


def check_trend(data: dict) -> None:
    """Check that the difference increases with the free-air CL at each gap.

    The difference is negative at low lift, so an increase means that the
    effect of the section thickness decreases. The documentation states
    this trend. A measurement that does not show it raises
    ``RuntimeError``.
    """
    alphas = sorted(data)
    for name in HEIGHT_DEFINITIONS:
        for ar, row in data[alphas[0]][name]["relative"].items():
            lift = [data[alpha][name]["vlm"][ar]["cl_free"] for alpha in alphas]
            for gap in row:
                values = [data[alpha][name]["relative"][ar][gap] for alpha in alphas]
                rising = all(b > a for a, b in zip(values, values[1:]))
                if not (rising and all(b > a for a, b in zip(lift, lift[1:]))):
                    raise RuntimeError(
                        f"The difference does not increase with the free-air CL at {name}, AR {ar:g}, "
                        f"gap {gap:g}: CL {lift}, differences {values} %."
                    )


def summary_table(data: dict) -> str:
    """Return the relative differences of :func:`measure` as a Markdown table (whole per cent)."""
    first = next(iter(data.values()))
    gaps = list(next(iter(first["chord_line"]["relative"].values())))
    lines = [
        "| Same height | Aspect ratio | alpha [deg] | Free-air CL, vortex lattice | Free-air CL, 3D panels | "
        + " | ".join(f"h/c = {gap:g}" for gap in gaps) + " |",
        "| --- | ---: | ---: | ---: | ---: |" + " ---: |" * len(gaps),
    ]
    for name, label in (("chord_line", "chord line"), ("min_clearance", "minimum clearance")):
        for ar in first[name]["relative"]:
            for alpha, level in data.items():
                entry = level[name]
                values = " | ".join(f"{entry['relative'][ar][gap]:+.0f} %" for gap in gaps)
                lines.append(f"| {label} | {ar:g} | {alpha:g} | {entry['vlm'][ar]['cl_free']:.3f} | "
                             f"{entry['panel3d'][ar]['cl_free']:.3f} | {values} |")
    return "\n".join(lines)


def print_table(level: tuple[int, int], data: dict, height_definition: str) -> None:
    """Print the complete measurement of one mesh level and height definition."""
    _check_definition(height_definition)
    n_panels, n_chord = level
    print()
    print(f"### Mesh {n_panels} x {n_chord} (spanwise panels per semi-span x chordwise panels)")
    print(f"Height definition: {HEIGHT_DEFINITIONS[height_definition]}")
    print()
    print("| AR | alpha [deg] | CL free vlm | CL free panel3d | Gap | h vlm [m] | h panel3d [m] "
          "| h_te/c_max panel3d | h_min/c_max panel3d | dCL vlm | dCL panel3d | Relative difference [%] |")
    print("|" + " ---: |" * 12)
    for alpha, measured in data.items():
        entry = measured[height_definition]
        for ar, row in entry["relative"].items():
            panel, lattice = entry["panel3d"][ar], entry["vlm"][ar]
            for gap, rel in row.items():
                p, v = panel["gaps"][gap], lattice["gaps"][gap]
                print(f"| {ar:g} | {alpha:g} | {lattice['cl_free']:.4f} | {panel['cl_free']:.4f} | {gap:g} | "
                      f"{v['h_m']:.6f} | {p['h_m']:.6f} | {p['h_chord_over_c']:.4f} | {p['h_min_over_c']:.4f} | "
                      f"{v['increment']:+.6f} | {p['increment']:+.6f} | {rel:+.1f} |")


def main() -> None:
    """Measure both solvers on both meshes and print the tables of both height definitions."""
    print(f"ventorum: {vt.__file__}")
    print(f"Rectangular NACA {SHAPE} wings, V_inf {V_INF:g} m/s, chord {CHORD:g} m, CPU, float64.")
    print("Gap: h_min/c_max for definition (a), h_te/c_max for definition (b). h_te is the height of the")
    print("trailing edge of the chord line. h is the height of the reference point (the leading edge).")
    print("Relative difference: 100 * (dCL panel3d - dCL vlm) / dCL vlm, with dCL = CL(h) - CL(free air).")
    for level in PANEL_LEVELS:
        data = measure(level)
        check_trend(data)
        for definition in HEIGHT_DEFINITIONS:
            print_table(level, data, definition)
    print()
    print(f"### Table of the documentation, mesh {SUMMARY_MESH[0]} x {SUMMARY_MESH[1]}")
    print()
    print(summary_table(measure(SUMMARY_MESH, SUMMARY_GAPS)))
    thin = measure(SUMMARY_MESH, SUMMARY_GAPS, shape=THIN_SHAPE)
    print()
    print(f"Control case NACA {THIN_SHAPE}: largest difference {max(map(abs, differences(thin))):.1f} %.")


if __name__ == "__main__":
    main()
