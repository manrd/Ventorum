# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Compare the load of a slender body in the field of a wing with a panel model.

Run from the repository root::

    python validation/body_field.py                # one row per set of layouts
    python validation/body_field.py --cases        # also one row per layout
    python validation/body_field.py --db FOLDER    # also measured wing-body cases

The lattice solvers add the pitching moment that the lifting surfaces cause
on a slender body (:mod:`ventorum.bodies.induced`). The data file
``body_field_panel.json`` has the same moment from a panel model of the
closed wing-body junction, on up to three meshes, with the geometry of each
layout. The script solves each layout with the vortex lattice and compares
the slope of the complete moment of the body with the angle of attack. This
moment has two parts: the load of the body in the field of the wing, and the
lift of the covered part of the wing, which the lattice has in its strips.

The reference is the Richardson extrapolation of three panel meshes, or the
finest mesh when there are only two. An error of 0.05 per rad or 25 % of the
reference, whichever is larger, is accepted. The exit code is 1 if a layout
in free air has a larger error. The table shows the layouts in ground effect
with the same limit, but they do not change the exit code: the trust note of
the solvers tells where the moment is too small.

The 3D panel solver of the repository accepts a body that is clear of all
surfaces. So for a surface above the body the script solves the panel model
itself: the load of the body with the surface minus the load of the body
alone.

``--db`` (or the environment variable VENTORUM_REFERENCE_DB) names a folder
of reference cases in the format of ``reference_template.md``. For each case
with a body and a slope d(Cm)/d(CL), the script looks for the case with the
same surfaces and no body. It prints how far the body moves the aerodynamic
centre in the source and in the lattice, and the trend of this distance with
the position of the body. The repository has no such case.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np

import ventorum as vt
from ventorum import gpu
from ventorum.aero.system import GroundPlane
from ventorum.bodies import SlenderBody
from ventorum.core import trust
from ventorum.geometry.lattice_cache import surfaces_fingerprint
from ventorum.reference.database import ReferenceError, load_case
from ventorum.solvers.factory import make_solver

DATA = Path(__file__).with_name("body_field_panel.json")
#: Accepted error of the moment slope: absolute [1/rad] and relative [-].
ACCEPTED = (0.05, 0.25)
#: Mesh of the wing lattice: spanwise panels per half wing and chordwise panels.
MESH = {"n_panels": 48, "n_chord": 8, "spacing": "half-cosine", "chord_spacing": "cosine"}
#: Angle of attack [rad] of the solves. The lattice is linear, and at a small
#: angle the wake is parallel to the body axis, as in the panel model.
ALPHA = 1e-3
#: Straight intervals of each half of a body that is not a round spheroid [-].
INTERVALS = 60
#: Surfaces above a round spheroid of length 8 m: name, semi-span [m], chord
#: [m], body radius [m], middle of the body aft of the leading edge [m], and
#: heights of the surface over the body radius [-].
CLEAR = (("wing", 3.0, 1.0, 0.5, 0.25, (1.4, 2.0, 3.0)), ("wing", 3.0, 1.0, 0.9, 0.25, (1.3, 2.0)),
         ("tail", 1.5, 0.7, 0.5, -2.56, (1.4, 2.0, 3.0)))
#: Mesh of the 3D panel solver and angle of attack [rad] of its central differences.
CLEAR_MESH = {"n_panels": 18, "n_chord": 24, "panel_body_n_rings": 32, "panel_body_n_circ": 32}
CLEAR_ALPHA = math.radians(3.0)


def load_layouts(path: Path = DATA) -> list[dict]:
    """Return the layouts of the data file: the geometry [m, deg] and the panel values [1/rad] by column name."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    counts = [level["chordwise panels per wing side"] for level in data["mesh_levels"].values()]
    return [dict(zip(data["columns"], case, strict=True), counts=counts) for case in data["cases"]]


def extrapolate(values: list, counts: list[int]) -> float:
    """Return the Richardson value of the panel results on three meshes, or the result of the finest mesh.

    The step size is one over the panel count. The order is the observed
    order, limited to the range from 1 to 2. Without a steady trend, the
    result of the finest mesh is returned.
    """
    values = [value for value in values if value is not None]
    if len(values) < 3:
        return values[-1]
    first, last = values[1] - values[0], values[2] - values[1]
    if first * last <= 0.0:
        return values[-1]

    def steps(order):
        size = [count**-order for count in counts]
        return size[0] - size[1], size[1] - size[2], size[2]

    low, high = 1.0, 2.0
    for _ in range(50):
        order = 0.5 * (low + high)
        coarse, fine, _ = steps(order)
        low, high = (order, high) if coarse / fine < first / last else (low, order)
    _, fine, rest = steps(0.5 * (low + high))
    return values[2] + last * rest / fine


def aircraft_of(layout: dict) -> vt.Aircraft:
    """Return the wing and the body of one layout. The moment point is the one of the panel values."""
    nose, equator, tail = (layout[key] for key in ("nose_m", "equator_m", "tail_m"))
    width, height = 2.0 * layout["half_width_m"], 2.0 * layout["half_height_m"]
    if width == height and math.isclose(2.0 * equator, nose + tail, abs_tol=1e-9):
        size = [0.0, width, 0.0]
        body = SlenderBody([nose, 0.5 * (nose + tail), tail], size, size, profile="spheroid")
    else:
        angle = np.linspace(0.0, 0.5 * math.pi, INTERVALS + 1)
        x = np.concatenate((equator - (equator - nose) * np.cos(angle), equator + (tail - equator) * np.sin(angle[1:])))
        shape = np.concatenate((np.sin(angle), np.cos(angle[1:])))
        shape[-1] = 0.0
        body = SlenderBody(x, width * shape, height * shape)
    semi, root, taper = (layout[key] for key in ("semi_span_m", "root_chord_m", "taper"))
    quarter = math.tan(math.radians(layout["quarter_chord_sweep_deg"]))
    edge = quarter + 0.25 * root * (1.0 - taper) / semi
    wing = vt.LiftingSurface(
        name="Wing", semi_span=semi, sweep_le=math.atan(edge), position=np.array([0.0, 0.0, layout["wing_height_m"]]),
        sections=[vt.WingSection(0.0, root), vt.WingSection(1.0, root * taper)])
    mean = 2.0 / 3.0 * root * (1.0 + taper + taper**2) / (1.0 + taper)
    station = semi / 3.0 * (1.0 + 2.0 * taper) / (1.0 + taper) * edge + 0.25 * mean
    return vt.Aircraft(surfaces=[wing], bodies=[body], S_ref=semi * root * (1.0 + taper), b_ref=2.0 * semi, c_ref=mean,
                       ref_point=np.array([station, 0.0, layout["wing_height_m"]]))


def covered_loads(layout: dict, lattice, gamma: np.ndarray, station: float, points: int = 400) -> np.ndarray:
    """Return the lift [m^3/s] and its pitching moment [m^4/s], over density and speed, of the covered wing.

    Divide each bound segment into *points* equal parts. A part counts if
    its middle is inside the body. *station* is the x of the moment
    point [m].
    """
    t = (np.arange(points) + 0.5) / points
    x, y, z = np.moveaxis(lattice.a[:, None] + t[:, None] * (lattice.b - lattice.a)[:, None], -1, 0)
    ahead = x < layout["equator_m"]
    ends = np.where(ahead, layout["nose_m"], layout["tail_m"]) - layout["equator_m"]
    size = 1.0 - ((x - layout["equator_m"]) / ends)**2
    inside = (y / layout["half_width_m"])**2 + (z / layout["half_height_m"])**2 < size
    lift = (gamma * (lattice.b - lattice.a)[:, 1] / points)[:, None] * inside
    return np.array([lift.sum(), -(lift * (x - station)).sum()])


def solve(layout: dict) -> dict[str, float]:
    """Return the load slopes [1/rad] of the body of one layout from the vortex lattice."""
    aircraft, distance = aircraft_of(layout), layout["ground_distance_m"]
    plane = None if distance is None else GroundPlane(normal=np.array([0.0, 0.0, 1.0]), offset=-distance)
    settings = vt.SolverSettings(solver_type="vlm", **MESH)
    condition = vt.FlightCondition(alpha=ALPHA)
    solver, point = make_solver("vlm"), aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, condition, ground=plane, ref_point=point)
    result = solver.solve_lattice(lattice, condition, settings, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref,
                                  ground=plane, ref_point=point)
    scale = 2.0 / (condition.V_inf * aircraft.S_ref * math.sin(ALPHA))
    lift, moment = scale * covered_loads(layout, lattice, result.details["gamma"], point[0])
    load, = result.details["body_induced_loads"]
    field = load.Cm / math.sin(ALPHA)
    return {"CZ": float(lift), "covered": float(moment) / aircraft.c_ref, "field": field,
            "Cm": field + float(moment) / aircraft.c_ref}


def compare(layouts: list[dict]) -> list[dict]:
    """Return one row per layout: the panel reference, the lattice values and the error [1/rad]."""
    device, rows = gpu.get_device(), []
    try:
        gpu.set_device("cpu")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for layout in layouts:
                reference = extrapolate(layout["Cm_coarse_medium_fine"], layout["counts"])
                force = extrapolate(layout["CZ_coarse_medium_fine"], layout["counts"])
                values = solve(layout)
                rows.append({**layout, **values, "reference": reference, "error": values["Cm"] - reference,
                             "allowed": max(ACCEPTED[0], ACCEPTED[1] * abs(reference)),
                             "lift_ratio": values["CZ"] / force})
    finally:
        gpu.set_device(device)
    return rows


def _body_slopes(aircraft: vt.Aircraft, settings: vt.SolverSettings, read) -> np.ndarray:
    """Return the slopes [1/rad] of the lift and the pitching moment of the body load that *read* finds in a result."""
    low, high = (read(vt.analyze(aircraft, vt.FlightCondition(alpha=angle), settings))
                 for angle in (-CLEAR_ALPHA, CLEAR_ALPHA))
    return np.array([high.CL - low.CL, high.Cm - low.Cm]) / (2.0 * CLEAR_ALPHA)


def compare_clear(cases=CLEAR) -> list[dict]:
    """Return one row per surface above a body: the body load in its field from both solvers [1/rad]."""
    device, rows = gpu.get_device(), []
    lattice = vt.SolverSettings(solver_type="vlm", **MESH)
    panel = vt.SolverSettings(solver_type="panel3d", **CLEAR_MESH)
    try:
        gpu.set_device("cpu")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, semi, chord, radius, middle, heights in cases:
                size = [0.0, 2.0 * radius, 0.0]
                body = SlenderBody([middle - 4.0, middle, middle + 4.0], size, size, profile="spheroid")
                units = {"S_ref": 2.0 * semi * chord, "b_ref": 2.0 * semi, "c_ref": chord,
                         "ref_point": np.array([0.25 * chord, 0.0, 0.0])}
                for height in heights:
                    surface = vt.LiftingSurface(
                        name="Surface", semi_span=semi, position=np.array([0.0, 0.0, height * radius]),
                        sections=[vt.WingSection(y, chord, shape="0012") for y in (0.0, 1.0)])
                    both = vt.Aircraft(surfaces=[surface], bodies=[body], **units)
                    alone = vt.Aircraft(surfaces=[], bodies=[body], **units)

                    def pressure(result):
                        return next(load for load in result.details["component_loads"] if load.kind == "body")

                    reference = _body_slopes(both, panel, pressure) - _body_slopes(alone, panel, pressure)
                    value = _body_slopes(both, lattice, lambda result: result.details["body_induced_loads"][0])
                    rows.append({"set": name, "ratio": radius / semi, "height": height, "CL_panel": reference[0],
                                 "CL": value[0], "reference": reference[1], "Cm": value[1],
                                 "error": value[1] - reference[1],
                                 "allowed": max(ACCEPTED[0], ACCEPTED[1] * abs(reference[1]))})
    finally:
        gpu.set_device(device)
    return rows


def clear_table(rows: list[dict]) -> str:
    """Return a Markdown table with one row per surface above a body."""
    lines = ["| Surface | Body radius / semi-span | Height / body radius | Lift, panel | Lift, lattice | Moment, panel "
             "| Moment, lattice |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {row['set']} | {row['ratio']:.3f} | {row['height']:g} | {row['CL_panel']:+.3f} | {row['CL']:+.3f} "
              f"| {row['reference']:+.3f} | {row['Cm']:+.3f} |" for row in rows]
    return "\n".join(lines)


def inside(row: dict) -> bool:
    """Return True if the error of one row is accepted."""
    return abs(row["error"]) <= row["allowed"]


def ahead_of_wing(row: dict) -> bool:
    """Return True if the trust note of a body mostly ahead of the wing near the ground applies to one row."""
    length, clearance = trust._BODY_FIELD_AHEAD
    ahead = (0.25 * row["root_chord_m"] - row["nose_m"]) / (row["tail_m"] - row["nose_m"])
    gap = (row["ground_distance_m"] - row["half_height_m"]) / row["root_chord_m"]
    return ahead > length and gap <= clearance


def summary_table(rows: list[dict]) -> str:
    """Return a Markdown table with one row per set of layouts."""
    lines = ["| Layouts | Number | Inside the limit | Rms error [1/rad] | Mean error [1/rad] | Largest error / limit |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in dict.fromkeys(row["set"] for row in rows):
        group = [row for row in rows if row["set"] == name]
        error = np.array([row["error"] for row in group])
        ratio = np.abs(error) / [row["allowed"] for row in group]
        lines.append(f"| {name} | {len(group)} | {sum(map(inside, group))} | {np.sqrt(np.mean(error**2)):.3f} "
                     f"| {np.mean(error):+.3f} | {np.max(ratio):.2f} |")
    return "\n".join(lines)


def case_table(rows: list[dict]) -> str:
    """Return a Markdown table with one row per layout."""
    geometry = ["nose_m", "equator_m", "tail_m", "half_width_m", "half_height_m", "semi_span_m", "root_chord_m",
                "taper", "quarter_chord_sweep_deg", "wing_height_m", "ground_distance_m"]
    head = ["set", *geometry, "panel", "lattice", "error", "limit", "inside"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for row in rows:
        cells = [row["set"], *("-" if row[key] is None else f"{row[key]:.4g}" for key in geometry),
                 f"{row['reference']:+.4f}", f"{row['Cm']:+.4f}", f"{row['error']:+.4f}", f"{row['allowed']:.3f}",
                 "yes" if inside(row) else "no"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def sections(rows: list[dict], clear: list[dict]) -> dict[str, str]:
    """Return the measured parts of the manuals from :func:`compare` and :func:`compare_clear`."""
    free = [row for row in rows if row["ground_distance_m"] is None]
    near = [row for row in rows if row["ground_distance_m"] is not None]
    ratio = [row["lift_ratio"] for row in free]
    ahead = [row["Cm"] / row["reference"] for row in near if ahead_of_wing(row)]
    other = [row for row in near if not ahead_of_wing(row)]
    return {
        "body-field": (
            f"{summary_table(rows)}\n\nThe limit is {ACCEPTED[0]:g} per rad or {100 * ACCEPTED[1]:g} % of the panel "
            f"value, whichever is larger. In free air {sum(map(inside, free))} of {len(free)} layouts are inside it. "
            f"The lift of the covered strips of the lattice is {min(ratio):.2f} to {max(ratio):.2f} times the lift of "
            f"the body in the panel model (mean {np.mean(ratio):.2f})."
        ),
        "body-field-ground": (
            f"For a body with more than {100 * trust._BODY_FIELD_AHEAD[0]:g} % of its length ahead of the quarter chord "
            f"and a clearance of at most {trust._BODY_FIELD_AHEAD[1]:g} chords, the moment is {min(ahead):.2f} to "
            f"{max(ahead):.2f} times the panel value ({len(ahead)} layouts). Of the {len(other)} other layouts in "
            f"ground effect, {sum(map(inside, other))} are inside the limit."
        ),
        "body-field-clear": clear_table(clear),
    }


def _centre(aircraft: vt.Aircraft, point: list[float]) -> float:
    """Return d(Cm)/d(CL) [-] of the lattice at zero angle of attack about *point* [m]."""
    aircraft = aircraft.clone()
    aircraft.ref_point = np.array(point, dtype=float)
    settings = vt.SolverSettings(solver_type="vlm", **MESH)
    low, high = (vt.analyze(aircraft, vt.FlightCondition(alpha=angle), settings).totals for angle in (-ALPHA, ALPHA))
    return (high.Cm - low.Cm) / (high.CL - low.CL)


def _surfaces(case, entry) -> tuple:
    """Return a key of the surfaces and of the moment point relative to the first surface."""
    aircraft = case.aircraft.clone()
    origin = np.array(aircraft.surfaces[0].position, dtype=float)
    for surface in aircraft.surfaces:
        surface.position = np.round(surface.position - origin, 9) + 0.0
    return surfaces_fingerprint(aircraft), tuple(np.round(np.array(entry.moment_point) - origin, 9) + 0.0)


def measured_cases(folder: Path) -> list[dict]:
    """Return one row per reference case with a body: the shift of the aerodynamic centre [chords].

    ``position`` is the distance [chords] from the moment point aft to the
    middle of the first body. ``measured`` and ``lattice`` are d(Cm)/d(CL)
    of the case minus the value of the case with the same surfaces and no
    body: how far the bodies move the aerodynamic centre forward.
    """
    found, clean = [], {}
    for path in sorted(Path(folder).glob("*.md")):
        try:
            case = load_case(path)
        except ReferenceError as error:
            print(f"Not read: {error}")
            continue
        for entry in case.results if case.in_envelope else ():
            if entry.quantity == "Cm" and entry.slope_of == "CL":
                key = _surfaces(case, entry)
                if case.aircraft.bodies:
                    found.append((case, entry, key))
                else:
                    clean[key] = (case, entry)
    rows = []
    for case, entry, key in found:
        if key not in clean:
            print(f"No case without a body for {case.id}.")
            continue
        partner, wing = clean[key]
        centres = case.aircraft.bodies[0].centers()
        middle = 0.5 * (centres[0, 0] + centres[-1, 0])
        rows.append({
            "case": case.id, "position": (middle - entry.moment_point[0]) / case.aircraft.c_ref,
            "measured": entry.values[0] - wing.values[0],
            "lattice": _centre(case.aircraft, entry.moment_point) - _centre(partner.aircraft, wing.moment_point)})
    return sorted(rows, key=lambda row: row["position"])


def measured_table(rows: list[dict]) -> str:
    """Return the table of :func:`measured_cases` and the trend with the position of the body."""
    lines = ["Distance that the body moves the aerodynamic centre forward [chords]:", "",
             "| Case | Middle of the body aft of the moment point [chords] | Source | Lattice | Difference |",
             "| --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {row['case']} | {row['position']:+.3f} | {row['measured']:+.4f} | {row['lattice']:+.4f} "
              f"| {row['lattice'] - row['measured']:+.4f} |" for row in rows]
    position, measured, lattice = (np.array([row[key] for row in rows]) for key in ("position", "measured", "lattice"))
    lines += ["", f"Rms difference: {np.sqrt(np.mean((lattice - measured)**2)):.4f} chords."]
    if np.ptp(position) > 0.0:
        source, model = (np.polyfit(position, values, 1)[0] for values in (measured, lattice))
        lines += [f"Trend with the position of the body: {source:+.4f} in the source, {model:+.4f} in the lattice "
                  f"(ratio {model / source:.2f})."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print the comparison. Return 1 if the error of a layout in free air is not accepted."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", action="store_true", help="print one row per layout")
    parser.add_argument("--db", default=os.environ.get("VENTORUM_REFERENCE_DB"),
                        help="folder with measured wing-body cases (or VENTORUM_REFERENCE_DB)")
    args = parser.parse_args(argv)
    if args.db and not Path(args.db).is_dir():
        parser.error(f"the folder {args.db} does not exist.")
    rows, clear = compare(load_layouts()), compare_clear()
    if args.cases:
        print(case_table(rows), end="\n\n")
    print("\n\n".join(sections(rows, clear).values()))
    if args.db:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cases = measured_cases(Path(args.db))
        print("\n" + (measured_table(cases) if cases else "The folder has no case with a body and a slope d(Cm)/d(CL)."))
    return int(not all(inside(row) for row in rows if row["ground_distance_m"] is None) or not all(map(inside, clear)))


if __name__ == "__main__":
    raise SystemExit(main())
