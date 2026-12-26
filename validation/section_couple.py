#!/usr/bin/env python
# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Section couple of the lifting lines on finite wings, against the vortex lattice on the mean line.

Run ``python validation/section_couple.py`` from the repository root. It prints the tables of the theory manual
(part "Section couple of a strip"). The reference is the vortex lattice with the NACA mean line of the section; the
lifting line has the thin-airfoil zero-lift angle and Cm0 of the same mean line. All the comparisons are with other
calculations, not with measurements.

The moment at zero lift of a wing has two parts in this comparison. The couple is the moment of the panel forces of
each strip about its quarter-chord line (and, for a lifting line, the section moment). The line part is the moment
of the forces placed on that line: it is the moment of the spanwise load, which a cambered swept wing keeps at zero
lift. "Former" is the rule that the lifting lines had before: ``q c^2 w Cm`` about the axis normal to the onset,
with the whole onset speed and without a sweep factor. The script builds it from the same solve.
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ventorum as vt  # noqa: E402
from ventorum.aero import loads  # noqa: E402
from ventorum.aero.section_couple import couple_axis_parts, couple_geometry  # noqa: E402
from ventorum.aero.system import freestream_direction  # noqa: E402
from ventorum.geometry.controls import flap_effectiveness, hinge_moment_derivatives  # noqa: E402

#: Strips per semi-span (twice as many above the aspect ratio 16) and chordwise panels of the lattice.
STRIPS = 40
CHORDWISE = 16
#: Angles of attack [deg] of the two solves that give the zero-lift angle.
ALPHAS = (-6.0, 2.0)
DEG = math.pi / 180.0


def cases() -> list[dict]:
    """Return the wings of the comparison, by class."""
    out = []

    def add(cls, **kw):
        out.append(dict(cls=cls, **kw))

    for sweep in (-30, 0, 15, 30, 45, 60):
        for ar in (4, 8, 16, 40):
            add("camber", ar=ar, sweep=sweep)
    for taper in (0.3, 0.6):
        for sweep in (-30, 0, 30, 45):
            for ar in (4, 8, 16):
                add("taper", ar=ar, sweep=sweep, taper=taper)
    for mp in ((0.02, 0.2), (0.04, 0.6)):
        for sweep in (0, 30, 45):
            add("other mean line", ar=8, sweep=sweep, mp=mp)
    for mp in (None, (0.02, 0.4)):
        for sweep in (0, 30, 45):
            for ar, taper in ((8, 1.0), (8, 0.4), (16, 0.4)):
                add("twist", ar=ar, sweep=sweep, taper=taper, twist=-4.0, mp=mp)
    for dihedral in (5, 15):
        for sweep in (0, 30, 45):
            for ar in (6, 12):
                add("dihedral", ar=ar, sweep=sweep, dihedral=dihedral)
    for beta in (5, 10, 20):
        for sweep in (0, 25, 45):
            for ar in (4, 8, 16):
                add("sideslip", ar=ar, sweep=sweep, beta=beta)
    for sweep in (-30, 0, 30, 45):
        for ar in (4, 8, 16):
            add("flap", ar=ar, sweep=sweep, mp=None, flap=dict(hinge=0.75, delta=5.0, eta=(0.0, 1.0)))
    for sweep in (0, 30, 45):
        add("flap", ar=8, sweep=sweep, mp=None, flap=dict(hinge=0.6, delta=5.0, eta=(0.0, 1.0)))
        add("part flap", ar=8, sweep=sweep, mp=None, flap=dict(hinge=0.75, delta=5.0, eta=(0.2, 0.7)))
    return out


def thin_section(m: float, p: float) -> tuple[float, float]:
    """Return the zero-lift angle [rad] and Cm_c/4 [-] of a NACA 4-digit mean line by thin-airfoil theory."""
    n = 4000
    theta = (np.arange(n) + 0.5) * math.pi / n
    x = 0.5 * (1.0 - np.cos(theta))
    slope = np.where(x < p, 2.0 * m / p**2 * (p - x), 2.0 * m / (1.0 - p) ** 2 * (p - x))
    step = math.pi / n
    alpha_l0 = -np.sum(slope * (np.cos(theta) - 1.0)) * step / math.pi
    a1, a2 = (2.0 / math.pi * np.sum(slope * np.cos(k * theta)) * step for k in (1, 2))
    return float(alpha_l0), float(math.pi / 4.0 * (a2 - a1))


def hinge_cosine(case: dict) -> float:
    """Return the cosine of the sweep of the hinge line of the flap of *case* [-]."""
    ar, taper, hinge = case["ar"], case.get("taper", 1.0), case["flap"]["hinge"]
    root, tip = 2.0 / (1.0 + taper), 2.0 * taper / (1.0 + taper)
    slope = math.tan(case["sweep"] * DEG) + (hinge - 0.25) * (tip - root) / (0.5 * ar)
    return 1.0 / math.hypot(1.0, slope)


def wing(case: dict, *, lifting_line: bool = False, flat: bool = False) -> vt.LiftingSurface:
    """Return the wing of *case*: mean chord 1 m, span ar [m]; *flat* without mean line and flap."""
    ar, sweep, taper = float(case["ar"]), case["sweep"] * DEG, case.get("taper", 1.0)
    dihedral, twist = case.get("dihedral", 0.0) * DEG, case.get("twist", 0.0) * DEG
    semi = 0.5 * ar
    root, tip = 2.0 / (1.0 + taper), 2.0 * taper / (1.0 + taper)
    x_tip = 0.25 * root + semi * math.tan(sweep) - 0.25 * tip
    mp = None if flat else case.get("mp", (0.04, 0.4))
    shape, alpha_l0, cm0 = {}, 0.0, 0.0
    if mp is not None:
        shape = {"shape": f"{round(mp[0] * 100)}{round(mp[1] * 10)}12"}
        alpha_l0, cm0 = thin_section(*mp)
    airfoil = vt.LinearAirfoil(alpha_L0=alpha_l0, Cm0=cm0)
    sections = [vt.WingSection(0.0, root, x_le=0.0, airfoil=airfoil, **shape),
                vt.WingSection(1.0, tip, x_le=x_tip, twist=twist, airfoil=airfoil, **shape)]
    controls = []
    flap = None if flat else case.get("flap")
    if flap is not None:
        delta = flap["delta"] * DEG
        if lifting_line:
            # The lattice turns the flap about the swept hinge line. The section mode reads the angle as that
            # of the streamwise section: the same streamwise slope needs the angle times the hinge cosine.
            delta *= hinge_cosine(case)
        controls = [vt.ControlSurface(name="flap", eta_start=flap["eta"][0], eta_end=flap["eta"][1],
                                      hinge_x_c=flap["hinge"], deflection=delta)]
    return vt.LiftingSurface(name="wing", semi_span=semi / math.cos(dihedral), sections=sections,
                             dihedral=dihedral, controls=controls)


def solve(surface: vt.LiftingSurface, solver: str, alpha: float, beta: float, strips: int) -> vt.SolverResult:
    """Return one CPU solve with the moment reference point at the origin."""
    settings = vt.SolverSettings(solver_type=solver, n_panels=strips,
                                 n_chord=CHORDWISE if solver == "vlm" else None)
    aircraft = vt.Aircraft(surfaces=[surface], ref_point=np.zeros(3))
    condition = vt.FlightCondition(V_inf=30.0, alpha=alpha * DEG, beta=beta * DEG)
    return vt.analyze(aircraft, condition, settings)


def at_zero_lift(surface: vt.LiftingSurface, solver: str, beta: float, strips: int) -> vt.SolverResult:
    """Return the solve at the zero-lift angle of the wing (secant step between two solves)."""
    first, second = (solve(surface, solver, a, beta, strips) for a in ALPHAS)
    alpha = ALPHAS[0] - first.totals.CL * (ALPHAS[1] - ALPHAS[0]) / (second.totals.CL - first.totals.CL)
    return solve(surface, solver, alpha, beta, strips)


def strip_forces(result: vt.SolverResult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the points [m], forces [N] and strips of the Kutta-Joukowski forces of a lattice solve."""
    d = result.details
    lat, condition = d["lattice"], result.condition
    gamma = np.asarray(d["gamma"], float).reshape(1, -1)
    start, end = loads.leg_segments(lat)
    mids = 0.5 * (start + end)
    points = [lat.force_points, *mids.reshape(-1, lat.n_panels, 3)]
    swap = [0, 2, 1] if len(points) == 3 else [0, 2, 1, 4, 3]
    velocity = [np.empty((1, lat.n_panels, 3)) for _ in points]
    loads._near_field_velocity_batch(lat, gamma, [condition], [d.get("ground")],
                                     np.asarray(d["wake_dir"], float).reshape(1, 3), points, swap, True, velocity)
    onset = condition.V_inf * freestream_direction(condition.alpha, condition.beta)
    force = condition.rho * gamma[0][:, None] * np.cross(onset + velocity[0][0], lat.b - lat.a)
    normal, scale, _ = loads.leg_force_rules(lat)
    normal, scale = normal.reshape(-1, 3), scale.reshape(-1)
    leg_gamma = np.tile(loads.leg_strength(lat, gamma)[0], len(points) - 1)
    leg_velocity = onset + np.concatenate([v[0] for v in velocity[1:]])
    leg_velocity -= np.sum(leg_velocity * normal, axis=1)[:, None] * normal
    leg_force = condition.rho * (leg_gamma * scale)[:, None] * np.cross(leg_velocity, (end - start).reshape(-1, 3))
    return (np.concatenate([lat.force_points, mids.reshape(-1, 3)]), np.concatenate([force, leg_force]),
            np.tile(lat.panel_strip, len(velocity)))


def lattice_parts(result: vt.SolverResult) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Return the line and couple parts of Cm of a lattice solve, and the strip couples [N m] and forces [N]."""
    lat = result.details["lattice"]
    points, forces, strip = strip_forces(result)
    axis = couple_geometry(lat).axis
    along = (np.sum((points - lat.qc_mid[strip]) * axis[strip], axis=1)
             / np.sum(lat.dl[strip] * axis[strip], axis=1))
    on_line = lat.qc_mid[strip] + along[:, None] * lat.dl[strip]
    q, area, chord = reference(result)
    line = float(np.sum(np.cross(on_line, forces)[:, 1])) / (q * area * chord)
    moment = np.cross(points - on_line, forces)
    couple = float(np.sum(moment[:, 1])) / (q * area * chord)
    strips = np.zeros(lat.n_strips)
    np.add.at(strips, strip, np.sum(moment * axis[strip], axis=1))
    total = np.zeros((lat.n_strips, 3))
    np.add.at(total, strip, forces)
    return line, couple, strips, total


def reference(result: vt.SolverResult) -> tuple[float, float, float]:
    """Return the dynamic pressure [Pa], the reference area [m^2] and chord [m] of a result."""
    condition = result.condition
    return 0.5 * condition.rho * condition.V_inf**2, result.b_ref**2 / result.totals.AR, result.c_ref


def couple_vector(result: vt.SolverResult, weight: np.ndarray) -> np.ndarray:
    """Return the sum of the strip couples of a solve without rates [N m], from ``Cm_section``.

    *weight* [N m] is ``q c^2 width`` of each strip. ``Cm_section`` is the part about the span axis; the rest of
    the couple is along the chord (:func:`ventorum.aero.section_couple.couple_axis_parts`).
    """
    lat, condition = result.details["lattice"], result.condition
    applied = np.concatenate([s.Cm_section for s in result.spanwise])
    onset = freestream_direction(condition.alpha, condition.beta)
    along, chordwise = couple_axis_parts(lat.chord_dir, lat.dl, onset)
    axes = couple_geometry(lat).axis + lat.chord_dir * (chordwise / along)[:, None]
    return np.sum((weight * applied)[:, None] * axes, axis=0)


def line_moments(result: vt.SolverResult, cm0: float) -> dict:
    """Return the section couples of a lifting-line solve (now and former rule) and the line part of Cm [-].

    *cm0* [-] is the section moment of the polar; a flap adds its thin-airfoil moment on its strips.
    """
    lat, condition = result.details["lattice"], result.condition
    q, area, chord = reference(result)
    weight = lat.chord**2 * lat.width
    now = float(couple_vector(result, q * weight)[1])
    onset = freestream_direction(condition.alpha, condition.beta)
    lift_normal = np.cross(onset, lat.dl)
    lift_normal /= np.linalg.norm(lift_normal, axis=1)[:, None]
    axis = np.cross(lift_normal, onset)
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    polar = np.array([airfoil.Cm0 for airfoil in lat.airfoils]) if cm0 is None else np.full(lat.n_strips, cm0)
    former = float(np.sum((q * weight * polar)[:, None] * axis, axis=0)[1])
    scale = q * area * chord
    return dict(now=now / scale, former=former / scale, line=result.totals.Cm - now / scale)


def measure_case(case: dict) -> dict:
    """Return the parts of Cm at zero lift of the lattice and of the lifting line of one wing."""
    strips = STRIPS if case["ar"] <= 16 else 2 * STRIPS
    beta = case.get("beta", 0.0)
    lattice = at_zero_lift(wing(case), "vlm", beta, strips)
    line, couple, _, _ = lattice_parts(lattice)
    result = at_zero_lift(wing(case, lifting_line=True), "nonlinear", beta, strips)
    parts = line_moments(result, None)
    return dict(cls=case["cls"], case=case, lattice=dict(line=line, couple=couple, total=line + couple),
                line=parts)


def measure() -> list[dict]:
    """Return the rows of all the wings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return [measure_case(case) for case in cases()]


def errors(row: dict, rule: str) -> tuple[float, float]:
    """Return the errors of the couple and of the total Cm at zero lift of one row [-]."""
    couple = row["line"][rule] - row["lattice"]["couple"]
    return couple, row["line"]["line"] + row["line"][rule] - row["lattice"]["total"]


def summary_table(rows: list[dict]) -> str:
    """Return the table of the errors by class (Markdown)."""
    def stats(values):
        a = np.abs(values)
        return f"{np.median(a):.4f} / {np.percentile(a, 90):.4f} / {a.max():.4f}"

    text = ["| class | wings | couple, former | couple, now | total, former | total, now | total worse |",
            "|---|---|---|---|---|---|---|"]
    classes = list(dict.fromkeys(row["cls"] for row in rows))
    for cls in [*classes, "all"]:
        part = [row for row in rows if cls in (row["cls"], "all")]
        former = np.array([errors(row, "former") for row in part])
        now = np.array([errors(row, "now") for row in part])
        worse = int(np.sum(np.abs(now[:, 1]) > np.abs(former[:, 1]) + 1e-4))
        text.append(f"| {cls} | {len(part)} | {stats(former[:, 0])} | {stats(now[:, 0])} | "
                    f"{stats(former[:, 1])} | {stats(now[:, 1])} | {worse} |")
    return "\n".join(text)


def worst_cancellation(rows: list[dict]) -> dict:
    """Return the camber row whose total error grows the most."""
    part = [row for row in rows if row["cls"] == "camber"]
    return max(part, key=lambda row: abs(errors(row, "now")[1]) - abs(errors(row, "former")[1]))


def load_position_rows() -> list[dict]:
    """Return the chordwise load position of the strips of flat wings at 4 deg, x/c - 1/4 [-] (aft positive)."""
    rows = []
    for ar, sweep in ((8, -30), (8, 0), (8, 30), (8, 45), (16, 45)):
        case = dict(ar=ar, sweep=sweep)
        result = solve(wing(case, flat=True), "vlm", 4.0, 0.0, STRIPS)
        lat = result.details["lattice"]
        _, _, couples, forces = lattice_parts(result)
        lift = forces @ np.array([-math.sin(4.0 * DEG), 0.0, math.cos(4.0 * DEG)])
        shift = -couples / (lift * lat.chord)
        right = np.flatnonzero(lat.qc_mid[:, 1] > 0)
        order = right[np.argsort(lat.qc_mid[right, 1])]
        middle = order[np.argmin(np.abs(lat.eta[order] - 0.5))]
        rows.append(dict(ar=ar, sweep=sweep, centre=float(shift[order[0]]), middle=float(shift[middle]),
                         tip=float(shift[order[-1]])))
    return rows


def load_position_table(rows: list[dict]) -> str:
    """Return the table of the load position (Markdown)."""
    text = ["| aspect ratio | sweep [deg] | centre strip | mid-span strip | tip strip |", "|---|---|---|---|---|"]
    for row in rows:
        text.append(f"| {row['ar']} | {row['sweep']} | {row['centre']:+.3f} | {row['middle']:+.3f} | "
                    f"{row['tip']:+.3f} |")
    return "\n".join(text)


def basic_load_rows() -> list[dict]:
    """Return Cm at zero lift of the forces on the quarter-chord line of cambered swept wings (lattice) [-]."""
    rows = []
    for sweep in (30, 45, 60):
        row = dict(sweep=sweep)
        for ar in (8, 16, 40):
            case = dict(ar=ar, sweep=sweep)
            strips = STRIPS if ar <= 16 else 2 * STRIPS
            line, _, _, _ = lattice_parts(at_zero_lift(wing(case), "vlm", 0.0, strips))
            row[ar] = line
        rows.append(row)
    return rows


def basic_load_table(rows: list[dict]) -> str:
    """Return the table of the basic load moment (Markdown)."""
    text = ["| sweep [deg] | AR 8 | AR 16 | AR 40 |", "|---|---|---|---|"]
    for row in rows:
        text.append(f"| {row['sweep']} | {row[8]:+.4f} | {row[16]:+.4f} | {row[40]:+.4f} |")
    return "\n".join(text)


def lateral_rows() -> list[dict]:
    """Return Cl and Cn at zero lift of cambered wings in sideslip: lattice, lifting line now and former [-]."""
    rows = []
    for sweep in (0, 25, 45):
        for ar in (4, 8):
            case = dict(ar=ar, sweep=sweep)
            lattice = at_zero_lift(wing(case), "vlm", 15.0, STRIPS)
            line = at_zero_lift(wing(case, lifting_line=True), "linear", 15.0, STRIPS)
            lat, condition = line.details["lattice"], line.condition
            q, area, _ = reference(line)
            weight = q * lat.chord**2 * lat.width
            now = couple_vector(line, weight)
            onset = freestream_direction(condition.alpha, condition.beta)
            lift_normal = np.cross(onset, lat.dl)
            lift_normal /= np.linalg.norm(lift_normal, axis=1)[:, None]
            axis = np.cross(lift_normal, onset)
            axis /= np.linalg.norm(axis, axis=1)[:, None]
            polar = np.array([a.Cm0 for a in lat.airfoils])
            former = np.sum((weight * polar)[:, None] * axis, axis=0)
            scale = q * area * line.b_ref
            # Cl = -Mx / (q S b) and Cn = -Mz / (q S b): the former couple in place of the present one.
            shift = (now - former) / scale
            rows.append(dict(sweep=sweep, ar=ar, lattice=(lattice.totals.Cl, lattice.totals.Cn),
                             now=(line.totals.Cl, line.totals.Cn),
                             former=(line.totals.Cl + shift[0], line.totals.Cn + shift[2])))
    return rows


def lateral_table(rows: list[dict]) -> str:
    """Return the table of the lateral moments (Markdown)."""
    text = ["| sweep [deg] | aspect ratio | Cl lattice | Cl former | Cl now | Cn lattice | Cn former | Cn now |",
            "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        cells = [f"{row[k][i]:+.4f}" for i in (0, 1) for k in ("lattice", "former", "now")]
        text.append(f"| {row['sweep']} | {row['ar']} | " + " | ".join(cells) + " |")
    return "\n".join(text)


def pitch_damping_rows() -> list[dict]:
    """Return the pitch-rate couple at mid-span of long flat wings, lattice over the 2D value [-]."""
    rows = []
    rate, speed = 0.1, 30.0
    for sweep in (0, 30, 45, 60):
        surface = wing(dict(ar=40, sweep=sweep), flat=True)
        ref = np.array([9.0 * math.tan(sweep * DEG) + 0.25, 0.0, 0.0])
        couples = []
        for q_rate in (0.0, rate):
            aircraft = vt.Aircraft(surfaces=[surface], ref_point=ref)
            settings = vt.SolverSettings(solver_type="vlm", n_panels=60, n_chord=CHORDWISE)
            result = vt.analyze(aircraft, vt.FlightCondition(V_inf=speed, alpha=0.0, q=q_rate), settings)
            lat = result.details["lattice"]
            _, _, strips, _ = lattice_parts(result)
            sel = (lat.qc_mid[:, 1] > 6.0) & (lat.qc_mid[:, 1] < 12.0)
            q = 0.5 * result.condition.rho * speed**2
            couples.append(float(np.sum(strips[sel]) / np.sum(q * lat.chord[sel] ** 2 * lat.width[sel])))
        rows.append(dict(sweep=sweep, ratio=(couples[1] - couples[0]) / (-math.pi / 8.0 * rate / speed)))
    return rows


def pitch_damping_table(rows: list[dict]) -> str:
    """Return the table of the pitch-rate couple (Markdown)."""
    text = ["| sweep [deg] | lattice / 2D value | cos of the sweep |", "|---|---|---|"]
    for row in rows:
        text.append(f"| {row['sweep']} | {row['ratio']:.3f} | {math.cos(row['sweep'] * DEG):.3f} |")
    return "\n".join(text)


def mach_rows(mach: float = 0.3) -> list[dict]:
    """Return the camber couple at mid-span with and without compressibility (lattice), and the two factors [-].

    The mean-line lattice applies the Prandtl-Glauert rule to the whole flow. The lattice with one chordwise
    panel takes the couple of its polar, with the factor 1 / beta.
    """
    rows = []
    for sweep in (0, 30, 45):
        couples = {}
        for n_chord in (CHORDWISE, 1):
            for value in (0.0, mach):
                settings = vt.SolverSettings(solver_type="vlm", n_panels=STRIPS, n_chord=n_chord)
                aircraft = vt.Aircraft(surfaces=[wing(dict(ar=30, sweep=sweep))], ref_point=np.zeros(3))
                result = vt.analyze(aircraft, vt.FlightCondition(V_inf=30.0, alpha=-4.3 * DEG, mach=value), settings)
                lat = result.details["lattice"]
                if n_chord == 1:
                    q, _, _ = reference(result)
                    applied = np.concatenate([s.Cm_section for s in result.spanwise])
                    strips = q * lat.chord**2 * lat.width * applied
                else:
                    _, _, strips, _ = lattice_parts(result)
                eta = np.abs(lat.eta)
                sel = (eta > 0.35) & (eta < 0.65)
                couples[n_chord, value] = float(np.sum(strips[sel]))
        normal = 1.0 / math.sqrt(1.0 - (mach * math.cos(sweep * DEG)) ** 2)
        rows.append(dict(sweep=sweep, lattice=couples[CHORDWISE, mach] / couples[CHORDWISE, 0.0],
                         panel=couples[1, mach] / couples[1, 0.0], normal=normal))
    return rows


def mach_table(rows: list[dict]) -> str:
    """Return the table of the compressibility factors (Markdown)."""
    text = ["| sweep [deg] | mean-line lattice | one panel (1 / beta) | 1 / beta of the normal section |",
            "|---|---|---|---|"]
    for row in rows:
        text.append(f"| {row['sweep']} | {row['lattice']:.4f} | {row['panel']:.4f} | {row['normal']:.4f} |")
    return "\n".join(text)


def hinge_rows() -> list[dict]:
    """Return the hinge moments of swept wings: lattice on chordwise panels, section mode now and former [N m].

    The section mode gets the deflection times the cosine of the hinge sweep, the streamwise angle of the same
    flap (see :func:`wing`). The lattice value is extrapolated from CHORDWISE and twice as many chordwise panels
    (first order). "Former" is the thin-airfoil value on the onset speed, without the sweep factors.
    """
    rows = []
    for sweep in (-30, 0, 30, 45):
        for ar in (8, 16):
            for eta in ((0.0, 1.0), (0.6, 0.9)):
                for alpha, delta in ((4.0, 0.0), (0.0, 5.0), (6.0, 5.0)):
                    case = dict(ar=ar, sweep=sweep, mp=None, flap=dict(hinge=0.75, delta=delta, eta=eta))
                    values = []
                    for n_chord in (CHORDWISE, 2 * CHORDWISE):
                        settings = vt.SolverSettings(solver_type="vlm", n_panels=STRIPS // 2, n_chord=n_chord)
                        aircraft = vt.Aircraft(surfaces=[wing(case)], ref_point=np.zeros(3))
                        result = vt.analyze(aircraft, vt.FlightCondition(V_inf=30.0, alpha=alpha * DEG), settings)
                        values.append({m.side: m.H for m in vt.hinge_moments(result)}["right"])
                    lattice = 2.0 * values[1] - values[0]
                    line = solve(wing(case, lifting_line=True), "nonlinear", alpha, 0.0, STRIPS // 2)
                    now = {m.side: m.H for m in vt.hinge_moments(line)}["right"]
                    former = former_hinge(line)
                    rows.append(dict(sweep=sweep, ar=ar, eta=eta, alpha=alpha, delta=delta, lattice=lattice, now=now,
                                     former=former))
    return rows


def former_hinge(result: vt.SolverResult) -> float:
    """Return the hinge moment [N m] of the right flap with the thin-airfoil value on the onset speed."""
    lat, condition = result.details["lattice"], result.condition
    info = lat.control_info[0]
    ch_a, ch_d = hinge_moment_derivatives(float(info["hinge_x_c"]))
    tau = flap_effectiveness(float(info["hinge_x_c"]))
    alpha_eff = np.asarray(result.details["loads"].alpha_eff, float)
    delta = float(info["deflection_rad"])
    eta = np.abs(lat.eta)
    on = lat.strip_is_right & (eta > info["eta_start_eff"]) & (eta < info["eta_end_eff"])
    a_fp = alpha_eff[on] - lat.alpha_L0[on] - tau * delta
    cf = (1.0 - float(info["hinge_x_c"])) * lat.chord[on]
    q = 0.5 * condition.rho * condition.V_inf**2
    return float(q * np.sum(cf**2 * lat.width[on] * (ch_a * a_fp + ch_d * delta)))


def hinge_table(rows: list[dict]) -> str:
    """Return the table of the hinge-moment differences from the lattice by sweep (Markdown)."""
    def part(values):
        a = np.abs(values)
        return f"{np.median(a):.0f} / {np.percentile(a, 90):.0f} / {a.max():.0f}"

    text = ["| sweep [deg] | cases | former [%] | now [%] |", "|---|---|---|---|"]
    sweeps = list(dict.fromkeys(row["sweep"] for row in rows))
    for sweep in [*sweeps, "all"]:
        sel = [row for row in rows if sweep in (row["sweep"], "all")]
        former = [100.0 * (row["former"] / row["lattice"] - 1.0) for row in sel]
        now = [100.0 * (row["now"] / row["lattice"] - 1.0) for row in sel]
        text.append(f"| {sweep} | {len(sel)} | {part(former)} | {part(now)} |")
    return "\n".join(text)


def section_polar(h_over_c: float, mp: tuple[float, float] | None = None, panels: int = CHORDWISE,
                  alpha_deg: np.ndarray | None = None) -> vt.TabulatedAirfoil:
    """Return the polar of a thin section at *h_over_c* [chord] above the ground (discrete vortices).

    The 2D discrete-vortex method of J. Katz and A. Plotkin (Low-Speed Aerodynamics, 2nd ed., 2001, chapter 11):
    a vortex at the quarter and a control point at three quarters of each panel on the mean line, with the images
    in the ground line parallel to the onset. The polar gives the lift of the forces, the circulation lift and
    the moment about the quarter chord (nose up positive). *alpha_deg* [deg] gives its angles (default: -10 to
    14 deg in steps of 1 deg).
    """
    alpha_deg = np.arange(-10.0, 14.5, 1.0) if alpha_deg is None else np.asarray(alpha_deg, dtype=float)
    x0 = np.arange(panels) / panels
    xv, xc = x0 + 0.25 / panels, x0 + 0.75 / panels
    m, p = (0.0, 0.5) if mp is None else mp

    def line(x):
        return np.where(x < p, m / p**2 * (2 * p * x - x * x), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x * x))

    def slope(x):
        return np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))

    vortex, control = np.column_stack([xv, line(xv)]), np.column_stack([xc, line(xc)])
    normal = np.column_stack([-slope(xc), np.ones(panels)])
    normal /= np.linalg.norm(normal, axis=1)[:, None]

    def induced(points, sources, strength):
        r = points[:, None, :] - sources[None, :, :]
        r2 = np.sum(r * r, axis=2)
        return strength * np.stack([r[:, :, 1], -r[:, :, 0]], axis=2) / (2 * math.pi * r2)[:, :, None]

    lift, circulation, moment = [], [], []
    for a in np.radians(alpha_deg):
        onset = np.array([math.cos(a), math.sin(a)])
        up = np.array([-math.sin(a), math.cos(a)])
        image = vortex - 2.0 * ((vortex - [0.25, 0.0]) @ up + h_over_c)[:, None] * up
        influence = induced(control, vortex, 1.0) - induced(control, image, 1.0)
        matrix = np.einsum("ijk,ik->ij", influence, normal)
        gamma = np.linalg.solve(matrix, -normal @ onset)
        velocity = onset - np.sum(induced(vortex, image, 1.0) * gamma[None, :, None], axis=1)
        force = gamma[:, None] * np.column_stack([-velocity[:, 1], velocity[:, 0]])
        lift.append(2.0 * np.sum(force @ up))
        circulation.append(2.0 * np.sum(gamma))
        moment.append(2.0 * np.sum(-(vortex[:, 0] - 0.25) * force[:, 1] + vortex[:, 1] * force[:, 0]))
    alpha = np.radians(alpha_deg)
    name = f"thin section at h/c {h_over_c:g}" + ("" if mp is None else f", camber {mp}")
    return vt.TabulatedAirfoil(name=name, alpha=alpha, Cl_data=np.array(lift), Cd_data=np.zeros_like(alpha),
                               Cm_data=np.array(moment), Cl_circulation_data=np.array(circulation),
                               h_over_c=h_over_c)


def _flat(case: dict) -> vt.LiftingSurface:
    """Return the wing of *case* without mean-line shapes: its strips take the polar couple."""
    surface = wing(case)
    for section in surface.sections:
        section.shape = None
    return surface


def ground_moment_rows() -> list[dict]:
    """Return Cm of wings near the ground: lattice on the mean line, and the coupling with 2D ground polars.

    The coupled strips have no mean line: they take the polar couple. The polar is that of the section of the
    lattice at the height of the wing. "Former" counts the ground moment twice.
    """
    from ventorum.viscous import alpha_correction

    rows = []
    for mp in (None, (0.04, 0.4)):
        for height, polar_height in ((0.35, 0.35), (0.5, 0.5), (1.0, 1.0), (None, 0.35)):
            case = dict(ar=8, sweep=0, mp=mp)
            settings = vt.SolverSettings(solver_type="vlm", n_panels=STRIPS // 2, n_chord=CHORDWISE)
            condition = vt.FlightCondition(V_inf=30.0, alpha=4.0 * DEG, h=height)
            ref = np.array([0.25, 0.0, 0.0])

            def cm(surface, polar=None, settings=settings, condition=condition, ref=ref):
                aircraft = vt.Aircraft(surfaces=[surface], ref_point=ref)
                if polar is None:
                    return vt.analyze(aircraft, condition, settings).totals.Cm
                from ventorum.viscous.alpha_correction import solve_viscous

                return solve_viscous(aircraft, condition, settings, polar, model="vlm").totals.Cm

            polar = section_polar(polar_height, mp)
            keep = alpha_correction._ground_section_moment
            now = cm(_flat(case), polar)
            alpha_correction._ground_section_moment = lambda *args: None
            try:
                former = cm(_flat(case), polar)
            finally:
                alpha_correction._ground_section_moment = keep
            rows.append(dict(mp=mp, height=height, polar_height=polar_height, lattice=cm(wing(case)), now=now,
                             former=former))
    return rows


def ground_moment_table(rows: list[dict]) -> str:
    """Return the table of Cm near the ground (Markdown)."""
    text = ["| section | h [chord] | polar h/c | lattice on the mean line | coupled, former | coupled, now |",
            "|---|---|---|---|---|---|"]
    for row in rows:
        section = "flat" if row["mp"] is None else "NACA 4412 mean line"
        height = "free air" if row["height"] is None else f"{row['height']:g}"
        text.append(f"| {section} | {height} | {row['polar_height']:g} | {row['lattice']:+.4f} | "
                    f"{row['former']:+.4f} | {row['now']:+.4f} |")
    return "\n".join(text)


def ground_hinge_rows() -> list[dict]:
    """Return the ground increment of the hinge moment: chordwise lattice and lifting line with ground polars [-].

    "Former" takes the section angle from the ground polar, "now" from the line of the polar without its image.
    """
    from ventorum.aero import hinge

    rows = []
    for ar, height in ((6, 1.1), (12, 1.1), (12, 1.5)):
        case = dict(ar=ar, sweep=0, mp=None, flap=dict(hinge=0.75, delta=5.0, eta=(0.0, 1.0)))

        def moment(h, solver, polar=None, case=case):
            surface = wing(case, lifting_line=solver != "vlm")
            if polar is not None:
                for section in surface.sections:
                    section.airfoil = polar
            settings = vt.SolverSettings(solver_type=solver, n_panels=STRIPS // 2,
                                         n_chord=2 * CHORDWISE if solver == "vlm" else None)
            aircraft = vt.Aircraft(surfaces=[surface], ref_point=np.array([0.25, 0.0, 0.0]))
            result = vt.analyze(aircraft, vt.FlightCondition(V_inf=30.0, alpha=4.0 * DEG, h=h), settings)
            return {m.side: m.H for m in vt.hinge_moments(result)}["right"]

        free_lattice, free_line = moment(None, "vlm"), moment(None, "nonlinear")
        polar = section_polar(height)
        lattice = moment(height, "vlm") / free_lattice - 1.0
        now = moment(height, "nonlinear", polar) / free_line - 1.0
        keep = hinge._image_free_lift_angle
        hinge._image_free_lift_angle = lambda *args: None
        try:
            former = moment(height, "nonlinear", polar) / free_line - 1.0
        finally:
            hinge._image_free_lift_angle = keep
        rows.append(dict(ar=ar, height=height, lattice=lattice, now=now, former=former))
    return rows


def ground_hinge_table(rows: list[dict]) -> str:
    """Return the table of the ground increment of the hinge moment (Markdown)."""
    text = ["| aspect ratio | h [chord] | lattice | ground polar, former | ground polar, now |", "|---|---|---|---|---|"]
    for row in rows:
        text.append(f"| {row['ar']} | {row['height']:g} | {100 * row['lattice']:+.1f} % | "
                    f"{100 * row['former']:+.1f} % | {100 * row['now']:+.1f} % |")
    return "\n".join(text)


def main() -> int:
    """Print the tables."""
    vt.gpu.set_device("cpu")
    rows = measure()
    print(summary_table(rows))
    worst = worst_cancellation(rows)
    print(worst["case"], errors(worst, "former")[1], errors(worst, "now")[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        print(load_position_table(load_position_rows()))
        print(basic_load_table(basic_load_rows()))
        print(lateral_table(lateral_rows()))
        print(pitch_damping_table(pitch_damping_rows()))
        print(mach_table(mach_rows()))
        print(hinge_table(hinge_rows()))
        print(ground_moment_table(ground_moment_rows()))
        print(ground_hinge_table(ground_hinge_rows()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
