"""Refresh measured values in the README and manuals on the CPU.

Run ``python validation/document_numbers.py`` from the repository root.
Add ``--check`` to report stale output without changing the files.
The examples stop before plotting. The script runs no tuner, timing
comparison or external solver.

Two sections need a GPU: the agreement of the mixed-precision Tenuon solve
(with a CUDA build of Tenuon) and the difference of the float32 results of the
GPU. The script keeps the stored text of a section that the machine cannot
measure.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import math
import os
import warnings
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np

import ventorum as vt
from ventorum import gpu
from ventorum.aero.vortex import kernel_cache_scope
from ventorum.airfoil import airfoil
from ventorum.core.axes import rotation_body_to_stability
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.solver import PanelSolver
from ventorum.panel2d.viscous import solve_viscous
from ventorum.reference.analytic import circular_wing_cl_alpha
from ventorum.solvers.factory import make_solver
from ventorum.solvers.rate_derivatives import rate_axes_transform
from ventorum.solvers.relaxed_wake import FACE_LEAKAGE_LIMIT, relax_wake
from ventorum.utils.parallel import blas_single_thread

ROOT = Path(__file__).resolve().parents[1]


def quick_start() -> str:
    """Return the printed output of the README wing at 4 deg and 50 m/s."""
    wing = vt.LiftingSurface(name="Wing", semi_span=4.0, sections=[
        vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0),
    ])
    result = vt.analyze(wing, alpha_deg=4.0, V_inf=50.0,
                        settings=vt.SolverSettings(solver_type="vlm", n_panels=24, n_chord=4))
    totals = result.totals
    return "\n".join([
        f"CL = {totals.CL:.4f}, CDi = {totals.CDi:.6f}",
        f"Converged: {result.converged}",
        totals.trust.summary_str(),
        *totals.trust.warnings,
    ])


def update_readme(text: str, output: str) -> str:
    """Replace only the marked quick-start output. Refuse ambiguous markers."""
    start = "<!-- quickstart-output:start -->"
    end = "<!-- quickstart-output:end -->"
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) > text.index(end):
        raise ValueError("Expected one ordered pair of quickstart-output markers.")
    return text[:text.index(start) + len(start)] + f"\n```text\n{output}\n```\n" + text[text.index(end):]


def _example(name: str, count: int):
    """Run the example and collect the actual histories before it rounds the summaries."""
    path = ROOT / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = []

    class Complete(Exception):
        """Stop before the unused descent case and the plots."""

    def collect(title, result):
        results.append(result)
        if len(results) == count:
            raise Complete

    module._print_summary = collect
    try:
        with blas_single_thread():
            module.main()
    except Complete:
        return module, results
    raise ValueError(f"Expected {count} histories from {path.name}.")


def _flight_examples() -> dict[str, str]:
    """Return the lift, moment and pitch excursions [deg] of the two flight examples."""
    _, (pitch, gust, shear) = _example("14_time_response", 3)
    flight, (free, damped) = _example("15_free_flight", 2)
    return {
        "time-response": (
            "In `examples/14_time_response.py`, the flapped wing has aspect ratio 6, "
            "`n_panels=6, n_chord=8`, `V_inf = 25 m/s` and `alpha = 3 deg`. "
            f"With pitch and flap motion, `CL` ranges from {min(pitch.CL):.3f} to {max(pitch.CL):.3f} "
            f"and `Cm` ranges from {min(pitch.Cm):.3f} to {max(pitch.Cm):.3f}. "
            f"The 2 m/s 1-cosine gust gives a peak `CL` of {max(gust.CL):.3f}. "
            f"The logarithmic headwind shear at `h/c = 0.6` gives a peak `CL` of {max(shear.CL):.3f}."
        ),
        "start-load": (
            f"For the aircraft in `examples/15_free_flight.py` at alpha = {math.degrees(flight.ALPHA):g} deg "
            f"with 8 chordwise panels, CL is {free.CL[0]:.3f} at t = 0 and the steady CL is {free.base.totals.CL:.3f}."
        ),
        "free-flight": (
            f"In `examples/15_free_flight.py`, the wing-tail aircraft has a mass of {flight.MASS:g} kg "
            f"and I_yy = {flight.INERTIA[1, 1]:g} kg m^2. It flies at {flight.V_INF:g} m/s "
            f"and alpha = {math.degrees(flight.ALPHA):g} deg with z and pitch free. "
            f"With steady trim, a {math.degrees(flight.DOUBLET_AMPLITUDE):g} deg sine elevator doublet "
            f"gives a minimum pitch of {math.degrees(min(free.pitch)):.3f} deg. "
            f"With the pitch damper `delta = doublet + {flight.PITCH_DAMPER_GAIN:.2f} pitch_dot`, "
            f"the minimum is {math.degrees(min(damped.pitch)):.3f} deg."
        ),
    }


def _panel_solver(aircraft, settings) -> PanelSolver:
    """Build the free-air panel solver for a single wing in the manual."""
    (wing,) = aircraft.surfaces
    mesh = mesh_lifting_surface(
        wing, [airfoil(section.shape).coords for section in wing.sections],
        n_chord=settings.n_chord, n_span=settings.n_panels, spacing=settings.spacing,
        chord_spacing=settings.panel_chord_spacing, half=settings.use_symmetry,
    )
    return PanelSolver(mesh, S_ref=aircraft.S_ref, b_ref=aircraft.b_ref, c_ref=aircraft.c_ref,
                       ref_point=aircraft.moment_reference(), kutta=settings.panel_kutta,
                       backend=settings.panel_backend)


def _yaw_rates(aircraft, condition, settings) -> tuple[float, float]:
    """Return near-field and Trefftz yaw damping [-] in stability axes.

    Use the central differences of tests/test_panel3d_rotation_pressure.py.
    The body rates are in rad/s. The step is in units of 2 V / b.
    """
    step = 0.01
    rate = step * 2.0 * condition.V_inf / aircraft.b_ref

    # The last pair applies a pure stability yaw rate for Cn_trefftz.
    axes = [(1, 0), (0, 1), (-math.sin(condition.alpha), math.cos(condition.alpha))]
    states = [replace(condition, p=sign * p * rate, r=sign * r * rate)
              for p, r in axes for sign in (1, -1)]
    if settings.solver_type == "panel3d":
        # The wing and free-air wake are symmetric. PanelSolver solves
        # both parities on the half mesh, including the roll and yaw rates.
        totals = _panel_solver(aircraft, settings).solve_conditions(states)
    else:
        # All six right-hand sides share one vortex-lattice matrix.
        rp = aircraft.moment_reference()
        solver = make_solver(settings.solver_type)
        lattice = solver.build(aircraft, settings, condition, ref_point=rp)
        with kernel_cache_scope(lattice):
            results = solver.solve_batch(lattice, states, settings, aircraft.S_ref, aircraft.b_ref,
                                         aircraft.c_ref, ref_point=rp, continuation=False)
        totals = [result.totals for result in results]

    # Rotate the body derivatives, including the roll moment and roll rate.
    matrix = np.zeros((6, 3))
    for column in (0, 2):
        pos, neg = totals[column], totals[column + 1]
        matrix[3, column] = (pos.Cl - neg.Cl) / (2 * step)
        matrix[5, column] = (pos.Cn - neg.Cn) / (2 * step)
    rotation = rotation_body_to_stability(condition.alpha)
    near = rate_axes_transform(matrix, rotation, aircraft.b_ref, aircraft.c_ref)[5, 2]
    far = (totals[4].Cn_trefftz - totals[5].Cn_trefftz) / (2 * step)
    return near, far


def _tip_lift_ratio() -> float:
    """Return Cl_freestream / Cl [-] on the tip strip at 4 deg with zero body rates."""
    wing = vt.LiftingSurface(semi_span=3.0, sections=[
        vt.WingSection(eta, chord, shape="0012") for eta, chord in ((0.0, 1.0), (1.0, 0.4))
    ])
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=16, n_chord=8,
                                 spacing="cosine", panel_backend="numba")
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(4.0))
    strips = vt.analyze(wing, condition=condition, settings=settings).spanwise[0]
    tip = np.argmax(strips.y)
    if not strips.Cl[tip] > 0.0:
        raise ValueError("The tip lift example requires positive strip lift.")
    return strips.Cl_freestream[tip] / strips.Cl[tip]


def _tip_lift() -> str:
    """Compare the tip lift coefficients [-] for positive strip lift."""
    difference = 100.0 * (_tip_lift_ratio() - 1.0)
    return (
        "The wing has a linear taper ratio of 0.4 and 16 cosine strips per semi-span. "
        "With positive strip lift and zero body rates, "
        f"`Cl_freestream` exceeds `Cl` by {difference:.2f} % on the tip strip."
    )


def _wing_parts(spacing: str | None, count: int, solver: str, even: int | None = None) -> tuple:
    """Return CL [-], CDi over CL squared [-] and the lattice of a rectangular wing.

    The wing has the chord 1 m and the semi-span 3 m. It is one surface when
    *spacing* is None. Otherwise it has three parts that meet at half of the
    semi-span, with *count* strips on each part of one side and the spacing
    *spacing* on all parts. *even* gives the middle part this number of even
    strips on each side.
    """
    def part(name: str, semi_span: float, **options) -> vt.LiftingSurface:
        return vt.LiftingSurface(name=name, semi_span=semi_span, **options,
                                 sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])

    if spacing is None:
        surfaces = [part("wing", 3.0)]
    else:
        outer = part("outer", 1.5, position=np.array([0.0, 1.5, 0.0]), is_symmetric=False)
        middle = part("middle", 1.5) if even is None else part("middle", 1.5, spacing="uniform", n_panels=even)
        surfaces = [middle, outer, outer.mirrored()]
    aircraft = vt.Aircraft(surfaces=surfaces, S_ref=6.0, b_ref=6.0, c_ref=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = vt.analyze(aircraft, vt.FlightCondition(alpha=math.radians(4.0)),
                            vt.SolverSettings(solver_type=solver, n_panels=count, n_chord=4, spacing=spacing or "auto"))
    totals = result.totals
    return totals.CL, totals.CDi / totals.CL**2, result.details["lattice"]


def _joint_widths() -> str:
    """Compare a wing in three parts with the same wing as one surface [%]."""
    lattice, line = _wing_parts(None, 160, "vlm"), _wing_parts(None, 160, "linear")
    rows = ["| spacing of the parts | strips on each part | width ratio at the joint | $C_L$, lattice "
            "| $C_{Di}/C_L^2$, lattice | $C_L$, lifting line | $C_{Di}/C_L^2$, lifting line |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for spacing in ("half-cosine", "auto"):
        for count in (8, 16, 32, 80):
            lift, drag, mesh = _wing_parts(spacing, count, "vlm")
            middle, outer = (mesh.width[surface.strips] for surface in mesh.surfaces[:2])
            parts = _wing_parts(spacing, count, "linear")
            values = [lift / lattice[0], drag / lattice[1], parts[0] / line[0], parts[1] / line[1]]
            rows.append(f"| `{spacing}` | {count} | {outer[0] / middle[-1]:.1f} | "
                        + " | ".join(f"{100.0 * (value - 1.0):+.3f} %" for value in values) + " |")
    return "\n".join(rows)


def _inflow_wake() -> str:
    """Compare the lift [-] of a flat circular wing in sideslip with the exact value, and give the rating.

    Sideslip only turns the loads of a circle, so the exact lift is that of the
    angle of attack in the plane of the stream.
    """
    angle = np.linspace(0.0, np.pi / 2, 41)
    chord = np.maximum(2.0 * np.cos(angle), 0.02)
    wing = vt.LiftingSurface(semi_span=1.0, sections=[
        vt.WingSection(eta, c, x_le=1.0 - 0.5 * c) for eta, c in zip(np.sin(angle), chord, strict=True)
    ])
    alpha = math.radians(4.0)
    rows = ["| sideslip | exact $C_L$ | $C_L$, 20 strips | rating | $C_L$, 40 strips | rating | $C_L$, 40 strips, body wake |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for beta in (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 27.0):
        condition = vt.FlightCondition(V_inf=30.0, alpha=alpha, beta=math.radians(beta))
        exact = circular_wing_cl_alpha() * math.asin(math.sin(alpha) * math.cos(condition.beta))
        cells = [f"{beta:g} deg", f"{exact:.3f}"]
        for count, wake in ((20, "freestream"), (40, "freestream"), (40, "body")):
            settings = vt.SolverSettings(solver_type="vlm", n_panels=count, n_chord=4, wake_alignment=wake)
            totals = vt.analyze(wing, condition=condition, settings=settings).totals
            cells += [f"{totals.CL:.3f}", totals.trust.rating][: 1 if wake == "body" else 2]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _joint_ratios() -> str:
    """Compare the wing in three parts with the wing as one surface for several width ratios at the joint [%]."""
    solvers = ("vlm", "linear")
    one = {solver: _wing_parts(None, 160, solver) for solver in solvers}
    rows = ["| even strips on the middle part | width ratio at the joint | $C_L$, lattice | $C_{Di}$, lattice "
            "| $C_L$, lifting line | $C_{Di}$, lifting line |", "| --- | --- | --- | --- | --- | --- |"]
    for even in (8, 15, 31, 77, 230):
        cells = []
        for solver in solvers:
            lift, drag, mesh = _wing_parts("half-cosine", 12, solver, even)
            middle, outer = (mesh.width[surface.strips] for surface in mesh.surfaces[:2])
            cells += [lift / one[solver][0], drag * lift**2 / (one[solver][1] * one[solver][0]**2)]
        rows.append(f"| {even} | {outer[0] / middle[-1]:.1f} | "
                    + " | ".join(f"{100.0 * (value - 1.0):+.3f} %" for value in cells) + " |")
    return "\n".join(rows)


@contextlib.contextmanager
def _separate_edges() -> Iterator[None]:
    """Leave the edges of the surfaces at a joint where the definition puts them."""
    from unittest import mock

    from ventorum.geometry import lattice as lattice_module
    from ventorum.geometry import lattice_cache

    with mock.patch.object(lattice_module, "_close_joints", lambda *args: None):
        lattice_cache.clear()
        yield
    lattice_cache.clear()


def _ring_reference():
    """Return the module tests/ring_reference.py: closed vortex rings without a core and without a join rule."""
    from importlib import util

    spec = util.spec_from_file_location("ring_reference", ROOT / "tests" / "ring_reference.py")
    rings = util.module_from_spec(spec)
    spec.loader.exec_module(rings)
    return rings


def _joint_lines() -> str:
    """Compare joints whose edges part with closed vortex rings, with the edges on one line and with the edges of the definition.

    The differences are in percent of the force and of the induced drag. The
    strips have one width, and the rings have the same strips and rows.
    """
    rings, strips = _ring_reference(), 24
    upright = {"is_symmetric": False, "dihedral": 0.5 * math.pi, "spacing": "uniform"}
    flat = [vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)]

    def tail(angle: float, height: float) -> vt.Aircraft:
        fin = vt.LiftingSurface("fin", semi_span=1.5, n_panels=strips, sections=flat, **upright)
        plane = vt.LiftingSurface("tailplane", semi_span=1.5, n_panels=strips, spacing="uniform", sections=flat,
                                  position=np.array([0.0, 0.0, 1.5 + height]), incidence=math.radians(angle))
        return vt.Aircraft(surfaces=[fin, plane], S_ref=3.0, b_ref=3.0, c_ref=1.0)

    def wing(angle: float, height: float) -> vt.Aircraft:
        main = vt.LiftingSurface("wing", semi_span=3.0, n_panels=2 * strips, spacing="uniform",
                                 sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0, twist=-math.radians(angle))])
        plate = vt.LiftingSurface("winglet", semi_span=0.6, n_panels=2 * strips // 3, position=np.array([0.0, 3.0, height]),
                                  sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.5, x_le=0.25)], **upright)
        return vt.Aircraft(surfaces=[main, plate, plate.mirrored()], S_ref=6.0, b_ref=6.0, c_ref=1.0)

    def solve(aircraft: vt.Aircraft) -> vt.IntegratedResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return vt.analyze(aircraft, vt.FlightCondition(alpha=math.radians(4.0), beta=math.radians(5.0)),
                              vt.SolverSettings(solver_type="vlm", n_chord=8)).totals

    rows = ["| joint | edges apart, over the strip width | $C_L$, rings | $C_Y$, rings | $C_L$ | $C_Y$ | $C_{Di}$ "
            "| $C_L$, edges of the definition | $C_Y$, edges of the definition | $C_{Di}$, edges of the definition |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    cases = [(f"tailplane with {angle:+g} deg" if angle else f"tailplane {1e3 * abs(height):g} mm too low", tail, rings.tail_on_fin,
              "tail_incidence", strips, angle, height) for angle, height in ((0.3, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, -0.01))]
    cases += [(f"winglet, washout {angle:g} deg" if angle else f"winglet {1e3 * height:g} mm too high", wing, rings.wing_with_winglets,
               "washout", 2 * strips, angle, height) for angle, height in ((0.3, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 0.01))]
    for name, make, reference, key, count, angle, height in cases:
        closed = reference(1.0, 0.0, incidence=4.0, sideslip=5.0, strips=count, **{key: angle, "height": height})
        joined = solve(make(angle, height))
        with _separate_edges():
            apart = solve(make(angle, height))
        force, cells = math.hypot(closed["CL"], closed["CY"]), []
        for totals in (joined, apart):
            cells += [100.0 * (totals.CL - closed["CL"]) / force, 100.0 * (totals.CY - closed["CY"]) / force, 100.0 * (totals.CDi / closed["CDi"] - 1.0)]
        text = " | ".join(f"{value:+.1f} %".replace("-0.0", "0.0").replace("+0.0", "0.0") for value in cells)
        gap = max(abs(height), 0.75 * math.sin(math.radians(abs(angle)))) * strips / 1.5
        rows.append(f"| {name} | {gap:.2f} | {closed['CL']:.4f} | {closed['CY']:.4f} | {text} |")
    return "\n".join(rows)


def _fold_loads() -> str:
    """Compare the near-field and the far-field side force of a wing with vertical winglets [-]."""
    rows = ["| strips on each part | 1 chordwise panel | 4 chordwise panels | 16 chordwise panels |",
            "| --- | --- | --- | --- |"]
    for count in (8, 16, 32):
        parts = [vt.LiftingSurface(name=name, semi_span=span, spacing="cosine", **options, sections=[
            vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)]) for name, span, options in (
                ("wing", 3.0, {}),
                ("winglet", 1.0, {"position": np.array([0.0, 3.0, 0.0]), "is_symmetric": False, "dihedral": 0.5 * math.pi}))]
        aircraft = vt.Aircraft(surfaces=[*parts, parts[1].mirrored()], S_ref=6.0, b_ref=6.0, c_ref=1.0)
        cells = []
        for n_chord in (1, 4, 16):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                totals = vt.analyze(aircraft, vt.FlightCondition(alpha=math.radians(5.0), beta=math.radians(5.0)),
                                    vt.SolverSettings(solver_type="vlm", n_panels=count, n_chord=n_chord)).totals
            cells.append(f"{totals.CY / totals.CY_farfield:.3f}")
        rows.append(f"| {count} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


@contextlib.contextmanager
def _open_edges() -> Iterator[None]:
    """Leave the edges of the controls at the joints of the lattice open."""
    from unittest import mock

    from ventorum.geometry import lattice as lattice_module
    from ventorum.geometry import lattice_cache

    def no_joins(surfaces: list, *args: object) -> tuple[list, dict, list]:
        return [(None, None)] * len(surfaces), {}, [[] for _ in surfaces]

    with mock.patch.object(lattice_module, "_joins_across_joints", no_joins):
        lattice_cache.clear()
        yield
    lattice_cache.clear()


def _held_edges() -> str:
    """Compare a T-tail with a deflected rudder with and without the held edge of the rudder.

    The fin has a span of 1.5 m and the tailplane a span of 3 m. The chord is
    1 m, the hinge is at 0.7 of it, and the reference area is 3 m^2.
    """
    def solve(deflection: float, count: int) -> vt.SolverResult:
        ends = [vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)]
        fin = vt.LiftingSurface("fin", semi_span=1.5, is_symmetric=False, dihedral=0.5 * math.pi, sections=ends, n_panels=count, spacing="uniform",
                                controls=[vt.ControlSurface("rudder", 0.0, 1.0, hinge_x_c=0.7, deflection=math.radians(deflection))])
        plane = vt.LiftingSurface("tailplane", semi_span=1.5, position=np.array([0.0, 0.0, 1.5]), sections=ends, n_panels=count, spacing="uniform")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return vt.analyze(vt.Aircraft(surfaces=[fin, plane], S_ref=3.0, b_ref=3.0, c_ref=1.0), vt.FlightCondition(alpha=0.0),
                              vt.SolverSettings(solver_type="vlm", n_chord=10))

    rows = ["| rudder | strips on each part | $C_L$, open | $C_Y$, open | $C_{Di}$, open | $C_L$ | $C_Y$ | $C_{Di}$ |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for deflection in (1.0, 5.0, 10.0, 20.0):
        for count in (8, 16, 32):
            with _open_edges():
                free = solve(deflection, count).totals
            held = solve(deflection, count).totals
            values = " | ".join(f"{t.CL:+.4f} | {t.CY:+.4f} | {t.CDi:.5f}" for t in (free, held))
            rows.append(f"| {deflection:.0f} deg | {count} | {values} |")
    return "\n".join(rows)


def _joint_chords() -> str:
    """Compare joints of different chords with a closed vortex-ring lattice, with and without the join of the two surfaces.

    The rings are those of tests/ring_reference.py, which has no vortex core
    and no join rule. The differences are in percent of the force.
    """
    from unittest import mock

    from ventorum.geometry import lattice as lattice_module
    from ventorum.geometry import lattice_cache

    rings = _ring_reference()
    upright = {"is_symmetric": False, "dihedral": 0.5 * math.pi, "spacing": "uniform"}

    def section(place: float, chord: float, start: float = 0.0) -> vt.WingSection:
        return vt.WingSection(place, chord, x_le=start)

    def wing(chord: float, start: float) -> vt.Aircraft:
        main = vt.LiftingSurface("wing", semi_span=3.0, n_panels=24, spacing="uniform", sections=[section(0.0, 1.0), section(1.0, 1.0)])
        plate = vt.LiftingSurface("winglet", semi_span=0.6, n_panels=4, position=np.array([start, 3.0, 0.0]),
                                  sections=[section(0.0, chord), section(1.0, 0.5 * chord, 0.25 * chord)], **upright)
        return vt.Aircraft(surfaces=[main, plate, plate.mirrored()], S_ref=6.0, b_ref=6.0, c_ref=1.0)

    def tail(chord: float, start: float) -> vt.Aircraft:
        fin = vt.LiftingSurface("fin", semi_span=1.5, n_panels=8, sections=[section(0.0, 1.0), section(1.0, 1.0)], **upright)
        plane = vt.LiftingSurface("tailplane", semi_span=1.5, n_panels=16, spacing="uniform", position=np.array([start, 0.0, 1.5]),
                                  sections=[section(0.0, chord), section(1.0, chord)])
        return vt.Aircraft(surfaces=[fin, plane], S_ref=3.0, b_ref=3.0, c_ref=1.0)

    def solve(aircraft: vt.Aircraft) -> vt.IntegratedResult:
        lattice_cache.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return vt.analyze(aircraft, vt.FlightCondition(alpha=math.radians(4.0), beta=math.radians(5.0)),
                              vt.SolverSettings(solver_type="vlm", n_chord=8)).totals

    rows = ["| surfaces | chord | start | $C_L$, rings | $C_Y$, rings | $C_L$ | $C_Y$ | $C_{Di}$ | $C_L$, not joined | $C_Y$, not joined | $C_{Di}$, not joined |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, make, reference in (("wing and winglets", wing, rings.wing_with_winglets), ("tailplane on a fin", tail, rings.tail_on_fin)):
        for chord, start in ((0.5, 0.0), (0.5, 0.25), (0.5, 0.5), (1.0, 0.0), (2.0, -0.5)):
            closed = reference(chord, start, incidence=4.0, sideslip=5.0)
            joined = solve(make(chord, start))
            with mock.patch.object(lattice_module, "JOIN_MIN_COMMON", 2.0):
                apart = solve(make(chord, start))
            force, cells = math.hypot(closed["CL"], closed["CY"]), []
            for totals in (joined, apart):
                cells += [100.0 * (totals.CL - closed["CL"]) / force, 100.0 * (totals.CY - closed["CY"]) / force,
                          100.0 * (totals.CDi / closed["CDi"] - 1.0)]
            text = [f"{value:+.1f} %".replace("-0.0", "0.0").replace("+0.0", "0.0") for value in cells]
            if chord == 1.0:
                text[3:] = ["-"] * 3
            rows.append(f"| {name} | {chord:g} m | {start:g} m | {closed['CL']:.4f} | {closed['CY']:.4f} | {' | '.join(text)} |")
    lattice_cache.clear()
    return "\n".join(rows)


def _joint_slits() -> str:
    """Compare a wing with a flap that ends at a joint with the wing as one surface [%].

    The wing has the chord 1 m and the semi-span 4 m. The flap is on the inner
    half, with the hinge at 0.75 of the chord. The slit is open when the join
    of the flap does not continue across the joint.
    """
    from ventorum.core.trust import _joint_slit_error, error_band

    def solve(parts: int, deflection: float, count: int) -> vt.SolverResult:
        ends = [vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)]
        flap = vt.ControlSurface("flap", 0.0, 0.5 if parts == 1 else 1.0, hinge_x_c=0.75, deflection=math.radians(deflection))
        if parts == 1:
            surfaces = [vt.LiftingSurface("wing", semi_span=4.0, sections=ends, controls=[flap])]
        else:
            outer = vt.LiftingSurface("outer", semi_span=2.0, sections=ends, position=np.array([0.0, 2.0, 0.0]), is_symmetric=False)
            surfaces = [vt.LiftingSurface("inner", semi_span=2.0, sections=ends, controls=[flap]), outer, outer.mirrored()]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return vt.analyze(vt.Aircraft(surfaces=surfaces, S_ref=8.0, b_ref=8.0, c_ref=1.0), vt.FlightCondition(alpha=math.radians(4.0)),
                              vt.SolverSettings(solver_type="vlm", n_panels=count * (3 - parts), n_chord=4))

    def percent(value: float, reference: float) -> str:
        text = f"{100.0 * (value / reference - 1.0):+.1f} %"
        return "0.0 %" if text[1:] == "0.0 %" else text

    rows = ["| flap | strips on each part | gap over strip width | $C_L$, slit | $C_{Di}$, slit | change of $C_L$ with the flap, slit "
            "| predicted error of $C_L$, slit | band | $C_L$, join | $C_{Di}$, join |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for deflection in (1.0, 5.0, 15.0):
        for count in (12, 24, 48):
            one, rest_one, closed = solve(1, deflection, count), solve(1, 0.0, count), solve(2, deflection, count)
            with _open_edges():
                parts, rest = solve(2, deflection, count), solve(2, 0.0, count)
            mesh = parts.details["lattice"]
            gap = max(slit[4] for slit in mesh.geom_cache["flap_field"]["slits"])
            error = _joint_slit_error(mesh, parts.details["gamma"])
            a, b, c = parts.totals, one.totals, closed.totals
            rows.append(f"| {deflection:.0f} deg | {count} | {gap:.2f} | {percent(a.CL, b.CL)} | {percent(a.CDi, b.CDi)} | "
                        f"{percent(a.CL - rest.totals.CL, b.CL - rest_one.totals.CL)} | {100.0 * error:.1f} % | "
                        f"{error_band(error)} | {percent(c.CL, b.CL)} | {percent(c.CDi, b.CDi)} |")
    return "\n".join(rows)


def _yaw_wing() -> vt.Aircraft:
    """Return the NACA 0012 wing of span 8 m for the yaw and speed checks."""
    wing = vt.LiftingSurface(semi_span=4.0, sections=[
        vt.WingSection(eta, 1.0, x_le=-0.25, shape="0012") for eta in (0.0, 1.0)
    ])
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    return aircraft


def _upper_row_speed_errors(counts: tuple[int, ...], reference: int) -> dict[int, np.ndarray]:
    """Return relative speed errors [-] on the first upper row at 4 deg.

    Interpolate the reference speed ratio at the same x [m] on each
    span station. All meshes use the same 16 strips per semi-span.
    """
    aircraft = _yaw_wing()
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(4.0))

    def upper(n_chord):
        settings = vt.SolverSettings(solver_type="panel3d", n_panels=16, n_chord=n_chord)
        result = vt.analyze(aircraft, condition=condition, settings=settings)
        mesh = result.details["mesh"]
        centroid = mesh.nodes[mesh.panels].mean(axis=1)
        keep = (np.asarray(mesh.kind) == "surface") & (np.asarray(mesh.side) == 1)
        speed = np.sqrt(1.0 - np.asarray(result.details["cp"]))
        return centroid[keep], speed[keep], np.asarray(mesh.chord_index)[keep]

    fine_c, fine_v, _ = upper(reference)
    errors = {}
    for count in counts:
        c, v, ci = upper(count)
        row = []
        for k in np.flatnonzero((ci == 0) & (c[:, 1] > 0.0)):
            station = np.flatnonzero(np.abs(fine_c[:, 1] - c[k, 1]) < 1e-6)
            station = station[np.argsort(fine_c[station, 0])]
            row.append(v[k] / np.interp(c[k, 0], fine_c[station, 0], fine_v[station]) - 1.0)
        errors[count] = np.array(row)
    return errors


def _row_speed() -> str:
    """Return the median speed errors [-] of the yaw-rate wing without rotation."""
    errors = _upper_row_speed_errors((16, 24, 32), reference=48)
    values = [f"{100 * np.median(row):.1f} % with {n}" for n, row in errors.items()]
    return (
        "On the rectangular NACA 0012 wing of aspect ratio 8 at 4 deg, use 16 strips per semi-span "
        "and zero body rates. Interpolate the speed on a 48-panel reference chord at the same "
        "streamwise position and span station. The median relative speed error of the first upper "
        f"row is {values[0]}, {values[1]} and {values[2]} chordwise panels."
    )


def _yaw_damping() -> str:
    """Compare yaw damping [-] at 4 deg on the NACA 0012 wing of span 8 m."""
    aircraft = _yaw_wing()
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(4.0))
    lattice = vt.SolverSettings(solver_type="vlm", n_panels=40, n_chord=8)
    vlm_near, vlm_far = _yaw_rates(aircraft, condition, lattice)
    rates = {}
    # On 16 x 32, folding changes the central difference beyond the
    # round-off tolerance. Keep the full system for this mesh.
    for span, chord, fold in ((16, 16, True), (24, 24, True), (32, 32, True), (16, 32, False)):
        settings = vt.SolverSettings(solver_type="panel3d", n_panels=span, n_chord=chord,
                                     panel_backend="numba", use_symmetry=fold)
        rates[span, chord] = _yaw_rates(aircraft, condition, settings)
    near, far = rates[16, 16]
    return (
        f"The near-field stability $C_{{n_r}}$ is {near:.6f} on the 16 x 16 mesh and {vlm_near:.6f} "
        "on the 40 x 8 vortex lattice (a known limit, marked `xfail` in `tests/test_panel3d_rotation_pressure.py`). "
        f"With chord refinement it is {rates[24, 24][0]:.6f} on 24 x 24, {rates[32, 32][0]:.6f} on 32 x 32 "
        f"and {rates[16, 32][0]:.6f} on 16 x 32. The far-field value from `Cn_trefftz` does not use the surface "
        f"gradient. It is {far:.6f} on 16 x 16, {rates[24, 24][1]:.6f} on 24 x 24 and {rates[32, 32][1]:.6f} on 32 x 32. "
        f"On 16 x 16 its magnitude exceeds the lattice near-field value by {100 * (far / vlm_near - 1):.1f} % "
        f"and the lattice far-field value by {100 * (far / vlm_far - 1):.1f} %."
    )


#: Chord Reynolds numbers of the 2D section table [-].
_PANEL2D_RE = (1e5, 3e5, 1e6, 3e6)
#: NACA sections of the 2D table and the angle of every row [deg].
_PANEL2D_SECTIONS = ("0012", "4412")
_PANEL2D_ALPHA = 4.0
#: Stored points of the sections of the 2D table (160 panels) [-].
_PANEL2D_POINTS = 161


def _re_label(re: float) -> str:
    """Return a short label of a Reynolds number [-] ("1e5" for 100000)."""
    mantissa, exponent = f"{re:.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def _panel2d_reynolds() -> str:
    """Return the Reynolds-number table of NACA 0012 and 4412 at 4 deg (Markdown)."""
    lines = ["| Chord Re | Section | Converged | Cl | Cd | Cm |",
             "| ---: | --- | --- | ---: | ---: | ---: |"]
    for re in _PANEL2D_RE:
        for code in _PANEL2D_SECTIONS:
            section = airfoil(code, n_points=_PANEL2D_POINTS)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                row = solve_viscous(section, _PANEL2D_ALPHA, re)
            values = [f"{float(v):.6f}" if np.isfinite(v) else "n/a" for v in (row.Cl, row.Cd, row.Cm)]
            ok = "yes" if row.converged else "no"
            lines.append(f"| {_re_label(re)} | NACA {code} | {ok} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def _span_convergence() -> str:
    """Return Trefftz induced drag [-] and the observed orders at 4 deg."""
    condition = vt.FlightCondition(alpha=math.radians(4.0))
    rows = ["| wing | $C_{Di}$, 8 / 16 / 32 / 64 panels | observed order |", "| --- | --- | --- |"]
    for name, span, sweep, taper in (
        ("rectangular, AR 8", 8.0, 0.0, 1.0),
        ("swept 30 deg, AR 5", 5.0, 30.0, 1.0),
        ("tapered 0.5, AR 8", 1.0, 0.0, 0.5),
    ):
        root = 1.0 if taper == 1 else 2 * span / (8 * (1 + taper))
        sections = [
            vt.WingSection(eta, chord, x_le=-0.25 * chord if taper != 1 else None, shape="0012")
            for eta, chord in ((0.0, root), (1.0, root * taper))
        ]
        wing = vt.LiftingSurface(semi_span=span / 2, sweep_le=math.radians(sweep), sections=sections)
        aircraft = vt.Aircraft(surfaces=[wing])
        aircraft.compute_reference_values()
        drag = []
        for count in (8, 16, 32, 64):
            settings = vt.SolverSettings(solver_type="panel3d", n_panels=count, n_chord=16,
                                         panel_kutta="morino", panel_backend="numba")
            # The table needs only the Trefftz drag. Avoid the strip loads and trust report.
            drag.append(_panel_solver(aircraft, settings).solve(condition).CDi_trefftz)
        increments = np.diff(drag)
        orders = np.log2(increments[:-1] / increments[1:])
        values = " / ".join(f"{value:.7f}" for value in drag)
        rows.append(f"| {name} | {values} | {orders[0]:.2f}, {orders[1]:.2f} |")
    return "\n".join(rows)


def _relaxed(aircraft, condition, settings, length: float = 2.0):
    """Return the rigid VLM result and its relaxed wake for a free length in chords."""
    with warnings.catch_warnings():
        # The wake status goes into the text. Do not print the warnings.
        warnings.simplefilter("ignore", RuntimeWarning)
        rigid = vt.analyze(aircraft, condition, settings)
        return rigid, relax_wake(rigid, length=length)


def _swept_flap_wake(flap_deg: float, h: float | None, n_panels: int = 8, length: float = 2.0):
    """Relax the wake of the swept flapped wing of the theory manual.

    The wing has 4 m span, 1 m chord, 45 deg sweep and a full-span flap
    hinged at 0.75 chord. The angle of attack is 10 deg. Moments are about
    the point 1.25 m aft of the root leading edge. h [m] is the height
    of that point, or None for free air.
    """
    wing = vt.LiftingSurface(semi_span=2.0, sweep_le=math.radians(45.0), sections=[
        vt.WingSection(eta, 1.0) for eta in (0.0, 1.0)
    ], controls=[vt.ControlSurface(hinge_x_c=0.75, deflection=math.radians(flap_deg))])
    aircraft = vt.Aircraft(surfaces=[wing], ref_point=np.array([1.25, 0.0, 0.0]))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=n_panels, n_chord=4,
                                 spacing="uniform", use_symmetry=False)
    condition = vt.FlightCondition(V_inf=50.0, alpha=math.radians(10.0), h=h)
    return _relaxed(aircraft, condition, settings, length)


def _wake_status(wake) -> str:
    """Return the result of the wake iteration in a few words."""
    if wake.converged:
        return "converged"
    if "met the iteration test" in wake.trust_note:
        return "leakage above the limit"
    return "paths not converged"


def _wake_reason(wake) -> str:
    """Return the reason [text] why the paths stopped, without the leakage sentence."""
    reason = wake.trust_note.split("Wake did not converge. ", 1)[1]
    return reason.split(" The peak face leakage", 1)[0].split(" Returning", 1)[0]


def relaxed_wake_sections() -> dict[str, str]:
    """Return the measured relaxed-wake sections of the user and theory manuals."""
    limit = f"{100 * FACE_LEAKAGE_LIMIT:.3g}%"
    rows = [
        "| Condition | Flap [deg] | ΔCL | ΔCm | Peak leakage | Result |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, flap, h in (("Ground effect", 10.0, 0.6), ("Free air", 30.0, None)):
        rigid, wake = _swept_flap_wake(flap, h)
        rows.append(
            f"| {name} | {flap:g} | {wake.totals.CL - rigid.totals.CL:+.7f} | {wake.totals.Cm - rigid.totals.Cm:+.7f} "
            f"| {100 * wake.face_residual:.1f}% | {_wake_status(wake)} |"
        )
    _, fine = _swept_flap_wake(10.0, 0.6, n_panels=12)
    flap = "\n".join(rows) + (
        f"\n\nThe limit of the peak leakage is {limit} of flight speed. A result with "
        "\"leakage above the limit\" met the iteration test of the paths and loads, "
        "but `converged` is False. With 12 strips per half-span, the peak in ground effect reached "
        f"{100 * fine.face_residual:.1f}% of flight speed ({_wake_status(fine)})."
    )

    pitch = []
    for length in (2.0, 4.0):
        rigid, wake = _swept_flap_wake(30.0, None, length=length)
        pitch.append((wake.totals.Cm - rigid.totals.Cm, wake))
    (short, near), (long, far) = pitch
    sign = "The sign of the pitch change is unresolved." if short * long < 0 else "The sign of the pitch change is the same."
    free_length = (
        f"The change in `Cm` from the rigid value was {short:+.7f} at 2 chords and {long:+.7f} at 4 chords. "
        f"The peak leakage was {100 * near.face_residual:.1f}% and {100 * far.face_residual:.1f}% of flight speed, "
        f"against the limit of {limit}. The results are \"{_wake_status(near)}\" at 2 chords "
        f"and \"{_wake_status(far)}\" at 4 chords. {sign}"
    )

    # A plain rectangular wing of aspect ratio 6 at low clearance.
    wing = vt.LiftingSurface(semi_span=3.0, sections=[vt.WingSection(eta, 1.0) for eta in (0.0, 1.0)])
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4)
    _, low = _relaxed(wing, vt.FlightCondition(alpha=math.radians(8.0), h=0.25), settings)
    clearance = (
        "For example, take a plain rectangular wing with 1 m chord and aspect ratio 6 at alpha = 8 deg "
        "and h/c = 0.25. Use 8 strips per half-span on the default spacing and 4 chordwise panels. "
    )
    if low.converged:
        clearance += f"The wake converged after {low.iterations} updates."
    else:
        clearance += f"The wake stopped after {low.iterations} updates with the message \"{_wake_reason(low)}\""
    return {"relaxed-wake-flap": flap, "relaxed-wake-length": free_length, "relaxed-wake-clearance": clearance}


def _body_mesh_sections() -> dict[str, str]:
    """Return the measured default body mesh sentences [-]: the Munk error and the mesh penalty."""
    from validation.panel3d_body_mesh import measure_spheroids

    from ventorum.core.trust import panel3d_body_checks

    rows = measure_spheroids()
    f_lo = min(row["fineness"] for row in rows)
    f_hi = max(row["fineness"] for row in rows)
    errors = [row["error"] for row in rows]
    # The body_resolution penalty of each default spheroid mesh, from the trust rule itself.
    penalties = [
        panel3d_body_checks({"body_meshes": [{
            "name": "Spheroid", "n_rings": 32, "n_circ": 32, "profile": "spheroid",
            "volume_error": row["volume_error"],
        }]})[0]["body_resolution"]
        for row in rows
    ]
    return {
        "body-mesh-default": (
            f"At the default 32 x 32 body mesh counts, the Munk moment error of spheroid bodies "
            f"from fineness {f_lo:g} to {f_hi:g} ranges from {100.0 * min(errors):+.2f} % to "
            f"{100.0 * max(errors):+.2f} % against the exact Lamb value "
            "(validation/panel3d_body_mesh.py)."
        ),
        "body-mesh-penalty": (
            f"The graded body mesh rule gives these default spheroid meshes the penalty "
            f"{min(penalties):.3f} to {max(penalties):.3f} (factor `body_resolution`). The factor also "
            "acts on a wing with bodies: it enters the sum of the cap penalties, so where the cap sets "
            "the score (for example in ground effect, where the ground proximity penalty lowers the cap), "
            "the penalty of a default spheroid fuselage lowers the score of a wing with bodies by up to "
            "this value, and a rating near a band limit can drop one band. Where the calibrated error "
            "model sets the score (usually in free air), the penalty does not change the score."
        ),
    }


def _rounded_body(radius: float, nose: float, middle: float, tail: float, intervals: int = 12):
    """Return a round body [m]: an elliptic nose, a cylinder of length *middle* and an elliptic tail."""
    from ventorum.bodies import SlenderBody

    angle = np.linspace(0.0, 0.5 * math.pi, intervals + 1)
    x = np.concatenate((nose * (1.0 - np.cos(angle)), nose + middle + tail * np.sin(angle)))
    size = 2.0 * radius * np.concatenate((np.sin(angle), np.cos(angle)))
    size[-1] = 0.0
    keep = np.append(True, np.diff(x) > 0.0)
    return SlenderBody(x[keep], size[keep], size[keep])


def _body_length_factor() -> str:
    """Compare the finite-length factor [-] of the isolated body moment with the 3D panel method."""
    from ventorum.bodies import isolated_loads, lamb_factor

    condition = vt.FlightCondition(alpha=math.radians(2.0))
    settings = vt.SolverSettings(solver_type="panel3d", panel_body_n_rings=16, panel_body_n_circ=32)
    rows = ["| Nose, cylinder, tail [diameters] | Fineness | Panel method | Factor | Difference |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for radius, *parts in ((0.5, 4.0, 0.0, 4.0), (0.5, 1.0, 4.0, 3.0), (0.9, 1.5, 3.5, 3.0), (0.9, 6.0, 0.0, 3.0),
                           (0.5, 6.0, 0.0, 2.5)):
        body = _rounded_body(radius, *parts)
        factor = lamb_factor(body.fineness())
        slender = isolated_loads(body, condition, 1.0, 1.0, 1.0).Cm / factor
        aircraft = vt.Aircraft(surfaces=[], bodies=[body], S_ref=1.0, b_ref=1.0, c_ref=1.0)
        panel = vt.analyze(aircraft, condition, settings).totals.Cm / slender
        shape = ", ".join(f"{length / (2.0 * radius):.2f}" for length in parts)
        rows.append(f"| {shape} | {body.fineness():.2f} | {panel:.3f} | {factor:.3f} | {100 * (factor / panel - 1):+.1f} % |")
    return "\n".join(rows)


def _body_section_factor() -> str:
    """Compare the factors [-] of the isolated body moments of elliptic sections with the 3D panel method."""
    from ventorum.bodies import isolated_loads

    angle = math.radians(1.0)
    settings = vt.SolverSettings(solver_type="panel3d", panel_body_n_rings=12, panel_body_n_circ=32)
    rows = ["| Height at the nose and at the tail [widths] | Pitch, panel method | Pitch, factor | Difference "
            "| Yaw, panel method | Yaw, factor | Difference |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for nose, tail in ((0.6, 0.6), (1.6, 1.6), (1.0, 0.4), (0.4, 1.0)):
        body = _rounded_body(0.5, 2.0, 4.0, 2.0, intervals=8)
        body.height = body.width * np.interp(body.x, [2.0, 6.0], [nose, tail])
        aircraft = vt.Aircraft(surfaces=[], bodies=[body], S_ref=1.0, b_ref=1.0, c_ref=1.0)
        cells = []
        for size, name, condition in ((body.width, "Cm", vt.FlightCondition(alpha=angle)),
                                      (body.height, "Cn", vt.FlightCondition(alpha=0.0, beta=angle))):
            # The slender limit is pi/2 times the integral of the square of a piecewise linear width or height.
            square = np.diff(body.x) @ (size[1:]**2 + size[1:] * size[:-1] + size[:-1]**2) / 3.0
            slender = 0.5 * math.pi * square * angle
            panel = abs(getattr(vt.analyze(aircraft, condition, settings).totals, name)) / slender
            factor = abs(getattr(isolated_loads(body, condition, 1.0, 1.0, 1.0), name)) / slender
            cells.append(f"{panel:.3f} | {factor:.3f} | {100 * (factor / panel - 1):+.1f} %")
        rows.append(f"| {nose:g}, {tail:g} | {' | '.join(cells)} |")
    return "\n".join(rows)


def _body_open_end() -> str:
    """Compare the isolated loads of round bodies with an open end with the boundary solution."""
    from validation.open_end import compare, table

    return table(compare())


def _body_field_sections() -> dict[str, str]:
    """Return the comparison of the body load in the field of a wing with the panel model."""
    from validation.body_field import compare, compare_clear, load_layouts, sections

    return sections(compare(load_layouts()), compare_clear())


def _wing_body_example() -> dict[str, str]:
    """Return the printed loads of the wing-body example, without the notes of the result."""
    path = ROOT / "examples" / "16_wing_body.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    printed = io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(printed):
        warnings.simplefilter("ignore", RuntimeWarning)
        module.main()
    loads = printed.getvalue().split("Notes:")[0].rstrip()
    return {"wing-body-example": f"```text\n{loads}\n```"}


def _body_gap_threshold() -> str:
    """Return the small wing-body gap threshold sentence [-]."""
    from ventorum.core import trust

    threshold = float(trust._PANEL3D_BODY_GAP_RATIO)
    return (
        f"The small wing-body gap trust note applies below {threshold:.1f} local panel size(s) "
        "(derived by validation/panel3d_body_gap.py from the measured mesh-pair spread)."
    )


def _body_trust_rules() -> str:
    """Return the sentence of the body trust rule numbers [-] from the code constants."""
    from ventorum.core import trust
    from ventorum.panel3d.body_mesh import BODY_MIN_N_CIRC, BODY_MIN_N_RINGS

    factors = ", ".join(f"{profile} {value:.2f}" for profile, value in sorted(trust._PANEL3D_BODY_VOLUME_FACTOR.items()))
    ground_lo, ground_hi = trust._PANEL3D_BODY_GROUND_BIAS_PERCENT
    cm_lo, cm_hi = trust._PANEL3D_BODY_GAP_CM_PERCENT
    warn, lower, low = trust._PANEL3D_BODY_INCIDENCE_DEG
    force = trust._PANEL3D_BODY_FORCE_LEVELS
    return (
        f"The body mesh settings refuse fewer than {BODY_MIN_N_RINGS} axial base intervals "
        f"(`panel_body_n_rings`) and fewer than {BODY_MIN_N_CIRC} circumferential panels "
        "(`panel_body_n_circ`). The graded body mesh rule predicts the Munk moment error as the "
        f"volume factor of the body profile ({factors}) times the error of the enclosed volume of "
        f"the body mesh. A linear body (straight lines between its stations) has in addition {trust._PANEL3D_BODY_CORNER_ERROR:g} "
        "times the sum over its convex corners "
        "(validation/panel3d_body_mesh.py --volume-table and --corner-table). The pressure force check of a "
        "body alone measures the pressure drag on q times the largest body section area: it gives the "
        f"penalty {trust.PANEL3D_PENALTY_RESOLUTION_STRONG:.2f} above {force['spheroid']:g} for a spheroid. The level of a "
        f"linear body is {force['linear']:g} times the square of its largest convex corner over "
        f"{trust._PANEL3D_BODY_FORCE_CORNER_DEG:g} deg, or {force['concave']:g} times the square of its largest concave corner "
        f"over {trust._PANEL3D_BODY_FORCE_CORNER_DEG:g} deg when this is larger, and at least that of a spheroid. A linear body gets a note without a "
        f"penalty above {trust._PANEL3D_BODY_FORCE_NOTE_LEVEL:g} (validation/panel3d_body_mesh.py --force-table). A body alone with a blunt end "
        f"gets the penalty {trust._PANEL3D_PENALTY_BODY_BLUNT_END:.2f} (factor `body_blunt_end`). A body "
        f"alone in ground effect gets at least the ground penalty {trust._PANEL3D_PENALTY_BODY_GROUND:.2f} "
        f"and the note that the ground suction force of the default body mesh was {ground_lo} to "
        f"{ground_hi} % low on the measured cases (validation/panel3d_body_mesh.py --ground); a wing "
        "with bodies in ground effect gets the note only. A body "
        f"at an incidence of {warn:.1f} deg or more gets a warning; from {lower:.1f} deg the rating "
        f"is one band lower, and from {low:.1f} deg it is also at most LOW. At the smallest measured "
        f"wing-body gaps the body Cm changed by {cm_lo} to {cm_hi} % between two wing meshes "
        "(validation/panel3d_body_gap.py)."
    )


def _body_corner_model(corners: list[dict]) -> str:
    """Return how the rating of linear bodies follows the error of the moment [-], on two sets of bodies.

    *corners* are the rows of the corner table. The other bodies are not in
    it. The second table gives the error and the rating of one hull with four
    nose cones at four axial counts.
    """
    from validation import panel3d_body_mesh as measurement

    other = measurement.measure_corner_table(measurement.CHECK_COUNTS, measurement._check_bodies())
    lines = ["| Round linear bodies | Axial intervals | Meshes | Band of the error | One band too high | "
             "More than one band too high | Too low |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for label, group in (("of the derivation", corners), ("other bodies", other)):
        bodies = len({row["body"] for row in group})
        for rows in measurement.split_by_intervals(group):
            rings = [row["n_rings"] for row in rows]
            counts = measurement.count_ratings(rows)
            lines.append(f"| {bodies} {label} | {min(rings)} to {max(rings)} | {len(rows)} | {counts['right']} | "
                         f"{counts['high']} | {counts['higher']} | {counts['low']} |")
    intervals, noses, around, length = (4, 8, 16, 28), (0.3, 0.6, 1.0, 3.0), measurement.BODY_N_CIRC, 6.0
    lines += ["", f"The error of the moment and the rating of a cylinder of {length:g} D with a nose cone and a tail cone of "
              f"2.5 D, with {around} panels around the body:", "",
              "| Nose cone (largest corner) | " + " | ".join(f"{n} intervals" for n in intervals) + " |",
              "| --- |" + " --- |" * len(intervals)]
    for nose in noses:
        rows = {row["n_rings"]: row for row in corners
                if row["body"] == f"cylinder of {length:g} D, nose cone {nose:g} D" and row["n_circ"] == around}
        cells = [f"{100.0 * rows[n]['error']:+.1f} %, {rows[n]['rating']}" for n in intervals]
        lines.append(f"| {nose:g} D ({rows[intervals[0]]['corner_deg']:.0f} deg) | {' | '.join(cells)} |")
    return "\n".join(lines)


def _body_force_levels(corners: list[dict]) -> str:
    """Return what the pressure force check of a body alone sees and misses, from the measured forces [-].

    *corners* are the rows of the corner table of ``validation/panel3d_body_mesh.py``.
    """
    from validation import panel3d_body_mesh as measurement
    from ventorum.core import trust

    counts = measurement.count_force_levels(corners)
    turns = [row["corner_deg"] for row in corners]
    limit = f"{100.0 * measurement.ERROR_BAND_MODERATE:g} %"
    steep = f"{measurement.STEEP_CORNER_DEG:g} deg"
    ratings = [f"| {label} | {group['meshes']} | {group['wrong']} | {group['missed']} |" for label, group in zip(
        (f"below {steep}", f"{steep} or more"), measurement.count_corner_ratings(corners).values())]
    concave = measurement.measure_corner_table(measurement.CONCAVE_COUNTS, measurement._concave_bodies())
    concave_counts = measurement.count_force_levels(concave)
    concave_turns = [row["concave_deg"] for row in concave]
    hulls = measurement.measure_wrong_hulls()

    def hull_line(rows: list[dict], corner: str, kind: str) -> str:
        """Return what the level sees of the wrong solutions *rows* of hulls with corners of one *kind*."""
        errors, turns = [100.0 * abs(row["error"]) for row in rows], [row[corner] for row in rows]
        seen = sum(abs(row["force"]) > trust._body_force_level([row]) for row in rows)
        return (f"{len({row['body'] for row in rows})} hulls with {kind} corners of up to {min(turns):.0f} to {max(turns):.0f} "
                f"deg: {seen} of {len(rows)} solutions are above the level. Their moment error is {min(errors):.0f} to "
                f"{max(errors):.0f} %.")

    ground = max(abs(row["force"]) for row in measurement.measure_smooth_ground())
    small = measurement.measure_small_gaps()
    default = (measurement.BODY_N_RINGS, measurement.BODY_N_CIRC)
    fine, coarse = (max(abs(row["force"]) for row in small if ((row["n_rings"], row["n_circ"]) == default) == same)
                    for same in (True, False))
    coarse_counts = max((row["n_rings"], row["n_circ"]) for row in small if (row["n_rings"], row["n_circ"]) != default)
    wrong = measurement.measure_wrong_sources()
    alphas = list(dict.fromkeys(row["alpha_deg"] for row in wrong))
    lines = ["| Fineness | " + " | ".join(f"Force at {alpha:g} deg" for alpha in alphas) + " |",
             "| ---: |" + " ---: |" * len(alphas)]
    for fineness in dict.fromkeys(row["fineness"] for row in wrong):
        cells = [f"{row['force']:.3f}" for row in wrong if row["fineness"] == fineness]
        lines.append(f"| {fineness:g} | {' | '.join(cells)} |")
    return (
        f"Linear bodies: {len(corners)} meshes of {len({row['body'] for row in corners})} round bodies with corners of "
        f"{min(turns):.0f} to {max(turns):.0f} deg. The Munk moment error is below {limit} on {counts['right']} meshes. Of "
        f"these, {counts['right_above_note']} are above the note level and {counts['right_above_level']} above the level "
        f"of the penalty. The error is {limit} or more on {counts['wrong']} meshes. Of these, "
        f"{counts['wrong_above_note']} are above the note level, and {counts['wrong'] - counts['wrong_above_level']} are "
        "below the level of the penalty.\n\n"
        "The ratings of the same meshes against the error of the moment. A rating of MODERATE or HIGH says that the error is "
        f"below {limit}, so it is too high for the meshes of the last column:\n\n"
        f"| Largest corner | Meshes | Error of {limit} or more | Of these, rated MODERATE or HIGH |\n"
        "| --- | ---: | ---: | ---: |\n" + "\n".join(ratings) + "\n\n"
        f"Concave corners: {len(concave)} meshes of {len({row['body'] for row in concave})} round bodies with a flare or a rear "
        f"step, with concave corners of {min(concave_turns):.0f} to {max(concave_turns):.0f} deg. The error is below {limit} on "
        f"{concave_counts['right']} meshes, and {concave_counts['right_above_level']} of them are above the level of the "
        "penalty.\n\n"
        "Wrong solutions, with wrong sources on one half of a hull:\n\n"
        f"* {hull_line([row for row in hulls if row['concave_deg'] < 1.0], 'corner_deg', 'convex')}\n"
        f"* {hull_line([row for row in hulls if row['concave_deg'] >= 1.0], 'concave_deg', 'concave')}\n\n"
        f"Spheroids: near the ground, the largest force of a correct solution was {ground:.4f}. In gaps of "
        f"{' and '.join(f'{gap:g}' for gap in measurement.SMALL_GAPS)} diameters to the ground or to a second spheroid it was "
        f"{fine:.4f} on the default mesh and {coarse:.4f} on meshes of {coarse_counts[0]} x {coarse_counts[1]} and coarser. "
        f"The table gives the force of a wrong solution, when wrong sources on one half of the body change the Munk moment "
        f"by {limit}:\n\n"
        + "\n".join(lines)
    )


def _power_of_ten_above(value: float) -> str:
    """Return the next power of ten above two times *value* [-], for example ``"1e-12"`` for 1.1e-13.

    The factor two keeps the text the same when the measured value changes a
    little from run to run.
    """
    return f"1e{math.ceil(math.log10(2.0 * value))}"


def _stored_section(key: str, reason: str, stored: str | None) -> str:
    """Return the text of the section *key* in *stored*, the content of the include file (None reads it).

    *reason* says why this machine cannot measure the section.
    """
    if stored is None:
        include = ROOT / "docs" / "_measured.inc"
        stored = include.read_text(encoding="utf-8") if include.exists() else ""
    start, end = f"<!-- {key}:start -->\n", f"\n<!-- {key}:end -->"
    if stored.count(start) != 1 or stored.count(end) != 1:
        raise ValueError(f"The include file has no stored {key} section. Run this script on a machine that can measure "
                         f"it ({reason})")
    return stored.split(start)[1].split(end)[0]


def _float32_difference(stored: str | None = None) -> str:
    """Return the statement about the float32 results of the GPU [-] with the cases that it comes from.

    On a machine without a usable GPU, return the text of this section in
    *stored*, the content of the include file (None reads it).
    """
    from validation import gpu_float32_difference as measurement

    reason = measurement.unavailable_reason()
    if reason is not None:
        return _stored_section("float32-difference", reason, stored)
    rows = measurement.measure()

    def group(name: str) -> tuple[str, int, int]:
        """Return the bound [-], the panels of the vortex lattice and the strips of the lifting lines of one group."""
        own = [row for row in rows if row["group"] == name]
        counts = {row["solver"]: row["panels"] for row in own}
        return (_power_of_ten_above(max(row[key] for row in own for key in measurement.COEFFICIENTS)),
                counts["vlm"], counts["linear"])

    (small, small_panels, small_strips), (large, large_panels, large_strips) = group("small"), group("large")
    (angle,), sweep = measurement.GROUPS["large"]["angles"]
    return (
        f"For a tapered wing with a tail, the float32 results of the GPU and the float64 results of the CPU differ in CL, CDi "
        f"and Cm by less than {small} relative on small lattices ({small_panels} panels of the vortex lattice, {small_strips} "
        f"strips of the linear and nonlinear lifting lines, one angle of {angle:g} deg) and by less than {large} relative on "
        f"larger lattices ({large_panels} panels, {large_strips} strips, one angle and a sweep of {len(sweep)} angles from "
        f"{sweep[0]:g} to {sweep[-1]:g} deg), in free air and in ground effect with the reference point at h = "
        f"{measurement.HEIGHT_M:.1f} m. A difference is relative to the largest value of the coefficient in the case: a "
        "coefficient near zero can differ more relative to its own value (measured with "
        "`validation/gpu_float32_difference.py`; the exact values depend on the GPU)."
    )


def _tenuon_mixed_solve(stored: str | None = None) -> str:
    """Return the agreement sentence [-] of the mixed-precision Tenuon solve.

    On a machine without a CUDA build of Tenuon, return the text of this
    section in *stored*, the content of the include file (None reads it).
    """
    from validation import panel3d_tenuon_solve as measurement

    reason = measurement.unavailable_reason()
    if reason is not None:
        return _stored_section("tenuon-mixed-solve", reason, stored)
    free, ground = measurement.measure()
    if any(row["solver"] != "tenuon_mixed" or row["refinement_fallback"] for row in (free, ground)):
        raise ValueError("The mixed-precision mode did not run, or its float64 LU fallback ran.")
    bounds = [_power_of_ten_above(max(row["CL"], row["CDi"], row["Cm"])) for row in (free, ground)]
    steps = max(row["refinement_steps"] for row in (free, ground))
    return (
        f"On the half mesh of a tapered NACA 0012 wing with {free['unknowns']} unknowns (alpha "
        f"{measurement.ALPHA_DEG:g} deg, V_inf = {measurement.SPEED:g} m/s), the float64 mixed solve on the GPU and the CPU "
        f"numpy reference differ in CL, CDi and Cm by less than {bounds[0]} relative in free air and by less than "
        f"{bounds[1]} relative in ground effect at h = {ground['height_m']:.1f} m, with at most {steps} refinement steps "
        "(measured with `validation/panel3d_tenuon_solve.py`; the exact values depend on the GPU)."
    )


def _load_ground_spread():
    """Load the ground-spread measurement script from validation."""
    path = ROOT / "validation" / "panel3d_ground_spread.py"
    spec = importlib.util.spec_from_file_location("_panel3d_ground_spread", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ground_spread_text(spread, data: dict, thin: dict) -> str:
    """Return the table of the ground lift gain and its summary (Markdown).

    *data* and *thin* are the measurements of the main section and of the
    control section with almost no thickness (``measure`` of the script).
    A measurement without the stated trend raises ``RuntimeError``.
    """
    spread.check_trend(data)
    alphas = sorted(data)
    low = spread.differences({alphas[0]: data[alphas[0]]})
    high = spread.differences({alphas[-1]: data[alphas[-1]]})
    n_panels, n_chord = spread.SUMMARY_MESH
    return (
        f"{spread.summary_table(data)}\n\n"
        f"The wings are rectangular with a NACA {spread.SHAPE} section, on a {n_panels} x {n_chord} mesh "
        "(spanwise panels per semi-span x chordwise panels). "
        f"At {alphas[0]:g} deg the difference is between {min(low):+.0f} % and {max(low):+.0f} %. "
        f"At {alphas[-1]:g} deg it is between {min(high):+.0f} % and {max(high):+.0f} %. "
        f"With a NACA {spread.THIN_SHAPE} section the largest difference in the same cases is "
        f"{max(map(abs, spread.differences(thin))):.0f} %. Thus the section thickness causes the difference "
        "at low lift, under both height definitions."
    )


def _ground_spread() -> str:
    """Measure the main and the control section and return the text of the manual."""
    spread = _load_ground_spread()
    data, thin = (spread.measure(spread.SUMMARY_MESH, spread.SUMMARY_GAPS, shape=shape)
                  for shape in (spread.SHAPE, spread.THIN_SHAPE))
    return ground_spread_text(spread, data, thin)


def _thick_wing_rule() -> str:
    """Return the conditions of the thick-wing ground rule from its constants (Markdown)."""
    from ventorum.core import _thick_wing as rule
    from ventorum.core.trust import _rating_from_score

    heights = []
    for name, solver in (("Vortex lattice", "vlm"), ("3D panel method", "panel3d")):
        high, low = rule.HEIGHTS[solver]
        first, second = (f"{rating if rating == 'UNRELIABLE' else f'at most {rating}'} (penalty {penalty:.2f})"
                         for penalty in rule.PENALTIES[solver] for rating in [_rating_from_score(1.0 - penalty)])
        heights.append(f"  - {name}: below {high:g} the rating is {first}. Below {low:g} it is {second}.\n")
    return (
        "- Height: the clearance ratio h_min/c_max is below the limits of the solver.\n" + "".join(heights) +
        f"- Thickness: the mean streamwise t/c of the main wing is {rule.MIN_THICKNESS:g} or more. The chord is the "
        "weight of the mean over the span.\n"
        f"- Lift: the lift coefficient $C_L$ is below the limit ${rule.LIFT_FACTOR:g}\\,\\cos^2\\Lambda\\,"
        "\\frac{AR}{AR + 2}\\,\\sqrt{t/c}\\,\\ln(\\bar c/\\bar h)$. A zero or a negative lift is also a low lift."
    )


def _thick_wing_limits() -> str:
    """Return the measured lift limits of the thick-wing ground rule (Markdown)."""
    from validation import thick_wing_ground as measurement

    return measurement.text(measurement.measure())


def _lifting_line_ground() -> str:
    """Return the ground lift difference of the lifting lines from the lattice (Markdown)."""
    from validation import lifting_line_ground as measurement

    def listed(values) -> str:
        *first, last = (f"{value:g}" for value in values)
        return f"{', '.join(first)} and {last}"

    strips, panels = measurement.MESH
    rows = measurement.measure()
    centres = measurement.height_centres(rows, "vlm")
    return (
        f"{measurement.summary_table(rows)}\n\n"
        f"The table gives the range over unswept wings without camber at {listed(measurement.ALPHA_VALUES_DEG)} deg. "
        f"The aspect ratios are {listed(measurement.AR_VALUES)}. The taper ratios are "
        f"{listed(measurement.TAPER_VALUES)}. The mesh has {strips} strips per semi-span, with {panels} chordwise "
        "panels in the lattice. Between two of these heights, the height centre of the lattice is "
        f"{min(centres):.0f} % to {max(centres):.0f} % of the reference chord aft of the quarter chord."
    )


def _lifting_line_long_wing() -> str:
    """Return the circulation error of the lifting lines on very long wings (Markdown)."""
    from validation import nonlinear_line_speed as measurement

    previous = vt.gpu.get_device()
    vt.gpu.set_device("cpu")
    try:
        table = measurement.long_wing_table(measurement.LONG_TABLE)
    finally:
        vt.gpu.set_device(previous)
    return (
        f"{table}\n\n"
        "The table gives the difference of the circulation from the exact value, at the middle of the left and of the "
        f"right half. The wing has an aspect ratio of {measurement.LONG_AR:g}, a constant chord and "
        f"{measurement.LONG_STRIPS} strips per semi-span. The angle of attack is {measurement.LONG_TABLE[0].alpha:g} deg."
    )


def _lifting_line_round_tips() -> str:
    """Return the chordwise speed and the lift of the nonlinear lifting line on round tips (Markdown)."""
    from validation import nonlinear_line_speed as measurement

    previous = vt.gpu.get_device()
    vt.gpu.set_device("cpu")
    try:
        table = measurement.round_tip_table()
        solves, lift = measurement.round_tips()
    finally:
        vt.gpu.set_device(previous)
    first, last = measurement.ROUND_TIP_ALPHAS_DEG[0], measurement.ROUND_TIP_ALPHAS_DEG[-1]
    ratios = [value for values in measurement.ROUND_TIP_WINGS.values() for value in values]
    return (
        f"{table}\n\n"
        "The chordwise speed has the induced velocity of the linear solution, and $V$ is the free-stream speed. The "
        "sections have no camber. The smallest tip chord is 2 % of the root chord. The script "
        f"`validation/nonlinear_line_speed.py` solves such wings with aspect ratios from {min(ratios):g} to "
        f"{max(ratios):g} and with {measurement.ROUND_TIP_STRIPS[0]} to {measurement.ROUND_TIP_STRIPS[-1]} strips per "
        f"semi-span, at {first:g} to {last:g} deg. The number of solves without convergence is {solves.measured}. The "
        f"largest difference of CL from the linear solver is {lift.measured} %."
    )


def _lifting_line_section_angle() -> str:
    """Return the section angle of the linear lifting line and of its coupling against the nonlinear one (Markdown)."""
    from validation import nonlinear_line_speed as measurement

    previous = vt.gpu.get_device()
    vt.gpu.set_device("cpu")
    try:
        rows = measurement.section_angle_rows()
    finally:
        vt.gpu.set_device(previous)

    def largest(part: list[dict]) -> str:
        values = [measurement.largest_angle_differences(part, model) for model in ("linear", "coupling")]
        worst = {key: max(abs(value[key]) for value in values) for key in values[0]}
        return (f"{worst['stall']:.2f} deg, {worst['angle']:.2f} deg, {worst['drag']:.2f} % and "
                f"{worst['lift']:.2f} %")

    free = [row for row in rows if row["h"] is None]
    ground = [row for row in rows if row["h"] is not None]
    camber = measurement.ANGLE_CAMBERS[-1]
    shown = [row for row in rows if row["alpha_L0"] == camber and (row["sweep"] or row["beta"] in (0.0, 20.0))]
    attached = measurement.ATTACHED_ALPHA_DEG
    return (
        f"{measurement.section_angle_table(shown)}\n\n"
        "The wing has an aspect ratio of 8 and a constant chord. Its polar has the maximum lift 10 deg above the "
        "zero-lift angle and a sharp lift loss after it. The first stall warning is the first angle of attack with "
        "this warning, in steps of 0.25 deg. The last two columns give the largest difference of the section angle "
        f"and the difference of the profile drag from the nonlinear solver, {attached:g} deg above the zero-lift "
        f"angle. In all {len(free)} cases in free air (with and without camber), the largest differences of the stall "
        f"warning, the section angle, the profile drag and CL are {largest(free)}. In the {len(ground)} cases near the "
        f"ground, they are {largest(ground)}."
    )


def _lifting_line_ground_polar() -> str:
    """Return the lift increments of the lifting lines with ideal ground polars in their sections (Markdown)."""
    from validation import nonlinear_line_speed as measurement

    def listed(values) -> str:
        *first, last = (f"{value:g}" for value in values)
        return f"{', '.join(first)} and {last}"

    previous = vt.gpu.get_device()
    vt.gpu.set_device("cpu")
    try:
        rows = {solver: measurement.ground_polar_rows(solver=solver) for solver in measurement.SOLVERS}
        line = measurement.ground_polar_rows(gaps=measurement.GROUND_POLAR_CAMBER_GAPS, section=measurement.MEAN_LINE,
                                             solver="linear")
        long_wings = {solver: [measurement.ground_polar_long_wing(name, solver=solver) for name in ("ground", "twice")]
                      for solver in measurement.SOLVERS}
        one_polar = measurement.one_polar_errors()
        thick = measurement.thick_polar_errors()
    finally:
        vt.gpu.set_device(previous)

    def span(rows: list[dict], name: str, reference: str = "free") -> str:
        errors = [row[name] - row[reference] for row in rows]
        return f"{min(errors):+.2f} % to {max(errors):+.2f} %"

    ar, alpha_deg = measurement.GROUND_POLAR_TABLE
    linear, nonlinear = (rows[solver] for solver in ("linear", "nonlinear"))
    return (
        f"{measurement.ground_polar_table(rows)}\n\n"
        f"The table gives the lift increment near the ground in per cent of the free-air CL, for a rectangular wing of "
        f"aspect ratio {ar:g} at {alpha_deg:g} deg. The section is an ideal flat plate. In all {len(linear)} cases (aspect "
        f"ratios {listed(measurement.ground_script.AR_VALUES)} at {listed(measurement.ground_script.ALPHA_VALUES_DEG)} "
        "deg), the increment with the ground polar differs from that with the free-air polar by "
        f"{span(linear, 'ground')} for the linear solver and {span(nonlinear, 'ground')} for the nonlinear solver. When "
        f"the image is counted twice, the difference is {span(linear, 'twice')} and {span(nonlinear, 'twice')}. At mid-span "
        "of a very long wing, the lift differs from that of the plate by "
        f"{long_wings['linear'][0]:+.2f} % (linear) and {long_wings['nonlinear'][0]:+.2f} % (nonlinear). When the image is "
        f"counted twice, it differs by {long_wings['linear'][1]:+.2f} % and {long_wings['nonlinear'][1]:+.2f} %.\n\n"
        "A ground polar also holds the effect of the shape of the mean line, which one vortex per strip does not have. "
        f"With polars of the NACA 4402 mean line, the increment of the linear solver differs by "
        f"{span(line, 'ground', 'lattice')} from that of the vortex lattice on this mean line, in {len(line)} cases. With "
        f"the free-air polar, the difference is {span(line, 'free', 'lattice')}.\n\n"
        "The next table is for one polar at other heights. It gives the difference of the CL of the linear solver from "
        "the CL with the free-air polar, in per cent, for the same wing. The section has a zero-lift angle of -4 deg.\n\n"
        f"{measurement.one_polar_table(one_polar)}\n\n"
        "A section with thickness changes more with the height than this ideal section. The next table is for the "
        f"NACA {measurement.THICK_SECTION} section, with polars of the 2D panel method, on the same wing. It gives the "
        "difference of the CL of the linear solver from the CL with the polar of the height of the wing, in per "
        f"cent.\n\n{measurement.one_polar_table(thick)}"
    )


def _v1_line_ground_polar() -> str:
    """Return the lift increments of the coupled models with an ideal ground polar (Markdown)."""
    from validation import v1_line_ground_polar as measurement

    def listed(values) -> str:
        *first, last = (f"{value:g}" for value in values)
        return f"{', '.join(first)} and {last}"

    def limits(model: str) -> str:
        errors = measurement.identity_errors(rows, model)
        return f"{min(errors):+.2f} % to {max(errors):+.2f} %"

    rows = measurement.measure()
    ar, alpha_deg = measurement.TABLE_CASE
    strips, panels = measurement.MESH
    apart = max(abs(row["quarter_chord_line"][1] - row["lattice"][1]) for row in rows)
    return (
        f"{measurement.summary_table(measurement.table_rows(rows))}\n\n"
        f"The table is for a rectangular wing of aspect ratio {ar:g} at {alpha_deg:g} deg. All models have {strips} strips "
        f"per semi-span, and the lattice has {panels} chordwise panels. The lifting line has its section point at the "
        "three-quarter chord or at the quarter chord. The ranges below also include the aspect ratios "
        f"{listed(measurement.AR_VALUES)} at {listed(measurement.ALPHA_VALUES_DEG)} deg. The coupled minus the inviscid "
        f"increment is {limits('lattice')} for the lattice and {limits('line')} for the lifting line with the section "
        "point at the three-quarter chord. With the section point at the quarter chord, the coupled increment is within "
        f"{apart:.2f} % of the coupled lattice."
    )


def _v1_ground_camber() -> str:
    """Return the lift differences of the lattice coupling with ideal ground polars of thin sections (Markdown)."""
    from validation import v1_ground_camber as measurement

    long_wing, wing, one = measurement.measure()
    worst = max(abs(value) for row in long_wing.values() for value in row.values())
    if worst > measurement.LONG_WING_LIMIT:
        raise RuntimeError(f"A long wing does not have the lift of its ground polar: {worst:.2f} %.")
    return (
        f"The middle strip of a rectangular wing of aspect ratio {measurement.LONG_WING[0]:g} at {measurement.ALPHA_DEG:g} deg has "
        f"the lift of its polar within {worst:.2f} %. The rest is the small-angle form of the relation. The first table gives "
        f"the difference in per cent.\n\n{measurement.summary_table(long_wing)}\n\n"
        f"The second table compares the coupled `CL` of a wing of aspect ratio {measurement.WING[0]:g} with the lattice "
        f"without polars, in per cent. The flap has {100.0 * (1.0 - measurement.HINGE):g} % of the chord. The lattice has "
        f"{measurement.N_CHORD} chordwise panels. In the last rows, the coupling gets one polar of the section without the "
        f"flap at the height of the wing, and it adds the flap.\n\n{measurement.summary_table(wing)}\n\n"
        f"The third table has one polar at all heights. It gives the difference of the `CL` of the same wing from its `CL` "
        f"with a polar of its own height, in per cent. The thin section has a zero-lift angle of "
        f"{measurement.SECTIONS['zero-lift angle -4 deg'].alpha_l0_deg:g} deg and ideal polars. The NACA 0012 polars are "
        f"inviscid and have the effect of the thickness.\n\n{measurement.summary_table(one)}"
    )


def _v1_panel_short_table() -> str:
    """Return the lift errors of the coupled 3D panel method with a short polar table (Markdown)."""
    from validation import v1_panel_short_table as measurement

    rows = measurement.measure()
    first, last = measurement.COMPLETE_DEG
    apart = max(abs(row["estimate"] - row["CL"]) for row in rows)
    return (
        f"{measurement.summary_table(rows)}\n\n"
        "The rows are in the order of the largest correction on a strip outside the table. All wings have uniform "
        f"strips and {measurement.N_CHORD} chordwise panels per side. The errors compare the result with the complete "
        f"table from {first:g} to {last:g} deg. In these cases, the estimate is within {apart:.1f} % of CL of the error."
    )


def _v1_lattice_short_table() -> str:
    """Return the lift errors of the coupled lattice and lifting line with a short polar table (Markdown)."""
    from validation import v1_panel_short_table as measurement

    rows = [row for model in ("vlm", "llt") for row in measurement.measure(measurement.LATTICE_CASES, model)]
    apart = max(abs(row["estimate"] - row["CL"]) for row in rows)
    return (
        f"{measurement.summary_table(rows)}\n\n"
        f"The wings and the polar are the same. The vortex lattice has {measurement.N_CHORD_LATTICE} chordwise panels. "
        f"The estimate is within {apart:.1f} % of CL of the error."
    )


def _v1_ground_short_table() -> str:
    """Return the lift errors of the coupled lattice and lifting line with a short polar table near the ground (Markdown)."""
    from validation import v1_panel_short_table as measurement

    rows = measurement.measure_ground()
    apart = max(abs(row["estimate"] - row["CL"]) for row in rows)
    return (
        f"{measurement.summary_table(rows)}\n\n"
        "Each section polar is a ground polar at the height of the wing. "
        f"The estimate is within {apart:.1f} % of CL of the error."
    )


def _lifting_line_irodov() -> str:
    """Return the Irodov margins of the lattice and of the lifting lines (Markdown).

    A lifting line with a margin that is not larger than that of the lattice
    raises ``RuntimeError``: the text of the manual is then not correct.
    """
    from validation import lifting_line_ground as measurement

    rows = measurement.irodov_margins()
    low, high = measurement.margin_excess(rows)
    if low <= 0.0:
        raise RuntimeError(f"The margin of a lifting line is not larger than that of the lattice: {low:+.3f}.")
    strips, panels = measurement.MARGIN_MESH
    sweep = max(sweep_deg for _, sweep_deg, _ in measurement.MARGIN_WINGS)
    tail = max(distance or 0.0 for *_, distance in measurement.MARGIN_WINGS)
    return (
        f"{measurement.margin_table(rows)}\n\n"
        f"The table gives the margin at {measurement.MARGIN_ALPHA_DEG:g} deg about the root quarter chord. The wings "
        f"have a chord of 1 m, no taper and an aspect ratio of {measurement.MARGIN_AR:g}. The swept wing has "
        f"{sweep:g} deg of sweep. The tail has a chord of {measurement.TAIL_CHORD:g} m and an aspect ratio of "
        f"{measurement.TAIL_AR:g}, {tail:g} m aft of the wing and in its plane. The mesh has {strips} strips per "
        f"semi-span, with {panels} chordwise panels in the lattice. In these cases, the margin of a lifting line is "
        f"{low:.2f} to {high:.2f} larger than the margin of the lattice."
    )


def _section_couple() -> dict[str, str]:
    """Return the errors and limits of the section couple of the lifting lines (Markdown)."""
    from validation import section_couple as measurement

    previous = vt.gpu.get_device()
    vt.gpu.set_device("cpu")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rows = measurement.measure()
            position = measurement.load_position_rows()
            basic = measurement.basic_load_rows()
            lateral = measurement.lateral_rows()
            damping = measurement.pitch_damping_rows()
            mach = measurement.mach_rows()
            hinge = measurement.hinge_rows()
            ground_moment = measurement.ground_moment_rows()
            ground_hinge = measurement.ground_hinge_rows()
    finally:
        vt.gpu.set_device(previous)
    def total_worse(part):
        return sum(abs(measurement.errors(row, "now")[1]) > abs(measurement.errors(row, "former")[1]) + 1e-4
                   for row in part)

    low = [row for row in rows if row["case"]["ar"] <= 8]
    high = [row for row in rows if row["case"]["ar"] >= 12]
    worst = measurement.worst_cancellation(rows)
    case = worst["case"]
    former, now = (abs(measurement.errors(worst, rule)[1]) for rule in ("former", "now"))
    errors = (
        f"{measurement.summary_table(rows)}\n\n"
        "The table gives the error of Cm at zero lift against the vortex lattice on the mean line, as median, "
        "90th percentile and largest absolute value of the wings of a class. \"Couple\" is the moment of the "
        "strip couples. \"Total\" adds the moment of the spanwise load on the quarter-chord line. The lifting "
        f"line is the nonlinear one. The total is worse in {total_worse(rows)} of {len(rows)} wings: in "
        f"{total_worse(low)} of the {len(low)} wings with an aspect ratio of 8 or less, and in {total_worse(high)} of "
        f"the {len(high)} wings with an aspect ratio of 12 or more. There the former couple was too large and hid the "
        "basic load that this lifting line does not have. For example, on the cambered wing "
        f"of aspect ratio {case['ar']} with {case['sweep']} deg of sweep, the error of the total changes from "
        f"{former:.4f} to {now:.4f}. The meshes have {measurement.STRIPS} strips per semi-span (twice as many above "
        f"the aspect ratio 16) and {measurement.CHORDWISE} chordwise panels in the lattice."
    )
    limits = (
        f"{measurement.load_position_table(position)}\n\n"
        "The table gives the load position x/c - 1/4 of strips of flat wings (lattice at 4 deg, aft positive). The "
        "shift is large at the centre and at the tips of a swept wing, and small at mid-span.\n\n"
        f"{measurement.basic_load_table(basic)}\n\n"
        "The table gives Cm at zero lift of the forces of the cambered wing on its quarter-chord line (lattice, NACA "
        "4412 mean line): the moment of the basic load. This lifting line, with one zero-lift angle per section, has "
        "no such load."
    )
    moments = (
        f"{measurement.lateral_table(lateral)}\n\n"
        "The table gives Cl and Cn at zero lift in 15 deg of sideslip (NACA 4412 mean line). The former rule put "
        "the axis of the couple in the plane of the onset and the bound vortex. The couple is now normal to the "
        "onset in the strip plane. Both give about the rolling moment that the lattice gets from the side edges of "
        "a wing without sweep. On the swept wings, Cl and Cn are now nearer to those of the lattice."
    )
    return {"section-couple-errors": errors, "section-couple-limits": limits,
            "section-couple-lateral": moments,
            "section-couple-damping": measurement.pitch_damping_table(damping),
            "section-couple-mach": measurement.mach_table(mach),
            "section-hinge": measurement.hinge_table(hinge),
            "section-ground-moment": measurement.ground_moment_table(ground_moment),
            "section-ground-hinge": measurement.ground_hinge_table(ground_hinge)}


def measurements() -> dict[str, str]:
    """Return the sections of the manual include file."""
    from validation.panel3d_body_mesh import measure_corner_table

    # Two sections read this table.
    corners = measure_corner_table()
    return {
        **_flight_examples(),
        "tip-lift": _tip_lift(),
        "row-speed": _row_speed(),
        "yaw-damping": _yaw_damping(),
        "span-convergence": _span_convergence(),
        "joint-widths": _joint_widths(),
        "inflow-wake": _inflow_wake(),
        "joint-ratios": _joint_ratios(),
        "joint-lines": _joint_lines(),
        "fold-loads": _fold_loads(),
        "joint-slits": _joint_slits(),
        "held-edges": _held_edges(),
        "joint-chords": _joint_chords(),
        "panel2d-reynolds": _panel2d_reynolds(),
        **relaxed_wake_sections(),
        "body-gap-threshold": _body_gap_threshold(),
        **_body_mesh_sections(),
        "body-trust-rules": _body_trust_rules(),
        "body-corner-model": _body_corner_model(corners),
        "body-force-levels": _body_force_levels(corners),
        "body-length-factor": _body_length_factor(),
        "body-section-factor": _body_section_factor(),
        "body-open-end": _body_open_end(),
        **_body_field_sections(),
        **_wing_body_example(),
        "tenuon-mixed-solve": _tenuon_mixed_solve(),
        "float32-difference": _float32_difference(),
        "v1-line-ground-polar": _v1_line_ground_polar(),
        "v1-ground-camber": _v1_ground_camber(),
        "v1-panel-short-table": _v1_panel_short_table(),
        "v1-lattice-short-table": _v1_lattice_short_table(),
        "v1-ground-short-table": _v1_ground_short_table(),
        "ground-spread": _ground_spread(),
        "thick-wing-rule": _thick_wing_rule(),
        "thick-wing-limits": _thick_wing_limits(),
        "lifting-line-long-wing": _lifting_line_long_wing(),
        "lifting-line-ground": _lifting_line_ground(),
        "lifting-line-section-angle": _lifting_line_section_angle(),
        "lifting-line-round-tips": _lifting_line_round_tips(),
        "lifting-line-ground-polar": _lifting_line_ground_polar(),
        "lifting-line-irodov": _lifting_line_irodov(),
        **_section_couple(),
    }


def main(argv: list[str] | None = None) -> int:
    """Write the two outputs or return a nonzero status if they differ."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare only")
    args = parser.parse_args(argv)
    readme = ROOT / "README.md"
    include = ROOT / "docs" / "_measured.inc"
    device = gpu.get_device()
    disabled = os.environ.get("VENTORUM_DISABLE_AUTOTUNE")
    try:
        gpu.set_device("cpu")
        os.environ["VENTORUM_DISABLE_AUTOTUNE"] = "1"
        updated = update_readme(readme.read_text(encoding="utf-8"), quick_start())
        sections = measurements()
    finally:
        if disabled is None:
            os.environ.pop("VENTORUM_DISABLE_AUTOTUNE", None)
        else:
            os.environ["VENTORUM_DISABLE_AUTOTUNE"] = disabled
        gpu.set_device(device)
    blocks = ["<!-- Generated by validation/document_numbers.py. -->"]
    for key, body in sections.items():
        blocks.append(f"<!-- {key}:start -->\n{body}\n<!-- {key}:end -->")
    stale = False
    for path, text in ((include, "\n\n".join(blocks) + "\n"), (readme, updated)):
        name = path.relative_to(ROOT).as_posix()
        if path.exists() and path.read_text(encoding="utf-8") == text:
            print(f"Current {name}")
        elif args.check:
            print(f"Stale {name}")
            stale = True
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"Updated {name}")
    return int(stale)


if __name__ == "__main__":
    raise SystemExit(main())
