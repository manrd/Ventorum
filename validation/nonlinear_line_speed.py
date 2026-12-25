# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Check the section relation of the two lifting lines against exact and independent results.

Run from the repository root::

    python -m validation.nonlinear_line_speed
    python -m validation.nonlinear_line_speed long_wings linear_section

The nonlinear lifting line takes the section lift at the local speed and
angle in the section plane (``ventorum.aero.section_speed``)::

    G = 1/2 c |W_s| Cl(alpha_s)

The linear lifting line has the form of this relation for a linear section and
small angles::

    2 G / (a0 c) = W . (n - alpha_L0 a_s)

The checks ``long_wings``, ``ground``, ``ground_camber``, ``ground_polar``,
``sweep_effect`` and ``former`` have rows for each solver. ``two_solvers`` and
``section_angle`` compare the two. The other checks are for the nonlinear
solver.

The script prints one table with the measured value and the limit of each
check. Arguments select checks by the name in ``CHECKS``. The status is
nonzero when a value is outside its limit.

Checks
------
long_wings
    The middle of each half of a very long wing has the flow of an infinite
    swept wing. Its trailing vortices are far away, so the circulation has a
    closed form. For a thin section, ``Cl = 2 pi sin(alpha - alpha_L0)``::

        G = pi c (b / |dl|) V d . (n cos(alpha_L0) - a_s sin(alpha_L0))

    with the free-stream direction ``d``, the bound vortex ``dl``, its part
    ``b`` along the span axis ``e = n x a`` of the section plane, the strip
    normal ``n``, the chord direction ``a`` and ``a_s = a - e (dl . a) / b``.
    The factor ``b / |dl|`` is the cosine of the sweep in the plane of the
    strip. The error is the difference from this value in per cent. A part
    of it is the finite aspect ratio. The second line compares the ratio of
    the two halves, which has no such part.
two_solvers
    Largest difference of CL between the two solvers at 2 deg, for a linear
    section, on the wings of the check ``former``, with and without camber and
    sideslip. The two relations have the same form at small angles.
section_angle
    The section angle that the linear solver and its viscous coupling report
    is ``alpha_L0 + 2 G / (a0 c |U_s|)`` with the onset ``U_s`` in the section
    plane. The stall warning and the profile drag read it. The nonlinear
    solver with the same polar gives the reference: the first angle of attack
    with a stall warning, in steps of 0.25 deg, and the section angle, the
    profile drag and the lift of attached flow. The wings have aspect ratio
    8, no sweep and 30 deg of sweep, sideslip from 0 to 20 deg, and polars
    with and without camber. For the attached flow, the wing of the coupling
    has the section of a thin plate, so the correction supplies the camber of
    the polar. For the stall warning it has the linear part of the polar: from
    a start far from the solution, the coupling can find a root with one
    stalled strip near the maximum lift. Near the ground the difference has no
    limit: the angle does not have the speed of the images.
linear_section
    With ``Cl = a0 sin(alpha - alpha_L0)`` the relation is linear in the
    circulation. The solution of the solver is compared with the solution
    of the linear system, and Newton's method needs one step.
derivatives
    The derivative of the residual with the local velocity against central
    differences, and the adjoint gradients with the angle of attack, the
    sideslip, the edge nodes and the planform parameters against Richardson
    differences.
ground, ground_camber
    Lift increment near the ground minus that of the vortex lattice
    (``validation/lifting_line_ground.py``), in per cent of the free-air CL
    of the lattice. With camber, the reference is the lattice with a normal
    turned by the zero-lift angle. The difference from a lattice on the mean
    line of the section has no limit: one vortex per strip puts the lift of
    the camber at the quarter chord.
ground_polar
    Wing sections with the ideal polar of a thin section at the height of the
    wing: a flat plate (``validation/v1_line_ground_polar.py``) and the
    sections with camber of ``validation/v1_ground_camber.py``. This polar
    holds the 2D ground effect, and the solver must count it once. Its lift is
    that of the force, and it also gives the circulation lift. The lift
    increment near the ground is compared with that of the free-air polar of
    the section, in per cent of the free-air CL. For the mean line of the NACA
    4402, it is compared with that of the vortex lattice on this mean line. The
    lift at mid-span of a very long wing is compared with the lift of the
    section at that height. The last rows use one polar at other heights. The
    last of them is for a section with thickness, with polars of the 2D panel
    method: its reference is the polar of the height of the wing.
sweep_effect
    Rolling moment due to yaw per unit lift, ``d(Cl_psi)/d(CL)``, of
    untapered wings of aspect ratio 5.16. The value with 45 deg of sweep
    minus the value without sweep has a measured value (A. Goodman and
    J. D. Brewer, NACA TN 1669, 1948, figure 9). The limit is the interval of
    the study of the relation. The wing tips are not in this difference.
former
    Change of CL in free air without sideslip from the relation of
    W. F. Phillips and D. O. Snyder (2000), eq. 15, which uses the
    free-stream speed in the section lift, and from its linear form. The
    script solves these relations itself. A swept wing with dihedral has a
    flow along the span also without sideslip, so its change is larger. The
    nonlinear solver has a limit for it only with camber. The script also
    gives its difference from the vortex lattice. The change of the linear
    solver has no limit.
convergence
    Number of cases without convergence for a section with a lift loss
    after the maximum lift, from 2 to 30 deg.
round_tips
    Number of cases without convergence on wings with elliptic and round
    tips, and the largest difference of CL from the linear solver. On such a
    tip, the relation can have no solution, because the outer trailing leg of
    the last strip passes over the section point of this strip. The solver
    then takes the chordwise speed of the free stream there.
"""

from __future__ import annotations

import functools
import itertools
import math
import sys
import warnings
from typing import NamedTuple

import numpy as np

import ventorum as vt
from validation import lifting_line_ground as ground_script
from validation import v1_ground_camber as camber_script
from validation import v1_line_ground_polar as plate_script
from ventorum.aero import section_speed
from ventorum.aero.system import freestream_direction
from ventorum.solvers import core
from ventorum.solvers.factory import make_solver
from ventorum.viscous.alpha_correction import solve_viscous

#: Free-stream speed [m/s].
V_INF = 30.0
#: The two solvers.
SOLVERS = ("linear", "nonlinear")
#: Aspect ratio of the long wings [-] and strips per semi-span of the uniform mesh.
LONG_AR, LONG_STRIPS = 160.0, 40
#: Limits [%] of the error of the long wings and of the ratio of the two halves.
LONG_LIMIT, HALVES_LIMIT = 1.5, 0.5
#: Limit of the relative difference from the linear system [-].
LINEAR_LIMIT = 1.0e-12
#: Limit of the relative error of the derivatives [-].
DERIVATIVE_LIMIT = 1.0e-6
#: Limits of the lift increment minus that of the lattice [% of CL], without and with camber.
GROUND_LIMITS, GROUND_CAMBER_LIMITS = (-0.15, 0.45), (-0.1, 0.7)
#: Limits with a ground polar: difference of the lift increment [% of CL], and error of the lift of a long wing [%].
GROUND_POLAR_LIMIT, GROUND_POLAR_LONG_LIMIT = 0.6, 0.15
#: Limits of the difference with camber [% of CL]: polar of the zero-lift angle, and polar of the mean line. The image
#: that the nonlinear solver removes has the attitude of the strip, and that of the polar has the section angle.
GROUND_POLAR_CAMBER_LIMITS = {"linear": (0.6, 0.6), "nonlinear": (0.9, None)}
#: Case of the tables of the ground polars: aspect ratio [-] and angle of attack [deg].
GROUND_POLAR_TABLE = (8.0, 4.0)
#: Sections of the ground polars: a flat plate and the names of ``v1_ground_camber.SECTIONS``.
PLATE, CAMBER, MEAN_LINE = "flat plate", "zero-lift angle -4 deg", "NACA 4402 mean line"
#: Smallest clearance over the chord [-] of the wings with camber and a ground polar.
GROUND_POLAR_CAMBER_GAPS = (ground_script.GAP_RATIOS[0], 1.5, ground_script.GAP_RATIOS[-1])
#: One polar at other heights: height of the polar and heights of the quarter chord of the wing [chord].
ONE_POLAR_HEIGHTS, ONE_POLAR_WINGS = (0.4, 0.6, 1.0, 2.0), (1.1, 1.5, 2.0, 3.0)
#: Section with thickness, with polars of the 2D panel method, for one polar at other heights, and the heights of
#: that polar [chord].
THICK_SECTION, THICK_POLAR_HEIGHTS = "2412", (1.0, 2.0)
#: Interval of the effect of 45 deg of sweep on the roll due to yaw [1/deg].
SWEEP_EFFECT, SWEEP_EFFECT_WIDTH = 0.0043, 0.0002
#: Largest difference of CL between the two solvers at a small angle [%], and this angle of attack [deg].
TWO_SOLVERS_LIMIT, TWO_SOLVERS_ALPHA_DEG = 0.1, 2.0
#: Sweep and sideslip angles [deg] of the wings of :func:`section_angle`, and zero-lift angles of their polars [deg].
ANGLE_SWEEPS, ANGLE_SIDESLIPS, ANGLE_CAMBERS = (0.0, 30.0), (0.0, 5.0, 10.0, 15.0, 20.0), (0.0, -3.0)
#: Heights of the quarter chord [chord] of the wings without sweep and sideslip of :func:`section_angle`.
ANGLE_HEIGHTS = (1.5, 3.0)
#: Largest difference of the first angle of attack with a stall warning [deg].
STALL_ANGLE_LIMIT = 0.25
#: Angle above the zero-lift angle [deg] of the attached flow, and limits there of the largest difference of the
#: section angle [deg], of the profile drag [%] and of CL [%].
ATTACHED_ALPHA_DEG, ATTACHED_LIMITS = 8.0, {"angle": 0.1, "drag": 0.5, "lift": 0.2}
#: Largest change of CL [%] from the former relation: (angle of attack [deg], without camber, with camber).
FORMER_LIMITS = ((4.0, 0.25, 0.6), (10.0, 0.7, 1.7))
#: Cases without convergence of the former relation in the cases of :func:`convergence`.
CONVERGENCE_LIMIT = 18
#: Wings of :func:`round_tips`: aspect ratios of the ellipses (with a straight half-chord line) and of the wings with a
#: constant chord and a semicircular tip edge.
ROUND_TIP_WINGS = {"ellipse": (2.0, 4.0, 8.0, 20.0), "round tip": (4.0, 8.0, 16.0)}
#: Strips per semi-span and angles of attack [deg] of :func:`round_tips`.
ROUND_TIP_STRIPS, ROUND_TIP_ALPHAS_DEG = (10, 20, 40, 80, 160), (2.0, 4.0, 6.0, 8.0, 12.0)
#: Largest difference of CL from the linear solver on these wings [%].
ROUND_TIP_LIFT_LIMIT = 0.7
#: Cases of the table in the manual: wing, aspect ratio, strips per semi-span and angle of attack [deg].
ROUND_TIP_TABLE = (("ellipse", 4.0, 20, 4.0), ("ellipse", 4.0, 20, 8.0), ("ellipse", 4.0, 40, 8.0),
                   ("round tip", 8.0, 40, 2.0), ("round tip", 8.0, 40, 4.0), ("round tip", 8.0, 40, 8.0))


class LongWing(NamedTuple):
    """Case of a long wing. All angles are in deg."""

    sweep: float
    sideslip: float
    alpha_L0: float = 0.0
    twist: float = 0.0
    dihedral: float = 0.0
    alpha: float = 4.0


#: Sweep, sideslip, twist and dihedral of the long wings [deg], each with a section without and with camber.
LONG_CASES = tuple(
    LongWing(sweep, sideslip, alpha_l0, twist, dihedral)
    for alpha_l0 in (0.0, -4.0)
    for sweep, sideslip, twist, dihedral in (
        (0.0, 0.0, 0.0, 0.0), (0.0, 10.0, 0.0, 0.0), (0.0, 20.0, 0.0, 0.0), (30.0, 0.0, 0.0, 0.0),
        (30.0, 10.0, 0.0, 0.0), (45.0, 0.0, 0.0, 0.0), (45.0, 10.0, 0.0, 0.0), (45.0, 0.0, 8.0, 0.0),
        (45.0, 0.0, 0.0, 20.0)))


#: Long wings of the table in the manual.
LONG_TABLE = tuple(case for case in LONG_CASES if not case.twist and (
    case == LongWing(0.0, 0.0) or case.sideslip and (case.sweep or case.sideslip == 20.0)
    or case.dihedral and case.alpha_L0))


class Row(NamedTuple):
    """One line of the result: the check, the measured value, the limit and the verdict (None: no limit)."""

    check: str
    measured: str
    limit: str
    passed: bool | None


# --------------------------------------------------------------------------------------- sections and wings
def _polar(name: str, alpha_deg: np.ndarray, lift: np.ndarray, drag: float = 0.0) -> vt.TabulatedAirfoil:
    return vt.TabulatedAirfoil(name=name, alpha=np.radians(alpha_deg), Cl_data=lift,
                               Cd_data=np.full_like(lift, drag), Cm_data=np.zeros_like(lift))


def sine_section(alpha_L0_deg: float) -> vt.TabulatedAirfoil:
    """Return the polar ``Cl = 2 pi sin(alpha - alpha_L0)`` of a thin section without drag and moment."""
    alpha = np.linspace(-60.0, 60.0, 1201)
    return _polar("thin section", alpha, 2.0 * math.pi * np.sin(np.radians(alpha - alpha_L0_deg)))


def stall_section() -> vt.TabulatedAirfoil:
    """Return a cambered section with a lift loss after the maximum lift and the lift of a plate at large angles."""
    alpha = np.linspace(-30.0, 60.0, 361)
    attached = 2.0 * math.pi * 0.95 * np.sin(np.radians(alpha + 2.0))
    weight = 1.0 / (1.0 + np.exp((np.abs(alpha) - 15.5) / 1.6))
    return _polar("stall", alpha, weight * attached + (1.0 - weight) * 1.1 * np.sin(np.radians(2.0 * alpha)), 0.01)


def peak_section(alpha_L0_deg: float = 0.0) -> vt.TabulatedAirfoil:
    """Return a section with a linear lift up to 10 deg above the zero-lift angle, a lift loss after it and a drag."""
    alpha = np.linspace(-10.0, 25.0, 141)
    angle = np.radians(alpha - alpha_L0_deg)
    excess = np.maximum(angle - math.radians(10.0), 0.0)
    lift = 6.0 * angle
    return vt.TabulatedAirfoil(name="peak", alpha=np.radians(alpha), Cl_data=lift - 7.5 * excess,
                               Cd_data=0.006 + 0.008 * lift**2 + 0.4 * excess, Cm_data=np.zeros_like(alpha))


def zero_lift_angle_deg(camber: float, position: float) -> float:
    """Return the zero-lift angle [deg] of a NACA four-digit mean line from the integral of thin-airfoil theory.

    *camber* is the maximum camber over the chord [-] at *position* [chord]
    (H. Glauert, "The Elements of Aerofoil and Airscrew Theory", 1926,
    chapter VII).
    """
    theta = (np.arange(20000) + 0.5) * math.pi / 20000
    x = 0.5 * (1.0 - np.cos(theta))
    slope = np.where(x < position, 1.0 / position**2, 1.0 / (1.0 - position)**2) * 2.0 * camber * (position - x)
    return math.degrees(float(np.mean(slope * (1.0 - np.cos(theta)))))


def wing(points: tuple[tuple[float, float, float, float], ...], airfoil=None, incidence_deg: float = 0.0,
         name: str = "Wing", position: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> vt.LiftingSurface:
    """Return a symmetric surface from the quarter-chord points (x, y, z) [m] and the chords [m] of its sections."""
    section = {} if airfoil is None else {"airfoil": airfoil}
    semi_span = points[-1][1]
    return vt.LiftingSurface(
        name=name, semi_span=semi_span, incidence=math.radians(incidence_deg), position=np.array(position),
        sections=[vt.WingSection(y / semi_span, chord, x_le=x - 0.25 * chord, z_le=z, **section)
                  for x, y, z, chord in points])


def straight_wing(ar: float, sweep_deg: float = 0.0, dihedral_deg: float = 0.0, incidence_deg: float = 0.0,
                  airfoil=None, taper: float = 1.0) -> vt.Aircraft:
    """Return a wing with a straight quarter-chord line and a root chord of 1 m.

    Parameters
    ----------
    ar : float
        Aspect ratio [-].
    sweep_deg, dihedral_deg, incidence_deg : float, optional
        Quarter-chord sweep, dihedral and incidence [deg].
    airfoil : LinearAirfoil or TabulatedAirfoil or None, optional
        Section of the wing. None is a linear section without camber.
    taper : float, optional
        Tip chord over root chord [-].

    Returns
    -------
    vt.Aircraft
        Aircraft with the wing and its computed reference values.
    """
    semi_span = 0.25 * ar * (1.0 + taper)
    x_tip, z_tip = (semi_span * math.tan(math.radians(angle)) for angle in (sweep_deg, dihedral_deg))
    return _aircraft(wing(((0.0, 0.0, 0.0, 1.0), (x_tip, semi_span, z_tip, taper)), airfoil, incidence_deg))


def _aircraft(*surfaces: vt.LiftingSurface) -> vt.Aircraft:
    aircraft = vt.Aircraft(surfaces=list(surfaces))
    aircraft.compute_reference_values()
    return aircraft


def _solve(aircraft: vt.Aircraft, alpha_deg: float, beta_deg: float = 0.0, h: float | None = None,
           solver: str = "nonlinear", **settings) -> vt.SolverResult:
    """Solve one case on the CPU without the notes on the mesh, the ground and the stall."""
    condition = vt.FlightCondition(V_inf=V_INF, alpha=math.radians(alpha_deg), beta=math.radians(beta_deg), h=h)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return vt.analyze(aircraft, condition,
                          vt.SolverSettings(solver_type=solver, **{"tolerance": 1.0e-10, **settings}))


# --------------------------------------------------------------------------------------- long wings
def exact_circulation(lattice, strip: int, condition: vt.FlightCondition, alpha_L0: float) -> float:
    """Return the circulation [m^2/s] of an infinite wing with the geometry of one strip.

    *alpha_L0* [rad] is the zero-lift angle of the section
    ``Cl = 2 pi sin(alpha - alpha_L0)``.
    """
    normal, chord_dir, dl = lattice.normal[strip], lattice.chord_dir[strip], lattice.dl[strip]
    span = np.cross(normal, chord_dir)
    width = float(dl @ span)
    axis = chord_dir - span * float(dl @ chord_dir) / width
    ca, cb = math.cos(condition.alpha), math.cos(condition.beta)
    onset = condition.V_inf * np.array([ca * cb, -math.sin(condition.beta), math.sin(condition.alpha) * cb])
    direction = normal * math.cos(alpha_L0) - axis * math.sin(alpha_L0)
    return math.pi * float(lattice.chord[strip]) * width / float(np.linalg.norm(dl)) * float(onset @ direction)


def long_wing_circulation(case: LongWing, solver: str = "nonlinear"
                          ) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the computed and the exact circulation [m^2/s] at the middle of the left and of the right half.

    *solver* is ``"nonlinear"`` or ``"linear"``. The linear solver has a
    linear section with the slope 2 pi.
    """
    section = (sine_section(case.alpha_L0) if solver == "nonlinear"
               else vt.LinearAirfoil(alpha_L0=math.radians(case.alpha_L0)))
    aircraft = straight_wing(LONG_AR, case.sweep, case.dihedral, case.twist, section)
    result = _solve(aircraft, case.alpha, case.sideslip, solver=solver, n_panels=LONG_STRIPS, spacing="uniform",
                    use_symmetry=False)
    if not result.converged:
        raise RuntimeError(f"The {solver} lifting line did not converge for {case}.")
    lattice, gamma = result.details["lattice"], result.details["gamma"]
    y = lattice.qc_mid[:, 1]
    middle = [int(np.argmin(np.abs(y - 0.5 * side * np.max(y)))) for side in (-1.0, 1.0)]
    exact = [exact_circulation(lattice, k, result.condition, math.radians(case.alpha_L0)) for k in middle]
    return (float(gamma[middle[0]]), float(gamma[middle[1]])), (exact[0], exact[1])


def long_wing_errors(case: LongWing, solver: str = "nonlinear") -> tuple[float, float]:
    """Return the circulation error [%] at the middle of the left and of the right half of a long wing."""
    (left, right), (exact_left, exact_right) = long_wing_circulation(case, solver)
    return 100.0 * (left / exact_left - 1.0), 100.0 * (right / exact_right - 1.0)


def long_wing_table(cases: tuple[LongWing, ...]) -> str:
    """Return the errors of the linear and of the nonlinear solver on long wings as a Markdown table."""
    lines = ["| Sweep [deg] | Sideslip [deg] | Dihedral [deg] | Zero-lift angle [deg] | Linear solver, left / right [%] "
             "| Nonlinear solver, left / right [%] |", "|" + " ---: |" * 6]
    for case in cases:
        cells = [" / ".join(f"{error:+.2f}" for error in long_wing_errors(case, solver))
                 for solver in ("linear", "nonlinear")]
        lines.append(f"| {case.sweep:g} | {case.sideslip:g} | {case.dihedral:g} | {case.alpha_L0:g} | "
                     + " | ".join(cells) + " |")
    return "\n".join(lines)


def long_wings() -> list[Row]:
    """Check the circulation of the long wings and the ratio of their halves for both solvers."""
    rows = []
    for solver in SOLVERS:
        print(f"| sweep | sideslip | alpha_L0 | twist | dihedral | {solver}, left half [%] | right half [%] "
              "| exact right / left |")
        print("|" + " ---: |" * 8)
        worst, halves = 0.0, 0.0
        for case in LONG_CASES:
            value, exact = long_wing_circulation(case, solver)
            left, right = (100.0 * (a / b - 1.0) for a, b in zip(value, exact))
            worst = max(worst, abs(left), abs(right))
            halves = max(halves, abs(100.0 * (value[1] / value[0] * exact[0] / exact[1] - 1.0)))
            print(f"| {case.sweep:g} | {case.sideslip:g} | {case.alpha_L0:g} | {case.twist:g} | {case.dihedral:g} | "
                  f"{left:+.2f} | {right:+.2f} | {exact[1] / exact[0]:.3f} |")
        print()
        rows += [
            Row(f"Long wing, {solver}: circulation against the exact value, {len(LONG_CASES)} cases [%]", f"{worst:.2f}",
                f"{LONG_LIMIT:g}", worst <= LONG_LIMIT),
            Row(f"Long wing, {solver}: right half over left half against the exact ratio [%]", f"{halves:.2f}",
                f"{HALVES_LIMIT:g}", halves <= HALVES_LIMIT)]
    return rows


def two_solvers() -> list[Row]:
    """Compare CL of the two solvers at a small angle for a linear section."""
    rows = []
    for camber in (0.0, zero_lift_angle_deg(0.04, 0.4)):
        differences = {}
        for (name, aircraft), beta in itertools.product(
                free_air_wings(vt.LinearAirfoil(alpha_L0=math.radians(camber))).items(), (0.0, 10.0)):
            lift = [float(_solve(aircraft, TWO_SOLVERS_ALPHA_DEG, beta, solver=solver, n_panels=20).totals.CL)
                    for solver in SOLVERS]
            differences[f"{name}, sideslip {beta:g} deg"] = 100.0 * (lift[0] / lift[1] - 1.0)
        name = max(differences, key=lambda key: abs(differences[key]))
        rows.append(Row(f"CL of the linear solver minus the nonlinear solver at {TWO_SOLVERS_ALPHA_DEG:g} deg, "
                        f"alpha_L0 {camber + 0.0:.2f} deg, {len(differences)} cases ({name}) [%]",
                        f"{differences[name]:+.3f}", f"{TWO_SOLVERS_LIMIT:g}",
                        abs(differences[name]) <= TWO_SOLVERS_LIMIT))
    return rows


# --------------------------------------------------------------------------------------- section angle
def section_solve(model: str, sweep_deg: float, alpha_deg: float, beta_deg: float, polar: vt.TabulatedAirfoil,
                  h: float | None = None, n_panels: int = 20, plate: bool = False) -> vt.SolverResult:
    """Solve a wing of aspect ratio 8 with the section *polar*.

    *model* is ``"nonlinear"``, ``"linear"`` or ``"coupling"``: the viscous
    coupling of the linear solver with the polar. The section of its wing is
    the linear part of the polar, or with *plate* a thin plate.
    """
    if model != "coupling":
        return _solve(straight_wing(8.0, sweep_deg, airfoil=polar), alpha_deg, beta_deg, h, solver=model,
                      n_panels=n_panels)
    section = None if plate else vt.LinearAirfoil(a0=float(polar.a0), alpha_L0=float(polar.alpha_L0))
    condition = vt.FlightCondition(V_inf=V_INF, alpha=math.radians(alpha_deg), beta=math.radians(beta_deg), h=h)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return solve_viscous(straight_wing(8.0, sweep_deg, airfoil=section), condition,
                             vt.SolverSettings(solver_type="linear", n_panels=n_panels), polar, model="llt", tol=1.0e-9)


def past_stall(result: vt.SolverResult) -> bool:
    """Return True when the trust score reports strips past the stall of their polar."""
    return any("past the stall" in text for text in result.totals.trust.warnings)


def first_stall_angle(model: str, sweep_deg: float, beta_deg: float, polar: vt.TabulatedAirfoil,
                      h: float | None = None) -> float:
    """Return the first angle of attack [deg] with a stall warning, in steps of 0.25 deg from 4 to 20 deg."""
    low, high = 16, 80
    while low < high:
        middle = (low + high) // 2
        if past_stall(section_solve(model, sweep_deg, 0.25 * middle, beta_deg, polar, h)):
            high = middle
        else:
            low = middle + 1
    return 0.25 * low


def attached_differences(model: str, sweep_deg: float, beta_deg: float, polar: vt.TabulatedAirfoil,
                         h: float | None = None) -> dict[str, float]:
    """Return the differences from the nonlinear solver at :data:`ATTACHED_ALPHA_DEG` above the zero-lift angle.

    The keys are ``angle`` (the largest difference of the section angle
    [deg]), ``drag`` (CDp [%]) and ``lift`` (CL [%]).
    """
    alpha = ATTACHED_ALPHA_DEG + math.degrees(float(polar.alpha_L0))
    results = [section_solve(name, sweep_deg, alpha, beta_deg, polar, h, plate=True) for name in (model, "nonlinear")]
    angles = [np.degrees(np.concatenate([surface.alpha_eff for surface in result.spanwise])) for result in results]
    totals, reference = (result.totals for result in results)
    return {"angle": float(max(angles[0] - angles[1], key=abs)), "drag": 100.0 * (totals.CDp / reference.CDp - 1.0),
            "lift": 100.0 * (totals.CL / reference.CL - 1.0)}


def section_angle_rows() -> list[dict]:
    """Return the first stall angles [deg] and the differences of attached flow of the cases of :func:`section_angle`."""
    cases = [*((sweep, beta, None) for sweep, beta in itertools.product(ANGLE_SWEEPS, ANGLE_SIDESLIPS)),
             *((0.0, 0.0, height) for height in ANGLE_HEIGHTS)]
    rows = []
    for camber, (sweep, beta, height) in itertools.product(ANGLE_CAMBERS, cases):
        polar = peak_section(camber)
        rows.append({"alpha_L0": camber, "sweep": sweep, "beta": beta, "h": height,
                     "stall": {model: first_stall_angle(model, sweep, beta, polar, height)
                               for model in ("nonlinear", "linear", "coupling")},
                     **{model: attached_differences(model, sweep, beta, polar, height)
                        for model in ("linear", "coupling")}})
    return rows


def largest_angle_differences(rows: list[dict], model: str) -> dict[str, float]:
    """Return the largest difference of *model* from the nonlinear solver in rows of :func:`section_angle_rows`.

    The keys are ``stall`` (first stall warning [deg]) and those of
    :func:`attached_differences`.
    """
    return {"stall": max((row["stall"][model] - row["stall"]["nonlinear"] for row in rows), key=abs),
            **{key: max((row[model][key] for row in rows), key=abs) for key in ATTACHED_LIMITS}}


def section_angle_table(rows: list[dict]) -> str:
    """Return rows of :func:`section_angle_rows` as a Markdown table."""
    lines = ["| Zero-lift angle [deg] | Sweep [deg] | Sideslip [deg] | Height [chord] | First stall warning [deg]: "
             "nonlinear / linear / coupling | Section angle, linear / coupling [deg] | "
             "Profile drag, linear / coupling [%] |", "|" + " ---: |" * 7]
    lines += [f"| {row['alpha_L0']:g} | {row['sweep']:g} | {row['beta']:g} | "
              + ("free air" if row["h"] is None else f"{row['h']:g}") + " | "
              + " / ".join(f"{row['stall'][model]:.2f}" for model in ("nonlinear", "linear", "coupling")) + " | "
              + " / ".join(f"{row[model]['angle']:+.2f}" for model in ("linear", "coupling")) + " | "
              + " / ".join(f"{row[model]['drag']:+.2f}" for model in ("linear", "coupling")) + " |" for row in rows]
    return "\n".join(lines)


def section_angle() -> list[Row]:
    """Compare the stall warning and the section angle of the linear solver and its coupling with the nonlinear one."""
    measured = section_angle_rows()
    print(section_angle_table(measured))
    print()
    names = {"stall": "first stall warning [deg]", "angle": "section angle [deg]", "drag": "profile drag [%]",
             "lift": "CL [%]"}
    limits = {"stall": STALL_ANGLE_LIMIT, **ATTACHED_LIMITS}
    rows = []
    for model, solver in (("linear", "Linear solver"), ("coupling", "Viscous coupling of the linear solver")):
        for place in ("free air", "near the ground"):
            part = [row for row in measured if (row["h"] is None) == (place == "free air")]
            for key, value in largest_angle_differences(part, model).items():
                limit = limits[key] if place == "free air" else None
                rows.append(Row(
                    f"{solver} minus nonlinear solver, {place}, {len(part)} cases: {names[key]}", f"{value:+.2f}",
                    "none" if limit is None else f"{limit:g}", None if limit is None else abs(value) <= limit))
    return rows


# --------------------------------------------------------------------------------------- linear section, derivatives
class _Case(NamedTuple):
    """Lattice, condition, unknown map and velocity tensor [1/m] of one free-air case without symmetry."""

    lattice: object
    condition: vt.FlightCondition
    umap: object
    tensor: np.ndarray


def _tensor_case(aircraft: vt.Aircraft, alpha_deg: float, beta_deg: float, n_panels: int,
                 symmetric: bool = False) -> _Case:
    condition = vt.FlightCondition(V_inf=V_INF, alpha=math.radians(alpha_deg), beta=math.radians(beta_deg))
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=n_panels)
    lattice = make_solver("nonlinear").build(aircraft, settings, condition, None, aircraft.moment_reference())
    umap = core._unknown_map(lattice, condition, None, symmetric)
    wake = freestream_direction(condition.alpha, condition.beta)
    return _Case(lattice, condition, umap, core.llt_velocity_tensors(lattice, umap, wake[None, :], [None])[0])


def linear_section() -> list[Row]:
    """Compare the solver with the linear system of a section ``Cl = a0 sin(alpha - alpha_L0)``.

    The solver reads the lift of the section through two functions of
    ``ventorum.solvers.core``. This check replaces them for its solve.
    """
    a0, worst, steps = 5.9, 0.0, 0
    saved = core.section_cl, core.section_cl_slope
    try:
        for sweep, beta, alpha_l0 in itertools.product((0.0, 35.0), (0.0, 12.0), (0.0, -4.0)):
            angle = math.radians(alpha_l0)
            core.section_cl = lambda _, alpha, angle=angle: a0 * np.sin(alpha - angle)
            core.section_cl_slope = lambda _, alpha, angle=angle: a0 * np.cos(alpha - angle)
            case = _tensor_case(straight_wing(7.0, sweep, 8.0, 2.0, vt.LinearAirfoil(a0=a0, alpha_L0=angle), 0.6),
                                6.0, beta, 16)
            lattice, condition = case.lattice, case.condition
            axis = section_speed.section_axis(lattice.chord_dir, lattice.dl)
            direction = lattice.normal * math.cos(angle) - axis * math.sin(angle)
            onset = condition.V_inf * freestream_direction(condition.alpha, condition.beta)
            matrix = np.diag(2.0 / (a0 * lattice.chord)) - np.einsum("ijk,ik->ij", case.tensor, direction)
            expected = np.linalg.solve(matrix, direction @ onset)
            gamma, _, info = core.solve_llt_nonlinear(lattice, condition, None, use_symmetry=False,
                                                      tolerance=1.0e-12, Vt=case.tensor)
            worst = max(worst, float(np.max(np.abs(gamma / expected - 1.0))))
            steps = max(steps, info.iterations)
    finally:
        core.section_cl, core.section_cl_slope = saved
    return [Row("Section a0 sin(alpha - alpha_L0): circulation against the linear system [relative]", f"{worst:.1e}",
                f"{LINEAR_LIMIT:g}", worst <= LINEAR_LIMIT),
            Row("The same cases: Newton steps", str(steps), "1", steps <= 1)]


def residual_derivative_error() -> float:
    """Return the largest relative error of ``dR/dW`` at the solution, before and after the maximum lift."""
    worst = 0.0
    polar = stall_section()
    for alpha in (4.0, 14.0, 20.0):
        case = _tensor_case(straight_wing(7.0, 30.0, 8.0, 2.0, polar, 0.6), alpha, 8.0, 12)
        lattice = case.lattice
        gamma, _, _ = core.solve_llt_nonlinear(lattice, case.condition, None, use_symmetry=False, Vt=case.tensor)
        onset = V_INF * freestream_direction(case.condition.alpha, case.condition.beta)
        velocity = onset + np.einsum("ijk,j->ik", case.tensor, gamma)
        axis = section_speed.section_axis(lattice.chord_dir, lattice.dl)

        def terms(w, lattice=lattice, axis=axis):
            flow = section_speed.section_flow(w, lattice.normal, axis, np)
            return flow, np.asarray(polar.Cl(flow[3]))

        flow, cl = terms(velocity)
        direction = section_speed.residual_direction(lattice.chord, flow, cl, np.asarray(polar.Cl_slope(flow[3])),
                                                     lattice.normal, axis, np)
        step = 1.0e-4
        for k in range(3):
            change = np.zeros(3)
            change[k] = step
            ends = [section_speed.section_residual(gamma, lattice.chord, f[2], c)
                    for f, c in (terms(velocity + change), terms(velocity - change))]
            error = np.abs(direction[:, k] + (ends[0] - ends[1]) / (2.0 * step))
            worst = max(worst, float(np.max(error) / np.max(np.abs(direction))))
    return worst


def gradient_error() -> tuple[float, int]:
    """Return the largest relative error and the number of the adjoint gradients of a cambered wing in sideslip.

    The wing has sweep, dihedral, taper and incidence. The differences move
    the nodes and the planform, so they change the chord axis of the relation.
    """
    aircraft = straight_wing(7.0, 30.0, 8.0, 2.0, vt.LinearAirfoil(alpha_L0=math.radians(-4.0)), 0.6)
    condition = vt.FlightCondition(V_inf=V_INF, alpha=math.radians(4.0), beta=math.radians(8.0))
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=8)
    errors = []
    previous = vt.gpu.get_precision()
    vt.gpu.set_precision("float64")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for inputs in (("alpha", "beta"), ("nodes",), ("planform",)):
                report = vt.check_gradients(aircraft, condition, settings, wrt=inputs, rtol=DERIVATIVE_LIMIT,
                                            outputs=("CL", "CDi", "Cl", "Cm", "Cn"))
                if not report["pass"]:
                    raise RuntimeError(f"The gradient check of {inputs} did not pass: {report['reasons']}")
                errors += [item["rel_err"] for item in report["details"].values()
                           if item["compared"] and item["mode"] == "relative"]
    finally:
        vt.gpu.set_precision(previous)
    return max(errors), len(errors)


def derivatives() -> list[Row]:
    """Check the derivatives of the relation and the adjoint gradients."""
    residual, (gradient, count) = residual_derivative_error(), gradient_error()
    return [Row(f"{name} [relative]", f"{error:.1e}", f"{DERIVATIVE_LIMIT:g}", error <= DERIVATIVE_LIMIT)
            for name, error in (
                ("Derivative of the residual with the local velocity against differences", residual),
                (f"Adjoint gradients (alpha, beta, nodes, planform) against differences, {count} values", gradient))]


# --------------------------------------------------------------------------------------- ground effect
def _range_rows(name: str, rows: list[dict], limits: tuple[float, float] | None) -> list[Row]:
    """Return one row for each solver."""
    text = "none" if limits is None else f"{limits[0]:+g} to {limits[1]:+g}"
    out = []
    for solver in SOLVERS:
        low, high = ground_script.difference_range(rows, solver)
        out.append(Row(f"{name}, {solver}, {len(rows)} cases [% of CL]", f"{low:+.2f} to {high:+.2f}", text,
                       None if limits is None else limits[0] <= low and high <= limits[1]))
    return out


def ground() -> list[Row]:
    """Compare the ground lift increment with the lattice for sections without camber."""
    return _range_rows("Ground lift increment minus lattice, no camber", ground_script.measure(), GROUND_LIMITS)


def ground_camber() -> list[Row]:
    """Compare the ground lift increment with the lattice for sections with camber."""
    cases = {"gaps": (ground_script.GAP_RATIOS[0], 1.25, ground_script.GAP_RATIOS[-1]), "mesh": (24, 8)}
    turned = ground_script.measure(airfoil=vt.LinearAirfoil(alpha_L0=math.radians(-4.0)), **cases)
    angle = zero_lift_angle_deg(0.04, 0.4)
    line = ground_script.measure(airfoil=vt.LinearAirfoil(alpha_L0=math.radians(angle)), shape="4402", **cases)
    return [*_range_rows("Ground lift increment minus lattice with a turned normal, alpha_L0 -4 deg", turned,
                         GROUND_CAMBER_LIMITS),
            *_range_rows(f"Ground lift increment minus lattice on the mean line, NACA 4402, alpha_L0 {angle:.2f} deg",
                         line, None)]


def ideal_lift(section: str, alpha: float, height: float | None = None) -> float:
    """Return the circulation lift [-] of an ideal section at *alpha* [rad] and *height* [chord] (None: free air).

    *section* is :data:`PLATE`, :data:`CAMBER` or :data:`MEAN_LINE`.
    """
    if section == PLATE:
        return plate_script.plate_lift(alpha, height)
    return camber_script.section_lift(camber_script.SECTIONS[section].line, alpha, height)


@functools.lru_cache(maxsize=64)
def _ideal_polars(section: str, height: float) -> tuple[vt.TabulatedAirfoil, vt.TabulatedAirfoil]:
    """Return the polars of an ideal section in free air and at *height* [chord]."""
    # The limits of the linear fit, 4 deg below and 6 deg above the zero-lift angle, are not angles of the polar with
    # camber: round-off cannot change its points.
    alpha_deg = plate_script.POLAR_ANGLES_DEG if section == PLATE else np.arange(-9.75, 14.5, 1.0)
    alpha = np.radians(alpha_deg)
    free, near = (np.array([ideal_lift(section, angle, h) for angle in alpha]) for h in (None, height))
    # The lift of the force. The image lowers the speed at the bound vortex by Cl c / (8 pi h) of the onset speed (the
    # Kutta-Joukowski law with the method of images).
    ground = vt.TabulatedAirfoil(name=f"{section}, h/c {height:g}", alpha=alpha,
                                 Cl_data=near * (1.0 - near / (8.0 * math.pi * height)), Cd_data=np.zeros_like(near),
                                 Cm_data=np.zeros_like(near), Cl_circulation_data=near, h_over_c=height)
    return _polar(f"{section}, free air", alpha_deg, free), ground


def ideal_sections(height: float, section: str = PLATE) -> dict[str, vt.TabulatedAirfoil]:
    """Return the polars of an ideal section for the wing sections.

    ``free`` is the polar of free air and ``ground`` that of *height* [chord].
    ``twice`` has the data of ``ground`` without the height, so the solver
    counts the 2D ground effect twice. *section* is that of :func:`ideal_lift`.
    """
    free, ground = (polar.clone() for polar in _ideal_polars(section, height))
    twice = ground.clone()
    twice.h_over_c = None
    return {"free": free, "ground": ground, "twice": twice}


def _height(gap: float, alpha_deg: float) -> float:
    """Return the height of the quarter chord [m] of a wing with a chord of 1 m and the smallest clearance *gap* [m]."""
    # The trailing edge is 0.75 m aft of the quarter-chord line.
    return gap * (1.0 + ground_script._MARGIN) + 0.75 * math.sin(math.radians(alpha_deg))


def ground_polar_rows(ar_values: tuple[float, ...] = ground_script.AR_VALUES,
                      alphas_deg: tuple[float, ...] = ground_script.ALPHA_VALUES_DEG,
                      gaps: tuple[float, ...] = ground_script.GAP_RATIOS, section: str = PLATE,
                      **settings) -> list[dict]:
    """Return the ground lift increments [% of the free-air CL] with the polars of :func:`ideal_sections`.

    Each row has the keys ``ar``, ``alpha_deg`` and ``gap`` (smallest
    clearance over the chord) and one increment for each polar. For the
    section :data:`MEAN_LINE`, it also has the increment ``lattice`` of the
    vortex lattice on the mean line. *settings* are solver settings, for
    example ``solver="linear"``.
    """
    rows = []
    mesh = {"n_panels": plate_script.MESH[0], **settings}
    for ar, alpha_deg, gap in itertools.product(ar_values, alphas_deg, gaps):
        h = _height(gap, alpha_deg)
        wings = {name: ground_script.make_aircraft(ar, 1.0, polar) for name, polar in ideal_sections(h, section).items()}
        free = _solve(wings["free"], alpha_deg, **mesh).totals.CL
        row = {name: _solve(aircraft, alpha_deg, h=h, **mesh).totals.CL / free for name, aircraft in wings.items()}
        if section == MEAN_LINE:
            data = camber_script.SECTIONS[section]
            lattice = ground_script.make_aircraft(ar, 1.0, vt.LinearAirfoil(alpha_L0=math.radians(data.alpha_l0_deg)),
                                                  data.shape)
            near, far = (_solve(lattice, alpha_deg, h=height, solver="vlm", n_panels=plate_script.MESH[0],
                                n_chord=plate_script.MESH[1]).totals.CL for height in (h, None))
            row["lattice"] = near / far
        rows.append({"ar": ar, "alpha_deg": alpha_deg, "gap": gap,
                     **{name: 100.0 * (ratio - 1.0) for name, ratio in row.items()}})
    return rows


def ground_polar_table(rows: dict[str, list[dict]]) -> str:
    """Return the increments of the case :data:`GROUND_POLAR_TABLE` as a Markdown table.

    *rows* has the result of :func:`ground_polar_rows` for each solver.
    """
    names = {"free": "free-air polar", "ground": "ground polar", "twice": "ground polar, image counted twice"}
    lines = ["| h_min/c | " + " | ".join(f"{solver.capitalize()}, {name}" for solver in rows for name in names.values())
             + " |", "|" + " ---: |" * (1 + len(rows) * len(names))]
    for cases in zip(*rows.values()):
        if (cases[0]["ar"], cases[0]["alpha_deg"]) == GROUND_POLAR_TABLE:
            lines.append(f"| {cases[0]['gap']:g} | "
                         + " | ".join(f"{row[name]:.2f}" for row in cases for name in names) + " |")
    return "\n".join(lines)


def ground_polar_long_wing(polar: str = "ground", section_point: str = "weissinger", alpha_deg: float = 4.0,
                           solver: str = "nonlinear", section: str = PLATE) -> float:
    """Return the error [%] of the mid-span lift of a very long wing with a polar of :func:`ideal_sections`.

    The strip there has no induced angle, so its lift is that of the section
    at the height of the wing. The smallest clearance is one chord.
    """
    h = _height(1.0, alpha_deg)
    aircraft = ground_script.make_aircraft(200.0, 1.0, ideal_sections(h, section)[polar])
    condition = vt.FlightCondition(V_inf=V_INF, alpha=math.radians(alpha_deg), h=h)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        strips = vt.analyze(aircraft, condition, vt.LLTSettings(
            solver_type=solver, n_panels=40, spacing="uniform", section_point=section_point,
            tolerance=1.0e-10)).spanwise[0]
    lift = float(strips.Cl[np.argmin(np.abs(strips.y))])
    return 100.0 * (lift / ideal_lift(section, math.radians(alpha_deg), h) - 1.0)


def one_polar_errors(solver: str = "linear", section: str = CAMBER,
                     heights: tuple[float, ...] = ONE_POLAR_HEIGHTS) -> dict[float, list[float]]:
    """Return the CL error [%] of a wing with one ground polar, for each height of the polar [chord].

    The heights of the wing are :data:`ONE_POLAR_WINGS`. The reference is the
    wing with the free-air polar at the same height. The wing is that of
    :data:`GROUND_POLAR_TABLE`.
    """
    ar, alpha_deg = GROUND_POLAR_TABLE

    def lifts(polar: vt.TabulatedAirfoil) -> list[float]:
        aircraft = ground_script.make_aircraft(ar, 1.0, polar)
        return [_solve(aircraft, alpha_deg, h=h, solver=solver, n_panels=plate_script.MESH[0]).totals.CL
                for h in ONE_POLAR_WINGS]

    reference = lifts(ideal_sections(1.0, section)["free"])
    return {height: [100.0 * (value / free - 1.0)
                     for value, free in zip(lifts(ideal_sections(height, section)["ground"]), reference)]
            for height in heights}


@functools.lru_cache(maxsize=16)
def panel_polar(height: float) -> vt.TabulatedAirfoil:
    """Return the polar of :data:`THICK_SECTION` from the 2D panel method at *height* [chord]."""
    from ventorum.airfoil import airfoil
    from ventorum.panel2d.solver import solve_inviscid

    alpha_deg = np.arange(-9.75, 14.5, 1.0)  # The angles of the ideal polars with camber.
    result = solve_inviscid(airfoil(THICK_SECTION), alpha_deg, height=height)
    return vt.TabulatedAirfoil(name=f"NACA {THICK_SECTION}, h/c {height:g}", alpha=np.radians(alpha_deg),
                               Cl_data=np.asarray(result.Cl), Cd_data=np.zeros_like(alpha_deg),
                               Cm_data=np.asarray(result.Cm),
                               Cl_circulation_data=np.asarray(result.Cl_circulation), h_over_c=height)


def thick_polar_errors(solver: str = "linear",
                       heights: tuple[float, ...] = THICK_POLAR_HEIGHTS) -> dict[float, list[float]]:
    """Return the CL error [%] of a wing with one polar of a section with thickness, for each height of the polar.

    The section is :data:`THICK_SECTION` with polars of the 2D panel method, the
    heights of the polar are *heights* [chord] and those of the wing are
    :data:`ONE_POLAR_WINGS`. The reference is the wing with the polar of the
    height of the wing. The wing is that of :data:`GROUND_POLAR_TABLE`.
    """
    ar, alpha_deg = GROUND_POLAR_TABLE

    def lift(polar_height: float, height: float) -> float:
        aircraft = ground_script.make_aircraft(ar, 1.0, panel_polar(polar_height))
        return _solve(aircraft, alpha_deg, h=height, solver=solver, n_panels=plate_script.MESH[0]).totals.CL

    reference = {height: lift(height, height) for height in ONE_POLAR_WINGS}
    return {polar_height: [100.0 * (lift(polar_height, height) / reference[height] - 1.0)
                           for height in ONE_POLAR_WINGS]
            for polar_height in heights}


def one_polar_table(errors: dict[float, list[float]]) -> str:
    """Return the result of :func:`one_polar_errors` as a Markdown table."""
    lines = ["| Height of the polar | " + " | ".join(f"wing at h/c = {h:g}" for h in ONE_POLAR_WINGS) + " |",
             "|" + " ---: |" * (1 + len(ONE_POLAR_WINGS))]
    lines += [f"| {height:g} | " + " | ".join(f"{value:+.2f}" for value in values) + " |"
              for height, values in errors.items()]
    return "\n".join(lines)


def ground_polar() -> list[Row]:
    """Compare the lift with a section polar of the ground height with other polars, the section and the lattice."""
    out = []

    def add(name: str, values: list[float], limit: float | None) -> None:
        out.append(Row(name, f"{min(values):+.2f} to {max(values):+.2f}", "none" if limit is None else f"{limit:g}",
                       None if limit is None else max(map(abs, values)) <= limit))

    for solver in SOLVERS:
        camber, mean_line = GROUND_POLAR_CAMBER_LIMITS[solver]
        for section, reference, name, gaps, limit in (
                (PLATE, "free", "free-air polar", ground_script.GAP_RATIOS, GROUND_POLAR_LIMIT),
                (CAMBER, "free", "free-air polar", GROUND_POLAR_CAMBER_GAPS, camber),
                (MEAN_LINE, "lattice", "lattice on the mean line", GROUND_POLAR_CAMBER_GAPS, mean_line)):
            rows = ground_polar_rows(gaps=gaps, section=section, solver=solver)
            add(f"Ground lift increment, ground polar minus {name}, {section}, {solver}, {len(rows)} cases [% of CL]",
                [row["ground"] - row[reference] for row in rows], limit)
        add(f"Lift of very long wings with the ground polar, without and with camber, {solver} [%]",
            [ground_polar_long_wing(solver=solver, section=section) for section in (PLATE, CAMBER)],
            GROUND_POLAR_LONG_LIMIT)
        add(f"CL with one polar of one chord or higher at other heights, {CAMBER}, {solver} [%]",
            [value for height, row in one_polar_errors(solver).items() if height >= 1.0 for value in row], camber)
    add(f"CL with one polar at other heights, NACA {THICK_SECTION} of the 2D panel method, linear [%]",
        [value for row in thick_polar_errors().values() for value in row], None)
    return out


# --------------------------------------------------------------------------------------- sweep and sideslip
def roll_due_to_yaw(sweep_deg: float, solver: str = "nonlinear", ar: float = 5.16) -> float:
    """Return ``d(Cl_psi)/d(CL)`` [1/deg] of an untapered wing at 3 deg, from a solve at 5 deg of sideslip.

    The yaw angle is minus the sideslip angle. The section slope is that of
    the tests, 0.105 per deg.
    """
    aircraft = straight_wing(ar, sweep_deg, airfoil=vt.LinearAirfoil(a0=0.105 * 180.0 / math.pi))
    kw = {"solver": solver, "n_panels": 24, "n_chord": 8 if solver == "vlm" else None}
    return -float(_solve(aircraft, 3.0, 5.0, **kw).totals.Cl) / 5.0 / float(_solve(aircraft, 3.0, **kw).totals.CL)


def sweep_effect() -> list[Row]:
    """Check the effect of 45 deg of sweep on the rolling moment due to yaw."""
    values = {solver: roll_due_to_yaw(45.0, solver) - roll_due_to_yaw(0.0, solver) for solver in (*SOLVERS, "vlm")}
    name = "Effect of 45 deg of sweep on d(Cl_psi)/d(CL), AR 5.16 [1/deg]"
    return [*(Row(f"{name}, {solver}", f"{values[solver]:.4f}", f"{SWEEP_EFFECT:g} +- {SWEEP_EFFECT_WIDTH:g}",
                  abs(values[solver] - SWEEP_EFFECT) <= SWEEP_EFFECT_WIDTH) for solver in SOLVERS),
            Row(f"{name}, vortex lattice", f"{values['vlm']:.4f}", "none", None)]


# --------------------------------------------------------------------------------------- former relation
def free_air_wings(airfoil: vt.LinearAirfoil) -> dict[str, vt.Aircraft]:
    """Return the wings of the comparison in free air, with one section. The last one has sweep and dihedral."""
    b2 = 4.0
    bent = 0.3 * b2
    winglet = 0.15 * b2
    angle, steep = math.radians(30.0), math.radians(80.0)
    tail = wing(((0.0, 0.0, 0.0, 0.5), (0.0, 1.0, 0.0, 0.5)), airfoil, name="Tail", position=(4.0, 0.0, 0.5))
    main = straight_wing(8.0, airfoil=airfoil).surfaces[0]
    return {
        "AR 8": straight_wing(8.0, airfoil=airfoil),
        "AR 4": straight_wing(4.0, airfoil=airfoil),
        "taper 0.5": straight_wing(8.0, airfoil=airfoil, taper=0.5),
        "sweep 15 deg": straight_wing(8.0, 15.0, airfoil=airfoil),
        "sweep 30 deg": straight_wing(8.0, 30.0, airfoil=airfoil),
        "sweep 45 deg": straight_wing(8.0, 45.0, airfoil=airfoil),
        "dihedral 10 deg": straight_wing(8.0, 0.0, 10.0, airfoil=airfoil),
        "outer part up 30 deg": _aircraft(wing((
            (0.0, 0.0, 0.0, 1.0), (0.0, b2 - bent, 0.0, 1.0),
            (0.0, b2 - bent + bent * math.cos(angle), bent * math.sin(angle), 1.0)), airfoil)),
        "winglet 80 deg": _aircraft(wing((
            (0.0, 0.0, 0.0, 1.0), (0.0, b2, 0.0, 1.0),
            (0.0, b2 + winglet * math.cos(steep), winglet * math.sin(steep), 1.0)), airfoil)),
        "wing and tail": _aircraft(main, tail),
        "sweep 30 deg, dihedral 10 deg": straight_wing(8.0, 30.0, 10.0, airfoil=airfoil),
    }


def former_linear_circulation(case: _Case) -> np.ndarray:
    """Return the circulation [m^2/s] of the linear form of the relation of Phillips and Snyder.

    ``2 |u x dl| / (a0 dA) G - sum_j (v_ij . n) G_j = V (u . n - alpha_L0)``
    with the free-stream direction ``u``.
    """
    lattice, umap = case.lattice, case.umap
    s = lattice.panel_strip[umap.unknown_panels]
    direction = freestream_direction(case.condition.alpha, case.condition.beta)
    diagonal = 2.0 * np.linalg.norm(np.cross(direction, lattice.dl[s]), axis=1) / (lattice.a0[s] * lattice.area[s])
    matrix = np.diag(diagonal) - np.einsum("ijk,ik->ij", case.tensor, lattice.normal[s])
    return np.linalg.solve(matrix, V_INF * (lattice.normal[s] @ direction - lattice.alpha_L0[s]))[umap.panel_column]


def former_circulation(case: _Case) -> np.ndarray:
    """Return the circulation [m^2/s] of the relation of Phillips and Snyder for linear sections.

    ``2 |W x dl| G = V^2 dA a0 (alpha - alpha_L0)`` with ``alpha = atan2(W . n,
    W . a)``. Newton's method starts from the linear lifting line.
    """
    lattice, tensor, umap = case.lattice, case.tensor, case.umap
    s = lattice.panel_strip[umap.unknown_panels]
    n, a, dl, a0 = lattice.normal[s], lattice.chord_dir[s], lattice.dl[s], lattice.a0[s]
    lift = V_INF**2 * lattice.area[s]
    onset = V_INF * freestream_direction(case.condition.alpha, case.condition.beta)
    start, _ = core.solve_llt_linear(lattice, case.condition, use_symmetry=umap.symmetric)
    g = start[umap.unknown_panels]
    vn, va = np.einsum("ijk,ik->ij", tensor, n), np.einsum("ijk,ik->ij", tensor, a)
    for _ in range(30):
        w = onset + np.einsum("ijk,j->ik", tensor, g)
        force = np.cross(w, dl)
        size = np.linalg.norm(force, axis=1)
        wn, wa = np.sum(w * n, axis=1), np.sum(w * a, axis=1)
        residual = 2.0 * size * g - lift * a0 * (np.arctan2(wn, wa) - lattice.alpha_L0[s])
        if np.max(np.abs(residual) / lift) < 1.0e-12:
            return g[umap.panel_column]
        jacobian = (2.0 * np.diag(size)
                    + 2.0 * g[:, None] * np.einsum("ijk,ik->ij", tensor, np.cross(dl, force / size[:, None]))
                    - (lift * a0 / (wn**2 + wa**2))[:, None] * (wa[:, None] * vn - wn[:, None] * va))
        g = g - np.linalg.solve(jacobian, residual)
    raise RuntimeError("The former relation did not converge.")


def former_lift(aircraft: vt.Aircraft, alpha_deg: float, solver: str = "nonlinear") -> tuple[float, float]:
    """Return CL [-] of a lifting line and CL of its former relation, without sideslip."""
    new = _solve(aircraft, alpha_deg, solver=solver, n_panels=20)
    case = _tensor_case(aircraft, alpha_deg, 0.0, 20, symmetric=True)
    circulation = former_circulation if solver == "nonlinear" else former_linear_circulation
    old = vt.compute_loads(case.lattice, circulation(case), case.condition, aircraft.S_ref, aircraft.b_ref,
                           aircraft.c_ref, ref_point=aircraft.moment_reference())
    return float(new.totals.CL), float(old.totals.CL)


def former() -> list[Row]:
    """Compare CL in free air without sideslip with the former relation."""
    rows = []
    for camber, index in ((0.0, 1), (zero_lift_angle_deg(0.04, 0.4), 2)):
        wings = free_air_wings(vt.LinearAirfoil(alpha_L0=math.radians(camber)))
        *_, both = wings
        section = f"alpha_L0 {camber + 0.0:.2f} deg"
        for limits in FORMER_LIMITS:
            lift = {name: former_lift(aircraft, limits[0]) for name, aircraft in wings.items()}
            changes = {name: 100.0 * (new / old - 1.0) for name, (new, old) in lift.items()}
            limited = [name for name in changes if camber or name != both]
            name = max(limited, key=lambda key: abs(changes[key]))
            rows.append(Row(
                f"CL in free air at {limits[0]:g} deg, {section}: largest change from the former relation, "
                f"{len(limited)} wings ({name}) [%]", f"{changes[name]:+.2f}", f"{limits[index]:g}",
                abs(changes[name]) <= limits[index]))
            lattice = float(_solve(wings[both], limits[0], solver="vlm", n_panels=20, n_chord=8).totals.CL)
            new, old = (100.0 * (value / lattice - 1.0) for value in lift[both])
            rows.append(Row(f"The same for {both}: change; difference from the lattice, former and new relation [%]",
                            f"{changes[both]:+.2f}; {old:+.2f}, {new:+.2f}", "none", None))
            linear = {name: former_lift(aircraft, limits[0], "linear") for name, aircraft in wings.items()}
            changes = {name: 100.0 * (new / old - 1.0) for name, (new, old) in linear.items()}
            for names, text in (([key for key in changes if key != both], f"{len(changes) - 1} wings"), ([both], both)):
                name = max(names, key=lambda key: abs(changes[key]))
                rows.append(Row(f"CL of the linear solver in free air at {limits[0]:g} deg, {section}: largest change from "
                                f"the former relation, {text}" + (f" ({name})" if name != text else "") + " [%]",
                                f"{changes[name]:+.2f}", "none", None))
    return rows


# --------------------------------------------------------------------------------------- convergence
def convergence() -> list[Row]:
    """Count the solves without convergence from attached flow to large angles."""
    section = stall_section()
    failed = total = 0
    for ar, sweep, gap in itertools.product((4.0, 8.0, 12.0), (0.0, 30.0), (None, 1.25)):
        aircraft = straight_wing(ar, sweep, airfoil=section)
        aft = 0.75 + 0.5 * ar * math.tan(math.radians(sweep))
        for alpha in range(2, 31):
            h = None if gap is None else gap + aft * math.sin(math.radians(alpha))
            failed += not _solve(aircraft, float(alpha), h=h, n_panels=20).converged
            total += 1
    return [Row(f"Solves without convergence, 2 to 30 deg, {total} cases", str(failed), str(CONVERGENCE_LIMIT),
                failed <= CONVERGENCE_LIMIT)]


# --------------------------------------------------------------------------------------- round tips
def round_tip_wing(shape: str, ar: float) -> vt.Aircraft:
    """Return a wing with elliptic or round tips and a semi-span of 1 m.

    *shape* is a key of :data:`ROUND_TIP_WINGS`. *ar* is the aspect ratio of
    the exact ellipse, or the span over the chord. The smallest tip chord is
    2 % of the root chord.
    """
    angle = np.linspace(0.0, 0.5 * math.pi, 25 if shape == "ellipse" else 9)
    if shape == "ellipse":
        root = 8.0 / (math.pi * ar)
        y, ratio = np.sin(angle), np.cos(angle)
    else:
        root = 2.0 / ar
        y, ratio = np.r_[0.0, 1.0 - 0.5 * root * (1.0 - np.sin(angle))], np.r_[1.0, np.cos(angle)]
    chord = root * np.maximum(ratio, 0.02)
    # The half-chord line is straight, so the quarter chord is 0.25 (c_root - c) aft of that of the root.
    return _aircraft(wing(tuple((0.25 * (root - c), float(b), 0.0, float(c)) for b, c in zip(y, chord))))


def tip_chord_speed(aircraft: vt.Aircraft, strips: int, alpha_deg: float) -> tuple[float, float]:
    """Return the chordwise speed over ``V_inf`` of the last strip at its section point and at its bound vortex.

    The induced velocity is that of the circulation of the linear solver.
    """
    case = _tensor_case(aircraft, alpha_deg, 0.0, strips, symmetric=True)
    lattice, umap = case.lattice, case.umap
    gamma = core.linear_llt_from_tensor(lattice, case.condition, umap, case.tensor)
    strip = lattice.panel_strip[umap.unknown_panels]
    last = int(np.argmax(lattice.qc_mid[umap.unknown_panels, 1]))
    onset = V_INF * freestream_direction(case.condition.alpha, 0.0)
    vortex = core._llt_tensors_at(lattice, umap, onset[None, :] / V_INF, [None], lattice.cp[umap.unknown_panels])[0]
    axis = section_speed.section_axis(lattice.chord_dir[strip], lattice.dl[strip])[last]
    at_point, at_vortex = (float((onset + gamma @ tensor[last]) @ axis) / V_INF for tensor in (case.tensor, vortex))
    return at_point, at_vortex


def round_tip_table(cases: tuple[tuple[str, float, int, float], ...] = ROUND_TIP_TABLE) -> str:
    """Return the chordwise speed at the tip and the lift of both solvers for *cases* as a Markdown table."""
    lines = ["| Wing | Aspect ratio | Strips per semi-span | Angle of attack [deg] | Chordwise speed of the last strip "
             "[V]: at the section point / at the bound vortex | Strips with the free-stream speed | Their part of the "
             "area [%] | CL, nonlinear solver | CL, linear solver |", "| :--- |" + " ---: |" * 8]
    for shape, ar, strips, alpha in cases:
        aircraft = round_tip_wing(shape, ar)
        result, linear = (_solve(aircraft, alpha, solver=solver, n_panels=strips) for solver in ("nonlinear", "linear"))
        if not result.converged:
            raise RuntimeError(f"The nonlinear lifting line did not converge for {(shape, ar, strips, alpha)}.")
        lattice, onset = result.details["lattice"], result.details.get("onset_speed_strips", np.zeros(0, dtype=int))
        area = 100.0 * float(np.sum(lattice.area[onset]) / np.sum(lattice.area))
        speeds = " / ".join(f"{speed:.2f}" for speed in tip_chord_speed(aircraft, strips, alpha))
        lines.append(f"| {shape} | {ar:g} | {strips} | {alpha:g} | {speeds} | {len(onset)} | {area:.2g} | "
                     f"{result.totals.CL:.4f} | {linear.totals.CL:.4f} |")
    return "\n".join(lines)


def round_tips() -> list[Row]:
    """Count the solves without convergence on round tips and compare the lift with the linear solver."""
    failed, differences = 0, {}
    for (shape, values), strips, alpha in itertools.product(ROUND_TIP_WINGS.items(), ROUND_TIP_STRIPS,
                                                            ROUND_TIP_ALPHAS_DEG):
        for ar in values:
            aircraft = round_tip_wing(shape, ar)
            result = _solve(aircraft, alpha, n_panels=strips)
            linear = _solve(aircraft, alpha, solver="linear", n_panels=strips)
            failed += not result.converged
            differences[f"{shape}, aspect ratio {ar:g}, {strips} strips, {alpha:g} deg"] = (
                100.0 * (result.totals.CL / linear.totals.CL - 1.0))
    name = max(differences, key=lambda key: abs(differences[key]))
    return [Row(f"Solves without convergence on round tips, {len(differences)} cases", str(failed), "0", failed == 0),
            Row(f"CL of the nonlinear solver minus the linear solver on round tips, largest value ({name}) [%]",
                f"{differences[name]:+.2f}", f"{ROUND_TIP_LIFT_LIMIT:g}",
                abs(differences[name]) <= ROUND_TIP_LIFT_LIMIT)]


#: Checks of the script, in the order of the report.
CHECKS = {
    "long_wings": long_wings, "two_solvers": two_solvers, "section_angle": section_angle,
    "linear_section": linear_section, "derivatives": derivatives,
    "ground": ground, "ground_camber": ground_camber, "ground_polar": ground_polar, "sweep_effect": sweep_effect,
    "former": former, "convergence": convergence, "round_tips": round_tips,
}


def run(names: tuple[str, ...] = tuple(CHECKS)) -> list[Row]:
    """Run the checks *names* on the CPU and return their rows. The device setting is restored."""
    unknown = [name for name in names if name not in CHECKS]
    if unknown:
        raise ValueError(f"Unknown checks {unknown}; use {list(CHECKS)}.")
    previous = vt.gpu.get_device()
    vt.gpu.set_device("cpu")
    try:
        return [row for name in names for row in CHECKS[name]()]
    finally:
        vt.gpu.set_device(previous)


def main(argv: list[str] | None = None) -> int:
    """Print the measured values and the limits, and return a nonzero status when a value is outside its limit."""
    names = tuple(sys.argv[1:] if argv is None else argv) or tuple(CHECKS)
    print("ventorum:", vt.__file__)
    print()
    rows = run(names)
    print("| Check | Measured | Limit | Result |")
    print("| --- | ---: | ---: | --- |")
    for row in rows:
        print(f"| {row.check} | {row.measured} | {row.limit} | "
              f"{'no limit' if row.passed is None else 'passed' if row.passed else 'FAILED'} |")
    return int(any(row.passed is False for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
