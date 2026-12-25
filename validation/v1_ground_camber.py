# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Couple the vortex lattice with the ideal ground polars of thin sections with camber and with a flap.

Run from the repository root::

    python validation/v1_ground_camber.py

The images of a section in the ground lower the speed along its chord. The
flow follows the slope of the mean line at this lower speed, so the camber
gives less lift. The boundary condition of the lattice holds this loss, and a
section polar with a height axis holds it too. The viscous coupling must count
it once.

Cases
-----
* Sections: a flat section, a flat section whose normals have a zero-lift angle
  of -4 deg (a wing without a mean line), the mean line of the NACA 4402, and a
  flat section with a flap of a quarter of the chord.
* Polars: the circulation lift of the section, which pitches about its quarter
  chord at a constant height. Each panel has a vortex at its quarter point and a
  control point at its three-quarter point, on the mean line. The flow is
  tangential to the mean line, and each vortex has its image in the ground (J.
  Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge University
  Press, 2001). The solution uses no function of the package. Without a flap,
  the section has the panel count of the lattice, so the mesh gives no
  difference. A flapped polar must have the full flap effect, so its section has
  a fine mesh.
* Long wing: the lift of the middle strip against the polar at the angle and
  height of the wing. This is the exact condition of the coupling. The images
  cancel the downwash of the tips, so the aspect ratio has no effect near the
  ground.
* Wing of aspect ratio 8: the lift against the lattice without polars. The last
  rows use one polar of the section without a flap at the height of the wing
  (``PolarTable.at``). The coupling adds the flap to this polar and reads it at a
  larger angle.
* One polar at all heights: the lift of the same wing with one polar of a fixed
  height against the lift with a polar of its own height. The polar of the thin
  section is the ideal one. The NACA 0012 polar comes from the 2D panel method of
  the package (inviscid, with thickness).
* Device: the CPU. The script restores the device setting.

The exit code is 1 if the lift of a long wing without a flap differs from its
polar by more than ``LONG_WING_LIMIT``.
"""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

import ventorum as vt
from ventorum.aero.polar_table import PolarTable
from ventorum.airfoil import naca
from ventorum.panel2d.solver import solve_inviscid
from ventorum.viscous.alpha_correction import solve_viscous

#: Largest difference of a long wing from its own ground polar [%].
LONG_WING_LIMIT = 0.3
#: Heights of the quarter chord over the chord [-].
HEIGHTS = (1.2, 0.6, 0.3)
#: Angle of attack of the tables [deg].
ALPHA_DEG = 4.0
#: Aspect ratios of the two wings [-] and their strips per semi-span [-].
LONG_WING = (150.0, 24)
WING = (8.0, 16)
#: Chordwise panels of the lattice [-], and of the 2D section of a flapped polar [-].
N_CHORD = 8
FLAP_POLAR_PANELS = 128
#: Hinge of the flap [chord]: an edge between two panels. Flap angles of the table [deg], positive down.
HINGE = 0.75
FLAPS_DEG = (5.0, 10.0)
#: Section angles of the polars [deg].
POLAR_ANGLES_DEG = np.arange(-9.0, 15.1, 1.5)
#: Speed of all cases [m/s].
V_INF = 30.0

#: A mean line: heights [chord] and slopes [-] at the chord fractions.
MeanLine = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def turned_normal(alpha_l0_deg: float) -> MeanLine:
    """Return a flat section whose normals have the zero-lift angle *alpha_l0_deg* [deg]."""
    slope = math.tan(math.radians(alpha_l0_deg))
    return lambda s: (np.zeros_like(s), np.full_like(s, slope))


def naca_mean_line(name: str) -> MeanLine:
    """Return the mean line of a NACA 4-digit section with camber (NACA Report 460, 1933)."""
    m, p = int(name[0]) / 100.0, int(name[1]) / 10.0

    def line(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        part = np.where(s < p, m / p**2, m / (1.0 - p) ** 2)
        start = np.where(s < p, 0.0, 1.0 - 2.0 * p)
        return part * (start + 2.0 * p * s - s * s), 2.0 * part * (p - s)

    return line


class Section(NamedTuple):
    """A thin section and its inputs in a wing: the zero-lift angle of the airfoil [deg] and the shape."""

    line: MeanLine
    alpha_l0_deg: float = 0.0
    shape: str | None = None


#: Sections of the tables.
SECTIONS = {
    "no camber": Section(turned_normal(0.0)),
    "zero-lift angle -4 deg": Section(turned_normal(-4.0), -4.0),
    "NACA 4402 mean line": Section(naca_mean_line("4402"), -4.0, "4402"),
}


def section_lift(line: MeanLine, alpha: float, height: float | None, n_panels: int = N_CHORD,
                 flap: float = 0.0) -> float:
    """Return the circulation lift of a thin section.

    Parameters
    ----------
    line : callable
        The mean line.
    alpha : float
        Angle of attack [rad]. The section turns about its quarter chord.
    height : float or None
        Height of the quarter chord above the ground [chord]. None is free air.
    n_panels : int, optional
        Panel count [-].
    flap : float, optional
        Turn of the section behind :data:`HINGE` [rad], positive down.

    Returns
    -------
    float
        ``2 Gamma / (V c)`` [-].
    """
    hinge = np.array([HINGE, float(line(np.array([HINGE]))[0][0])])

    def turn(points: np.ndarray, angle: float) -> np.ndarray:
        """Turn *points* nose up by *angle* [rad]."""
        c, s = math.cos(angle), math.sin(angle)
        return points @ np.array([[c, -s], [s, c]])

    def place(part: float) -> tuple[np.ndarray, np.ndarray]:
        s = (np.arange(n_panels) + part) / n_panels
        z, slope = line(s)
        points, aft = np.stack([s, z], axis=1), s > HINGE
        points[aft] = hinge + turn(points[aft] - hinge, flap)
        angle = np.arctan(slope) - np.where(aft, flap, 0.0) - alpha
        points = turn(points - np.array([0.25, 0.0]), alpha) + np.array([0.0, height or 0.0])
        return points, np.stack([-np.sin(angle), np.cos(angle)], axis=1)

    vortices, _ = place(0.25)
    controls, normals = place(0.75)
    matrix = np.zeros((n_panels, n_panels))
    for sources, sign in ((vortices, 1.0), (vortices * np.array([1.0, -1.0]), 0.0 if height is None else -1.0)):
        r = controls[:, None] - sources[None]
        if sign:
            matrix += sign * (r[..., 1] * normals[:, None, 0] - r[..., 0] * normals[:, None, 1]) / (
                2.0 * np.pi * np.sum(r * r, axis=2))
    return 2.0 * float(np.linalg.solve(matrix, -normals[:, 0]).sum())


@functools.cache
def ideal_polar(section: Section, height: float | None, flap_deg: float = 0.0) -> PolarTable:
    """Return the ideal polar table of a section.

    Parameters
    ----------
    section : Section
        The section.
    height : float or None
        The table has five heights around this one [chord], which is one of
        them. None gives a table of free air.
    flap_deg : float, optional
        Flap angle [deg], positive down.

    Returns
    -------
    PolarTable
        Circulation lift, without drag and moment.
    """
    n_panels = FLAP_POLAR_PANELS if flap_deg else N_CHORD
    heights = (None,) if height is None else tuple(height * f for f in (0.8, 0.9, 1.0, 1.1, 1.2))
    lift = np.array([[section_lift(section.line, math.radians(angle), h, n_panels, math.radians(flap_deg))
                      for angle in POLAR_ANGLES_DEG] for h in heights])
    # The inviscid polar is the same at each Reynolds number.
    lift = np.stack([lift, lift])[:, None]
    lift = lift[:, :, 0] if height is None else lift
    zero = np.zeros_like(lift)
    return PolarTable(Re=np.array([1.0e4, 1.0e9]), flap_deg=np.array([flap_deg]), alpha_deg=POLAR_ANGLES_DEG,
                      Cl=lift, Cd=zero, Cm=zero, h_over_c=None if height is None else np.array(heights),
                      Cl_circulation=lift, source_info={"section": "thin section, inviscid"})


def one_polar(section: Section, height: float | None) -> vt.TabulatedAirfoil:
    """Return the ideal polar of a section at one height [chord], or that of free air (None)."""
    at = {} if height is None else {"h_over_c": height}
    return ideal_polar(section, height).at(Re=1.0e6, flap_deg=0.0, **at)


@functools.cache
def thick_polar(name: str, height: float | None) -> vt.TabulatedAirfoil:
    """Return the inviscid polar of a NACA section with its thickness at one height [chord] (None: free air)."""
    result = solve_inviscid(naca(name), POLAR_ANGLES_DEG, height=height)
    return vt.TabulatedAirfoil(name=f"NACA {name}, inviscid", alpha=np.radians(POLAR_ANGLES_DEG), Cl_data=result.Cl,
                               Cd_data=np.zeros(POLAR_ANGLES_DEG.size), Cm_data=result.Cm,
                               Cl_circulation_data=result.Cl_circulation, h_over_c=height)


def make_wing(section: Section, aspect_ratio: float, flap_deg: float = 0.0) -> vt.Aircraft:
    """Return a rectangular wing with a chord of 1 m and the reference point at its quarter chord.

    The flap covers the full span. *aspect_ratio* is in [-] and *flap_deg* in [deg], positive down.
    """
    airfoil = vt.LinearAirfoil(alpha_L0=math.radians(section.alpha_l0_deg))
    flap = vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=HINGE, deflection=math.radians(flap_deg))
    wing = vt.LiftingSurface(name="wing", semi_span=0.5 * aspect_ratio, controls=[flap] if flap_deg else [], sections=[
        vt.WingSection(eta, 1.0, airfoil=airfoil, shape=section.shape) for eta in (0.0, 1.0)])
    aircraft = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
    aircraft.compute_reference_values()
    return aircraft


def middle_lift(result: vt.SolverResult) -> float:
    """Return the circulation lift [-] of the strip nearest to the plane of symmetry."""
    span = result.spanwise[0]
    return float(span.Cl[np.argmin(np.abs(span.y))])


def _solve(section: Section, wing: tuple[float, int], height: float | None, flap_deg: float = 0.0, coupled: bool = True,
           polar: vt.TabulatedAirfoil | None = None):
    """Return the result of one wing with *polar* or its ideal polar, or of the lattice without polars."""
    aircraft = make_wing(section, wing[0], flap_deg)
    # The chord is 1 m, so the height in m is the height over the chord.
    condition = vt.FlightCondition(V_inf=V_INF, alpha=math.radians(ALPHA_DEG), h=height)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=wing[1], n_chord=N_CHORD, spacing="uniform")
    if not coupled:
        return vt.analyze(aircraft, condition, settings)
    result = solve_viscous(aircraft, condition, settings, polar or ideal_polar(section, height, flap_deg), model="vlm",
                           tol=1.0e-10)
    if not result.converged:
        raise RuntimeError(f"The coupling did not converge: {section[1:]}, height {height}, flap {flap_deg} deg.")
    return result


def _one_polar_at_all_heights() -> dict[str, dict]:
    """Return the differences [%] of the lift with one polar from the lift with a polar of the height of the wing."""
    thin, flat = SECTIONS["zero-lift angle -4 deg"], SECTIONS["no camber"]
    rows = {}
    for name, section, polar in (("thin section", thin, functools.partial(one_polar, thin)),
                                 ("NACA 0012", flat, functools.partial(thick_polar, "0012"))):
        lift = {made: {h: _solve(section, WING, h, polar=polar(made)).totals.CL for h in (None, *HEIGHTS)}
                for made in (None, *HEIGHTS)}
        for made in HEIGHTS:
            rows[f"{name}, polar of h/c = {made:g}"] = {h: 100.0 * (value / lift[h][h] - 1.0)
                                                        for h, value in lift[made].items()}
    return rows


def measure() -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    """Return the lift differences [%] of the long wing and of the wing of aspect ratio 8.

    Returns
    -------
    tuple of dict
        Each row name holds the difference [%] for each height over the chord
        [-]. The first dict compares the middle strip of the long wing with the
        polar. The second one compares CL with the lattice without polars. It
        also has free air (the key None) and the flaps. The third one compares
        CL with one polar at all heights and CL with a polar of each height.
    """
    previous = vt.gpu.get_device()
    vt.gpu.set_device("cpu")
    try:
        with warnings.catch_warnings():
            # The notes near the ground are not the subject of the script.
            warnings.simplefilter("ignore", RuntimeWarning)
            alpha = math.radians(ALPHA_DEG)
            long_wing = {name: {h: 100.0 * (middle_lift(_solve(section, LONG_WING, h))
                                            / section_lift(section.line, alpha, h) - 1.0)
                                for h in HEIGHTS} for name, section in SECTIONS.items()}
            rows = [(name, section, 0.0, False) for name, section in SECTIONS.items()]
            rows += [(f"no camber, flap {flap:g} deg down{', one clean polar' if clean else ''}", SECTIONS["no camber"],
                      flap, clean) for clean in (False, True) for flap in FLAPS_DEG]
            wing = {name: {h: 100.0 * (_solve(section, WING, h, flap, polar=one_polar(section, h) if clean else None).totals.CL
                                       / _solve(section, WING, h, flap, coupled=False).totals.CL - 1.0)
                           for h in (None, *HEIGHTS)} for name, section, flap, clean in rows}
            one = _one_polar_at_all_heights()
    finally:
        vt.gpu.set_device(previous)
    return long_wing, wing, one


def summary_table(rows: dict[str, dict]) -> str:
    """Return the lift differences [%] of *rows* as a Markdown table."""
    heights = list(next(iter(rows.values())))
    heads = ["free air" if h is None else f"h/c = {h:g}" for h in heights]
    lines = [f"| Section | {' | '.join(heads)} |", "| --- |" + " ---: |" * len(heads)]
    lines += [f"| {name} | {' | '.join(f'{values[h]:+.2f}' for h in heights)} |" for name, values in rows.items()]
    return "\n".join(lines)


def main() -> int:
    """Print the tables. Return 1 if a long wing does not have the lift of its polar."""
    print("ventorum:", vt.__file__)
    long_wing, wing, one = measure()
    print(f"\nMiddle strip of a wing of aspect ratio {LONG_WING[0]:g} at {ALPHA_DEG:g} deg against its polar [%]\n")
    print(summary_table(long_wing))
    print(f"\nCL of a wing of aspect ratio {WING[0]:g} at {ALPHA_DEG:g} deg against the lattice without polars [%]\n")
    print(summary_table(wing))
    print(f"\nCL of the same wing with one polar at all heights against a polar of each height [%]\n\n{summary_table(one)}")
    worst = max(abs(value) for values in long_wing.values() for value in values.values())
    print(f"\nLargest difference of the long wing: {worst:.2f} % (limit {LONG_WING_LIMIT:g} %)")
    return int(worst > LONG_WING_LIMIT)


if __name__ == "__main__":
    raise SystemExit(main())
