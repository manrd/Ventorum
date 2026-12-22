# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Couple the lifting line and the vortex lattice with the polar of an ideal flat plate near the ground.

Run from the repository root::

    python validation/v1_line_ground_polar.py

A section polar with a height axis holds the 2D ground effect of the section.
The potential-flow model of the wing also holds a part of this effect. The
viscous coupling must count it once. The script couples each model with the
inviscid polar of a thin flat plate near the ground. This polar has no
viscous effect and no thickness effect. The coupled lift must therefore be
close to the inviscid lift of the same model.

Cases
-----
* Polar: the circulation lift of a flat plate. The plate pitches about its
  quarter chord at a constant height, and the onset is parallel to the
  ground, as in a polar with a height axis. The plate is a sheet of lumped
  vortices with images in the ground: one vortex at the quarter point and
  one control point at the three-quarter point of each panel (J. Katz and
  A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge University Press,
  2001). Two panel counts give the extrapolated value.
* Geometry, heights and angles of attack: the unswept rectangular wings of
  ``validation/lifting_line_ground.py`` (chord 1 m).
* Values: the lift increment of each model, in per cent of its own inviscid
  free-air CL::

      100 * (CL(h) - CL(free air)) / CL(free air)

  The identity error is the coupled increment minus the inviscid increment.
* Lifting line: both section rules (``section_point``). With
  ``"weissinger"`` the section point is at the three-quarter chord. With
  ``"quarter_chord"`` it is on the bound vortex. The bound image then gives no
  upwash at the section point, so the inviscid line has no 2D ground effect,
  and the polar supplies it.
* Device: the CPU. The script restores the device setting.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np

import ventorum as vt
from validation.lifting_line_ground import _MARGIN, ALPHA_VALUES_DEG, AR_VALUES, GAP_RATIOS, V_INF, make_aircraft
from ventorum.aero.polar_table import PolarTable
from ventorum.viscous.alpha_correction import solve_viscous

#: Models measured: name, solver of the inviscid result, model of the coupling and section rule of the lifting line.
MODELS = {
    "lattice": ("vlm", "vlm", None),
    "line": ("linear", "llt", "weissinger"),
    "quarter_chord_line": ("linear", "llt", "quarter_chord"),
}
#: Strips per semi-span of all models and chordwise panels of the lattice [-].
MESH = (12, 8)
#: Case of the table: aspect ratio [-] and angle of attack [deg].
TABLE_CASE = (8.0, 4.0)
#: Section angles of the polar [deg].
POLAR_ANGLES_DEG = np.arange(-4.0, 14.5, 1.0)
#: Panel count of the coarse plate solution [-]. The fine solution has twice this count.
PLATE_PANELS = 50


def _plate_circulation_lift(alpha: float, height: float | None, n_panels: int) -> float:
    """Return ``2 Gamma / (V c)`` [-] of one plate solution at *alpha* [rad] and *height* [chord]."""
    start = np.arange(n_panels) / n_panels
    slope = np.array([math.cos(alpha), -math.sin(alpha)])
    normal = np.array([math.sin(alpha), math.cos(alpha)])
    centre = np.array([0.0, 0.0 if height is None else height])
    # Distances from the quarter chord, along the chord [chord].
    vortex, control = (centre + (start + part / n_panels - 0.25)[:, None] * slope for part in (0.25, 0.75))

    def normal_velocity(source: np.ndarray, sign: float) -> np.ndarray:
        r = control[:, None] - source[None]
        cross = r[..., 1] * normal[0] - r[..., 0] * normal[1]
        return sign * cross / (2.0 * np.pi * np.sum(r * r, axis=2))

    matrix = normal_velocity(vortex, 1.0)
    if height is not None:
        matrix = matrix + normal_velocity(vortex * np.array([1.0, -1.0]), -1.0)
    return 2.0 * float(np.linalg.solve(matrix, np.full(n_panels, -normal[0])).sum())


def plate_lift(alpha: float, height: float | None = None, n_panels: int = PLATE_PANELS) -> float:
    """Return the circulation lift of the ideal flat plate.

    Parameters
    ----------
    alpha : float
        Angle of attack [rad].
    height : float or None, optional
        Height of the quarter chord above the ground [chord]. None is free air.
    n_panels : int, optional
        Panel count of the coarse solution [-].

    Returns
    -------
    float
        ``2 Gamma / (V c)`` [-], extrapolated from *n_panels* and twice this
        count (error of second order in the panel length).
    """
    coarse, fine = (_plate_circulation_lift(alpha, height, count) for count in (n_panels, 2 * n_panels))
    return fine + (fine - coarse) / 3.0


def plate_polar(heights: tuple[float, ...]) -> PolarTable:
    """Return the ground polar of the ideal flat plate at the *heights* [chord], without drag and moment."""
    lift = np.array([[plate_lift(math.radians(angle), height) for angle in POLAR_ANGLES_DEG] for height in heights])
    # The inviscid polar is the same at each Reynolds number.
    lift = np.stack([lift, lift])[:, None]
    zero = np.zeros_like(lift)
    return PolarTable(Re=np.array([1.0e4, 1.0e9]), flap_deg=np.array([0.0]), alpha_deg=POLAR_ANGLES_DEG, Cl=lift,
                      Cd=zero, Cm=zero, h_over_c=np.array(heights), Cl_circulation=lift,
                      source_info={"section": "flat plate, inviscid"})


def _settings(model: str, mesh: tuple[int, int]) -> vt.SolverSettings:
    """Return the solver settings of one model."""
    solver, _, rule = MODELS[model]
    if rule is None:
        return vt.SolverSettings(solver_type=solver, n_panels=mesh[0], n_chord=mesh[1])
    return vt.LLTSettings(solver_type=solver, n_panels=mesh[0], section_point=rule)


def measure(ar_values: tuple[float, ...] = AR_VALUES, alphas_deg: tuple[float, ...] = ALPHA_VALUES_DEG,
            gaps: tuple[float, ...] = GAP_RATIOS, mesh: tuple[int, int] = MESH) -> list[dict]:
    """Return one row per wing, angle of attack and height.

    Parameters
    ----------
    ar_values : tuple of float, optional
        Aspect ratios [-].
    alphas_deg : tuple of float, optional
        Angles of attack [deg].
    gaps : tuple of float, optional
        Smallest clearance over the chord [-].
    mesh : tuple of (int, int), optional
        Strips per semi-span and chordwise panels of the lattice [-].

    Returns
    -------
    list of dict
        The keys ``ar``, ``alpha_deg`` and ``gap`` give the case. Each name of
        ``MODELS`` holds a tuple: the lift increments [%] of the inviscid
        model and of the coupling with the ideal ground polar.
    """
    rows = []
    previous = vt.gpu.get_device()
    vt.gpu.set_device("cpu")
    try:
        with warnings.catch_warnings():
            # The notes near the ground are not the subject of the script.
            warnings.simplefilter("ignore", RuntimeWarning)
            for ar, alpha_deg in itertools.product(ar_values, alphas_deg):
                aircraft, alpha = make_aircraft(ar, 1.0), math.radians(alpha_deg)
                free = {model: vt.analyze(aircraft, vt.FlightCondition(V_inf=V_INF, alpha=alpha),
                                          _settings(model, mesh)).totals.CL for model in MODELS}
                for gap in gaps:
                    # The trailing edge is 0.75 m aft of the quarter-chord line, and all strips have the height h.
                    h = gap * (1.0 + _MARGIN) + 0.75 * math.sin(alpha)
                    condition = vt.FlightCondition(V_inf=V_INF, alpha=alpha, h=h)
                    polar = plate_polar((0.95 * h, h, 1.05 * h))
                    row = {"ar": float(ar), "alpha_deg": float(alpha_deg), "gap": float(gap)}
                    for model, (_, coupling, _) in MODELS.items():
                        settings = _settings(model, mesh)
                        inviscid = vt.analyze(aircraft, condition, settings).totals.CL
                        coupled = solve_viscous(aircraft, condition, settings, polar, model=coupling, tol=1.0e-10)
                        if not coupled.converged:
                            raise RuntimeError(f"The coupling of the {model} did not converge at {row}.")
                        row[model] = tuple(100.0 * (float(cl) / free[model] - 1.0)
                                           for cl in (inviscid, coupled.totals.CL))
                    rows.append(row)
    finally:
        vt.gpu.set_device(previous)
    return rows


def identity_errors(rows: list[dict], model: str) -> list[float]:
    """Return the coupled minus the inviscid lift increment [% of CL] of one model in *rows*."""
    return [row[model][1] - row[model][0] for row in rows]


def summary_table(rows: list[dict]) -> str:
    """Return the lift increments [% of CL] of *rows* as a Markdown table, one line per height."""
    lines = ["| h_min/c | Lattice | Lattice, coupled | Line, 3/4 chord | Line, 3/4 chord, coupled "
             "| Line, 1/4 chord | Line, 1/4 chord, coupled |", "|" + " ---: |" * 7]
    for row in sorted(rows, key=lambda item: item["gap"]):
        cells = " | ".join(f"{value:.2f}" for model in MODELS for value in row[model])
        lines.append(f"| {row['gap']:g} | {cells} |")
    return "\n".join(lines)


def table_rows(rows: list[dict]) -> list[dict]:
    """Return the rows of the case of the manual table (see ``TABLE_CASE``)."""
    return [row for row in rows if (row["ar"], row["alpha_deg"]) == TABLE_CASE]


def main() -> int:
    """Print all cases and the ranges of the identity error."""
    print("ventorum:", vt.__file__)
    print(f"Mesh: {MESH[0]} strips per semi-span, {MESH[1]} chordwise panels of the lattice.")
    print("Lift increments [% of the free-air CL of the same model], inviscid and coupled with the ideal ground polar.")
    rows = measure()
    for ar, alpha_deg in sorted({(row["ar"], row["alpha_deg"]) for row in rows}):
        print(f"\nAR {ar:g}, alpha {alpha_deg:g} deg\n")
        print(summary_table([row for row in rows if (row["ar"], row["alpha_deg"]) == (ar, alpha_deg)]))
    print()
    for model in MODELS:
        errors = identity_errors(rows, model)
        print(f"Coupled minus inviscid, {model}: {min(errors):+.2f} to {max(errors):+.2f} % of CL.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
