# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Measure the lift error of a polar table that is too short in the viscous coupling by angle-of-attack correction.

Run from the repository root::

    python validation/v1_panel_short_table.py

The local lift of a wing goes to zero at a tip. A section polar table that
starts above the zero-lift angle does not contain the angles of the tip
strips. These strips hold the end lift of the table, and a large angle
correction must give this lift where the wing has none. The coupling
converges, but the wing has too much lift and much too much induced drag. A
table that stops below the angles of the inner strips gives too little lift.

The script solves each case with a short table and with the complete table of
the same section. It compares the lift error with two quantities of the short
solution:

* The largest correction [deg] of the strips outside the table. It does not show the
  error. A narrow strip at a tip needs a large turn for a small part of the lift of
  the wing. A wide strip needs a small turn for a large part.
* The estimate of the trust rule
  (:func:`ventorum.viscous.alpha_correction._held_lift_change`). It continues the lift
  curve of the table with the end slope and makes one Newton step of the strip equations.

Cases
-----
* Models: the 3D panel method (:data:`CASES`), the vortex lattice and the lifting
  line (:data:`LATTICE_CASES`).
* Geometry: rectangular wings of NACA 0012, chord 1 m, uniform strips.
* Polar: a smooth lift curve of a viscous section with a slope below the
  inviscid value and a maximum near 14 deg, at each full degree. The complete
  table goes from -20 to 20 deg. A short table has the same points in a smaller range.
* Each case converges in a few iterations, so its result does not depend on
  the processor. No strip is past the maximum of the lift.
* Device: the CPU. The script restores the device setting.
"""

from __future__ import annotations

import math
import warnings
from unittest import mock

import numpy as np

import ventorum as vt
from ventorum import gpu
from ventorum.viscous import alpha_correction

#: Aspect ratio [-], strips per semi-span [-], angle of attack [deg], first and last angle of the short table [deg].
CASES = (
    (16.0, 6, 4.0, 3.0, 20.0),
    (8.0, 4, 4.0, 3.0, 20.0),
    (16.0, 24, 8.0, 4.0, 20.0),
    (5.0, 6, 4.0, 3.0, 20.0),
    (5.0, 12, 8.0, 3.0, 20.0),
    (8.0, 16, 12.0, 5.0, 20.0),
    (16.0, 24, 4.0, 3.0, 20.0),
    (5.0, 24, 8.0, 3.0, 20.0),
    (8.0, 4, 8.0, -20.0, 6.0),
    (5.0, 8, 8.0, -20.0, 5.0),
)
#: The same values for the vortex lattice and the lifting line.
LATTICE_CASES = (
    (8.0, 40, 6.0, -20.0, 5.0),
    (8.0, 40, 8.0, -20.0, 6.0),
    (8.0, 40, 10.0, -20.0, 6.0),
    (16.0, 24, 4.0, 3.0, 20.0),
    (5.0, 12, 4.0, 3.0, 20.0),
    (8.0, 40, 8.0, 4.0, 20.0),
    (8.0, 40, 6.0, 5.0, 20.0),
)
#: Names of the models in the tables.
MODELS = {"panel3d": "3D panel method", "vlm": "vortex lattice", "llt": "lifting line"}
#: Chordwise panels of each side of the wing in the 3D panel method [-].
N_CHORD = 16
#: Chordwise panels of the vortex lattice [-].
N_CHORD_LATTICE = 4
#: First and last angle of the complete table [deg].
COMPLETE_DEG = (-20.0, 20.0)
#: Speed [m/s].
V_INF = 30.0


def section_polar(first_deg: float, last_deg: float) -> vt.TabulatedAirfoil:
    """Return the points of the section curve from *first_deg* to *last_deg* [deg].

    The lift is that of a flat plate with a trailing-edge separation point that
    moves forward past 14 deg (the relation of Kirchhoff, as in T. S. Beddoes and
    J. G. Leishman, "A Semi-Empirical Model for Dynamic Stall", Journal of the
    American Helicopter Society 34(3), 1989). The attached slope is 5.9 per rad.
    """
    angle = np.arange(first_deg, last_deg + 0.5)
    size = np.abs(angle)
    attached = np.where(size <= 14.0, 1.0 - 0.4 * np.exp((size - 14.0) / 3.0), 0.02 + 0.58 * np.exp((14.0 - size) / 5.0))
    lift = np.sign(angle) * 5.9 * np.sin(np.radians(size)) * ((1.0 + np.sqrt(attached)) / 2.0) ** 2
    return vt.TabulatedAirfoil(name=f"{first_deg:g} to {last_deg:g} deg", alpha=np.radians(angle), Cl_data=lift,
                               Cd_data=0.008 + 0.01 * lift**2, Cm_data=np.zeros(angle.size), Re=1.0e6)


def solve(ar: float, strips: int, alpha_deg: float, polar: vt.TabulatedAirfoil,
          n_chord: int = N_CHORD, model: str = "panel3d") -> tuple[vt.SolverResult, float]:
    """Solve one wing and return the result and the estimated lift error of the trust rule [-].

    Parameters
    ----------
    ar : float
        Aspect ratio [-].
    strips : int
        Strips per semi-span [-].
    alpha_deg : float
        Angle of attack [deg].
    polar : TabulatedAirfoil
        Section polar of all strips.
    n_chord : int, optional
        Chordwise panels of each side of the wing in the 3D panel method [-].
    model : {"panel3d", "vlm", "llt"}, optional
        Solver of the coupling.

    Returns
    -------
    tuple of (SolverResult, float)
        The result and the lift coefficient minus its estimate with a longer table, divided by the
        latter: zero when no strip is outside its table, and NaN for a solve that did not converge.
    """
    wing = vt.LiftingSurface(name="Wing", semi_span=0.5 * ar, sections=[
        vt.WingSection(y_frac=eta, chord=1.0, shape="0012") for eta in (0.0, 1.0)])
    if model == "panel3d":
        settings = vt.SolverSettings(solver_type="panel3d", n_panels=strips, n_chord=n_chord, spacing="uniform",
                                     panel_backend="numba")
    else:
        settings = vt.SolverSettings(n_panels=strips, n_chord=N_CHORD_LATTICE if model == "vlm" else None, spacing="uniform")
    changes = []
    estimate = alpha_correction._held_lift_change

    def record(*args):
        found = estimate(*args)
        changes.append(found[0])
        return found

    device = gpu.get_device()
    try:
        gpu.set_device("cpu")
        with mock.patch.object(alpha_correction, "_held_lift_change", record), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = alpha_correction.solve_viscous(
                wing, vt.FlightCondition(V_inf=V_INF, alpha=math.radians(alpha_deg)), settings, polar, model=model)
    finally:
        gpu.set_device(device)
    if not result.details["outside_table_strips"].any():
        return result, 0.0
    # The solve has one half of the wing, with a reference area of ar in m^2 (chord 1 m).
    estimated = result.totals.CL + 2.0 * changes[0] / ar if changes else math.nan
    return result, result.totals.CL / estimated - 1.0


def measure(cases: tuple[tuple[float, int, float, float, float], ...] = CASES, model: str = "panel3d") -> list[dict]:
    """Return one row for each case of :data:`CASES`.

    Parameters
    ----------
    cases : tuple of tuple, optional
        Aspect ratio [-], strips per semi-span [-], angle of attack [deg], first and last angle of the short table [deg].
    model : {"panel3d", "vlm", "llt"}, optional
        Solver of the coupling.

    Returns
    -------
    list of dict
        The ``model`` and the case (``ar``, ``strips``, ``alpha_deg``, ``table_deg``), the largest
        correction of the strips outside the table (``turn_deg`` [deg]), the
        errors of CL and CDi against the complete table (``CL``, ``CDi`` [%]),
        the estimate of the lift error (``estimate`` [%]) and the results
        (``short``, ``complete``).
    """
    rows = []
    for ar, strips, alpha_deg, first, last in cases:
        complete, _ = solve(ar, strips, alpha_deg, section_polar(*COMPLETE_DEG), model=model)
        short, estimate = solve(ar, strips, alpha_deg, section_polar(first, last), model=model)
        held = short.details["outside_table_strips"]
        if not (short.converged and complete.converged and held.any()):
            raise RuntimeError(f"The case {(ar, strips, alpha_deg, first, last)} has no converged result with held strips.")
        rows.append({
            "model": model, "ar": ar, "strips": strips, "alpha_deg": alpha_deg, "table_deg": (first, last),
            "turn_deg": float(np.degrees(np.max(np.abs(short.details["delta"][held])))),
            "CL": 100.0 * (short.totals.CL / complete.totals.CL - 1.0),
            "CDi": 100.0 * (short.totals.CDi / complete.totals.CDi - 1.0),
            "estimate": 100.0 * estimate, "short": short, "complete": complete,
        })
    return rows


def summary_table(rows: list[dict]) -> str:
    """Return the cases of :func:`measure` as a Markdown table, in the order of the correction.

    Rows of more than one model have the name of the model in the first column.
    """
    models = [name for name in MODELS if any(row["model"] == name for row in rows)]
    named = len(models) > 1
    lines = [
        ("| Model " if named else "") + "| Aspect ratio | Strips per semi-span | Angle of attack [deg] | Table [deg] | "
        "Largest correction [deg] | Error of CL [%] | Estimate [%] | Error of CDi [%] |",
        ("| --- " if named else "") + "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in sorted(rows, key=lambda row: (models.index(row["model"]), row["turn_deg"])):
        first, last = row["table_deg"]
        lines.append((f"| {MODELS[row['model']]} " if named else "") +
                     f"| {row['ar']:g} | {row['strips']} | {row['alpha_deg']:g} | {first:g} to {last:g} | {row['turn_deg']:.1f} | "
                     f"{row['CL']:+.1f} | {row['estimate']:+.1f} | {row['CDi']:+.0f} |")
    return "\n".join(lines)


def main() -> int:
    """Print the tables."""
    for rows in (measure(), [row for model in ("vlm", "llt") for row in measure(LATTICE_CASES, model)]):
        print(summary_table(rows))
        print(f"\nLargest difference of the estimate from the error of CL: {max(abs(r['estimate'] - r['CL']) for r in rows):.2f} %\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
