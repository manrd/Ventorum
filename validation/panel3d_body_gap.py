"""Measure the mesh-pair spread against the wing-body gap of a 3D panel model.

Run from the repository root::

    python validation/panel3d_body_gap.py

The script solves a rectangular wing above a spheroid body on two mesh levels
and prints the total lift coefficient change between the levels against the
smallest wing-body gap in local panel sizes. The threshold of the small
wing-body gap trust note is set from this measurement (see
``ventorum.core.trust``). The numbers are computed on each run; none are
typed here.
"""

from __future__ import annotations

import argparse
import math
import warnings

import numpy as np

import ventorum as vt
from ventorum.bodies import SlenderBody
from ventorum.core import trust as trust_module
from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    LiftingSurface,
    SolverSettings,
    WingSection,
)

#: Nominal vertical gaps [m] between the wing skin and the body top.
DEFAULT_GAPS_M = (0.02, 0.03, 0.06, 0.12, 0.25, 0.50, 1.00)
#: Default mesh levels (spanwise and chordwise panels per semi-span).
DEFAULT_LEVELS = (8, 16)


def _body() -> SlenderBody:
    """Return the spheroid body of the measurement [m]."""
    return SlenderBody(
        name="Fuselage",
        x=[0.0, 3.0, 6.0],
        width=[0.0, 1.0, 0.0],
        height=[0.0, 1.0, 0.0],
        profile="spheroid",
    )


def _wing(z: float) -> LiftingSurface:
    """Return the rectangular NACA 0012 wing at chord plane height z [m]."""
    return LiftingSurface(
        name="Wing",
        semi_span=2.0,
        sections=[
            WingSection(y_frac=0.0, chord=1.0, shape="0012"),
            WingSection(y_frac=1.0, chord=1.0, shape="0012"),
        ],
        is_symmetric=True,
        position=np.array([2.5, 0.0, z]),
    )


def _solve(gap: float, n: int, condition: FlightCondition):
    """Solve the wing-body case at mesh level n and return the result or None if refused."""
    z = 0.5 + 0.06 + gap
    aircraft = Aircraft(name="GapCase", surfaces=[_wing(z)], bodies=[_body()])
    settings = SolverSettings(solver_type="panel3d", n_panels=n, n_chord=n)
    try:
        return vt.analyze(aircraft, condition=condition, settings=settings)
    except Exception as exc:  # noqa: BLE001 - a refused gap is a measurement row
        return {"error": f"{type(exc).__name__}: {exc}"}


def measure(levels: tuple[int, ...], gaps: tuple[float, ...]) -> list[dict]:
    """Return one measurement row per nominal gap [m] and mesh level."""
    condition = FlightCondition(V_inf=30.0, alpha=math.radians(4.0), rho=1.225)
    rows = []
    for gap in gaps:
        row = {"gap": float(gap), "results": {}}
        for n in levels:
            result = _solve(gap, n, condition)
            if isinstance(result, dict):
                row["results"][n] = {"error": result["error"]}
            else:
                ratio = float(result.details["mesh_stats"]["wing_body_gap_ratio"])
                row["results"][n] = {"ratio": ratio, "CL": float(result.totals.CL)}
        rows.append(row)
    return rows


def print_table(rows: list[dict], levels: tuple[int, ...]) -> None:
    """Print the measurement as a Markdown table and the threshold summary."""
    a, b = levels[0], levels[-1]
    print("ventorum:", vt.__file__)
    print(f"Mesh levels: n_panels = n_chord = {a} and {b}.")
    print()
    header = ["gap [m]", f"gap ratio {a}", f"gap ratio {b}", f"CL {a}", f"CL {b}",
              "change [%]", "band"]
    print("| " + " | ".join(header) + " |")
    print("| " + " | ".join(["---:"] * len(header)) + " |")
    spreads = []
    for row in rows:
        ra, rb = row["results"][a], row["results"][b]
        if "error" in ra or "error" in rb:
            print(f"| {row['gap']:.3f} | refused | refused | - | - | - | - |")
            continue
        change = (rb["CL"] / ra["CL"] - 1.0) * 100.0
        spreads.append(abs(change) / 100.0)
        band = trust_module.error_band(abs(change) / 100.0)
        print(f"| {row['gap']:.3f} | {ra['ratio']:.3f} | {rb['ratio']:.3f} | "
              f"{ra['CL']:.6f} | {rb['CL']:.6f} | {change:+.2f} | {band} |")
    threshold = float(trust_module._PANEL3D_BODY_GAP_RATIO)
    worst = max(spreads) if spreads else float("nan")
    worst_band = trust_module.error_band(worst) if spreads else "none"
    print()
    print(f"Small-gap note threshold: {threshold:g} local panel size(s) "
          "(ventorum.core.trust._PANEL3D_BODY_GAP_RATIO).")
    print(f"Largest measured CL spread: {100.0 * worst:.2f} % (band {worst_band}).")
    lower = worst_band == "LOW"
    print("Rating lowering one band below the threshold: " + ("yes" if lower else "no")
          + " (it applies only when the measured spread is in the LOW band).")


def main(argv: list[str] | None = None) -> int:
    """Run the measurement and print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=int, nargs="+", default=list(DEFAULT_LEVELS),
                        help="Mesh levels n_panels = n_chord (default 8 16).")
    parser.add_argument("--gaps", type=float, nargs="+", default=list(DEFAULT_GAPS_M),
                        help="Nominal vertical gaps [m] (default 0.02 0.03 0.06 0.12 0.25 0.5 1.0).")
    args = parser.parse_args(argv)
    levels = tuple(int(n) for n in args.levels)
    if len(levels) < 2:
        raise SystemExit("Give at least two mesh levels.")
    warnings.simplefilter("ignore")
    rows = measure(levels, tuple(float(g) for g in args.gaps))
    print_table(rows, levels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
