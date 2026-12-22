"""Measure the mesh-pair spread against the wing-body gap of a 3D panel model.

Run from the repository root::

    python validation/panel3d_body_gap.py

The script solves a rectangular wing above a spheroid body on two mesh levels
and prints the total lift coefficient change between the levels against the
smallest wing-body gap in local panel sizes. The threshold of the small
wing-body gap trust note is set from this measurement (see
``ventorum.core.trust``). It also prints the change of the pitching moment
coefficient of the body component between the levels and checks the range
that the note states for the smallest measured gaps. The numbers are
computed on each run; none are typed here.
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
#: Spread limit [-] of the threshold criterion: the small-gap note threshold
#: is the smallest gap ratio of the coarser mesh level at which the measured
#: total CL spread between the two levels is at most this value, rounded up
#: to a whole local panel size. The default spread limit is 0.5 %.
CRITERION_SPREAD = 0.005
#: Number of the smallest measured gaps [-] whose body component Cm change
#: between the two mesh levels gives the range in the small-gap note.
SMALLEST_GAPS = 2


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
                body = next(load for load in result.details["component_loads"] if load.kind == "body")
                row["results"][n] = {"ratio": ratio, "CL": float(result.totals.CL), "body_Cm": float(body.Cm)}
        rows.append(row)
    return rows


def derive_body_cm_range(rows: list[dict], levels: tuple[int, ...],
                         count: int = SMALLEST_GAPS) -> tuple[int, int] | None:
    """Return the body Cm change range [%] of the smallest measured gaps.

    The change is that of the pitching moment coefficient of the body
    component from the first to the last mesh level. The range is the floor
    of the smallest and the ceiling of the largest magnitude over the
    *count* smallest gaps with both levels solved. Returns None when no row
    has both levels.
    """
    a, b = levels[0], levels[-1]
    solved = [row for row in rows
              if "error" not in row["results"][a] and "error" not in row["results"][b]]
    smallest = sorted(solved, key=lambda row: row["gap"])[:count]
    if not smallest:
        return None
    changes = [100.0 * abs(row["results"][b]["body_Cm"] / row["results"][a]["body_Cm"] - 1.0)
               for row in smallest]
    return int(math.floor(min(changes))), int(math.ceil(max(changes)))


def derive_threshold(rows: list[dict], levels: tuple[int, ...],
                     spread_limit: float = CRITERION_SPREAD) -> float | None:
    """Return the small-gap threshold [-] from the measurement rows.

    The criterion uses the gap ratio of the coarser mesh level (the first
    level): the threshold is the smallest ratio at which the measured total
    CL spread between the two levels is at most *spread_limit*, rounded up
    to a whole local panel size. Returns None when no accepted row meets
    the criterion.
    """
    a, b = levels[0], levels[-1]
    candidates = []
    for row in rows:
        ra, rb = row["results"][a], row["results"][b]
        if "error" in ra or "error" in rb:
            continue
        change = abs(rb["CL"] / ra["CL"] - 1.0)
        if change <= spread_limit:
            candidates.append(float(ra["ratio"]))
    if not candidates:
        return None
    return float(math.ceil(min(candidates) - 1e-12))


def print_table(rows: list[dict], levels: tuple[int, ...]) -> None:
    """Print the measurement as a Markdown table and the threshold summary."""
    a, b = levels[0], levels[-1]
    print("ventorum:", vt.__file__)
    print(f"Mesh levels: n_panels = n_chord = {a} and {b}.")
    print()
    header = ["gap [m]", f"gap ratio {a}", f"gap ratio {b}", f"CL {a}", f"CL {b}",
              "change [%]", "band", "body Cm change [%]"]
    print("| " + " | ".join(header) + " |")
    print("| " + " | ".join(["---:"] * len(header)) + " |")
    spreads = []
    for row in rows:
        ra, rb = row["results"][a], row["results"][b]
        if "error" in ra or "error" in rb:
            print(f"| {row['gap']:.3f} | refused | refused | - | - | - | - | - |")
            continue
        change = (rb["CL"] / ra["CL"] - 1.0) * 100.0
        spreads.append(abs(change) / 100.0)
        band = trust_module.error_band(abs(change) / 100.0)
        body_change = (rb["body_Cm"] / ra["body_Cm"] - 1.0) * 100.0
        print(f"| {row['gap']:.3f} | {ra['ratio']:.3f} | {rb['ratio']:.3f} | "
              f"{ra['CL']:.6f} | {rb['CL']:.6f} | {change:+.2f} | {band} | {body_change:+.2f} |")
    threshold = float(trust_module._PANEL3D_BODY_GAP_RATIO)
    worst = max(spreads) if spreads else float("nan")
    worst_band = trust_module.error_band(worst) if spreads else "none"
    derived = derive_threshold(rows, levels)
    print()
    print(f"Small-gap note threshold: {threshold:g} local panel size(s) "
          "(ventorum.core.trust._PANEL3D_BODY_GAP_RATIO).")
    print(f"Criterion: smallest gap ratio of the {a} mesh with a total CL spread at most "
          f"{100.0 * CRITERION_SPREAD:.1f} %, rounded up to a whole local panel size: "
          + ("not available (no row meets the criterion)." if derived is None else f"{derived:g}."))
    print(f"Largest measured CL spread: {100.0 * worst:.2f} % (band {worst_band}).")
    lower = worst_band == "LOW"
    print("Rating lowering one band below the threshold: " + ("yes" if lower else "no")
          + " (it applies only when the measured spread is in the LOW band).")
    cm_range = derive_body_cm_range(rows, levels)
    print(f"Body Cm change at the {SMALLEST_GAPS} smallest measured gaps: "
          + ("not available." if cm_range is None else f"{cm_range[0]} to {cm_range[1]} %."))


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
    status = 0
    cm_range = derive_body_cm_range(rows, levels)
    stated = tuple(trust_module._PANEL3D_BODY_GAP_CM_PERCENT)
    if cm_range is None:
        print("Body Cm range check: no row has both levels; not checked.")
    elif cm_range == stated:
        print(f"Body Cm range check: the note range {stated} matches the derived value.")
    else:
        print(f"Body Cm range check: the note range {stated} differs from the derived value {cm_range}.")
        status = 1
    threshold = float(trust_module._PANEL3D_BODY_GAP_RATIO)
    derived = derive_threshold(rows, levels)
    if derived is None:
        print("Threshold check: no row meets the spread criterion; not checked.")
        return status
    if math.isclose(threshold, derived, rel_tol=0.0, abs_tol=1e-12):
        print("Threshold check: the trust threshold matches the derived value.")
        return status
    print(f"Threshold check: the trust threshold {threshold:g} differs from the derived value "
          f"{derived:g}.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
