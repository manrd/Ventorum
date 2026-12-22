"""Measure the Munk moment error of the default body surface mesh.

Run from the repository root::

    python validation/panel3d_body_mesh.py

The script builds the default 32 x 32 body mesh (32 axial base intervals by
32 circumferential panels) of spheroid bodies over a range of fineness and
solves the 3D panel method in steady flow. It compares the Munk moment with
the exact Lamb value from the ellipsoid inertia coefficients. The fineness
range and the errors are computed on each run; none are typed here.

Sources: M. M. Munk (1924), The Aerodynamic Forces on Airship Hulls, NACA
Report 184, and H. Lamb (1932), Hydrodynamics, 6th edition, article 114.
"""

from __future__ import annotations

import argparse
import math
import warnings

import numpy as np

import ventorum as vt
from ventorum.bodies import SlenderBody
from ventorum.core.datatypes import FlightCondition
from ventorum.panel3d.body_mesh import BODY_N_CIRC, BODY_N_RINGS, mesh_body
from ventorum.panel3d.mesh import check_mesh
from ventorum.panel3d.solver import PanelSolver
from ventorum.reference.analytic3d import ellipsoid_coefficients

#: Fineness values l/d [-] of the measured spheroids.
DEFAULT_FINENESS = (2.0, 4.0, 8.0, 16.0, 20.0, 30.0, 40.0)
#: Body length [m].
LENGTH_M = 8.0
#: Incidence [deg] of the measurement.
ALPHA_DEG = 4.0
#: Free-stream speed [m/s] and air density [kg/m^3].
V_INF_M_S = 30.0
RHO_KG_M3 = 1.225


def _munk_exact(body: SlenderBody, s_ref: float, c_ref: float, alpha: float) -> float:
    """Return the exact Munk moment coefficient [-] of a spheroid at *alpha* [rad]."""
    a = 0.5 * float(body.x[-1] - body.x[0])
    b = 0.5 * float(body.width[1])
    a0, b0, _ = ellipsoid_coefficients(a, b, b)
    k1, k2 = a0 / (2.0 - a0), b0 / (2.0 - b0)
    volume = 4.0 * math.pi * a * b * b / 3.0
    return (k2 - k1) * volume * math.sin(2.0 * alpha) / (s_ref * c_ref)


def measure_spheroids(
    fineness: tuple[float, ...] = DEFAULT_FINENESS,
    n_rings: int = BODY_N_RINGS,
    n_circ: int = BODY_N_CIRC,
) -> list[dict]:
    """Return the Munk moment error [-] of each spheroid at the given mesh counts."""
    alpha = math.radians(ALPHA_DEG)
    condition = FlightCondition(V_inf=V_INF_M_S, alpha=alpha, rho=RHO_KG_M3)
    rows = []
    for f in fineness:
        diameter = LENGTH_M / f
        body = SlenderBody(
            name=f"Spheroid{f:g}",
            x=[0.0, 0.5 * LENGTH_M, LENGTH_M],
            width=[0.0, diameter, 0.0],
            height=[0.0, diameter, 0.0],
            profile="spheroid",
        )
        s_ref = math.pi / 4.0 * diameter * diameter
        mesh = mesh_body(body, n_rings=n_rings, n_circ=n_circ, half=True)
        solver = PanelSolver(
            mesh, S_ref=s_ref, b_ref=diameter, c_ref=LENGTH_M,
            ref_point=np.array([0.5 * LENGTH_M, 0.0, 0.0]), backend="numba",
        )
        result = solver.solve(condition)
        exact = _munk_exact(body, s_ref, LENGTH_M, alpha)
        volume_info = check_mesh(mesh)
        rows.append({
            "fineness": float(f),
            "panels": 2 * int(mesh.panels.shape[0]),
            "cm": float(result.Cm),
            "exact": float(exact),
            "error": float(result.Cm) / exact - 1.0,
            "volume_error": 2.0 * float(volume_info["volume"]) / body.volume() - 1.0,
        })
    return rows


def _solve_body(body: SlenderBody, n: int) -> tuple[float, int]:
    """Return the pitching moment coefficient [-] and full panel count of one body mesh."""
    length = float(body.x[-1] - body.x[0])
    diameter = float(np.max(body.width))
    s_ref = math.pi / 4.0 * diameter * diameter
    mesh = mesh_body(body, n_rings=n, n_circ=n, half=True)
    solver = PanelSolver(
        mesh, S_ref=s_ref, b_ref=diameter, c_ref=length,
        ref_point=np.array([body.x[0] + 0.5 * length, 0.0, 0.0]), backend="numba",
    )
    result = solver.solve(FlightCondition(
        V_inf=V_INF_M_S, alpha=math.radians(ALPHA_DEG), rho=RHO_KG_M3,
    ))
    return float(result.Cm), 2 * int(mesh.panels.shape[0])


def richardson(hs: tuple[float, ...], qs: tuple[float, ...]) -> tuple[float, float]:
    """Return the Richardson value and observed order for three mesh spacings *hs* and values *qs*."""
    (h1, h2, h3), (q1, q2, q3) = hs, qs
    ratio = (q1 - q2) / (q2 - q3)

    def residual(p: float) -> float:
        return (h1**p - h2**p) / (h2**p - h3**p) - ratio

    lo, hi = 0.2, 6.0
    if residual(lo) * residual(hi) > 0.0:
        return float("nan"), float("nan")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if residual(lo) * residual(mid) <= 0.0:
            hi = mid
        else:
            lo = mid
    p = 0.5 * (lo + hi)
    coefficient = (q1 - q3) / (h1**p - h3**p)
    return q3 - coefficient * h3**p, p


def measure_refused_cases() -> list[dict]:
    """Return the Munk moment errors of the default-refused bodies against Richardson."""
    cases = {
        "double_cone": SlenderBody(
            name="DC", x=[0.0, 3.0, 6.0], width=[0.0, 1.0, 0.0], height=[0.0, 1.0, 0.0],
        ),
        "lattice_hull": SlenderBody(
            name="Hull", x=[-2.5, 0.0, 3.0, 5.8], width=[0.0, 0.8, 0.8, 0.0],
            height=[0.0, 0.8, 0.8, 0.0],
        ),
    }
    counts = (24, 28, 32, 40, 56)
    rows = []
    for name, body in cases.items():
        values = {}
        panels = {}
        for n in counts:
            values[n], panels[n] = _solve_body(body, n)
        reference, order = richardson((1.0 / 32, 1.0 / 40, 1.0 / 56),
                                      (values[32], values[40], values[56]))
        for n in (24, 28):
            rows.append({
                "case": name,
                "counts": n,
                "panels": panels[n],
                "cm": values[n],
                "reference": reference,
                "order": order,
                "error": values[n] / reference - 1.0,
            })
    return rows


def main(argv: list[str] | None = None) -> int:
    """Run the measurement and print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fineness", type=float, nargs="+", default=list(DEFAULT_FINENESS),
                        help="Spheroid fineness l/d values (default 2 4 8 16 20 30 40).")
    parser.add_argument("--rings", type=int, default=BODY_N_RINGS,
                        help=f"Axial base intervals (default {BODY_N_RINGS}).")
    parser.add_argument("--circ", type=int, default=BODY_N_CIRC,
                        help=f"Circumferential panels (default {BODY_N_CIRC}).")
    parser.add_argument("--refused-cases", action="store_true",
                        help="Measure the default-refused bodies against Richardson (slow).")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    print("ventorum:", vt.__file__)
    if args.refused_cases:
        rows = measure_refused_cases()
        print("Default-refused bodies against Richardson (32, 40, 56):")
        print()
        print("| body | counts | panels | Cm [-] | Richardson Cm [-] | order | error [%] |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in rows:
            print(f"| {row['case']} | {row['counts']} | {row['panels']} | {row['cm']:.7f} | "
                  f"{row['reference']:.7f} | {row['order']:.2f} | {100.0 * row['error']:+.2f} |")
        return 0
    rows = measure_spheroids(tuple(args.fineness), int(args.rings), int(args.circ))
    print(f"Body mesh counts: {args.rings} rings x {args.circ} circumferential panels.")
    print()
    print("| fineness | panels | Cm [-] | exact Cm [-] | Munk error [%] | volume error [%] |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(f"| {row['fineness']:g} | {row['panels']} | {row['cm']:.6f} | "
              f"{row['exact']:.6f} | {100.0 * row['error']:+.2f} | "
              f"{100.0 * row['volume_error']:+.2f} |")
    errors = [row["error"] for row in rows]
    print()
    print(f"Fineness range: {min(row['fineness'] for row in rows):g} to "
          f"{max(row['fineness'] for row in rows):g}.")
    print(f"Munk moment error range: {100.0 * min(errors):+.2f} % to {100.0 * max(errors):+.2f} %.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
