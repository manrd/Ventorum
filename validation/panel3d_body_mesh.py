"""Measure the Munk moment error of the default body surface mesh.

Run from the repository root::

    python validation/panel3d_body_mesh.py

The script builds the default 32 x 32 body mesh (32 axial base intervals by
32 circumferential panels) of spheroid bodies over a range of fineness and
solves the 3D panel method in steady flow. It compares the Munk moment with
the exact Lamb value from the ellipsoid inertia coefficients. The fineness
range and the errors are computed on each run; none are typed here.

Options:

* ``--volume-table`` measures the enclosed-volume error of body meshes
  against their Munk moment error (spheroids against Lamb, linear bodies
  against a Richardson value), derives the volume factor of each body
  profile and checks it against the body mesh trust rule
  (``ventorum.core.trust._PANEL3D_BODY_VOLUME_FACTOR``).
* ``--ground`` measures the lift (ground suction) error of the default body
  mesh of a spheroid alone in ground effect against a Richardson value and
  checks the range in the body ground trust note.
* ``--force-table`` measures the pressure force of pointed bodies alone on
  q times their largest section area (spheroids, and linear bodies with
  corners at three section sizes, at the volume table counts), derives the
  levels of the body pressure force check and checks them against the trust
  rule (``ventorum.core.trust._PANEL3D_BODY_FORCE_LEVELS``).
* ``--refused-cases`` measures the bodies that the default mesh refuses
  against a Richardson value.

The three check options return 1 when a trust constant differs from the
value that the measurement gives.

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
from ventorum.core.datatypes import Aircraft, FlightCondition, SolverSettings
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


#: Body mesh counts (n_rings, n_circ) [-] of the volume table. The smallest
#: counts are the refusal limits of the 3D panel solver (4 rings and 16
#: circumferential panels); the largest are above the default 32 x 32.
VOLUME_TABLE_COUNTS = (
    (4, 16), (8, 16), (16, 16), (32, 16), (4, 24), (8, 24), (16, 24), (24, 24),
    (4, 32), (8, 32), (16, 32), (32, 32), (40, 40),
)
#: Counts n x n [-] of the Richardson value of a body without an exact Munk moment.
RICHARDSON_COUNTS = (40, 56, 80)
#: Percentile [%] of the ratio of the Munk moment error to the volume error
#: that sets the volume factor of a profile. The calibrated error model of the
#: trust score uses the same percentile for its factors k (see
#: ventorum.core.trust and docs/theory/trust_score.md).
VOLUME_FACTOR_PERCENTILE = 90.0
#: Step [-] to which the volume factor is rounded up.
VOLUME_FACTOR_STEP = 0.05


def _volume_table_bodies() -> dict[str, SlenderBody]:
    """Return the closed bodies of the volume table: three spheroids and three linear bodies [m].

    The spheroids have the exact Lamb Munk moment. The linear bodies (a
    double cone, a cone-cylinder-cone hull and a pointed body with elliptic
    sections) have the Richardson value of three fine meshes. All ends are
    pointed: a body with a blunt end has its own trust rule.
    """
    def spheroid(length: float, diameter: float) -> SlenderBody:
        return SlenderBody(
            name=f"Spheroid{length / diameter:g}", x=[0.0, 0.5 * length, length],
            width=[0.0, diameter, 0.0], height=[0.0, diameter, 0.0], profile="spheroid",
        )

    return {
        "spheroid_3": spheroid(6.0, 2.0),
        "spheroid_6": spheroid(6.0, 1.0),
        "spheroid_12": spheroid(6.0, 0.5),
        "double_cone": SlenderBody(
            name="DC", x=[0.0, 3.0, 6.0], width=[0.0, 1.0, 0.0], height=[0.0, 1.0, 0.0],
        ),
        "cone_cylinder_hull": SlenderBody(
            name="Hull", x=[-2.5, 0.0, 3.0, 5.8], width=[0.0, 0.8, 0.8, 0.0],
            height=[0.0, 0.8, 0.8, 0.0],
        ),
        "elliptic_pointed": SlenderBody(
            name="Elliptic", x=[0.0, 2.0, 5.0], width=[0.0, 1.0, 0.0], height=[0.0, 0.6, 0.0],
        ),
    }


def _solve_counts(body: SlenderBody, n_rings: int, n_circ: int) -> tuple[float, int, float]:
    """Return the pitching moment coefficient [-], the full panel count [-] and the volume error [-].

    The half body mesh is solved with the direct panel solver (no body panel
    cap). The reference area is the largest section area, the reference
    chord the body length, and the moment centre the middle of the body axis.
    The volume error is the enclosed volume of the mesh over the exact body
    volume, minus one.
    """
    length = float(body.x[-1] - body.x[0])
    width = float(np.max(body.width))
    height = float(np.max(body.height))
    s_ref = math.pi / 4.0 * width * height
    mesh = mesh_body(body, n_rings=n_rings, n_circ=n_circ, half=True)
    solver = PanelSolver(
        mesh, S_ref=s_ref, b_ref=width, c_ref=length,
        ref_point=np.array([body.x[0] + 0.5 * length, 0.0, 0.0]), backend="numba",
    )
    result = solver.solve(FlightCondition(
        V_inf=V_INF_M_S, alpha=math.radians(ALPHA_DEG), rho=RHO_KG_M3,
    ))
    volume_error = 2.0 * float(check_mesh(mesh)["volume"]) / body.volume() - 1.0
    return float(result.Cm), 2 * int(mesh.panels.shape[0]), volume_error


def measure_volume_table(counts: tuple[tuple[int, int], ...] = VOLUME_TABLE_COUNTS) -> list[dict]:
    """Return the Munk moment error and the enclosed-volume error of each body and mesh count.

    Each row has the body name, its profile, the counts, the full panel
    count, the volume error [-], the Munk moment error [-] against the exact
    Lamb value (spheroids) or the Richardson value of the counts
    :data:`RICHARDSON_COUNTS` (linear bodies), and the ratio of the two
    errors [-].
    """
    alpha = math.radians(ALPHA_DEG)
    rows = []
    for name, body in _volume_table_bodies().items():
        length = float(body.x[-1] - body.x[0])
        diameter = float(np.max(body.width))
        if body.profile == "spheroid":
            reference = _munk_exact(body, math.pi / 4.0 * diameter * diameter, length, alpha)
            source = "Lamb"
        else:
            values = [_solve_counts(body, n, n)[0] for n in RICHARDSON_COUNTS]
            hs = tuple(1.0 / n for n in RICHARDSON_COUNTS)
            reference, order = richardson(hs, tuple(values))
            source = f"Richardson {'/'.join(str(n) for n in RICHARDSON_COUNTS)} (order {order:.2f})"
        for n_rings, n_circ in counts:
            cm, panels, volume_error = _solve_counts(body, n_rings, n_circ)
            error = cm / reference - 1.0
            rows.append({
                "body": name,
                "profile": body.profile,
                "n_rings": int(n_rings),
                "n_circ": int(n_circ),
                "panels": panels,
                "volume_error": volume_error,
                "error": error,
                "ratio": abs(error) / abs(volume_error) if volume_error else math.inf,
                "reference": source,
            })
    return rows


def derive_volume_factors(rows: list[dict], percentile: float = VOLUME_FACTOR_PERCENTILE,
                          step: float = VOLUME_FACTOR_STEP) -> dict[str, float]:
    """Return the volume factor [-] of each body profile from the measured rows.

    The factor of a profile is the *percentile* of the ratio of the Munk
    moment error to the enclosed-volume error over the rows of that profile,
    rounded up to a multiple of *step*. The predicted Munk moment error of a
    body mesh is the factor times the absolute volume error.
    """
    factors = {}
    for profile in sorted({row["profile"] for row in rows}):
        ratios = [row["ratio"] for row in rows if row["profile"] == profile]
        value = float(np.percentile(ratios, percentile))
        factors[profile] = round(math.ceil(value / step - 1e-9) * step, 10)
    return factors


#: Gap of the lowest body point over the largest body diameter [-] of the
#: ground measurement.
GROUND_GAPS_OVER_D = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
#: Incidences [deg] of the ground measurement.
GROUND_ALPHAS_DEG = (0.0, 4.0)
#: Body mesh counts n x n [-] of the Richardson value of the ground force.
GROUND_RICHARDSON_COUNTS = (20, 28, 40)


def measure_ground_bias(gaps: tuple[float, ...] = GROUND_GAPS_OVER_D,
                        alphas: tuple[float, ...] = GROUND_ALPHAS_DEG) -> list[dict]:
    """Return the lift error [-] of the default body mesh of a spheroid alone in ground effect.

    The spheroid has length 6 m and diameter 1 m. The 3D panel solver
    solves it with the body mesh counts :data:`GROUND_RICHARDSON_COUNTS` and
    the default 32 x 32 counts. The lift of a closed body alone in ground
    effect is the ground suction force. The error of the default mesh is
    against the Richardson value of the three other meshes.
    """
    body = SlenderBody(
        name="Spheroid", x=[0.0, 3.0, 6.0], width=[0.0, 1.0, 0.0], height=[0.0, 1.0, 0.0],
        profile="spheroid",
    )
    aircraft = Aircraft(
        name="GroundBody", surfaces=[], bodies=[body], S_ref=math.pi / 4.0, b_ref=1.0, c_ref=6.0,
        ref_point=np.array([3.0, 0.0, 0.0]),
    )
    rows = []
    for alpha_deg in alphas:
        alpha = math.radians(alpha_deg)
        # Lowest point of the pitched spheroid below its centre [m].
        lowest = math.hypot(3.0 * math.sin(alpha), 0.5 * math.cos(alpha))
        for gap in gaps:
            condition = FlightCondition(V_inf=V_INF_M_S, alpha=alpha, rho=RHO_KG_M3, h=lowest + gap)
            lift = {}
            for n in (*GROUND_RICHARDSON_COUNTS, BODY_N_RINGS):
                settings = SolverSettings(solver_type="panel3d", panel_body_n_rings=n, panel_body_n_circ=n)
                lift[n] = float(vt.analyze(aircraft, condition=condition, settings=settings).totals.CL)
            hs = tuple(1.0 / n for n in GROUND_RICHARDSON_COUNTS)
            reference, order = richardson(hs, tuple(lift[n] for n in GROUND_RICHARDSON_COUNTS))
            rows.append({
                "alpha_deg": float(alpha_deg),
                "gap_over_d": float(gap),
                "CL_default": lift[BODY_N_RINGS],
                "CL_reference": reference,
                "order": order,
                "error": lift[BODY_N_RINGS] / reference - 1.0,
            })
    return rows


def derive_ground_range(rows: list[dict]) -> tuple[int, int]:
    """Return the stated range [%] of the ground force error: floor of the smallest, ceil of the largest."""
    magnitudes = [100.0 * abs(row["error"]) for row in rows]
    return int(math.floor(min(magnitudes))), int(math.ceil(max(magnitudes)))


#: Body mesh counts (n_rings, n_circ) [-] of the pressure force table: the
#: volume table counts and the n x n counts 20 and 28, so that the counts
#: 16 to 28 of a cone-cylinder-cone hull are all in the table.
FORCE_TABLE_COUNTS = VOLUME_TABLE_COUNTS + ((20, 20), (28, 28))
#: Incidences [deg] of the pressure force table.
FORCE_TABLE_ALPHAS_DEG = (0.0, 4.0, 8.0)
#: Section scale factors [-] of the linear bodies of the pressure force
#: table: each linear body of the volume table also has half and twice its
#: section size (twice and half its fineness).
FORCE_TABLE_SECTION_SCALES = (0.5, 1.0, 2.0)
#: Step [-] to which the warning level of the pressure force check is rounded up.
FORCE_LEVEL_STEP = 0.01


def _force_table_bodies() -> dict[str, SlenderBody]:
    """Return the pointed closed bodies of the pressure force table [m].

    The three spheroids of the volume table, and each linear body of the
    volume table (a double cone, a cone-cylinder-cone hull and a pointed
    body with elliptic sections) with the section scales
    :data:`FORCE_TABLE_SECTION_SCALES`. A linear body has slope
    discontinuities (corners) at its inner stations. All ends are pointed:
    a body with a blunt end has its own trust rule.
    """
    bodies = {}
    for name, body in _volume_table_bodies().items():
        if body.profile == "spheroid":
            bodies[name] = body
            continue
        for scale in FORCE_TABLE_SECTION_SCALES:
            bodies[f"{name}_x{scale:g}"] = SlenderBody(
                name=f"{body.name}{scale:g}", x=body.x, width=scale * body.width,
                height=scale * body.height, profile=body.profile,
            )
    return bodies


def measure_force_table(counts: tuple[tuple[int, int], ...] = FORCE_TABLE_COUNTS,
                        alphas: tuple[float, ...] = FORCE_TABLE_ALPHAS_DEG) -> list[dict]:
    """Return the pressure force of pointed bodies alone on q times their largest section area.

    A closed body without a wake has no pressure force in steady potential
    flow (d'Alembert). The half body mesh of each body of
    :func:`_force_table_bodies` is solved with the direct panel solver (no
    body panel cap) at each count and incidence. The reference area is the
    largest section area, so the force coefficient is the difference of the
    near-field pressure drag and the far-field Trefftz induced drag (zero
    without a wake). Each row has the body name, its profile and fineness
    [-], the counts, the incidence [deg], the full panel count and the force
    coefficient [-].
    """
    rows = []
    for name, body in _force_table_bodies().items():
        length = float(body.x[-1] - body.x[0])
        width = float(np.max(body.width))
        area = math.pi / 4.0 * width * float(np.max(body.height))
        for n_rings, n_circ in counts:
            mesh = mesh_body(body, n_rings=n_rings, n_circ=n_circ, half=True)
            solver = PanelSolver(
                mesh, S_ref=area, b_ref=width, c_ref=length,
                ref_point=np.array([body.x[0] + 0.5 * length, 0.0, 0.0]), backend="numba",
            )
            for alpha_deg in alphas:
                result = solver.solve(FlightCondition(
                    V_inf=V_INF_M_S, alpha=math.radians(alpha_deg), rho=RHO_KG_M3,
                ))
                rows.append({
                    "body": name,
                    "profile": body.profile,
                    "fineness": float(body.fineness()),
                    "n_rings": int(n_rings),
                    "n_circ": int(n_circ),
                    "alpha_deg": float(alpha_deg),
                    "panels": 2 * int(mesh.panels.shape[0]),
                    "force": float(result.CD_pressure) - float(result.CDi_trefftz),
                })
    return rows


def derive_force_levels(rows: list[dict], step: float = FORCE_LEVEL_STEP) -> tuple[float, float]:
    """Return the warning and strong levels [-] of the pressure force check of a body alone.

    The warning level is the largest measured force coefficient of the
    pointed bodies (the corner force of the linear bodies), rounded up to a
    multiple of *step*: the measured bodies get no penalty from the check at
    the measured counts. Another count or a steeper cone can give a larger
    corner force. The strong level is the warning level times the ratio of the strong and the
    warning levels of the near-field and far-field drag rule of a lifting
    surface (``PANEL3D_DRAG_STRONG_REL / PANEL3D_DRAG_WARN_REL``).
    """
    from ventorum.core import trust

    largest = max(abs(row["force"]) for row in rows)
    warning = round(math.ceil(largest / step - 1e-9) * step, 10)
    ratio = trust.PANEL3D_DRAG_STRONG_REL / trust.PANEL3D_DRAG_WARN_REL
    return warning, round(ratio * warning, 10)


def _check(label: str, stated, derived) -> bool:
    """Print the comparison of a trust constant with its derived value; return True when they agree."""
    if stated == derived:
        print(f"{label} check: the trust constant {stated} matches the derived value.")
        return True
    print(f"{label} check: the trust constant {stated} differs from the derived value {derived}.")
    return False


def _run_volume_table() -> int:
    """Measure and print the volume table, and check the volume factors of the trust rule."""
    from ventorum.core import trust

    rows = measure_volume_table()
    print("Enclosed-volume error against Munk moment error, half body meshes at alpha "
          f"{ALPHA_DEG:g} deg:")
    print()
    print("| body | profile | counts | panels | volume error [%] | Munk error [%] | ratio | reference |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for row in rows:
        print(f"| {row['body']} | {row['profile']} | {row['n_rings']} x {row['n_circ']} | "
              f"{row['panels']} | {100.0 * row['volume_error']:+.3f} | {100.0 * row['error']:+.3f} | "
              f"{row['ratio']:.3f} | {row['reference']} |")
    print()
    for profile in sorted({row["profile"] for row in rows}):
        ratios = [row["ratio"] for row in rows if row["profile"] == profile]
        print(f"Profile {profile}: {len(ratios)} rows, ratio {min(ratios):.3f} to {max(ratios):.3f}, "
              f"{VOLUME_FACTOR_PERCENTILE:g}th percentile {np.percentile(ratios, VOLUME_FACTOR_PERCENTILE):.3f}.")
    derived = derive_volume_factors(rows)
    print(f"Volume factors ({VOLUME_FACTOR_PERCENTILE:g}th percentile, rounded up to "
          f"{VOLUME_FACTOR_STEP:g}): {derived}.")
    stated = dict(trust._PANEL3D_BODY_VOLUME_FACTOR)
    return 0 if _check("Volume factor", stated, derived) else 1


def _run_ground() -> int:
    """Measure and print the ground force error of the default body mesh, and check the trust note range."""
    from ventorum.core import trust

    rows = measure_ground_bias()
    print("Spheroid L 6 m, D 1 m alone in ground effect: lift (ground suction) of the default "
          f"{BODY_N_RINGS} x {BODY_N_CIRC} body mesh against the Richardson value of "
          f"{'/'.join(str(n) for n in GROUND_RICHARDSON_COUNTS)}:")
    print()
    print("| alpha [deg] | gap/D | CL default [-] | CL Richardson [-] | order | error [%] |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(f"| {row['alpha_deg']:g} | {row['gap_over_d']:g} | {row['CL_default']:+.6f} | "
              f"{row['CL_reference']:+.6f} | {row['order']:.2f} | {100.0 * row['error']:+.2f} |")
    derived = derive_ground_range(rows)
    print()
    print(f"Ground force error of the default mesh: {derived[0]} to {derived[1]} % low "
          "(floor of the smallest and ceiling of the largest magnitude).")
    stated = tuple(trust._PANEL3D_BODY_GROUND_BIAS_PERCENT)
    return 0 if _check("Ground note range", stated, derived) else 1


def _run_force_table() -> int:
    """Measure and print the pressure force of pointed bodies alone, and check the force levels."""
    from ventorum.core import trust

    rows = measure_force_table()
    print("Pressure force of pointed bodies alone on q times the largest section area, half body "
          f"meshes, alpha {', '.join(f'{a:g}' for a in FORCE_TABLE_ALPHAS_DEG)} deg (largest magnitude "
          "over the incidences):")
    print()
    print("| body | profile | fineness | counts | panels | force coefficient [-] |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["body"], row["n_rings"], row["n_circ"]), []).append(row)
    for (body, n_rings, n_circ), group in groups.items():
        worst = max(group, key=lambda row: abs(row["force"]))
        print(f"| {body} | {worst['profile']} | {worst['fineness']:.2f} | {n_rings} x {n_circ} | "
              f"{worst['panels']} | {worst['force']:+.5f} |")
    print()
    for body in dict.fromkeys(row["body"] for row in rows):
        forces = [abs(row["force"]) for row in rows if row["body"] == body]
        print(f"Body {body}: largest force coefficient {max(forces):.5f}.")
    derived = derive_force_levels(rows)
    print(f"Force levels (warning: largest measured value rounded up to {FORCE_LEVEL_STEP:g}; strong: "
          f"{trust.PANEL3D_DRAG_STRONG_REL / trust.PANEL3D_DRAG_WARN_REL:g} times the warning level): "
          f"{derived}.")
    stated = tuple(trust._PANEL3D_BODY_FORCE_LEVELS)
    return 0 if _check("Force levels", stated, derived) else 1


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
    parser.add_argument("--volume-table", action="store_true",
                        help="Measure the volume error against the Munk error and check the volume "
                             "factors of the body mesh trust rule (slow).")
    parser.add_argument("--ground", action="store_true",
                        help="Measure the ground force error of the default body mesh and check the "
                             "range of the body ground trust note (slow).")
    parser.add_argument("--force-table", action="store_true",
                        help="Measure the pressure force of pointed bodies alone and check the levels "
                             "of the body pressure force check (slow).")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    print("ventorum:", vt.__file__)
    if args.volume_table:
        return _run_volume_table()
    if args.ground:
        return _run_ground()
    if args.force_table:
        return _run_force_table()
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
