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
  against a Richardson value), from 4 to 40 axial intervals. It derives the
  volume factor of a spheroid and checks it against the body mesh trust rule
  (``ventorum.core.trust._PANEL3D_BODY_VOLUME_FACTOR``). It also checks the
  error that this rule predicts for the linear bodies of the table.
* ``--corner-table`` measures the Munk moment error of round bodies with
  corners of up to 60 deg against an independent Munk moment, from 4 to 34
  axial intervals. It derives the volume factor and the corner part of a
  linear body together and checks them against the same trust rule
  (``_PANEL3D_BODY_CORNER_ERROR``). Then it rates other bodies with random
  dimensions, which are not in the first table.
* ``--ground`` measures the lift (ground suction) error of the default body
  mesh of a spheroid alone in ground effect against a Richardson value and
  checks the range in the body ground trust note.
* ``--force-table`` measures the pressure force of pointed bodies alone on
  q times their largest section area, derives the levels of the body
  pressure force check and checks them against the trust rule
  (``ventorum.core.trust._PANEL3D_BODY_FORCE_LEVELS`` and
  ``_PANEL3D_BODY_FORCE_NOTE_LEVEL``). Four measurements give the levels: a
  few bodies at three section sizes (the note level), round bodies with
  convex corners of up to 60 deg and others with concave corners of up to
  60 deg against an independent Munk moment (the levels of a linear body, and
  the errors that the rating misses), and spheroids near the ground (the
  level of a spheroid). The others show what the levels see:
  spheroids in very small gaps, and spheroids and hulls with wrong sources on
  one half.
* ``--refused-cases`` measures the bodies that the default mesh refuses
  against a Richardson value.

The four check options return 1 when a trust constant differs from the
value that the measurement gives.

Sources: M. M. Munk (1924), The Aerodynamic Forces on Airship Hulls, NACA
Report 184, and H. Lamb (1932), Hydrodynamics, 6th edition, article 114. The
independent Munk moment of a round body with corners is the boundary solution
of ``validation/open_end.py`` (J. L. Hess and R. P. Martin, 1974, NASA
CR-134694). It has source rings on the skin and shares no code with the 3D
panel method.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ventorum as vt  # noqa: E402
from validation.open_end import end_loads, meridian  # noqa: E402
from ventorum.bodies import SlenderBody  # noqa: E402
from ventorum.core.datatypes import Aircraft, FlightCondition, SolverSettings  # noqa: E402
from ventorum.core.trust import (  # noqa: E402
    ERROR_BAND_HIGH,
    ERROR_BAND_LOW,
    ERROR_BAND_MODERATE,
    PANEL3D_BODY_PANEL_CAP,
    TRUST_RATING_ORDER,
)
from ventorum.panel3d.body_mesh import (  # noqa: E402
    BODY_MIN_N_CIRC,
    BODY_MIN_N_RINGS,
    BODY_N_CIRC,
    BODY_N_RINGS,
    _body_corners,
    mesh_body,
)
from ventorum.panel3d.mesh import check_mesh  # noqa: E402
from ventorum.panel3d.solver import PanelSolver  # noqa: E402
from ventorum.reference.analytic3d import ellipsoid_coefficients  # noqa: E402
from ventorum.solvers.factory import make_solver  # noqa: E402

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
#: Limit of the measured moment error over the predicted one [-] for the linear bodies of the volume table.
LARGEST_MISS = 2.0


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
    count, the volume error [-], the corner sum of the mesh [-]
    (:func:`ventorum.panel3d.body_mesh._body_corners`), the Munk moment error [-] against the exact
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
                "corner_sum": _body_corners(body, n_rings, n_circ)["corner_sum"],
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
#: Steps [-] to which the levels of the pressure force check are rounded up: the
#: note level and the level of a spheroid, and the level of a linear body.
FORCE_LEVEL_STEP = 0.01
CORNER_LEVEL_STEP = 0.1

#: Nose lengths and body lengths [diameters] of the cylinders of the corner
#: table. The nose cone has a half angle from 59 deg to 9 deg, the tail cone a
#: length of 2.5 diameters.
CORNER_NOSES = (0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 3.0)
CORNER_LENGTHS = (6.0, 10.0)
#: Double cones of the corner table: fineness [-] and station of the largest section over the length [-].
CORNER_CONES = ((3.0, 0.2), (3.0, 0.4), (4.0, 0.3), (6.0, 0.2))
#: Round noses of the corner table with straight lines between a few stations:
#: shape, front face, nose, cylinder, tail and end [diameters], and the mesh
#: count of :func:`validation.open_end.meridian` (3 intervals of the nose for each).
CORNER_ROUND_NOSES = (("elliptic", 0.0, 0.5, 3.0, 2.5, 0.0, 1), ("ogive", 0.0, 2.0, 2.5, 2.5, 0.0, 1),
                      ("elliptic", 0.0, 1.5, 3.0, 3.0, 0.0, 2))
#: Body mesh counts (n_rings, n_circ) [-] of the corner table. A mesh above the
#: panel cap of the solver is left out.
CORNER_TABLE_COUNTS = ((4, 16), (4, 32), (6, 16), (6, 32), (8, 16), (8, 32), (12, 16), (12, 32), (16, 16), (16, 24),
                       (16, 32), (20, 20), (24, 24), (28, 28), (28, 32), (32, 32), (34, 34), (38, 38))
#: Axial intervals [-] below which a mesh counts as one with few intervals in the counts of the ratings.
FEW_INTERVALS = 16
#: Panels of the boundary solution on one straight part of a round body [-]. The
#: fine solution has two times this number.
CORNER_REFERENCE_PANELS = 32
#: Largest corner [deg] from which :func:`count_corner_ratings` counts a body as one with a steep corner.
STEEP_CORNER_DEG = 45.0
#: Candidates of the two constants of a linear body [-]: the volume factor, and the
#: predicted error for each unit of the corner sum of the mesh.
CORNER_MODEL_FACTORS = tuple(0.25 * k for k in range(4, 15))
CORNER_MODEL_ERRORS = tuple(0.01 * k for k in range(2, 26))
#: Weight [-] of a mesh in a better band than its error, in the choice of the two constants. Such a mesh hides an error.
BETTER_BAND_WEIGHT = 2
#: Bodies that check the two constants: the seed and the number of random round
#: bodies, and the body mesh counts [-].
CHECK_SEED = 20261225
CHECK_BODIES = 40
CHECK_COUNTS = ((4, 16), (4, 32), (6, 24), (8, 32), (12, 24), (16, 16), (16, 24), (24, 24), (32, 32))
#: Bodies with a concave corner for the levels of the pressure force: the seed
#: and the number of random round bodies, and the body mesh counts [-].
CONCAVE_SEED = 20261226
CONCAVE_BODIES = 24
CONCAVE_COUNTS = ((16, 16), (16, 24), (24, 24), (28, 28))

#: Spheroids near the ground for the level of a spheroid: fineness [-], gap over
#: the diameter [-], incidence [deg] and body mesh counts [-], from the refusal
#: limits to the default.
SMOOTH_GROUND_FINENESS = (1.0, 2.0, 4.0, 8.0)
SMOOTH_GROUND_GAPS = (0.05, 0.3)
SMOOTH_GROUND_ALPHAS_DEG = (4.0, 12.0, 20.0)
SMOOTH_GROUND_COUNTS = ((BODY_MIN_N_RINGS, BODY_MIN_N_CIRC), (8, 16), (16, 16), (BODY_N_RINGS, BODY_N_CIRC))
#: Spheroids in very small gaps to the ground or to a second spheroid behind
#: them: gaps over the diameter [-], incidences above the ground [deg] and the
#: fineness of the two spheroids [-]. The level does not follow from them.
SMALL_GAPS = (0.01, 0.03)
SMALL_GAP_ALPHAS_DEG = (8.0, 30.0)
SMALL_GAP_PAIR = (4.0, 1.0)

#: Spheroids with wrong sources: fineness [-], and the part of the sources that
#: is missing on one half of the body [-].
WRONG_FINENESS = (2.0, 4.0, 8.0, 16.0)
WRONG_SOURCE_PART = 0.2
#: Hulls with wrong sources on one half: stations and diameters [diameters].
#: Three have small convex corners only, and two have a concave corner. The
#: factors of the sources [-] are half the strength, no sources, the wrong
#: sign, and three times the strength with the wrong sign.
WRONG_HULLS = {
    "cone-cylinder-cone hull of 6 D": ((0.0, 1.5, 4.5, 6.0), (0.0, 1.0, 1.0, 0.0)),
    "hull of 10 D with a long tail": ((0.0, 2.0, 7.0, 10.0), (0.0, 1.0, 1.0, 0.0)),
    "double cone of 6 D": ((0.0, 2.4, 6.0), (0.0, 1.0, 0.0)),
    "hull of 9 D with a flare": ((0.0, 1.2, 3.0, 3.179, 3.316, 3.494, 6.5, 9.0), (0.0, 0.6, 0.6, 0.85, 0.95, 1.0, 1.0, 0.0)),
    "hull of 9 D with a rear step": ((0.0, 2.5, 5.0, 5.112, 5.233, 5.333, 7.5, 9.0), (0.0, 1.0, 1.0, 0.94, 0.8, 0.6, 0.6, 0.0)),
}
WRONG_HULL_FACTORS = (0.5, 0.0, -1.0, -3.0)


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


def _corner_bodies() -> dict[str, SlenderBody]:
    """Return round linear bodies with pointed ends and a diameter of 1 m, with small and large corners."""
    def linear(x, d) -> SlenderBody:
        return SlenderBody(name="Corner", x=x, width=d, height=d)

    bodies = {}
    for length in CORNER_LENGTHS:
        for nose in CORNER_NOSES:
            bodies[f"cylinder of {length:g} D, nose cone {nose:g} D"] = linear(
                [0.0, nose, length - 2.5, length], [0.0, 1.0, 1.0, 0.0])
    for fineness, middle in CORNER_CONES:
        bodies[f"double cone of {fineness:g} D, first cone {middle * fineness:g} D"] = linear(
            [0.0, middle * fineness, fineness], [0.0, 1.0, 0.0])
    for shape, front, nose, middle, tail, end, mesh in CORNER_ROUND_NOSES:
        x, r = meridian(shape, front, nose, middle, tail, end, mesh)
        r[-1] = 0.0
        bodies[f"{shape} nose {nose:g} D with {3 * mesh} intervals, cylinder {middle:g} D"] = linear(x, 2.0 * r)
    return bodies


def _check_bodies() -> dict[str, SlenderBody]:
    """Return random round linear bodies with pointed ends and a diameter of 1 m that are not in the corner table.

    One half are cylinders with a nose cone and a tail cone. The others rise to
    the largest section and fall again over 2 to 4 segments on each side.
    """
    rng = np.random.default_rng(CHECK_SEED)
    bodies = {}
    for k in range(CHECK_BODIES):
        if k % 2 == 0:
            nose, tail = np.exp(rng.uniform(np.log(0.3), np.log(4.0), 2))
            x, d = np.cumsum([0.0, nose, rng.uniform(0.5, 8.0), tail]), np.array([0.0, 1.0, 1.0, 0.0])
        else:
            front, rear = rng.integers(2, 5, 2)
            length, peak = rng.uniform(2.5, 12.0), rng.uniform(0.2, 0.6)
            s = np.concatenate([np.arange(front + 1) / front, 1.0 + np.arange(1, rear + 1) / rear])
            s[1:front] += rng.uniform(-0.3, 0.3, front - 1) / front
            s[front + 1:-1] += rng.uniform(-0.3, 0.3, rear - 1) / rear
            x = length * np.where(s <= 1.0, peak * s, peak + (1.0 - peak) * (s - 1.0))
            d = np.where(s <= 1.0, s, 2.0 - s) ** np.where(s <= 1.0, *rng.uniform(0.4, 1.0, 2))
        bodies[f"check {k}"] = SlenderBody(name="Check", x=x, width=d, height=d)
    return bodies


def _concave_bodies() -> dict[str, SlenderBody]:
    """Return random round linear bodies with a concave corner of 20 to 60 deg and small convex corners.

    A thin front part ends in a flare to the largest section (a diameter of
    1 m). The flare starts with the concave corner and ends in equal small
    turns. Every second body is reversed, so it has a step at the rear.
    """
    rng = np.random.default_rng(CONCAVE_SEED)
    bodies = {}
    for k in range(CONCAVE_BODIES):
        thin, angle = rng.uniform(0.15, 0.36), rng.uniform(20.0, 60.0)
        steps = int(np.ceil(angle / rng.uniform(9.0, 18.0)))
        slope = np.radians(angle) * (1.0 - np.arange(steps) / steps)
        rise = (0.5 - thin) * np.sin(slope) / np.sum(np.sin(slope))
        front, rear = np.array([thin, 0.5]) / np.tan(np.radians(rng.uniform(8.0, 18.0, 2)))
        x = np.cumsum([0.0, front, rng.uniform(0.5, 3.0), *(rise / np.tan(slope)), rng.uniform(1.0, 4.0), rear])
        r = np.concatenate([[0.0, thin, thin], thin + np.cumsum(rise), [0.5, 0.0]])
        if k % 2:
            x, r = x[-1] - x[::-1], r[::-1]
        bodies[f"{'rear step' if k % 2 else 'flare'} {k}"] = SlenderBody(name="Concave", x=x, width=2.0 * r, height=2.0 * r)
    return bodies


def _corner_moment(body: SlenderBody) -> float:
    """Return the Munk moment coefficient [-] of a round linear body at the incidence of the script.

    The boundary solution of ``validation/open_end.py`` has source rings on
    the skin. The panels have a cosine spacing on each straight part, so they
    are small at the corners. The value is the first-order extrapolation of
    two meshes. The reference area is the largest section area and the
    reference chord the length.
    """
    def moment(count: int) -> float:
        step = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, count + 1)[1:]))
        x, r = [body.x[:1]], [0.5 * body.width[:1]]
        for i, dx in enumerate(np.diff(body.x)):
            x.append(body.x[i] + dx * step)
            r.append(0.5 * (body.width[i] + (body.width[i + 1] - body.width[i]) * step))
        x, r = np.concatenate(x), np.concatenate(r)
        return float(end_loads(x, r, len(x) - 1)[1])

    slope = 2.0 * moment(2 * CORNER_REFERENCE_PANELS) - moment(CORNER_REFERENCE_PANELS)
    area = math.pi / 4.0 * float(np.max(body.width)) ** 2
    return slope * math.sin(2.0 * math.radians(ALPHA_DEG)) / (area * body.length)


def _solve_alone(body: SlenderBody, n_rings: int, n_circ: int,
                 solver_class: type[PanelSolver] = PanelSolver) -> tuple[int, list]:
    """Return the full panel count [-] and the results of a body alone at :data:`FORCE_TABLE_ALPHAS_DEG`.

    The reference area is the largest section area, the reference chord the
    length, and the moment centre the middle of the axis.
    """
    width = float(np.max(body.width))
    mesh = mesh_body(body, n_rings=n_rings, n_circ=n_circ, half=True)
    solver = solver_class(
        mesh, S_ref=math.pi / 4.0 * width * float(np.max(body.height)), b_ref=width, c_ref=body.length,
        ref_point=np.array([body.x[0] + 0.5 * body.length, 0.0, 0.0]), backend="numba",
    )
    results = solver.solve_conditions([
        FlightCondition(V_inf=V_INF_M_S, alpha=math.radians(alpha), rho=RHO_KG_M3) for alpha in FORCE_TABLE_ALPHAS_DEG])
    return 2 * int(mesh.panels.shape[0]), results


def measure_corner_table(counts: tuple[tuple[int, int], ...] = CORNER_TABLE_COUNTS,
                         bodies: dict[str, SlenderBody] | None = None) -> list[dict]:
    """Return the pressure force, the Munk moment error and the rating of round bodies with corners on each mesh.

    *bodies* are round linear bodies. None takes :func:`_corner_bodies`. Each
    row has the body, its largest convex and concave corner [deg], the counts,
    the full panel count, the volume error and the corner sum of the mesh [-]
    (:func:`ventorum.panel3d.body_mesh._body_corners`), the error of the moment
    [-] at the incidence of the script against :func:`_corner_moment`, the
    trust rating at this incidence, and the force coefficient [-] with the
    largest magnitude over the incidences :data:`FORCE_TABLE_ALPHAS_DEG`.
    """
    rows = []
    solver = make_solver("panel3d")
    conditions = [FlightCondition(V_inf=V_INF_M_S, alpha=math.radians(alpha), rho=RHO_KG_M3)
                  for alpha in FORCE_TABLE_ALPHAS_DEG]
    for name, body in (_corner_bodies() if bodies is None else bodies).items():
        reference = _corner_moment(body)
        width = float(np.max(body.width))
        aircraft = Aircraft(name="CornerBody", surfaces=[], bodies=[body], S_ref=math.pi / 4.0 * width**2, b_ref=width,
                            c_ref=body.length, ref_point=np.array([body.x[0] + 0.5 * body.length, 0.0, 0.0]))
        for n_rings, n_circ in counts:
            if len(mesh_body(body, n_rings=n_rings, n_circ=n_circ).panels) > PANEL3D_BODY_PANEL_CAP:
                continue
            results = solver.solve(aircraft, conditions, SolverSettings(
                solver_type="panel3d", panel_backend="numba", panel_body_n_rings=n_rings, panel_body_n_circ=n_circ))
            totals = results[FORCE_TABLE_ALPHAS_DEG.index(ALPHA_DEG)].totals
            rows.append({
                "body": name,
                **{key: float(results[0].details["mesh_stats"]["body_meshes"][0][key])
                   for key in ("corner_deg", "concave_deg", "corner_sum", "volume_error")},
                "n_rings": int(n_rings),
                "n_circ": int(n_circ),
                "panels": 2 * int(results[0].details["mesh_stats"]["n_panels_total"]),
                "error": float(totals.Cm) / reference - 1.0,
                "rating": totals.trust.rating,
                "force": max((float(result.totals.CDi_nearfield) for result in results), key=abs),
            })
    return rows


def _spheroid(fineness: float) -> SlenderBody:
    """Return a spheroid with a diameter of 1 m and its centre at x = 0."""
    half = 0.5 * fineness
    return SlenderBody(name=f"Spheroid{fineness:g}", x=[-half, 0.0, half], width=[0.0, 1.0, 0.0],
                       height=[0.0, 1.0, 0.0], profile="spheroid")


def measure_smooth_ground(gaps: tuple[float, ...] = SMOOTH_GROUND_GAPS,
                          alphas: tuple[float, ...] = SMOOTH_GROUND_ALPHAS_DEG) -> list[dict]:
    """Return the pressure force of spheroids near the ground on q times the section area.

    The ground takes away the symmetry between the nose and the tail, so a
    correct solution on a mesh has a small force. *gaps* are the gaps over the
    diameter [-] and *alphas* the incidences [deg]. Each row has the fineness
    [-], the counts, the gap over the diameter [-], the incidence [deg] and
    the force coefficient [-].
    """
    rows = []
    for fineness in SMOOTH_GROUND_FINENESS:
        aircraft = Aircraft(name="GroundBody", surfaces=[], bodies=[_spheroid(fineness)], S_ref=math.pi / 4.0,
                            b_ref=1.0, c_ref=fineness, ref_point=np.zeros(3))
        for n_rings, n_circ in SMOOTH_GROUND_COUNTS:
            settings = SolverSettings(solver_type="panel3d", panel_body_n_rings=n_rings, panel_body_n_circ=n_circ)
            for gap in gaps:
                for alpha_deg in alphas:
                    alpha = math.radians(alpha_deg)
                    # Lowest point of the pitched spheroid below its centre [m].
                    lowest = 0.5 * math.hypot(fineness * math.sin(alpha), math.cos(alpha))
                    condition = FlightCondition(V_inf=V_INF_M_S, alpha=alpha, rho=RHO_KG_M3, h=lowest + gap)
                    totals = vt.analyze(aircraft, condition=condition, settings=settings).totals
                    rows.append({
                        "fineness": fineness, "n_rings": n_rings, "n_circ": n_circ, "gap_over_d": gap,
                        "alpha_deg": alpha_deg, "force": float(totals.CDi_nearfield),
                    })
    return rows


def measure_small_gaps() -> list[dict]:
    """Return the pressure force of spheroids in very small gaps on q times the section area.

    The gap is that to the ground (key ``to`` with the value ``ground``) or
    to a second spheroid behind the first one (``body``). The other keys are
    those of :func:`measure_smooth_ground`. The solutions are correct.
    """
    rows = [{"to": "ground", **row} for row in measure_smooth_ground(SMALL_GAPS, SMALL_GAP_ALPHAS_DEG)]
    front, rear = (_spheroid(fineness) for fineness in SMALL_GAP_PAIR)
    for gap in SMALL_GAPS:
        behind = dataclasses.replace(rear, name="Behind", position=np.array([0.5 * sum(SMALL_GAP_PAIR) + gap, 0.0, 0.0]))
        aircraft = Aircraft(name="TwoBodies", surfaces=[], bodies=[front, behind], S_ref=math.pi / 4.0, b_ref=1.0,
                            c_ref=front.length, ref_point=np.zeros(3))
        for n_rings, n_circ in SMOOTH_GROUND_COUNTS:
            totals = vt.analyze(aircraft, condition=FlightCondition(
                V_inf=V_INF_M_S, alpha=math.radians(ALPHA_DEG), rho=RHO_KG_M3), settings=SolverSettings(
                    solver_type="panel3d", panel_body_n_rings=n_rings, panel_body_n_circ=n_circ)).totals
            rows.append({
                "to": "body", "fineness": SMALL_GAP_PAIR[0], "n_rings": n_rings, "n_circ": n_circ, "gap_over_d": gap,
                "alpha_deg": ALPHA_DEG, "force": float(totals.CDi_nearfield),
            })
    return rows


def _wrong_sources(factor: float, front: bool = False) -> type[PanelSolver]:
    """Return a panel solver with an error: the sources behind the moment centre have the wrong *factor* [-].

    With *front* the sources before the moment centre have it. The moment
    centre is the middle of the body axis (:func:`_solve_alone`).
    """
    class WrongSources(PanelSolver):
        def _unit_onsets(self, ref_point):
            velocity, sources = super()._unit_onsets(ref_point)
            behind = self.centroids[:, :1] > float(np.asarray(ref_point)[0])
            return velocity, np.where(behind != front, factor, 1.0) * sources

    return WrongSources


def measure_wrong_sources() -> list[dict]:
    """Return the pressure force of wrong solutions of spheroids for an error of 5 % in the Munk moment.

    The rear half of the body has wrong sources. Each row has the fineness
    [-], the incidence [deg], the error of the moment [-] and the magnitude
    of the force coefficient [-], scaled to a moment error at the lower limit
    of the rating LOW. The force and the error are proportional for small
    errors. With the wrong sources on the front half the force has the
    opposite sign.
    """
    rows = []
    for fineness in WRONG_FINENESS:
        body = _spheroid(fineness)
        _, right = _solve_alone(body, BODY_N_RINGS, BODY_N_CIRC)
        _, wrong = _solve_alone(body, BODY_N_RINGS, BODY_N_CIRC, solver_class=_wrong_sources(1.0 - WRONG_SOURCE_PART))
        for alpha_deg, exact, result in zip(FORCE_TABLE_ALPHAS_DEG, right, wrong):
            if alpha_deg == 0.0:
                continue
            error = float(result.Cm) / float(exact.Cm) - 1.0
            rows.append({
                "fineness": fineness, "alpha_deg": alpha_deg, "error": error,
                "force": abs(float(result.CD_pressure)) * ERROR_BAND_MODERATE / abs(error),
            })
    return rows


def measure_wrong_hulls() -> list[dict]:
    """Return the pressure force and the moment error of wrong solutions of ordinary hulls.

    One half of the hull has the wrong sources of :data:`WRONG_HULL_FACTORS`.
    Each row has the hull, its largest corners [deg], the half (``front`` or
    ``rear``), the factor [-], the error of the Munk moment [-] at the
    incidence of the script against the right solution on the same mesh, and
    the force coefficient [-] with the largest magnitude over the incidences
    :data:`FORCE_TABLE_ALPHAS_DEG`.
    """
    rows = []
    middle = FORCE_TABLE_ALPHAS_DEG.index(ALPHA_DEG)
    for name, (x, diameter) in WRONG_HULLS.items():
        body = SlenderBody(name="Hull", x=x, width=diameter, height=diameter)
        corners = _body_corners(body, BODY_N_RINGS, BODY_N_CIRC)
        _, right = _solve_alone(body, BODY_N_RINGS, BODY_N_CIRC)
        for half in ("front", "rear"):
            for factor in WRONG_HULL_FACTORS:
                _, wrong = _solve_alone(body, BODY_N_RINGS, BODY_N_CIRC, _wrong_sources(factor, front=half == "front"))
                rows.append({
                    "body": name, "half": half, "factor": factor, **corners,
                    "error": float(wrong[middle].Cm) / float(right[middle].Cm) - 1.0,
                    "force": max((float(result.CD_pressure) for result in wrong), key=abs),
                })
    return rows


def _round_up(value: float, step: float) -> float:
    """Return *value* rounded up to a multiple of *step*."""
    return round(math.ceil(value / step - 1e-9) * step, 10)


def derive_force_levels(few: list[dict], corners: list[dict], concave: list[dict], ground: list[dict]) -> dict[str, float]:
    """Return the levels [-] of the pressure force check of a body alone.

    Parameters
    ----------
    few : list of dict
        Rows of :func:`measure_force_table`. The largest force gives ``note``,
        the level of the note without a penalty.
    corners, concave : list of dict
        Rows of :func:`measure_corner_table` for the bodies of the table and
        for :func:`_concave_bodies`. The largest force of a mesh with a moment
        error below the lower limit of the rating LOW gives ``linear`` and
        ``concave``, the levels of a linear body at the reference corner of
        the trust rule. The force is scaled to this corner with the square of
        the largest convex or concave corner of its body. A force below the
        level of a spheroid does not count, because no level is lower.
    ground : list of dict
        Rows of :func:`measure_smooth_ground`. The largest force gives
        ``spheroid``, the level of a spheroid.

    Returns
    -------
    dict
        The four levels, rounded up to :data:`FORCE_LEVEL_STEP`, or to
        :data:`CORNER_LEVEL_STEP` for a linear body.
    """
    from ventorum.core import trust

    spheroid = _round_up(max(abs(row["force"]) for row in ground), FORCE_LEVEL_STEP)

    def level(rows: list[dict], corner: str) -> float:
        """Return the largest force of a mesh with a small moment error, scaled to the reference corner."""
        return _round_up(max(abs(row["force"]) * (trust._PANEL3D_BODY_FORCE_CORNER_DEG / row[corner]) ** 2 for row in rows
                             if abs(row["error"]) < ERROR_BAND_MODERATE and abs(row["force"]) > spheroid), CORNER_LEVEL_STEP)

    return {"note": _round_up(max(abs(row["force"]) for row in few), FORCE_LEVEL_STEP),
            "linear": level(corners, "corner_deg"), "concave": level(concave, "concave_deg"), "spheroid": spheroid}


def count_force_levels(rows: list[dict]) -> dict[str, int]:
    """Return how many meshes of linear bodies are above the levels of the trust rule.

    ``right`` counts the rows of :func:`measure_corner_table` with a moment
    error below the lower limit of the rating LOW, ``wrong`` the others.
    ``..._above_note`` and ``..._above_level`` count the meshes of each group
    above the note level and above the level of the body, which follows its
    largest corners.
    """
    from ventorum.core import trust

    levels = {"note": lambda row: trust._PANEL3D_BODY_FORCE_NOTE_LEVEL, "level": lambda row: trust._body_force_level([row])}
    counts = {}
    for name, group in (("right", [row for row in rows if abs(row["error"]) < ERROR_BAND_MODERATE]),
                        ("wrong", [row for row in rows if abs(row["error"]) >= ERROR_BAND_MODERATE])):
        counts[name] = len(group)
        for key, level in levels.items():
            counts[f"{name}_above_{key}"] = sum(abs(row["force"]) > level(row) for row in group)
    return counts


def _error_bands(errors) -> np.ndarray:
    """Return the number of the trust band of each error [-]: 0 for HIGH to 3 for UNRELIABLE."""
    return np.digitize(errors, (ERROR_BAND_HIGH, ERROR_BAND_MODERATE, ERROR_BAND_LOW))


def derive_corner_model(corners: list[dict]) -> dict[str, float]:
    """Return the volume factor and the corner part [-] of the predicted moment error of a linear body.

    The predicted error is the volume factor times the volume error, plus the
    corner part times the corner sum of the mesh. Each pair of the candidates
    :data:`CORNER_MODEL_FACTORS` and :data:`CORNER_MODEL_ERRORS` gives a band
    for each row of :func:`measure_corner_table`. The best pair has the
    largest number of rows in the band of their moment error, minus
    :data:`BETTER_BAND_WEIGHT` times the number of rows in a better band. Of
    equal pairs, the one with fewer rows in a better band is the result.
    """
    volume = np.array([abs(row["volume_error"]) for row in corners])
    corner_sum = np.array([row["corner_sum"] for row in corners])
    true = _error_bands([abs(row["error"]) for row in corners])
    best = None
    for factor in CORNER_MODEL_FACTORS:
        for corner in CORNER_MODEL_ERRORS:
            band = _error_bands(factor * volume + corner * corner_sum)
            high = int(np.sum(band < true))
            score = (int(np.sum(band == true)) - BETTER_BAND_WEIGHT * high, -high)
            if best is None or score > best[0]:
                best = score, factor, corner
    return {"volume_factor": round(best[1], 10), "corner_error": round(best[2], 10)}


def split_by_intervals(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return the rows with at least :data:`FEW_INTERVALS` axial intervals, and those with fewer."""
    return ([row for row in rows if row["n_rings"] >= FEW_INTERVALS], [row for row in rows if row["n_rings"] < FEW_INTERVALS])


def count_predictions(rows: list[dict]) -> dict[str, float]:
    """Return how the moment error that the trust rule predicts compares with the measured one.

    The counts are those of :func:`count_ratings`, for the band of the
    predicted error alone. ``largest`` is the largest measured error over the
    predicted one [-]. The rows need the keys of
    :func:`ventorum.core.trust._body_moment_error`.
    """
    from ventorum.core import trust

    predicted = np.array([sum(trust._body_moment_error(row)) for row in rows])
    measured = np.array([abs(row["error"]) for row in rows])
    high = _error_bands(measured) - _error_bands(predicted)
    return {"right": int(np.sum(high == 0)), "high": int(np.sum(high == 1)), "higher": int(np.sum(high > 1)),
            "low": int(np.sum(high < 0)), "largest": float(np.max(measured / predicted))}


def count_ratings(rows: list[dict]) -> dict[str, int]:
    """Return how the ratings of measured meshes compare with the band of their moment error.

    ``right`` counts the rows with the rating of their error, ``high`` those
    rated one band too high, ``higher`` those rated more than one band too high,
    and ``low`` those rated too low.
    """
    true = 3 - _error_bands([abs(row["error"]) for row in rows])
    given = np.array([TRUST_RATING_ORDER.index(row["rating"]) for row in rows]) - true
    return {"right": int(np.sum(given == 0)), "high": int(np.sum(given == 1)), "higher": int(np.sum(given > 1)),
            "low": int(np.sum(given < 0))}


def count_corner_ratings(corners: list[dict]) -> dict[str, dict[str, int]]:
    """Return how often the rating of a body with corners misses the error of its moment.

    ``ordinary`` and ``steep`` are the rows of :func:`measure_corner_table`
    with a largest corner below and from :data:`STEEP_CORNER_DEG`. Each has the
    number of ``meshes``, the number with a moment error from the lower
    limit of the rating LOW (``wrong``), and how many of these have the
    rating MODERATE or HIGH (``missed``).
    """
    counts = {}
    for name, steep in (("ordinary", False), ("steep", True)):
        group = [row for row in corners if (row["corner_deg"] >= STEEP_CORNER_DEG) == steep]
        wrong = [row for row in group if abs(row["error"]) >= ERROR_BAND_MODERATE]
        counts[name] = {"meshes": len(group), "wrong": len(wrong),
                        "missed": sum(row["rating"] in ("MODERATE", "HIGH") for row in wrong)}
    return counts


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
          f"{VOLUME_FACTOR_STEP:g}): {derived}. The trust rule takes the factor of a spheroid from this table, and that of "
          "a linear body from --corner-table.")
    good = _check("Volume factor of a spheroid", trust._PANEL3D_BODY_VOLUME_FACTOR["spheroid"], derived["spheroid"])
    print()
    print("The error that the trust rule predicts for the linear bodies of this table:")
    print()
    print("| axial intervals | meshes | right band | one band too high | more than one too high | too low | "
          "largest measured over predicted error |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    many, few = split_by_intervals([row for row in rows if row["profile"] == "linear"])
    for label, group in ((f"{FEW_INTERVALS} or more", many), (f"fewer than {FEW_INTERVALS}", few)):
        counts = count_predictions(group)
        print(f"| {label} | {len(group)} | {counts['right']} | {counts['high']} | {counts['higher']} | {counts['low']} | "
              f"{counts['largest']:.2f} |")
        good &= counts["higher"] == 0 and counts["largest"] < LARGEST_MISS and (group is few or counts["high"] == 0)
    print()
    print("Linear bodies check: " + (
        f"no measured error is {LARGEST_MISS:g} times the predicted one, and no mesh with {FEW_INTERVALS} axial intervals or "
        "more is in a better band than its error." if good else "the predicted error is too small, or the factor differs."))
    return 0 if good else 1


def _run_corner_table() -> int:
    """Measure and print the corner table, check the constants of a linear body and rate the other bodies."""
    from ventorum.core import trust

    corners = measure_corner_table()
    print(f"Round bodies with corners, the Munk moment error at {ALPHA_DEG:g} deg against the boundary solution of "
          "validation/open_end.py:")
    print()
    _print_corner_rows(corners)
    checked = measure_corner_table(CHECK_COUNTS, _check_bodies())
    print()
    print(f"{CHECK_BODIES} other round bodies with random dimensions:")
    print()
    _print_corner_rows(checked)
    print()
    print("| bodies | axial intervals | meshes | right band | one band too high | more than one too high | too low |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for label, group in (("table", corners), ("other", checked)):
        many, few = split_by_intervals(group)
        for intervals, rows in ((f"{FEW_INTERVALS} or more", many), (f"fewer than {FEW_INTERVALS}", few)):
            counts = count_ratings(rows)
            print(f"| {label} | {intervals} | {len(rows)} | {counts['right']} | {counts['high']} | {counts['higher']} | "
                  f"{counts['low']} |")
    derived = derive_corner_model(corners)
    print()
    print(f"Constants of a linear body: {derived}.")
    stated = {"volume_factor": trust._PANEL3D_BODY_VOLUME_FACTOR["linear"], "corner_error": trust._PANEL3D_BODY_CORNER_ERROR}
    return 0 if _check("Corner model", stated, derived) else 1


def _print_corner_rows(rows: list[dict]) -> None:
    """Print rows of :func:`measure_corner_table`."""
    print("| body | largest convex corner [deg] | largest concave corner [deg] | counts | panels | volume error [%] | "
          "corner sum [-] | moment error [%] | force coefficient [-] | rating |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for row in rows:
        print(f"| {row['body']} | {row['corner_deg']:.1f} | {row['concave_deg']:.1f} | {row['n_rings']} x {row['n_circ']} | "
              f"{row['panels']} | {100.0 * row['volume_error']:+.2f} | {row['corner_sum']:.3f} | {100.0 * row['error']:+.2f} | "
              f"{row['force']:+.4f} | {row['rating']} |")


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

    alphas = ", ".join(f"{a:g}" for a in FORCE_TABLE_ALPHAS_DEG)
    rows = measure_force_table()
    print("Pressure force of pointed bodies alone on q times the largest section area, half body "
          f"meshes, alpha {alphas} deg (largest magnitude over the incidences):")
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

    corners = measure_corner_table()
    print()
    print(f"Round bodies with corners: the same force, and the Munk moment error at {ALPHA_DEG:g} deg against the "
          "boundary solution of validation/open_end.py:")
    print()
    _print_corner_rows(corners)
    counts = count_force_levels(corners)
    print()
    print(f"Meshes with a moment error below {100.0 * ERROR_BAND_MODERATE:g} %: {counts['right']}, of them "
          f"{counts['right_above_note']} above the note level and {counts['right_above_level']} above the level of "
          f"their corner. Meshes with a larger error: {counts['wrong']}, of them {counts['wrong_above_note']} above the "
          f"note level and {counts['wrong_above_level']} above the level of their corner.")
    for name, group in count_corner_ratings(corners).items():
        side = "below" if name == "ordinary" else "from"
        print(f"Largest corner {side} {STEEP_CORNER_DEG:g} deg: {group['meshes']} meshes, {group['wrong']} with the larger "
              f"error, of them {group['missed']} with the rating MODERATE or HIGH.")

    concave = measure_corner_table(CONCAVE_COUNTS, _concave_bodies())
    print()
    print(f"{CONCAVE_BODIES} round bodies with a flare or a rear step:")
    print()
    _print_corner_rows(concave)
    counts = count_force_levels(concave)
    print()
    print(f"Meshes with a moment error below {100.0 * ERROR_BAND_MODERATE:g} %: {counts['right']}, of them "
          f"{counts['right_above_level']} above the level of their corners.")

    print()
    print(f"Hulls with wrong sources on one half, body mesh {BODY_N_RINGS} x {BODY_N_CIRC}:")
    print()
    print("| hull | largest convex corner [deg] | largest concave corner [deg] | half | factor of the sources [-] | "
          "moment error [%] | force coefficient [-] | level [-] |")
    print("| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |")
    for row in measure_wrong_hulls():
        print(f"| {row['body']} | {row['corner_deg']:.1f} | {row['concave_deg']:.1f} | {row['half']} | {row['factor']:g} | "
              f"{100.0 * row['error']:+.1f} | {row['force']:+.4f} | {trust._body_force_level([row]):.3f} |")

    ground = measure_smooth_ground()
    print()
    print("Spheroids near the ground, a correct solution: the largest force coefficient over the incidences "
          f"{', '.join(f'{a:g}' for a in SMOOTH_GROUND_ALPHAS_DEG)} deg:")
    print()
    print("| fineness | counts | " + " | ".join(f"gap {gap:g} D" for gap in SMOOTH_GROUND_GAPS) + " |")
    print("| ---: | ---: |" + " ---: |" * len(SMOOTH_GROUND_GAPS))
    for fineness in SMOOTH_GROUND_FINENESS:
        for n_rings, n_circ in SMOOTH_GROUND_COUNTS:
            cells = [max(abs(row["force"]) for row in ground if (row["fineness"], row["n_rings"], row["n_circ"],
                                                                 row["gap_over_d"]) == (fineness, n_rings, n_circ, gap))
                     for gap in SMOOTH_GROUND_GAPS]
            print(f"| {fineness:g} | {n_rings} x {n_circ} | " + " | ".join(f"{cell:.5f}" for cell in cells) + " |")

    print()
    print("Spheroids in very small gaps to the ground or to a second spheroid, a correct solution: the largest force "
          "coefficient:")
    print()
    print("| gap to | fineness | counts | " + " | ".join(f"gap {gap:g} D" for gap in SMALL_GAPS) + " |")
    print("| --- | ---: | ---: |" + " ---: |" * len(SMALL_GAPS))
    cells: dict[tuple, dict[float, float]] = {}
    for row in measure_small_gaps():
        forces = cells.setdefault((row["to"], row["fineness"], row["n_rings"], row["n_circ"]), {})
        forces[row["gap_over_d"]] = max(forces.get(row["gap_over_d"], 0.0), abs(row["force"]))
    for (to, fineness, n_rings, n_circ), forces in cells.items():
        print(f"| {to} | {fineness:g} | {n_rings} x {n_circ} | "
              + " | ".join(f"{forces[gap]:.5f}" for gap in SMALL_GAPS) + " |")

    print()
    print(f"Spheroids with {100.0 * WRONG_SOURCE_PART:g} % of the sources missing on the rear half: the force "
          f"coefficient for a moment error of {100.0 * ERROR_BAND_MODERATE:g} %:")
    print()
    print("| fineness | incidence [deg] | moment error [%] | force coefficient [-] |")
    print("| ---: | ---: | ---: | ---: |")
    for row in measure_wrong_sources():
        print(f"| {row['fineness']:g} | {row['alpha_deg']:g} | {100.0 * row['error']:+.2f} | {row['force']:.4f} |")

    derived = derive_force_levels(rows, corners, concave, ground)
    print()
    print(f"Force levels: {derived}.")
    stated = {"note": trust._PANEL3D_BODY_FORCE_NOTE_LEVEL, **trust._PANEL3D_BODY_FORCE_LEVELS}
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
                             "factor of a spheroid in the body mesh trust rule (slow).")
    parser.add_argument("--corner-table", action="store_true",
                        help="Measure the Munk error of bodies with corners and check the constants of a "
                             "linear body in the body mesh trust rule (slow).")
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
    if args.corner_table:
        return _run_corner_table()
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
