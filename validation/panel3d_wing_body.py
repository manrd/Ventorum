"""Measure the acceptance values of the wing-body junction of the 3D panel method.

Run from the repository root::

    python validation/panel3d_wing_body.py                     # acceptance table (levels 3, 4 and 6)
    python validation/panel3d_wing_body.py --levels 3 4 6 8    # with a finer level for the extrapolation
    python validation/panel3d_wing_body.py --growth-table      # effect of the ring grading of the body
    python validation/panel3d_wing_body.py --root-strip-table  # effect of the width of the root strip of the wing

The configuration of the acceptance table is a spheroid of length 8 m and
diameter 1 m with a rectangular NACA 0012 mid wing of chord 1 m. The body
radius over the wing semi-span is 0.1, 1/6, 0.2 and 0.3. A level k has 8 k body
rings (before the rings at the root chord), 8 k panels around the body, 4 k
chordwise panels per side and 3 k spanwise panels per exposed half wing, so
every direction has the same refinement ratio. The table of the root strip also
has a swept and tapered wing, and the panel counts of a default analysis (many
spanwise panels beside a coarser body).

References and checks
---------------------
* The lift of the configuration over the lift of the two exposed half wings
  joined without the body, against the slender-body factors
  K_W(B) + K_B(W) = (1 + r/s)^2 of Pitts, Nielsen and Kaattari (1957), NACA
  Report 1307. They assume no lift change behind the largest span, so they are
  a lower reference for a body that closes behind the wing with a wake that
  keeps its strength.
* The near-field drag against the Trefftz-plane drag, compared with the same
  ratio of the joined exposed wing on the same mesh level.
* The jump of the body doublet across the side line against the strength of
  the root wake strip, the zero operator entries across that line, the closed
  volume, and the zero lift of the body alone (d'Alembert). The body alone has
  the stations of a wing ahead of its middle: a mesh that is symmetric fore
  and aft has no lift by symmetry, whatever the solver does. The doublet is a
  panel value half a panel from the line, so the jump of the panel values has
  an error of first order. The script also gives the jump at the line itself,
  from the panel values and their surface gradients on each side.
* The momentum balance of a wake along the body x axis. The vortex lines of
  this wake carry no force along x, but the cross flow of a body that closes
  behind the wing loads them along z. The force on the wing and the body in
  the drag direction is then ``CDi cos(alpha) - (CZ_far - CZ_near) sin(alpha)``,
  with CZ_near the normal force of the surface pressures and CZ_far the normal
  force of all strips in the Trefftz plane (derived from the momentum theorem;
  the known second-order term of a body-axis wake is part of it).
* The observed order and the extrapolated value follow Celik et al. (2008),
  Procedure for estimation and reporting of uncertainty due to discretization
  in CFD applications, Journal of Fluids Engineering 130, 078001.

The script computes all numbers on each run; none are typed here. It returns
exit code 1 when a check of the acceptance table fails. A check without data
in the chosen levels and ratios gives "not measured".
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np

from ventorum.airfoil import airfoil
from ventorum.bodies import SlenderBody
from ventorum.bodies.aerodynamics import interference_factors
from ventorum.core.datatypes import FlightCondition, LiftingSurface, SolverSettings, WingSection
from ventorum.panel3d.body_mesh import BODY_N_CIRC, BODY_N_RINGS, mesh_body
from ventorum.panel3d.junction import JUNCTION_RING_GROWTH, _build_wing_body, _mirror_wing_body
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.post import (
    TREFFTZ_CORE_FRACTION,
    build_surface_gradient_operator,
    integrate_component_loads,
    surface_gradient,
)
from ventorum.panel3d.solver import PanelSolver
from ventorum.panel3d.wake import BODY_TRACE_POINTS
from ventorum.solvers.panel3d import _DEFAULT_N_CHORD

LENGTH, RADIUS, C_REF = 8.0, 0.5, 1.0
X_REF = 0.5 * LENGTH
S_REF = 6.0
SPEED, DENSITY = 30.0, 1.225
WAKE_LENGTH = 50.0
TAUS = {"0.1": 0.1, "1/6": 1.0 / 6.0, "0.2": 0.2, "0.3": 0.3}
ALPHAS = (0.0, 2.0, 4.0, 6.0, 8.0)
#: Default levels: two working levels and one finer level for the convergence.
LEVELS = (3, 4, 6)
#: Mesh name of the panel counts of a default analysis.
DEFAULT = "default"
#: Leading edge [m] of the wing that gives the ring stations of the body alone in the check of its lift.
X_LE_AHEAD = 2.0


@dataclasses.dataclass(frozen=True)
class Shape:
    """A body of revolution of radius ``RADIUS`` [m] with a mid wing that has straight edges and NACA 0012 sections.

    Attributes
    ----------
    name : str
        Name in the tables.
    x_le, chord : float
        Leading edge and chord of the wing in the plane y = 0 [m].
    taper : float
        Tip chord over the chord in the plane y = 0 [-].
    sweep : float
        Sweep of the leading edge [deg].
    """

    name: str
    x_le: float
    chord: float = 1.0
    taper: float = 1.0
    sweep: float = 0.0

    def body(self) -> SlenderBody:
        """Return the spheroid body [m]."""
        return SlenderBody(name="Body", x=[0.0, 0.5 * LENGTH, LENGTH], width=[0.0, 2.0 * RADIUS, 0.0],
                           height=[0.0, 2.0 * RADIUS, 0.0], profile="spheroid")

    def wing(self, semi_span: float, inboard: float = 0.0) -> LiftingSurface:
        """Return the wing with its semi-span [m], or its part outboard of y = *inboard* [m] joined at y = 0."""
        t = inboard / semi_span
        slope = math.tan(math.radians(self.sweep))
        root = self.chord * (1.0 - t + t * self.taper)
        return LiftingSurface(
            name="Wing", semi_span=semi_span - inboard,
            sections=[WingSection(y_frac=0.0, chord=root, x_le=0.0, shape="0012"),
                      WingSection(y_frac=1.0, chord=self.chord * self.taper, x_le=slope * (semi_span - inboard),
                                  shape="0012")],
            is_symmetric=True, position=np.array([self.x_le + slope * inboard, 0.0, 0.0]),
        )


STRAIGHT = Shape("straight wing", 3.5)
SWEPT = Shape("swept wing", 3.0, taper=0.5, sweep=30.0)


def counts(mesh: int | str) -> dict:
    """Return the panel counts of a mesh level, or those of a default analysis for the name ``DEFAULT`` [-]."""
    if mesh == DEFAULT:
        return dict(n_rings=BODY_N_RINGS, n_circ=BODY_N_CIRC, n_chord=_DEFAULT_N_CHORD,
                    n_span=SolverSettings().n_panels)
    return dict(n_rings=8 * mesh, n_circ=8 * mesh, n_chord=4 * mesh, n_span=3 * mesh)


def conditions() -> list[FlightCondition]:
    """Return the flight conditions of the sweep."""
    return [FlightCondition(V_inf=SPEED, alpha=math.radians(a), rho=DENSITY) for a in ALPHAS]


def _solver(mesh, semi_span: float, wake_length: float = WAKE_LENGTH) -> PanelSolver:
    """Return the panel solver of one mesh with the common reference values."""
    return PanelSolver(mesh, S_ref=S_REF, b_ref=2.0 * semi_span, c_ref=C_REF, backend="numba",
                       ref_point=np.array([X_REF, 0.0, 0.0]), wake_length=wake_length)


def _component_loads(solver, result, names, kinds, x_ref: float):
    """Return the component loads of a half-mesh result about the point x_ref [m] on the axis."""
    geom = solver._full_geom
    cp = np.concatenate([result.cp, result.cp]) if solver.mesh.half else result.cp
    return integrate_component_loads(
        cp, geom.area, geom.normal, geom.far_centre, solver._full_mesh.component, names, kinds, result.condition,
        solver.S_ref, solver.b_ref, solver.c_ref, np.array([x_ref, 0.0, 0.0]),
    )


def edge_counts(mesh) -> dict:
    """Return the open edges, the edges with more than two panels and the orientation conflicts [-]."""
    panels = np.asarray(mesh.panels, dtype=np.int64)
    first, second = panels.ravel(), np.roll(panels, -1, axis=1).ravel()
    used = first != second
    first, second = first[used], second[used]
    n = len(mesh.nodes)
    _, shared = np.unique(np.minimum(first, second) * n + np.maximum(first, second), return_counts=True)
    _, directed = np.unique(first * n + second, return_counts=True)
    return {"open": int(np.sum(shared == 1)), "non_manifold": int(np.sum(shared > 2)),
            "conflicts": int(np.sum(directed > 1))}


def entries_across_the_side_line(solver, operator=None) -> int:
    """Count the operator entries from a body panel above the side line to one below it, behind the wing [-]."""
    mesh, centre = solver._full_mesh, solver._full_geom.centroid
    coo = (solver._grad_op if operator is None else operator).tocoo()
    used = coo.data != 0.0
    row, col = coo.row[used] // 3, coo.col[used]
    aft = (mesh.component == 1) & (centre[:, 0] > mesh.nodes[mesh.cut_edges[0, 0], 0])
    same_side = np.sign(centre[row, 1]) == np.sign(centre[col, 1])
    return int(np.count_nonzero(aft[row] & aft[col] & same_side & (centre[row, 2] * centre[col, 2] < 0.0)))


def side_line_jump(solver, result) -> np.ndarray:
    """Return the doublet jump over the root wake strength at each edge of the side line, shape (Ne, 3).

    The columns are x of the panel centres [m], the ratio [-] from the values
    of the two panels, and the ratio [-] at the middle of the edge, from the
    panel values and their surface gradients.
    """
    mesh = solver.mesh
    panels, centre = np.asarray(mesh.panels), solver.centroids
    root = int(np.flatnonzero(np.isin(solver.wake.wake_edges[:, 2:], mesh.cut_edges[0, 0]).any(axis=1))[0])
    gradient = surface_gradient(solver._grad_op, np.concatenate([result.mu, result.mu]))
    rows = []
    for a, b in np.asarray(mesh.cut_edges)[:-1]:
        pair = np.flatnonzero(np.any(panels == a, axis=1) & np.any(panels == b, axis=1))
        pair = pair[np.argsort(centre[pair, 2])]
        middle = 0.5 * (mesh.nodes[a] + mesh.nodes[b])
        low, up = result.mu[pair]
        line_low, line_up = result.mu[pair] + np.sum(gradient[pair] * (middle - centre[pair]), axis=1)
        rows.append([centre[pair[1], 0], (up - low) / result.mu_w[root], (line_up - line_low) / result.mu_w[root]])
    return np.array(rows)


def strip_sum(mesh, strength) -> tuple[float, float]:
    """Return the induced drag [-] and the lateral integral of the strip strengths of a half mesh from a strip sum.

    The trace comes from the trailing-edge nodes of the mesh, not from the
    wake of the solver: the root strip of a wing on a body starts on the axis.
    The circulation is constant on each strip, and its jump at each node is one
    point vortex with the core of the Trefftz model (a fixed part of the
    shortest strip of the exposed wing next to the node). The wash is taken at
    the stored control point of each strip of the exposed wing, and at Gauss
    points of the part of the root strip inside the body. The second value is
    the sum of the strengths times the strip widths over the speed and the
    reference area.
    """
    edge = np.unique(np.asarray(mesh.nodes)[np.unique(mesh.wake_edges[:, 2:]), 1])
    width, gamma = np.diff(edge), np.asarray(strength, dtype=float)
    point, length, owner = edge[:-1] + np.asarray(mesh.wake_cp_frac) * width, width, np.arange(gamma.size)
    if mesh.cut_edges is not None:
        x, weight = np.polynomial.legendre.leggauss(BODY_TRACE_POINTS)
        point = np.append(0.5 * edge[0] * (x + 1.0), point)
        length = np.append(0.5 * edge[0] * weight, length)
        owner = np.append(np.zeros(x.size, dtype=int), owner)
    # The two halves have equal strength on the plane of symmetry: no vortex there.
    jump = np.append(gamma[1:], 0.0) - gamma
    core = TREFFTZ_CORE_FRACTION * np.minimum(width, np.append(width[1:], np.inf))
    right, left = point[:, None] - edge[1:], point[:, None] + edge[1:]
    wash = np.sum(jump * (right / (right**2 + core**2) - left / (left**2 + core**2)), axis=1) / (2.0 * np.pi)
    drag = 2.0 * float(np.sum(gamma[owner] * wash * length)) / (SPEED**2 * S_REF)
    return drag, 2.0 * float(np.sum(gamma[owner] * length)) / (SPEED * S_REF)


def balance_ratio(solver, result) -> float:
    """Return the near-field drag over the drag of the momentum balance with the load on the wake [-]."""
    alpha = float(result.condition.alpha)
    geom = solver._full_geom
    near = -float(np.sum(np.concatenate([result.cp, result.cp]) * geom.area * geom.normal[:, 2])) / S_REF
    # Positive lift has a negative wake strength in the sign of the solver.
    far = -2.0 * math.cos(alpha) * strip_sum(solver.mesh, result.mu_w)[1]
    return float(result.CD_pressure / (result.CDi_trefftz * math.cos(alpha) - (far - near) * math.sin(alpha)))


def measure(level: int | str, tau: float, *, shape: Shape = STRAIGHT, spacing: str | None = None,
            growth: float = JUNCTION_RING_GROWTH, wake_length: float = WAKE_LENGTH) -> dict:
    """Solve the configuration, the joined exposed wing and the body alone on one mesh level.

    The joined wing has the automatic spanwise spacing of a wing alone. For a
    swept wing this puts narrow strips at its centre kink.

    Parameters
    ----------
    level : int or str
        Mesh level k [-], or the name of the default counts (see :func:`counts`).
    tau : float
        Body radius over the semi-span of the wing [-].
    shape : Shape
        Body and wing.
    spacing : str or None
        Spanwise spacing of the exposed wing. None is the automatic rule.
    growth : float
        Largest ratio of two neighbour ring steps of the body [-].
    wake_length : float
        Wake length [m].

    Returns
    -------
    dict
        Values of the acceptance table, one list entry per angle of attack
        where a value depends on it.
    """
    n = counts(level)
    semi = RADIUS / tau
    coords = np.asarray(airfoil("0012").coords)
    half, info = _build_wing_body(shape.wing(semi), coords, shape.body(), n["n_chord"], n["n_span"], "cosine", spacing,
                                  n["n_rings"], n["n_circ"], "cosine", growth)
    conds = conditions()
    solver = _solver(half, semi, wake_length)
    results = solver.solve_conditions(conds)
    side = semi * float(info["eta_e"][0])
    joined = _solver(mesh_lifting_surface(shape.wing(semi, side), coords, n_chord=n["n_chord"], n_span=n["n_span"],
                                          half=True), semi - side, wake_length)
    joined_results = joined.solve_conditions(conds)
    alone = _solver(mesh_body(shape.body(), n_circ=n["n_circ"], half=True, _stations=info["stations"]), semi,
                    wake_length)
    alone_results = alone.solve_conditions(conds)
    _, ahead = _build_wing_body(dataclasses.replace(shape, x_le=X_LE_AHEAD).wing(semi), coords, shape.body(),
                                n["n_chord"], 1, "cosine", None, n["n_rings"], n["n_circ"], "cosine", growth)
    lift = _solver(mesh_body(shape.body(), n_circ=n["n_circ"], half=True, _stations=ahead["stations"]), semi,
                   wake_length).solve(conds[-1]).CL

    alpha = np.radians(ALPHAS)
    cl = np.array([r.CL for r in results])
    cm = np.array([r.Cm for r in results])
    cl_joined = np.array([r.CL for r in joined_results])
    names, kinds = ["Wing", "Body"], ["surface", "body"]
    x_qc = shape.x_le + 0.25 * shape.chord
    parts = [_component_loads(solver, r, names, kinds, x_qc) for r in results]
    alone_cm = [_component_loads(alone, r, ["Body"], ["body"], x_qc)[0].Cm for r in alone_results]
    pressure = 0.5 * DENSITY * SPEED**2 * S_REF
    k_wing, k_body = interference_factors(tau)
    root = (half.strip == 0) & (half.component == 0)
    jump = side_line_jump(solver, results[ALPHAS.index(4.0)])
    # Beyond one chord behind the trailing edge, with the chord at the body side.
    beyond = jump[:, 0] > half.nodes[half.cut_edges[0, 0], 0] + shape.wing(semi, side).sections[0].chord
    slope = float(np.sum(cl * alpha) / np.sum(alpha**2))
    lifting = slice(1, None)
    return {
        "level": level, "tau": tau, "shape": shape.name, "spacing": spacing or "automatic", "growth": growth,
        "n_panels": 2 * len(half.panels), "root_strip": float((info["eta_e"][1] - info["eta_e"][0]) * semi),
        "root_strip_ratio": float((info["eta_e"][1] - info["eta_e"][0]) * semi / (2.0 * math.pi * side / n["n_circ"])),
        "n_body_panels": 2 * int(np.sum(half.component == 1)), "n_rings": len(info["stations"]),
        "alpha": list(ALPHAS), "CL": cl.tolist(), "CL_joined": cl_joined.tolist(),
        "edges": edge_counts(_mirror_wing_body(half)),
        "entries_across": entries_across_the_side_line(solver),
        "entries_across_without_list": entries_across_the_side_line(solver, build_surface_gradient_operator(
            solver._full_mesh.nodes, solver._standardized_full_panels, solver._full_geom.centroid,
            solver._full_geom.normal, solver._full_geom.area, solver._full_mesh.wake_edges,
            kinds=solver._full_mesh.kind)),
        "jump_first": float(abs(jump[0, 1] - 1.0)), "jump_first_line": float(abs(jump[0, 2] - 1.0)),
        "jump_aft": float(np.max(np.abs(jump[beyond, 1] - 1.0))),
        "jump_aft_line": float(np.max(np.abs(jump[beyond, 2] - 1.0))),
        "cp_min_body": [float(np.min(r.cp[half.component == 1])) for r in results],
        "cp_min_root": [float(np.min(r.cp[root])) for r in results],
        "linearity": float(cl[4] / (4.0 * cl[1])), "linearity_joined": float(cl_joined[4] / (4.0 * cl_joined[1])),
        "deviation": float(np.max(np.abs(cl - slope * alpha)) / cl[4]),
        "pnk": k_wing + k_body,
        "pnk_error": [float(a / b / (k_wing + k_body) - 1.0) for a, b in zip(cl[lifting], cl_joined[lifting])],
        "body_share": [float(p[1].CL / b / k_body) for p, b in zip(parts[1:], cl_joined[lifting])],
        "near": [float(r.CD_pressure / r.CDi_trefftz) for r in results[1:]],
        "near_joined": [float(r.CD_pressure / r.CDi_trefftz) for r in joined_results[1:]],
        "balance": [balance_ratio(solver, r) for r in results[1:]],
        "balance_joined": [balance_ratio(joined, r) for r in joined_results[1:]],
        "CDi": [float(r.CDi_trefftz) for r in results],
        "body_axial": [float(p[1].force[0] / pressure / r.CDi_trefftz) for p, r in zip(parts[1:], results[1:])],
        "strip_sum": [float(strip_sum(half, r.mu_w)[0] / r.CDi_trefftz - 1.0) for r in results[1:]],
        "CL_alpha": float(np.polyfit(alpha, cl, 1)[0]),
        "x_np": float(X_REF - C_REF * np.polyfit(cl, cm, 1)[0]),
        "body_moment": float(np.polyfit(alpha, [p[1].Cm for p in parts], 1)[0] - np.polyfit(alpha, alone_cm, 1)[0]),
        "alone_CL": float(lift),
    }


def extrapolate(levels, values) -> tuple[float, float, float]:
    """Return the observed order, the extrapolated value and the grid convergence index [-].

    The three finest levels are used. A sequence that is not monotonic gives
    NaN values. See Celik et al. (2008) for the iteration at unequal ratios.
    """
    if len(levels) < 3:
        return math.nan, math.nan, math.nan
    h3, h2, h1 = (1.0 / k for k in levels[-3:])
    f3, f2, f1 = values[-3:]
    e21, e32 = f2 - f1, f3 - f2
    if e21 == 0.0 or e32 == 0.0 or e21 * e32 < 0.0:
        return math.nan, math.nan, math.nan
    r21, r32 = h2 / h1, h3 / h2
    order = abs(math.log(abs(e32 / e21))) / math.log(r21)
    for _ in range(200):
        shift = math.log((r21**order - 1.0) / (r32**order - 1.0))
        new = abs(math.log(abs(e32 / e21)) + shift) / math.log(r21)
        if abs(new - order) < 1e-10:
            break
        order = new
    value = f1 + (f1 - f2) / (r21**order - 1.0)
    index = 1.25 * abs((f1 - f2) / f1) / (r21**order - 1.0) if f1 else math.nan
    return order, value, index


def acceptance(rows: list[dict]) -> list[dict]:
    """Return the checks of the acceptance table with the worst measured value, the limit and the result.

    *rows* are results of :func:`measure`. A row of level 3 or finer enters
    each check of a load, level 4 or finer the checks of the doublet jump. The
    result of a check without data in *rows* is None.
    """
    fine = [r for r in rows if r["level"] >= 3]
    finer = [r for r in rows if r["level"] >= 4]
    at4, at8 = ALPHAS.index(4.0) - 1, ALPHAS.index(8.0) - 1
    checks = []

    def add(item, text, value, limit, ok, unit=""):
        checks.append({"item": item, "check": text, "value": value, "limit": limit, "unit": unit,
                       "ok": None if math.isnan(value) else bool(ok)})

    worst = max(r["entries_across"] for r in rows)
    add("1", "operator entries across the side line", worst, "0", worst == 0)
    worst = max((r["jump_first"] for r in finer), default=math.nan)
    add("2a", "jump of the panel doublets against the root wake at the first panel, level 4 and finer",
        100.0 * worst, "4", worst <= 0.04, "%")
    worst = max((r["jump_aft"] for r in finer), default=math.nan)
    add("2b", "the same beyond one chord, level 4 and finer", 100.0 * worst, "1.5", worst <= 0.015, "%")
    margin = min(r["cp_min_body"][-1] - r["cp_min_root"][-1] for r in rows)
    add("3", "body Cp minimum minus the Cp minimum of the wing root row at 8 deg", margin, ">= 0", margin >= 0.0)
    worst = max((abs(r["linearity"] - r["linearity_joined"]) for r in fine), default=math.nan)
    add("4a", "CL(8)/(4 CL(2)) against the joined exposed wing", worst, "0.002", worst <= 0.002)
    worst = max((r["deviation"] for r in fine), default=math.nan)
    add("4b", "deviation of CL from a line, 0 to 8 deg", 100.0 * worst, "0.5", worst <= 0.005, "%")
    small = [r for r in fine if r["tau"] < 0.25]
    large = [r for r in fine if r["tau"] >= 0.25]
    for item, group, limit in (("5a", small, 0.06), ("5b", large, 0.10)):
        worst = max((abs(r["pnk_error"][i]) for r in group for i in (at4, at8)), default=math.nan)
        name = "tau 0.1 to 0.2" if item == "5a" else "tau 0.3"
        add(item, f"lift ratio against PNK at 4 and 8 deg, {name}", 100.0 * worst, f"{100.0 * limit:g}",
            worst <= limit, "%")
    worst = max((abs(r["pnk_error"][at8] - r["pnk_error"][at4]) for r in fine), default=math.nan)
    add("5c", "PNK error at 8 deg minus the error at 4 deg", 100.0 * worst, "0.3", worst <= 0.003, "points")
    worst = max((abs(r["near"][i] - r["near_joined"][i]) for r in fine for i in (at4, at8)), default=math.nan)
    add("6a", "near-field over Trefftz drag minus the ratio of the joined exposed wing", worst, "0.2", worst <= 0.2)
    worst = max((abs(r["body_axial"][i]) for r in fine for i in (at4, at8)), default=math.nan)
    add("6b", "axial force of the body over CDi", worst, "0.4", worst <= 0.4)
    worst = max(abs(v) for r in rows for v in r["strip_sum"])
    add("6c", "Trefftz CDi against the independent strip sum, relative", worst, "1e-4", worst <= 1e-4)
    shifts = []
    for tau in sorted({r["tau"] for r in rows}):
        by_level = {r["level"]: r["x_np"] for r in rows if r["tau"] == tau}
        if 4 in by_level and 6 in by_level:
            shifts.append(abs(by_level[6] - by_level[4]))
    worst = max(shifts, default=math.nan)
    add("7", "change of the neutral point from level 4 to level 6", worst, "0.01", worst <= 0.01, "m")
    worst = max((r["body_moment"] for r in fine), default=math.nan)
    add("8a", "largest wing-induced body moment slope about the root quarter chord", worst, "< 0", worst < 0.0,
        "1/rad")
    sixth = [r["body_moment"] for r in fine if abs(r["tau"] - 1.0 / 6.0) < 1e-9]
    if sixth:
        add("8b", f"the same slope at tau 1/6 (range {min(sixth):.3f} to {max(sixth):.3f})", sixth[-1],
            "-0.45 to -0.20", min(sixth) >= -0.45 and max(sixth) <= -0.20, "1/rad")
    worst = max(sum(r["edges"].values()) for r in rows)
    add("9", "open edges, edges with more than two panels and orientation conflicts", worst, "0", worst == 0)
    worst = max(abs(r["alone_CL"]) for r in rows)
    add("10", "CL of the body alone at 8 deg, on the body stations of a wing ahead of its middle", worst, "1e-4",
        worst < 1e-4)
    return checks


def additional_checks(rows: list[dict]) -> list[dict]:
    """Return two sharper checks beside the acceptance table, with their worst values (level 3 and finer).

    The jump at the side line itself does not have the half-panel offset of
    the panel values. The momentum balance includes the load on the rigid wake.
    """
    fine = [r for r in rows if r["level"] >= 3]
    checked = (ALPHAS.index(4.0) - 1, ALPHAS.index(8.0) - 1)
    out = []
    for level in sorted({r["level"] for r in fine}):
        group = [r for r in fine if r["level"] == level]
        out.append({
            "level": level,
            "jump_first": max(r["jump_first_line"] for r in group),
            "jump_aft": max(r["jump_aft_line"] for r in group),
            "plain": max(abs(r["near"][i] - r["near_joined"][i]) for r in group for i in checked),
            "balance": max(abs(r["balance"][i] - r["balance_joined"][i]) for r in group for i in checked),
        })
    return out


def additional_table(rows: list[dict]) -> str:
    """Return the additional checks of each level as Markdown."""
    lines = ["| level | jump at the line, first edge / beyond one chord [%] | near / Trefftz minus the joined wing "
             "| the same with the load on the wake |", "| ---: | ---: | ---: | ---: |"]
    lines += [f"| {c['level']} | {100 * c['jump_first']:.2f} / {100 * c['jump_aft']:.2f} | {c['plain']:.3f} "
              f"| {c['balance']:.3f} |" for c in additional_checks(rows)]
    return "\n".join(lines)


def _name(tau: float) -> str:
    """Return the text of a diameter ratio."""
    return next((name for name, value in TAUS.items() if abs(value - tau) < 1e-9), f"{tau:g}")


def acceptance_table(rows: list[dict]) -> str:
    """Return the acceptance table as Markdown."""
    lines = ["| # | Check | Worst value | Limit | Result |", "| --- | --- | ---: | ---: | --- |"]
    result = {True: "pass", False: "FAIL", None: "not measured"}
    for c in acceptance(rows):
        unit = f" {c['unit']}" if c["unit"] else ""
        value = f"{c['value']:.3g}{unit}" if isinstance(c["value"], float) else f"{c['value']}{unit}"
        lines.append(f"| {c['item']} | {c['check']} | {'-' if c['ok'] is None else value} | {c['limit']}{unit} | "
                     f"{result[c['ok']]} |")
    return "\n".join(lines)


def case_table(rows: list[dict]) -> str:
    """Return the values of each case as Markdown."""
    at4, at8 = ALPHAS.index(4.0) - 1, ALPHAS.index(8.0) - 1
    lines = [
        "| r/s | level | panels | PNK error at 4 / 8 deg [%] | body part of PNK [%] | near / Trefftz at 4 / 8 deg "
        "| the same, joined wing | body axial force / CDi | CL(8)/4CL(2), joined | x_np [m] | body moment [1/rad] "
        "| jump first / aft [%] | Cp min body / root row at 8 deg |",
        "| " + " | ".join(["---"] * 13) + " |",
    ]
    for r in sorted(rows, key=lambda r: (r["tau"], r["level"])):
        lines.append(
            f"| {_name(r['tau'])} | {r['level']} | {r['n_panels']} "
            f"| {100 * r['pnk_error'][at4]:+.2f} / {100 * r['pnk_error'][at8]:+.2f} "
            f"| {100 * r['body_share'][at4]:.1f} "
            f"| {r['near'][at4]:.3f} / {r['near'][at8]:.3f} | {r['near_joined'][at4]:.3f} / {r['near_joined'][at8]:.3f} "
            f"| {r['body_axial'][at4]:+.3f} | {r['linearity']:.4f}, {r['linearity_joined']:.4f} | {r['x_np']:.4f} "
            f"| {r['body_moment']:+.3f} | {100 * r['jump_first']:.2f} / {100 * r['jump_aft']:.2f} "
            f"| {r['cp_min_body'][-1]:.2f} / {r['cp_min_root'][-1]:.2f} |"
        )
    return "\n".join(lines)


def convergence_table(rows: list[dict]) -> str:
    """Return the extrapolated values of the three finest levels as Markdown.

    A group with fewer than three levels, or with values that are not
    monotonic, has no extrapolated value. The table gives the reason.
    """
    quantities = (("x_np", "neutral point [m]", 4), ("body_moment", "body moment [1/rad]", 3),
                  ("CL_alpha", "lift slope [1/rad]", 3))
    lines = ["| r/s | Quantity | Levels | Values | Observed order | Extrapolated | Index [%] |",
             "| --- | --- | --- | --- | ---: | ---: | ---: |"]
    for tau in sorted({r["tau"] for r in rows}):
        group = sorted((r for r in rows if r["tau"] == tau), key=lambda r: r["level"])[-3:]
        levels = [r["level"] for r in group]
        for key, text, digits in quantities:
            order, value, index = extrapolate(levels, [r[key] for r in group])
            numbers = " / ".join(f"{r[key]:.{digits}f}" for r in group)
            tail = (f"{order:.2f} | {value:.{digits}f} | {100 * index:.2f}" if math.isfinite(order)
                    else f"{'needs three levels' if len(group) < 3 else 'not monotonic'} | - | -")
            lines.append(f"| {_name(tau)} | {text} | {' / '.join(map(str, levels))} | {numbers} | {tail} |")
    return "\n".join(lines)


def growth_table(levels=(4, 6), growths=(1.5, 2.0, 3.0, 1e9), tau: float = 1.0 / 6.0) -> tuple[str, list[dict]]:
    """Return the effect of the ring growth on the loads as Markdown, and its rows.

    A very large ratio gives no graded ring: the body stations follow the
    root chord directly.
    """
    at4 = ALPHAS.index(4.0) - 1
    rows = [measure(level, tau, growth=g) for level in levels for g in growths]
    lines = ["| level | growth | body panels | PNK error at 4 deg [%] | x_np [m] | body moment [1/rad] "
             "| near / Trefftz at 4 deg | CDi at 4 deg |", "| " + " | ".join(["---"] * 8) + " |"]
    for r in rows:
        name = "no grading" if r["growth"] > 1e6 else f"{r['growth']:g}"
        lines.append(f"| {r['level']} | {name} | {r['n_body_panels']} | {100 * r['pnk_error'][at4]:+.2f} "
                     f"| {r['x_np']:.4f} | {r['body_moment']:+.4f} | {r['near'][at4]:.3f} "
                     f"| {r['CDi'][at4 + 1]:.6f} |")
    return "\n".join(lines), rows


def root_strip_table(meshes=(3, 4, 6, DEFAULT), taus=("0.1", "1/6", "0.2"),
                     spacings=(None, "cosine", "half-cosine")) -> tuple[str, list[dict]]:
    """Return the effect of the width of the root strip as Markdown, and its rows.

    The rows are those of the checks 2a, 2b and 6a of the acceptance table,
    for a straight and a swept wing on the spheroid. An excess over the limit
    of the check has the mark (over). The checks 2a and 2b hold from level 4.
    """
    at4, at8 = ALPHAS.index(4.0) - 1, ALPHAS.index(8.0) - 1
    lines = [
        "| wing | r/s | mesh | spacing | root strip [mm] | root strip / body panel | jump first / aft [%] "
        "| near / Trefftz minus the joined wing at 4 / 8 deg | lift slope [1/rad] | x_np [m] |",
        "| " + " | ".join(["---"] * 10) + " |",
    ]
    rows = []

    def mark(value: float, limit: float, digits: int, checked: bool = True, scale: float = 1.0) -> str:
        """Return a value with the mark (over) above its limit."""
        return f"{scale * value:.{digits}f}" + (" (over)" if checked and abs(value) > limit else "")

    for shape in (STRAIGHT, SWEPT):
        for name in taus:
            for mesh in meshes:
                for spacing in spacings:
                    r = measure(mesh, TAUS[name], shape=shape, spacing=spacing)
                    rows.append(r)
                    fine = mesh == DEFAULT or mesh >= 4
                    gap = [r["near"][i] - r["near_joined"][i] for i in (at4, at8)]
                    lines.append(
                        f"| {shape.name} | {name} | {mesh if mesh == DEFAULT else f'level {mesh}'} | {r['spacing']} "
                        f"| {1e3 * r['root_strip']:.1f} | {r['root_strip_ratio']:.3f} "
                        f"| {mark(r['jump_first'], 0.04, 2, fine, 100.0)} / {mark(r['jump_aft'], 0.015, 2, fine, 100.0)} "
                        f"| {mark(gap[0], 0.2, 3)} / {mark(gap[1], 0.2, 3)} | {r['CL_alpha']:.4f} | {r['x_np']:.4f} |"
                    )
                    print(lines[-1], file=sys.stderr, flush=True)
    return "\n".join([*lines, "", *_shift_lines(rows)]), rows


def _shift_lines(rows: list[dict]) -> list[str]:
    """Return the change of the neutral point from level 4 to level 6 for each wing, ratio and spacing (Markdown).

    This is the check 7 of the acceptance table. A change of the automatic
    rule between the two levels would add to it.
    """
    lines = ["| wing | r/s | spacing | change of the neutral point from level 4 to level 6 [m] |", "| --- | --- | --- | ---: |"]
    x_np = {(r["shape"], r["tau"], r["spacing"], r["level"]): r["x_np"] for r in rows}
    for shape, tau, spacing, level in x_np:
        if level == 4 and (shape, tau, spacing, 6) in x_np:
            shift = x_np[shape, tau, spacing, 6] - x_np[shape, tau, spacing, 4]
            lines.append(f"| {shape} | {_name(tau)} | {spacing} | {shift:.4f}{' (over)' if abs(shift) > 0.01 else ''} |")
    return lines


def main(argv=None) -> int:
    """Run the measurement, print the tables and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--levels", type=int, nargs="+", default=list(LEVELS), help="mesh levels k")
    parser.add_argument("--taus", nargs="+", default=list(TAUS), choices=list(TAUS), help="body radius over semi-span")
    parser.add_argument("--growth-table", action="store_true", help="measure the ring grading only")
    parser.add_argument("--root-strip-table", action="store_true", help="measure the root strip of the wing only")
    parser.add_argument("--data", type=Path, help="JSON file with finished cases: read, extended and written")
    args = parser.parse_args(argv)
    if args.growth_table or args.root_strip_table:
        text, _ = growth_table() if args.growth_table else root_strip_table()
        print(text)
        return 0
    rows = json.loads(args.data.read_text()) if args.data and args.data.exists() else []
    done = {(r["level"], round(r["tau"], 9)) for r in rows}
    for level in args.levels:
        for name in args.taus:
            if (level, round(TAUS[name], 9)) in done:
                continue
            rows.append(measure(level, TAUS[name]))
            print(f"level {level}, r/s {name}: {rows[-1]['n_panels']} panels solved", file=sys.stderr, flush=True)
            if args.data:
                args.data.write_text(json.dumps(rows, indent=1))
    chosen = [r for r in rows if r["level"] in args.levels and _name(r["tau"]) in args.taus]
    print(case_table(chosen), convergence_table(chosen), acceptance_table(chosen), additional_table(chosen),
          sep="\n\n")
    return int(any(c["ok"] is False for c in acceptance(chosen)))


if __name__ == "__main__":
    raise SystemExit(main())
