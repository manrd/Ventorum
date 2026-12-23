"""Measure the wing-body junction of the 3D panel method above a level ground plane.

Run from the repository root::

    python validation/panel3d_wing_body_ground.py                 # all tables (levels 3, 4 and 6)
    python validation/panel3d_wing_body_ground.py --levels 3 4    # without the change of the centres with the mesh
    python validation/panel3d_wing_body_ground.py --data FILE     # keep the finished cases in a JSON file
    python validation/panel3d_wing_body_ground.py --write         # also write the tables of the theory page

The bodies, the wings, the mesh levels and the limits are those of
``validation/panel3d_wing_body.py`` (free air): a spheroid and a cylinder with an
elliptic nose and tail, a rectangular mid wing, and a body radius over the
semi-span of 0.1, 1/6 and 0.2. The body radius is half a chord, so a height of
0.4 chords of the body axis is not possible. The height of a case is the
clearance of the body with its axis parallel to the ground, over the chord: 1.5,
0.75 and 0.4. The moment reference point is on the body axis and keeps its height
when the angle of attack changes. The script solves the meshes with
``PanelSolver``.

Checks
------
The numbers are those of the free-air table where the check is the same, and the
letters are the checks that need a ground plane.

* A: at a height of 1000 chords the loads are those of free air with the wake
  along the free stream. The solver has no such option in free air, so the script
  builds this wake itself.
* B: no flow passes through the ground: velocity of all panels, of the wake and
  of their images at points below the aircraft.
* 1, 2a, 2b, 3, 6b, 9: as in free air, at each clearance.
* 4a, 4b: the lift is not linear near the ground, also for a wing alone. The
  thickness causes a force to the ground at zero incidence, and the body turns to
  the ground with the angle of attack. So these checks take a ground plane that is
  parallel to the body axis, and the part of the lift that is odd in the angle of
  attack. This part is linear in potential flow, as the lift in free air.
* 6a: the drag of the surface pressures over the Trefftz drag, against the joined
  exposed wing. The wake runs along the free stream, so its load has no part along
  the free stream and the two drags have the same limit. With the plane parallel to
  the body axis the free stream makes an angle with the wake. Then the wake has a
  drag, and the balance of the free-air script applies with this angle (see
  docs/theory/panel3d.md). A separate table gives this comparison for each level. It
  has no limit: it is not a flow above level ground.
* 6c: the Trefftz drag against an independent sum with the images. The flux
  through the part of the root strip inside the body comes from the stream
  function, without a quadrature.
* 7, C: neutral point and height centre at 4 deg: ``x_ref - c dCm / dCL`` for a
  small change of the angle of attack at a constant height, and for a small change
  of the height at a constant attitude (Irodov 1970; the definitions of
  ``ventorum.solvers.height_derivatives``). The check is the change from level 4 to
  level 6.
* 10: a closed body near the ground has a force to the ground, but no force along
  the free stream (d'Alembert).
* D: moment that the wing induces on the body, against the panel values of
  ``validation/body_field_panel.json`` (another mesh of the same shapes, with other
  strips behind the wing), at the panel counts of these values. The ground plane is
  parallel to the body axis.
* E: gain of the lift slope from the ground, minus that of the joined exposed wing,
  for a body that becomes smaller on the same wing.

The script computes all numbers on each run; none are typed here. With
``--write`` it writes its tables to ``docs/_panel3d_wing_body_ground.inc``. The
exit code is 1 when a check fails. A check without data in the chosen levels gives
"not measured".
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from validation import panel3d_wing_body as free  # noqa: E402
from ventorum.aero.system import freestream_direction, ground_normal  # noqa: E402
from ventorum.airfoil import airfoil  # noqa: E402
from ventorum.bodies import SlenderBody  # noqa: E402
from ventorum.core.datatypes import FlightCondition  # noqa: E402
from ventorum.panel3d.body_mesh import mesh_body  # noqa: E402
from ventorum.panel3d.images import mirror_panels_y, reflect_panels_plane  # noqa: E402
from ventorum.panel3d.junction import (  # noqa: E402
    JUNCTION_RATIO_LIMIT,
    JUNCTION_RING_GROWTH,
    _build_wing_body,
    _mirror_wing_body,
)
from ventorum.panel3d.kernels import doublet_velocity, source_velocity  # noqa: E402
from ventorum.panel3d.mesh import mesh_lifting_surface  # noqa: E402
from ventorum.panel3d.post import TREFFTZ_CORE_FRACTION  # noqa: E402

SHAPES = free.ANALYSIS_SHAPES
RATIOS = free.ANALYSIS_TAUS
LEVELS = free.LEVELS
#: Clearance [chords] of the body from the ground with its axis parallel to the ground.
CLEARANCES = (1.5, 0.75, 0.4)
#: Height [chords] that stands for free air.
FAR = 1000.0
#: Positive angles of attack [deg] of the checks 4a and 4b. The script solves the negative angles too.
ODD_ALPHAS = (2.0, 4.0, 6.0, 8.0)
#: Angle of attack [deg] of the two centres, its step [deg], and the step of the height over the clearance [-].
CENTRE_ALPHA, ALPHA_STEP, HEIGHT_STEP = 4.0, 0.5, 0.05
#: Body radius over the semi-span of one wing in the table of the lift gain, and heights of the axis [chords].
SMALL_BODIES = (0.2, 1.0 / 6.0, 0.1, 0.05)
GAIN_HEIGHTS = (1.5, 0.75)
#: Panel values of the moment that the wing induces on the body, and the level of these values in the check D.
PANEL_DATA = Path(__file__).with_name("body_field_panel.json")
PANEL_LEVEL = "medium"
#: Accepted difference of this moment: relative [-] and absolute [1/rad]. The larger one applies.
MOMENT_LIMIT = (0.05, 0.01)
#: Include file of the theory page (written by --write).
INCLUDE = ROOT / "docs" / "_panel3d_wing_body_ground.inc"
#: Accepted change of the two centres from level 4 to level 6 [m].
CENTRE_LIMIT = 0.01

_COORDS = np.asarray(airfoil("0012").coords)


def condition(alpha_deg: float, height: float | None = None) -> FlightCondition:
    """Return a condition of the free-air script, with the height of the reference point [m] or None for free air."""
    return FlightCondition(V_inf=free.SPEED, alpha=math.radians(alpha_deg), rho=free.DENSITY, h=height)


def along_the_axis(height: float) -> tuple[np.ndarray, float]:
    """Return a ground plane that is parallel to the body axis, *height* [m] below it."""
    return np.array([0.0, 0.0, 1.0]), -height


def free_air(solver, cond: FlightCondition):
    """Return the free-air result with the wake along the free stream.

    The solver sheds the wake of free air along the body axis and has no
    option for this case, so the script gives the wake direction to the
    private configuration of the solver.
    """
    direction = freestream_direction(float(cond.alpha), 0.0)
    config = solver._new_config(("ground", ("free air",), 0.0, tuple(direction)), direction, None)
    solver._ensure_direct(config, ["sym" if solver.mesh.half else "full"])
    return solver._evaluate_result(config, cond)


def solvers(level: int, tau: float, shape: free.Shape) -> dict:
    """Return the solvers of one mesh level: the wing on the body, the joined exposed wing and the body alone.

    ``ahead`` is the body alone on the ring stations of a wing ahead of its
    middle, as in the free-air script. ``half`` is the mesh of the
    configuration.
    """
    n, semi = free.counts(level), free.RADIUS / tau

    def build(wing, strips):
        return _build_wing_body(wing, _COORDS, shape.body(), n["n_chord"], strips, "cosine", None, n["n_rings"],
                                n["n_circ"], "cosine", JUNCTION_RING_GROWTH)

    half, info = build(shape.wing(semi), n["n_span"])
    side = semi * float(info["eta_e"][0])
    _, ahead = build(dataclasses.replace(shape, x_le=free.X_LE_AHEAD).wing(semi), 1)
    joined = mesh_lifting_surface(shape.wing(semi, side), _COORDS, n_chord=n["n_chord"], n_span=n["n_span"], half=True)
    return {
        "half": half, "body": free._solver(half, semi), "joined": free._solver(joined, semi - side),
        "ahead": free._solver(mesh_body(shape.body(), n_circ=n["n_circ"], half=True, _stations=ahead["stations"]), semi),
        "chord_at_the_side": shape.wing(semi, side).sections[0].chord,
    }


def flow_through_the_ground(solver, result) -> float:
    """Return the largest velocity normal to the ground over the free-stream speed [-], below a half-mesh solution.

    The points are on the ground below the wing, the body side, the root strip
    and the tail. The velocity is that of the panels, of the wake faces, of
    their mirror images and of all ground images.
    """
    config = next(c for key, c in reversed(solver._configs.items()) if key[0] == "ground" and c.unit_mu is not None)
    normal, offset = config.ground
    x, y = (v.ravel() for v in np.meshgrid(np.linspace(-2.0, 16.0, 19), [0.0, 0.3, 0.55, 1.4]))
    points = np.column_stack([x, y, (offset - normal[0] * x) / normal[2]])
    strength = np.zeros(len(config.wake.panels))
    for k, faces in enumerate(config.wake.strip_panel_indices):
        strength[faces] = result.mu_w[k]
    velocity = np.zeros_like(points)
    for mirrored in (False, True):
        for image in (False, True):
            body, wake = solver.body_verts, config.wake.panels
            if mirrored:
                body, wake = mirror_panels_y(body), mirror_panels_y(wake)
            if image:
                body, wake = (reflect_panels_plane(p, normal, offset) for p in (body, wake))
            velocity += np.einsum("ijk,j->ik", source_velocity(points, body, solver.far_ratio), result.sigma)
            velocity += np.einsum("ijk,j->ik", doublet_velocity(points, body, solver.far_ratio), result.mu)
            velocity += np.einsum("ijk,j->ik", doublet_velocity(points, wake, np.inf), strength)
    return float(np.max(np.abs(velocity @ normal))) / float(result.condition.V_inf)


def strip_sum(solver, result, normal: np.ndarray, offset: float) -> float:
    """Return the induced drag coefficient [-] of a wing on a body above the ground from a sum over its strips.

    The traces of the trailing-edge nodes are point vortices in the plane
    normal to the wake, with images left of the plane of symmetry and below the
    ground. The circulation of a strip is constant, so each node has one vortex
    of the difference of two strips, with the core of the Trefftz model. The
    wash of an exposed strip is taken at its control point. No vortex lies in
    the part of the root strip inside the body, so the flux through it is the
    difference of the stream function between the trace of the tail and the
    body side.
    """
    mesh = solver.mesh
    nodes = np.asarray(mesh.nodes)[np.unique(mesh.wake_edges[:, 2:])]
    nodes = nodes[np.argsort(nodes[:, 1])]
    trace = np.column_stack([nodes[:, 1], nodes @ normal - offset])
    tail = np.array([0.0, float(np.asarray(mesh.nodes)[mesh.cut_edges[-1, 1]] @ normal) - offset])
    gamma = np.asarray(result.mu_w, dtype=float)
    length = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    core = TREFFTZ_CORE_FRACTION * np.minimum(length, np.append(length[1:], np.inf))
    jump = gamma - np.append(gamma[1:], 0.0)
    vortices = [(level * side * jump, side * trace[1:, 0], level * trace[1:, 1])
                for level in (1.0, -1.0) for side in (1.0, -1.0)]

    def stream(point):
        """Return the stream function [m^2/s]. Its fall along a line is the flux to the upper side."""
        return sum(float(np.sum(-g / (4.0 * np.pi) * np.log((point[0] - y) ** 2 + (point[1] - z) ** 2 + core**2)))
                   for g, y, z in vortices)

    step = np.diff(trace, axis=0)
    points = trace[:-1] + np.asarray(mesh.wake_cp_frac)[:, None] * step
    flux = np.zeros(len(gamma))
    for g, y, z in vortices:
        dy, dz = points[:, :1] - y, points[:, 1:] - z
        r2 = 2.0 * np.pi * (dy**2 + dz**2 + core**2)
        flux += np.sum(g * dz / r2, axis=1) * step[:, 1] + np.sum(g * dy / r2, axis=1) * step[:, 0]
    flux[0] += stream(tail) - stream(trace[0])
    return -2.0 * float(np.sum(gamma * flux)) / (float(result.condition.V_inf) ** 2 * solver.S_ref)


def balance(solver, result, angle: float) -> float:
    """Return the surface drag over the drag of the momentum balance with the load on the wake [-].

    *angle* is the angle [rad] from the wake direction to the free stream. It
    is the angle of attack for a ground plane that is parallel to the body axis.
    """
    mesh = solver.mesh
    edge = np.unique(np.asarray(mesh.nodes)[np.unique(mesh.wake_edges[:, 2:]), 1])
    width = np.diff(edge)
    if mesh.cut_edges is not None:
        width[0] += edge[0]
    surface = result.CL * math.cos(angle) + result.CD_pressure * math.sin(angle)
    # Positive lift has a negative wake strength in the sign of the solver.
    strips = -4.0 * math.cos(angle) * float(np.sum(result.mu_w * width)) / (result.condition.V_inf * solver.S_ref)
    drag = result.CDi_trefftz * math.cos(angle) - (strips - surface) * math.sin(angle)
    return float(result.CD_pressure / drag)


def lowest_point(solver, alpha: float, height: float) -> float:
    """Return the smallest clearance [m] of a mesh whose reference point is *height* [m] above the ground."""
    normal = ground_normal(alpha)
    return float(np.min(solver._full_mesh.nodes @ normal)) - float(solver.ref_point @ normal) + height


def centres(solver, height: float) -> tuple[float, float]:
    """Return the neutral point and the height centre [m], from central differences at a height of the axis [m]."""
    step = HEIGHT_STEP * lowest_point(solver, math.radians(CENTRE_ALPHA), height)
    pairs = [[condition(CENTRE_ALPHA + s * ALPHA_STEP, height) for s in (1.0, -1.0)],
             [condition(CENTRE_ALPHA, height + s * step) for s in (1.0, -1.0)]]
    up, down, high, low = solver.solve_conditions([*pairs[0], *pairs[1]])
    return tuple(float(free.X_REF - free.C_REF * (a.Cm - b.Cm) / (a.CL - b.CL)) for a, b in ((up, down), (high, low)))


def measure(level: int, tau: float, shape: free.Shape) -> list[dict]:
    """Solve one configuration, its joined exposed wing and its body alone at each clearance.

    Parameters
    ----------
    level : int
        Mesh level k of the free-air script [-].
    tau : float
        Body radius over the semi-span of the wing [-].
    shape : validation.panel3d_wing_body.Shape
        Body and wing.

    Returns
    -------
    list of dict
        One row of values per clearance. A list over the angles of attack has
        the values at 2, 4, 6 and 8 deg.
    """
    case = solvers(level, tau, shape)
    half, body, joined = case["half"], case["body"], case["joined"]
    pressure = 0.5 * free.DENSITY * free.SPEED**2 * free.S_REF
    wing_body = [free_air(body, condition(a)) for a in (4.0, 8.0)]
    wing = [free_air(joined, condition(a)) for a in (4.0, 8.0)]
    far = [body.solve(condition(a, FAR * free.C_REF)) for a in (4.0, 8.0)]
    names = ("CL", "Cm", "CDi_trefftz")
    far_error = max(abs(getattr(a, n) / getattr(b, n) - 1.0) for a, b in zip(far, wing_body) for n in names)
    is_body, root = half.component == 1, (half.strip == 0) & (half.component == 0)
    common = {
        "level": level, "tau": tau, "shape": shape.name, "n_panels": 2 * len(half.panels), "far_error": far_error,
        "edges": free.edge_counts(_mirror_wing_body(half)), "entries_across": free.entries_across_the_side_line(body),
    }
    rows = []
    for clearance in CLEARANCES:
        height = clearance * free.C_REF + free.RADIUS
        sweep = [condition(a, height) for a in free.ALPHAS]
        results = body.solve_conditions(sweep)
        through = flow_through_the_ground(body, results[-1])
        joined_results = joined.solve_conditions(sweep)
        jump = free.side_line_jump(body, results[free.ALPHAS.index(4.0)])
        beyond = jump[:, 0] > half.nodes[half.cut_edges[0, 0], 0] + case["chord_at_the_side"]
        sums = []
        for r in results[1:]:
            normal = ground_normal(float(r.condition.alpha))
            offset = float(body.ref_point @ normal) - height
            sums.append(strip_sum(body, r, normal, offset) / r.CDi_trefftz - 1.0)
        axial = [free._component_loads(body, r, ["Wing", "Body"], ["surface", "body"], free.X_REF)[1].force[0]
                 / pressure / r.CDi_trefftz for r in results[1:]]
        # The ground plane along the body axis: one configuration for all angles of attack.
        angles = [*(-a for a in ODD_ALPHAS), *ODD_ALPHAS]
        plane = along_the_axis(height)
        fixed = {name: s.solve_conditions([condition(a) for a in angles], grounds=[plane] * len(angles))
                 for name, s in (("body", body), ("joined", joined))}
        alpha = np.radians(ODD_ALPHAS)
        linear, deviation = {}, {}
        for name, values in fixed.items():
            cl = np.array([r.CL for r in values])
            odd = 0.5 * (cl[len(alpha):] - cl[:len(alpha)])
            slope = float(np.sum(odd * alpha) / np.sum(alpha**2))
            linear[name] = float(odd[-1] / (ODD_ALPHAS[-1] / ODD_ALPHAS[0] * odd[0]))
            deviation[name] = float(np.max(np.abs(odd - slope * alpha)) / odd[-1])
        neutral, high = centres(body, height)
        joined_neutral, joined_high = centres(joined, height)
        lift, joined_lift = (np.array([r.CL for r in q]) for q in (results, joined_results))
        alone = case["ahead"].solve(sweep[-1])
        rows.append(common | {
            "clearance": clearance, "height": height, "through": through,
            "smallest_clearance": [lowest_point(body, float(c.alpha), height) for c in sweep],
            "jump_first": float(abs(jump[0, 1] - 1.0)), "jump_aft": float(np.max(np.abs(jump[beyond, 1] - 1.0))),
            "cp_min_body": float(np.min(results[-1].cp[is_body])), "cp_min_root": float(np.min(results[-1].cp[root])),
            "linearity": linear["body"], "linearity_joined": linear["joined"], "deviation": deviation["body"],
            "near": [float(r.CD_pressure / r.CDi_trefftz) for r in results[1:]],
            "near_joined": [float(r.CD_pressure / r.CDi_trefftz) for r in joined_results[1:]],
            "balance": [balance(body, r, float(r.condition.alpha)) for r in fixed["body"][len(alpha):]],
            "balance_joined": [balance(joined, r, float(r.condition.alpha)) for r in fixed["joined"][len(alpha):]],
            "body_axial": [float(v) for v in axial], "strip_sum": [float(v) for v in sums],
            "CL": lift.tolist(), "CL_joined": joined_lift.tolist(),
            "gain": float(lift[2] / wing_body[0].CL), "gain_joined": float(joined_lift[2] / wing[0].CL),
            "alone_CL": float(alone.CL), "alone_CD": float(alone.CD_pressure),
            "x_np": neutral, "x_h": high, "x_np_joined": joined_neutral, "x_h_joined": joined_high,
        })
    return rows


def induced_moments(level: str = PANEL_LEVEL) -> list[dict]:
    """Return the moment that the wing induces on the body near the ground, beside the stored panel values.

    The cases are the layouts in ground effect of ``body_field_panel.json``
    with a body radius that an analysis accepts. The mesh has the panel counts
    of the stored values and their cosine strips. The slope is the central
    difference between -3 and 3 deg, about the quarter chord, of the load on
    the body with the wing minus the load on the body alone [1/rad].
    """
    data = json.loads(PANEL_DATA.read_text(encoding="utf-8"))
    counts = data["mesh_levels"][level]
    index = list(data["mesh_levels"]).index(level)
    layouts = [dict(zip(data["columns"], case, strict=True)) for case in data["cases"]]
    layouts = [q for q in layouts if q["ground_distance_m"] is not None
               and q["half_width_m"] <= JUNCTION_RATIO_LIMIT * q["semi_span_m"] * (1.0 + 1e-9)]
    out, meshes = [], {}
    for q in layouts:
        radius, semi, chord = q["half_width_m"], q["semi_span_m"], q["root_chord_m"]
        nose, tail = q["nose_m"], q["tail_m"]
        key = nose, tail, radius, semi, chord
        around = 4 * counts["panels per quarter of the body circumference"]
        point = np.array([0.25 * chord, 0.0, 0.0])
        if key not in meshes:
            shape = free.Shape("layout", x_le=0.0, chord=chord)
            size = [0.0, 2.0 * radius, 0.0]
            skin = SlenderBody(name="Body", x=[nose, 0.5 * (nose + tail), tail], width=size, height=size,
                               profile="spheroid")
            half, info = _build_wing_body(
                shape.wing(semi), _COORDS, skin, counts["chordwise panels per wing side"],
                counts["spanwise panels per half wing"], "cosine", "cosine", 32, around, "cosine", JUNCTION_RING_GROWTH)
            alone = mesh_body(skin, n_circ=around, half=True, _stations=info["stations"])
            options = dict(S_ref=2.0 * semi * chord, b_ref=2.0 * semi, c_ref=chord, ref_point=point, backend="numba",
                           wake_length=60.0 * chord, ground_solver="direct")
            meshes[key] = [free.PanelSolver(mesh, **options) for mesh in (half, alone)]
        moment = []
        for solver, names in zip(meshes[key], (["Wing", "Body"], ["Body"])):
            kinds = ["surface" if name == "Wing" else "body" for name in names]
            low, high = solver.solve_conditions([condition(-3.0), condition(3.0)],
                                                grounds=[along_the_axis(q["ground_distance_m"])] * 2)
            low, high = (free._component_loads(solver, r, names, kinds, point[0])[-1].Cm for r in (low, high))
            moment.append((high - low) / math.radians(6.0))
        out.append({"ratio": radius / semi, "ahead": (point[0] - nose) / (tail - nose),
                    "height": q["ground_distance_m"] / chord, "clearance": (q["ground_distance_m"] - radius) / chord,
                    "value": moment[0] - moment[1], "stored": q["Cm_coarse_medium_fine"][index]})
    return out


def lift_gains(level: int = 4) -> list[dict]:
    """Return the gain of the lift slope from the ground for a body that becomes smaller on one wing.

    The wing has a semi-span of 3 m and a chord of 1 m, and the spheroid a
    length of 8 m. The slope is the difference between 4 and -4 deg with the
    ground plane parallel to the body axis, over the same slope in free air. The
    row also has the ratio of the lift at 4 deg at a constant height of the
    axis, which includes the force to the ground from the thickness.
    """
    semi, n = 3.0, free.counts(level)
    out = []
    for ratio in SMALL_BODIES:
        size = [0.0, 2.0 * ratio * semi, 0.0]
        skin = SlenderBody(name="Body", x=[0.0, 0.5 * free.LENGTH, free.LENGTH], width=size, height=size,
                           profile="spheroid")
        half, info = _build_wing_body(free.STRAIGHT.wing(semi), _COORDS, skin, n["n_chord"], n["n_span"], "cosine", None,
                                      n["n_rings"], n["n_circ"], "cosine", JUNCTION_RING_GROWTH)
        side = semi * float(info["eta_e"][0])
        joined = mesh_lifting_surface(free.STRAIGHT.wing(semi, side), _COORDS, n_chord=n["n_chord"], n_span=n["n_span"],
                                      half=True)
        pair = free._solver(half, semi), free._solver(joined, semi - side)
        for height in GAIN_HEIGHTS:
            slope, lift = [], []
            for solver in pair:
                up, down = solver.solve_conditions([condition(4.0), condition(-4.0)], grounds=[along_the_axis(height)] * 2)
                slope.append((up.CL - down.CL) / (2.0 * solver.solve(condition(4.0)).CL))
                lift.append(solver.solve(condition(4.0, height)).CL / free_air(solver, condition(4.0)).CL)
            out.append({"ratio": ratio, "height": height, "level": level, "slope": slope, "lift": lift})
    return out


def acceptance(rows: list[dict], moments: list[dict] | None = None, gains: list[dict] | None = None) -> list[dict]:
    """Return the checks of one shape with the worst measured value, the limit and the result.

    *rows* are results of :func:`measure`. A row of level 3 or finer enters
    each check of a load, level 4 or finer the checks of the doublet jump. The
    result of a check without data is None. The checks D and E do not depend on
    the shape: they enter when *moments* and *gains* are given.
    """
    fine = [r for r in rows if r["level"] >= 3]
    finer = [r for r in rows if r["level"] >= 4]
    at4, at8 = free.ALPHAS.index(4.0) - 1, free.ALPHAS.index(8.0) - 1
    checks = []

    def add(item, text, value, limit, ok, unit=""):
        checks.append({"item": item, "check": text, "value": value, "limit": limit, "unit": unit,
                       "ok": None if math.isnan(value) else bool(ok)})

    def worst(group, key):
        """Return the largest value of a function of the rows, or NaN without a row."""
        return max((key(r) for r in group), default=math.nan)

    value = worst(fine, lambda r: r["far_error"])
    add("A", "CL, Cm and CDi at a height of 1000 chords against free air with the same wake, relative", value, "1e-4",
        value <= 1e-4)
    value = worst(rows, lambda r: r["through"])
    add("B", "velocity through the ground over the free-stream speed, at 8 deg", value, "1e-10", value <= 1e-10)
    value = worst(rows, lambda r: r["entries_across"])
    add("1", "operator entries across the side line", value, "0", value == 0)
    value = worst(finer, lambda r: r["jump_first"])
    add("2a", "jump of the panel doublets against the root wake at the first panel, level 4 and finer", 100.0 * value,
        "4", value <= 0.04, "%")
    value = worst(finer, lambda r: r["jump_aft"])
    add("2b", "the same beyond one chord, level 4 and finer", 100.0 * value, "1.5", value <= 0.015, "%")
    value = -worst(rows, lambda r: r["cp_min_root"] - r["cp_min_body"])
    add("3", "body Cp minimum minus the Cp minimum of the wing root row at 8 deg", value, ">= 0", value >= 0.0)
    value = worst(fine, lambda r: abs(r["linearity"] - r["linearity_joined"]))
    add("4a", "odd part of the lift: CL(8)/(4 CL(2)) against the joined exposed wing", value, "0.002", value <= 0.002)
    value = worst(fine, lambda r: r["deviation"])
    add("4b", "odd part of the lift: deviation from a line, 2 to 8 deg", 100.0 * value, "0.5", value <= 0.005, "%")
    value = worst(fine, lambda r: max(abs(r["near"][i] - r["near_joined"][i]) for i in (at4, at8)))
    add("6a", "near-field over Trefftz drag minus the ratio of the joined exposed wing", value, "0.2", value <= 0.2)
    value = worst(fine, lambda r: max(abs(r["body_axial"][i]) for i in (at4, at8)))
    add("6b", "axial force of the body over CDi", value, "0.4", value <= 0.4)
    value = worst(rows, lambda r: max(abs(v) for v in r["strip_sum"]))
    add("6c", "Trefftz CDi against the independent strip sum with the images, relative", value, "1e-4", value <= 1e-4)
    shifts = centre_shifts(rows)
    for item, key, name in (("7", "x_np", "neutral point"), ("C", "x_h", "height centre")):
        value = worst(shifts, lambda s, key=key: abs(s[key]))
        add(item, f"change of the {name} from level 4 to level 6", value, f"{CENTRE_LIMIT:g}", value <= CENTRE_LIMIT, "m")
    value = worst(rows, lambda r: sum(r["edges"].values()))
    add("9", "open edges, edges with more than two panels and orientation conflicts", value, "0", value == 0)
    value = worst(fine, lambda r: abs(r["alone_CD"]))
    add("10", "force of the body alone along the free stream at 8 deg, over q S", value, "1e-4", value < 1e-4)
    if moments is not None:
        value = worst(moments, lambda m: abs(m["value"] - m["stored"]))
        limit = {id(m): max(MOMENT_LIMIT[0] * abs(m["stored"]), MOMENT_LIMIT[1]) for m in moments}
        add("D", "moment that the wing induces on the body, against the stored panel values", value,
            f"{MOMENT_LIMIT[1]:g} or {100 * MOMENT_LIMIT[0]:g} %",
            all(abs(m["value"] - m["stored"]) <= limit[id(m)] for m in moments), "1/rad")
    if gains is not None:
        falls = [gain_falls([g for g in gains if g["height"] == h]) for h in GAIN_HEIGHTS]
        value = worst([g for g in gains if g["ratio"] == min(SMALL_BODIES)], lambda g: g["slope"][0] - g["slope"][1])
        add("E", "gain of the lift slope minus the gain of the joined wing, at the smallest body", value,
            "falls faster than r/s", all(falls))
    return checks


def gain_falls(gains: list[dict]) -> bool:
    """Return True when the difference of the lift gain falls faster than the body radius: it is zero without a body."""
    ordered = sorted(gains, key=lambda g: -g["ratio"])
    part = [(g["slope"][0] - g["slope"][1]) / g["ratio"] for g in ordered]
    return all(b < a for a, b in zip(part, part[1:])) and part[-1] > 0.0


def centre_shifts(rows: list[dict]) -> list[dict]:
    """Return the change of the two centres [m] from level 4 to level 6 for each ratio and clearance."""
    found = {(r["tau"], r["clearance"], r["level"]): r for r in rows}
    return [{"tau": tau, "clearance": clearance,
             **{key: found[tau, clearance, 6][key] - r[key] for key in ("x_np", "x_h", "x_np_joined", "x_h_joined")}}
            for (tau, clearance, level), r in found.items() if level == 4 and (tau, clearance, 6) in found]


def acceptance_table(groups: list[tuple[str, list[dict]]], moments=None, gains=None) -> str:
    """Return the checks of each shape as one Markdown table. A value outside its limit has the mark (over)."""
    lines = [f"| # | Check | {' | '.join(name for name, _ in groups)} | Limit | Result |",
             f"| --- | --- | {' | '.join('---:' for _ in groups)} | ---: | --- |"]
    for checks in zip(*(acceptance(rows, moments, gains) for _, rows in groups)):
        unit = f" {checks[0]['unit']}" if checks[0]["unit"] else ""
        values = [free._value_text(c) + (" (over)" if c["ok"] is False else "") for c in checks]
        measured = [c["ok"] for c in checks if c["ok"] is not None]
        result = "not measured" if not measured else "pass" if all(measured) else "FAIL"
        lines.append(f"| {checks[0]['item']} | {checks[0]['check']} | {' | '.join(values)} | {checks[0]['limit']}{unit} "
                     f"| {result} |")
    return "\n".join(lines)


def case_table(rows: list[dict]) -> str:
    """Return the values of each case as Markdown."""
    at4, at8 = free.ALPHAS.index(4.0) - 1, free.ALPHAS.index(8.0) - 1
    lines = ["| r/s | clearance [chords] | level | lift gain at 4 deg, joined wing | near / Trefftz minus the joined wing at "
             "4 / 8 deg | jump first / aft [%] | body axial force / CDi at 4 / 8 deg | CL at 0 deg, joined wing "
             "| CL(8)/(4 CL(2)) at a constant height, joined wing | smallest clearance at 8 deg [m] |",
             "| " + " | ".join(["---"] * 10) + " |"]
    for r in sorted(rows, key=lambda r: (r["tau"], -r["clearance"], r["level"])):
        gap = [r["near"][i] - r["near_joined"][i] for i in (at4, at8)]
        lift, joined = r["CL"], r["CL_joined"]
        lines.append(
            f"| {free._name(r['tau'])} | {r['clearance']:g} | {r['level']} | {r['gain']:.4f}, {r['gain_joined']:.4f} "
            f"| {gap[0]:+.3f} / {gap[1]:+.3f} | {100 * r['jump_first']:.2f} / {100 * r['jump_aft']:.2f} "
            f"| {r['body_axial'][at4]:+.3f} / {r['body_axial'][at8]:+.3f} | {lift[0]:+.4f}, {joined[0]:+.4f} "
            f"| {lift[4] / (4 * lift[1]):.4f}, {joined[4] / (4 * joined[1]):.4f} | {r['smallest_clearance'][-1]:.3f} |")
    return "\n".join(lines)


def balance_table(rows: list[dict]) -> str:
    """Return the drag comparison of each level as Markdown: the largest values of all cases at 4 and 8 deg.

    The second and the third column have the ground plane parallel to the
    body axis, where the wake has a drag.
    """
    checked = (free.ALPHAS.index(4.0) - 1, free.ALPHAS.index(8.0) - 1)
    lines = ["| level | near / Trefftz minus the joined wing, wake along the free stream | plane along the body axis, "
             "with the load on the wake |", "| ---: | ---: | ---: |"]
    for level in sorted({r["level"] for r in rows}):
        group = [r for r in rows if r["level"] == level]
        plain, loaded = (max(abs(r[key][i] - r[f"{key}_joined"][i]) for r in group for i in checked)
                         for key in ("near", "balance"))
        lines.append(f"| {level} | {plain:.3f} | {loaded:.3f} |")
    return "\n".join(lines)


def centre_table(rows: list[dict]) -> str:
    """Return the two centres of each ratio and clearance, with their change between the levels, as Markdown."""
    lines = ["| r/s | clearance [chords] | centre | levels | wing on the body [m] | joined exposed wing [m] "
             "| change from level 4 to level 6 [m] |", "| " + " | ".join(["---"] * 7) + " |"]
    shifts = {(s["tau"], s["clearance"]): s for s in centre_shifts(rows)}
    for tau in sorted({r["tau"] for r in rows}):
        for clearance in CLEARANCES:
            group = sorted((r for r in rows if (r["tau"], r["clearance"]) == (tau, clearance)), key=lambda r: r["level"])
            for key, name in (("x_np", "neutral point"), ("x_h", "height centre")):
                shift = shifts.get((tau, clearance), {}).get(key, math.nan)
                texts = [" / ".join(f"{r[column]:.4f}" for r in group) for column in (key, f"{key}_joined")]
                change = "-" if math.isnan(shift) else f"{shift:+.4f}" + (" (over)" if abs(shift) > CENTRE_LIMIT else "")
                lines.append(f"| {free._name(tau)} | {clearance:g} | {name} | {' / '.join(str(r['level']) for r in group)} "
                             f"| {texts[0]} | {texts[1]} | {change} |")
    return "\n".join(lines)


def moment_table(moments: list[dict]) -> str:
    """Return the moment that the wing induces on the body beside the stored values as Markdown."""
    lines = ["| r/s | body length ahead of the quarter chord [%] | height of the axis [chords] | clearance [chords] "
             "| moment [1/rad] | stored value [1/rad] | difference [1/rad] |", "| " + " | ".join(["---:"] * 7) + " |"]
    lines += [f"| {free._name(m['ratio'])} | {100 * m['ahead']:.0f} | {m['height']:g} | {m['clearance']:g} "
              f"| {m['value']:+.4f} | {m['stored']:+.4f} | {m['value'] - m['stored']:+.4f} |" for m in moments]
    return "\n".join(lines)


def gain_table(gains: list[dict]) -> str:
    """Return the lift gain for a body that becomes smaller on one wing as Markdown."""
    lines = ["| height of the axis [chords] | r/s | gain of the lift slope | joined exposed wing | difference "
             "| lift at 4 deg over free air | joined exposed wing | difference |", "| " + " | ".join(["---:"] * 8) + " |"]
    for g in sorted(gains, key=lambda g: (-g["height"], -g["ratio"])):
        (a, b), (c, d) = g["slope"], g["lift"]
        ratio = free._name(g["ratio"])
        lines.append(f"| {g['height']:g} | {ratio} | {a:.4f} | {b:.4f} | {a - b:+.4f} | {c:.4f} | {d:.4f} | {c - d:+.4f} |")
    return "\n".join(lines)


def include_text(measured: dict, day: str) -> str:
    """Return the text of the include file of the theory page."""
    groups, moments, gains = (measured[key] for key in ("groups", "moments", "gains"))
    failed = failures(measured)
    names = f"The check {failed[0]} is" if len(failed) == 1 else f"The checks {', '.join(failed)} are"
    result = "Every measured check passes." if not failed else f"{names} outside the limit."
    levels = free._levels_text({r["level"] for _, rows in groups for r in rows})
    parts = {
        "wing-body-ground-acceptance": f"Measured on {day} at the {levels}. {result}\n\n"
                                       f"{acceptance_table(groups, moments, gains)}",
        "wing-body-ground-centres": "\n\n".join(f"{name[0].upper()}{name[1:]}:\n\n{centre_table(rows)}"
                                                 for name, rows in groups),
        "wing-body-ground-gain": gain_table(gains),
    }
    blocks = ["<!-- Generated by validation/panel3d_wing_body_ground.py. -->"]
    blocks += [f"<!-- {key}:start -->\n{body}\n<!-- {key}:end -->" for key, body in parts.items()]
    return "\n\n".join(blocks) + "\n"


def _solved(levels: list[int], ratios: list[str], data: Path | None) -> dict:
    """Return all measured data. Finished cases come from the JSON file *data*, which the function extends."""
    store = json.loads(data.read_text()) if data and data.exists() else {}
    store.setdefault("rows", [])

    def save() -> None:
        if data:
            data.write_text(json.dumps(store, indent=1))

    for shape in SHAPES.values():
        for level in levels:
            for name in ratios:
                tau = free.TAUS[name]
                if any((r["shape"], r["level"], round(r["tau"], 9)) == (shape.name, level, round(tau, 9))
                       for r in store["rows"]):
                    continue
                store["rows"] += measure(level, tau, shape)
                print(f"{shape.name}, level {level}, r/s {name}: solved at {len(CLEARANCES)} clearances", file=sys.stderr,
                      flush=True)
                save()
    for key, function in (("moments", induced_moments), ("gains", lift_gains)):
        if key not in store:
            store[key] = function()
            save()
    chosen = {round(free.TAUS[name], 9) for name in ratios}
    rows = [r for r in store["rows"] if r["level"] in levels and round(r["tau"], 9) in chosen]
    return {"moments": store["moments"], "gains": store["gains"],
            "groups": [(title, [r for r in rows if r["shape"] == shape.name]) for title, shape in SHAPES.items()]}


def failures(measured: dict) -> list[str]:
    """Return the items of the failed checks, over all shapes."""
    checks = [c for _, rows in measured["groups"] for c in acceptance(rows, measured["moments"], measured["gains"])]
    return sorted({c["item"] for c in checks if c["ok"] is False})


def main(argv=None) -> int:
    """Run the measurement, print the tables and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--levels", type=int, nargs="+", default=list(LEVELS), help="mesh levels k")
    parser.add_argument("--taus", nargs="+", choices=list(RATIOS), default=list(RATIOS), help="body radius over semi-span")
    parser.add_argument("--data", type=Path, help="JSON file with finished cases: read, extended and written")
    parser.add_argument("--write", action="store_true", help="write docs/_panel3d_wing_body_ground.inc")
    args = parser.parse_args(argv)
    if args.write and (set(args.levels) != set(LEVELS) or set(args.taus) != set(RATIOS)):
        parser.error("--write needs the default levels and all ratios.")
    measured = _solved(args.levels, args.taus, args.data)
    for name, rows in measured["groups"]:
        print(f"## {name}", case_table(rows), balance_table(rows), centre_table(rows), sep="\n\n", end="\n\n")
    print("## moment on the body", moment_table(measured["moments"]), "## lift gain", gain_table(measured["gains"]),
          "## acceptance", acceptance_table(measured["groups"], measured["moments"], measured["gains"]), sep="\n\n")
    if args.write:
        INCLUDE.write_text(include_text(measured, date.today().isoformat()), encoding="utf-8", newline="\n")
    return int(bool(failures(measured)))


if __name__ == "__main__":
    raise SystemExit(main())
