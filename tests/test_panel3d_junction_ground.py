"""Tests of a wing on a body above a level ground plane in the 3D panel solver.

The mesh tests are in test_panel3d_junction_mesh.py, and the tests in free air
are in test_panel3d_junction.py. In ground effect the wake runs along the free
stream. The root strip follows the side of the body to its tail and leaves the
tail along the free stream.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from test_panel3d_junction import _condition, _forward_swept_edge_wing, _gpu_solver, _root_strips, _solver
from test_panel3d_junction_mesh import _RADIUS, _body, _coords, _highly_swept_wing, _mesh, _swept_wing, _wing

from ventorum.aero.system import GroundPlane, freestream_direction, ground_normal
from ventorum.core.datatypes import WingSection
from ventorum.core.errors import GroundStrikeError, InputError, ValidityError
from ventorum.panel3d.images import mirror_panels_y, reflect_panels_plane
from ventorum.panel3d.kernels import doublet_potential, doublet_velocity, source_velocity
from ventorum.panel3d.mesh import PanelMesh, mesh_lifting_surface
from ventorum.panel3d.wake import build_wake


def _twisted_wing():
    """Return a wing with a twist that starts at the body side: the root wake strip is not flat in free air too."""
    return _wing(sections=[WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                           WingSection(y_frac=0.17, chord=1.0, shape="0012"),
                           WingSection(y_frac=1.0, chord=1.0, twist=-0.1, shape="0012")])


_SHAPES = {"rectangular": _wing, "swept": _swept_wing, "forward edge": _forward_swept_edge_wing,
           "swept behind the tail": lambda: _highly_swept_wing(x_le=4.5), "twisted": _twisted_wing}


def _tilted_wake(solver, alpha_deg: float, n_wake: int = 1):
    """Return the wake of the solved mesh along the free stream at an angle of attack [deg]."""
    mesh = solver.mesh
    return build_wake(mesh.nodes, solver.standardized_panels, mesh.wake_edges, solver.normals,
                      wake_length=solver.wake_length, n_wake=n_wake, cp_frac=mesh.wake_cp_frac, cut_edges=mesh.cut_edges,
                      wake_dir=freestream_direction(np.radians(alpha_deg), 0.0))


def _root_faces(solver, wake) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return for each root strip its faces [m], the points of the jump line [m] and the outboard node [m]."""
    after = dict(np.asarray(solver.mesh.cut_edges).tolist())
    nodes = np.asarray(solver.mesh.nodes)
    out = []
    for k, _ in _root_strips(solver):
        na, nb = wake.wake_edges[k, 2:].tolist()
        line, other = ([na], nb) if na in after else ([nb], na)
        while line[-1] in after:
            line.append(after[line[-1]])
        out.append((np.asarray(wake.panels)[wake.strip_panel_indices[k]], nodes[line], nodes[other]))
    return out


def _corner(point) -> tuple:
    """Return a hashable corner without the last digits [m]."""
    return tuple(np.round(point, 9) + 0.0)


def _free_air(solver, condition):
    """Return the result of a free-air solve with the wake along the free stream (no public option)."""
    direction = freestream_direction(float(condition.alpha), 0.0)
    config = solver._new_config(("ground", ("free air",), 0.0, tuple(direction)), direction, None)
    solver._ensure_direct(config, ["sym" if solver.mesh.half else "full"])
    return solver._evaluate_result(config, condition)


def _assert_same_loads(a, b, rel: float) -> None:
    """Compare the totals with a tolerance that follows the lift, and the wake strengths and pressures."""
    for name in ("CL", "Cm", "CD_pressure", "CDi_trefftz"):
        assert getattr(a, name) == pytest.approx(getattr(b, name), rel=rel, abs=rel * abs(b.CL)), name
    n = min(len(a.mu_w), len(b.mu_w))
    np.testing.assert_allclose(a.mu_w[:n], b.mu_w[:n], rtol=0.0, atol=rel * np.max(np.abs(b.mu_w)))
    n = min(len(a.cp), len(b.cp))
    np.testing.assert_allclose(a.cp[:n], b.cp[:n], rtol=0.0, atol=1e2 * rel * np.max(np.abs(b.cp)))


# --------------------------------------------------------------------------
# Path of the root wake strip
# --------------------------------------------------------------------------

@pytest.mark.parametrize("alpha_deg", [-6.0, 0.0, 8.0])
@pytest.mark.parametrize("shape", list(_SHAPES))
def test_root_strip_joins_the_body_side_and_the_next_strip_without_a_gap(shape, alpha_deg):
    """Each inner edge is on two faces. The border is the trailing edge, the body side, two straight lines and the end."""
    solver = _solver(_mesh(_SHAPES[shape](), half=False))
    direction = freestream_direction(np.radians(alpha_deg), 0.0)
    wake = _tilted_wake(solver, alpha_deg, n_wake=3)
    strips = _root_faces(solver, wake)
    assert len(strips) == 2
    for faces, line, outer in strips:
        count: dict = {}
        for face in faces:
            loop = [_corner(p) for p in face]
            loop = [p for i, p in enumerate(loop) if p != loop[i - 1]]
            assert len(loop) in (3, 4)
            if len(loop) == 4:   # Only a flat face can have four corners: the kernels project it on a plane.
                a, b, c, d = face
                volume = abs(np.dot(np.cross(b - a, c - a), d - a))
                assert volume < 1e-9 * np.linalg.norm(b - a) * np.linalg.norm(c - a) * np.linalg.norm(d - a)
            for a, b in zip(loop, loop[1:] + loop[:1]):
                count[frozenset((a, b))] = count.get(frozenset((a, b)), 0) + 1
        assert max(count.values()) == 2
        border = [np.array([*edge]) for edge, n in count.items() if n == 1]
        side = {frozenset((_corner(a), _corner(b))) for a, b in zip(line[:-1], line[1:])}
        assert side <= {edge for edge, n in count.items() if n == 1}

        def on_the_line(edge, start, direction=direction):
            """Return True when both ends of an edge are on the line from *start* along the wake direction."""
            away = edge - start
            return np.all(np.linalg.norm(away - np.outer(away @ direction, direction), axis=1) < 1e-7)

        rest = [e for e in border if frozenset(map(tuple, e)) not in side
                and not on_the_line(e, outer) and not on_the_line(e, line[-1])]
        # The trailing edge of the strip and its end far downstream.
        assert len(rest) == 2
        assert sum(frozenset(map(tuple, e)) == frozenset((_corner(line[0]), _corner(outer))) for e in rest) == 1
        assert min(np.min((e - line[0]) @ direction) for e in rest if (e[0] - line[0]) @ direction > 10.0) > 49.0


def _samples(faces) -> np.ndarray:
    """Return points [m] on each face, with rows very near to each edge of its two triangles."""
    away, along = np.array([0.0, 1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 0.6, 1.0]), np.linspace(0.0, 1.0, 9)
    s, t = (v.ravel() for v in np.meshgrid(away, along))
    weight = np.column_stack([(1.0 - s) * (1.0 - t), (1.0 - s) * t, s])
    triangles = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
    corners = np.concatenate([np.roll(triangles, k, axis=1) for k in range(3)])
    return np.einsum("gk,fkd->fgd", weight, corners).reshape(-1, 3)


@pytest.mark.parametrize("alpha_deg", [-8.0, -0.2, 0.0, 3.0, 12.0])
@pytest.mark.parametrize("shape", list(_SHAPES))
def test_faces_of_the_root_strip_stay_outside_the_body(shape, alpha_deg):
    """No point of the strip is inside the body, also at the tail disk: the potential would jump there."""
    solver = _solver(_mesh(_SHAPES[shape](), half=True))
    faces, line, _ = _root_faces(solver, _tilted_wake(solver, alpha_deg))[0]
    points = _samples(faces)
    distance = np.hypot(points[:, 1], points[:, 2])
    beside = (points[:, 0] > line[0, 0]) & (points[:, 0] < line[-1, 0] - 1e-9)
    # The panels of the body are inside the cone frustums between its rings.
    radius = np.interp(points[beside, 0], line[:-1, 0], np.hypot(line[:-1, 1], line[:-1, 2]))
    assert np.count_nonzero(beside) > 500
    assert np.min(distance[beside] - radius) > -1e-9


def test_potential_does_not_depend_on_the_faces_between_the_two_edges():
    """Other faces between the same two edges give the same potential at every panel, if they do not enter the body.

    A fan from the outboard trailing-edge node passes through the closing tail
    of the body. The potential of the panels behind it is then wrong by the
    strength of the strip.
    """
    solver = _solver(_mesh(_swept_wing(), half=True, k=3))
    for alpha_deg in (-6.0, 8.0):
        direction = freestream_direction(np.radians(alpha_deg), 0.0)
        faces, line, outer = _root_faces(solver, _tilted_wake(solver, alpha_deg))[0]
        inner_end = line[-1] + (50.0 - (line[-1] - line[0]) @ direction) * direction
        ahead = np.maximum(line[:, 0] - outer[0], 0.0) / direction[0]
        potential = []
        # The outboard points: 1 m farther downstream than the stations of the body side, and all at the node.
        for distance in (ahead + 1.0, 0.0 * ahead):
            distance[0] = 0.0
            distance[-1] = max(distance[-1], ahead[-1] + 1.0)
            far = outer + distance[:, None] * direction
            other = [[line[j], line[j + 1], far[j + 1], far[j + 1]] for j in range(len(line) - 1)]
            other += [[line[j], far[j + 1], far[j], far[j]] for j in range(len(line) - 1) if distance[j + 1] > distance[j]]
            other += [[line[-1], inner_end, outer + 50.0 * direction, far[-1]]]
            potential.append(doublet_potential(solver.centroids, np.array(other), far_ratio=np.inf).sum(axis=1))
        given = doublet_potential(solver.centroids, faces, far_ratio=np.inf).sum(axis=1)
        assert np.max(np.abs(given)) > 0.05
        np.testing.assert_allclose(given, potential[0], rtol=0.0, atol=1e-10)
        wrong = np.abs(potential[1] - given)
        assert np.max(wrong) == pytest.approx(1.0, abs=1e-9) and 0 < np.count_nonzero(wrong > 0.5) < 40


def test_wake_of_the_other_strips_is_that_of_the_exposed_wing():
    """Only the root strips differ from the wake of a mesh without jump lines, and the traces share their nodes."""
    solver = _solver(_mesh(_swept_wing()))
    mesh = solver.mesh
    direction = freestream_direction(np.radians(6.0), 0.0)
    wake = _tilted_wake(solver, 6.0, n_wake=2)
    plain = build_wake(mesh.nodes, solver.standardized_panels, mesh.wake_edges, solver.normals,
                       wake_length=solver.wake_length, n_wake=2, cp_frac=mesh.wake_cp_frac, wake_dir=direction)
    root = {k for k, _ in _root_strips(solver)}
    for k in range(len(plain.wake_up)):
        assert wake.cp_frac[k] == plain.cp_frac[k]
        if k not in root:
            np.testing.assert_array_equal(np.asarray(wake.panels)[wake.strip_panel_indices[k]],
                                          np.asarray(plain.panels)[plain.strip_panel_indices[k]])
            np.testing.assert_array_equal((wake.p_left[k], wake.p_right[k]), (plain.p_left[k], plain.p_right[k]))
    # The two root strips have one common end on the axis, at the height of the tail over the ground.
    inner = [wake.p_left[k] if abs(wake.p_left[k, 1]) < abs(wake.p_right[k, 1]) else wake.p_right[k] for k in root]
    np.testing.assert_array_equal(*inner)
    tail = np.asarray(mesh.nodes)[mesh.cut_edges[:, 1]]
    tail = tail[np.argmax(tail[:, 0])]
    normal = ground_normal(np.radians(6.0))
    assert inner[0][1] == 0.0 and inner[0] @ normal == pytest.approx(tail @ normal, abs=1e-12)
    # It is at the station of the root trailing edge along the wake, so the trace lies in one plane there.
    assert inner[0] @ direction == pytest.approx(np.asarray(mesh.nodes)[mesh.cut_edges[0, 0]] @ direction, abs=1e-12)


# --------------------------------------------------------------------------
# The solution in ground effect
# --------------------------------------------------------------------------

@pytest.mark.parametrize("shape", ["rectangular", "swept"])
def test_solution_far_above_the_ground_is_the_free_air_solution_with_the_same_wake(shape):
    """At a height of 1000 chords the loads differ by less than 1e-4 from free air with the wake along the free stream."""
    solver = _solver(_mesh(_SHAPES[shape](), half=True))
    for alpha_deg in (-3.0, 6.0):
        far = solver.solve(_condition(alpha_deg, h=1000.0))
        free = _free_air(solver, _condition(alpha_deg))
        for name in ("CL", "Cm", "CDi_trefftz"):
            assert getattr(far, name) == pytest.approx(getattr(free, name), rel=1e-4)
        # The near ground changes them by much more.
        assert abs(solver.solve(_condition(alpha_deg, h=1.0)).CL / free.CL - 1.0) > 0.02


def _with_mirror(mesh, normal, offset: float) -> PanelMesh:
    """Return a full mesh and its mirror image below the ground plane as one mesh of four components."""
    nodes = np.asarray(mesh.nodes)
    image = nodes - 2.0 * (nodes @ normal - offset)[:, None] * normal
    n, m = len(nodes), len(mesh.panels)
    panels = np.asarray(mesh.panels)
    return PanelMesh(
        nodes=np.vstack([nodes, image]), panels=np.vstack([panels, panels[:, [0, 3, 2, 1]] + n]),
        component=np.concatenate([mesh.component, mesh.component + 2]), kind=np.tile(mesh.kind, 2),
        wake_edges=np.vstack([mesh.wake_edges, mesh.wake_edges + np.array([m, m, n, n])]),
        cut_edges=np.vstack([mesh.cut_edges, mesh.cut_edges + n]), wake_cp_frac=np.tile(mesh.wake_cp_frac, 2),
    )


@pytest.mark.parametrize("shape", ["rectangular", "swept"])
def test_ground_images_give_the_free_air_solution_of_the_aircraft_and_its_mirror_image(shape):
    """The aircraft and a meshed mirror image in free air give the loads, the wake strengths and the pressures."""
    mesh = _mesh(_SHAPES[shape](), half=False)
    solver = _solver(mesh, far_ratio=np.inf)
    condition = _condition(5.0, h=0.9)
    result = solver.solve(condition)
    normal = ground_normal(condition.alpha)
    pair = _solver(_with_mirror(mesh, normal, float(solver.ref_point @ normal) - 0.9), far_ratio=np.inf)
    both = _free_air(pair, _condition(5.0))
    n = len(mesh.panels)
    np.testing.assert_allclose(result.mu, both.mu[:n], rtol=0.0, atol=1e-9 * np.max(np.abs(both.mu)))
    np.testing.assert_allclose(result.cp, both.cp[:n], rtol=0.0, atol=1e-7)
    strips = len(result.mu_w)
    np.testing.assert_allclose(result.mu_w, both.mu_w[:strips], rtol=1e-9)
    np.testing.assert_allclose(both.mu_w[strips:], both.mu_w[:strips], rtol=1e-9)
    # The two wakes share the drag of the far field, and the force along the free stream.
    assert result.CDi_trefftz == pytest.approx(0.5 * both.CDi_trefftz, rel=1e-9)
    assert result.CD_pressure == pytest.approx(0.5 * both.CD_pressure, rel=1e-6)
    assert abs(both.CL) < 1e-9 < abs(result.CL)


def _normal_velocity(solver, result, wake, ground, points) -> np.ndarray:
    """Return the velocity normal to the ground [m/s] of the panels, the wake and their images at points [m]."""
    copies = 2 if solver.mesh.half else 1
    body = [solver.body_verts] + ([mirror_panels_y(solver.body_verts)] if copies == 2 else [])
    sheets = [np.asarray(wake.panels)] + ([mirror_panels_y(wake.panels)] if copies == 2 else [])
    strength = np.zeros(len(wake.panels))
    for k, faces in enumerate(wake.strip_panel_indices):
        strength[faces] = result.mu_w[k]
    velocity = np.zeros((len(points), 3))
    for panels, sheet in zip(body, sheets):
        for image in (False, True):
            p, w = (reflect_panels_plane(q, *ground) if image else q for q in (panels, sheet))
            velocity += np.einsum("ijk,j->ik", source_velocity(points, p, solver.far_ratio), result.sigma)
            velocity += np.einsum("ijk,j->ik", doublet_velocity(points, p, solver.far_ratio), result.mu)
            velocity += np.einsum("ijk,j->ik", doublet_velocity(points, w, np.inf), strength)
    return velocity @ ground[0]


@pytest.mark.parametrize("alpha_deg", [0.0, 8.0])
def test_no_flow_passes_through_the_ground_below_a_wing_on_a_body(alpha_deg):
    """The normal velocity on the ground is zero to round-off, also below the root strip and the tail."""
    solver = _solver(_mesh(_wing(0.2), half=True))
    condition = _condition(alpha_deg, h=0.9)
    result = solver.solve(condition)
    config, = [c for key, c in solver._configs.items() if key[0] == "ground"]
    normal, offset = config.ground
    x, y = np.meshgrid(np.linspace(-2.0, 14.0, 17), np.array([0.0, 0.3, 0.55, 1.4, -0.4]))
    points = np.column_stack([x.ravel(), y.ravel(), (offset - normal[0] * x.ravel()) / normal[2]])
    speed = _normal_velocity(solver, result, config.wake, config.ground, points)
    assert np.max(np.abs(speed)) < 1e-10 * condition.V_inf
    # The velocity along the ground is not zero, and without the images the flow would pass through.
    alone = dataclasses.replace(config.wake, panels=config.wake.panels)
    far = _normal_velocity(solver, result, alone, (normal, offset - 500.0), points)
    assert np.max(np.abs(far)) > 1e-3 * condition.V_inf


@pytest.mark.parametrize("ground_solver", ["direct", "krylov"])
@pytest.mark.parametrize("shape", ["rectangular", "swept"])
def test_half_and_full_mesh_agree_in_ground_effect(shape, ground_solver):
    """The half mesh gives the loads, the wake strengths and the pressures of the full mesh at three attitudes."""
    conditions = [_condition(a, h=1.0) for a in (-2.0, 3.0, 7.0)]
    half, full = (_solver(_mesh(_SHAPES[shape](), half=h), ground_solver=ground_solver).solve_conditions(conditions)
                  for h in (True, False))
    for a, b in zip(half, full):
        _assert_same_loads(a, b, 1e-7 if ground_solver == "krylov" else 1e-9)
    assert half[2].CL > 0.3


def test_mixed_list_of_heights_and_attitudes_gives_the_single_solves():
    """One call with free air, two heights and three attitudes gives each load of its own solve on a new solver."""
    mesh = _mesh(_swept_wing(), half=True)
    conditions = [_condition(4.0), _condition(4.0, h=1.0), _condition(6.0, h=1.0), _condition(-2.0, h=1.6),
                  _condition(4.0, h=1.6)]
    together = _solver(mesh).solve_conditions(conditions)
    for condition, result in zip(conditions, together):
        _assert_same_loads(result, _solver(mesh, ground_solver="direct").solve(condition), 1e-7)
    # Free air keeps the wake along the body axis, and its loads, in the same call.
    alone = _solver(mesh).solve(conditions[0])
    assert (together[0].CL, together[0].CDi_trefftz) == (alone.CL, alone.CDi_trefftz)


def test_explicit_plane_of_a_height_gives_the_same_solution():
    """A plane that is parallel to the free stream, given as a plane or as a height, is the same ground."""
    solver = _solver(_mesh(half=True))
    condition = _condition(5.0, h=1.1)
    normal = ground_normal(condition.alpha)
    plane = GroundPlane(normal=2.0 * normal, offset=2.0 * (float(solver.ref_point @ normal) - 1.1))
    _assert_same_loads(solver.solve(_condition(5.0), ground=plane), _solver(solver.mesh).solve(condition), 1e-7)


def test_wake_follows_a_plane_that_is_parallel_to_the_body_axis():
    """Above a plane along the body axis the wake lies along this axis, and the lift is linear and odd without thickness."""
    solver = _solver(_mesh(half=True))
    plane = (np.array([0.0, 0.0, 1.0]), -1.0)
    results = solver.solve_conditions([_condition(a) for a in (-8.0, -2.0, 2.0, 8.0)], grounds=[plane] * 4)
    keys = [key for key in solver._configs if key[0] == "ground"]
    assert len(keys) == 1
    config = solver._configs[keys[0]]
    np.testing.assert_allclose(config.wake_dir, [1.0, 0.0, 0.0], atol=1e-12)
    odd = [0.5 * (results[3].CL - results[0].CL), 0.5 * (results[2].CL - results[1].CL)]
    assert odd[0] / (4.0 * odd[1]) == pytest.approx(0.992, abs=0.003)


def _far_field_drag(solver, result, normal, offset: float) -> float:
    """Return the induced drag coefficient [-] of a wing on a body above the ground from a sum over the strips.

    This sum is written for this test. The traces of the trailing-edge nodes
    are point vortices in the plane normal to the free stream, with their
    mirror images left of the plane of symmetry and below the ground. The
    wash of each exposed strip is taken at its control point. The flux
    through the part of the root strip inside the body is the difference of
    the stream function between the trace of the tail and the body side, so no
    quadrature is necessary.
    """
    mesh = solver.mesh
    nodes = np.asarray(mesh.nodes)[np.unique(mesh.wake_edges[:, 2:])]
    nodes = nodes[np.argsort(nodes[:, 1])]
    y, z = nodes[:, 1], nodes @ normal - offset
    tail = np.asarray(mesh.nodes)[mesh.cut_edges[-1, 1]] @ normal - offset
    gamma = np.asarray(result.mu_w, dtype=float)
    length = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    core = 0.01 * np.minimum(length, np.append(length[1:], np.inf))
    jump = gamma - np.append(gamma[1:], 0.0)
    vortices = [(s * mirror * jump, mirror * y[1:], s * z[1:]) for s in (1.0, -1.0) for mirror in (1.0, -1.0)]

    def wash(points):
        """Return the velocity (y, z) of all vortices at points of the plane."""
        out = np.zeros((len(points), 2))
        for g, yv, zv in vortices:
            dy, dz = points[:, :1] - yv, points[:, 1:] - zv
            r2 = 2.0 * np.pi * (dy**2 + dz**2 + core**2)
            out += np.column_stack([np.sum(-g * dz / r2, axis=1), np.sum(g * dy / r2, axis=1)])
        return out

    def stream(point):
        """Return the stream function of all vortices at one point: its fall is the flux to the upper side."""
        return sum(float(np.sum(-g / (4.0 * np.pi) * np.log((point[0] - yv) ** 2 + (point[1] - zv) ** 2 + core**2)))
                   for g, yv, zv in vortices)

    trace = np.column_stack([y, z])
    step = np.diff(trace, axis=0)
    at = wash(trace[:-1] + np.asarray(mesh.wake_cp_frac)[:, None] * step)
    flux = -at[:, 0] * step[:, 1] + at[:, 1] * step[:, 0]
    flux[0] += stream((0.0, tail)) - stream(trace[0])
    speed = float(result.condition.V_inf)
    return -2.0 * float(np.sum(gamma * flux)) / (speed**2 * solver.S_ref)


@pytest.mark.parametrize("shape", ["rectangular", "swept", "twisted"])
def test_far_field_drag_in_ground_effect_equals_an_independent_strip_sum(shape):
    """The Trefftz drag of one condition and of a batch has the images and both parts of the root strip."""
    solver = _solver(_mesh(_SHAPES[shape](), half=True, k=3))
    conditions = [_condition(a, h=0.9) for a in (-3.0, 4.0, 8.0)]
    single = _solver(solver.mesh, kutta="pressure")
    for condition, result in zip(conditions, solver.solve_conditions(conditions)):
        normal = ground_normal(condition.alpha)
        offset = float(solver.ref_point @ normal) - 0.9
        # The solver takes the wash inside the body at Gauss points, this sum its exact integral.
        assert result.CDi_trefftz == pytest.approx(_far_field_drag(solver, result, normal, offset), rel=1e-4)
        assert result.CDi_trefftz > 0.0 and result.Cn_trefftz == 0.0
    # The pressure Kutta condition uses the function of one condition.
    result = single.solve(conditions[1])
    normal = ground_normal(conditions[1].alpha)
    assert result.CDi_trefftz == pytest.approx(
        _far_field_drag(single, result, normal, float(single.ref_point @ normal) - 0.9), rel=1e-4)


def _joined(mesh, tau: float, k: int):
    """Return the mesh of the two exposed half wings joined without the body, with the counts of level *k*."""
    side = float(np.min(np.asarray(mesh.nodes)[mesh.wake_edges[:, 2:], 1]))
    exposed = _wing(_RADIUS / (_RADIUS / tau - side))
    return mesh_lifting_surface(exposed, _coords(exposed), n_chord=4 * k, n_span=3 * k, half=True)


def test_surface_drag_tends_to_the_far_field_drag_in_ground_effect():
    """The wake runs along the free stream, so no drag acts on it: the two drags differ as on the joined wing.

    In free air the wake lies along the body axis. The cross flow of the body
    then loads it, and the surface drag stays below the far-field drag.
    """
    tau, gap = 0.2, {}
    for k in (3, 6):
        mesh = _mesh(_wing(tau), half=True, n_rings=8 * k, n_circ=8 * k, n_chord=4 * k, n_span=3 * k)
        for where, changes in (("ground", dict(h=0.9)), ("free", {})):
            ratio = []
            for case in (mesh, _joined(mesh, tau, k)):
                result = _solver(case).solve(_condition(4.0, **changes))
                ratio.append(result.CD_pressure / result.CDi_trefftz)
            gap[where, k] = ratio[0] - ratio[1]
    assert abs(gap["ground", 3]) < 0.2 and abs(gap["ground", 6]) < 0.045
    assert gap["free", 6] < -0.08


def test_body_doublet_jump_equals_the_root_wake_strength_in_ground_effect():
    """The jump of the body doublet across the side line is the strength of the root wake strip near the ground too."""
    from validation import panel3d_wing_body as script

    solver = _solver(_mesh(_wing(0.2), half=True, k=4))
    for alpha_deg, height in ((4.0, 0.9), (8.0, 0.9), (-4.0, 0.7)):
        jump = script.side_line_jump(solver, solver.solve(_condition(alpha_deg, h=height)))
        assert abs(jump[0, 1] - 1.0) < 0.04
        assert np.max(np.abs(jump[jump[:, 0] > 5.5, 1] - 1.0)) < 0.015


def test_pressure_kutta_condition_closes_in_ground_effect():
    """The pressure Kutta condition closes near the ground and changes the lift as on the joined exposed wing."""
    mesh = _mesh(half=True, k=3)
    ratio = []
    for case in (mesh, _joined(mesh, 1.0 / 6.0, 3)):
        morino, pressure = (_solver(case, kutta=kutta).solve(_condition(4.0, h=1.0)) for kutta in ("morino", "pressure"))
        assert pressure.kutta_converged and pressure.kutta_residual < 1e-6
        ratio.append(pressure.CL / morino.CL)
    assert 1.0 < ratio[0] < 1.03 and ratio[0] == pytest.approx(ratio[1], abs=0.004)


# --------------------------------------------------------------------------
# What stays refused
# --------------------------------------------------------------------------

_REFUSED = {
    "bank": (dict(h=2.0, phi=0.05), None, "Bank in ground effect"),
    "banked plane": ({}, (np.array([0.0, -0.05, 1.0]), -2.0), "Bank in ground effect"),
    "plane above": ({}, (np.array([0.0, 0.0, -1.0]), -2.0), "A ground plane that is not below the aircraft"),
    "sideslip": (dict(h=2.0, beta=0.05), None, "Sideslip"),
    "pitch rate": (dict(h=2.0, q=0.1), None, "A body rate"),
    "roll rate": (dict(h=2.0, p=0.1), None, "A body rate"),
}


@pytest.mark.parametrize("case", list(_REFUSED))
@pytest.mark.parametrize("half", [True, False])
def test_flow_that_is_not_checked_is_refused_in_ground_effect(case, half):
    """Bank, a plane above the aircraft, sideslip and body rates are refused, also in a list with a valid condition."""
    changes, plane, name = _REFUSED[case]
    solver = _solver(_mesh(half=half))
    with pytest.raises(ValidityError, match=f"^{name} is not checked for a wing-body junction"):
        solver.solve_conditions([_condition(h=2.0), _condition(**changes)], grounds=[None, plane])
    # A bank angle without ground has no effect.
    assert solver.solve(_condition(phi=0.05)).CL == solver.solve(_condition()).CL


def test_body_that_touches_the_ground_is_refused_with_advice():
    """The tail comes down with the angle of attack. The message says what to change."""
    solver = _solver(_mesh(half=True))
    assert solver.solve(_condition(2.0, h=0.6)).CL > 0.0
    with pytest.raises(GroundStrikeError, match="Increase the height above the ground, or decrease the angle of attack"):
        solver.solve(_condition(8.0, h=0.6))
    # A wing alone keeps the message of the panel method.
    wing = _solver(mesh_lifting_surface(_wing(), _coords(_wing()), n_chord=6, n_span=4, half=True))
    with pytest.raises(GroundStrikeError) as exc:
        wing.solve(_condition(2.0, h=0.01))
    assert "angle of attack" not in str(exc.value)


def test_wake_that_ends_beside_the_body_is_refused_in_ground_effect():
    """The wake must reach behind the tail at the attitude of the condition.

    The straight outboard edge needs more length than the path along the
    body: its distance to the station of the tail grows with the incidence.
    """
    mesh = _mesh(half=True)
    normals = _solver(mesh).normals

    def wake(length: float):
        return build_wake(mesh.nodes, mesh.panels, mesh.wake_edges, normals, wake_length=length,
                          cut_edges=mesh.cut_edges, wake_dir=freestream_direction(np.radians(8.0), 0.0))

    behind = float(np.max(mesh.nodes[:, 0])) - 4.5
    inner, outer = behind * np.cos(np.radians(8.0)), behind / np.cos(np.radians(8.0))
    for length in (0.8 * behind, 0.5 * (inner + outer)):
        with pytest.raises(InputError, match="ends on the body.*panel_wake_length"):
            wake(length)
    assert np.max(wake(1.01 * outer).panels[..., 0]) > np.max(mesh.nodes[:, 0])
    assert _solver(mesh, wake_length=6.0).solve(_condition(h=1.0)).CL > 0.0


def test_wake_that_enters_a_body_behind_the_wing_is_refused_in_ground_effect():
    """A bulge behind the wing crosses the root strip at each attitude, and a small one is solved."""
    def solver(width: float):
        body = _body(profile="linear", x=[0.0, 1.0, 3.0, 4.5, 8.0], width=[0.0, 0.5, 0.5, width, 0.0],
                     height=[0.0, 0.5, 0.5, width, 0.0])
        return _solver(_mesh(_wing(position=np.array([1.5, 0.0, 0.0])), body, half=True, n_span=6))

    for alpha_deg in (0.0, 5.0):
        with pytest.raises(ValidityError, match="wake of the wing enters the body.*along the ground in ground effect"):
            solver(2.4).solve(_condition(alpha_deg, h=2.5))
        assert abs(solver(0.6).solve(_condition(alpha_deg, h=2.5)).CL) < 1.0


def test_other_analyses_of_the_panel_solver_stay_refused_in_ground_effect():
    """The relaxed wake and the unsteady march refuse the mesh with a ground plane too."""
    from ventorum.panel3d.unsteady import _PanelStepper

    solver = _solver(_mesh(half=True))
    with pytest.raises(ValidityError, match="relaxed wake.*wing-body"):
        solver.solve_relaxed(_condition(h=2.0))
    with pytest.raises(ValidityError, match="unsteady.*wing-body"):
        _PanelStepper(solver, _condition(h=2.0), dt=0.01)


# --------------------------------------------------------------------------
# Acceptance table (validation/panel3d_wing_body_ground.py)
# --------------------------------------------------------------------------

def _made_up_row(level: int = 4, tau: float = 0.1, clearance: float = 0.4, **changes) -> dict:
    """Return a made-up result of one case that is inside every limit. The lists are at 2, 4, 6 and 8 deg."""
    row = {
        "shape": "straight wing", "level": level, "tau": tau, "clearance": clearance, "n_panels": 100, "height": 0.9,
        "far_error": 1e-6, "through": 1e-15, "edges": {"open": 0, "non_manifold": 0, "conflicts": 0},
        "entries_across": 0, "smallest_clearance": [0.4] * 5, "jump_first": 0.02, "jump_aft": 0.005,
        "cp_min_body": -1.0, "cp_min_root": -4.0, "linearity": 0.992, "linearity_joined": 0.992, "deviation": 0.002,
        "near": [1.1] * 4, "near_joined": [1.1] * 4, "balance": [1.1] * 4, "balance_joined": [1.1] * 4,
        "body_axial": [-0.1] * 4, "strip_sum": [1e-6] * 4, "CL": [-0.02, 0.2, 0.4, 0.6, 0.8],
        "CL_joined": [-0.01, 0.2, 0.4, 0.6, 0.8], "gain": 1.1, "gain_joined": 1.08, "alone_CL": -0.01, "alone_CD": 1e-5,
        "x_np": 3.6, "x_h": 3.4, "x_np_joined": 3.7, "x_h_joined": 3.8,
    }
    assert set(changes) <= set(row)
    return row | changes


def _made_up_moments(value: float = 0.1492) -> list[dict]:
    """Return two made-up moments beside their stored values [1/rad]: a small and a large one."""
    return [{"ratio": 0.1, "ahead": 0.6, "height": 1.0, "clearance": 0.5, "value": value, "stored": 0.1492},
            {"ratio": 0.1, "ahead": 0.6, "height": 1.0, "clearance": 0.5, "value": 0.5, "stored": 0.5}]


def _made_up_gains(script, power: float = 1.8) -> list[dict]:
    """Return made-up lift gains whose difference is a power of the body radius ratio."""
    return [{"ratio": r, "height": h, "level": 4, "slope": [1.1 + r**power, 1.1], "lift": [1.1, 1.1]}
            for r in script.SMALL_BODIES for h in script.GAIN_HEIGHTS]


def _at(angle: int, value: float, other: float) -> list[float]:
    """Return a list over 2, 4, 6 and 8 deg with *value* at one angle [deg]."""
    return [value if a == angle else other for a in (2, 4, 6, 8)]


#: Each check of the table: its item, a change just inside the limit and one just outside.
_GROUND_LIMITS = {
    "far above the ground": ("A", {"far_error": 0.99e-4}, {"far_error": 1.01e-4}),
    "flow through the ground": ("B", {"through": 0.99e-10}, {"through": 1.01e-10}),
    "entry across the line": ("1", {}, {"entries_across": 1}),
    "jump at the first panel": ("2a", {"jump_first": 0.0399}, {"jump_first": 0.0401}),
    "jump beyond one chord": ("2b", {"jump_aft": 0.0149}, {"jump_aft": 0.0151}),
    "suction of the body": ("3", {"cp_min_body": -4.0}, {"cp_min_body": -4.01}),
    "linear lift": ("4a", {"linearity": 0.9939}, {"linearity": 0.9899}),
    "deviation from a line": ("4b", {"deviation": 0.0049}, {"deviation": 0.0051}),
    "drag at 4 deg": ("6a", {"near": _at(4, 0.901, 1.1)}, {"near": _at(4, 0.899, 1.1)}),
    "drag at 8 deg": ("6a", {"near": _at(8, 1.299, 1.1)}, {"near": _at(8, 1.301, 1.1)}),
    "axial force": ("6b", {"body_axial": _at(4, 0.399, 0.0)}, {"body_axial": _at(8, -0.401, 0.0)}),
    "strip sum": ("6c", {"strip_sum": _at(2, -0.99e-4, 0.0)}, {"strip_sum": _at(6, 1.01e-4, 0.0)}),
    "neutral point": ("7", {"x_np": 3.6099}, {"x_np": 3.5899}),
    "height centre": ("C", {"x_h": 3.3901}, {"x_h": 3.4101}),
    "open edge": ("9", {}, {"edges": {"open": 1, "non_manifold": 0, "conflicts": 0}}),
    "drag of the body alone": ("10", {"alone_CD": -0.99e-4}, {"alone_CD": 1.0e-4}),
}


@pytest.mark.parametrize("case", list(_GROUND_LIMITS))
def test_each_check_of_the_ground_table_fails_outside_its_limit(case, tmp_path, capsys, monkeypatch):
    """A value just inside the limit passes, and one just outside fails this check, the table and the exit code."""
    import json

    from validation import panel3d_wing_body_ground as script

    monkeypatch.setattr(script, "measure", None)
    item, inside, outside = _GROUND_LIMITS[case]
    names = [shape.name for shape in script.SHAPES.values()]
    for change, failed in ((inside, set()), (outside, {item})):
        rows = [_made_up_row(level, clearance=clearance, **(change if (level, clearance, name) == (4, 0.4, names[1]) else {}))
                | {"shape": name} for name in names for level in (4, 6) for clearance in script.CLEARANCES]
        file = tmp_path / f"rows{len(failed)}.json"
        file.write_text(json.dumps({"rows": rows, "moments": _made_up_moments(), "gains": _made_up_gains(script)}))
        code = script.main(["--levels", "4", "6", "--taus", "0.1", "--data", str(file)])
        lines = [line for line in capsys.readouterr().out.splitlines() if line.endswith("| FAIL |")]
        assert code == int(bool(failed))
        assert {line.split("|")[1].strip() for line in lines} == failed
        assert sum(line.count("(over)") for line in lines) == len(failed)


def test_ground_table_checks_the_moment_and_the_lift_gain():
    """The moment has a relative and an absolute limit. The gain must fall faster than the size of the body."""
    from validation import panel3d_wing_body_ground as script

    rows = [_made_up_row()]

    def failed(moments, gains) -> list[str]:
        return [c["item"] for c in script.acceptance(rows, moments, gains) if c["ok"] is False]

    gains = _made_up_gains(script)
    assert failed(_made_up_moments(0.1591), gains) == [] and failed(_made_up_moments(0.1593), gains) == ["D"]
    large = _made_up_moments()
    large[1]["value"] = 0.5249
    assert failed(large, gains) == []
    large[1]["value"] = 0.5251
    assert failed(large, gains) == ["D"]
    assert failed(_made_up_moments(), _made_up_gains(script, power=0.9)) == ["E"]
    checks = {c["item"]: c["ok"] for c in script.acceptance(rows)}
    # One level has no change of the centres, and a table without the two sets has no check of them.
    assert checks["7"] is None and checks["C"] is None and not {"D", "E"} & set(checks)
    assert all(ok for item, ok in checks.items() if item not in ("7", "C"))


def test_balance_table_has_the_largest_difference_of_each_level():
    """The table compares the two drags at 4 and 8 deg, with the wake along the free stream and along the body axis."""
    from validation import panel3d_wing_body_ground as script

    rows = [_made_up_row(3, near=_at(8, 1.05, 1.1), balance=_at(4, 1.35, 1.1)), _made_up_row(4, near=_at(6, 9.0, 1.1))]
    lines = script.balance_table(rows).splitlines()[2:]
    assert lines == ["| 3 | 0.050 | 0.250 |", "| 4 | 0.000 | 0.000 |"]


def test_ground_script_measures_one_coarse_case():
    """One solve of the script has the values of the solver, and the checks that hold at each level pass."""
    from validation import panel3d_wing_body as free
    from validation import panel3d_wing_body_ground as script

    rows = script.measure(2, 0.2, free.STRAIGHT)
    assert [r["clearance"] for r in rows] == list(script.CLEARANCES)
    assert set(rows[0]) == set(_made_up_row())
    checks = {c["item"]: c for c in script.acceptance(rows)}
    assert {item for item, c in checks.items() if c["ok"]} == {"B", "1", "3", "6c", "9"}
    assert not [c for c in checks.values() if c["ok"] is False]
    # The height is that of the axis: half a chord above the clearance of the body.
    solver = script.solvers(2, 0.2, free.STRAIGHT)["body"]
    assert rows[2]["CL"][2] == pytest.approx(solver.solve(_condition(4.0, h=0.9)).CL, rel=1e-7)
    assert rows[2]["smallest_clearance"][0] == pytest.approx(0.4, abs=0.01)
    assert rows[2]["smallest_clearance"][4] < 0.2
    # The gain of the lift is larger with the body, and near the ground a wing alone has a force down at zero incidence.
    assert rows[2]["gain"] > rows[2]["gain_joined"] > 1.05 and rows[2]["CL"][0] < rows[2]["CL_joined"][0] < 0.0


def test_moment_on_the_body_near_the_ground_agrees_with_the_stored_panel_values():
    """The two layouts nearest to the ground are inside 5 % or 0.01 per rad of the values of another mesh."""
    from validation import panel3d_wing_body_ground as script

    moments = script.induced_moments()
    assert len(moments) == 8 and {round(m["ratio"], 6) for m in moments} == {round(1.0 / 6.0, 6)}
    assert {m["clearance"] for m in moments} == {0.25, 0.5, 1.0, 2.5} and {m["stored"] > 0.0 for m in moments} == {True, False}
    for m in moments:
        assert abs(m["value"] - m["stored"]) < max(0.05 * abs(m["stored"]), 0.01), m


@pytest.mark.slow
def test_height_centre_of_a_small_body_changes_with_the_mesh_as_the_theory_page_says():
    """Between two levels the height centre moves by more than 0.01 m, and the neutral point by less."""
    from validation import panel3d_wing_body as free
    from validation import panel3d_wing_body_ground as script

    low, high = (script.centres(script.solvers(level, 0.1, free.STRAIGHT)["body"], 0.9) for level in (4, 6))
    assert abs(high[0] - low[0]) < script.CENTRE_LIMIT < abs(high[1] - low[1]) < 2.0 * script.CENTRE_LIMIT
    # The height centre is far ahead of the neutral point.
    assert high[1] < high[0] - 0.15


# --------------------------------------------------------------------------
# GPU parity
# --------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize(("precision", "tol"), [("float64", 1e-10), ("float32", 1e-6)])
@pytest.mark.parametrize(("shape", "half"), [("rectangular", True), ("swept", True), ("swept", False)])
def test_gpu_solve_in_ground_effect_matches_the_cpu(shape, half, precision, tol):
    """The GPU gives the loads, the pressures and the wake strengths of the CPU for free air and two heights."""
    mesh = _mesh(_SHAPES[shape](), half=half)
    conditions = [_condition(4.0), _condition(0.0, h=1.0), _condition(4.0, h=1.0), _condition(8.0, h=1.6)]
    device = _gpu_solver(mesh, precision)
    reference = _solver(mesh, ground_solver="direct").solve_conditions(conditions)
    for a, b in zip(device.solve_conditions(conditions), reference):
        assert abs(a.CL - b.CL) <= tol
        assert abs(a.CDi_trefftz - b.CDi_trefftz) <= tol
        assert abs(a.Cm - b.Cm) <= 10.0 * tol
        assert abs(a.CD_pressure - b.CD_pressure) <= 10.0 * tol
        np.testing.assert_allclose(a.cp, b.cp, rtol=0.0, atol=2e3 * tol)
        np.testing.assert_allclose(a.mu_w, b.mu_w, rtol=0.0, atol=1e2 * tol)
    # One condition alone takes the other post-processing path.
    single = device.solve(conditions[2])
    assert abs(single.CL - reference[2].CL) <= tol and abs(single.CDi_trefftz - reference[2].CDi_trefftz) <= tol
