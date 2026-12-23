"""Tests of the wing-body junction in the 3D panel solver: jump lines, root wake, GPU solve and loads.

The mesh tests are in test_panel3d_junction_mesh.py. The checks of the loads
use validation/panel3d_wing_body.py.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_panel3d_junction_mesh import (
    _LEVELS,
    _RADIUS,
    _coords,
    _edges,
    _highly_swept_wing,
    _loop,
    _mesh,
    _swept_wing,
    _wing,
)

from ventorum.core.errors import InputError, ValidityError
from ventorum.panel3d.post import (
    TREFFTZ_CORE_FRACTION,
    _build_surface_gradient_operator_reference,
    build_surface_gradient_operator,
)
from ventorum.panel3d.solver import PanelSolver
from ventorum.panel3d.wake import BODY_TRACE_POINTS, build_wake


def _solver(mesh, **changes) -> PanelSolver:
    """Return a panel solver with the reference values of the test configuration (6 m^2, 6 m, 1 m)."""
    values = dict(S_ref=6.0, b_ref=6.0, c_ref=1.0, ref_point=np.array([4.0, 0.0, 0.0]), backend="numba",
                  wake_length=50.0)
    values.update(changes)
    return PanelSolver(mesh, **values)


def _operator(solver, build=build_surface_gradient_operator, **changes):
    """Build the surface gradient operator of the full mesh of a solver."""
    mesh, geom = solver._full_mesh, solver._full_geom
    options = dict(kinds=mesh.kind, cut_edges=mesh.cut_edges)
    options.update(changes)
    return build(mesh.nodes, solver._standardized_full_panels, geom.centroid, geom.normal, geom.area,
                 mesh.wake_edges, **options)


def _entries(operator) -> tuple[np.ndarray, np.ndarray]:
    """Return the panel of the row and the panel of the column of each entry that is not zero."""
    coo = operator.tocoo()
    used = coo.data != 0.0
    return coo.row[used] // 3, coo.col[used]


# --------------------------------------------------------------------------
# Jump lines of the surface gradient
# --------------------------------------------------------------------------

@pytest.mark.parametrize("half", [True, False])
@pytest.mark.parametrize("surface", [_wing(), _swept_wing()], ids=["rectangular", "swept"])
def test_no_operator_entry_couples_two_panels_across_a_jump_line(surface, half):
    """The operator of the solver has no entry between the two panels of a cut edge or of the junction line."""
    solver = _solver(_mesh(surface, half=half))
    mesh = solver._full_mesh
    owners, _ = _edges(mesh.panels)
    n = len(mesh.panels)
    pairs = [owners[(min(a, b), max(a, b))] for a, b in np.asarray(mesh.cut_edges).tolist()]
    assert len(pairs) == len(mesh.cut_edges) > 0
    line = [ps for ps in owners.values() if len({int(mesh.component[p]) for p in ps}) == 2]
    assert len(line) == 4 * _LEVELS[2]["n_chord"]
    forbidden = {p * n + q for ps in pairs + line for p in ps for q in ps if p != q}
    row, col = _entries(solver._grad_op)
    assert not forbidden & set((row.astype(np.int64) * n + col).tolist())
    # Without the list the gradient is evaluated across the jump line.
    row, col = _entries(_operator(solver, cut_edges=None))
    assert forbidden & set((row.astype(np.int64) * n + col).tolist())


def _across_the_line(solver, operator, select) -> int:
    """Count the entries from a selected body panel above the axis plane to one below it on the same side."""
    centre = solver._full_geom.centroid
    row, col = _entries(operator)
    chosen = select[row] & select[col]
    same_side = np.sign(centre[row, 1]) == np.sign(centre[col, 1])
    return int(np.count_nonzero(chosen & same_side & (centre[row, 2] * centre[col, 2] < 0.0)))


@pytest.mark.parametrize("k", sorted(_LEVELS))
def test_side_line_and_tail_disk_are_jump_lines_of_the_gradient(k):
    """No entry couples a panel above the side line to one below it, on the body side and on the tail disk."""
    solver = _solver(_mesh(half=True, k=k))
    mesh, centre = solver._full_mesh, solver._full_geom.centroid
    side = (mesh.kind == "body") & (centre[:, 0] > 4.5)
    disk = (mesh.kind == "base") & (centre[:, 0] > 4.5)
    open_line = _operator(solver, cut_edges=None)
    for select in (side, disk):
        assert np.any(select)
        assert _across_the_line(solver, solver._grad_op, select) == 0
        assert _across_the_line(solver, open_line, select) > 0


@pytest.mark.parametrize("surface", [_wing(), _swept_wing()], ids=["rectangular", "swept"])
def test_operator_with_jump_lines_matches_the_loop_reference(surface):
    """The array build and the loop reference give the same pattern and values with cut edges."""
    solver = _solver(_mesh(surface))
    fast, loop = solver._grad_op, _operator(solver, _build_surface_gradient_operator_reference)
    assert abs(fast - _operator(solver)).max() == 0.0
    np.testing.assert_array_equal(fast.indptr, loop.indptr)
    np.testing.assert_array_equal(fast.indices, loop.indices)
    np.testing.assert_allclose(fast.data, loop.data, rtol=1e-9, atol=1e-9 * abs(loop.data).max())


def test_cut_edges_act_as_split_nodes():
    """A cut edge ends the neighbour relations: a copy of each line node on one side gives the same operator."""
    solver = _solver(_mesh())
    mesh, geom = solver._full_mesh, solver._full_geom
    panels = np.array(solver._standardized_full_panels, copy=True)
    nodes = [np.asarray(mesh.nodes)]
    line = sorted(set(np.asarray(mesh.cut_edges).ravel().tolist()))
    centre = geom.centroid
    count = len(mesh.nodes)
    for node in line:
        # The panels below the line, behind the trailing edge, get their own copy. At the
        # trailing-edge node the body panels ahead of it stay connected on each side.
        below = np.any(panels == node, axis=1) & (centre[:, 2] < 0.0) & (mesh.component == 1)
        panels[below] = np.where(panels[below] == node, count, panels[below])
        nodes.append(np.asarray(mesh.nodes)[[node]])
        count += 1
    split = build_surface_gradient_operator(
        np.vstack(nodes), panels, geom.centroid, geom.normal, geom.area, mesh.wake_edges, kinds=mesh.kind,
    )
    assert abs(split - solver._grad_op).max() <= 1e-12 * abs(split).max()


def test_moving_control_rebuild_keeps_the_jump_lines():
    """The local rebuild of the gradient for moved panels uses the cut edges of the mesh."""
    from ventorum.panel3d._moving_controls import _update_gradient

    solver = _solver(_mesh(half=True))
    centre = solver._full_geom.centroid
    moved = (np.abs(centre[:, 0] - 4.6) < 0.6) & (np.abs(centre[:, 2]) < 0.3)
    rebuilt = _update_gradient(solver, moved)
    assert abs(rebuilt - solver._grad_op).max() <= 1e-12 * abs(solver._grad_op).max()
    side = (solver._full_mesh.component == 1) & (centre[:, 0] > 4.5)
    assert _across_the_line(solver, rebuilt, side) == 0


def test_operator_without_cut_edges_is_unchanged():
    """An empty list of cut edges and no list give the same operator as before."""
    from ventorum.panel3d.mesh import mesh_lifting_surface

    solver = _solver(mesh_lifting_surface(_wing(), _coords(_wing()), n_chord=6, n_span=5))
    for cut in (None, np.empty((0, 2), dtype=int)):
        operator = _operator(solver, cut_edges=cut)
        np.testing.assert_array_equal(operator.indices, solver._grad_op.indices)
        np.testing.assert_array_equal(operator.data, solver._grad_op.data)


# --------------------------------------------------------------------------
# Consumers of the gradient that are not checked for a junction
# --------------------------------------------------------------------------

def _condition(alpha_deg: float = 4.0, **changes):
    """Return a flight condition at 30 m/s."""
    from ventorum.core.datatypes import FlightCondition

    return FlightCondition(V_inf=30.0, alpha=np.radians(alpha_deg), rho=1.225, **changes)


def test_unchecked_consumers_refuse_a_mesh_with_jump_lines():
    """The relaxed wake, the unsteady march and the viscous couplings refuse a wing-body mesh with its name."""
    from ventorum.panel3d.unsteady import _PanelStepper
    from ventorum.viscous.alpha_correction import _PanelCoupling
    from ventorum.viscous.strip_ibl import _StripCoupling

    solver = _solver(_mesh(half=True))
    with pytest.raises(ValidityError, match="relaxed wake.*wing-body"):
        solver.solve_relaxed(_condition())
    with pytest.raises(ValidityError, match="unsteady.*wing-body"):
        _PanelStepper(solver, _condition(), dt=0.01)
    for coupling in (_PanelCoupling, _StripCoupling):
        with pytest.raises(ValidityError, match="viscous.*wing-body"):
            coupling.prepare(object.__new__(coupling), solver, None, None, None, None)


def test_public_entries_refuse_bodies_in_unchecked_analyses():
    """The adjoint, the unsteady and the viscous entries refuse the wing with the body before the mesh."""
    import ventorum as vt
    from test_panel3d_junction_mesh import _aircraft

    from ventorum.sensitivity.errors import GradientScopeError

    settings = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=4)
    with pytest.raises(GradientScopeError, match="bodies"):
        vt.gradients(_aircraft(), _condition(), settings, outputs=("CL",), wrt=("alpha",))
    with pytest.raises(ValidityError, match="bodies"):
        vt.time_response(_aircraft(), _condition(), settings, n_steps=3)


def test_loop_helper_drops_repeated_corners():
    """The edge helper of these tests reads a triangle with a repeated corner."""
    assert _loop([3, 4, 5, 5]) == [3, 4, 5]


# --------------------------------------------------------------------------
# Root wake along the body
# --------------------------------------------------------------------------

def _root_strips(solver) -> list[tuple[int, np.ndarray]]:
    """Return the index and the wake panels [m] of each strip that starts at a jump line of the solved mesh."""
    starts = set(np.asarray(solver.mesh.cut_edges)[:, 0]) - set(np.asarray(solver.mesh.cut_edges)[:, 1])
    wake = solver.wake
    return [(k, np.asarray(wake.panels)[wake.strip_panel_indices[k]])
            for k in range(len(wake.wake_up)) if starts & set(wake.wake_edges[k, 2:].tolist())]


def _polygon_area(points) -> float:
    """Return the area [m^2] of a plane polygon in a z = constant plane (shoelace formula)."""
    x, y = np.asarray(points)[:, 0], np.asarray(points)[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _panel_area(panels) -> np.ndarray:
    """Return the area [m^2] of each wake panel (half the cross product of its diagonals)."""
    p = np.asarray(panels)
    return 0.5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)


def _forward_swept_edge_wing():
    """Return a tapered wing with a trailing edge that is swept forward."""
    from ventorum.core.datatypes import WingSection

    return _wing(sections=[WingSection(y_frac=0.0, chord=1.2, x_le=0.0, shape="0012"),
                           WingSection(y_frac=1.0, chord=0.6, x_le=0.15, shape="0012")])


@pytest.mark.parametrize("half", [True, False])
@pytest.mark.parametrize("surface", [_wing(), _swept_wing(), _forward_swept_edge_wing()],
                         ids=["rectangular", "swept", "forward_edge"])
def test_root_wake_strip_covers_the_plane_between_the_body_and_the_next_strip(surface, half):
    """The inboard edge follows the cut edges and the axis, and the strip has no gap and no overlap."""
    solver = _solver(_mesh(surface, half=half), n_wake=3)
    mesh = solver.mesh
    strips = _root_strips(solver)
    assert len(strips) == (1 if half else 2)
    after = {int(a): int(b) for a, b in np.asarray(mesh.cut_edges)}
    for k, panels in strips:
        na, nb = (int(v) for v in solver.wake.wake_edges[k, 2:])
        start, other = (na, nb) if na in after else (nb, na)
        line = [start]
        while line[-1] in after:
            line.append(after[line[-1]])
        side = np.asarray(mesh.nodes)[line]
        outer = np.asarray(mesh.nodes)[other]
        end = side[0, 0] + 50.0
        boundary = [*side, [end, 0.0, 0.0], [outer[0] + 50.0, outer[1], outer[2]], outer]
        assert _panel_area(panels).min() > 0.0
        assert _panel_area(panels).sum() == pytest.approx(_polygon_area(boundary), rel=1e-6)
        # Every edge of the jump line on the body side is the edge of one wake panel.
        corners = [{tuple(np.round(c, 12)) for c in p} for p in panels]
        for a, b in zip(side[:-2], side[1:-1]):
            ends = {tuple(np.round(a, 12)), tuple(np.round(b, 12))}
            assert sum(ends <= c for c in corners) == 1
        # Behind the body the inboard edge is on the axis.
        free = panels[panels[:, :, 0].min(axis=1) >= side[-1, 0] - 1e-9]
        assert np.abs(free[:, :, 1]).min(axis=1).max() == 0.0 and len(free) >= 3


def test_root_wake_strip_is_closed_when_the_twist_starts_at_the_body_side():
    """A strip that is not flat has each inner edge on two panels, also at the tail disk, and it can be solved."""
    from ventorum.core.datatypes import WingSection

    surface = _wing(1.0 / 6.0, sections=[
        WingSection(y_frac=0.0, chord=1.0, shape="0012"),
        WingSection(y_frac=0.17, chord=1.0, shape="0012"),
        WingSection(y_frac=1.0, chord=1.0, twist=-0.15, shape="0012"),
    ])
    solver = _solver(_mesh(surface, half=True), n_wake=2)
    k, panels = _root_strips(solver)[0]
    after = {int(a): int(b) for a, b in np.asarray(solver.mesh.cut_edges)}
    start, other = (int(v) for v in solver.wake.wake_edges[k, 2:])
    line = [start]
    while line[-1] in after:
        line.append(after[line[-1]])
    side, outer = np.asarray(solver.mesh.nodes)[line], np.asarray(solver.mesh.nodes)[other]
    assert outer[2] > 1e-3
    count: dict = {}
    for panel in panels:
        loop = [tuple(np.round(p, 10) + 0.0) for p in panel]
        loop = [p for i, p in enumerate(loop) if p != loop[i - 1]]
        for a, b in zip(loop, loop[1:] + loop[:1]):
            count[frozenset((a, b))] = count.get(frozenset((a, b)), 0) + 1
    border = {edge for edge, n in count.items() if n == 1}
    assert max(count.values()) == 2
    line_edges = {frozenset((tuple(np.round(a, 10) + 0.0), tuple(np.round(b, 10) + 0.0)))
                  for a, b in zip(side[:-1], side[1:])}
    assert line_edges <= border
    # The other border edges are the trailing edge, two on the axis, the end and the outboard line.
    assert len(border) == len(line_edges) + 1 + 2 + 1 + (len(side) - 2) + 2
    half, full = (_solver(_mesh(surface, half=h)).solve(_condition()) for h in (True, False))
    assert half.CL == pytest.approx(full.CL, rel=1e-9) and half.CL > 0.0


def test_wake_strips_next_to_the_root_strip_do_not_change():
    """Only the root strips differ from the wake of a mesh without jump lines.

    A root strip keeps the control point of the exposed root strip of the
    wing, on its part between the body side and the outboard node.
    """
    solver = _solver(_mesh(_swept_wing()), n_wake=2)
    mesh = solver.mesh
    plain = build_wake(mesh.nodes, solver.standardized_panels, mesh.wake_edges, solver.normals,
                       wake_length=solver.wake_length, n_wake=2, cp_frac=mesh.wake_cp_frac)
    root = {k for k, _ in _root_strips(solver)}
    for k in range(len(plain.wake_up)):
        assert solver.wake.cp_frac[k] == plain.cp_frac[k]
        if k in root:
            start = np.intersect1d(solver.wake.wake_edges[k, 2:], np.asarray(mesh.cut_edges)[:, 0])
            np.testing.assert_array_equal(solver.wake.body_side[k], np.asarray(mesh.nodes)[int(start[0])])
            continue
        assert np.all(np.isnan(solver.wake.body_side[k]))
        np.testing.assert_array_equal(np.asarray(solver.wake.panels)[solver.wake.strip_panel_indices[k]],
                                      np.asarray(plain.panels)[plain.strip_panel_indices[k]])
        np.testing.assert_array_equal(solver.wake.p_left[k], plain.p_left[k])
        np.testing.assert_array_equal(solver.wake.p_right[k], plain.p_right[k])
    assert plain.body_side is None


def _strip_sum(mesh, strength, speed: float, area: float) -> tuple[float, float]:
    """Return the induced drag coefficient [-] of a flat trace and the lateral moment of the drag over q S [m].

    This strip sum is written for this test. The trace comes from the
    trailing-edge nodes of the half mesh, not from the wake of the solver:
    the root strip starts on the axis. *strength* holds the strips of the
    right half from the root to the tip, then those of the left half in the
    same order. The circulation is constant on each strip and its jump at each
    node is one point vortex with the core of the Trefftz model, a fixed part
    of the shortest strip next to the node. The wash is taken at the control
    point of each exposed strip, and at the Gauss points of the part of the
    root strip that is inside the body.
    """
    side = np.unique(np.asarray(mesh.nodes)[np.unique(mesh.wake_edges[:, 2:]), 1])
    n = side.size - 1
    right, left = np.asarray(strength)[:n], np.asarray(strength)[n:]
    x, w = np.polynomial.legendre.leggauss(BODY_TRACE_POINTS)
    body, body_width = 0.5 * side[0] * (x + 1.0), 0.5 * side[0] * w
    width = np.diff(side)
    point = np.concatenate([body, side[:-1] + np.asarray(mesh.wake_cp_frac) * width])
    length = np.concatenate([body_width, width])
    gamma = np.concatenate([np.full(x.size, right[0]), right]), np.concatenate([np.full(x.size, left[0]), left])
    node = np.concatenate([[0.0], side[1:], -side[1:]])
    vortex = np.concatenate([[right[0] - left[0]], np.append(right[1:], 0.0) - right, left - np.append(left[1:], 0.0)])
    beside = np.minimum(width, np.append(width[1:], np.inf))
    core = TREFFTZ_CORE_FRACTION * np.concatenate([[body_width[0]], beside, beside])
    drag = moment = 0.0
    for sign, strengths in zip((1.0, -1.0), gamma):
        distance = sign * point[:, None] - node
        wash = np.sum(vortex * distance / (2.0 * np.pi * (distance**2 + core**2)), axis=1)
        part = strengths * wash * length / (speed**2 * area)
        drag += float(np.sum(part))
        moment += float(np.sum(part * sign * point))
    return drag, moment


def _resolved_drag(y, gamma, side: float, semi_span: float, speed: float, area: float) -> float:
    """Return the induced drag coefficient [-] of a smooth circulation from its Fourier series.

    *y* [m] and *gamma* [m^2/s] are the control points and the strengths of
    the strips of the right half. The circulation over sqrt(1 - (y/s)^2) is a
    cubic spline through these values, and it is constant inside the body
    side *side* [m] (0 for a wing alone). With Gamma = sum A_n sin(n theta)
    the drag is pi/8 rho sum n A_n^2 (Glauert, The Elements of Aerofoil and
    Airscrew Theory, 1926, chapter XI).
    """
    from scipy.interpolate import CubicSpline

    shape = CubicSpline(y, gamma / np.sqrt(1.0 - (y / semi_span) ** 2), bc_type="natural")
    n = 4000
    theta = (np.arange(n) + 0.5) * np.pi / n
    at = np.clip(np.abs(semi_span * np.cos(theta)), max(side, y[0] if side == 0.0 else 0.0), None)
    value = shape(at) * np.sqrt(1.0 - (at / semi_span) ** 2)
    order = np.arange(1, 1200, 2)
    series = 2.0 / n * np.sin(np.outer(order, theta)) @ value
    return float(np.pi / 4.0 * np.sum(order * series**2)) / (speed**2 * area)


@pytest.mark.parametrize("tau", [0.1, 0.2])
def test_trefftz_drag_of_a_junction_is_as_near_to_the_resolved_integral_as_that_of_the_wing_alone(tau):
    """The far-field sum of a coarse mesh has the error of the joined exposed wing at the same strips.

    One wash point for the whole root strip, from the axis to the first
    outboard node, lost more than 1 % more of the induced drag.
    """
    from ventorum.panel3d.mesh import mesh_lifting_surface

    k, semi = 3, _RADIUS / tau
    mesh = _mesh(_wing(tau), half=True, k=k)
    side = float(np.min(np.asarray(mesh.nodes)[mesh.wake_edges[:, 2:], 1]))
    exposed = _wing(_RADIUS / (semi - side))
    joined = mesh_lifting_surface(exposed, _coords(exposed), n_chord=_LEVELS[k]["n_chord"],
                                  n_span=_LEVELS[k]["n_span"], half=True)
    error = []
    for case, inner, span in ((mesh, side, semi), (joined, 0.0, semi - side)):
        result = _solver(case).solve(_condition(4.0))
        node = np.unique(np.asarray(case.nodes)[np.unique(case.wake_edges[:, 2:]), 1])
        y = node[:-1] + np.asarray(case.wake_cp_frac) * np.diff(node)
        error.append(result.CDi_trefftz / _resolved_drag(y, np.abs(result.mu_w), inner, span, 30.0, 6.0) - 1.0)
    assert -0.03 < error[1] < -0.015
    assert error[0] == pytest.approx(error[1], abs=0.004)


def test_far_field_sums_of_a_junction_use_both_parts_of_the_root_strips_in_asymmetric_flow():
    """The drag and the yawing moment of made-up strip strengths equal the strip sum of this test file.

    The strengths differ on the two sides, so one vortex stays on the axis.
    """
    from ventorum.panel3d.post import compute_trefftz_induced_drag, compute_trefftz_yawing_moment

    solver = _solver(_mesh(_wing(0.2), k=3, half=True))
    eta = np.linspace(0.0, 1.0, len(solver.wake.wake_up))
    # Positive lift has a negative wake strength in the sign of the solver.
    strength = -np.concatenate([3.0 * np.sqrt(1.0 - 0.95 * eta**2), 2.2 * np.sqrt(1.0 - 0.9 * eta)])
    drag, moment = _strip_sum(solver.mesh, strength, 30.0, 6.0)
    value = compute_trefftz_induced_drag(solver._full_wake, None, 30.0, 1.225, 6.0, wake_gamma=strength)
    yaw = compute_trefftz_yawing_moment(solver._full_wake, None, _condition(3.0), 6.0, 6.0, wake_gamma=strength)
    assert value == pytest.approx(drag, rel=1e-10) and drag > 0.0
    assert yaw == pytest.approx(moment / 6.0, rel=1e-9) and abs(moment) > 1e-4


@pytest.mark.parametrize("tau", [0.1, 0.3])
def test_trefftz_trace_keeps_one_node_per_strip_end_and_matches_a_strip_sum(tau):
    """The root strips end on the axis, neighbour strips share their node, and CDi equals a strip sum.

    The pressure Kutta condition gives its corrected strip strengths to the
    same sum.
    """
    solver = _solver(_mesh(_wing(tau), k=3, half=True))
    wake = solver._full_wake
    ends = np.concatenate([wake.p_left, wake.p_right])
    n_strips = len(wake.wake_up)
    assert len(np.unique(ends, axis=0)) == n_strips + 1
    assert np.count_nonzero(np.all(ends == [4.5, 0.0, 0.0], axis=1)) == 2
    pressure = _solver(solver.mesh, kutta="pressure")
    for result in (solver.solve(_condition(4.0)), pressure.solve(_condition(4.0))):
        assert result.CDi_trefftz > 0.0
        drag, moment = _strip_sum(solver.mesh, np.tile(result.mu_w, 2), 30.0, 6.0)
        assert result.CDi_trefftz == pytest.approx(drag, rel=1e-10)
        assert result.Cn_trefftz == 0.0 and abs(moment) < 1e-14


@pytest.mark.parametrize("surface", [_wing(), _swept_wing()], ids=["rectangular", "swept"])
def test_half_and_full_wing_body_solves_agree(surface):
    """The half mesh gives the loads, the wake strengths and the pressures of the full mesh."""
    conditions = [_condition(a) for a in (2.0, 6.0)]
    half = _solver(_mesh(surface, half=True)).solve_conditions(conditions)
    full = _solver(_mesh(surface)).solve_conditions(conditions)
    for a, b in zip(half, full):
        for name in ("CL", "Cm", "CD_pressure", "CDi_trefftz"):
            assert getattr(a, name) == pytest.approx(getattr(b, name), rel=1e-9, abs=1e-12)
        np.testing.assert_allclose(a.cp, b.cp[:len(a.cp)], atol=1e-8)
        np.testing.assert_allclose(a.mu_w, b.mu_w[:len(a.mu_w)], rtol=1e-9)
        np.testing.assert_allclose(b.mu_w[:len(a.mu_w)], b.mu_w[len(a.mu_w):], rtol=1e-9)


def test_symmetric_section_has_no_lift_at_zero_incidence_and_odd_lift():
    """A symmetric mid wing on a body has zero lift and moment at zero incidence, and odd loads."""
    zero, up, down = _solver(_mesh(half=True)).solve_conditions([_condition(a) for a in (0.0, 5.0, -5.0)])
    assert abs(zero.CL) < 1e-10 and abs(zero.Cm) < 1e-10 and abs(zero.CDi_trefftz) < 1e-12
    assert up.CL == pytest.approx(-down.CL, rel=1e-10) and up.Cm == pytest.approx(-down.Cm, rel=1e-10)
    assert up.CL > 0.3


def test_body_doublet_jump_equals_the_root_wake_strength():
    """The jump of the body doublet across the side line is the strength of the root wake strip."""
    solver = _solver(_mesh(half=True, k=4))
    owners, _ = _edges(solver.mesh.panels)
    centre = solver.centroids
    result = solver.solve(_condition(4.0))
    root = _root_strips(solver)[0][0]
    ratio = []
    for a, b in np.asarray(solver.mesh.cut_edges)[:-1].tolist():
        p, q = owners[(min(a, b), max(a, b))]
        up, low = (p, q) if centre[p, 2] > centre[q, 2] else (q, p)
        ratio.append(((result.mu[up] - result.mu[low]) / result.mu_w[root], centre[up, 0]))
    ratio = np.array(ratio)
    assert abs(ratio[0, 0] - 1.0) < 0.04
    assert np.all(np.abs(ratio[ratio[:, 1] > 5.5, 0] - 1.0) < 0.015)


def test_jump_behind_a_swept_wing_with_many_strips_equals_the_root_wake_strength():
    """With the 80 strips of a default analysis, the body jump beyond one chord is within the limit of 1.5 %.

    The cosine spacing of a swept wing gives a root strip of less than 2 mm
    beside a body panel of 98 mm. The jump is then outside this limit, and
    the root strip loses a part of its circulation.
    """
    surface = _highly_swept_wing()
    counts = dict(half=True, n_chord=6, n_span=80, n_rings=32, n_circ=32)
    error, strength = {}, {}
    for spacing in (None, "cosine"):
        solver = _solver(_mesh(surface, spacing=spacing, **counts))
        result = solver.solve(_condition(4.0))
        owners, _ = _edges(solver.mesh.panels)
        root = _root_strips(solver)[0][0]
        x_te = solver.mesh.nodes[solver.mesh.cut_edges[0, 0], 0]
        ratio = []
        for a, b in np.asarray(solver.mesh.cut_edges)[:-1].tolist():
            low, up = sorted(owners[(min(a, b), max(a, b))], key=lambda p: solver.centroids[p, 2])
            if solver.centroids[up, 0] > x_te + 1.3:
                ratio.append((result.mu[up] - result.mu[low]) / result.mu_w[root])
        error[spacing] = np.max(np.abs(np.array(ratio) - 1.0))
        strength[spacing] = abs(result.mu_w[root])
    assert error[None] < 0.011
    # A given cosine spacing is used as it is.
    assert error["cosine"] > 0.015 and strength["cosine"] < 0.98 * strength[None]


def test_neutral_point_of_a_swept_wing_converges_between_the_working_levels():
    """The refinement from level 4 to level 6 has one spacing rule and moves the neutral point by at most 0.01 m.

    The body radius is 0.2 of the semi-span, the largest ratio of an
    analysis, where the root strip is narrowest. A change of the rule between
    the two levels moves the neutral point by more than the refinement does.
    """
    surface = _highly_swept_wing(0.2, x_le=3.0, sweep_deg=30.0)
    x_np = []
    for k in (4, 6):
        counts = dict(n_chord=4 * k, n_span=3 * k, n_rings=8 * k, n_circ=8 * k, half=True)
        mesh = _mesh(surface, **counts)
        np.testing.assert_array_equal(mesh.nodes, _mesh(surface, spacing="cosine", **counts).nodes)
        low, high = _solver(mesh).solve_conditions([_condition(a) for a in (2.0, 6.0)])
        x_np.append(4.0 - (high.Cm - low.Cm) / (high.CL - low.CL))
    assert abs(x_np[1] - x_np[0]) < 0.01


def test_swept_wing_ahead_of_the_widest_section_can_have_many_strips():
    """The wake of the wide root strip stays clear of a body that still grows a little behind the wing."""
    surface = _highly_swept_wing(1.0 / 6.0, x_le=2.0, sweep_deg=30.0)
    counts = dict(half=True, n_chord=6, n_span=80, n_rings=32, n_circ=32)
    assert _solver(_mesh(surface, **counts)).solve(_condition(4.0)).CL > 0.0
    with pytest.raises(ValidityError, match="wake of the wing enters the body"):
        _solver(_mesh(surface, spacing="cosine", **counts)).solve(_condition(4.0))


def test_wake_that_enters_a_body_behind_the_wing_is_refused():
    """A body that grows behind the wing into the wake of the wing is refused, and a small growth is solved."""
    from test_panel3d_junction_mesh import _body

    body = _body(profile="linear", x=[0.0, 1.0, 3.0, 4.5, 8.0], width=[0.0, 0.5, 0.5, 2.4, 0.0],
                 height=[0.0, 0.5, 0.5, 2.4, 0.0])
    surface = _wing(position=np.array([1.5, 0.0, 0.0]))
    with pytest.raises(ValidityError, match="wake of the wing enters the body"):
        _solver(_mesh(surface, body, half=True, n_span=8)).solve(_condition())
    small = _body(profile="linear", x=[0.0, 1.0, 3.0, 4.5, 8.0], width=[0.0, 0.5, 0.5, 0.6, 0.0],
                  height=[0.0, 0.5, 0.5, 0.6, 0.0])
    assert _solver(_mesh(surface, small, half=True, n_span=4)).solve(_condition()).CL > 0.0


def test_wake_must_reach_behind_the_body():
    """A wake that ends on the body side is refused with the length that it needs."""
    with pytest.raises(InputError, match="ends on the body"):
        _solver(_mesh(half=True), wake_length=3.0)
    assert _solver(_mesh(half=True), wake_length=6.0).solve(_condition()).CL > 0.0


def test_ground_effect_of_a_junction_is_refused():
    """The root wake along the body is checked for the free-air wake only."""
    solver = _solver(_mesh(half=True))
    with pytest.raises(ValidityError, match="Ground effect.*wing-body"):
        solver.solve(_condition(h=2.0))
    with pytest.raises(ValidityError, match="Ground effect.*wing-body"):
        solver.solve(_condition(), ground=(np.array([0.0, 0.0, 1.0]), -2.0))
    assert solver.solve(_condition()).CL > 0.0


# --------------------------------------------------------------------------
# GPU parity of the solve with a junction
# --------------------------------------------------------------------------

def _gpu_solver(mesh, precision: str) -> PanelSolver:
    """Return the GPU solver of a mesh in the given precision, or skip without a free CUDA GPU."""
    torch = pytest.importorskip("torch")
    from ventorum import gpu

    if not gpu.has_kernels("panel3d"):
        pytest.skip(gpu.kernels_reason("panel3d"))
    if not torch.cuda.is_available():
        pytest.skip("A CUDA GPU is not available.")
    if torch.cuda.mem_get_info()[0] < 512 * 2**20:
        pytest.skip("Less than 512 MiB are free on the shared GPU.")
    return _solver(mesh, backend="gpu", dtype=getattr(torch, precision))


@pytest.mark.gpu
@pytest.mark.parametrize(("precision", "tol"), [("float64", 1e-10), ("float32", 1e-6)])
@pytest.mark.parametrize(("surface", "half"), [(_wing(), True), (_wing(0.3), False), (_swept_wing(), True)],
                         ids=["half", "full", "swept"])
def test_gpu_solve_of_a_junction_matches_the_cpu(surface, half, precision, tol):
    """The GPU gives the loads, the pressures and the root wake strength of the CPU in both precisions.

    The root wake strip has more panels than the other strips, so the strip
    sums of the device take the path for strips of different length.
    """
    mesh = _mesh(surface, half=half)
    conditions = [_condition(a) for a in (0.0, 4.0, 8.0)]
    device = _gpu_solver(mesh, precision)
    lengths = {len(strip) for strip in device.wake.strip_panel_indices}
    assert len(lengths) == 2
    for a, b in zip(device.solve_conditions(conditions), _solver(mesh).solve_conditions(conditions)):
        assert abs(a.CL - b.CL) <= tol
        assert abs(a.CDi_trefftz - b.CDi_trefftz) <= tol
        assert abs(a.Cm - b.Cm) <= 10.0 * tol
        assert abs(a.CD_pressure - b.CD_pressure) <= 10.0 * tol
        np.testing.assert_allclose(a.cp, b.cp, rtol=0.0, atol=2e3 * tol)
        np.testing.assert_allclose(a.mu_w, b.mu_w, rtol=0.0, atol=1e2 * tol)
    assert device._gpu_dtype == getattr(pytest.importorskip("torch"), precision)


@pytest.mark.gpu
def test_gpu_single_condition_of_a_junction_matches_the_cpu():
    """One condition on the full mesh agrees with the CPU in float64, and the GPU refuses the same flows."""
    mesh = _mesh()
    device = _gpu_solver(mesh, "float64")
    a, b = device.solve(_condition(4.0)), _solver(mesh).solve(_condition(4.0))
    for name in ("CL", "CY", "Cl", "Cm", "Cn", "CDi_trefftz", "CD_pressure"):
        assert getattr(a, name) == pytest.approx(getattr(b, name), abs=1e-9)
    for changes in (dict(beta=0.05), dict(q=0.2)):
        with pytest.raises(ValidityError, match="not checked for a wing-body junction"):
            device.solve(_condition(3.0, **changes))


# --------------------------------------------------------------------------
# Pressure Kutta condition with a junction
# --------------------------------------------------------------------------

def test_pressure_kutta_with_a_junction_acts_as_on_the_joined_exposed_wing():
    """The pressure Kutta condition closes, changes the lift as on the joined wing and keeps the body jump.

    The condition corrects the wake strengths of the strips. The jump of the
    body doublet at the side line follows the corrected strength of the root
    strip, although no equation asks for it.
    """
    from ventorum.panel3d.mesh import mesh_lifting_surface
    from ventorum.panel3d.post import surface_gradient

    k, tau = 3, 1.0 / 6.0
    mesh = _mesh(half=True, k=k)
    exposed = _wing(0.5 / (0.5 / tau - 0.5))
    joined = mesh_lifting_surface(exposed, _coords(exposed), n_chord=_LEVELS[k]["n_chord"],
                                  n_span=_LEVELS[k]["n_span"], half=True)
    condition = _condition(4.0)
    ratio = []
    for case in (mesh, joined):
        morino, pressure = (_solver(case, kutta=kutta).solve(condition) for kutta in ("morino", "pressure"))
        assert pressure.kutta_converged and pressure.kutta_residual < 1e-6
        ratio.append(pressure.CL / morino.CL)
    assert 1.0 < ratio[0] < 1.02
    assert ratio[0] == pytest.approx(ratio[1], abs=0.003)

    solver = _solver(mesh, kutta="pressure")
    result = solver.solve(condition)
    owners, _ = _edges(mesh.panels)
    gradient = surface_gradient(solver._grad_op, np.concatenate([result.mu, result.mu]))
    root = _root_strips(solver)[0][0]
    for a, b in np.asarray(mesh.cut_edges)[:-1].tolist():
        middle = 0.5 * (mesh.nodes[a] + mesh.nodes[b])
        value = {}
        for p in owners[(min(a, b), max(a, b))]:
            value[solver.centroids[p, 2] > 0.0] = result.mu[p] + gradient[p] @ (middle - solver.centroids[p])
        assert (value[True] - value[False]) / result.mu_w[root] == pytest.approx(1.0, abs=0.01)


# --------------------------------------------------------------------------
# Loads of the configuration (validation/panel3d_wing_body.py)
# --------------------------------------------------------------------------

@pytest.mark.slow
def test_loads_of_a_wing_on_a_body_pass_the_checks_of_the_validation_script():
    """Lift ratio, linearity, suction, drag, body moment and closure at a body radius of 1/6 of the semi-span.

    Two checks have no data in these rows: the change of the neutral point
    needs a finer level, and one check is for the ratio 0.3. The script says
    so, and does not count them as passed or failed.
    """
    from validation import panel3d_wing_body as script

    rows = [script.measure(level, 1.0 / 6.0) for level in (3, 4)]
    checks = {c["item"]: c for c in script.acceptance(rows)}
    assert checks.pop("7")["ok"] is None and checks.pop("5b")["ok"] is None
    assert script.acceptance_table(rows).count("| not measured |") == 2
    assert len(checks) == 15
    failed = [f"{c['check']}: {c['value']} against {c['limit']}" for c in checks.values() if not c["ok"]]
    assert not failed, failed
    # Without the list of cut edges, stencils cross the side line.
    assert all(r["entries_across_without_list"] > 0 for r in rows)


@pytest.mark.slow
def test_two_checks_fail_at_a_body_radius_of_0_3_as_the_theory_page_says():
    """The largest measured body fails the checks 2b and 6a on the working levels, and no other check.

    The jump at the line and the drag with the load on the wake, which the
    page names as the better values, are smaller than the two failed values.
    """
    from pathlib import Path

    from validation import panel3d_wing_body as script

    rows = [script.measure(level, 0.3) for level in (3, 4)]
    assert [c["item"] for c in script.acceptance(rows) if c["ok"] is False] == ["2b", "6a"]
    assert rows[1]["jump_aft_line"] < 0.25 * rows[1]["jump_aft"]
    assert all(c["balance"] < 0.6 * c["plain"] for c in script.additional_checks(rows))
    page = (Path(__file__).resolve().parents[1] / "docs" / "theory" / "panel3d.md").read_text(encoding="utf-8")
    assert "Two checks fail at $r/s = 0.3$" in page and "(check 2b," in page and "(check 6a," in page


def test_load_on_the_rigid_wake_closes_the_drag_balance_of_a_wing_on_a_body():
    """The momentum balance with the load on the wake holds as on the joined exposed wing, and better on a finer mesh.

    The case has the largest checked body, where the wake carries the largest
    part of the lift.
    """
    from validation import panel3d_wing_body as script

    rows = [script.measure(level, 0.3) for level in (3, 4)]
    at4 = script.ALPHAS.index(4.0) - 1
    gap = [abs(r["balance"][at4] - r["balance_joined"][at4]) for r in rows]
    plain = [abs(r["near"][at4] - r["near_joined"][at4]) for r in rows]
    assert gap[0] < 0.6 * plain[0] and gap[1] < 0.6 * plain[1]
    assert gap[1] < gap[0]


def _made_up_row(level: int, tau: float, **changes) -> dict:
    """Return a made-up result of one case that is inside every limit of the acceptance table.

    The lists over the angle of attack hold the values at 2, 4, 6 and 8 deg.
    """
    row = {
        "level": level, "tau": tau, "n_panels": 100, "entries_across": 0, "jump_first": 0.02, "jump_aft": 0.005,
        "jump_first_line": 0.002, "jump_aft_line": 0.001, "cp_min_body": [-0.5, -1.0], "cp_min_root": [-1.0, -4.0],
        "linearity": 0.992, "linearity_joined": 0.992, "deviation": 0.002, "pnk_error": [0.01] * 4,
        "body_share": [1.0] * 4, "near": [1.0] * 4, "near_joined": [1.0] * 4, "balance": [1.0] * 4,
        "balance_joined": [1.0] * 4, "body_axial": [-0.2] * 4, "strip_sum": [0.0] * 4, "x_np": 3.5, "CL_alpha": 4.7,
        "body_moment": -0.3, "edges": {"open": 0, "non_manifold": 0, "conflicts": 0}, "alone_CL": 0.0,
    }
    assert set(changes) <= set(row)
    return row | changes


def _at(angle: int, value: float, other: float = 0.0) -> list[float]:
    """Return a list over 2, 4, 6 and 8 deg with *value* at one angle [deg] and *other* at the other ones."""
    return [value if a == angle else other for a in (2, 4, 6, 8)]


#: Each check of the acceptance table: its item, a change just inside its limit and a change just outside. The change
#: is for the row of level 4, at the ratio 0.3 for the item 5b and at 1/6 for the other ones.
_LIMITS = {
    "operator entry across the line": ("1", {}, {"entries_across": 1}),
    "jump at the first panel": ("2a", {"jump_first": 0.0399}, {"jump_first": 0.0401}),
    "jump beyond one chord": ("2b", {"jump_aft": 0.0149}, {"jump_aft": 0.0151}),
    "suction of the body": ("3", {"cp_min_body": [-0.5, -4.0]}, {"cp_min_body": [-0.5, -4.01]}),
    "linear lift, above": ("4a", {"linearity": 0.9939}, {"linearity": 0.9941}),
    "linear lift, below": ("4a", {"linearity": 0.9901}, {"linearity": 0.9899}),
    "deviation from a line": ("4b", {"deviation": 0.0049}, {"deviation": 0.0051}),
    "lift ratio at 4 deg": ("5a", {"pnk_error": _at(4, 0.0599, 0.059)}, {"pnk_error": _at(4, 0.0601, 0.059)}),
    "lift ratio at 8 deg": ("5a", {"pnk_error": _at(8, -0.0599, -0.059)}, {"pnk_error": _at(8, -0.0601, -0.059)}),
    "lift ratio at 0.3, 4 deg": ("5b", {"pnk_error": _at(4, 0.0999, 0.099)}, {"pnk_error": _at(4, 0.1001, 0.099)}),
    "lift ratio at 0.3, 8 deg": ("5b", {"pnk_error": _at(8, -0.0999, -0.099)}, {"pnk_error": _at(8, -0.1001, -0.099)}),
    "change of the ratio": ("5c", {"pnk_error": _at(8, 0.0129, 0.01)}, {"pnk_error": _at(8, 0.0131, 0.01)}),
    "near-field drag at 4 deg": ("6a", {"near": _at(4, 0.801, 1.0)}, {"near": _at(4, 0.799, 1.0)}),
    "near-field drag at 8 deg": ("6a", {"near": _at(8, 1.199, 1.0)}, {"near": _at(8, 1.201, 1.0)}),
    "axial force at 4 deg": ("6b", {"body_axial": _at(4, -0.399)}, {"body_axial": _at(4, -0.401)}),
    "axial force at 8 deg": ("6b", {"body_axial": _at(8, 0.399)}, {"body_axial": _at(8, 0.401)}),
    "strip sum": ("6c", {"strip_sum": _at(2, 0.99e-4)}, {"strip_sum": _at(2, -1.01e-4)}),
    "neutral point": ("7", {"x_np": 3.5099}, {"x_np": 3.4899}),
    "sign of the body moment": ("8a", {}, {"body_moment": 0.001}),
    "large body moment": ("8b", {"body_moment": -0.449}, {"body_moment": -0.451}),
    "small body moment": ("8b", {"body_moment": -0.201}, {"body_moment": -0.199}),
    "open edge": ("9", {}, {"edges": {"open": 1, "non_manifold": 0, "conflicts": 0}}),
    "edge of three panels": ("9", {}, {"edges": {"open": 0, "non_manifold": 1, "conflicts": 0}}),
    "orientation conflict": ("9", {}, {"edges": {"open": 0, "non_manifold": 0, "conflicts": 1}}),
    "lift of the body alone": ("10", {"alone_CL": -0.99e-4}, {"alone_CL": -1.0e-4}),
}


def _made_up_rows(item: str, change: dict) -> list[dict]:
    """Return rows of two levels at the ratios 1/6 and 0.3 with a change in one row of level 4."""
    changed = 0.3 if item == "5b" else 1.0 / 6.0
    return [_made_up_row(level, tau, **(change if (level, tau) == (4, changed) else {}))
            for level in (4, 6) for tau in (1.0 / 6.0, 0.3)]


@pytest.mark.parametrize("case", list(_LIMITS))
def test_each_check_of_the_acceptance_table_fails_outside_its_limit(case, tmp_path, capsys, monkeypatch):
    """A value just inside the limit passes, and one just outside fails this check, the table and the exit code.

    The rows are made up, and the script reads them from its data file: no
    solve runs. A positive body moment is also outside the range of the
    check 8b.
    """
    import json

    from validation import panel3d_wing_body as script

    def no_solve(*args, **kwargs):
        raise AssertionError("The rows of the data file need no solve.")

    monkeypatch.setattr(script, "measure", no_solve)
    item, inside, outside = _LIMITS[case]
    for change, failed in ((inside, set()), (outside, {"8a", "8b"} if item == "8a" else {item})):
        rows = _made_up_rows(item, change)
        checks = script.acceptance(rows)
        assert {c["item"] for c in checks if c["ok"] is not True} == failed
        file = tmp_path / f"rows{len(failed)}.json"
        file.write_text(json.dumps(rows))
        code = script.main(["--levels", "4", "6", "--taus", "1/6", "0.3", "--data", str(file)])
        lines = [line for line in capsys.readouterr().out.splitlines() if line.endswith("| FAIL |")]
        assert code == int(bool(failed))
        assert {line.split("|")[1].strip() for line in lines} == failed


def test_acceptance_table_has_every_check_and_uses_the_levels_of_each_check():
    """The table has 17 checks. The jump of the doublets counts from level 4, the loads from level 3."""
    from validation import panel3d_wing_body as script

    checks = script.acceptance(_made_up_rows("1", {}))
    assert [c["item"] for c in checks] == ["1", "2a", "2b", "3", "4a", "4b", "5a", "5b", "5c", "6a", "6b", "6c", "7",
                                           "8a", "8b", "9", "10"]
    assert {item for item, _, _ in _LIMITS.values()} == {c["item"] for c in checks}
    wide = {"jump_first": 0.05, "jump_aft": 0.02}
    rows = [*_made_up_rows("1", {}), _made_up_row(3, 1.0 / 6.0, **wide)]
    assert all(c["ok"] for c in script.acceptance(rows))
    rows = [*_made_up_rows("1", {}), _made_up_row(3, 1.0 / 6.0, near=_at(4, 1.3, 1.0))]
    assert [c["item"] for c in script.acceptance(rows) if not c["ok"]] == ["6a"]


def test_root_strip_table_marks_a_value_above_its_limit(monkeypatch):
    """The table of the root strip marks each excess, and the jump only from level 4 and at the default counts."""
    from validation import panel3d_wing_body as script

    def made_up(mesh, tau, *, shape, spacing):
        row = _made_up_row(mesh, tau, jump_aft=0.0151, near=_at(8, 0.79, 1.0))
        return row | {"shape": shape.name, "spacing": spacing or "automatic", "root_strip": 0.05,
                      "root_strip_ratio": 0.5}

    monkeypatch.setattr(script, "measure", made_up)
    text, rows = script.root_strip_table(meshes=(3, 4, script.DEFAULT), taus=("0.2",), spacings=(None,))
    lines = [line for line in text.splitlines() if " wing | 0.2 |" in line]
    assert len(rows) == len(lines) == 6
    assert [line.count("(over)") for line in lines] == [1, 2, 2] * 2
    assert "| 50.0 | 0.500 | 2.00 / 1.51 (over) | 0.000 / -0.210 (over) |" in lines[1]
    # The change of the neutral point needs the levels 4 and 6.
    moved = [_made_up_row(level, 0.2, x_np=x) | {"shape": "A", "spacing": "automatic"}
             for level, x in ((4, 3.5), (6, 3.511))]
    assert script._shift_lines(moved)[-1] == "| A | 0.2 | automatic | 0.0110 (over) |"
    assert len(script._shift_lines(moved[:1])) == 2


def test_lift_of_the_body_alone_is_measured_on_stations_that_are_not_symmetric():
    """The check of the body alone has a small lift that is not zero by the symmetry of the mesh.

    A wing at the middle of the spheroid gives body stations that are
    symmetric fore and aft. The lift of the body alone is then zero on each
    mesh, and the check cannot fail.
    """
    from validation import panel3d_wing_body as script

    row = script.measure(2, 0.2)
    assert 1e-7 < abs(row["alone_CL"]) < 1e-4


def test_convergence_table_says_why_it_has_no_extrapolated_value():
    """Two levels are too few for the extrapolation, and three levels can be not monotonic."""
    from validation import panel3d_wing_body as script

    rows = [_made_up_row(level, 0.2, x_np=x) for level, x in ((3, 3.50), (4, 3.52), (6, 3.51))]
    table = script.convergence_table(rows[:2])
    assert table.count("needs three levels") == 3 and "not monotonic" not in table
    table = script.convergence_table(rows)
    assert "needs three levels" not in table and table.count("not monotonic") == 3


def test_checks_of_a_coarse_level_are_not_measured():
    """A coarse level enters only the checks that hold at each level; the other checks have no data."""
    from validation import panel3d_wing_body as script

    row = {"level": 2, "tau": 0.2, "entries_across": 0, "cp_min_body": [-1.0], "cp_min_root": [-2.0],
           "strip_sum": [0.0], "x_np": 3.5, "edges": {"open": 0}, "alone_CL": 0.0}
    checks = {c["item"]: c["ok"] for c in script.acceptance([row])}
    measured = {"1", "3", "6c", "9", "10"}
    assert {item for item, ok in checks.items() if ok} == measured
    assert all(ok is None for item, ok in checks.items() if item not in measured)


def test_extrapolation_of_the_validation_script_recovers_a_power_law():
    """Values f + c h^p on three levels with unequal ratios give back f and p."""
    from validation.panel3d_wing_body import extrapolate

    levels = [4, 6, 8]
    order, value, index = extrapolate(levels, [2.0 + 3.0 * (1.0 / k) ** 1.5 for k in levels])
    assert order == pytest.approx(1.5, abs=1e-6)
    assert value == pytest.approx(2.0, abs=1e-6)
    assert index == pytest.approx(1.25 * abs(value - 2.0 - 3.0 * (1.0 / 8.0) ** 1.5) / (2.0 + 3.0 * (1 / 8) ** 1.5),
                                  rel=1e-6)
    assert np.isnan(extrapolate(levels, [1.0, 2.0, 1.5])[0])
    assert np.isnan(extrapolate(levels[:2], [1.0, 2.0])[1])
