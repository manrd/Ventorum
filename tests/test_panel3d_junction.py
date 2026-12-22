"""Tests of the wing-body junction in the 3D panel solver: jump lines, root wake, loads and trust.

The mesh tests are in test_panel3d_junction_mesh.py. The acceptance values of
the released envelope come from validation/panel3d_wing_body.py.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_panel3d_junction_mesh import _LEVELS, _coords, _edges, _loop, _mesh, _swept_wing, _wing

from ventorum.core.errors import ValidityError
from ventorum.panel3d.post import _build_surface_gradient_operator_reference, build_surface_gradient_operator
from ventorum.panel3d.solver import PanelSolver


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
