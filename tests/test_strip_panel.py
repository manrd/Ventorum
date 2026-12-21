"""Steady Morino response to wall and wake transpiration."""

import numpy as np

from ventorum.airfoil.naca import naca4
from ventorum.core.datatypes import FlightCondition, LiftingSurface, WingSection
from ventorum.panel3d.kernels import doublet_velocity, source_potential, source_velocity
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.post import surface_gradient
from ventorum.panel3d.solver import PanelSolver
from ventorum.viscous.strip_panel import StripPanel


def _wing():
    wing = LiftingSurface(
        semi_span=2.0, sweep_le=0.18, dihedral=0.09,
        sections=[WingSection(0.0, 1.0), WingSection(1.0, 0.8)],
    )
    return mesh_lifting_surface(wing, naca4("0012", closed_te=True), n_chord=6, n_span=3, half=True)


def _response(solver, condition, refactorize=True):
    """Build the map in the steady evaluator and verify zero displacement.

    *refactorize* is True when the ordinary solve drops its factors, so the
    evaluator needs one new factorization. The pressure Kutta keeps them.
    """
    reference = solver.solve(condition)
    tangent = np.cross([0.0, 1.0, 0.0], solver.normals)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-15)
    wake_s = np.tile([0.0, 0.03, 0.21, 1.0], (len(solver.wake.wake_up), 1))
    operator = None

    def evaluate(solver, cfg, condition):
        nonlocal operator
        if operator is None:
            operator = StripPanel(solver, cfg, tangent, wake_s)
        return operator.result(condition, np.zeros(len(operator.response)))

    # The ordinary Morino solve released the factors. The evaluator needs
    # them again. Both conditions must share one new factorization.
    count = solver.factorization_count
    solver._viscous_evaluator = evaluate
    actual, _ = solver.solve_conditions([condition, FlightCondition(V_inf=9.0, alpha=0.1)])
    assert solver.factorization_count == count + (1 if refactorize else 0)
    for key in ("CL", "CD_pressure", "CDi_trefftz", "Cm", "CY", "Cl", "Cn", "mu", "sigma", "mu_w", "velocity", "cp"):
        np.testing.assert_allclose(getattr(actual, key), getattr(reference, key), rtol=1e-12, atol=1e-14)
    return operator, tangent, wake_s


def test_wall_and_wake_columns():
    """Compare each source column with a direct solve on the full wing."""
    solver = PanelSolver(_wing())._full_mesh_solver()
    condition = FlightCondition(V_inf=13.0, alpha=0.06, beta=0.02)
    op, tangent, wake_s = _response(solver, condition)
    wake = solver.wake
    panels = []
    for left, right, row in zip(wake.p_left, wake.p_right, wake_s):
        for a, b in zip(row[:-1], row[1:]):
            panels.append([left + [a, 0, 0], left + [b, 0, 0], right + [b, 0, 0], right + [a, 0, 0]])
    points = np.mean(panels, axis=1)
    sources = np.concatenate([solver.body_verts, panels])
    # The default far ratio of the 3D panel solver changed from 5 to 6 (the
    # accuracy rule of the far-field card): the direct kernel calls below
    # use the ratio of the solver whose matrix they check.
    mu = np.linalg.solve(solver.A, -source_potential(solver.centroids, sources, far_ratio=solver.far_ratio))
    grad = surface_gradient(solver._grad_op, mu)
    body = -np.einsum("ijk,ij->ik", grad, tangent)
    gamma = mu[wake.wake_up] - mu[wake.wake_lo]
    axial = source_velocity(points, sources, far_ratio=solver.far_ratio)[:, :, 0]
    axial += doublet_velocity(points, solver.body_verts, far_ratio=solver.far_ratio)[:, :, 0] @ mu
    axial += doublet_velocity(points, wake.panels, far_ratio=solver.far_ratio)[:, :, 0] @ gamma
    np.testing.assert_allclose(op.response, np.vstack([body, axial]), atol=1e-12, rtol=1e-12)
    # Displace one wall panel. A second strip must respond.
    assert abs(body[wake.wake_up[1], wake.wake_up[0]]) > 1e-8
    n = len(solver.centroids)
    source = np.linspace(-0.1, 0.2, len(sources))
    result = op.result(condition, source)
    projected = op.baseline(condition) + op.response @ source
    np.testing.assert_allclose(projected[:n], np.sum(result.velocity * tangent, axis=1), rtol=1e-12, atol=1e-12)
    onset = solver._condition_velocity(condition, points)
    direct = onset[:, 0] + axial @ np.r_[result.sigma, source[n:]]
    np.testing.assert_allclose(projected[n:], direct, rtol=1e-12, atol=1e-12)


def test_mirrored_transpiration():
    """Fold the full influence of both sheets onto the right half."""
    half = PanelSolver(_wing(), backend="numba")
    full = half._full_mesh_solver()
    condition = FlightCondition(V_inf=17.0, alpha=0.04)
    folded, _, wake_s = _response(half, condition)
    complete, _, _ = _response(full, condition)
    n = len(half.centroids)
    m = np.diff(wake_s, axis=1).size
    right = np.r_[0:n, 2*n:2*n+m]
    left = np.r_[n:2*n, 2*n+m:2*n+2*m]
    expected = complete.response[np.ix_(right, right)] + complete.response[np.ix_(right, left)]
    np.testing.assert_allclose(folded.response, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(folded.baseline(condition), complete.baseline(condition)[right], rtol=1e-12, atol=1e-12)
    source = np.linspace(-0.2, 0.1, n + m)
    mirrored = np.empty(2 * len(source))
    mirrored[left] = mirrored[right] = source
    a, b = folded.result(condition, source), complete.result(condition, mirrored)
    np.testing.assert_allclose(a.cp, b.cp[:n], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose([a.CL, a.Cm, a.CDi_trefftz], [b.CL, b.Cm, b.CDi_trefftz], rtol=1e-12, atol=1e-14)


def test_pressure_kutta_zero_source():
    """Zero transpiration gives the steady pressure Kutta result to round-off.

    The half-mesh operator uses the symmetric wake response and the edge
    fit of the steady solver. Its zero-source result must agree with the
    ordinary pressure Kutta solve on the same mesh (checked inside
    ``_response`` for the loads, doublets, wake strengths and Cp).
    """
    solver = PanelSolver(_wing(), kutta="pressure")
    _response(solver, FlightCondition(V_inf=13.0, alpha=0.06), refactorize=False)
