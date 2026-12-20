"""Regression tests for pressure Kutta on a cambered wing near the ground."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.core.datatypes import FlightCondition, LiftingSurface, SolverSettings, WingSection
from ventorum.core.errors import ValidityError
from ventorum.panel3d.kutta import _edge_gradient, _iterate_pressure, _surface_cp
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.post import compute_surface_velocity_and_cp, surface_gradient
from ventorum.panel3d.solver import PanelSolver
from ventorum.solvers.factory import make_solver


@pytest.fixture(scope="module", params=[0.6, None], ids=["ground", "free"])
def wing_case(request):
    """Use a small half mesh with the tip failure and a converged free-air control."""
    h = request.param
    wing = LiftingSurface(
        semi_span=4.0,
        sections=[WingSection(y_frac=y, chord=1.0, shape="2412") for y in (0.0, 1.0)],
        is_symmetric=True,
    )
    nc, ns = (16, 60) if h is not None else (20, 40)
    mesh = mesh_lifting_surface(wing, airfoil("2412").coords, n_chord=nc, n_span=ns, half=True)
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=h)
    kwargs = dict(kutta="pressure", S_ref=8.0, b_ref=8.0, c_ref=1.0)
    solver = PanelSolver(mesh, backend="numba", **kwargs)
    result = solver.solve(cond)
    assert solver.factorization_count == 1
    assert solver._pressure_solve_count == 1
    return solver, cond, kwargs, result


def _check_closure(solver, cond, result):
    mesh = solver.mesh
    up, lo = mesh.wake_edges[:, :2].T
    assert result.kutta_converged
    jump = np.max(np.abs(result.cp[up] - result.cp[lo]))
    assert jump < 1e-6
    assert result.kutta_residual == pytest.approx(jump, abs=1e-13)
    cp = 1.0 - np.sum(result.velocity**2, axis=1) / cond.V_inf**2
    np.testing.assert_allclose(result.cp, cp, atol=1e-13, rtol=1e-13)
    # Recompute the ordinary gradient from the corrected doublets. Both
    # fixtures have symmetric flow. The returned Cp uses the edge fit.
    onset = solver._condition_velocity(cond, solver._full_geom.centroid)
    _, plain = _surface_cp(
        solver._grad_op, np.tile(result.mu, 2), onset, solver._full_geom.normal, cond.V_inf,
    )
    panel_jump = np.max(np.abs(plain[up] - plain[lo]))
    assert panel_jump > 1e-2
    assert result.kutta_panel_residual == pytest.approx(panel_jump, rel=1e-12, abs=1e-12)
    assert f"{panel_jump:.6g}" in result.trust_note
    assert "panel gradient" in result.trust_note
    assert "edge potential" in result.trust_note
    assert not result.reverse_flow_strips
    if cond.h is None:
        # The common edge replaces the independent gradients in free air too.
        assert result.kutta_iters == 4
        # The default far ratio of the 3D panel solver changed from 5 to 6
        # (the accuracy rule of the far-field card): the stored values are
        # taken again with the new default.
        assert result.CL == pytest.approx(0.5191681760484329, abs=1e-6)
        assert result.cp.min() == pytest.approx(-1.7834181270419283, abs=1e-6)
    else:
        # The failed iteration gave a large circulation spike on the last strip.
        assert abs(result.mu_w[-1]) < abs(result.mu_w[-2])
        assert np.all(result.velocity[np.r_[up, lo], 0] > 0.0)
        assert "edge potential" in result.trust_note


def test_cpu_pressure_closure(wing_case):
    solver, cond, _, ref = wing_case
    mesh = solver.mesh
    _check_closure(solver, cond, ref)
    # Extrapolate the returned gradients to the actual shedding edge [m].
    up, lo, a, b = mesh.wake_edges.T
    mid = (mesh.nodes[a] + mesh.nodes[b]) / 2.0
    centers = mesh.nodes[mesh.panels].mean(axis=1)
    onset = cond.V_inf * np.array([np.cos(cond.alpha), 0.0, np.sin(cond.alpha)])
    grad = onset - ref.velocity
    at_edge = ref.mu[up] + np.sum(grad[up] * (mid - centers[up]), axis=1)
    at_edge -= ref.mu[lo] + np.sum(grad[lo] * (mid - centers[lo]), axis=1)
    np.testing.assert_allclose(at_edge, ref.mu_w, atol=1e-12, rtol=1e-12)


def test_panel_gradient_reference(wing_case):
    """Keep the former controls for the independent-gradient equations."""
    from ventorum.panel3d.kutta import solve_pressure_kutta
    from ventorum.panel3d.post import integrate_forces_and_moments

    solver, cond, _, result = wing_case
    cfg = next(iter(solver._configs.values()))
    _, z, up, lo, _ = cfg.pressure_wake["sym"]
    mu = solver._reconstruct_full_mu(cfg.unit_mu, solver._condition_coeffs(cond))
    geom = solver._full_geom
    onset = solver._condition_velocity(cond, geom.centroid)
    raw = solve_pressure_kutta(mu, z, solver._grad_op, up, lo, geom.normal, onset, cond.V_inf)
    if cond.h is not None:
        assert not raw.converged and raw.residual > 1e-6
        return
    _, cp = _surface_cp(solver._grad_op, raw.mu_full, onset, geom.normal, cond.V_inf)
    loads = integrate_forces_and_moments(
        cp, geom.area, geom.normal, solver._moment_points, cond, solver.S_ref, solver.b_ref, solver.c_ref,
    )
    assert raw.converged and raw.n_iters == 3
    # The default far ratio of the 3D panel solver changed from 5 to 6 (the
    # accuracy rule of the far-field card): the stored values are taken again.
    assert loads["CL"] == pytest.approx(0.5129492440863685, abs=1e-6)
    assert cp.min() == pytest.approx(-1.3294599779113851, abs=1e-6)
    assert abs(result.CL - loads["CL"]) > 1e-6


def _need_cuda():
    torch = pytest.importorskip("torch")
    from ventorum import gpu

    if not torch.cuda.is_available() or not gpu.has_kernels("panel3d"):
        pytest.skip("The CUDA panel kernels are not available.")
    return gpu


@pytest.mark.gpu
def test_selected_gpu_float64_pressure_closure(wing_case):
    _need_cuda()
    cpu, cond, kwargs, _ = wing_case
    solver = PanelSolver(cpu.mesh, backend="gpu", dtype="float64", **kwargs)
    _check_closure(solver, cond, solver.solve(cond))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype,tol", [pytest.param("float64", 1e-12, marks=pytest.mark.slow), ("float32", 1e-5)])
def test_gpu_pressure_closure(wing_case, dtype, tol, monkeypatch):
    gpu = _need_cuda()
    cpu, cond, kwargs, ref = wing_case
    mesh = cpu.mesh
    if dtype == "float64":
        # Compare like assembly formulas at the round-off bound.
        monkeypatch.setattr(gpu, "kernel_backend", lambda family: "torch")
        reference = PanelSolver(mesh, backend="numpy", **kwargs)
        ref = reference.solve(cond)
        _check_closure(reference, cond, ref)
    solver = PanelSolver(mesh, backend="gpu", dtype=dtype, **kwargs)
    result = solver.solve(cond)
    _check_closure(solver, cond, result)
    for name in ("CL", "Cm", "CD_pressure", "CDi_trefftz", "cp", "velocity", "mu", "mu_w"):
        expected = getattr(ref, name)
        error = np.max(np.abs(getattr(result, name) - expected))
        assert error <= max(1e-14, tol * np.max(np.abs(expected))), name


@pytest.mark.parametrize("auxiliary", [False, True])
def test_pressure_sensitivity_with_ground_images(auxiliary):
    """Check the folded system and the pressure Jacobian on a split wake."""
    wing = LiftingSurface(semi_span=4.0, sections=[WingSection(y, 1.0) for y in (0.0, 1.0)])
    mesh = mesh_lifting_surface(wing, airfoil("2412").coords, n_chord=8, n_span=7, half=True)
    solver = PanelSolver(mesh, kutta="pressure", n_wake=3)
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=0.6)
    solver.solve(cond)
    cfg = next(iter(solver._configs.values()))
    z, z_full, up, lo, expand = cfg.pressure_wake["sym"]
    solver._config_strips(cfg)
    assert set(cfg.strips) == {"self", "m", "g", "yg"}
    d = sum(cfg.strips.values())
    body, _ = solver._body_system("sym")
    image, mirror = solver._ground_images(cfg)
    ground, _ = solver._pair_system(image, mirror, *solver._parity_sign_cols("sym"))
    np.testing.assert_allclose((body + ground) @ z + d @ (z[up] - z[lo]), -d, atol=1e-12, rtol=1e-12)

    mu = solver._reconstruct_full_mu(cfg.unit_mu, solver._condition_coeffs(cond))
    onset = solver._condition_velocity(cond, solver._full_geom.centroid)
    normal = solver._full_geom.normal
    v0, _ = _surface_cp(solver._grad_op, mu, onset, normal, cond.V_inf)
    strip = expand(np.arange(len(up)))
    edge = _edge_gradient(solver._full_mesh, solver._full_geom, cfg.full_wake, strip, v0, onset, False)

    def fields(delta):
        grad = surface_gradient(solver._grad_op, mu + z_full @ delta)
        if auxiliary:
            edge.apply(grad, delta)
        v, cp = compute_surface_velocity_and_cp(onset, normal, grad, cond.V_inf)
        return v, cp[up] - cp[lo]

    v, _ = fields(np.zeros(len(up)))
    g = surface_gradient(solver._grad_op, z_full)
    if auxiliary:
        edge.apply(g, np.eye(len(up)))
    jac = 2 * (np.einsum("ij,ijk->ik", v[up], g[up]) - np.einsum("ij,ijk->ik", v[lo], g[lo])) / cond.V_inf**2
    # The central difference is exact for a quadratic residual. Use 1 m^2/s.
    fd = np.column_stack([(fields(d)[1] - fields(-d)[1]) / 2 for d in np.eye(len(up))])
    np.testing.assert_allclose(jac, fd, atol=1e-12, rtol=1e-12)


def test_edge_iteration_stops_when_no_step_can_reduce_the_jump():
    """A stalled auxiliary solve must not take a rejected step."""
    from scipy.sparse import csr_matrix

    from ventorum.panel3d.kutta import _EdgeGradient

    # The first panel has only crossflow. Its pressure is already at its
    # maximum. A transverse correction cannot raise it to the other pressure.
    pair = np.array([[0, 1]])
    offsets = np.array([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    edge = _EdgeGradient(pair, offsets, offsets, pair[:, 0], offsets[:, 0], np.array([0]))
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    onset = np.array([[0.0, 2.0, 0.0], [1.0, 0.0, 0.0]])
    state = _iterate_pressure(
        np.zeros(2), np.zeros((2, 1)), csr_matrix((6, 2)), pair[:, 0], pair[:, 1],
        normals, onset, 1.0, False, edge=edge,
    )
    assert not state.converged and state.residual == 3.0
    assert state.n_iters == state.lstsq_steps == 1
    np.testing.assert_array_equal(state.delta, [0.0])


@pytest.mark.parametrize("initial", [0.005, 0.0, -0.005])
def test_edge_iteration_resolves_a_small_initial_outflow(initial):
    """Select positive outflow even at a stationary point of the pressure."""
    from scipy.sparse import csr_matrix

    from ventorum.panel3d.kutta import _EdgeGradient

    pair = np.array([[0, 1]])
    offsets = np.array([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    edge = _EdgeGradient(pair, offsets, offsets, pair[:, 0], offsets[:, 0], np.array([0]))
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    onset = np.array([[initial, 0.0, 0.0], [1.0, 0.0, 0.0]])
    state = _iterate_pressure(
        np.zeros(2), np.zeros((2, 1)), csr_matrix((6, 2)), pair[:, 0], pair[:, 1],
        normals, onset, 1.0, False, edge=edge,
    )
    assert state.converged and state.residual < 1e-6
    if initial == 0.005:
        assert state.delta[0] == pytest.approx(-0.995, abs=1e-6)
    assert initial - state.delta[0] == pytest.approx(1.0, abs=1e-6)


def test_tip_outflow_through_ground_height_change():
    """Check wake continuity on a small half mesh at 10 deg incidence."""
    wing = LiftingSurface(
        semi_span=4.0, sections=[WingSection(y, 1.0, shape="2412") for y in (0.0, 1.0)],
    )
    mesh = mesh_lifting_surface(wing, airfoil("2412").coords, n_chord=12, n_span=80, half=True)
    solver = PanelSolver(mesh, kutta="pressure", backend="numba")
    conditions = [FlightCondition(V_inf=30.0, alpha=np.radians(10.0), h=h) for h in (0.49, 0.48, 0.47)]
    results = solver.solve_conditions(conditions)
    for result in results:
        assert result.kutta_converged and result.kutta_error is None
        assert result.kutta_residual < 1e-6
        assert result.velocity[mesh.wake_edges[-1, 1], 0] > 0
    assert np.max(np.abs(np.diff([r.mu_w[-1] for r in results]))) < 0.01


def test_coupled_speeds_keep_outflow_across_a_singular_pressure_step():
    """Vary the target speed through a zero derivative of the pressure jump."""
    from scipy.sparse import csr_matrix

    from ventorum.panel3d.kutta import _EdgeGradient

    pair = np.array([[0, 1]])
    offsets = np.array([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    edge = _EdgeGradient(pair, offsets, offsets, pair[:, 0], offsets[:, 0], np.array([0]))
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    # After the fit the speeds are u - 100 delta / 99 and 100 - delta / 99
    # in m/s. Their squared difference has zero derivative at u = 1 m/s.
    op = csr_matrix(([1.0 / 99], ([3], [1])), shape=(6, 2))
    for u in (1.01, 1.0, 0.99):
        onset = np.array([[u, 0.0, 0.0], [100.0, 0.0, 0.0]])
        state = _iterate_pressure(
            np.zeros(2), np.ones((2, 1)), op, pair[:, 0], pair[:, 1],
            normals, onset, 30.0, False, edge=edge,
        )
        assert state.converged and state.residual < 1e-6
        np.testing.assert_allclose(state.delta, [u - 100.0], atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("side", [0, 1])
def test_outflow_jacobian_includes_the_opposite_side_and_crossflow(side):
    """Check both speed derivatives with a distinct onset on each side."""
    from ventorum.panel3d.kutta import _EdgeGradient

    pair = np.array([[0, 1]])
    offsets = np.array([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    edge = _EdgeGradient(pair, offsets, offsets, pair[:, side], (1 - 2 * side) * offsets[:, side], np.array([0]))
    v0 = np.array([[0.5, 1.0, 0.0], [4.0, 3.0, 0.0]])
    dv = np.array([[[1., 2.], [3., 4.], [0., 0.]], [[0., 1.], [2., 3.], [0., 0.]]])

    def evaluate(x):
        v = v0 + dv @ x
        cp = (np.array([100.0, 104.0]) - np.sum(v**2, axis=1)) / 100.0
        dcp = -2 * np.einsum("ij,ijk->ik", v, dv) / 100.0
        order = [side, 1 - side]
        up, lo = order
        return edge.outflow_step(v[order], dv[:1], 10.0, cp[[up]] - cp[[lo]], dcp[[up]] - dcp[[lo]])

    residual, jac = evaluate(np.zeros(2))
    assert residual[0] == pytest.approx((np.sqrt(20.0) - 0.5) / 10.0)
    fd = [(evaluate(d)[0] - evaluate(-d)[0]) / 2e-6 for d in 1e-6 * np.eye(2)]
    np.testing.assert_allclose(jac, np.column_stack(fd), rtol=1e-8, atol=1e-10)


def test_pressure_without_a_wake():
    """A closed body has no pressure equation or outflow test."""
    from ventorum.panel3d.mesh import PanelMesh
    from ventorum.reference.analytic3d import sphere_quad_mesh

    nodes, panels = sphere_quad_mesh(1.0, 6, 8)
    mesh = PanelMesh(nodes=nodes, panels=panels, component=np.zeros(len(panels), dtype=int),
                     kind=np.full(len(panels), "surface"), wake_edges=np.empty((0, 4), dtype=int))
    result = PanelSolver(mesh, kutta="pressure").solve(FlightCondition(V_inf=30.0, alpha=0.05))
    assert result.kutta_converged and result.kutta_iters == 0
    assert not result.reverse_flow_strips and result.kutta_panel_residual is None
    assert not result.trust_note


@pytest.fixture
def wing():
    """Return a rectangular wing of semi-span 4 m and chord 1 m."""
    return LiftingSurface(
        semi_span=4.0, sections=[WingSection(y, 1.0, shape="0012") for y in (0.0, 1.0)],
    )


def test_morino_has_no_pressure_note(wing):
    mesh = mesh_lifting_surface(wing, airfoil("0012").coords, n_chord=6, n_span=4, half=True)
    result = PanelSolver(mesh).solve(FlightCondition(V_inf=30.0, alpha=0.05))
    assert not result.trust_note
    assert result.kutta_panel_residual is None


def test_reverse_flow_keeps_the_closed_root(wing):
    """A reversed onset gives a root and a warning for both halves."""
    mesh = mesh_lifting_surface(wing, airfoil("0012").coords, n_chord=6, n_span=4, half=True)
    solver = PanelSolver(mesh, kutta="pressure")
    result = solver.solve(FlightCondition(V_inf=30.0, alpha=np.pi))
    assert result.kutta_converged and result.kutta_residual < 1e-6
    assert result.reverse_flow_strips == tuple(range(8))
    assert "reverse flow" in result.trust_note
    assert "0, 1, 2, 3, 4, 5, 6, 7" in result.trust_note


def test_swept_wing_reports_the_reverse_tip_strips():
    """Check transverse outflow on a swept wing at 0.6 m above the ground."""
    wing = LiftingSurface(
        semi_span=4.0, sweep_le=np.radians(30.0),
        sections=[WingSection(y, 1.0, shape="2412") for y in (0.0, 1.0)],
    )
    coords = airfoil("2412").coords
    mesh = mesh_lifting_surface(wing, [coords, coords], n_chord=20, n_span=40, half=True)
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(8.0), h=0.6)
    result = PanelSolver(mesh, kutta="pressure", backend="numba").solve(cond)
    assert result.kutta_converged and result.kutta_residual < 1e-6
    assert result.reverse_flow_strips == (38, 39, 78, 79)
    assert "38, 39, 78, 79" in result.trust_note
    assert np.isfinite(result.CL)


def test_reverse_flow_lowers_only_the_affected_rating(wing, monkeypatch):
    """Compare the same loads with and without a reverse strip on the left."""
    from ventorum.panel3d.kutta import _EdgeGradient

    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    settings = SolverSettings(n_panels=10, n_chord=16, panel_backend="numba",
                              panel_cache=False, panel_kutta="pressure")
    solver = make_solver("panel3d")
    clear = solver.solve(wing, cond, settings)
    from ventorum.solvers import panel3d

    evaluate = panel3d.evaluate_aerodynamic_trust

    def check(**kwargs):
        assert kwargs["reverse_flow_strips"] == (19,)
        kwargs["notes"] = list(map(str, kwargs["notes"]))
        return evaluate(**kwargs)

    monkeypatch.setattr(panel3d, "evaluate_aerodynamic_trust", check)
    monkeypatch.setattr(_EdgeGradient, "reverse_strips", lambda self, velocity: (19,))
    warned = solver.solve(wing, cond, settings)
    panel = warned.details["panel_result"]
    assert warned.converged and panel.kutta_converged
    assert panel.reverse_flow_strips == (19,)
    assert panel.kutta_panel_residual > panel.kutta_residual
    assert panel.trust_note in warned.totals.trust.warnings
    assert "19" in panel.trust_note
    assert warned.totals.trust.score < clear.totals.trust.score
    assert warned.totals.trust.rating != clear.totals.trust.rating
    assert warned.totals.CL == clear.totals.CL
    from ventorum.core.trust import TRUST_RATING_ORDER

    before = TRUST_RATING_ORDER.index(clear.totals.trust.rating)
    assert warned.totals.trust.rating == TRUST_RATING_ORDER[before - 1]


def test_explicit_reverse_strips_need_no_warning_text():
    """Apply the rating rule with only the full-wake strip indices."""
    from ventorum.core.trust import TRUST_RATING_ORDER, evaluate_aerodynamic_trust

    case = dict(AR=8.0, CL=0.4, CDi=0.01, n_panels=80, n_chord=40, solver_type="panel3d")
    clear = evaluate_aerodynamic_trust(**case)
    warned = evaluate_aerodynamic_trust(**case, reverse_flow_strips=(79, 159))
    assert warned.rating == TRUST_RATING_ORDER[TRUST_RATING_ORDER.index(clear.rating) - 1]
    assert warned.factors["pressure_kutta_reverse_flow"] == clear.score - warned.score


@pytest.mark.parametrize("bank", [False, True])
def test_pressure_batch_records_only_the_failed_condition(wing, monkeypatch, bank):
    """Preserve order and the other roots, also on a full-mesh fallback."""
    from ventorum.panel3d import solver as module

    primary = module.solve_pressure_kutta

    def failed(*args, **kwargs):
        state = primary(*args, **kwargs)
        if args[7] == 31.0:
            return replace(state, converged=False, residual=0.125, n_iters=2)
        return state

    monkeypatch.setattr(module, "solve_pressure_kutta", failed)
    mesh = mesh_lifting_surface(wing, airfoil("0012").coords, n_chord=6, n_span=4, half=True)
    solver = PanelSolver(mesh, kutta="pressure")
    conds = [FlightCondition(V_inf=v, alpha=0.04) for v in (30.0, 31.0, 32.0)]
    ground = (np.array([0.0, 0.1, np.sqrt(0.99)]), -2.0) if bank else None
    with pytest.warns(RuntimeWarning, match="Pressure Kutta did not converge"):
        good, bad, last = solver.solve_conditions(conds, grounds=[None, ground, None])
    assert good.kutta_converged and last.kutta_converged
    assert good.kutta_error is None and last.kutta_error is None
    assert not bad.kutta_converged and bad.condition is conds[1]
    assert "2 iterations" in bad.kutta_error and "No closed pressure" in bad.trust_note
    assert bad.kutta_iters == 2 and bad.kutta_residual == 0.125
    assert np.isnan(bad.CL) and np.isnan(bad.cp).all() and np.isnan(bad.mu_w).all()
    assert bad.cp.shape == good.cp.shape and bad.mu_w.shape == good.mu_w.shape
    np.testing.assert_array_equal(last.cp, solver.solve(conds[2]).cp)
    if not bank:
        settings = SolverSettings(n_panels=4, n_chord=6, panel_backend="numpy",
                                  panel_cache=False, panel_kutta="pressure")
        with pytest.warns(RuntimeWarning, match="Pressure Kutta"):
            batch = make_solver("panel3d").solve(wing, conds, settings)
        assert [r.converged for r in batch] == [True, False, True]
        assert batch[1].details["panel_result"].kutta_error == bad.kutta_error
        assert batch[1].totals.trust.rating == "UNRELIABLE"
        assert np.isfinite(batch[2].totals.CL)


def test_no_attached_pressure_solution(wing, monkeypatch):
    """A failed pressure closure cannot give a usable result, even with reverse flow."""
    from ventorum.panel3d import solver as module

    primary = module.solve_pressure_kutta
    monkeypatch.setattr(module, "solve_pressure_kutta", lambda *a, **kw: replace(primary(*a, **kw), converged=False))
    mesh = mesh_lifting_surface(wing, airfoil("0012").coords, n_chord=6, n_span=4, half=True)
    solver = PanelSolver(mesh, kutta="pressure")
    with pytest.warns(RuntimeWarning, match="Pressure Kutta"), pytest.raises(ValidityError, match="outflow"):
        solver.solve(FlightCondition(V_inf=30.0, alpha=np.pi))


def test_no_common_edge(wing, monkeypatch):
    """Use ordinary panel gradients across a solid base for all conditions."""
    from ventorum.panel3d import solver as module

    coords = airfoil("2412").coords.copy()
    coords[0, 1], coords[-1, 1] = 0.002, -0.002
    mesh = mesh_lifting_surface(wing, coords, n_chord=8, n_span=4, half=True, trailing_edge="base")
    assert np.any(mesh.kind == "base")
    solver = PanelSolver(mesh, kutta="pressure")
    up, lo = mesh.wake_edges[:, :2].T
    for h in (None, 0.6):
        cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=h)
        result = solver.solve(cond)
        assert result.kutta_converged and result.kutta_residual < 1e-6
        onset = solver._condition_velocity(cond, solver._full_geom.centroid)
        v, cp = _surface_cp(solver._grad_op, np.tile(result.mu, 2), onset, solver._full_geom.normal, cond.V_inf)
        np.testing.assert_allclose(result.velocity, v[:len(result.mu)], rtol=1e-12, atol=1e-12)
        assert result.kutta_panel_residual == pytest.approx(np.max(abs(cp[up] - cp[lo])), abs=1e-12)
        assert "panel gradient" in result.trust_note and "edge potential" not in result.trust_note
        assert not result.reverse_flow_strips

    # A base still has to close the pressure jump.
    solve = module.solve_pressure_kutta
    monkeypatch.setattr(module, "solve_pressure_kutta", lambda *a, **kw: solve(*a, **kw, max_iter=0))
    with pytest.warns(RuntimeWarning, match="Pressure Kutta"), pytest.raises(ValidityError, match="No closed pressure"):
        solver.solve(FlightCondition(V_inf=30.0, alpha=np.radians(4.0)))


def test_edge_fit_needs_a_transverse_distance():
    """A control point on the edge cannot determine a transverse derivative."""
    wing = LiftingSurface(semi_span=4.0, sections=[WingSection(y, 1.0) for y in (0.0, 1.0)])
    mesh = mesh_lifting_surface(wing, airfoil("0012").coords, n_chord=6, n_span=4)
    solver = PanelSolver(mesh, kutta="pressure")
    up, _, a, b = mesh.wake_edges[0]
    centers = solver._full_geom.centroid.copy()
    centers[up] = (mesh.nodes[a] + mesh.nodes[b]) / 2
    geom = replace(solver._full_geom, centroid=centers)
    onset = np.zeros_like(centers)
    strip = np.arange(len(mesh.wake_edges))
    assert _edge_gradient(mesh, geom, solver.wake, strip, onset, onset, False) is None


@pytest.mark.parametrize("roll", [0.0, 0.2])
@pytest.mark.parametrize("spacing", [None, "uniform"])
def test_edge_potential_on_full_and_half_meshes(wing, roll, spacing):
    """Check both parity systems and the pressure of a rotating wing."""
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(-3.0), h=0.6, p=roll, q=0.1)

    def solve(half):
        mesh = mesh_lifting_surface(
            wing, airfoil("0012").coords, n_chord=8, n_span=6, half=half, spacing=spacing,
        )
        solver = PanelSolver(mesh, kutta="pressure", n_wake=2)
        result = solver.solve(cond)
        up, lo = mesh.wake_edges[:, :2].T
        assert result.kutta_converged and "edge potential" in result.trust_note
        assert np.max(np.abs(result.cp[up] - result.cp[lo])) < 1e-6
        return result

    full, half = solve(False), solve(True)
    # The half mesh folds the mirror image into a smaller system, so the two
    # solves differ by round-off. On the Linux BLAS of CI the difference
    # reached 5.5e-12 on values of order 5, so the bound is 1e-11 of the scale.
    for name in ("cp", "velocity", "mu", "mu_w"):
        values = getattr(half, name)
        expected = getattr(full, name)[:len(values)]
        scale = max(1.0, np.max(np.abs(expected)))
        assert np.max(np.abs(values - expected)) <= 1e-11 * scale, name
        # Uniform span cells also permit a pointwise comparison of the
        # small spanwise components at the end of each row.
        if spacing == "uniform":
            np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-11 * scale)
