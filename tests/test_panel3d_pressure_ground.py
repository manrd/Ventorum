"""Regression tests for pressure Kutta on a cambered wing near the ground."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.core.datatypes import FlightCondition, LiftingSurface, WingSection
from ventorum.core.errors import ValidityError
from ventorum.panel3d.kutta import _edge_gradient, _iterate_pressure, _surface_cp
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.post import compute_surface_velocity_and_cp, surface_gradient
from ventorum.panel3d.solver import PanelSolver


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
    return mesh, cond, kwargs, result


def _check_closure(mesh, cond, result):
    up, lo = mesh.wake_edges[:, :2].T
    assert result.kutta_converged
    jump = np.max(np.abs(result.cp[up] - result.cp[lo]))
    assert jump < 1e-6
    assert result.kutta_residual == pytest.approx(jump, abs=1e-13)
    cp = 1.0 - np.sum(result.velocity**2, axis=1) / cond.V_inf**2
    np.testing.assert_allclose(result.cp, cp, atol=1e-13, rtol=1e-13)
    if cond.h is None:
        # The original pressure solve on this mesh takes three steps.
        assert result.kutta_iters == 3
        assert result.CL == pytest.approx(0.5129460240907852, abs=1e-6)
        assert result.cp.min() == pytest.approx(-1.3294415488314457, abs=1e-6)
        assert not result.trust_note
    else:
        # The failed iteration gave a large circulation spike on the last strip.
        assert abs(result.mu_w[-1]) < abs(result.mu_w[-2])
        assert np.all(result.velocity[np.r_[up, lo], 0] > 0.0)
        assert "edge potential" in result.trust_note


def test_cpu_pressure_closure(wing_case):
    mesh, cond, _, ref = wing_case
    _check_closure(mesh, cond, ref)
    if cond.h is not None:
        # Extrapolate the returned gradients to the actual shedding edge [m].
        up, lo, a, b = mesh.wake_edges.T
        mid = (mesh.nodes[a] + mesh.nodes[b]) / 2.0
        centers = mesh.nodes[mesh.panels].mean(axis=1)
        onset = cond.V_inf * np.array([np.cos(cond.alpha), 0.0, np.sin(cond.alpha)])
        grad = onset - ref.velocity
        at_edge = ref.mu[up] + np.sum(grad[up] * (mid - centers[up]), axis=1)
        at_edge -= ref.mu[lo] + np.sum(grad[lo] * (mid - centers[lo]), axis=1)
        np.testing.assert_allclose(at_edge, ref.mu_w, atol=1e-12, rtol=1e-12)


def _need_cuda():
    torch = pytest.importorskip("torch")
    from ventorum import gpu

    if not torch.cuda.is_available() or not gpu.has_kernels("panel3d"):
        pytest.skip("The CUDA panel kernels are not available.")
    return gpu


@pytest.mark.gpu
def test_selected_gpu_float64_pressure_closure(wing_case):
    _need_cuda()
    mesh, cond, kwargs, _ = wing_case
    default = PanelSolver(mesh, backend="gpu", dtype="float64", **kwargs).solve(cond)
    _check_closure(mesh, cond, default)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype,tol", [pytest.param("float64", 1e-12, marks=pytest.mark.slow), ("float32", 1e-5)])
def test_gpu_pressure_closure(wing_case, dtype, tol, monkeypatch):
    gpu = _need_cuda()
    mesh, cond, kwargs, ref = wing_case
    if dtype == "float64":
        # Compare like assembly formulas at the round-off bound.
        monkeypatch.setattr(gpu, "kernel_backend", lambda family: "torch")
        ref = PanelSolver(mesh, backend="numpy", **kwargs).solve(cond)
        _check_closure(mesh, cond, ref)
    solver = PanelSolver(mesh, backend="gpu", dtype=dtype, **kwargs)
    result = solver.solve(cond)
    _check_closure(mesh, cond, result)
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


def test_edge_retry_stops_when_no_step_can_reduce_the_jump():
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


@pytest.fixture
def retry(monkeypatch):
    """Exercise the retry on small meshes that normally converge on the first pass."""
    from ventorum.panel3d import solver as module

    primary = module.solve_pressure_kutta

    def failed(*args, **kwargs):
        return replace(primary(*args, **kwargs), converged=False)

    monkeypatch.setattr(module, "solve_pressure_kutta", failed)
    return LiftingSurface(semi_span=4.0, sections=[WingSection(y, 1.0) for y in (0.0, 1.0)])


def test_no_attached_pressure_solution(retry):
    """A reversed flow at a failed pressure closure cannot give a usable result."""
    mesh = mesh_lifting_surface(retry, airfoil("0012").coords, n_chord=6, n_span=4, half=True)
    solver = PanelSolver(mesh, kutta="pressure")
    with pytest.warns(RuntimeWarning, match="Pressure Kutta"), pytest.raises(ValidityError, match="outflow"):
        solver.solve(FlightCondition(V_inf=30.0, alpha=np.pi))


def test_no_common_edge(retry):
    """Do not fit a single edge potential across a solid base."""
    coords = airfoil("2412").coords.copy()
    coords[0, 1], coords[-1, 1] = 0.002, -0.002
    mesh = mesh_lifting_surface(retry, coords, n_chord=8, n_span=4, half=True, trailing_edge="base")
    assert np.any(mesh.kind == "base")
    solver = PanelSolver(mesh, kutta="pressure")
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
def test_edge_potential_on_full_and_half_meshes(retry, roll, spacing):
    """Check both parity systems and the pressure of a rotating wing."""
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(-3.0), h=0.6, p=roll, q=0.1)

    def solve(half):
        mesh = mesh_lifting_surface(
            retry, airfoil("0012").coords, n_chord=8, n_span=6, half=half, spacing=spacing,
        )
        solver = PanelSolver(mesh, kutta="pressure", n_wake=2)
        result = solver.solve(cond)
        up, lo = mesh.wake_edges[:, :2].T
        assert result.kutta_converged and "edge potential" in result.trust_note
        assert np.max(np.abs(result.cp[up] - result.cp[lo])) < 1e-6
        return result

    full, half = solve(False), solve(True)
    for name in ("cp", "velocity", "mu", "mu_w"):
        values = getattr(half, name)
        expected = getattr(full, name)[:len(values)]
        assert np.max(np.abs(values - expected)) <= 1e-12 * max(1.0, np.max(np.abs(expected))), name
        # Uniform span cells also permit a pointwise comparison of the
        # small spanwise components at the end of each row.
        if spacing == "uniform":
            np.testing.assert_allclose(values, getattr(full, name)[:len(values)], rtol=1e-12, atol=1e-12)
