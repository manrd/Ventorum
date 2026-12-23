"""Checks for the experimental steady doublet wake of Ventorum-3DP."""

from dataclasses import replace

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, WingSection
from ventorum.core.errors import GroundStrikeError, ValidityError
from ventorum.panel3d import relaxation
from ventorum.panel3d.images import reflect_panels_plane
from ventorum.panel3d.kernels import doublet_potential, doublet_velocity, source_potential, source_velocity
from ventorum.panel3d.mesh import mesh_aircraft
from ventorum.panel3d.post import _trefftz_ordered_strips, compute_trefftz_induced_drag
from ventorum.panel3d.solver import PanelSolver


def _solver(half=True, tail=None, n_wake=4, c_ref=1.0, **kwargs):
    surfaces = [
        LiftingSurface(
            name="Wing", semi_span=2.0,
            sections=[WingSection(y_frac=y, chord=1.0) for y in (0.0, 1.0)],
        ),
    ]
    if tail is not None:
        surfaces.append(replace(surfaces[0], name="Tail", position=np.array([1.6, 0.0, tail])))
    mesh = mesh_aircraft(
        Aircraft(surfaces=surfaces), [airfoil("0012").coords] * len(surfaces),
        n_span=3, n_chord=5, half=half, spacing="uniform",
    )
    return PanelSolver(mesh, S_ref=4.0, c_ref=c_ref, b_ref=4.0, n_wake=n_wake, wake_length=2.0, **kwargs)


def _condition(**kwargs):
    return FlightCondition(V_inf=20.0, alpha=np.radians(4.0), **kwargs)


def _strip_paths(solver, wake):
    """Follow both pinned nodes of each strip to the last row [m]."""
    rows = wake.panels.reshape(-1, solver.n_wake, 4, 3)
    a, b = solver._full_mesh.nodes[wake.wake_edges[:, 2:]].transpose(1, 0, 2)
    pinned = np.where(np.all(rows[:, 0, 1] == b, axis=1), 1, 3)
    downstream = rows[np.arange(len(rows)), :, 4 - pinned]
    return (np.concatenate((a[:, None], downstream), axis=1),
            np.concatenate((b[:, None], rows[:, :, 2]), axis=1))


def _check_solution(solver, state):
    """Check the actual body equation with an independent sum of triangle potentials."""
    result, wake = state.result, state.wake
    pairs = wake.wake_edges[:, :2]
    if solver.kutta == "pressure":
        assert result.kutta_converged
        assert np.max(np.abs(result.cp[pairs[:, 0]] - result.cp[pairs[:, 1]])) < 1e-6
        assert "edge potential" in result.trust_note
    else:
        np.testing.assert_array_equal(result.mu_w, result.mu[pairs[:, 0]] - result.mu[pairs[:, 1]])
    points = solver.centroids
    residual = np.zeros(len(points))
    ground = solver._ground_of(result.condition, None)
    for image in (False, True) if ground is not None else (False,):
        body, panels = solver.body_verts, wake.panels
        if image:
            body = reflect_panels_plane(body, *ground)
            panels = reflect_panels_plane(panels, *ground)
        residual += source_potential(points, body, np.inf) @ result.sigma
        residual += doublet_potential(points, body, np.inf) @ result.mu
        for corners in ([0, 1, 2, 2], [0, 2, 3, 3]):
            residual += doublet_potential(points, panels[:, corners], np.inf) @ np.repeat(result.mu_w, solver.n_wake)
    np.testing.assert_allclose(residual, 0.0, atol=1e-12 * result.condition.V_inf * solver.c_ref)

    # Reconstruct the slope at each free streamwise interval. Integrate
    # directly from the trailing edge, without the solver's damping.
    lines = np.unique(np.concatenate(_strip_paths(solver, wake)), axis=0)
    pins = solver.mesh.nodes[wake.wake_edges[:, 2:]].reshape(-1, 3)
    assert len(lines) == len(np.unique(pins, axis=0))
    mid = (0.5 * (lines[:, 1:] + lines[:, :-1])).reshape(-1, 3)
    velocity = solver._condition_velocity(result.condition, mid).copy()
    for image in (False, True) if ground is not None else (False,):
        body, panels = solver.body_verts, wake.panels
        if image:
            body = reflect_panels_plane(body, *ground)
            panels = reflect_panels_plane(panels, *ground)
        velocity += np.sum(source_velocity(mid, body, np.inf) * result.sigma[None, :, None], axis=1)
        velocity += np.sum(doublet_velocity(mid, body, np.inf) * result.mu[None, :, None], axis=1)
        gamma = np.repeat(result.mu_w, solver.n_wake)
        for corners in ([0, 1, 2, 2], [0, 2, 3, 3]):
            velocity += np.sum(doublet_velocity(mid, panels[:, corners], np.inf) * gamma[None, :, None], axis=1)
    axis = solver._config_key(result.condition, None)[1] if ground else np.array([1., 0., 0.])
    slopes = (velocity / (velocity @ axis)[:, None]).reshape(len(lines), solver.n_wake, 3)
    step = solver.wake_length / solver.n_wake
    defect = np.linalg.norm(slopes - np.diff(lines, axis=1) / step, axis=2)
    traced = lines[:, :1] + step * np.cumsum(slopes, axis=1)
    path = np.linalg.norm(traced - lines[:, 1:], axis=2) / solver.c_ref
    assert max(defect.max(), path.max()) <= state.residual + 1e-12
    assert state.residual == pytest.approx(max(defect.max(), path.max()), abs=1e-12)


@pytest.mark.parametrize("c_ref", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_relaxed_wake_requires_a_positive_finite_reference_chord(c_ref):
    solver = _solver(c_ref=c_ref)
    with pytest.raises(ValueError, match="reference chord"):
        solver.solve_relaxed(_condition())
    assert solver.factorization_count == 0


@pytest.mark.parametrize("alternating", [True, False])
def test_stop_checks_local_and_accumulated_errors(monkeypatch, alternating):
    """Only the tip line moves. Each interval spans a quarter chord."""
    solver = _solver(n_wake=8)
    tol = 2.0**-12

    def imposed(solver, points, *args):
        v = np.zeros_like(points)
        v[:, 0] = 1.0
        tip = points[:, 1] == solver.b_ref / 2
        # Alternating slopes give a peak path error of tol/2. A steady
        # slope below tol gives an exit error of 1.5 tol in two chords.
        v[tip, 2] = tol * (np.tile([2., -2.], 4) if alternating else 0.75)
        return v

    monkeypatch.setattr(relaxation, "_velocity", imposed)
    state = solver.solve_relaxed(_condition(), tol=tol, max_iter=1)
    assert state.iterations == 1 and state.converged
    assert state.residual == pytest.approx(tol if alternating else 0.75 * tol, abs=1e-14)


@pytest.mark.slow
@pytest.mark.parametrize("kutta,h", [("morino", None), ("pressure", 0.4)])
def test_wake_and_kutta_close_on_the_returned_geometry(kutta, h):
    solver = _solver(half=False, kutta=kutta, far_ratio=np.inf)
    cond = _condition(h=h)
    rigid = solver.solve(cond)
    state = solver.solve_relaxed(cond)
    assert state.converged and state.residual <= 1e-5
    assert state.iterations > 1
    assert solver.factorization_count == state.iterations + 2
    assert "experimental" in state.result.trust_note.lower()
    assert abs(state.result.CL - rigid.CL) > 1e-7
    wake = state.wake
    assert wake.panels.shape == solver.wake.panels.shape
    rows = wake.panels.reshape(-1, solver.n_wake, 4, 3)
    np.testing.assert_array_equal(rows[:, 0, 0], solver.mesh.nodes[wake.wake_edges[:, 2]])
    for strip in rows:
        downstream = 1 if strip[0, 1, 0] > strip[0, 3, 0] else 3
        np.testing.assert_array_equal(strip[:-1, 2], strip[1:, 4 - downstream])
        np.testing.assert_array_equal(strip[:-1, downstream], strip[1:, 0])
    assert np.max(np.abs(wake.p_left[:, 2] - solver.wake.p_left[:, 2])) > 1e-3
    _, direction, ground = solver._config_key(cond, None)
    if ground is not None:
        assert np.min(wake.panels @ ground[0] - ground[1]) > 0.0
    drag = compute_trefftz_induced_drag(
        state.exit_trace, state.result.mu, cond.V_inf, cond.rho, solver.S_ref, wake_dir=direction,
        ground=ground, wake_gamma=state.result.mu_w,
    )
    assert state.result.CDi_trefftz == pytest.approx(drag, abs=1e-14)
    _check_solution(solver, state)


def test_rigid_sweep_reuses_one_lu_and_keeps_its_bits():
    solver = _solver()
    conditions = [_condition(), replace(_condition(), alpha=0.0)]
    original = solver.wake.panels.copy()
    before = solver.solve_conditions(conditions)
    assert solver.factorization_count == 1
    state = solver.solve_relaxed(conditions[0])
    assert state.converged
    assert len(state.wake.panels) == 2 * len(original)
    assert len(state.result.mu) == len(solver.centroids)
    assert not np.shares_memory(state.wake.panels, solver.wake.panels)
    assert not np.shares_memory(state.wake.wake_edges, solver._full_wake.wake_edges)
    assert not np.shares_memory(state.exit_trace.wake_edges, solver._full_wake.wake_edges)
    assert not np.shares_memory(state.exit_trace.p_left, state.wake.p_left)
    assert state.wake.strip_panel_indices[0] is not solver._full_wake.strip_panel_indices[0]
    count = solver.factorization_count
    after = solver.solve_conditions(conditions)
    assert solver.factorization_count == count
    np.testing.assert_array_equal(solver.wake.panels, original)
    for first, second in zip(before, after):
        assert first.CL == second.CL and first.CDi_trefftz == second.CDi_trefftz
        assert first.trust_note == second.trust_note == ""
        for name in ("mu", "sigma", "mu_w", "velocity", "cp"):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))


def test_exit_orientation_follows_the_pinned_edges_through_roll_up():
    """A strip rotated past vertical must retain its original endpoint signs."""
    solver = _solver()
    base = solver._full_wake
    nodes = solver._full_mesh.nodes
    base.cp_frac = np.linspace(0.3, 0.7, len(base.wake_up))
    left, right, query, _ = _trefftz_ordered_strips(base, None)
    turn = np.array([1.0, -1.0, -1.0])
    shift = np.array([solver.wake_length, 0.0, 0.0])
    rolled = replace(base, p_left=base.p_left * turn + shift, p_right=base.p_right * turn + shift)
    trace = relaxation._exit_trace(rolled, nodes, solver.n_wake)
    a, b, q, _ = _trefftz_ordered_strips(trace, None)
    np.testing.assert_array_equal(a, left * turn + shift)
    np.testing.assert_array_equal(b, right * turn + shift)
    np.testing.assert_allclose(q, query * turn + shift, atol=1e-14, rtol=1e-12)


@pytest.mark.slow
def test_rolled_tip_drag_uses_release_connectivity():
    """Replay a ground solve with a tip that turns past vertical."""
    wing = LiftingSurface(
        name="Wing", semi_span=1.5,
        sections=[WingSection(y_frac=y, chord=1.0) for y in (0.0, 1.0)],
    )
    mesh = mesh_aircraft(
        Aircraft(surfaces=[wing]), [airfoil("3409").coords],
        n_span=8, n_chord=4, half=True, spacing="uniform",
    )
    mesh.wake_cp_frac = np.linspace(0.3, 0.45, len(mesh.wake_edges))
    solver = PanelSolver(mesh, S_ref=3.0, b_ref=3.0, c_ref=1.0, n_wake=16, wake_length=2.0)
    alpha = np.radians(3.0)
    cond = FlightCondition(V_inf=20.0, alpha=alpha, h=0.3 + np.sin(alpha))
    state = solver.solve_relaxed(cond)
    assert state.converged
    _, axis, ground = solver._config_key(cond, None)
    a, b = _strip_paths(solver, state.wake)
    span = b[:, 0] - a[:, 0]
    assert np.any(span[:, 1] * (b[:, -1, 1] - a[:, -1, 1]) < 0)
    upper = solver._full_geom.normal[solver._full_mesh.wake_edges[:, 0]]
    reverse = np.sum(np.cross(axis, span) * upper, axis=1) < 0
    fraction = solver._full_mesh.wake_cp_frac
    trace = replace(
        state.wake, panels=np.empty((0, 4, 3)), strip_panel_indices=[[] for _ in span],
        p_left=np.where(reverse[:, None], b[:, -1], a[:, -1]),
        p_right=np.where(reverse[:, None], a[:, -1], b[:, -1]),
        cp_frac=np.where(reverse, 1.0 - fraction, fraction),
    )
    mu = np.tile(state.result.mu, 2)
    gamma = np.tile(state.result.mu_w, 2)

    def replay(sheet):
        return compute_trefftz_induced_drag(
            sheet, mu, cond.V_inf, cond.rho, solver.S_ref, wake_dir=axis, ground=ground, wake_gamma=gamma,
        )

    expected = replay(trace)
    assert abs(replay(state.wake) - expected) > 1e-6
    assert state.result.CDi_trefftz == pytest.approx(expected, abs=1e-14)
    assert replay(state.exit_trace) == pytest.approx(expected, abs=1e-14)
    np.testing.assert_array_equal(state.exit_trace.p_left, trace.p_left)
    np.testing.assert_array_equal(state.exit_trace.p_right, trace.p_right)
    np.testing.assert_allclose(state.exit_trace.cp_frac, trace.cp_frac, atol=1e-14, rtol=0)


def test_vertical_strips_keep_the_control_point_when_endpoints_swap():
    """Rotate a full wing about x so each strip starts at a single y value [m]."""
    mesh = _solver(half=False).mesh
    nodes = mesh.nodes[:, [0, 2, 1]] * [1, -1, 1]
    fraction = np.linspace(0.3, 0.45, len(mesh.wake_edges))
    vertical = replace(mesh, nodes=nodes, wake_cp_frac=fraction)
    solver = PanelSolver(vertical, S_ref=4.0, c_ref=1.0, b_ref=4.0, n_wake=4, wake_length=2.0)
    cond = FlightCondition(V_inf=20.0, alpha=0.0, beta=np.radians(4.0))
    state = solver.solve_relaxed(cond)
    assert state.converged

    a, b = _strip_paths(solver, state.wake)
    np.testing.assert_array_equal(a[:, 0, 1], b[:, 0, 1])
    trace = state.exit_trace
    swapped = np.all(trace.p_left == state.wake.p_right, axis=1)
    assert np.any(swapped)
    np.testing.assert_array_equal(trace.p_right[swapped], state.wake.p_left[swapped])
    # The mesh fraction runs from the first pinned path to the second.
    expected = a[:, -1] + fraction[:, None] * (b[:, -1] - a[:, -1])
    _, _, control, _ = _trefftz_ordered_strips(trace, None)
    np.testing.assert_allclose(control, expected, atol=1e-14, rtol=0)

    def replay(sheet):
        return compute_trefftz_induced_drag(
            sheet, state.result.mu, cond.V_inf, cond.rho, solver.S_ref, wake_gamma=state.result.mu_w,
        )

    assert replay(trace) == pytest.approx(state.result.CDi_trefftz, abs=1e-14)
    uncorrected = replace(trace, cp_frac=state.wake.cp_frac)
    assert abs(replay(uncorrected) - state.result.CDi_trefftz) > 1e-6


@pytest.mark.parametrize("explicit", [False, True])
def test_ground_image_cancels_normal_velocity(explicit):
    solver = _solver()
    cond = _condition(h=0.4)
    normal, offset = plane = solver._ground_of(cond, None)
    if explicit:
        # A rotation about the ground normal has zero normal velocity.
        cond = _condition(p=-0.1 * normal[0], r=-0.1 * normal[2])
    state = solver.solve_relaxed(cond, plane if explicit else None)
    assert state.converged
    samples = np.array([[1.2, 0.2, 0.0], [1.9, 1.7, 0.0]])
    samples += (offset - samples @ normal)[:, None] * normal
    v = relaxation._velocity(solver, samples, state.result, state.wake, plane)
    np.testing.assert_allclose(v @ normal, 0.0, atol=cond.V_inf * 1e-12)


@pytest.mark.parametrize("explicit", [False, True])
def test_stationary_ground_refuses_normal_onset(explicit):
    solver = _solver()
    cond = _condition() if explicit else _condition(h=0.4, q=0.4)
    ground = (np.array([0., 0., 1.]), -0.4) if explicit else None
    with pytest.raises(ValidityError, match="ground"):
        solver.solve_relaxed(cond, ground)
    assert solver.factorization_count == 0


def test_explicit_ground_requires_a_finite_offset():
    with pytest.raises(ValidityError, match="ground"):
        _solver().solve_relaxed(_condition(), (np.array([0., 0., 1.]), -np.inf))


def test_ground_and_onset_use_the_same_angle_precision():
    """A height defines a tangent plane even for an angle stored in float32."""
    cond = _condition(h=0.4)
    cond.alpha = np.float32(cond.alpha)
    state = _solver().solve_relaxed(cond)
    assert state.converged


@pytest.mark.parametrize("no_wake", [False, True])
def test_relaxed_wake_requires_incompressible_input(no_wake):
    solver = _solver()
    if no_wake:
        solver = PanelSolver(replace(solver.mesh, wake_edges=np.empty((0, 4), dtype=int), wake_cp_frac=None))
    for mach in (0.15, 0.75):
        with pytest.raises(ValidityError, match="[Mm]ach"):
            solver.solve_relaxed(_condition(mach=mach))
    assert solver.factorization_count == 0
    zero = solver.solve_relaxed(_condition(mach=0.0))
    unset = solver.solve_relaxed(_condition())
    assert zero.converged and unset.converged
    np.testing.assert_array_equal(zero.result.cp, unset.result.cp)


@pytest.mark.slow
@pytest.mark.parametrize("beta", [0.0, 0.04])
def test_half_mesh_matches_full_mesh(beta):
    half = _solver(backend="numba")
    full = PanelSolver(half._full_mesh, S_ref=4.0, c_ref=1.0, b_ref=4.0, n_wake=4, wake_length=2.0)
    cond = _condition(beta=beta)
    a, b = half.solve_relaxed(cond), full.solve_relaxed(cond)
    assert a.converged and b.converged
    np.testing.assert_allclose(a.wake.panels, b.wake.panels, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a.result.mu, b.result.mu[:len(a.result.mu)], rtol=1e-12, atol=1e-12)
    assert a.result.CL == pytest.approx(b.result.CL, rel=1e-12)


def test_limit_keeps_the_last_solved_sheet():
    solver = _solver(half=False, far_ratio=np.inf)
    with pytest.warns(RuntimeWarning, match="iteration limit"):
        state = solver.solve_relaxed(_condition(), max_iter=1)
    assert not state.converged and state.iterations == 1
    assert state.residual > 1e-5
    assert "iteration limit" in state.result.trust_note
    assert not np.array_equal(state.wake.panels, solver.wake.panels)
    _check_solution(solver, state)


def test_initial_body_and_ground_contact_are_refused():
    with pytest.raises(ValidityError, match="wake"):
        _solver(tail=0.0).solve_relaxed(_condition())
    with pytest.raises(GroundStrikeError):
        _solver().solve_relaxed(_condition(h=0.01))


@pytest.mark.parametrize("event", ["ground", "body", "reverse", "nonfinite"])
def test_unsafe_motion_cannot_replace_the_last_solution(monkeypatch, event):
    solver = _solver(tail=0.2 if event == "body" else None)
    cond = _condition(h=0.25 if event == "ground" else None)

    def imposed(*args):
        v = {"ground": [1, 0, -1], "body": [1, 0, 0.4], "reverse": [-1, 0, 0], "nonfinite": [1, 0, np.nan]}
        return np.broadcast_to(np.asarray(v[event], dtype=float), args[1].shape).copy()

    monkeypatch.setattr(relaxation, "_velocity", imposed)
    with pytest.warns(RuntimeWarning, match="wake"):
        state = solver.solve_relaxed(cond)
    assert not state.converged and state.iterations == 0
    assert np.all(np.isfinite(state.result.cp))
    if event in ("ground", "body"):
        assert event in state.result.trust_note.lower()


def test_pressure_failure_keeps_previous_closure(monkeypatch):
    solver = _solver(kutta="pressure")
    evaluate = solver._evaluate_pressure_result

    def refused(cfg, cond):
        if solver.factorization_count > 1:
            return solver._pressure_refusal(cond)
        return evaluate(cfg, cond)

    monkeypatch.setattr(solver, "_evaluate_pressure_result", refused)
    with pytest.warns(RuntimeWarning, match="pressure"):
        state = solver.solve_relaxed(_condition())
    assert not state.converged and state.iterations == 0
    assert state.result.kutta_converged and np.isfinite(state.result.CL)
    with pytest.warns(RuntimeWarning, match="Pressure Kutta"), pytest.raises(ValidityError):
        solver.solve_relaxed(_condition())


def test_singular_updated_system_keeps_last_solve(monkeypatch):
    solver = _solver()
    factor = solver._factorize

    def singular(matrix):
        if solver.factorization_count:
            raise RuntimeError("The panel system is singular. The LU factorization has a zero pivot.")
        return factor(matrix)

    monkeypatch.setattr(solver, "_factorize", singular)
    with pytest.warns(RuntimeWarning, match="singular"):
        state = solver.solve_relaxed(_condition())
    assert not state.converged and state.iterations == 0 and np.isfinite(state.result.CL)


@pytest.mark.parametrize("lu", ["scipy", "torch", pytest.param("gpu", marks=[pytest.mark.gpu, pytest.mark.slow])])
def test_real_zero_pivot_keeps_last_solution(monkeypatch, lu):
    """Give the selected LU backend a singular work matrix on the second call."""
    if lu != "scipy":
        torch = pytest.importorskip("torch")
        if lu == "gpu":
            from ventorum import gpu

            if not torch.cuda.is_available() or not gpu.has_kernels("panel3d"):
                pytest.skip("CUDA panel kernels are unavailable.")
    options = {"backend": "gpu", "dtype": "float64"} if lu == "gpu" else {"cpu_lu": lu}
    solver = _solver(**options)
    factor = solver._factorize
    cond = _condition()
    initial = _solver(**options).solve_relaxed(cond, tol=1.0)
    assert initial.converged and initial.iterations == 0

    def singular(matrix):
        if solver.factorization_count:
            matrix[...] = 0.0
        return factor(matrix)

    monkeypatch.setattr(solver, "_factorize", singular)
    with pytest.warns(RuntimeWarning, match="zero pivot"):
        state = solver.solve_relaxed(cond)
    assert solver.factorization_count == 2
    assert not state.converged and state.iterations == 0
    assert "zero pivot" in state.result.trust_note
    np.testing.assert_array_equal(state.wake.panels, initial.wake.panels)
    for name in ("mu", "mu_w", "sigma", "velocity", "cp", "CL", "Cm", "CDi_trefftz"):
        np.testing.assert_allclose(getattr(state.result, name), getattr(initial.result, name),
                                   rtol=1e-12, atol=1e-14)
    with pytest.raises(ValidityError, match="zero pivot"):
        solver.solve_relaxed(cond)


def test_unrelated_runtime_error_is_not_a_pivot_failure(monkeypatch):
    solver = _solver()
    factor = solver._factorize

    def fail(matrix):
        if solver.factorization_count:
            raise RuntimeError("Failure in an unrelated singular value calculation.")
        return factor(matrix)

    monkeypatch.setattr(solver, "_factorize", fail)
    with pytest.raises(RuntimeError, match="unrelated"):
        solver.solve_relaxed(_condition())


def test_collapsed_sheet_does_not_reach_the_linear_solve(monkeypatch):
    solver = _solver()

    def collapse(solver, points, *args):
        # After half damping the first free row coincides at the root.
        v = np.zeros_like(points)
        v[:, 0] = 1.0
        v[:, 1] = -2 * points[:, 1] / (solver.wake_length / solver.n_wake)
        return v

    monkeypatch.setattr(relaxation, "_velocity", collapse)
    with pytest.warns(RuntimeWarning, match="degenerate"):
        state = solver.solve_relaxed(_condition())
    assert not state.converged and solver.factorization_count == 1


def test_no_edges_and_invalid_controls():
    solver = _solver()
    for options in ({"tol": 0}, {"tol": np.nan}, {"max_iter": 0}, {"max_iter": 1.5}):
        with pytest.raises(ValueError):
            solver.solve_relaxed(_condition(), **options)
    mesh = replace(solver.mesh, wake_edges=np.empty((0, 4), dtype=int), wake_cp_frac=None)
    empty = PanelSolver(mesh).solve_relaxed(_condition())
    assert empty.converged and empty.iterations == 0 and empty.residual == 0.0
    assert empty.wake.panels.shape == (0, 4, 3)
    assert empty.exit_trace.p_left.shape == (0, 3)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["device", "torch"])
def test_relaxed_wake_falls_back_to_the_cpu_on_gpu_memory(monkeypatch, kind):
    """A short device memory or a GPU out-of-memory error retries the relaxed wake on the CPU."""
    torch = pytest.importorskip("torch")
    from ventorum import gpu
    from ventorum.gpu import memory
    from ventorum.solvers.panel3d import _auto_cpu_backend

    if not torch.cuda.is_available() or not gpu.has_kernels("panel3d"):
        pytest.skip("CUDA panel kernels are unavailable.")
    real = PanelSolver._ensure_direct

    def short(self, cfg, parities):
        if self.backend == "gpu":
            if kind == "device":
                raise memory.DeviceMemoryShort("The test system", 2**20, 2**19, "cuda:0")
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB.")
        return real(self, cfg, parities)

    monkeypatch.setattr(PanelSolver, "_ensure_direct", short)
    solver = _solver(backend="gpu", dtype="float64")
    with pytest.warns(RuntimeWarning, match="falls back to the CPU") as caught:
        state = solver.solve_relaxed(_condition(), max_iter=1)
    cpu = _solver(backend=_auto_cpu_backend()[0]).solve_relaxed(_condition(), max_iter=1)
    np.testing.assert_array_equal(state.result.cp, cpu.result.cp)
    np.testing.assert_array_equal(state.result.mu, cpu.result.mu)
    # One note with the device reason of the fallback; a CPU run has none.
    assert len(state.notes) == 1 and state.notes[0].startswith(memory.NOTE_DEVICE_MEMORY)
    reason = "gpu: device memory short (" if kind == "device" else "gpu: out of memory ("
    assert reason in state.notes[0]
    assert any("falls back to the CPU" in str(w.message) for w in caught)
    assert cpu.notes == []


def test_relaxed_wake_memory_fallback_adds_the_note(monkeypatch):
    """A device-memory fallback of the relaxed wake adds the note with the device reason (CPU test).

    The relaxed solve of a GPU solver finds the device memory short (it
    raises, as the GPU device checks do). The solver is a CPU solver marked
    as a GPU solver, so the test runs without a GPU. The CPU retry gives the
    note in ``notes`` and the loads of a CPU run, which has no notes.
    """
    from ventorum.gpu import memory
    from ventorum.panel3d import relaxation
    from ventorum.solvers.panel3d import _auto_cpu_backend

    real = relaxation.solve_relaxed

    def short_on_gpu(solver, *args):
        if solver.backend == "gpu":
            raise memory.DeviceMemoryShort("The test system", 2**20, 2**19, "cuda:0")
        return real(solver, *args)

    monkeypatch.setattr(relaxation, "solve_relaxed", short_on_gpu)
    solver = _solver(backend=_auto_cpu_backend()[0])
    solver.backend = "gpu"
    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        state = solver.solve_relaxed(_condition(), max_iter=1)
    reason = memory.device_memory_reason(memory.DeviceMemoryShort("The test system", 2**20, 2**19, "cuda:0"))
    assert state.notes == [memory.device_memory_note(reason)]
    cpu = _solver(backend=_auto_cpu_backend()[0]).solve_relaxed(_condition(), max_iter=1)
    assert cpu.notes == []
    np.testing.assert_array_equal(state.result.cp, cpu.result.cp)
    np.testing.assert_array_equal(state.result.mu, cpu.result.mu)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("dtype,kutta", [("float64", "pressure"), ("float32", "morino")])
def test_gpu_ground_wake(dtype, kutta):
    torch = pytest.importorskip("torch")
    from ventorum import gpu

    if not torch.cuda.is_available() or not gpu.has_kernels("panel3d"):
        pytest.skip("CUDA panel kernels are unavailable.")
    cond = _condition(h=0.4)
    ref = _solver(kutta=kutta).solve_relaxed(cond)
    device = _solver(backend="gpu", kutta=kutta, dtype=dtype)
    actual = device.solve_relaxed(cond)
    assert actual.converged and ref.converged
    assert device.factorization_count == actual.iterations + 1
    limit = 1e-5 if dtype == "float32" else 1e-12
    for a, b in ((actual.wake.panels, ref.wake.panels), (actual.result.cp, ref.result.cp),
                 (actual.result.mu_w, ref.result.mu_w)):
        assert np.max(np.abs(a - b)) <= limit * max(1.0, np.max(np.abs(b)))
