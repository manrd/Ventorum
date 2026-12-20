"""Closed trailing edges in the inviscid and coupled panel methods."""

import warnings

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.panel2d import coupling, solver, vii
from ventorum.panel2d.viscous import TransitionResolutionWarning, solve_viscous, wake_sawtooth_index


@pytest.mark.slow
@pytest.mark.parametrize("alpha, cl, cd, cm, limits", [
    # Converged 240-panel solution (a finer mesh) with the current edge conditions.
    (6.0, 0.778855, 0.017255, -0.016967, (0.02, 0.03, 0.005)),
    # Converged solution on this 180-panel mesh after the edge retry. It is
    # not a mesh-refined value: it pins the result of this mesh.
    (8.0, 0.885713, 0.0204666, 0.001517, (1e-4, 1e-3, 1e-4)),
])
def test_closed_edge_low_re_transition(alpha, cl, cd, cm, limits):
    """Check cold starts against a finer mesh at 6 deg and against this mesh at 8 deg.

    The former 6 deg solution fails the wake source check. At 8 deg the
    320-panel solve does not converge, so no refined value is available.
    """
    shape = airfoil("0015", closed_te=True, n_points=181).repanel(n_panels=180)
    with pytest.warns(TransitionResolutionWarning):
        result = solve_viscous(shape, alpha, 161000.0, ncrit=9.0, height_reference="trailing_edge")
    assert result.converged, result.reason
    assert result.residual < 1e-6
    assert result.edge_retry
    assert abs(result.Cl - cl) < limits[0]
    assert abs(result.Cd / cd - 1.0) < limits[1]
    assert abs(result.Cm - cm) < limits[2]
    assert wake_sawtooth_index(result.wake["theta"]) < 0.05
    assert result.transition_H_drop[0] > 1.0
    assert result.transition_ue_change[0] > 0.05
    np.testing.assert_array_equal(result.coordinates, shape.coords)
    assert result.Cp.shape == result.H.shape == (181,)
    wake = result.wake
    speed = wake["ue"]
    source = np.diff(speed * wake["theta"] * wake["H"]) / np.linalg.norm(np.diff(wake["x"], axis=0), axis=1)
    assert np.all(abs(source) <= 2.0 * np.maximum(speed[:-1], speed[1:]))


@pytest.mark.slow
def test_closed_edge_retry_mesh_and_budget(monkeypatch):
    """Keep the input nodes and count the retry in its own allowance and in the work fields."""
    from ventorum.panel2d import viscous

    shape = airfoil("0015", closed_te=True, n_points=181).repanel(n_panels=180)
    with pytest.warns(TransitionResolutionWarning):
        result = solve_viscous(shape, 8.0, 161000.0, return_solve_mesh=True)
    assert result.converged, result.reason
    assert result.edge_retry
    assert "upper" in result.reason and "bisected" in result.reason
    assert ".." not in result.reason
    np.testing.assert_array_equal(np.delete(result.coordinates, 1, axis=0), shape.coords)
    np.testing.assert_array_equal(result.coordinates[1], 0.5 * (shape.coords[0] + shape.coords[1]))
    assert result.Cp.shape == result.H.shape == (182,)
    assert result.newton_iterations == 50 + result.iterations
    attempts = []
    solve = viscous._solve_one

    def record(setup, *args, **kwargs):
        step = solve(setup, *args, **kwargs)
        attempts.append((setup.sys.alpha, setup.n, step.iterations))
        return step

    monkeypatch.setattr(viscous, "_solve_one", record)
    # The two-solution check solves more cases through _solve_one, but its work
    # is not in the public counters (its own record is in details). Without this
    # the sum of the recorded attempts below is not the public work of the angle.
    monkeypatch.setattr(viscous, "_two_solution_check", lambda *args, **kwargs: None)
    for check, budget in ((True, 51), (False, 60)):
        attempts.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run = solve_viscous(shape, 8.0, 161000.0, check_input=check, work_budget=budget)
        assert any("did not converge" in str(w.message) for w in caught) == (not check)
        retry = [it for _, n, it in attempts if n == 182]
        # The continuation steps at other angles have separate budgets.
        at_angle = sum(it for a, n, it in attempts if n == 181 and abs(a - 8.) <= viscous.ANGLE_MATCH_DEG)
        assert at_angle <= budget
        assert run.newton_iterations == sum(it for _, _, it in attempts)
        np.testing.assert_array_equal(run.coordinates, shape.coords)
        if check:
            # The probe leaves 1 iteration of the angle budget. The retry
            # uses more than that from its own allowance of one budget.
            assert len(retry) == 1 and budget - at_angle < retry[0] <= budget
            assert run.converged and run.edge_retry
        else:
            assert retry == []
            assert not run.converged and not run.edge_retry and np.isnan(run.Cl)


@pytest.mark.slow
def test_closed_edge_retry_after_warm_path():
    """Use the retry allowance after the warm path used the angle budget."""
    from ventorum.panel2d import viscous

    shape = airfoil("0015", closed_te=True, n_points=181).repanel(n_panels=180)
    with pytest.warns(TransitionResolutionWarning):
        result = solve_viscous(shape, [5.0, 6.0], 161000.0)
    assert np.all(result.converged), result.reason
    np.testing.assert_array_equal(result.edge_retry, [False, True])
    assert "lower" in result.reason[1] and "bisected" in result.reason[1]
    assert result.newton_iterations[1] > viscous.StopRules().work_budget


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_closed_edge_retry_sweep(device):
    """Return the original mesh to the next angle after a local refinement."""
    import torch

    from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    shape = airfoil("0015", closed_te=True, n_points=181).repanel(n_panels=180)
    cases = [ViscousCase(shape, angle, 161000.) for angle in (6., 6.5)]
    with pytest.warns(TransitionResolutionWarning):
        results = solve_viscous_batch(cases, device=device, dtype=torch.float64)
    assert np.all(results.converged), results.reason
    assert "lower" in results[0].reason and "bisected" in results[0].reason
    assert results.edge_retry[0]
    assert all(r.edge_retry == ("bisected" in r.reason) for r in results)
    assert all(r.Cp.shape == (181,) for r in results)
    np.testing.assert_allclose(results.Cl, [0.778855, 0.830928], rtol=0.0, atol=0.01)


@pytest.mark.parametrize("side", [0, 1])
def test_edge_start_tracks_laminar_stations(side):
    """Keep the last laminar node if transition moves across the midpoint."""
    from ventorum.panel2d import viscous

    xy = airfoil("0015", closed_te=True, n_points=61).coords
    index = 1 if side == 0 else len(xy) - 1
    mid = 0.5 * (xy[index - 1] + xy[index])
    coarse, fine = [vii.CaseSetup(coupling.build_coupling_system(g, 0.), 161000., 9., (1., 1.))
                    for g in (xy, np.insert(xy, index, mid, axis=0))]
    state = vii.CaseState(np.ones((coarse.n_st, 3)), 29, drop=30, panel=29)
    state.itr[side] = len(vii._sides(coarse, state)[side]) - 2
    failed = vii.NewtonResult(state, None, False, 50, 1.e-4, "iteration limit")
    failed._edge_stall = side
    assert viscous._retry_edge(coarse, failed, 1.e-6, 50, {}, None, None) is None
    state.itr[side] -= 1
    start = viscous._transfer_edge(coarse, fine, state, index)
    start.itr[side] = len(vii._sides(fine, start)[side]) - 2
    back = viscous._transfer_edge(fine, coarse, start, index)
    assert (back.i_s, back.panel, back.drop) == (29, 29, 30)
    assert back.itr[side] == len(vii._sides(coarse, state)[side]) - 2
    np.testing.assert_array_equal(back.x, state.x)


@pytest.mark.slow
@pytest.mark.parametrize("code, panels, alpha, repanel", [
    ("4412", 160, 0.0, False),
    ("2412", 160, 0.0, False),
    ("2412", 160, 4.0, False),
    ("0012", 240, 0.0, False),
    ("0012", 240, 2.0, False),
    ("0012", 240, 4.0, False),
    ("0012", 240, 2.0, True),
    ("0012", 200, 2.0, True),
    ("0012", 200, -2.0, True),
    ("0012", 160, 0.5, True),
])
def test_closed_edge_branch(code, panels, alpha, repanel):
    """Check cold starts against a nearby section with a small open gap."""
    shape = airfoil(code, closed_te=True)
    if repanel:
        shape = shape.repanel(n_panels=panels)
    elif panels != 160:
        shape = airfoil(code, closed_te=True, n_points=panels + 1)
    assert len(shape.coords) == panels + 1
    sharp = solve_viscous(shape, alpha, 1e6)
    blunt = solve_viscous(airfoil(code), alpha, 1e6)
    assert sharp.converged and blunt.converged, (sharp.reason, blunt.reason)
    assert abs(sharp.Cl - blunt.Cl) < 0.02
    assert abs(sharp.Cl_circulation - blunt.Cl_circulation) < 0.02
    assert wake_sawtooth_index(sharp.wake["theta"]) < 0.05
    assert "near-wake sawtooth" not in sharp.reason
    np.testing.assert_allclose(sharp.wake["theta"][0], sharp.theta[[0, -1]].sum(), rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(sharp.wake["H"][0] * sharp.wake["theta"][0],
                               sharp.delta_star[[0, -1]].sum(), rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("height", [None, 0.5])
def test_closed_edge_stream_function(height):
    """Keep the edge on the body streamline for the free stream and every source column."""
    shape = airfoil("4412", closed_te=True)
    alpha = 4.0
    sys = coupling.build_coupling_system(shape, alpha, height=height)
    assert sys.te_gap == 0.0
    g = np.column_stack((sys.gamma_inv, sys.gamma_src))
    np.testing.assert_allclose(g[0], -g[-1], rtol=0.0, atol=1e-12)
    # Extrapolate the two outgoing speeds separately to the same point.
    # Their mean fixes the edge speed. Their difference is free.
    extrapolated = []
    for end, step in ((0, 1), (-1, -1)):
        near, far = end + step, end + 2 * step
        ratio = (sys.s[end] - sys.s[near]) / (sys.s[near] - sys.s[far])
        extrapolated.append(g[near] + ratio * (g[near] - g[far]))
    np.testing.assert_allclose(g[0] - g[-1], extrapolated[0] - extrapolated[1], rtol=1e-11, atol=1e-11)
    nodes, layout = sys.nodes, sys.layout
    psi = solver.vortex_stream_matrix(nodes, layout, ground=sys.ground) @ g
    psi[:, 0] += nodes @ sys.e_lift
    psi[:, 1:1 + layout.n_panels] += solver.body_source_stream_matrix(nodes, layout, ground=sys.ground)
    psi[:, 1 + layout.n_panels:] += solver.wake_source_stream_matrix(nodes, sys.wake_nodes, ground=sys.ground)
    assert np.max(abs(psi - psi[len(nodes) // 2])) < 1e-12
    sigma = 0.01 * np.cos(np.arange(layout.n_panels))
    standalone = solver.solve_inviscid(shape, alpha, sigma=sigma, height=height)
    np.testing.assert_allclose(standalone.gamma, sys.gamma_inv + sys.gamma_src[:, :len(sigma)] @ sigma,
                               rtol=0.0, atol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("code, panels, alpha", [
    ("4412", 160, 0.0),
    ("2412", 160, 4.0),
    ("0012", 240, 2.0),
])
def test_closed_edge_coupled_speed(code, panels, alpha):
    """Recover the coupled speed from a standalone body solve and the wake sources."""
    from ventorum.panel2d.viscous import _cold_solve, row_from_result

    shape = airfoil(code, closed_te=True, n_points=panels + 1)
    sys = coupling.build_coupling_system(shape, alpha)
    setup = vii.CaseSetup(sys, 1e6, 9.0, (1.0, 1.0))
    solved = _cold_solve(setup, 1e-6, 50)
    row = row_from_result(setup, solved, alpha)
    assert row["converged"], row["reason"]
    state = solved.state
    np.testing.assert_array_equal(row["coordinates"], sys.nodes)
    # In contour order the upper mass defect flows towards smaller indices.
    # A dropped stagnation station has zero mass defect.
    mass = row["delta_star"] * row["ue"]
    if state.drop >= 0:
        mass[state.drop] = 0.0
    mass[:state.i_s + 1] *= -1.0
    sigma = np.diff(mass) / sys.panel_len
    body = solver.solve_inviscid(shape, alpha, sigma=sigma)
    wake = row["wake"]
    wake_mass = wake["theta"] * wake["H"] * wake["ue"]
    wake_sigma = np.diff(wake_mass) / sys.wake_len
    gamma = body.gamma + sys.gamma_src[:, panels:] @ wake_sigma
    np.testing.assert_allclose(abs(gamma), row["ue"], rtol=0.0, atol=1e-10)
    np.testing.assert_allclose([gamma[0], -gamma[-1]], wake["ue"][0], rtol=0.0, atol=1e-10)


@pytest.mark.parametrize("n_wake", [2, 30])
def test_sharp_wake_source_jump(n_wake):
    """Recover the logarithmic contribution of a source jump at each interior wake node."""
    sys = coupling.build_coupling_system(airfoil("0012", closed_te=True), 0.0, n_wake=n_wake)
    setup = vii.CaseSetup(sys, 1e6, 9.0, (1.0, 1.0))
    p, _ = vii._p_and_b(setup, vii.CaseState(np.zeros((setup.n_st, 3)), setup.n // 2))
    lengths = sys.wake_len
    q = sys.q_src[:, -n_wake:]
    linear = (lengths[1:, None] * q[:-1] + lengths[:-1, None] * q[1:]) / (lengths[1:] + lengths[:-1])[:, None]
    response = p[setup.n + 1:-1] @ setup.sens[:, -n_wake:]
    # The mean of -log(x) on [0, a] exceeds its value at a by one.
    np.testing.assert_allclose(response - linear, -np.diff(np.eye(n_wake), axis=0) / (2 * np.pi),
                               atol=1e-14, rtol=0.0)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_sharp_branch_check(device):
    """A small residual and smooth momentum thickness can hide a strong wake sink."""
    import torch

    from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    shape = airfoil("0012", n_points=241, closed_te=True)
    trip = (0.1, 0.1)
    sys = coupling.build_coupling_system(shape, 0.0)
    setup = vii.CaseSetup(sys, 1e6, 9.0, trip)
    state = vii.initial_state(setup)
    result = vii.newton_solve([setup], [state], max_iter=50)[0]
    assert result.residual < 1e-6
    assert wake_sawtooth_index(state.x[setup.n:, 0]) < 0.05
    assert not result.converged and "wake source" in result.reason

    # The ordinary retries must select the other solution at the same angle.
    cases = [ViscousCase(shape.coords, 0.0, 1e6, xtr=trip)]
    resolved = solve_viscous_batch(cases, device=device, dtype=torch.float64)[0]
    assert resolved.converged, resolved.reason
    w = resolved.wake
    mass = w["ue"] * w["theta"] * w["H"]
    assert abs(mass[1] - mass[0]) < sys.wake_len[0] * w["ue"][0]
    assert w["H"][0] < 2.0


@pytest.mark.parametrize("height", [None, 0.5])
def test_gap_inside_the_sharp_tolerance(height):
    """Move both end nodes to their mean point when the gap is inside the sharp-edge tolerance."""
    closed = airfoil("4412", closed_te=True).coords
    half = 0.4 * solver.SHARP_TE_GAP * solver.section_chord(closed)
    gapped = closed.copy()
    gapped[0, 1] += half
    gapped[-1, 1] -= half
    layout = solver.panel_layout([gapped])
    assert layout.sharp[0]
    snapped = solver.close_sharp_edges([gapped], layout)[0]
    np.testing.assert_array_equal(snapped[0], snapped[-1])
    assert solver.close_sharp_edges([closed], solver.panel_layout([closed]))[0] is closed
    a = solver.solve_inviscid(closed, 4.0, height=height)
    b = solver.solve_inviscid(gapped, 4.0, height=height)
    np.testing.assert_allclose(b.Cl, a.Cl, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(b.gamma, a.gamma, rtol=0.0, atol=1e-12)
    sa = coupling.build_coupling_system(closed, 4.0, height=height)
    sb = coupling.build_coupling_system(gapped, 4.0, height=height)
    np.testing.assert_allclose(sb.gamma_inv, sa.gamma_inv, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(sb.gamma_src, sa.gamma_src, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("factor, rejected", [(0.99, False), (1.01, True)])
def test_sharp_branch_threshold(factor, rejected):
    """Reject a wake source just above twice the larger end speed and accept one just below it."""
    sys = coupling.build_coupling_system(airfoil("0012", closed_te=True), 0.0)
    setup = vii.CaseSetup(sys, 1e6, 9.0, (1.0, 1.0))
    n, nw = setup.n, setup.nw
    ue = np.ones(setup.n_st)
    ue[n:] = np.linspace(0.9, 1.0, nw)
    j = 3
    m = np.full(nw, 1e-3)
    jump = factor * 2.0 * max(ue[n + j], ue[n + j + 1]) * sys.wake_len[j]
    m[j + 1:] -= jump
    x = np.zeros((setup.n_st, 3))
    x[n:, 1] = m
    reason = vii._sharp_branch_reason(setup, vii.CaseState(x, n // 2), ue)
    assert (reason is not None) == rejected
    if rejected:
        assert f"wake source {j + 1} " in reason


@pytest.mark.slow
def test_rejected_candidate_retry_at_a_single_angle():
    """Regression: a sharp NACA 4412 at 8 deg as a single angle converges after a rejected candidate.

    The cold starts at 8 deg converge on a candidate with an excessive
    first wake source, and the cold start at the zero-lift angle fails.
    The retry warm-starts from a cold start at a smaller angle. The result
    is the value of a sweep from 0 deg.
    """
    shape = airfoil("4412", closed_te=True)
    single = solve_viscous(shape, 8.0, 1e6)
    assert single.converged, single.reason
    sweep = solve_viscous(shape, [6.0, 8.0], 1e6)
    assert np.all(sweep.converged)
    assert abs(single.Cl - sweep.Cl[1]) < 1e-6
    assert wake_sawtooth_index(single.wake["theta"]) < 0.05
