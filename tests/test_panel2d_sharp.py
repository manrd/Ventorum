"""Closed trailing edges in the inviscid and coupled panel methods."""

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.panel2d import coupling, solver, vii
from ventorum.panel2d.viscous import solve_viscous, wake_sawtooth_index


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
