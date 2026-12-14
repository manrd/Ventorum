# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the transition rule of the viscous solver: start independence, the tie band and the rule note."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch

from ventorum.airfoil import airfoil
from ventorum.panel2d import coupling, vii
from ventorum.panel2d.viscous import (_cold_solve, _solve_one, prepare_case, resolve_body, transition_rule_note,
                                      warm_state, zero_lift_angle)
from ventorum.utils.parallel import blas_single_thread

KW0 = dict(ncrit=9.0, xtr=(1.0, 1.0), height=None, height_reference="pivot", wake_length=1.0, n_wake=30)


def _case(closed_te, alpha, mode):
    """Return (setup, result) of a cold start at the angle ("cold") or two warm steps from zero lift ("path")."""
    body, chord, moment, pivot = resolve_body(airfoil("0012", closed_te=closed_te).repanel(n_panels=160))
    kw = dict(KW0, chord_ref=chord, moment_ref=moment, pivot=pivot)
    with warnings.catch_warnings(), blas_single_thread():
        warnings.simplefilter("ignore")
        if mode == "cold":
            s = prepare_case(body, alpha, 1e6, **kw)
            return s, _cold_solve(s, 1e-6, 50)
        a0 = zero_lift_angle(body, kw)
        s = prepare_case(body, a0, 1e6, **kw)
        r = _cold_solve(s, 1e-6, 50)
        for k in (1, 2):
            s2 = prepare_case(body, a0 + (alpha - a0) * k / 2, 1e6, **kw)
            r = _solve_one(s2, warm_state(s2, s, r.state), 1e-6, 50, 1.0)
            s = s2
        return s, r


def _rule_intervals(setup, state):
    """Return the transition intervals that the structure update gives for a copy of a state."""
    t = state.copy()
    vii._update_structure(setup, t)
    return tuple(int(v) for v in t.itr)


def test_transition_rule_note():
    """The note appears only for a fraction outside [-EPS_W, 1 + EPS_W]; NaN (no transition) is ignored."""
    e = vii.EPS_W
    assert transition_rule_note((0.0, 1.0)) is None
    assert transition_rule_note((-0.5 * e, 1.0 + 0.5 * e)) is None
    assert transition_rule_note((math.nan, math.nan)) is None
    note = transition_rule_note((0.3, -4.9))
    assert note.startswith("transition rule:")
    assert "lower side w = -4.9" in note and "upper" not in note
    assert "upper side" in transition_rule_note((1.0 + 2.0 * e, 0.5))


def test_low_ncrit_transition_interval_is_stable():
    """The transition interval must not alternate between two stations at low ncrit."""
    system = coupling.build_coupling_system(airfoil("0012", n_points=161), 4.0)
    setup = vii.CaseSetup(system, 1e6, 0.5, (1.0, 1.0))
    state = vii.initial_state(setup, sweeps=6)
    result = vii.newton_solve([setup], [state], tol=1e-6, max_iter=30, omega0=[1.0])[0]
    assert result.converged, result.reason
    assert _rule_intervals(setup, result.state) == tuple(result.state.itr)
    out = vii.case_outputs(setup, result.state, result.ue)
    assert all(-vii.EPS_W <= w <= 1.0 + vii.EPS_W for w in out["transition_fraction"])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_coupled_onset_matches_the_laminar_prediction(device):
    """Check the crossing and both interval Jacobians on the converged lower surface."""
    from ventorum.ibl2d import equations as eq
    from ventorum.ibl2d import march as mr

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    system = coupling.build_coupling_system(airfoil("0012", n_points=161), 4.0)
    setup = vii.CaseSetup(system, 1e6, 0.5, (1.0, 1.0))
    state = vii.initial_state(setup, sweeps=6)
    result = vii.newton_solve([setup], [state], tol=1e-6, max_iter=30, omega0=[1.0],
                              xp=torch, device=device, dtype=torch.float64)[0]
    assert result.converged, result.reason
    assert _rule_intervals(setup, state) == tuple(state.itr)
    assert state._onset[1] and state.copy()._onset == state._onset
    ue, ds, _ = vii.host_edge(setup, state)
    a, b = vii._sides(setup, state)[1][state.itr[1]:state.itr[1] + 2]
    dx = np.array([system.s[b] - system.s[a]])
    start = tuple(np.array([x]) for x in (state.x[a, 0], ds[a], state.x[a, 2], ue[a]))
    assert vii._laminar_rate(setup, start[0], start[1], start[3])[0] == 0.0
    _, _, n2, ok, _ = mr.station_newton(eq.LAMINAR, start, ue[[b]], dx, setup.re_l, start[:3])
    assert ok[0] and n2[0] >= setup.ncrit
    w = mr._march_fraction(np, start, n2, dx, setup.re_l, setup.ncrit, 2.0)
    out = vii.case_outputs(setup, state, ue)
    assert abs(out["transition_fraction"][1] - w[0]) < 1e-12
    assert abs(out["xtr"][1] - ((1 - w[0]) * system.x_over_c[a] + w[0] * system.x_over_c[b])) < 1e-12

    lists = vii._build_lists([setup], [state])
    preliminary = state.copy()
    preliminary._onset = (False, False)
    initial_lists = vii._build_lists([setup], [preliminary])
    assert initial_lists is not lists
    assert not initial_lists.kinds[eq.TRANSITION]["onset"].any()
    assert lists.kinds[eq.TRANSITION]["onset"][-1] and lists.kinds[eq.POST]["onset"][-1]
    xd = state.x.copy()
    xd[:, 1] = ds
    args = (xd[None], ue[None], np.array([setup.re_l]))
    ref = vii._evaluate_reference(vii._Backend(np), lists, *args, True)
    be = vii._Backend(torch, device=device, dtype=torch.float64)
    actual = vii._evaluate(be, lists, *(be.arr(x) for x in args), True)
    rows = slice(3 * b, 3 * (b + 2))
    for value, expected in zip(actual, ref):
        block = expected[0, rows]
        np.testing.assert_allclose(be.host(value)[0, rows], block, rtol=0.0, atol=1e-12 * max(1.0, np.max(abs(block))))


@pytest.mark.slow
@pytest.mark.parametrize("closed_te", [False, True])
def test_start_independent_and_consistent_with_the_transition_rule(closed_te):
    """Regression: the continuation path and the cold start give one solution (NACA 0012, 2 deg, Re 1e6).

    Before, a cycle of the transition interval far from convergence froze the side for the rest of
    the solve. The cold start then held the upper side one interval downstream of the transition
    rule, and the loads differed from the continuation path by up to 1.6e-4 in Cl and 9.4e-4 in Cd
    (relative). Now the intervals follow the iterate: both starts end in the same state, and that
    state satisfies the transition rule.
    """
    out = {}
    for mode in ("path", "cold"):
        s, r = _case(closed_te, 2.0, mode)
        assert r.converged, r.reason
        assert _rule_intervals(s, r.state) == tuple(int(v) for v in r.state.itr)
        o = vii.case_outputs(s, r.state, r.ue)
        assert all(-vii.EPS_W <= w <= 1.0 + vii.EPS_W for w in o["transition_fraction"])
        out[mode] = (o["Cl"], o["Cd"], o["Cm"])
    (l1, d1, m1), (l2, d2, m2) = out["path"], out["cold"]
    assert abs(l1 - l2) < 1e-6 * abs(l2)
    assert abs(d1 - d2) < 1e-6 * d2
    assert abs(m1 - m2) < 1e-7


@pytest.mark.slow
def test_tie_band_keeps_the_current_interval():
    """At w = 1 + EPS_W / 2 the rule keeps the interval; at w = 1 + 3 EPS_W it moves it downstream."""
    s, r = _case(False, 2.0, "cold")
    assert r.converged, r.reason
    up, _ = vii._sides(s, r.state)
    itr = r.state.itr[0]
    g = up[itr]
    ue, ds, _ = vii.host_edge(s, r.state)
    dxi, _ = vii._side_geometry(s, up)
    rate = float(vii._laminar_rate(s, r.state.x[g, 0], ds[g], ue[g]))
    assert rate > 0.0
    for w, moves in ((1.0 + 0.5 * vii.EPS_W, False), (1.0 + 3.0 * vii.EPS_W, True)):
        t = r.state.copy()
        t.x[g, 2] = s.ncrit - w * dxi[itr] * rate
        vii._update_structure(s, t)
        assert (t.itr[0] > itr) is moves
