"""Unit checks of the fast parts of the Ventorum-2D Newton loop.

Each fast part must give the same floats as the plain formula that it
replaces (or agree to round-off where the text says so), and each cache
must follow a change of its inputs.
"""

from __future__ import annotations

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.ibl2d import closure as cl
from ventorum.ibl2d import march as mr
from ventorum.panel2d import vii
from ventorum.panel2d import viscous as vs
from ventorum.panel2d import viscous_numba as vnb
from ventorum.utils.parallel import blas_single_thread

pytestmark = pytest.mark.skipif(not vnb.HAVE_NUMBA, reason="Numba is not available")


def _setup(code="2412", alpha=4.0, n_points=81, n_wake=12):
    return vs.prepare_case(airfoil(code, n_points=n_points), alpha, 1e6, ncrit=9., xtr=(1., 1.), height=None,
                           height_reference="pivot", wake_length=1., n_wake=n_wake)


def _matrix(setup, state, omega=1.0 / 64.0):
    ui, d = vii._coupling_matrices(setup, state)
    lists = vii._build_lists([setup], [state])
    s = vii._dstar_mask(setup, state).astype(float)
    r, j, _ = vii._residual_m(vii._Backend(np), lists, state.x[None], ui[None], d[None] * omega,
                              np.array([setup.re_l]), s[None], lists.drop["b"], lists.drop["g"], True)
    return j[0].copy(), r[0].copy()


# ---------------------------------------------------------------------------
# Similarity shape factors
# ---------------------------------------------------------------------------


def _direct_root(fun, x0):
    """The secant root without the stored value."""
    return mr._scalar_root(fun, x0)


def test_similarity_shape_factors_equal_a_new_root():
    """The stored roots are the same floats as a new secant solve."""

    def stagnation(h):
        f = float(cl.laminar_cf_factor(h)[0])
        g = float(cl.laminar_dissipation_factor(h)[0])
        return 3.0 * f - (2.0 + h) * g

    def blasius(h):
        return float(cl.laminar_dissipation_factor(h)[0]) - float(cl.laminar_cf_factor(h)[0])

    for _ in range(2):
        assert mr.stagnation_shape_factor() == _direct_root(stagnation, 2.2)
        assert mr.blasius_shape_factor() == _direct_root(blasius, 2.59)


def test_similarity_shape_factors_follow_a_replaced_closure(monkeypatch):
    """A replaced closure function gives a new root; the root is computed once per closure."""
    hs = mr.stagnation_shape_factor()
    hb = mr.blasius_shape_factor()
    calls = []
    original = cl.laminar_cf_factor

    def scaled(h, xp=None):
        calls.append(h)
        f, d = original(h, xp)
        return 1.1 * f, 1.1 * d

    monkeypatch.setattr(cl, "laminar_cf_factor", scaled)
    hs_new = mr.stagnation_shape_factor()
    n_first = len(calls)
    assert n_first > 0
    assert mr.stagnation_shape_factor() == hs_new
    assert len(calls) == n_first
    assert hs_new != hs
    hb_new = mr.blasius_shape_factor()
    assert hb_new != hb

    def stagnation(h):
        f = float(scaled(h)[0])
        g = float(cl.laminar_dissipation_factor(h)[0])
        return 3.0 * f - (2.0 + h) * g

    assert hs_new == _direct_root(stagnation, 2.2)
    monkeypatch.undo()
    assert mr.stagnation_shape_factor() == hs
    assert mr.blasius_shape_factor() == hb


# ---------------------------------------------------------------------------
# Levenberg-Marquardt step
# ---------------------------------------------------------------------------


def _dense_lm_direction(J, R, mu):
    """The first damped direction with the dense diagonal matrix (the plain formula)."""
    G = J.T @ J
    g = J.T @ R
    dg = np.diag(G).copy()
    dg = np.where(dg > 0.0, dg, 1.0)
    return np.linalg.solve(G + mu * np.diag(dg), -g).reshape(-1, 3)


@pytest.mark.parametrize("mu", [1e-3, 1e2])
def test_lm_direction_equals_the_dense_diagonal_sum(monkeypatch, mu):
    """The damped matrix without a dense diagonal gives the same direction as G + mu diag(dg)."""
    su = _setup("0012", 0.0)
    with blas_single_thread():
        st = vii.initial_state(su)
        ui, d = vii._coupling_matrices(su, st)
        j, r = _matrix(su, st)
        # A negative zero entry of G must give the same matrix as the dense sum.
        j[:, 0] = 0.0
        j[0, 0] = -0.0
        seen = []

        def record(setup, state, x0, step, *args):
            seen.append(step.copy())
            return 0.0

        monkeypatch.setattr(vii, "_limit_step", record)
        vii._lm_step(vii._Backend(np), su, st, st.x, j, r, np.inf, ui, d / 64, vii._dstar_mask(su, st).astype(float),
                     vii._station_mask(su, st), mu, trials=2)
        ref0 = _dense_lm_direction(j, r, mu)
        ref1 = _dense_lm_direction(j, r, 10.0 * mu)
    assert len(seen) == 2
    np.testing.assert_array_equal(seen[0], ref0)
    np.testing.assert_array_equal(seen[1], ref1)


# ---------------------------------------------------------------------------
# Step limit
# ---------------------------------------------------------------------------


def _edge_system(seed=0, nbat=2, n=40):
    rng = np.random.default_rng(seed)
    D = 0.05 * rng.standard_normal((nbat, n, n))
    S = np.zeros((nbat, n))
    for b in range(nbat):
        S[b, [3 + b, n - 5 - b]] = 1.0
    x2 = rng.uniform(1e-3, 2.0, (nbat, n))
    return D, S, x2


def test_compiled_shape_factors_raise_for_a_singular_edge_system(monkeypatch):
    """A singular edge system raises numpy.linalg.LinAlgError, as the LAPACK solve of the reference."""
    D, S, x2 = _edge_system(nbat=1)
    k0, k1 = np.flatnonzero(S[0])
    # The first column of the 2 x 2 matrix is exactly zero: D[k0, k0] x2[k0] = 1, D[k1, k0] = 0.
    x2[0, k0] = 0.5
    D[0, :, k0] = 0.0
    D[0, k0, k0] = 2.0
    n = x2.shape[1]
    x = np.column_stack([np.ones(n), x2[0], np.ones(n)])
    mask = np.ones(n, dtype=bool)
    with pytest.raises(np.linalg.LinAlgError):
        vii._shape_and_edge(x, np.ones(n), D[0], S[0], mask)
    # This synthetic system has no setup: no station carries sqrt(Ctau).
    monkeypatch.setattr(vii, "_third_turbulent", lambda setup, st: np.zeros(0, dtype=np.int64))
    with pytest.raises(np.linalg.LinAlgError):
        vii._limit_step(None, None, x, 0.1 * x, np.ones(n), D[0], S[0], mask)


def _reference(monkeypatch):
    """Select the numpy reference code of vii in this test."""
    monkeypatch.setattr(vii, "_FAST", False)


def _real_state():
    # A 121-point section: its free-air cache entry is not that of a 161-point workload of the parity set.
    su = _setup("2412", 4.0, n_points=121, n_wake=30)
    st = vii.initial_state(su, sweeps=3)
    ui, D = vii._coupling_matrices(su, st)
    return su, st, ui, D, vii._dstar_mask(su, st).astype(float), vii._station_mask(su, st)


def test_compiled_shape_factors_agree_with_the_reference(monkeypatch):
    """The compiled edge velocities and shape factors agree with the numpy reference to round-off."""
    su, st, ui, D, S, mask = _real_state()
    u, h = vii._shape_and_edge(st.x, ui, D, S, mask)
    _reference(monkeypatch)
    u_ref, h_ref = vii._shape_and_edge(st.x, ui, D, S, mask)
    np.testing.assert_allclose(u[mask], u_ref[mask], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(h[mask], h_ref[mask], rtol=1e-12)


def test_compiled_step_limit_equals_the_reference(monkeypatch):
    """The compiled backtracking loop gives the same step factors as the numpy reference.

    The factors are powers of one half times the first factor, so round-off in the edge velocities
    changes a factor only at an exact tie of a test; the random directions here have none.
    """
    su, st, ui, D, S, mask = _real_state()
    rng = np.random.default_rng(3)
    steps = [st.x * scale * rng.standard_normal(st.x.shape) for scale in (0.05, 0.3, 1.0, 4.0, 30.0) for _ in range(8)]
    bad = st.x * 0.1
    bad[5, 1] = np.nan
    steps.append(bad)
    fast = [vii._limit_step(su, st, st.x, d, ui, D, S, mask) for d in steps]
    _reference(monkeypatch)
    ref = [vii._limit_step(su, st, st.x, d, ui, D, S, mask) for d in steps]
    assert fast == ref
    assert fast[-1] == 0.0
    assert len(set(fast)) > 3


# ---------------------------------------------------------------------------
# Source matrix cache and output memo
# ---------------------------------------------------------------------------


def test_source_matrix_cache_follows_edited_lengths(monkeypatch):
    """The stored source matrix is read-only, and an edited panel or wake length gives a new matrix."""
    su = _setup("0012", 0.0)
    st = vii.initial_state(su)
    B = vii._source_matrix(su, st)
    assert not B.flags.writeable
    assert vii._source_matrix(su, st) is B
    # The panel length alone is part of the key.
    su.sys.panel_len[3] *= 1.5
    B1 = vii._source_matrix(su, st)
    assert not np.array_equal(B1, B)
    # The wake length alone is part of the key.
    su.sys.wake_len[2] *= 0.5
    B2 = vii._source_matrix(su, st)
    assert not np.array_equal(B2, B1)
    monkeypatch.setattr(vii, "_FAST", False)
    ref = vii._source_matrix(su, st)
    np.testing.assert_array_equal(B2, ref)
    for drop in (-1, st.i_s, st.i_s + 1):
        other = st.copy()
        other.drop = drop
        monkeypatch.setattr(vii, "_FAST", True)
        fast = vii._source_matrix(su, other)
        monkeypatch.setattr(vii, "_FAST", False)
        np.testing.assert_array_equal(fast, vii._source_matrix(su, other))


def test_output_memo_gives_the_same_change_and_follows_the_state(monkeypatch):
    """The memo of _output_change gives the same value as two new evaluations; an edited state is evaluated again."""
    su = _setup("2412", 2.0)
    with blas_single_thread():
        st = vii.initial_state(su, sweeps=vii.QS_SWEEPS)
        res = vii.newton_solve([su], [st], omega0=[1.0])[0]
    assert res.converged
    calls = []
    outputs = vii.case_outputs

    def counted(setup, state, ue, x_ref=None):
        calls.append(state.x.copy())
        return outputs(setup, state, ue, x_ref)

    monkeypatch.setattr(vii, "case_outputs", counted)
    a = res.state.copy()
    b = res.state.copy()
    b.x = b.x.copy()
    b.x[5, 0] *= 1.0 + 1e-9
    c = res.state.copy()
    c.x = c.x.copy()
    c.x[7, 1] *= 1.0 - 1e-9
    memo = {}
    first = vii._output_change(su, b, res.ue, (a.x, res.ue, 1.0), memo=memo)
    assert len(calls) == 2
    second = vii._output_change(su, c, res.ue, (b.x, res.ue, 1.0), memo=memo)
    assert len(calls) == 3
    assert first == vii._output_change(su, b, res.ue, (a.x, res.ue, 1.0))
    assert second == vii._output_change(su, c, res.ue, (b.x, res.ue, 1.0))
    # The stored state edited in place: the memo key holds the values, so the outputs are evaluated again.
    b.x[5, 0] *= 1.0 + 1e-9
    calls.clear()
    third = vii._output_change(su, c, res.ue, (b.x, res.ue, 1.0), memo=memo)
    assert len(calls) == 2
    assert third == vii._output_change(su, c, res.ue, (b.x, res.ue, 1.0))
    # Only the edge speeds change: the entry of the same state with other speeds is not reused.
    memo = {}
    vii._output_change(su, b, res.ue, (a.x, res.ue, 1.0), memo=memo)
    calls.clear()
    ue2 = res.ue * 1.001
    fourth = vii._output_change(su, b, ue2, (b.x, res.ue, 1.0), memo=memo)
    assert len(calls) == 1
    assert fourth == vii._output_change(su, b, ue2, (b.x, res.ue, 1.0))
    # Only the onset flags change: the pair takes the new structure, so both outputs are new.
    memo = {}
    vii._output_change(su, b, res.ue, (a.x, res.ue, 1.0), memo=memo)
    calls.clear()
    d = b.copy()
    d._onset = (not b._onset[0], b._onset[1])
    fifth = vii._output_change(su, d, res.ue, (b.x, res.ue, 1.0), memo=memo)
    assert len(calls) == 1
    assert fifth == vii._output_change(su, d, res.ue, (b.x, res.ue, 1.0))
    # Only the transition intervals change.
    memo = {}
    vii._output_change(su, b, res.ue, (a.x, res.ue, 1.0), memo=memo)
    calls.clear()
    e = b.copy()
    e.itr = [max(v - 1, 0) for v in b.itr]
    assert e.itr != b.itr
    sixth = vii._output_change(su, e, res.ue, (b.x, res.ue, 1.0), memo=memo)
    assert len(calls) == 1
    assert sixth == vii._output_change(su, e, res.ue, (b.x, res.ue, 1.0))


# ---------------------------------------------------------------------------
# Edge solve before the structure update
# ---------------------------------------------------------------------------


def _solve_counting_edges(monkeypatch, hand_over):
    su = _setup("2412", 2.0)
    with blas_single_thread():
        st = vii.initial_state(su, sweeps=vii.QS_SWEEPS)
    calls = []
    edge = vii._edge

    def counted(be, ue_inv, D, X, S):
        calls.append(True)
        return edge(be, ue_inv, D, X, S)

    with monkeypatch.context() as patch:
        patch.setattr(vii, "_edge", counted)
        if not hand_over:
            patch.setattr(vii, "_held_edge", lambda be, ue_inv, D, X, S: vii._edge(be, ue_inv, D, X, S))
        with blas_single_thread():
            res = vii.newton_solve([su], [st], omega0=[1.0])[0]
    return res, len(calls)


def test_held_edge_solve_gives_the_same_solve_with_fewer_edge_solves(monkeypatch):
    """The edge solve before the structure update is used again when nothing changes; the result is bit-identical."""
    new, n_new = _solve_counting_edges(monkeypatch, True)
    ref, n_ref = _solve_counting_edges(monkeypatch, False)
    assert new.converged and ref.converged
    assert (new.iterations, new.linear_solves) == (ref.iterations, ref.linear_solves)
    np.testing.assert_array_equal(new.state.x, ref.state.x)
    np.testing.assert_array_equal(new.ue, ref.ue)
    assert n_new < n_ref
    assert vii._edge_hand.held is None


def test_held_edge_solve_needs_the_same_inputs():
    """A held solve applies only to the same ue_inv, D and S objects and the same station values, and only once."""
    su = _setup("0012", 0.0)
    st = vii.initial_state(su)
    be = vii._Backend(np)
    ui, D = vii._coupling_matrices(su, st)
    S = vii._dstar_mask(su, st).astype(float)[None]
    X = st.x[None].copy()
    ui, D = ui[None], D[None]
    marker = (np.zeros(1), None)
    vii._edge_hand.held = (ui, D, S, X, marker)
    assert vii._held_edge(be, ui, D, X.copy(), S) is marker
    assert vii._edge_hand.held is None
    Y = X.copy()
    Y[0, 4, 1] *= 1.0 + 1e-12
    for args in ((ui, D, Y, S), (ui, D * 1.0, X, S), (ui.copy(), D, X, S), (ui, D, X, S.copy())):
        vii._edge_hand.held = (ui, D, S, X, marker)
        out = vii._held_edge(be, *args)
        assert out is not marker
        np.testing.assert_array_equal(out[0], vii._edge(be, *args)[0])


# ---------------------------------------------------------------------------
# Residual values without derivatives
# ---------------------------------------------------------------------------


def _batch_equations():
    """Equation lists, station values and edge speeds of two cases (laminar, transition, turbulent, wake)."""
    setups = [_setup("2412", 4.0), _setup("0012", 0.0)]
    states = [vii.initial_state(s, sweeps=3) for s in setups]
    lists = vii._build_lists(setups, states)
    flat = vnb.flat_lists(lists)
    X = np.stack([s.x for s in states])
    ui = np.stack([vii._coupling_matrices(su, st)[0] for su, st in zip(setups, states)])
    D = np.stack([vii._coupling_matrices(su, st)[1] for su, st in zip(setups, states)])
    S = np.stack([vii._dstar_mask(su, st) for su, st in zip(setups, states)]).astype(float)
    UE = vii._edge(vii._Backend(np), ui, D, X, S)[0]
    Xd = X.copy()
    Xd[:, :, 1] = np.where(S > 0, X[:, :, 1], X[:, :, 1] / np.where(np.abs(UE) > 0, UE, 1.0))
    re_b = np.array([su.re_l for su in setups])
    return flat, Xd, UE, re_b


def _both(flat, Xd, UE, re_b):
    nb, n, _ = Xd.shape
    out = []
    for f in (lambda R: vnb.evaluate_residuals(*flat, Xd, UE, re_b, R),
              lambda R: vnb.evaluate(*flat, Xd, UE, re_b, R, np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), False)):
        R = np.zeros((nb, 3 * n))
        try:
            f(R)
            out.append(R)
        except ZeroDivisionError:
            out.append(ZeroDivisionError)
    return out


def test_residual_values_equal_the_dual_values():
    """The value kernel gives the same floats as the value parts of the dual-number equations (all kinds)."""
    flat, Xd, UE, re_b = _batch_equations()
    kinds = set(flat[0][0].tolist())
    assert {vnb.LAMINAR, vnb.TURBULENT, vnb.WAKE, vnb.TRANSITION, vnb.POST} <= kinds
    rng = np.random.default_rng(5)
    for trial in range(40):
        scale = 0.0 if trial == 0 else rng.choice([1e-3, 0.05, 0.3])
        Xt = Xd * (1.0 + scale * rng.standard_normal(Xd.shape))
        Ut = UE * (1.0 + scale * rng.standard_normal(UE.shape))
        values, dual = _both(flat, Xt, Ut, re_b)
        if values is ZeroDivisionError or dual is ZeroDivisionError:
            assert values is dual
        else:
            np.testing.assert_array_equal(values, dual)
            assert np.array_equal(np.isnan(values), np.isnan(dual))


@pytest.mark.parametrize("edit", ["theta_zero", "c_zero", "h_one", "ue_zero"])
def test_residual_values_raise_where_the_dual_values_raise(edit):
    """A zero divisor in a derivative of the dual equations raises the same ZeroDivisionError in the value kernel."""
    flat, Xd, UE, re_b = _batch_equations()
    kind, ib, ig0, ig1, ig2 = flat[0][:5]
    lam = np.flatnonzero((kind == vnb.LAMINAR) & (ib == 0))[3]
    turb = np.flatnonzero((kind == vnb.TURBULENT) & (ib == 0))[3]
    Xt, Ut = Xd.copy(), UE.copy()
    if edit == "theta_zero":
        Xt[0, ig2[lam], 0] = 0.0
    elif edit == "c_zero":
        Xt[0, ig2[turb], 2] = 0.0
    elif edit == "h_one":
        Xt[0, ig2[turb], 1] = Xt[0, ig2[turb], 0]
    else:
        Ut[0, ig2[lam]] = 0.0
    values, dual = _both(flat, Xt, Ut, re_b)
    assert dual is ZeroDivisionError
    assert values is ZeroDivisionError


# ---------------------------------------------------------------------------
# Refinement of the station elimination
# ---------------------------------------------------------------------------


def test_reduced_right_side_equals_a_new_reduction():
    """The stored row operations give the same right sides as a new reduction of the same matrices."""
    setups = [_setup("0012", 0.0), _setup("2412", 4.0)]
    with blas_single_thread():
        states = [vii.initial_state(s) for s in setups]
        j, r = (np.stack(a) for a in zip(*(_matrix(s, x) for s, x in zip(setups, states))))
    split = np.array([x.i_s for x in states])
    wall = setups[0].n
    a, b, bad, pivots, scale = vii._elimination.reduce_stations_steps(j, -r, split, wall)
    assert not bad.any()
    a0, b0, bad0 = vii._elimination.reduce_stations(j, -r, split, wall)
    np.testing.assert_array_equal(a, a0)
    np.testing.assert_array_equal(b, b0)
    rng = np.random.default_rng(4)
    rhs = rng.standard_normal(r.shape) * np.abs(r).max()
    _, b_new, _ = vii._elimination.reduce_stations(j, rhs, split, wall)
    np.testing.assert_array_equal(vii._elimination.reduce_right_side(j, rhs, split, wall, b, bad, pivots, scale), b_new)


def test_refinement_reuses_the_reduction(monkeypatch):
    """A refinement step reduces only the right side again and gives the same step as a full new reduction."""
    setups = [_setup("2412", 4.0)]
    with blas_single_thread():
        states = [vii.initial_state(s) for s in setups]
        j, r = (np.stack(a) for a in zip(*(_matrix(s, x) for s, x in zip(setups, states))))
    split = np.array([x.i_s for x in states])
    solve = vii._host_solve
    perturbed = []

    def perturb(a, b):
        step = solve(a, b)
        if not perturbed:
            perturbed.append(True)
            step = step * (1.0 + 1e-6)
        return step

    calls = []
    reduce = vii._elimination.reduce_stations_steps

    def counted(*args):
        calls.append(True)
        return reduce(*args)

    monkeypatch.setattr(vii, "_host_solve", perturb)
    monkeypatch.setattr(vii._elimination, "reduce_stations_steps", counted)
    step, bad = vii._newton_steps(vii._Backend(np), j, r, split, setups[0].n)
    assert len(calls) == 1 and not bad.any()
    # The same refinement with a new reduction of the defect (the former rule).
    perturbed.clear()
    rhs = -r
    out, bad1, _ = vii._station_steps(vii._Backend(np), j, rhs, split, setups[0].n)
    defect = rhs - (j @ out[..., None])[..., 0]
    a, b, bad0 = vii._elimination.reduce_stations(j, defect, split, setups[0].n)
    mass, _ = vii._newton_steps(vii._Backend(np), a[2], -b[2])
    ref = out + vii._elimination.recover(defect, a, b, mass, bad0)
    np.testing.assert_array_equal(step, ref)


# ---------------------------------------------------------------------------
# Transition rates of the structure update
# ---------------------------------------------------------------------------


def _numpy_rates(x, ds, ue, stop, re, ncrit, dx):
    """The numpy rule of the structure update (the reference)."""
    from ventorum.ibl2d import transition as tr

    with np.errstate(all="ignore"):
        th = x[:stop, 0]
        h = ds[:stop] / th
        growth = tr.amplification_rate(h)[0] * tr.growth_factor(h)[0] / th
        active = ue[:stop] * th * re > tr.critical_re_theta(h)[0]
        return np.where(active, growth, 0.0), ~active & (growth > 0.0) & (x[:stop, 2] + dx[:stop] * growth >= ncrit)


def test_compiled_transition_rates_agree_with_numpy():
    """The compiled rates agree with the numpy closures to round-off, with the same onset marks and NaN rule."""
    rng = np.random.default_rng(7)
    m = 4000
    th = rng.uniform(1e-5, 2e-3, m)
    h = np.concatenate([rng.uniform(1.02, 7.0, m - 6), [1.0, 0.0, np.nan, 2.5, 4.0, 1.5]])
    x = np.column_stack([th, h * th, rng.uniform(0.0, 9.5, m)])
    x[-2, 0] = 0.0
    ds = h * th
    ue = rng.uniform(0.2, 2.0, m)
    dx = rng.uniform(1e-3, 3e-2, m)
    for re in (1e5, 1e6, 3e6):
        rate, possible = vnb.transition_rates(x, ds, ue, m - 1, re, 9.0, dx)
        ref_rate, ref_possible = _numpy_rates(x, ds, ue, m - 1, re, 9.0, dx)
        np.testing.assert_array_equal(possible, ref_possible)
        np.testing.assert_array_equal(np.isnan(rate), np.isnan(ref_rate))
        np.testing.assert_allclose(rate, ref_rate, rtol=1e-13, atol=0.0)
        assert possible.any() and (~possible).any() and (rate > 0).any()
    assert vnb.transition_rates(x, ds, ue, 0, 1e6, 9.0, dx)[0].size == 0
