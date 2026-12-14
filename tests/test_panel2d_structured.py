"""Check the station elimination against the full Newton system."""

import contextlib

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.panel2d import vii
from ventorum.panel2d import viscous as vs
from ventorum.panel2d import viscous_numba as vnb
from ventorum.utils.parallel import blas_single_thread

pytestmark = pytest.mark.skipif(not vnb.HAVE_NUMBA, reason="Numba is not available")


def _setup(code, alpha):
    return vs.prepare_case(airfoil(code, n_points=81), alpha, 1e6, ncrit=9., xtr=(1., 1.), height=None,
                           height_reference="pivot", wake_length=1., n_wake=12)


def _matrix(setup, state):
    ui, d = vii._coupling_matrices(setup, state)
    lists = vii._build_lists([setup], [state])
    s = vii._dstar_mask(setup, state).astype(float)
    r, j, _ = vii._residual_m(vii._Backend(np), lists, state.x[None], ui[None], d[None] / 64,
                              np.array([setup.re_l]), s[None], lists.drop["b"], lists.drop["g"], True)
    return j[0].copy(), r[0]


def test_batched_elimination_keeps_one_unknown_per_station(monkeypatch):
    """Include transition, the wake junction and a dropped stagnation node."""
    setups = [_setup("0012", 0.), _setup("2412", 4.)]
    with blas_single_thread():
        states = [vii.initial_state(s) for s in setups]
        assert states[0].drop >= 0
        j, r = (np.stack(a) for a in zip(*(_matrix(s, x) for s, x in zip(setups, states))))
        ref = np.linalg.solve(j, -r[..., None])[..., 0]
        saved = j.copy()
        sizes = []
        solve = vii._host_solve

        def count(a, b):
            sizes.append(a.shape)
            return solve(a, b)

        monkeypatch.setattr(vii, "_host_solve", count)
        split = np.array([x.i_s for x in states])
        step, bad = vii._newton_steps(vii._Backend(np), j, r, split, setups[0].n)
    n = setups[0].n_st
    assert sizes == [(2, n, n)]
    assert not bad.any()
    np.testing.assert_array_equal(j, saved)
    for x, y in zip(step, ref):
        np.testing.assert_allclose(x, y, rtol=0., atol=1e-12 * np.max(abs(y)))


def test_both_local_pivots_can_exchange_rows():
    """Keep the displaced pivot coefficient when a row changes places."""
    jac = np.array([[[1., 3., 4.], [4., 2., 0.], [2., 1., 7.]]])
    rhs = np.array([[3., 4., 2.]])
    a, b, bad = vii._elimination.reduce_stations(jac, rhs, np.array([0]), 1)
    mass = np.linalg.solve(a[2], b[2, ..., None])[..., 0]
    step = vii._elimination.recover(rhs, a, b, mass, bad)
    assert vii._elimination.check_serial(jac, rhs, step).all()
    assert not bad.any()
    np.testing.assert_allclose(step[0], np.linalg.solve(jac[0], rhs[0]), rtol=0., atol=1e-14)


def test_refine_only_a_step_that_fails_the_full_row_check(monkeypatch):
    """A perturbed reduced solve needs one correction. Persistent failure needs full LU."""
    jac = np.stack([np.eye(9)] * 2)
    residual = np.arange(18.).reshape(2, 9)
    solve = vii._host_solve
    for repeat in (False, True):
        sizes = []

        def perturb(a, b, repeat=repeat, sizes=sizes):
            sizes.append(a.shape)
            step = solve(a, b)
            if a.shape[-1] == 3 and (repeat or len(sizes) == 1):
                step[-1, 0] += 1e-5
            return step

        monkeypatch.setattr(vii, "_host_solve", perturb)
        step, bad = vii._newton_steps(vii._Backend(np), jac, residual, np.array([0, 0]), 2)
        assert sizes == [(2, 3, 3), (1, 3, 3)] + ([(1, 9, 9)] if repeat else [])
        assert not bad.any()
        np.testing.assert_array_equal(step, -residual)


def test_local_rank_loss_does_not_imply_a_singular_system():
    """A local pivot can vanish even when the full Jacobian is invertible."""
    j = np.stack([np.eye(9)] * 3)
    j[1, [0, 4]] = j[1, [4, 0]]
    j[2, 1] = 0.
    r = np.arange(27.).reshape(3, 9)
    step, bad = vii._newton_steps(vii._Backend(np), j, r, np.zeros(3, dtype=int), 2)
    assert bad.tolist() == [False, False, True]
    np.testing.assert_array_equal(step[2], 0.)
    for k in (0, 1):
        np.testing.assert_array_equal(j[k] @ step[k], -r[k])


@pytest.mark.parametrize("code,alpha", [("0012", 0.), ("2412", 2.)])
def test_newton_history_and_final_state(monkeypatch, code, alpha):
    """Only the linear solve changes between the two coupled runs."""
    with blas_single_thread():
        su = _setup(code, alpha)
        init = vii.initial_state(su, sweeps=vii.QS_SWEEPS)
        solve = vii._newton_steps
        new = vii.newton_solve([su], [init.copy()], omega0=[1.])[0]
        monkeypatch.setattr(vii, "_newton_steps", lambda be, j, r, *args: solve(be, j, r))
        ref = vii.newton_solve([su], [init.copy()], omega0=[1.])[0]
    assert new.converged and ref.converged
    assert (new.iterations, new.linear_solves) == (ref.iterations, ref.linear_solves)
    assert (new.state.drop, new.state.itr, new.state.i_s) == (ref.state.drop, ref.state.itr, ref.state.i_s)
    for x, y in [(new.ue, ref.ue), *zip(new.state.x.T, ref.state.x.T)]:
        np.testing.assert_allclose(x, y, rtol=0., atol=1e-12 * np.max(abs(y)))


def test_damping_uses_one_blas_thread_even_for_direct_newton_calls(monkeypatch):
    su = _setup("0012", 0.)
    st = vii.initial_state(su)
    ui, d = vii._coupling_matrices(su, st)
    j, r = _matrix(su, st)
    entered = []

    @contextlib.contextmanager
    def guard():
        entered.append(True)
        with blas_single_thread():
            yield
        entered.append(False)

    monkeypatch.setattr(vii, "blas_single_thread", guard)
    vii._lm_step(vii._Backend(np), su, st, st.x, j, r, 0., ui, d / 64, vii._dstar_mask(su, st).astype(float),
                 vii._station_mask(su, st), 1e-3, trials=1)
    assert entered == [True, False]


def test_overflow_of_the_residual_scale_requires_full_lu():
    """Large terms that cancel must not give an infinite error allowance."""
    jac = np.array([[[1e308, -1e308, 1.], [0., 1., 0.], [0., 0., 1.]]])
    assert not vii._elimination.check_serial(jac, np.array([[0., 1., 1.]]), np.ones((1, 3))).any()


@pytest.mark.slow
def test_low_reynolds_retry_retains_full_pivot_arithmetic(monkeypatch):
    """A symmetric retry can amplify LU round-off near the low-Re limit."""
    from ventorum.hardware import profile
    from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch

    body = airfoil("0012", n_points=121)
    cases = [ViscousCase(body, 0., re) for re in (1e5, 1e6)]
    original = vii._newton_steps
    with monkeypatch.context() as patch:
        patch.setattr(vii, "_newton_steps", lambda be, j, r, *args: original(be, j, r))
        patch.setattr(vs, "_panel2d_lu", contextlib.nullcontext)
        ref = vs.solve_viscous(body, 0., 1e5)
    assert ref.converged
    monkeypatch.setattr(profile, "active_profile", lambda: {"settings": {"panel2d_batch": {"workers": 2, "threads": 1}}})
    seq = vs.solve_viscous(body, 0., 1e5)
    bat = solve_viscous_batch(cases, device="cpu")
    for row in (seq, bat[0]):
        assert row.converged
        assert row.newton_iterations == ref.newton_iterations
        for name in ("Cl", "Cd", "Cm", "theta", "ue", "Cp", "transition_positions"):
            np.testing.assert_array_equal(getattr(row, name), getattr(ref, name))
