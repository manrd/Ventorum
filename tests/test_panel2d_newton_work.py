"""Check the work and results of the viscous Newton iteration."""

import warnings

import numpy as np
import pytest
import torch

from ventorum.airfoil import airfoil
from ventorum.panel2d import vii
from ventorum.panel2d import viscous as vs
from ventorum.panel2d import viscous_numba as vnb

pytestmark = pytest.mark.skipif(not vnb.HAVE_NUMBA, reason="Numba is not available")


def _setup(code="2412", alpha=4., re=1e6, xtr=(1., 1.)):
    return vs.prepare_case(airfoil(code, n_points=81), alpha, re, ncrit=9., xtr=xtr, height=None,
                           height_reference="pivot", wake_length=1., n_wake=12)


def _cases():
    setups = [_setup("0012", 0.), _setup(), _setup("4412", 3., 2e6, (0.3, 0.6))]
    states = [vii.initial_state(s) for s in setups]
    assert states[0].drop >= 0
    return setups, states


def _assert_list_column(actual, expected):
    # On Windows, NumPy 1.x can use int32 for indices that the compiled builder stores as int64.
    assert actual.shape == expected.shape
    assert actual.dtype.kind == expected.dtype.kind
    np.testing.assert_array_equal(actual, expected, strict=expected.dtype.kind not in "iu")


@pytest.mark.parametrize("int32_nodes", [False, True], ids=["native", "int32"])
def test_case_lists_keep_order_and_trip_weights(monkeypatch, int32_nodes):
    setups, states = _cases()
    if int32_nodes:
        sides = vii._sides

        def sides32(su, st):
            return tuple(side.astype(np.int32) for side in sides(su, st))

        monkeypatch.setattr(vii, "_sides", sides32)
    ref = vii._build_lists_reference
    monkeypatch.setattr(vii, "_build_lists_reference", lambda *_: pytest.fail("rebuilt lists one interval at a time"))
    for st in states:
        st._onset = (True, False)
    for itr in (None, 0, 1, -2, -1):
        if itr is not None:
            for su, st in zip(setups, states):
                st.itr = [itr if itr >= 0 else len(side) + itr for side in vii._sides(su, st)]
        for su, st in [([s], [t]) for s, t in zip(setups, states)] + [(setups, states)]:
            expected = ref(su, st)
            actual = vii._build_lists(su, st)
            groups = [(actual.kinds[k], expected.kinds[k]) for k in expected.kinds]
            groups.extend([(actual.sim, expected.sim), (actual.te, expected.te), (actual.drop, expected.drop)])
            for a, b in groups:
                assert list(a) == list(b)
                for key in b:
                    _assert_list_column(a[key], b[key])
            for a, b in zip(actual.flat or vnb.flat_lists(actual), vnb.flat_lists(expected)):
                for x, y in zip(a, b):
                    _assert_list_column(x, y)


def _batch_inputs(setups, states):
    x = np.stack([s.x for s in states])
    ue = np.stack([np.abs(vii._coupling_matrices(s, t)[0]) for s, t in zip(setups, states)])
    # Use positive station values in the range of both closures.
    x[:, :, 0] = np.linspace(0.0002, 0.001, x.shape[1])
    x[:, :, 1] = x[:, :, 0] * np.linspace(2.1, 2.7, x.shape[1])
    x[:, :, 2] = 0.03
    return x, np.maximum(ue, 0.2), np.array([s.re_l for s in setups])


def test_shared_station_terms_and_derivatives(monkeypatch):
    setups, states = _cases()
    for st in states:
        st.itr = [10, 14]
    lists = vii._build_lists(setups, states)
    x, ue, re = _batch_inputs(setups, states)
    be = vii._Backend(np)
    ref = vii._evaluate_reference(be, lists, x, ue, re, True)
    actual = vii._evaluate(be, lists, x, ue, re, True)
    for a, b in zip(actual, ref):
        assert np.isfinite(b).all()
        np.testing.assert_allclose(a, b, rtol=0., atol=1e-12 * max(1., np.max(abs(b))))
    interval, sim, te = lists.flat
    # Reverse each chain to force a fresh closure at both ends of every interval.
    reverse = tuple(a[::-1].copy() for a in interval)
    fresh = tuple(np.zeros_like(a) for a in actual)
    vnb.evaluate(reverse, sim, te, x, ue, re, *fresh, True)
    for a, b in zip(actual, fresh):
        np.testing.assert_array_equal(a, b)
    trial = vii._evaluate(be, lists, x, ue, re, False)[0]
    np.testing.assert_array_equal(trial, fresh[0])

    calls = []
    laminar, turbulent = vnb.laminar_terms, vnb.turbulent_terms

    def count_laminar(*args):
        calls.append(vnb.LAMINAR)
        return laminar(*args)

    def count_turbulent(*args):
        calls.append(vnb.WAKE if args[-1] else vnb.TURBULENT)
        return turbulent(*args)

    monkeypatch.setattr(vnb, "laminar_terms", count_laminar)
    monkeypatch.setattr(vnb, "turbulent_terms", count_turbulent)
    vnb._interval_rows.py_func(interval, x, ue, re, np.zeros_like(trial), None, None, False, False)
    for k in (vnb.LAMINAR, vnb.TURBULENT, vnb.WAKE):
        # Each side has one more station than intervals. Each case has one wake.
        chains = len(states) * (1 if k == vnb.WAKE else 2)
        assert calls.count(k) == np.count_nonzero(interval[0] == k) + chains


@pytest.mark.parametrize("device", ["numpy", "cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_station_terms_do_not_cross_case_boundary(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    setups = [_setup("0012", 0.), _setup("4412", 10., 2e6)]
    states = [vii.initial_state(s) for s in setups]
    # End the first lower laminar chain at the start index of the next upper chain.
    lower = vii._sides(setups[0], states[0])[1]
    upper = vii._sides(setups[1], states[1])[0]
    states[0].itr = [10, np.flatnonzero(lower == upper[0]).item()]
    states[1].itr = [10, 14]
    lists = vii._build_lists(setups, states)
    lam = lists.kinds[vnb.LAMINAR]
    first = np.flatnonzero(lam["b"] == 1)[0]
    assert first > 0 and lam["b"][first - 1] == 0
    assert lam["g2"][first - 1] == lam["g1"][first]

    x, ue, re = _batch_inputs(setups, states)
    assert re[0] != re[1]
    ue[0], ue[1] = 1., 0.87
    # The float32 backend uses the device scatter path even on the CPU.
    be = vii._Backend(np) if device == "numpy" else vii._Backend(torch, torch.device(device), torch.float32)
    args = [be.arr(a) for a in (x, ue, re)]
    batch = vii._evaluate(be, lists, *args, True)
    trial = vii._evaluate(be, lists, *args, False)[0]
    for i, (su, st) in enumerate(zip(setups, states)):
        single = vii._build_lists([su], [st])
        ref = vii._evaluate(be, single, *(a[i:i + 1] for a in args), True)
        for a, b in zip(batch, ref):
            np.testing.assert_array_equal(be.host(a)[i], be.host(b)[0])
        np.testing.assert_array_equal(be.host(trial)[i], be.host(ref[0])[0])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_device_scatter_matches_coordinate_indices(device, dtype, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    setups, states = _cases()
    lists = vii._build_lists(setups, states)
    flat = vnb.flat_lists(lists)
    n = setups[0].n_st
    jb, jr, jc, ub, ur, uc = vnb.coo_indices(flat)
    j = ((jb * (3 * n) + jr) * (3 * n) + jc).ravel()
    u = ((ub * (3 * n) + ur) * n + uc).ravel()
    np.testing.assert_array_equal(vnb._coo_offsets(flat, n), np.concatenate((j, u)), strict=True)
    monkeypatch.setattr(vnb, "coo_indices", lambda *_: pytest.fail("expanded all coordinate arrays"))
    be = vii._Backend(torch, torch.device(device), dtype)
    args = [be.arr(a) for a in _batch_inputs(setups, states)]
    host = vii._evaluate(vii._Backend(np), lists, *(be.host(a) for a in args), True)
    actual = vii._evaluate_device(be, lists, *args, True)
    for a, b in zip(actual, host):
        torch.testing.assert_close(a, be.arr(b), rtol=0., atol=0.)


def test_start_and_output_reuse_the_same_edge_solution(monkeypatch):
    su = _setup()
    st = vii.initial_state(su)
    ue = vii.host_edge(su, st)[0]
    calls = []
    original = vii.host_edge

    def count(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(vii, "host_edge", count)
    monkeypatch.setattr(vii, "_p_and_b", lambda *_: pytest.fail("repeated a cached matrix product"))
    vii._residual_at_one(su, st)
    vii.case_outputs(su, st, ue)
    assert len(calls) == 1
    # The direct march uses the inviscid stagnation panel. Keep it fixed
    # here. A move to a different panel needs a new coupling product.
    assert not vii._update_structure(su, st, omega=0., transition=False, fixed_drop=st.drop)
    assert len(calls) == 2


def test_viscous_pressure_from_station_mass_defects():
    su = _setup()
    st = vii.initial_state(su)
    ue = vii.host_edge(su, st)[0]
    out = vii.case_outputs(su, st, ue)

    # The first station on each side stores displacement thickness [m].
    # All other active stations store mass defect [m].
    mass = st.x[:, 1].copy()
    ds = np.full(su.n, np.nan)
    signed = np.zeros(su.n)
    for side, sign in zip(vii._sides(su, st), (1., -1.)):
        ds[side[0]] = mass[side[0]]
        ds[side[1:]] = mass[side[1:]] / ue[side[1:]]
        mass[side[0]] *= ue[side[0]]
        signed[side] = sign * mass[side]
    np.testing.assert_array_equal(out["delta_star"], ds)

    # Compute the sources from the signed mass differences. The gap has no source.
    s = su.sys
    lay = s.layout
    sigma = np.zeros(su.n_src)
    for p, (i, j) in enumerate(zip(lay.idx1, lay.idx2)):
        if p not in lay.te_panel:
            sigma[p] = (signed[i] - signed[j]) / s.panel_len[p]
    sigma[lay.n_panels:] = np.diff(mass[su.n:]) / s.wake_len
    gamma = s.gamma_inv + s.gamma_src @ sigma
    cp = 1. - gamma**2
    assert not np.allclose(cp, 1. - s.gamma_inv**2)
    np.testing.assert_allclose(out["Cp"], cp, rtol=0., atol=1e-12)
    np.testing.assert_allclose(out["gamma"], gamma, rtol=0., atol=1e-12)


def test_transition_scan_keeps_onset_trips_and_ties():
    x = np.zeros((6, 3))
    dx = np.full(5, 0.25)
    rate = np.full(5, 4.)
    possible = np.zeros(5, dtype=bool)
    x[1:3, 2] = 8.
    x[3, 2] = 8.1

    def first(itr, trip=-1, check=True):
        return vnb._first_transition(x, dx, rate, possible, itr, 9., vii.EPS_W, trip, check)

    assert first(4) == 3
    assert first(2) == 2
    assert first(4, 1) == 1
    possible[0] = True
    assert first(4) == 0
    assert first(4, check=False) == 3
    x[3, 2] = np.nan
    assert first(4, check=False) == len(dx)


@pytest.mark.slow
def test_warm_polar_keeps_the_branches_and_work(monkeypatch):
    shape = airfoil("2412", n_points=161)
    angles = np.arange(-4., 13.)
    starts = []
    warm = vs.warm_state

    def record(setup, prev_setup, prev):
        starts.append((prev_setup.sys.alpha, setup.sys.alpha))
        return warm(setup, prev_setup, prev)

    monkeypatch.setattr(vs, "warm_state", record)

    def solve():
        starts.clear()
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always", UserWarning)
            result = vs.solve_viscous(shape, angles, 1e6)
        assert result.converged.all()
        return vars(result), starts.copy(), [(w.category, str(w.message)) for w in notes]

    fast = solve()
    assert fast[1] == [(i, i + 1) for i in range(12)] + [(-i, -i - 1) for i in range(4)]
    monkeypatch.setattr(vii, "_build_lists", vii._build_lists_reference)
    monkeypatch.setattr(vnb, "_first_transition", lambda *_: 0)

    def uncached(fn):
        def evaluate(interval, *args):
            return fn(tuple(a[::-1].copy() for a in interval), *args)
        return evaluate

    monkeypatch.setattr(vnb, "evaluate", uncached(vnb.evaluate))
    monkeypatch.setattr(vnb, "evaluate_residuals", uncached(vnb.evaluate_residuals))
    np.testing.assert_equal(fast, solve())
