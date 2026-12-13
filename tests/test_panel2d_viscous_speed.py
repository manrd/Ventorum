# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity tests of the fast paths of the Ventorum-2D viscous solver.

The fast paths (compiled equations and marches of
:mod:`ventorum.panel2d.viscous_numba`, LU solves of torch on the CPU, reuse of
unchanged matrices, the rank-2 solve of the edge-velocity system, the
free-air matrix cache and the compiled wake trace of
:mod:`ventorum.panel2d.coupling`) must give the results of the numpy
reference code to round-off. The reference code runs with
``vii._FAST = False`` and ``coupling._FAST = False``.
"""

from __future__ import annotations

import contextlib
import warnings

import numpy as np
import pytest
import torch

from ventorum.airfoil.geometry import AirfoilShape
from ventorum.ibl2d import closure as cl
from ventorum.ibl2d import equations as eq
from ventorum.ibl2d import march as mr
from ventorum.ibl2d import transition as tr
from ventorum.panel2d import coupling as cp
from ventorum.panel2d import solver as sv
from ventorum.panel2d import viscous_numba as vnb
from ventorum.panel2d import vii
from ventorum.panel2d import viscous as vs
from ventorum.panel2d.viscous import solve_viscous
from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch

pytestmark = pytest.mark.skipif(not vnb.HAVE_NUMBA, reason="numba is not available")

ANGLES = list(range(-4, 13))
KW = dict(ncrit=9.0, xtr=(1.0, 1.0), height=None, height_reference="pivot", wake_length=1.0, n_wake=30)


@contextlib.contextmanager
def reference_path():
    """Run the numpy reference code inside the context."""
    fast, cfast = vii._FAST, cp._FAST
    vii._FAST, cp._FAST = False, False
    try:
        yield
    finally:
        vii._FAST, cp._FAST = fast, cfast


def _setup(code="2412", alpha=4.0, n_points=161):
    shape = AirfoilShape.naca(code, n_points=n_points)
    return vs.prepare_case(shape.coords, alpha, 1e6, **KW)


# ---------------------------------------------------------------------------
# Closures and station equations
# ---------------------------------------------------------------------------


def test_closures_agree_with_the_numpy_closures():
    """The scalar closures give the values and derivatives of the numpy closures to round-off."""
    hs = np.concatenate([np.linspace(1.05, 9.0, 157), [4.0, 7.4, 2.5]])
    rts = np.array([50.0, 400.0, 401.0, 2e3, 1e5])
    for h in hs:
        for ref, new in ((cl.laminar_h_star(h), vnb.laminar_h_star(h)),
                         (cl.laminar_cf_factor(h), vnb.laminar_cf_factor(h)),
                         (cl.laminar_dissipation_factor(h), vnb.laminar_dissipation_factor(h)),
                         (tr.critical_re_theta(h), vnb.critical_re_theta(h)),
                         (tr.amplification_rate(h), vnb.amplification_rate(h)),
                         (tr.growth_factor(h), vnb.growth_factor(h))):
            np.testing.assert_allclose(np.ravel(ref), new, rtol=1e-13, atol=1e-300)
        for rt in rts:
            np.testing.assert_allclose(np.ravel(cl.turbulent_h_star(h, rt)), vnb.turbulent_h_star(h, rt),
                                       rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(np.ravel(cl.turbulent_cf(h, rt)), vnb.turbulent_cf(h, rt),
                                       rtol=1e-12, atol=1e-18)
            np.testing.assert_allclose(np.ravel(tr.transition_growth_rate(h, 1e-3, rt)),
                                       vnb.transition_growth_rate(h, 1e-3, rt), rtol=1e-12, atol=1e-300)


def _state(kind_turb=False):
    """Return two station states (theta, delta_star, c, ue)."""
    if kind_turb:
        return (2e-3, 3.2e-3, 0.03, 1.10), (2.2e-3, 3.4e-3, 0.031, 1.08)
    return (2e-4, 5e-4, 2.0, 1.20), (2.1e-4, 5.3e-4, 2.5, 1.19)


@pytest.mark.parametrize("kind", [eq.LAMINAR, eq.TURBULENT, eq.WAKE, eq.TRANSITION])
@pytest.mark.parametrize("law", [False, True])
@pytest.mark.parametrize("h_fix", [None, 2.4])
def test_station_newton_agrees_with_the_march_reference(kind, law, h_fix):
    """The compiled station Newton iteration gives the reference station to round-off."""
    st1, guess = _state(kind in (eq.TURBULENT, eq.WAKE))
    if kind == eq.TRANSITION:
        st1 = (2e-4, 5e-4, 8.95, 1.20)
        guess = (2.1e-4, 5.3e-4, 0.03)
    guess = guess[:3]
    re, ue2, dxi = 1e6, 1.19, 0.01
    la, ld = 1.19, 0.5
    with np.errstate(all="ignore"):
        ref = mr.station_newton(kind, tuple(np.array([v]) for v in st1), np.array([ue2]), np.array([dxi]),
                                np.array([re]), tuple(np.array([v]) for v in guess), ncrit=np.array([9.0]),
                                w_forced=np.array([2.0]), h_fix=None if h_fix is None else np.array([h_fix]),
                                law=(np.array([la]), np.array([ld])) if law else None)
    new = vnb.station_newton(kind, st1, ue2, dxi, re, guess, 9.0, 2.0, h_fix is not None,
                             0.0 if h_fix is None else h_fix, la if law else 0.0, ld if law else np.nan)
    assert bool(ref[3][0]) == new[3]
    np.testing.assert_allclose([ref[0][0], ref[1][0], ref[2][0]], new[:3], rtol=1e-11, atol=0.0)


def test_initial_trip_with_subcritical_upstream_station():
    """Both initial marches use the trip until the coupled solve predicts the downstream state."""
    start = (4e-4, 2.54 * 4e-4, 0.43, 1.0)
    guess = (4.5e-4, 9e-4, 0.06)
    trip = 0.95
    ref = mr.station_newton(eq.TRANSITION, tuple(np.array([v]) for v in start), np.array([0.992]),
                            np.array([0.02]), 1e6, tuple(np.array([v]) for v in guess),
                            ncrit=np.array([0.5]), w_forced=np.array([trip]))
    fast = vnb.station_newton(eq.TRANSITION, start, 0.992, 0.02, 1e6, guess, 0.5, trip, False, 0.0, 0.0, np.nan)
    assert ref[3][0] and fast[3]
    assert ref[4][0] == fast[4] == trip
    np.testing.assert_allclose([a[0] for a in ref[:3]], fast[:3], rtol=1e-12)


def _evaluate_both(setup, st):
    """Return (R, J) of the reference and of the compiled equations at one state."""
    P, B = vii._p_and_b(setup, st)
    ue_inv = P @ setup.base
    D = P @ setup.sens @ B
    S = vii._dstar_mask(setup, st).astype(float)
    drop_b = np.array([0] if st.drop >= 0 else [], dtype=int)
    drop_g = np.array([st.drop] if st.drop >= 0 else [], dtype=int)
    out = []
    for fast in (False, True):
        vii._FAST = fast
        try:
            lists = vii._build_lists([setup], [st])
            with np.errstate(all="ignore"):
                R, J, _ = vii._residual_m(vii._Backend(np), lists, st.x[None], ue_inv[None], D[None],
                                          np.array([setup.re_l]), S[None], drop_b, drop_g, True)
        finally:
            vii._FAST = True
        out.append((R, J))
    return out


@pytest.mark.parametrize("alpha", [-4.0, 4.0, 10.0])
def test_compiled_equations_agree_with_the_reference(alpha):
    """Residuals and Jacobians of all equation kinds agree to round-off (direct-march state)."""
    setup = _setup(alpha=alpha)
    st = vii.initial_state(setup)
    lists = vii._build_lists([setup], [st])
    kinds = {k for k, lst in lists.kinds.items() if lst["b"].size}
    assert {eq.LAMINAR, eq.TURBULENT, eq.WAKE, eq.TRANSITION, eq.POST} <= kinds
    (R0, J0), (R1, J1) = _evaluate_both(setup, st)
    assert np.mean(np.isfinite(R0)) > 0.9
    np.testing.assert_array_equal(np.isfinite(R1), np.isfinite(R0))
    np.testing.assert_allclose(R1, R0, rtol=0.0, atol=1e-12 * max(1.0, np.nanmax(np.abs(R0))))
    np.testing.assert_allclose(J1, J0, rtol=0.0, atol=1e-12 * np.nanmax(np.abs(J0)))


@pytest.mark.parametrize("code,alpha", [("2412", 2.0), ("0012", 0.0)])
def test_compiled_equations_agree_with_a_dropped_stagnation_node(code, alpha):
    """Check both similarity residuals and Jacobians next to the dropped node."""
    setup = _setup(code=code, alpha=alpha)
    st = vii.initial_state(setup)
    st2 = st.copy()
    if code == "0012":
        assert st2.drop >= 0
    if st2.drop < 0:
        st2.drop = st2.i_s + 1
        vii.to_mixed(setup, st2, np.column_stack([st.x[:, 0], np.abs(st.x[:, 1]), st.x[:, 2]]),
                     np.ones(setup.n_st))
    sim = vii._build_lists([setup], [st2]).sim
    neighbours = st2.drop + np.array([-1, 1])
    for key in ("g", "gu", "gl"):
        np.testing.assert_array_equal(sim[key], neighbours)
    (R0, J0), (R1, J1) = _evaluate_both(setup, st2)
    rows = (3 * neighbours[:, None] + np.arange(3)).ravel()
    assert np.isfinite(R0[0, rows]).all()
    assert np.isfinite(J0[0, rows]).all()
    scale = np.maximum(1.0, np.max(np.abs(J0[0, rows]), axis=1))
    assert np.all(np.abs(J1[0, rows] - J0[0, rows]) <= 1e-12 * scale[:, None])
    finite = np.isfinite(R0)
    np.testing.assert_array_equal(finite, np.isfinite(R1))
    np.testing.assert_allclose(R1[finite], R0[finite], rtol=1e-12, atol=1e-14)


def test_cached_equation_lists_equal_a_new_build():
    """The joined per-case lists of a batch equal the lists of a new build (values and dtypes)."""
    setups = [_setup(alpha=a) for a in (2.0, 6.0)]
    states = [vii.initial_state(s) for s in setups]
    fast = vii._build_lists(setups, states)
    again = vii._build_lists(setups, states)
    with reference_path():
        ref = vii._build_lists(setups, states)
    for a, b in ((fast, ref), (again, ref)):
        groups = [(a.kinds[k], b.kinds[k]) for k in b.kinds] + [(a.sim, b.sim), (a.te, b.te), (a.drop, b.drop)]
        for da, db in groups:
            assert da.keys() == db.keys()
            for key in db:
                assert da[key].dtype == db[key].dtype, key
                np.testing.assert_array_equal(da[key], db[key])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_singular_trial_keeps_the_other_residual(device):
    """A failed evaluation in a joint line search leaves the other case intact."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    setups = [_setup(alpha=a, n_points=81) for a in (0.0, 2.0)]
    states = [vii.initial_state(s) for s in setups]
    be = vii._Backend(torch, torch.device(device), torch.float32)
    lists = vii._build_lists(setups, states)
    x = be.arr(np.stack([st.x for st in states]))
    ue = be.arr(np.stack([np.abs(vii._coupling_matrices(s, st)[0]) for s, st in zip(setups, states)]))
    re = be.arr(np.array([s.re_l for s in setups]))
    reference = vii._evaluate(be, lists, x, ue, re, False)[0]
    assert torch.isfinite(reference[1]).all()
    x[0, :, 1] = x[0, :, 0]
    trial = vii._evaluate(be, lists, x, ue, re, False)[0]
    assert not torch.isfinite(trial[0]).all()
    assert torch.equal(trial[1], reference[1])


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_device_equations_agree_with_the_reference(device, dtype):
    """The host equations copied to a device (or in float32) agree with the reference on the device."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    setups = [_setup(alpha=a) for a in (2.0, 6.0)]
    states = [vii.initial_state(s) for s in setups]
    be = vii._Backend(torch, torch.device(device), dtype)
    X = be.arr(np.stack([s.x for s in states]))
    UE = be.arr(np.stack([np.abs(vii._coupling_matrices(su, st)[0]) for su, st in zip(setups, states)]))
    re = be.arr(np.array([s.re_l for s in setups]))
    out = []
    for fast in (False, True):
        vii._FAST = fast
        try:
            lists = vii._build_lists(setups, states)
            lists.flat = None
            with np.errstate(all="ignore"):
                out.append([be.host(a) for a in vii._evaluate(be, lists, X, UE, re, True)])
        finally:
            vii._FAST = True
    rel = 1e-12 if dtype == torch.float64 else 2e-6
    for a, b in zip(*out):
        both = np.isfinite(a) & np.isfinite(b)
        assert both.mean() > 0.95
        if dtype == torch.float64:
            np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
        np.testing.assert_allclose(b[both], a[both], rtol=0.0, atol=rel * np.max(np.abs(a[both])))


@pytest.mark.parametrize("sweeps", [0, 2])
def test_compiled_marches_agree_with_the_reference(sweeps):
    """The direct and the quasi-simultaneous first estimates agree to round-off."""
    setup = _setup(alpha=6.0)
    fast = vii.initial_state(setup, sweeps=sweeps)
    with reference_path():
        ref = vii.initial_state(setup, sweeps=sweeps)
    assert fast.itr == ref.itr
    assert (fast.i_s, fast.drop) == (ref.i_s, ref.drop)
    np.testing.assert_allclose(fast.x, ref.x, rtol=1e-9, atol=0.0)


@pytest.mark.parametrize("height", [None, 0.4])
def test_fast_coupling_system_agrees_with_the_reference(height):
    """The cached free-air matrices and the compiled wake trace give the reference coupling system."""
    shape = AirfoilShape.naca("2412", n_points=161)
    cp._free_air.clear()
    first = cp.build_coupling_system(shape, 3.0, height=height)
    second = cp.build_coupling_system(shape, 3.0, height=height)
    with reference_path():
        ref = cp.build_coupling_system(shape, 3.0, height=height)
    for name in ("gamma_inv", "gamma_src", "q_inv", "q_src", "wake_nodes"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        a, b = getattr(first, name), getattr(ref, name)
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-12 * np.max(np.abs(b)))


def test_sheet_velocity_agrees_with_the_velocity_matrices():
    """The compiled sheet velocity equals the reference velocity (blunt and sharp edges, ground).

    The two paths evaluate the same terms with other formulas and in another
    order, so they can differ by round-off. The bound is the round-off size
    of the reference itself: the summation bound 2 (n + 8) eps times the
    sum of the term magnitudes |V_gamma| |gamma| + |V_inf| [m/s], plus 8 times
    the largest change of the reference when every input coordinate moves
    by one unit of round-off (8 random moves). Near the trailing edge the
    terms cancel, so a bound relative to the result alone tests noise: one
    point 5 % of the chord behind the edge differed by 1.2e-13 on another
    platform, where a one-unit move of the inputs changes the reference by
    5.5e-14. The last assertion keeps the bound at the round-off level.
    """
    rng = np.random.default_rng(3)
    for blunt in (True, False):
        nodes = AirfoilShape.naca("2412", n_points=81).coords.copy()
        if not blunt:
            nodes[-1] = nodes[0]
        layout = sv.panel_layout([nodes])
        assert (layout.te_panel[0] >= 0) == blunt
        gamma = rng.standard_normal(len(nodes))
        pts = np.array([[1.05, 0.01], [1.3, -0.05], [0.5, 0.2]])
        for ground, shift in ((False, 0.0), (True, 0.5)):
            nd = nodes + np.array([0.0, shift])
            v_inf = np.array([0.99, 0.05])
            with reference_path():
                ref = cp._vortex_velocity(pts + np.array([0.0, shift]), nd, layout, gamma, ground, v_inf)
            new = cp._vortex_velocity(pts + np.array([0.0, shift]), nd, layout, gamma, ground, v_inf)
            eps = np.finfo(np.float64).eps
            p = pts + np.array([0.0, shift])
            with reference_path():
                vg, _ = cp._velocity_matrices(p, nd, layout, np.array([[1.0, 0.0], [2.0, 0.0]]), ground)
                moves = np.random.default_rng(7)
                spread = np.zeros_like(ref)
                for _ in range(8):
                    nd_m = nd * (1.0 + eps * moves.uniform(-1.0, 1.0, nd.shape))
                    p_m = p * (1.0 + eps * moves.uniform(-1.0, 1.0, p.shape))
                    moved = cp._vortex_velocity(p_m, nd_m, layout, gamma, ground, v_inf)
                    spread = np.maximum(spread, np.abs(moved - ref))
            terms = np.abs(vg) @ np.abs(gamma) + np.abs(v_inf)[None, :]
            bound = 2.0 * (len(gamma) + 8) * eps * terms + 8.0 * spread
            assert np.all(np.abs(new - ref) <= bound), (np.abs(new - ref), bound)
            # The bound must stay a round-off bound, not a loose tolerance.
            assert np.all(bound < 1e-10 * np.maximum(np.abs(ref), 1.0))


# ---------------------------------------------------------------------------
# Full polars (README case: NACA 2412 and 0012, Re 1e6, Ncrit 9, alpha -4 to 12 deg, 161 points)
# ---------------------------------------------------------------------------


def _polar(code):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solve_viscous(AirfoilShape.naca(code, n_points=161), ANGLES, Re=1e6, mach=0, ncrit=9,
                             xtr=(1.0, 1.0))


def _assert_rows_agree(a, b, tol=1e-8):
    """Assert the same convergence flags, loads and transition points."""
    np.testing.assert_array_equal(np.asarray(a["converged"]), np.asarray(b["converged"]))
    ok = np.asarray(a["converged"])
    for key in ("Cl", "Cd", "Cm"):
        np.testing.assert_allclose(np.asarray(a[key])[ok], np.asarray(b[key])[ok], rtol=0.0, atol=tol)
    xa = np.asarray(a["xtr"], dtype=float)[ok]
    xb = np.asarray(b["xtr"], dtype=float)[ok]
    np.testing.assert_allclose(xa, xb, rtol=0.0, atol=tol)


def _rows(res):
    return {"converged": res.converged, "Cl": res.Cl, "Cd": res.Cd, "Cm": res.Cm,
            "xtr": res.transition_positions}


@pytest.mark.slow
@pytest.mark.parametrize("code", ["2412", "0012"])
def test_sequential_polar_agrees_with_the_reference(code):
    """The fast sequential polar equals the reference polar to round-off (all angles)."""
    fast = _polar(code)
    with reference_path():
        ref = _polar(code)
    assert np.all(ref.converged)
    _assert_rows_agree(_rows(fast), _rows(ref))


def _batch(device, dtype="float64"):
    cases = [ViscousCase(coordinates=AirfoilShape.naca(code, n_points=161), alpha=a, Re=1e6)
             for code in ("2412", "0012") for a in ANGLES]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solve_viscous_batch(cases, device=device, dtype=dtype)


def _batch_rows(res, k):
    part = res[k * len(ANGLES):(k + 1) * len(ANGLES)]
    return {"converged": [r.converged for r in part], "Cl": [r.Cl for r in part], "Cd": [r.Cd for r in part],
            "Cm": [r.Cm for r in part], "xtr": [r.transition_positions for r in part]}


@pytest.mark.slow
def test_cpu_batch_polars_agree_with_the_sequential_polars():
    """The compiled CPU batch on numpy float64 arrays gives both sequential polars to round-off."""
    bat = _batch("cpu")
    for k, code in enumerate(("2412", "0012")):
        _assert_rows_agree(_batch_rows(bat, k), _rows(_polar(code)))


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_batch_polars_agree_with_the_sequential_polars():
    """The CUDA batch in float64 gives the sequential polars of both sections to round-off."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    bat = _batch("cuda")
    for k, code in enumerate(("2412", "0012")):
        _assert_rows_agree(_batch_rows(bat, k), _rows(_polar(code)))


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_float32_batch_stays_within_the_float32_rule():
    """Every angle that the CUDA batch converges in float32 agrees with the float64 polar (accuracy rule).

    Tolerances: |dCl| < 1e-4 and relative |dCd| < 1e-3, the float32 floor of the 2D viscous batch test
    ``tests/test_panel2d_viscous_batch.py::test_batch_cuda``; |dCm| < 1e-4, the float32 floor on
    coefficients of ``tests/test_gpu_rates.py`` (that batch test has no Cm check). Measured agreement on
    this case: |dCl| 2.6e-6, relative |dCd| 5.2e-5.

    At the default tolerance 1e-6 only part of the angles converge: the float64 solution rounded to
    float32 has a residual above 1e-6 at almost every angle, so convergence depends on the round-off of
    the iteration. The share of converged angles is printed and has no minimum; at least one angle must
    converge, so that the test cannot pass without a comparison.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    bat = _batch("cuda", "float32")
    n_ok = 0
    for k, code in enumerate(("2412", "0012")):
        rows, ref = _batch_rows(bat, k), _rows(_polar(code))
        ok = np.asarray(rows["converged"])
        n_ok += int(ok.sum())
        print(f"\n[float32 CUDA] NACA {code}: {int(ok.sum())} of {len(ok)} angles converged")
        if not ok.any():
            continue
        np.testing.assert_array_less(np.abs(np.asarray(rows["Cl"])[ok] - ref["Cl"][ok]), 1e-4)
        np.testing.assert_array_less(np.abs(np.asarray(rows["Cd"])[ok] / ref["Cd"][ok] - 1.0), 1e-3)
        np.testing.assert_array_less(np.abs(np.asarray(rows["Cm"])[ok] - ref["Cm"][ok]), 1e-4)
    assert n_ok >= 1


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_device_station_transfers_are_packed(monkeypatch, device):
    """One station download and one value upload per evaluation. Reuse the scatter map."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    setups = [_setup(code="0012", alpha=a, n_points=81) for a in (0., 2.)]
    states = [vii.initial_state(s) for s in setups]
    be = vii._Backend(torch, torch.device(device), torch.float32)
    lists = vii._build_lists(setups, states)
    x = be.arr(np.stack([st.x for st in states]))
    ue = be.arr(np.stack([np.abs(vii._coupling_matrices(s, st)[0]) for s, st in zip(setups, states)]))
    re = be.arr(np.array([s.re_l for s in setups]))
    copies = []
    host, arr = be.host, be.arr

    def download(a):
        copies.append(("host", a.numel()))
        return host(a)

    def upload(a, integer=False):
        copies.append(("indices" if integer else "values", a.size))
        return arr(a, integer)

    monkeypatch.setattr(be, "host", download)
    monkeypatch.setattr(be, "arr", upload)
    rows = 3 * (ue.numel() - lists.drop["b"].size)
    incoming = ("host", x.numel() + ue.numel() + re.numel())
    values = ("values", x.numel() + 12 * rows)
    first = vii._evaluate(be, lists, x, ue, re, True)
    assert copies == [incoming, ("indices", 12 * rows), values]
    copies.clear()
    second = vii._evaluate(be, lists, x, ue, re, True)
    assert copies == [incoming, values]
    for a, b in zip(first, second):
        torch.testing.assert_close(a, b, rtol=0., atol=0., equal_nan=True)
    copies.clear()
    trial = vii._evaluate(be, lists, x, ue, re, False)[0]
    assert copies == [incoming, ("values", x.numel())]
    torch.testing.assert_close(first[0], trial, rtol=0., atol=0., equal_nan=True)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_cold_batch_scales_one_influence_product(monkeypatch, device):
    """A change of omega alone must not rebuild the geometric product."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    su = _setup(code="0012", alpha=0., n_points=81)
    st = vii.initial_state(su)
    p, b = vii._p_and_b(su, st)
    influence = p @ (su.sens @ b)
    stacks, factors = [], []
    original = vii._Backend.stack
    evaluate = vii._residual_m

    def stack(self, arrays):
        stacks.append(len(arrays))
        return original(self, arrays)

    def check(be, lists, x, ui, d, *args):
        if args[-1]:
            omega = 2. ** len(factors) / 64.
            factors.append(omega)
            np.testing.assert_allclose(be.host(d)[0], omega * influence, rtol=0., atol=1e-12 * np.max(abs(influence)))
        return evaluate(be, lists, x, ui, d, *args)

    monkeypatch.setattr(vii._Backend, "stack", stack)
    monkeypatch.setattr(vii, "_residual_m", check)
    monkeypatch.setattr(vii, "OMEGA_STEP_RESIDUAL", np.inf)
    monkeypatch.setattr(vii, "_update_structure", lambda *args, **kw: False)
    vii.newton_solve([su, su], [st.copy(), st.copy()], max_iter=3, xp=torch, device=device, dtype=torch.float64)
    assert len(factors) == 4
    assert stacks == [2, 2]
