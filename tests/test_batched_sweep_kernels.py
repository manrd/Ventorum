# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Batched induced-velocity and Trefftz-plane kernels of the sweeps.

The cases of a sweep (for example its angles of attack) use the same source
horseshoes, or the same Trefftz-plane vortex positions, and differ only in
the wake direction and the circulation. One batched kernel call then gives
the induced velocity of all cases. Each (case, point) row of the batched
kernel uses the same operations, in the same order, as the kernel of one
case, so each case keeps the bits of its own call.

The tests pin the results of the sweep paths. Each path runs with the
batched kernels and with one kernel call per case (the test hook
``vortex._BATCH_KERNELS_ENABLED``). The results must be equal to the bit.
The kernel tests compare the batched kernels with the kernels of one case
(Numba and Cython: to the bit) and with the numpy reference (to round-off).
"""

from __future__ import annotations

import importlib.util
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero import loads as loads_mod
from ventorum.aero import vortex as V
from ventorum.aero.system import UnknownMap, build_sources, panel_targets
from ventorum.geometry.lattice import build_lattice
from ventorum.solvers.factory import make_solver

HAVE_CYTHON = importlib.util.find_spec("ventorum.aero.vortex_cython") is not None
COMPILED = ["numba"] + (["cython"] if HAVE_CYTHON else [])

TOTALS = ("CL", "CDi", "CDp", "CD_total", "Cl", "Cm", "Cn", "CY", "CDi_nearfield", "e")
SPANWISE = ("gamma", "Cl", "Cd_i", "alpha_eff", "alpha_i", "local_lift", "Cm_section", "Cd_profile")
ALPHAS_33 = np.linspace(-4.0, 12.0, 33)

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(autouse=True)
def _restore_kernel_backend():
    old = V._kernel_backend
    yield
    V._kernel_backend = old


def _rect_wing(semi_span=5.0, chord=1.25):
    """Return the rectangular wing of the sweep workloads (aspect ratio 8; lengths in m)."""
    return vt.LiftingSurface(name="PerfWing", semi_span=semi_span, sections=[
        vt.WingSection(y_frac=0.0, chord=chord, airfoil=vt.LinearAirfoil()),
        vt.WingSection(y_frac=1.0, chord=chord, airfoil=vt.LinearAirfoil())])


def _swept_wing(airfoil=None):
    """Return a tapered wing with 30 deg leading-edge sweep (lengths in m)."""
    af = airfoil if airfoil is not None else vt.LinearAirfoil()
    return vt.LiftingSurface(name="W", semi_span=5.0, sweep_le=np.radians(30.0), sections=[
        vt.WingSection(y_frac=0.0, chord=1.5, airfoil=af), vt.WingSection(y_frac=1.0, chord=0.6, airfoil=af)])


def _wing_tail():
    """Return the wing and the horizontal tail of the wing-tail workload (lengths in m)."""
    tail = vt.LiftingSurface(name="PerfTail", semi_span=1.5, position=np.array([4.0, 0.0, 0.3]), sections=[
        vt.WingSection(y_frac=0.0, chord=0.6, airfoil=vt.LinearAirfoil()),
        vt.WingSection(y_frac=1.0, chord=0.6, airfoil=vt.LinearAirfoil())])
    return vt.Aircraft(name="PerfWingTail", surfaces=[_rect_wing(), tail])


def _tabulated():
    a = np.radians(np.arange(-12.0, 23.0))
    return vt.TabulatedAirfoil(alpha=a, Cl_data=2 * np.pi * np.sin(a) * np.cos(a) ** 2,
                               Cd_data=0.008 + 0.02 * a ** 2, Cm_data=-0.04 + 0.01 * a)


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))


def _assert_same_results(batched, single):
    """Assert that two lists of SolverResult are equal to the bit (totals, trust, spanwise loads)."""
    assert len(batched) == len(single)
    for r, s in zip(batched, single):
        for name in TOTALS:
            assert _same(getattr(r.totals, name), getattr(s.totals, name)), name
        assert r.totals.trust.score == s.totals.trust.score
        assert r.converged == s.converged
        assert np.array_equal(r.details["gamma"], s.details["gamma"])
        for sw_r, sw_s in zip(r.spanwise, s.spanwise, strict=True):
            for name in SPANWISE:
                assert _same(getattr(sw_r, name), getattr(sw_s, name)), name


def _both(fn, monkeypatch):
    """Return ``(batched, per_case)``: *fn()* with the batched kernels and with one kernel call per case."""
    from ventorum import gpu

    gpu.set_device("cpu")
    monkeypatch.setattr(V, "_BATCH_KERNELS_ENABLED", True, raising=False)
    batched = fn()
    monkeypatch.setattr(V, "_BATCH_KERNELS_ENABLED", False, raising=False)
    per_case = fn()
    monkeypatch.setattr(V, "_BATCH_KERNELS_ENABLED", True, raising=False)
    return batched, per_case


# --- sweep paths: batched kernels against one kernel call per case ------------------


@pytest.mark.parametrize("wing", ["rect", "swept"])
def test_linear_lifting_line_sweep(wing, monkeypatch):
    """The linear lifting-line sweep (n80, 33 angles) keeps its bits with the batched force velocity."""
    geom = _rect_wing() if wing == "rect" else _swept_wing()
    st = vt.SolverSettings(solver_type="linear", n_panels=80)
    batched, per_case = _both(lambda: vt.analyze_sweep(geom, ALPHAS_33, V_inf=30.0, settings=st), monkeypatch)
    _assert_same_results(batched, per_case)


@pytest.mark.parametrize("wing", ["rect", "swept"])
def test_nonlinear_lifting_line_sweep(wing, monkeypatch):
    """The nonlinear lifting-line sweep (n80, 33 angles) keeps its bits."""
    geom = _rect_wing() if wing == "rect" else _swept_wing(_tabulated())
    if wing == "rect":
        geom = vt.LiftingSurface(name="PerfWing", semi_span=5.0, sections=[
            vt.WingSection(y_frac=0.0, chord=1.25, airfoil=_tabulated()),
            vt.WingSection(y_frac=1.0, chord=1.25, airfoil=_tabulated())])
    st = vt.SolverSettings(solver_type="nonlinear", n_panels=80)
    batched, per_case = _both(lambda: vt.analyze_sweep(geom, ALPHAS_33, V_inf=30.0, settings=st), monkeypatch)
    _assert_same_results(batched, per_case)


@pytest.mark.parametrize("panels,n_jobs,wake", [(40, "auto", "freestream"), (40, "auto", "body"), (40, 1, "freestream")])
def test_vlm_sweep_n40(panels, n_jobs, wake, monkeypatch):
    """The VLM sweep n40 c4 (33 angles) keeps its bits with the batched wake part of the loads."""
    st = vt.SolverSettings(solver_type="vlm", n_panels=panels, n_chord=4, wake_alignment=wake)
    batched, per_case = _both(lambda: vt.analyze_sweep(_rect_wing(), ALPHAS_33, settings=st, n_jobs=n_jobs),
                              monkeypatch)
    _assert_same_results(batched, per_case)


@pytest.mark.parametrize("n_jobs", [1, "auto"])
def test_vlm_sweep_n80(n_jobs, monkeypatch):
    """The VLM sweep n80 c4 (33 angles; one batch, and the parallel plan) keeps its bits."""
    st = vt.SolverSettings(solver_type="vlm", n_panels=80, n_chord=4)
    batched, per_case = _both(lambda: vt.analyze_sweep(_rect_wing(), ALPHAS_33, settings=st, n_jobs=n_jobs),
                              monkeypatch)
    _assert_same_results(batched, per_case)


@pytest.mark.parametrize("n_jobs", [1, "auto"])
def test_wing_tail_sweep(n_jobs, monkeypatch):
    """The wing-tail VLM sweep n40 c4 (33 angles, two core groups) keeps its bits."""
    st = vt.SolverSettings(solver_type="vlm", n_panels=40, n_chord=4)
    batched, per_case = _both(lambda: vt.analyze_sweep(_wing_tail(), ALPHAS_33, settings=st, n_jobs=n_jobs),
                              monkeypatch)
    _assert_same_results(batched, per_case)


def test_wing_tail_linear_sweep(monkeypatch):
    """The wing-tail linear lifting-line sweep (two core groups) keeps its bits."""
    st = vt.SolverSettings(solver_type="linear", n_panels=40)
    batched, per_case = _both(lambda: vt.analyze_sweep(_wing_tail(), ALPHAS_33, settings=st), monkeypatch)
    _assert_same_results(batched, per_case)


def _batch_on_lattice(solver_name, conds, st, geom=None):
    """Solve *conds* as one ``solve_batch`` on one lattice (no kernel cache: the direct batch path)."""
    ac = vt.Aircraft(name="SingleWing", surfaces=[_rect_wing()]) if geom is None else geom
    ac.compute_reference_values()
    rp = ac.moment_reference()
    solver = make_solver(solver_name)
    lat = solver.build(ac, st, conds[0], None, rp)
    return solver.solve_batch(lat, conds, st, ac.S_ref, ac.b_ref, ac.c_ref, ref_point=rp, main_surface=0,
                              continuation=False)


@pytest.mark.parametrize("solver_name", ["vlm", "linear"])
def test_sideslip_batch(solver_name, monkeypatch):
    """A batch of 9 sideslip angles (asymmetric cases, no kernel cache) keeps its bits."""
    st = vt.SolverSettings(solver_type=solver_name, n_panels=40, n_chord=4 if solver_name == "vlm" else None)
    conds = [vt.FlightCondition(V_inf=50.0, alpha=np.radians(4.0), beta=np.radians(b))
             for b in np.linspace(0.5, 8.0, 9)]
    batched, per_case = _both(lambda: _batch_on_lattice(solver_name, conds, st), monkeypatch)
    _assert_same_results(batched, per_case)


def test_mixed_symmetry_batch(monkeypatch):
    """A batch with symmetric and asymmetric cases (two fold groups) keeps its bits."""
    st = vt.SolverSettings(solver_type="vlm", n_panels=20, n_chord=4)
    conds = [vt.FlightCondition(V_inf=50.0, alpha=np.radians(4.0), beta=np.radians(b))
             for b in (0.0, 2.0, -2.0, 0.0, 4.0)]
    batched, per_case = _both(lambda: _batch_on_lattice("vlm", conds, st), monkeypatch)
    _assert_same_results(batched, per_case)


def test_compressible_vlm_sweep(monkeypatch):
    """A VLM sweep with a Mach number (stretched loads, one evaluation per case) keeps its bits."""
    st = vt.SolverSettings(solver_type="vlm", n_panels=20, n_chord=4)
    cond = vt.FlightCondition(V_inf=60.0, mach=0.25)
    solver = make_solver("vlm")
    batched, per_case = _both(lambda: solver.solve_sweep(_rect_wing(), cond, st, np.radians([0.0, 4.0, 8.0])),
                              monkeypatch)
    _assert_same_results(batched, per_case)


def test_cambered_and_flapped_vlm_sweep(monkeypatch):
    """A VLM sweep on a cambered wing with a flap (leg chains and leg nodes) keeps its bits."""
    wing = vt.LiftingSurface(name="w", semi_span=4.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.0, shape="6409"), vt.WingSection(y_frac=1.0, chord=1.0, shape="4412")],
        controls=[vt.ControlSurface("flap", 0.25, 0.75, 0.7, np.radians(10.0))])
    st = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=5)
    batched, per_case = _both(lambda: vt.analyze_sweep(wing, np.linspace(-2.0, 10.0, 7), settings=st), monkeypatch)
    _assert_same_results(batched, per_case)


def _ground_sweep_arrays(res):
    names = ("CL", "CDi", "CD", "CY", "Cl", "Cm", "Cn", "L_over_D", "e", "h_min")
    return {n: np.asarray(getattr(res, n)) for n in names}


@pytest.mark.parametrize("solver_name", ["vlm", "linear"])
def test_ground_sweep_slice(solver_name, monkeypatch):
    """A slice of the ground-effect sweep (2 heights, 3 angles) keeps its bits."""
    sweep = vt.GroundEffectSweep(_rect_wing(), solver=solver_name, n_panels=20)
    heights = np.array([0.4, 1.0]) * 1.25

    def run():
        return sweep.run_sweep(heights, np.array([0.0, 4.0, 8.0]), compute_strike_limit=False)

    batched, per_case = _both(run, monkeypatch)
    a, b = _ground_sweep_arrays(batched), _ground_sweep_arrays(per_case)
    for name in a:
        assert np.array_equal(a[name], b[name], equal_nan=True), name


def test_ground_batch_on_one_lattice(monkeypatch):
    """A linear lifting-line batch in ground effect (image sources, no batched near field) keeps its bits."""
    st = vt.SolverSettings(solver_type="linear", n_panels=40)
    conds = [vt.FlightCondition(V_inf=50.0, alpha=np.radians(a), h=2.0) for a in (0.0, 3.0, 6.0)]
    batched, per_case = _both(lambda: _batch_on_lattice("linear", conds, st), monkeypatch)
    _assert_same_results(batched, per_case)


@pytest.mark.gpu
@pytest.mark.parametrize("solver_name", ["linear", "vlm"])
def test_gpu_sweep_is_unchanged(solver_name, monkeypatch):
    """With the GPU device, the sweeps give the same bits with and without the batched CPU kernels."""
    from ventorum import gpu

    if not gpu.available():
        pytest.skip("no GPU")
    st = vt.SolverSettings(solver_type=solver_name, n_panels=40, n_chord=4 if solver_name == "vlm" else None)
    old = gpu.get_device()
    try:
        gpu.set_device("gpu")
        monkeypatch.setattr(V, "_BATCH_KERNELS_ENABLED", True, raising=False)
        batched = vt.analyze_sweep(_rect_wing(), ALPHAS_33, settings=st)
        monkeypatch.setattr(V, "_BATCH_KERNELS_ENABLED", False, raising=False)
        per_case = vt.analyze_sweep(_rect_wing(), ALPHAS_33, settings=st)
    finally:
        gpu.set_device(old)
    _assert_same_results(batched, per_case)


# --- kernels: batched against one call per case ------------------------------------


def _lattice(kind):
    """Return a VLM lattice: "plain" (wing and tail), "chains" (cambered wing with a flap: nodes and chains)."""
    if kind == "plain":
        ac = _wing_tail()
        st = vt.SolverSettings(n_panels=6, n_chord=3)
    else:
        wing = vt.LiftingSurface(name="w", semi_span=4.0, sections=[
            vt.WingSection(y_frac=0.0, chord=1.0, shape="6409"), vt.WingSection(y_frac=1.0, chord=1.0, shape="4412")],
            controls=[vt.ControlSurface("flap", 0.25, 0.75, 0.7, np.radians(10.0))])
        ac = vt.Aircraft(surfaces=[wing])
        st = vt.SolverSettings(n_panels=6, n_chord=5)
    lat = build_lattice(ac, st, collocation="vlm", n_chord=st.n_chord)
    if kind == "chains":
        assert lat.leg_next is not None and lat.a_kink is not None
    return lat


def _cases(lat, K=4):
    n = lat.n_panels
    alphas = np.radians(np.linspace(-3.0, 9.0, K))
    betas = np.radians(np.linspace(0.0, 5.0, K))
    wds = np.stack([np.cos(alphas) * np.cos(betas), -np.sin(betas), np.sin(alphas) * np.cos(betas)], axis=1)
    rng = np.random.default_rng(7)
    gammas = rng.uniform(-1.0, 2.0, size=(K, n))
    return wds, gammas


@pytest.mark.parametrize("backend", COMPILED)
@pytest.mark.parametrize("kind", ["plain", "chains"])
@pytest.mark.parametrize("parts", [0, 1, 2])
@pytest.mark.parametrize("with_targets", [False, True])
def test_batched_induced_kernel_equals_single_case_kernel(backend, kind, parts, with_targets):
    """Each case of the batched induced-velocity kernel has the bits of the single-case kernel of the backend."""
    from ventorum.aero import vortex_numba as nb

    lat = _lattice(kind)
    n = lat.n_panels
    wds, gammas = _cases(lat)
    umap = UnknownMap(np.arange(n), np.arange(n), False)
    tg = panel_targets(lat, np.arange(n)) if with_targets else None
    P = np.ascontiguousarray(lat.force_points)
    m = P.shape[0]
    hs = build_sources(lat, wds[0], umap)
    a, b, a_te, b_te, _, rc2, grp, sign = nb.pack_sources(hs)
    tgg, tgr, use_tg = nb.pack_targets(m, hs, tg)
    kin = nb.pack_kinks(hs)
    g_src = np.ascontiguousarray(gammas[:, hs.column] * hs.sign)
    d = np.ascontiguousarray(np.broadcast_to(wds[:, None, :], (len(wds), n, 3)))
    out = nb.induced_velocity_batch_kernel(P, a, b, a_te, b_te, d, rc2, grp, g_src, tgg, tgr, use_tg, parts, *kin)
    assert out.shape == (len(wds), m, 3)
    for k in range(len(wds)):
        dk = np.ascontiguousarray(np.broadcast_to(wds[k], (n, 3)))
        one = V._kernel_call("induced_velocity_kernel", backend,
                             (P, a, b, a_te, b_te, dk, rc2, grp, np.ascontiguousarray(g_src[k]), tgg, tgr, use_tg),
                             parts, kin)
        assert np.array_equal(out[k], one), k


@pytest.mark.parametrize("straight", [False, True])
def test_batched_induced_kernel_straight_horseshoes(straight):
    """The short path of straight horseshoes (no chordwise legs) keeps the bits of the single-case kernel."""
    from ventorum.aero import vortex_numba as nb

    rng = np.random.default_rng(3)
    n, m, K = 12, 9, 3
    a = rng.normal(size=(n, 3))
    b = a + np.array([0.0, 0.5, 0.0])
    a_te = a.copy() if straight else a + np.array([0.4, 0.0, 0.0])
    b_te = b.copy() if straight else b + np.array([0.4, 0.0, 0.0])
    rc2 = np.full(n, 1e-4)
    grp = np.zeros(n, dtype=np.int64)
    P = rng.normal(size=(m, 3))
    wds = np.array([[1.0, 0.0, 0.0], [0.99, 0.0, 0.1], [0.98, 0.05, 0.1]])
    wds /= np.linalg.norm(wds, axis=1, keepdims=True)
    g = rng.normal(size=(K, n))
    d = np.ascontiguousarray(np.broadcast_to(wds[:, None, :], (K, n, 3)))
    tgg, tgr = np.zeros(m, dtype=np.int64), np.zeros(m)
    out = nb.induced_velocity_batch_kernel(P, a, b, a_te, b_te, d, rc2, grp, g, tgg, tgr, False, 0)
    for k in range(K):
        one = nb.induced_velocity_kernel(P, a, b, a_te, b_te, np.ascontiguousarray(d[k]), rc2, grp,
                                         np.ascontiguousarray(g[k]), tgg, tgr, False, 0)
        assert np.array_equal(out[k], one)


@pytest.mark.parametrize("kind", ["plain", "chains"])
def test_batched_induced_velocity_equals_numpy_reference(kind):
    """The batched induced velocity of the loads equals the numpy reference of each case to round-off."""
    lat = _lattice(kind)
    n = lat.n_panels
    wds, gammas = _cases(lat)
    umap = UnknownMap(np.arange(n), np.arange(n), False)
    tg = panel_targets(lat, np.arange(n))
    P = lat.force_points
    V.set_kernel_backend("numba")
    out = V.induced_velocity_batch(P, build_sources(lat, wds[0], umap), gammas, wds, tg)
    assert out is not None and out.shape == (len(wds), P.shape[0], 3)
    V.set_kernel_backend("numpy")
    for k in range(len(wds)):
        ref = V.induced_velocity(P, build_sources(lat, wds[k], umap), gammas[k], tg)
        assert np.max(np.abs(out[k] - ref)) <= 1e-12 * np.max(np.abs(ref))


@pytest.mark.parametrize("backend", COMPILED)
@pytest.mark.parametrize("kind", ["plain", "chains"])
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("repeat", [False, True])
def test_induced_velocity_batch_equals_induced_velocity(backend, kind, cached, repeat):
    """:func:`induced_velocity_batch` gives each case the bits of :func:`induced_velocity` (cache, repeats)."""
    lat = _lattice(kind)
    n = lat.n_panels
    wds, gammas = _cases(lat)
    umap = UnknownMap(np.arange(n), np.arange(n), False)
    P = np.vstack([lat.force_points, lat.force_points[: n // 2]])
    pts = np.concatenate([np.arange(n), np.arange(n // 2)])
    tg = panel_targets(lat, pts)
    rep = None
    if repeat:
        keep = np.arange(n)
        rep = (keep, np.concatenate([keep, np.arange(n // 2)]))
    V.set_kernel_backend("numba")   # a forced Cython backend keeps one call per case
    cache_b = V.KernelCache() if cached else None
    cache_s = V.KernelCache() if cached else None
    key = ("loads", True, False) if cached else None
    out = V.induced_velocity_batch(P, build_sources(lat, wds[0], umap), gammas, wds, tg, cache=cache_b,
                                   cache_key=key, repeat=rep)
    assert out is not None
    V.set_kernel_backend(backend)
    for k in range(len(wds)):
        one = V.induced_velocity(P, build_sources(lat, wds[k], umap), gammas[k], tg, cache=cache_s, cache_key=key,
                                 repeat=rep)
        assert np.array_equal(out[k], one), k


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_batch_functions_leave_other_backends_to_the_single_case_path(backend):
    """The numpy reference and the torch backend keep one kernel call per case (the batch functions return None)."""
    if backend == "torch" and importlib.util.find_spec("torch") is None:
        pytest.skip("no torch")
    lat = _lattice("plain")
    n = lat.n_panels
    wds, gammas = _cases(lat)
    umap = UnknownMap(np.arange(n), np.arange(n), False)
    V.set_kernel_backend(backend)
    src = build_sources(lat, wds[0], umap)
    tg = panel_targets(lat, np.arange(n))
    assert V.induced_velocity_batch(lat.force_points, src, gammas, wds, tg) is None
    assert V._induced_uniform_batch(lat.force_points, src, wds, gammas, tg) is None
    prep = V.trefftz_prepare(4, 6, 0.01)
    q = np.zeros((2, 4, 3))
    assert V.trefftz_normalwash_batch(q, q, np.zeros((2, 6, 3)), np.ones((2, 6)), np.tile([1.0, 0.0, 0.0], (2, 1)),
                                      prep) is None


# --- Trefftz plane -------------------------------------------------------------------


def _trefftz_inputs(K=3, m=7, n=10, use_tg=True):
    rng = np.random.default_rng(11)
    d = np.array([[1.0, 0.0, 0.05], [0.98, 0.1, 0.1], [1.0, -0.02, 0.0]])[:K]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    q = rng.normal(size=(K, m, 3))
    qn = rng.normal(size=(K, m, 3))
    qn /= np.linalg.norm(qn, axis=2, keepdims=True)
    p = rng.normal(size=(K, n, 3))
    g = rng.normal(size=(K, n))
    group = np.repeat([0, 1], n // 2)
    tgt = V.Targets(group=np.repeat([0, 1], [m - 3, 3]), rc=np.full(m, 0.05)) if use_tg else None
    prep = V.trefftz_prepare(m, n, np.linspace(0.01, 0.03, n), group=group if use_tg else None, targets=tgt)
    return q, qn, p, g, d, prep


@pytest.mark.parametrize("backend", COMPILED)
@pytest.mark.parametrize("use_tg", [False, True])
def test_batched_trefftz_kernel_equals_single_case_kernel(backend, use_tg):
    """Each case of the batched Trefftz-plane kernel has the bits of the single-case kernel of the backend."""
    q, qn, p, g, d, prep = _trefftz_inputs(use_tg=use_tg)
    V.set_kernel_backend("numba")   # a forced Cython backend keeps one call per case
    out = V.trefftz_normalwash_batch(q, qn, p, g, d, prep)
    assert out is not None and out.shape == g.shape[:1] + q.shape[1:2]
    V.set_kernel_backend(backend)
    for k in range(q.shape[0]):
        assert np.array_equal(out[k], V.trefftz_normalwash_prepared(q[k], qn[k], p[k], g[k], d[k], prep)), k


def test_batched_trefftz_kernel_equals_numpy_reference():
    """The batched Trefftz-plane kernel equals the numpy reference of each case to round-off."""
    q, qn, p, g, d, prep = _trefftz_inputs()
    V.set_kernel_backend("numba")
    out = V.trefftz_normalwash_batch(q, qn, p, g, d, prep)
    V.set_kernel_backend("numpy")
    for k in range(q.shape[0]):
        ref = V.trefftz_normalwash_prepared(q[k], qn[k], p[k], g[k], d[k], prep)
        assert np.max(np.abs(out[k] - ref)) <= 1e-12 * np.max(np.abs(ref))


@pytest.mark.parametrize("backend", COMPILED + ["numpy"])
def test_trefftz_batch_with_mixed_cases_equals_single_cases(backend):
    """Symmetric, asymmetric and ground cases in one Trefftz batch: each case has the bits of its single call."""
    from ventorum.aero.system import ground_plane_from_condition, wake_direction

    V.set_kernel_backend(backend)
    ac = vt.Aircraft(surfaces=[_rect_wing()])
    ac.compute_reference_values()
    rp = ac.moment_reference()
    solver = make_solver("linear")
    st = vt.SolverSettings(solver_type="linear", n_panels=10)
    conds = [vt.FlightCondition(V_inf=30.0, alpha=np.radians(a), beta=np.radians(b), h=h)
             for a, b, h in ((2.0, 0.0, None), (5.0, 3.0, None), (4.0, 0.0, 2.0), (6.0, 0.0, None),
                             (3.0, 0.0, 2.5), (1.0, -2.0, None))]
    lat = solver.build(ac, st, conds[0], None, rp)
    grounds = [ground_plane_from_condition(lat, c, rp) if c.h is not None else None for c in conds]
    wds = np.array([wake_direction(c, g) for c, g in zip(conds, grounds)])
    rng = np.random.default_rng(5)
    half = rng.uniform(0.5, 1.5, size=(len(conds), lat.n_strips))
    sg = half.copy()
    left = np.flatnonzero(~lat.strip_is_right)
    sg[:, left] = half[:, lat.strip_mirror[left]]     # symmetric circulation
    sg[1] = half[1]                                  # one asymmetric circulation
    rho = np.linspace(1.0, 1.2, len(conds))
    D, w, s = loads_mod.trefftz_induced_drag_batch(lat, sg, wds, rho, grounds)
    for k in range(len(conds)):
        d1, w1, s1 = loads_mod.trefftz_induced_drag(lat, sg[k], wds[k], rho[k], grounds[k])
        assert D[k] == d1 and np.array_equal(w[k], w1) and np.array_equal(s[k], s1), k


# --- call counts ---------------------------------------------------------------------


def _count_calls(monkeypatch, module, name):
    calls = []
    fn = getattr(module, name)

    def counted(*args, **kwargs):
        calls.append(1)
        return fn(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    return calls


@pytest.mark.parametrize("backend", ["numba", "auto"])
def test_linear_sweep_uses_one_batched_call(backend, monkeypatch):
    """A linear lifting-line sweep evaluates the force velocity and the Trefftz plane in one call each."""
    from ventorum import gpu
    from ventorum.aero import vortex_numba as nb

    gpu.set_device("cpu")
    V.set_kernel_backend(backend)
    induced = _count_calls(monkeypatch, nb, "induced_velocity_batch_kernel")
    trefftz = _count_calls(monkeypatch, nb, "trefftz_normalwash_batch_kernel")
    st = vt.SolverSettings(solver_type="linear", n_panels=20)
    vt.analyze_sweep(_rect_wing(), np.linspace(-4.0, 12.0, 9), settings=st)
    assert len(induced) == 1
    assert len(trefftz) == 1


@pytest.mark.parametrize("backend", ["numba", "auto"])
def test_vlm_sweep_uses_one_batched_wake_call(backend, monkeypatch):
    """A VLM sweep in one batch evaluates the wake part of its loads in one call."""
    from ventorum import gpu
    from ventorum.aero import vortex_numba as nb

    gpu.set_device("cpu")
    V.set_kernel_backend(backend)
    induced = _count_calls(monkeypatch, nb, "induced_velocity_batch_kernel")
    trefftz = _count_calls(monkeypatch, nb, "trefftz_normalwash_batch_kernel")
    st = vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=4)
    vt.analyze_sweep(_rect_wing(), np.linspace(-4.0, 12.0, 9), settings=st, n_jobs=1)
    assert len(induced) == 1
    assert len(trefftz) == 1


@pytest.mark.skipif(not HAVE_CYTHON, reason="no compiled Cython kernels")
def test_forced_cython_backend_keeps_one_call_per_case(monkeypatch):
    """A forced Cython backend applies to all kernels: a sweep makes no batched Numba call."""
    from ventorum import gpu
    from ventorum.aero import vortex_numba as nb

    gpu.set_device("cpu")
    V.set_kernel_backend("cython")
    induced = _count_calls(monkeypatch, nb, "induced_velocity_batch_kernel")
    trefftz = _count_calls(monkeypatch, nb, "trefftz_normalwash_batch_kernel")
    st = vt.SolverSettings(solver_type="linear", n_panels=20)
    vt.analyze_sweep(_rect_wing(), np.linspace(-4.0, 12.0, 9), settings=st)
    assert not induced and not trefftz


def test_single_case_paths_do_not_use_the_batched_kernels(monkeypatch):
    """A single solve keeps the kernel of one case (the backend of the machine profile)."""
    from ventorum import gpu
    from ventorum.aero import vortex_numba as nb

    gpu.set_device("cpu")
    induced = _count_calls(monkeypatch, nb, "induced_velocity_batch_kernel")
    trefftz = _count_calls(monkeypatch, nb, "trefftz_normalwash_batch_kernel")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vt.analyze(_rect_wing(), alpha_deg=4.0, settings=vt.SolverSettings(solver_type="linear", n_panels=20))
        vt.analyze(_rect_wing(), alpha_deg=4.0, settings=vt.SolverSettings(solver_type="vlm", n_panels=10))
    assert not induced and not trefftz
