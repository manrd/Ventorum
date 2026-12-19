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
``vortex._BATCH_KERNELS_ENABLED``). The batched kernels are Numba kernels.
The results must be equal to the bit when the kernel call of one case uses
the same compiled backend (Numba): the tests with a forced Numba backend
check this on every platform. With the automatic backend, the call of one
case uses the Cython extension, where it exists. A C compiler of another
platform (for example GCC with fused multiply-add) can round the Cython
kernel differently by one unit in the last place, so the two backends are
compared to ``KERNEL_RTOL`` (kernel outputs) or ``SOLVE_RTOL`` (solved
results). The kernel tests compare the batched kernels with the kernels of
one case (Numba: to the bit; Cython: to ``KERNEL_RTOL``) and with the numpy
reference (to round-off).
The loads and Trefftz-plane tests compare mixed batches (free air and
ground effect, symmetric and asymmetric cases, a Mach number, rates) with
each case alone and with the steps of the per-case evaluation.

The batched kernels run only with an active machine profile. The tests run
with an empty profile of this machine (no tuned entries, so the kernel
backends are the defaults of the platform); one test checks the path
without a profile.
"""

from __future__ import annotations

import dataclasses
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

#: Relative tolerance of a kernel output between the batched Numba kernel and the
#: Cython kernel of one case [-], in units of the largest value of the output.
#: The two backends have the same operations in the same order. A compiler that
#: fuses multiply and add changes each product by at most 1 unit in the last place
#: (1.1e-16 relative). On the Linux runners of the CI, CDi differs by 1 unit in the
#: last place. Test: random relative changes of +-2.2e-16 on every output of the
#: Cython kernels give at most 2.9e-16 between the kernels (3.4e2 times below the limit).
KERNEL_RTOL = 1e-13

#: Relative tolerance of a solved result between the batched Numba path and the
#: per-case Cython path [-], in units of the largest value of the result (and of the
#: totals, for a value that is zero by symmetry). The solve could amplify the round-off
#: of the kernels by the condition number of the system. The same random changes of
#: +-2.2e-16 on the kernel outputs give at most 8.2e-16 in the totals, the circulation
#: and the spanwise loads of all sweep tests (1.2e2 times below the limit).
SOLVE_RTOL = 1e-13


def _per_case_is_cython() -> bool:
    """Return True when the kernel call of one case uses Cython, not Numba, with the present backend setting."""
    return any(V.kernel_backend_for(kernel) == "cython" for kernel in ("induced", "trefftz"))


def _pair_rtol(rtol: float) -> float:
    """Return 0 (bit equality) when the batched and per-case paths use Numba, else *rtol*."""
    return rtol if _per_case_is_cython() else 0.0


def _close(got, want, rtol: float, what: str = "", scale: float = 0.0) -> None:
    """Assert that *got* equals *want* to the bit (``rtol`` 0) or to *rtol* of the largest value.

    The NaN positions must be the same. The limit is ``rtol`` times the larger of
    *scale* and the largest value of *want*. The caller gives the *scale* of the
    whole result, so a value that is zero by symmetry (the side force of a
    symmetric case is about 1e-19 beside a lift of 1e-1) may carry round-off noise.
    """
    got, want = np.asarray(got), np.asarray(want)
    if rtol == 0.0:
        assert np.array_equal(got, want, equal_nan=got.dtype.kind in "fc"), what
        return
    assert got.shape == want.shape, what
    assert np.array_equal(np.isnan(got), np.isnan(want)), what
    keep = ~np.isnan(want)
    top = max(scale, float(np.max(np.abs(want[keep]), initial=0.0)))
    assert np.max(np.abs(got[keep] - want[keep]), initial=0.0) <= rtol * top, what


@pytest.fixture(autouse=True)
def _restore_kernel_backend():
    old = V._kernel_backend
    yield
    V._kernel_backend = old


_FINGERPRINT: list[str] = []


def _activate_profile(folder, monkeypatch, active=True):
    """Point the profile folder to *folder*; with *active*, write an empty profile of this machine there."""
    from ventorum.hardware import detector, profile

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(folder))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    profile.reset_profile_cache()
    if active:
        if not _FINGERPRINT:
            _FINGERPRINT.append(detector.get_machine_fingerprint())
        profile.save_profile({"schema": profile.SCHEMA_VERSION, "fingerprint": _FINGERPRINT[0], "settings": {}})
    assert (profile.active_profile() is not None) == active


@pytest.fixture(autouse=True)
def _machine_profile(tmp_path, monkeypatch):
    """Activate an empty machine profile of this machine: the batched kernels need an active profile."""
    from ventorum.hardware import profile

    _activate_profile(tmp_path / "profile", monkeypatch)
    yield
    profile.reset_profile_cache()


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


def _same(a, b, rtol: float = 0.0, scale: float = 0.0) -> bool:
    """Return True when *a* and *b* are equal to the bit (``rtol`` 0) or within ``rtol * max(scale, |b|)``."""
    if a is None or b is None:
        return a is None and b is None
    a, b = np.asarray(a), np.asarray(b)
    if rtol == 0.0:
        return bool(np.array_equal(a, b, equal_nan=True))
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    keep = ~np.isnan(b)
    limit = rtol * max(scale, float(np.max(np.abs(b[keep]), initial=0.0)))
    return bool(np.max(np.abs(a[keep] - b[keep]), initial=0.0) <= limit)


def _assert_same_results(batched, single, rtol: float | None = None):
    """Assert that two lists of SolverResult are equal (totals, trust, spanwise loads, circulation).

    The values are equal to the bit when both paths use Numba, and within
    ``SOLVE_RTOL`` of the largest value of the result when the path of one
    case uses Cython (see the module text). The trust score and the
    convergence flag are always exact.
    """
    rtol = _pair_rtol(SOLVE_RTOL) if rtol is None else rtol
    assert len(batched) == len(single)
    for r, s in zip(batched, single):
        scale = max(abs(float(getattr(s.totals, n))) for n in TOTALS if getattr(s.totals, n) is not None)
        for name in TOTALS:
            assert _same(getattr(r.totals, name), getattr(s.totals, name), rtol, scale), name
        assert r.totals.trust.score == s.totals.trust.score
        assert r.converged == s.converged
        _close(r.details["gamma"], s.details["gamma"], rtol, "gamma", scale)
        for sw_r, sw_s in zip(r.spanwise, s.spanwise, strict=True):
            for name in SPANWISE:
                assert _same(getattr(sw_r, name), getattr(sw_s, name), rtol, scale), name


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
    rtol = _pair_rtol(SOLVE_RTOL)
    scale = max(float(np.max(np.abs(v[np.isfinite(v)]), initial=0.0)) for v in b.values())
    for name in a:
        _close(a[name], b[name], rtol, name, scale)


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
    """Each case of the batched induced-velocity kernel equals the single-case kernel of the backend.

    The bits are equal for Numba. For Cython the values agree to ``KERNEL_RTOL``.
    """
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
        _close(out[k], one, 0.0 if backend == "numba" else KERNEL_RTOL, f"case {k}")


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
    out = V._induced_velocity_batch(P, build_sources(lat, wds[0], umap), gammas, wds, tg)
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
    """:func:`_induced_velocity_batch` gives each case the values of :func:`induced_velocity` (cache, repeats).

    The bits are equal for Numba. For Cython the values agree to ``KERNEL_RTOL``.
    """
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
    out = V._induced_velocity_batch(P, build_sources(lat, wds[0], umap), gammas, wds, tg, cache=cache_b,
                                   cache_key=key, repeat=rep)
    assert out is not None
    V.set_kernel_backend(backend)
    for k in range(len(wds)):
        one = V.induced_velocity(P, build_sources(lat, wds[k], umap), gammas[k], tg, cache=cache_s, cache_key=key,
                                 repeat=rep)
        _close(out[k], one, 0.0 if backend == "numba" else KERNEL_RTOL, f"case {k}")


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
    assert V._induced_velocity_batch(lat.force_points, src, gammas, wds, tg) is None
    assert V._induced_uniform_batch(lat.force_points, src, wds, gammas, tg) is None
    prep = V.trefftz_prepare(4, 6, 0.01)
    q = np.zeros((2, 4, 3))
    assert V._trefftz_normalwash_batch(q, q, np.zeros((2, 6, 3)), np.ones((2, 6)), np.tile([1.0, 0.0, 0.0], (2, 1)),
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
    """Each case of the batched Trefftz-plane kernel equals the single-case kernel of the backend.

    The bits are equal for Numba. For Cython the values agree to ``KERNEL_RTOL``.
    """
    q, qn, p, g, d, prep = _trefftz_inputs(use_tg=use_tg)
    V.set_kernel_backend("numba")   # a forced Cython backend keeps one call per case
    out = V._trefftz_normalwash_batch(q, qn, p, g, d, prep)
    assert out is not None and out.shape == g.shape[:1] + q.shape[1:2]
    V.set_kernel_backend(backend)
    for k in range(q.shape[0]):
        one = V.trefftz_normalwash_prepared(q[k], qn[k], p[k], g[k], d[k], prep)
        _close(out[k], one, 0.0 if backend == "numba" else KERNEL_RTOL, f"case {k}")


def test_batched_trefftz_kernel_equals_numpy_reference():
    """The batched Trefftz-plane kernel equals the numpy reference of each case to round-off."""
    q, qn, p, g, d, prep = _trefftz_inputs()
    V.set_kernel_backend("numba")
    out = V._trefftz_normalwash_batch(q, qn, p, g, d, prep)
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


def test_no_profile_keeps_one_call_per_case(tmp_path, monkeypatch):
    """Without a machine profile a sweep makes no batched call (auto and forced Numba) and names no batch."""
    from ventorum import gpu
    from ventorum.aero import vortex_numba as nb

    _activate_profile(tmp_path / "empty", monkeypatch, active=False)
    gpu.set_device("cpu")
    induced = _count_calls(monkeypatch, nb, "induced_velocity_batch_kernel")
    trefftz = _count_calls(monkeypatch, nb, "trefftz_normalwash_batch_kernel")
    for backend in ("auto", "numba"):
        V.set_kernel_backend(backend)
        for st, n_jobs in ((vt.SolverSettings(solver_type="linear", n_panels=20), "auto"),
                           (vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=4), 1)):
            res = vt.analyze_sweep(_rect_wing(), np.linspace(-4.0, 12.0, 5), settings=st, n_jobs=n_jobs)
            assert V.BATCH_BACKEND not in res[0].details["dispatch"]["backends"].values()
    assert not induced and not trefftz


@pytest.mark.parametrize("backend", ["auto", "cython"])
def test_dispatch_record_names_the_batched_kernels(backend, monkeypatch):
    """A sweep that ran the batched kernels records "numba-batch"; per-case kernels keep their backend."""
    from ventorum import gpu

    if backend == "cython" and not HAVE_CYTHON:
        pytest.skip("no compiled Cython kernels")
    gpu.set_device("cpu")
    V.set_kernel_backend(backend)
    for st, n_jobs in ((vt.SolverSettings(solver_type="linear", n_panels=20), "auto"),
                       (vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=4), 1)):
        monkeypatch.setattr(V, "_BATCH_KERNELS_ENABLED", True)
        batched = vt.analyze_sweep(_rect_wing(), np.linspace(-4.0, 12.0, 5), settings=st, n_jobs=n_jobs)
        monkeypatch.setattr(V, "_BATCH_KERNELS_ENABLED", False)
        per_case = vt.analyze_sweep(_rect_wing(), np.linspace(-4.0, 12.0, 5), settings=st, n_jobs=n_jobs)
        rec_b = batched[0].details["dispatch"]["backends"]
        rec_s = per_case[0].details["dispatch"]["backends"]
        assert V.BATCH_BACKEND not in rec_s.values()
        for kernel in ("induced", "trefftz"):
            expected = V.BATCH_BACKEND if backend == "auto" else rec_s[kernel]
            assert rec_b[kernel] == expected, (st.solver_type, kernel)
        assert all(rec_b[k] == rec_s[k] for k in ("tensor", "influence"))
    with V._batch_kernel_record() as outer:
        with V._batch_kernel_record() as inner:
            V._note_batch_kernel("trefftz")
        assert inner == {"trefftz"}
    assert outer == {"trefftz"}


# --- mixed batches of the loads: each case against the same case alone ---------------


#: Sweep tests above, with the arguments of one parametrization each. The next test runs
#: them with the Numba backend forced, so both paths use the same compiled kernels. The list
#: is short because the per-case path then compiles the Numba kernels of the assembly and
#: of the solve, which takes minutes on a machine without a Numba cache.
_SWEEP_TESTS = [
    (test_linear_lifting_line_sweep, ("rect",)),
    (test_vlm_sweep_n40, (40, "auto", "freestream")),
    (test_sideslip_batch, ("vlm",)),
    (test_mixed_symmetry_batch, ()),
]


@pytest.mark.slow
@pytest.mark.parametrize("case", range(len(_SWEEP_TESTS)),
                         ids=[f"{t.__name__}-{'-'.join(map(str, a))}" for t, a in _SWEEP_TESTS])
def test_sweep_paths_with_the_numba_backend_keep_their_bits(case, monkeypatch):
    """With the Numba backend forced, the batched and the per-case paths of a sweep are equal to the bit.

    Both paths then use the compiled kernels of Numba, so the bit equality
    holds on every platform. The tests above compare the automatic backend,
    where the path of one case uses the Cython extension and the platform can
    change the last bit (see the module text). The kernel tests and the loads
    tests with the Numba backend check the same equality on one kernel call.
    """
    test, args = _SWEEP_TESTS[case]
    V.set_kernel_backend("numba")
    assert not _per_case_is_cython()
    test(*args, monkeypatch)


# The far-field lateral diagnostics of loads.trefftz_lateral_batch use matrix
# products over all cases of the call, so their rounding depends on the
# number of cases (with and without the batched kernels; for example
# Cn_trefftz of a sideslip case differs by 1.3e-15 relative between a batch
# of 11 cases and the case alone). The test compares them to round-off.
_ROUND_OFF_FIELDS = ("CY_farfield", "Cn_trefftz")


def _bits_equal(a, b, path="result", rtol=0.0, scale=0.0):
    """Assert that two load results are equal (dataclasses, lists, dicts, arrays, floats).

    The values are equal to the bit for ``rtol`` 0, and equal to ``rtol`` of the
    larger of *scale* and the largest value of the array for another ``rtol`` (a
    result that was computed with another compiled backend; *scale* is the size
    of the totals of the case, so a value that is zero by symmetry may carry noise). The fields of ``_ROUND_OFF_FIELDS``
    must agree to a relative 1e-12 in both cases.
    """
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        assert type(a) is type(b), path
        for f in dataclasses.fields(a):
            x, y = getattr(a, f.name), getattr(b, f.name)
            if f.name in _ROUND_OFF_FIELDS and x is not None and y is not None:
                assert abs(x - y) <= 1e-12 * max(abs(x), abs(y)), f"{path}.{f.name}"
                continue
            _bits_equal(x, y, f"{path}.{f.name}", rtol, scale)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            _bits_equal(a[key], b[key], f"{path}[{key!r}]", rtol, scale)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _bits_equal(x, y, f"{path}[{i}]", rtol, scale)
    elif isinstance(a, (np.ndarray, float, np.floating)):
        x, y = np.asarray(a), np.asarray(b)
        if rtol == 0.0 or x.dtype.kind not in "fc":
            nan = x.dtype.kind in "fc"
            assert x.shape == y.shape and np.array_equal(x, y, equal_nan=nan), path
        else:
            _close(x, y, rtol, path, scale)
    else:
        assert a == b, path


def _close_equal(a, b, path="result", scale=None):
    """Like :func:`_bits_equal`, but numbers and arrays agree to a round-off tolerance.

    The tolerance is 1e-12 relative to the largest magnitude of the array (or
    of the number), or of *scale* when it is given (the scale of the result
    that holds the value: a coefficient that is zero by symmetry carries
    round-off of the size of the other coefficients). The fields that are
    not numbers must be equal exactly.
    """
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        assert type(a) is type(b), path
        for f in dataclasses.fields(a):
            x, y = getattr(a, f.name), getattr(b, f.name)
            local = _totals_scale(y) if f.name == "totals" and y is not None else scale
            _close_equal(x, y, f"{path}.{f.name}", scale=local)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            _close_equal(a[key], b[key], f"{path}[{key!r}]", scale=scale)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _close_equal(x, y, f"{path}[{i}]", scale=scale)
    elif isinstance(a, (np.ndarray, float, np.floating)):
        x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        assert x.shape == y.shape, path
        assert np.array_equal(np.isnan(x), np.isnan(y)), path
        ok = ~np.isnan(y)
        ref = max(float(np.max(np.abs(y[ok]), initial=0.0)), np.finfo(float).tiny, 0.0 if scale is None else scale)
        diff = float(np.max(np.abs(x[ok] - y[ok]), initial=0.0))
        assert diff <= 1e-12 * ref, f"{path}: largest difference {diff:.3e} > 1e-12 * {ref:.3e}"
    else:
        assert a == b, path


def _totals_scale(totals) -> float:
    """Return the largest magnitude of the float coefficients of an integrated result."""
    values = [abs(float(getattr(totals, f.name))) for f in dataclasses.fields(totals)
              if isinstance(getattr(totals, f.name), (float, np.floating))]
    return max(values + [np.finfo(float).tiny])


def _mixed_batch(solver_name):
    """Return a lattice and 11 mixed cases on it: free air, ground effect, sideslip, rates and a Mach number.

    The circulation [m^2/s] of a symmetric case is symmetric, so its loads use the half evaluation.
    """
    from ventorum.aero.system import ground_plane_from_condition, wake_direction

    rad = np.radians
    conds = [
        vt.FlightCondition(V_inf=30.0, alpha=rad(2.0)),
        vt.FlightCondition(V_inf=30.0, alpha=rad(5.0), rho=1.1),
        vt.FlightCondition(V_inf=30.0, alpha=rad(4.0), beta=rad(3.0)),
        vt.FlightCondition(V_inf=30.0, alpha=rad(3.0), q=0.2),
        vt.FlightCondition(V_inf=30.0, alpha=rad(3.0), p=0.3, r=-0.1),
        vt.FlightCondition(V_inf=30.0, alpha=rad(4.0), h=1.0),
        vt.FlightCondition(V_inf=30.0, alpha=rad(6.0), h=2.0),
        vt.FlightCondition(V_inf=30.0, alpha=rad(4.0), beta=rad(2.0), h=1.5),
        vt.FlightCondition(V_inf=60.0, alpha=rad(3.0), mach=0.25),
        vt.FlightCondition(V_inf=60.0, alpha=rad(5.0), mach=0.25),
        vt.FlightCondition(V_inf=30.0, alpha=rad(7.0)),
    ]
    ac = vt.Aircraft(name="SingleWing", surfaces=[_rect_wing()])
    ac.compute_reference_values()
    rp = ac.moment_reference()
    st = vt.SolverSettings(solver_type=solver_name, n_panels=12, n_chord=4 if solver_name == "vlm" else None)
    lat = make_solver(solver_name).build(ac, st, conds[0], None, rp)
    grounds = [ground_plane_from_condition(lat, c, rp) for c in conds]
    wds = np.array([wake_direction(c, g) for c, g in zip(conds, grounds)])
    rng = np.random.default_rng(17)
    G = rng.uniform(0.5, 2.0, size=(len(conds), lat.n_panels))
    left = np.flatnonzero(~lat.strip_is_right[lat.panel_strip])
    for k, c in enumerate(conds):
        if c.beta == 0.0 and c.p == 0.0 and c.r == 0.0:
            G[k, left] = G[k, lat.panel_mirror[left]]
    return ac, rp, lat, conds, grounds, wds, G


@pytest.mark.parametrize("solver_name", ["vlm", "linear"])
@pytest.mark.parametrize("backend", ["auto", "numba"])
def test_loads_batch_equals_single_case_loads(solver_name, backend, monkeypatch):
    """compute_loads_batch on a mixed batch gives each case the bits of compute_loads of the case alone.

    A batch of one case evaluates its near field and its Trefftz plane on
    the per-case path, so a wrong grouping of the batch (for example a
    ground-effect case in the batched near field) changes the loads. The
    far-field lateral diagnostics agree to round-off (``_ROUND_OFF_FIELDS``),
    and to the bit with one kernel call per case in a batch of the same size.
    When the call of one case uses Cython (backend ``"auto"`` with the Cython
    extension), the bits are equal to ``KERNEL_RTOL`` of the largest value
    instead (see the module text); with the Numba backend they are equal to the bit.
    The ground-effect cases also agree with the case alone to round-off only:
    the batch keeps the real fixed part of their load velocity tensor in a
    kernel cache.
    """
    from ventorum import gpu

    gpu.set_device("cpu")
    V.set_kernel_backend(backend)
    ac, rp, lat, conds, grounds, wds, G = _mixed_batch(solver_name)
    induced = _count_calls(monkeypatch, V._nb, "induced_velocity_batch_kernel")
    trefftz = _count_calls(monkeypatch, V._nb, "trefftz_normalwash_batch_kernel")
    batch = loads_mod.compute_loads_batch(lat, G, conds, ac.S_ref, ac.b_ref, ac.c_ref, grounds=grounds,
                                          ref_point=rp, wake_dirs=wds)
    assert induced and trefftz   # the mixed batch uses the batched kernels
    monkeypatch.setattr(V, "_BATCH_KERNELS_ENABLED", False)
    per_case = loads_mod.compute_loads_batch(lat, G, conds, ac.S_ref, ac.b_ref, ac.c_ref, grounds=grounds,
                                             ref_point=rp, wake_dirs=wds)
    rtol = _pair_rtol(SOLVE_RTOL)
    for k in range(len(conds)):
        for name in _ROUND_OFF_FIELDS:   # the same number of cases: to the bit, or to rtol with Cython
            got, want = getattr(batch[k].totals, name), getattr(per_case[k].totals, name)
            assert got == want or (rtol > 0.0 and abs(got - want) <= rtol * max(abs(got), abs(want), 1e-3)), (k, name)
        totals = per_case[k].totals
        scale = max(abs(float(getattr(totals, n))) for n in TOTALS if getattr(totals, n) is not None)
        _bits_equal(batch[k], per_case[k], f"case {k}, one kernel call per case", rtol, scale)
    for k in range(len(conds)):
        one = loads_mod.compute_loads(lat, G[k], conds[k], ac.S_ref, ac.b_ref, ac.c_ref, ground=grounds[k],
                                      ref_point=rp, wake_dir=wds[k])
        if grounds[k] is None:
            _bits_equal(batch[k], one, f"case {k}", rtol, scale)
        else:
            # In ground effect the batch keeps the real fixed part of the load
            # velocity tensor in a kernel cache: round-off only.
            _close_equal(batch[k], one, f"case {k}")


def _trefftz_per_case(lat, strip_gammas, wake_dirs, rho, grounds):
    """Return the Trefftz-plane drag [N], normal wash [m/s] and strip lengths [m] with the per-case steps.

    These are the steps of the evaluation of one case before the batched
    kernels: a symmetric case evaluates the right half with the core data of
    the right half and mirrors it; any other case evaluates all strips.
    """
    K, n_s = strip_gammas.shape
    d, pl, pr, seg, seg_len, q = loads_mod._trefftz_trace(lat, wake_dirs)
    qn = loads_mod._cross(d[:, None, :], seg)
    qn /= np.maximum(np.linalg.norm(qn, axis=-1, keepdims=True), 1e-300)
    right = np.flatnonzero(lat.strip_is_right)
    left = np.flatnonzero(~lat.strip_is_right)
    mirror = lat.strip_mirror
    has_half = bool(lat.can_fold_symmetry() and right.size > 0 and left.size > 0)
    pos = np.full(n_s, -1, dtype=np.int64)
    pos[right] = np.arange(right.size)
    w_n = np.empty((K, n_s))
    halves = 0
    for k in range(K):
        sg = strip_gammas[k]
        p_vort = np.vstack([pr[k], pl[k]])
        g_vort = np.concatenate([sg, -sg])
        ground = grounds[k]
        if ground is not None:
            pts = ground.reflect_points(np.vstack([lat.te_right, lat.te_left]))
            p_img = pts - (pts @ d[k])[:, None] * d[k]
            p_vort = np.vstack([p_vort, p_img])
            g_vort = np.concatenate([g_vort, -g_vort])
        if has_half and loads_mod._trefftz_case_symmetric(sg, wake_dirs[k], ground, left, mirror):
            halves += 1
            prep = loads_mod._trefftz_core_data(lat, ground is not None, right_only=True)
            wn_r = V.trefftz_normalwash_prepared(q[k][right], qn[k][right], p_vort, g_vort, d[k], prep)
            w_n[k, right] = wn_r
            w_n[k, left] = wn_r[pos[mirror[left]]]
        else:
            prep = loads_mod._trefftz_core_data(lat, ground is not None)
            w_n[k] = V.trefftz_normalwash_prepared(q[k], qn[k], p_vort, g_vort, d[k], prep)
    D_i = -0.5 * rho * np.sum(strip_gammas * w_n * seg_len, axis=1)
    return D_i, w_n, seg_len, halves


@pytest.mark.parametrize("solver_name", ["vlm", "linear"])
def test_trefftz_batch_equals_per_case_steps(solver_name, monkeypatch):
    """The Trefftz plane of a mixed batch equals the per-case steps (half span for symmetric cases).

    The bits are equal when the per-case kernel is Numba, and the values agree to
    ``KERNEL_RTOL`` when it is Cython.
    """
    _, _, lat, conds, grounds, wds, G = _mixed_batch(solver_name)
    sg = G.reshape(len(conds), lat.n_strips, lat.n_chord).sum(axis=2)
    rho = np.array([c.rho for c in conds])
    trefftz = _count_calls(monkeypatch, V._nb, "trefftz_normalwash_batch_kernel")
    D, w, s = loads_mod.trefftz_induced_drag_batch(lat, sg, wds, rho, grounds)
    assert trefftz   # the batch ran
    D_ref, w_ref, s_ref, halves = _trefftz_per_case(lat, sg, wds, rho, grounds)
    assert halves >= 4   # symmetric cases in free air and in ground effect
    rtol = _pair_rtol(KERNEL_RTOL)    # Numba batch against the per-case steps: Cython where it exists
    _close(D, D_ref, rtol, "D")
    _close(w, w_ref, rtol, "w")
    assert np.array_equal(s, s_ref)
    for k in range(len(conds)):
        d1, w1, s1 = loads_mod.trefftz_induced_drag(lat, sg[k], wds[k], rho[k], grounds[k])
        _close(D[k], d1, rtol, f"D[{k}]")
        _close(w[k], w1, rtol, f"w[{k}]")
        assert np.array_equal(s[k], s1), k


def test_induced_batch_rejects_per_source_wake_directions():
    """The batched induced velocity refuses sources with more than one wake direction (ground images)."""
    from ventorum.aero.system import make_ground_plane

    lat = _lattice("plain")
    n = lat.n_panels
    wds, gammas = _cases(lat)
    umap = UnknownMap(np.arange(n), np.arange(n), False)
    ground = make_ground_plane(lat, 1.0, np.radians(4.0), 0.0, 0.0)
    src = build_sources(lat, wds[1], umap, ground)
    with pytest.raises(ValueError, match="one wake direction"):
        V._induced_velocity_batch(lat.force_points, src, gammas, wds, None)


def test_batched_kernels_compile_one_specialization():
    """Read-only, writable and non-contiguous inputs use the same compiled batched kernels."""
    from ventorum.aero import vortex_numba as nb

    rng = np.random.default_rng(23)
    n, m, K = 8, 6, 2
    a = rng.normal(size=(n, 3))
    b = a + np.array([0.0, 0.4, 0.0])
    d = np.ascontiguousarray(np.broadcast_to([1.0, 0.0, 0.05], (K, n, 3)))
    args = [rng.normal(size=(m, 3)), a, b, a + 0.3, b + 0.3, d, np.full(n, 1e-4), np.zeros(n, dtype=np.int64),
            rng.normal(size=(K, n)), np.zeros(m, dtype=np.int64), np.zeros(m)]
    first = nb.induced_velocity_batch_kernel(*args, False, 0)
    count = len(nb._induced_velocity_batch_kernel_k.signatures)
    frozen = []
    for x in args:
        y = x.copy()
        y.flags.writeable = False
        frozen.append(y)
    frozen[1] = np.asfortranarray(a)   # another layout
    for inputs in (frozen, args):
        assert np.array_equal(nb.induced_velocity_batch_kernel(*inputs, False, 0), first)
        assert len(nb._induced_velocity_batch_kernel_k.signatures) == count
    q, qn, p, g, dt, prep = _trefftz_inputs()
    first = nb.trefftz_normalwash_batch_kernel(q, qn, p, g, dt, *prep)
    count = len(nb._trefftz_normalwash_batch_kernel_k.signatures)
    q.flags.writeable = False
    assert np.array_equal(nb.trefftz_normalwash_batch_kernel(q, qn, np.asfortranarray(p), g, dt, *prep), first)
    assert len(nb._trefftz_normalwash_batch_kernel_k.signatures) == count
