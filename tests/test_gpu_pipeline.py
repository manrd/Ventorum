# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the GPU pipelines (:mod:`ventorum.gpu`).

The parity tests need a GPU that PyTorch can use (CUDA or ROCm); they run
the selected kernel backend (NVIDIA Warp or PyTorch, see
:func:`ventorum.gpu.kernel_backend`). They are marked ``gpu`` and are
skipped without a GPU. The tests of the selection
logic and of the batch helpers run everywhere.

Tolerances: float64 results equal the CPU results to round-off (the order of
the sums differs). float32 results are within the float32 error of the
kernels (the owner accepts float32 for the GPU paths).
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu

TOL = {"float64": 1e-11, "float32": 2e-5}


def _need_gpu():
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")


@pytest.fixture
def gpu_device():
    """Run the test with the GPU device selected; restore the settings after it."""
    _need_gpu()
    old_dev, old_prec = gpu.get_device(), gpu._precision
    yield
    gpu.set_device(old_dev)
    gpu.set_precision(old_prec)


def _polar(stall: bool = False):
    a = np.radians(np.arange(-10.0, 25.0, 1.0))
    cl = 2 * np.pi * a
    if stall:
        cl = np.where(a < np.radians(12), cl, 2 * np.pi * np.radians(12) - 3.0 * (a - np.radians(12)))
    return vt.TabulatedAirfoil(alpha=a, Cl_data=cl, Cd_data=0.008 + 0.01 * (a / np.radians(10)) ** 2,
                               Cm_data=-0.05 + 0.0 * a)


def _aircraft(tail: bool, airfoil=None):
    af = airfoil if airfoil is not None else vt.LinearAirfoil(Cd0=0.008, Cm0=-0.04)
    s = [vt.LiftingSurface(name="wing", semi_span=5.0, sweep_le=np.radians(2.0),
                           sections=[vt.WingSection(y_frac=0.0, chord=1.25, airfoil=af),
                                     vt.WingSection(y_frac=1.0, chord=0.9, airfoil=af, twist=np.radians(-2.0))])]
    if tail:
        s.append(vt.LiftingSurface(name="tail", semi_span=1.5, position=np.array([3.5, 0.0, 0.5]),
                                   sections=[vt.WingSection(y_frac=0.0, chord=0.6, airfoil=af),
                                             vt.WingSection(y_frac=1.0, chord=0.4, airfoil=af)]))
    return vt.Aircraft(surfaces=s)


def _sweep(solver, ac, st, alphas, device, precision="float64", h=None, beta=0.0, phi=0.0):
    gpu.set_device(device)
    gpu.set_precision(precision)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solver.solve_sweep(ac, vt.FlightCondition(V_inf=25.0, h=h, beta=beta, phi=phi), st, alphas)


def _assert_close(ref, new, tol):
    # The coefficients are compared on the scale of the lift coefficient (a
    # small moment, for example the roll moment of a case with a small
    # sideslip, is a near-cancelling sum of large terms).
    cl_scale = max(float(np.max(np.abs([r.totals.CL for r in ref]))), 1e-3)
    for name in ("CL", "CDi", "Cm", "CY", "Cl", "Cn", "CDi_nearfield", "CD_total"):
        a = np.array([getattr(r.totals, name) or 0.0 for r in ref])
        b = np.array([getattr(r.totals, name) or 0.0 for r in new])
        scale = max(float(np.max(np.abs(a))), cl_scale if name not in ("CDi", "CD_total") else 1e-3)
        assert np.max(np.abs(a - b)) <= tol * scale, (name, np.max(np.abs(a - b)) / scale)
    ga = np.concatenate([r.details["gamma"] for r in ref])
    gb = np.concatenate([r.details["gamma"] for r in new])
    assert np.max(np.abs(ga - gb)) <= 20 * tol * np.max(np.abs(ga))
    for r, s in zip(ref, new):
        assert s.details["device"] == "gpu"
        assert r.converged == s.converged
        assert r.totals.trust.rating == s.totals.trust.rating
        assert len(r.spanwise) == len(s.spanwise)
        for sw_r, sw_s in zip(r.spanwise, s.spanwise):
            assert sw_r.surface_name == sw_s.surface_name
            assert np.max(np.abs(sw_r.Cl - sw_s.Cl)) <= 20 * tol * max(np.max(np.abs(sw_r.Cl)), 1e-6)


# ----------------------------------------------------------------------------- selection (no GPU needed)
def test_device_and_precision_settings_are_checked():
    old_dev, old_prec = gpu.get_device(), gpu._precision
    try:
        with pytest.raises(ValueError):
            gpu.set_device("tpu")
        with pytest.raises(ValueError):
            gpu.set_precision("float16")
        gpu.set_device("cpu")
        assert gpu.get_device() == "cpu"
        assert not gpu.use_gpu(1e12)
        gpu.set_precision("float64")
        assert gpu.get_precision() == "float64"
        gpu.set_precision("auto")
        assert gpu.get_precision() in ("float32", "float64")
        if not gpu.available():
            with pytest.raises(ValueError):
                gpu.set_device("gpu")
    finally:
        gpu.set_device(old_dev)
        gpu.set_precision(old_prec)


def test_cpu_device_never_uses_the_gpu():
    old = gpu.get_device()
    try:
        gpu.set_device("cpu")
        ac = _aircraft(False)
        st = vt.SolverSettings(solver_type="linear", n_panels=10)
        res = vt.LinearLLTSolver().solve_sweep(ac, vt.FlightCondition(V_inf=25.0), st, np.radians([0.0, 4.0]))
        assert all("device" not in r.details for r in res)
    finally:
        gpu.set_device(old)


def test_auto_device_keeps_small_solves_on_the_cpu():
    old = gpu.get_device()
    try:
        gpu.set_device("auto")
        assert not gpu.use_gpu(gpu.min_work() * 0.5)
    finally:
        gpu.set_device(old)


def test_auto_rule_without_a_cost_model(monkeypatch):
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "cost_model", lambda family: None)
    old = gpu.get_device()
    try:
        gpu.set_device("auto")
        for family in gpu.FAMILIES:
            assert not gpu.use_gpu(gpu.min_work(family) * 0.5, family, gpu.min_cases(family) - 1, 10)
            assert gpu.use_gpu(gpu.min_work(family), family, 1, 10)
            assert gpu.use_gpu(1.0, family, gpu.min_cases(family), 10)
    finally:
        gpu.set_device(old)


def _model():
    # CPU: 1 ms per case at 100 panels, 100 ms per case at 1000 panels. GPU:
    # 10 ms for one case, 1 ms more for 33 cases, 2 ms more for 257 cases.
    return {"n": [100, 1000],
            "cpu": {"k": [1, 33], "t": [[1e-3, 33e-3], [1e-1, 3.3]]},
            "gpu": {"k": [1, 33, 257], "t": [[1e-2, 1.1e-2, 1.3e-2], [1e-2, 1.1e-2, 1.3e-2]]}}


def test_auto_rule_with_a_cost_model(monkeypatch):
    model = _model()
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "cost_model", lambda family: model)
    old = gpu.get_device()
    try:
        gpu.set_device("auto")
        assert not gpu.use_gpu(1e12, "linear", 1, 100)   # 1 ms on the CPU, 10 ms on the GPU
        assert gpu.use_gpu(0.0, "linear", 1, 1000)       # 100 ms on the CPU, 10 ms on the GPU
        assert gpu.use_gpu(0.0, "vlm", 64, 100)          # 64 ms on the CPU, 11.3 ms on the GPU
        # Power law between the panel counts, end slopes outside them.
        assert gpu.estimate_time(model, "cpu", 316.227766, 1) == pytest.approx(1e-2, rel=1e-6)
        assert gpu.estimate_time(model, "cpu", 10000, 1) == pytest.approx(10.0, rel=1e-6)
        # Linear in the cases between the batch sizes, the last slope after them.
        assert gpu.estimate_time(model, "cpu", 100, 1001) == pytest.approx(1.001, rel=1e-9)
        assert gpu.estimate_time(model, "gpu", 100, 17) == pytest.approx(1.05e-2, rel=1e-9)
        assert gpu.estimate_time(model, "gpu", 100, 145) == pytest.approx(1.2e-2, rel=1e-9)
        assert gpu.estimate_time(model, "gpu", 100, 481) == pytest.approx(1.5e-2, rel=1e-9)
    finally:
        gpu.set_device(old)


def test_cost_model_ignores_a_bad_profile_entry(monkeypatch):
    from ventorum.hardware import profile

    good = _model()
    bad_k = {"k": [2, 33], "t": [[1e-3, 33e-3], [1e-1, 3.3]]}
    bad_t = {"k": [1, 33], "t": [[1e-3, 33e-3]]}
    for entry, ok in ((good, True), (dict(good, cpu=bad_k), False), (dict(good, cpu=bad_t), False),
                      (dict(good, n=[]), False), (dict(good, gpu=None), False), ("x", False), (None, False)):
        monkeypatch.setattr(profile, "tuned_setting", lambda *keys, default=None, e=entry: e)
        assert (gpu.cost_model("linear") is not None) == ok


# ----------------------------------------------------------------------------- body work
def _body_aircraft():
    """Return a wing + tail + hull aircraft with reference values."""
    from ventorum.bodies import SlenderBody

    tail = vt.LiftingSurface(name="tail", semi_span=1.7, position=np.array([4., 0., 0.9]),
                             sections=[vt.WingSection(y_frac=y, chord=0.7) for y in (0, 1)])
    body = SlenderBody(name="hull", x=[-2.5, 0.0, 3.0, 5.8], width=[0.0, 0.8, 0.8, 0.0],
                       height=[0.0, 1.0, 1.0, 0.0], centerline_z=[0.0, 0.0, 0.05, 0.1],
                       separation_x=4.5)
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(name="wing", semi_span=5.0, position=np.array([0., 0., 0.5])),
                               tail], bodies=[body], ref_point=[0.5, 0.0, 0.0])
    ac.compute_reference_values()
    return ac


def test_work_estimate_counts_the_body_ground_work():
    """The body-ground pairs add to the work estimate; free air and a wing-only case keep it."""
    from ventorum.gpu import pipeline

    ac = _body_aircraft()
    fc = vt.FlightCondition(alpha=np.radians(3.0), h=2.5)
    st = vt.SolverSettings(solver_type="vlm", n_panels=20, n_chord=2)
    solver = vt.VortexLatticeSolver()
    lattice = solver.build(ac, st, fc)
    pairs = pipeline.body_work_estimate(lattice, [fc], "vlm", ac.moment_reference())
    assert pairs > 0
    n = lattice.n_panels
    assert pipeline.work_estimate(lattice, 1, True, pairs) == pytest.approx(2.0 * n * n + pairs)
    # A batch of two cases counts both.
    assert pipeline.body_work_estimate(lattice, [fc, fc], "vlm", ac.moment_reference()) == pytest.approx(2 * pairs)
    # Free air: no image work, so no body work in the decision.
    free = vt.FlightCondition(alpha=np.radians(3.0))
    assert pipeline.body_work_estimate(lattice, [free], "vlm", ac.moment_reference()) == 0
    assert pipeline.work_estimate(lattice, 1, False, 0.0) == float(n * n)
    # Wing only: no body work.
    bare = solver.build(vt.Aircraft(surfaces=ac.surfaces, ref_point=ac.ref_point), st, fc)
    assert pipeline.body_work_estimate(bare, [fc], "vlm", None) == 0


def test_body_ground_work_reaches_all_public_device_decisions(monkeypatch):
    """The body work reaches the device decision of every public ground-effect entry point.

    The explicit ground plane of analyze_ground_effect and of the sweep, and
    the condition height of vt.analyze, must give the same device decision
    and body work. Before the fix the explicit-plane entry points passed no
    body work to the decision.
    """
    from ventorum.aero.system import make_ground_plane
    from ventorum.ground_effect import GroundEffectSweep, analyze_ground_effect
    from ventorum.gpu import pipeline

    ac = _body_aircraft()
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=2)
    rp = ac.moment_reference()
    alpha = np.radians(4.0)
    cond_h = vt.FlightCondition(V_inf=30.0, alpha=alpha, h=2.5)
    cond_free = vt.FlightCondition(V_inf=30.0, alpha=alpha)
    solver = vt.VortexLatticeSolver()
    lattice = solver.build(ac, st, cond_h)
    plane = make_ground_plane(lattice, 2.5, alpha, 0.0, 0.0, ref_point=rp, height_ref="ref")
    pairs = pipeline.body_work_estimate(lattice, [cond_h], "vlm", rp)
    assert pairs > 0
    assert pipeline.body_work_estimate(lattice, [cond_free], "vlm", rp, grounds=[plane]) == pairs
    assert pipeline.body_work_estimate(lattice, [cond_h], "vlm", rp, grounds=[None]) == pairs

    old_dev = gpu.get_device()
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "has_kernels", lambda family: True)
    monkeypatch.setattr(gpu, "cost_model", lambda family: None)
    real_use_gpu = gpu.use_gpu
    calls = []

    def spy(work, family="vlm", n_cases=1, n_panels=None, return_reason=False, *, body_work=0.0):
        use, reason = real_use_gpu(work, family, n_cases, n_panels, return_reason=True, body_work=body_work)
        calls.append((use, reason, work, body_work))
        return (False, "test: the solve stays on the CPU") if return_reason else False

    monkeypatch.setattr(gpu, "use_gpu", spy)
    try:
        gpu.set_device("auto")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            vt.analyze(ac, cond_h, st)
            analyze_ground_effect(ac, 2.5, alpha_deg=4.0, V_inf=30.0, settings=st)
            GroundEffectSweep(ac, settings=st, backend="serial").run_sweep(
                heights=[2.5], alphas_deg=[4.0], V_inf=30.0, compute_strike_limit=False, progress=False,
            )
    finally:
        gpu.set_device(old_dev)
    assert len(calls) == 3
    assert all(c[3] == pairs for c in calls), calls
    assert all(c[2] == calls[0][2] for c in calls), calls
    assert all(c[:2] == calls[0][:2] for c in calls), calls
    assert "body" in calls[0][1] and f"{pairs} pairs" in calls[0][1]


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["vlm", "linear", "nonlinear"])
def test_body_gpu_batch_is_one_group(gpu_device, monkeypatch, method):
    """A body batch with the same map is one GPU group, not arbitrary split groups.

    The surface view of a body lattice was a new temporary object on every
    call, so the unknown map was new and the group key (the map identity)
    split the batch.
    """
    from ventorum.gpu import pipeline
    from ventorum.solvers.factory import make_solver

    ac = _body_aircraft()
    st = vt.SolverSettings(solver_type=method, n_panels=5, n_chord=1, tolerance=1e-11, max_iterations=40)
    conditions = [vt.FlightCondition(V_inf=30.0, alpha=0.05 + 0.02 * k) for k in range(3)]
    solver = make_solver(method)
    lattice = solver.build(ac, st, conditions[0], None, ac.moment_reference())
    sizes = []
    real = pipeline._solve_group

    def spy(solver_, lattice_, conditions_, *args, **kwargs):
        sizes.append(len(conditions_))
        return real(solver_, lattice_, conditions_, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_solve_group", spy)
    gpu.set_device("gpu")
    gpu.set_precision("float64")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = solver.solve_batch(lattice, conditions, st, ac.S_ref, ac.b_ref, ac.c_ref,
                                     ref_point=ac.moment_reference(), continuation=False)
    assert sizes == [3]
    assert all(r.details.get("device") == "gpu" for r in results)


def _assert_body_batch_matches_single(actual, ref, tol):
    """Compare a grouped body batch result with the single-case result at round-off *tol*."""
    assert actual.details.get("device") == "gpu" and ref.details.get("device") == "gpu"
    assert actual.converged == ref.converged
    gamma_ref = np.asarray(ref.details["gamma"], dtype=float)
    np.testing.assert_allclose(actual.details["gamma"], gamma_ref, rtol=0.0,
                               atol=tol * np.max(np.abs(gamma_ref)))
    cl_scale = max(abs(float(ref.totals.CL)), 1e-3)
    for name in ("CL", "CY", "CDi", "CDp", "CD_total", "Cl", "Cm", "Cn", "CDi_nearfield", "e"):
        a, b = getattr(actual.totals, name), getattr(ref.totals, name)
        if a is None and b is None:
            continue
        assert a is not None and b is not None, name
        scale = max(abs(float(b)), 1e-3 if name in ("CDi", "CDp", "CD_total") else cl_scale)
        assert abs(float(a) - float(b)) <= tol * scale, (name, a, b, tol * scale)
    loads_a, loads_b = actual.details["loads"], ref.details["loads"]
    for key in ("alpha_eff", "strip_force"):
        a = getattr(loads_a, key, None)
        b = getattr(loads_b, key, None)
        if a is None and b is None:
            continue
        assert a is not None and b is not None, key
        b_arr = np.asarray(b, dtype=float)
        bound = tol * max(float(np.max(np.abs(b_arr))), 1e-12)
        assert float(np.max(np.abs(np.asarray(a, dtype=float) - b_arr))) <= bound, key
    for key in ("force_total_body", "moment_total_geometry_axes"):
        ea, eb = loads_a.extras or {}, loads_b.extras or {}
        if key not in ea and key not in eb:
            continue
        assert key in ea and key in eb, key
        b_arr = np.asarray(eb[key], dtype=float)
        bound = tol * max(float(np.max(np.abs(b_arr))), 1e-12)
        assert float(np.max(np.abs(np.asarray(ea[key], dtype=float) - b_arr))) <= bound, key
    bodies_a = actual.details.get("body_loads") or []
    bodies_b = ref.details.get("body_loads") or []
    assert len(bodies_a) == len(bodies_b)
    for ba, bb in zip(bodies_a, bodies_b, strict=True):
        for key in ("force", "moment"):
            b_arr = np.asarray(getattr(bb, key), dtype=float)
            bound = tol * max(float(np.max(np.abs(b_arr))), 1e-12)
            assert float(np.max(np.abs(np.asarray(getattr(ba, key), dtype=float) - b_arr))) <= bound, key


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("method", ["vlm", "linear", "nonlinear"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("h", [None, 2.5])
def test_body_gpu_k2_group_parity_with_single_cases(gpu_device, monkeypatch, method, precision, h):
    """A grouped K = 2 body GPU batch agrees with the K = 1 solves to round-off.

    The grouping fix makes the two cases of a body batch one GPU group
    instead of two single-case groups. The batched solve and the single-case
    solve factor the same matrix with a different summation order, so the
    results differ by round-off only. The round-off tolerance [-]: the body
    system has n_u = 10 unknowns and condition estimate kappa =
    np.linalg.cond(assemble_system_matrix(...)), about 28 to 29 here. A
    backward-stable solve has relative error up to about n_u * eps * kappa;
    the panel loads add about n_panels * eps (20 panels, negligible against
    kappa). With the safety factor 8: tol = 8 * n_u * eps * kappa =
    5.2e-13 for float64 and 2.8e-4 for float32. The small systems (n_u <=
    DIRECT64_MAX_N = 512) solve the linear system with the float64 LU
    (_system64) also in the float32 setting, so the measured float32
    differences are the same float64 round-off; the float32 bound also
    covers a float32 batched Newton step of another GPU. Measured
    differences on the GTX 1660 SUPER (torch): relative to the field
    maximum strip_force 8.6e-17, componentwise up to 1.3e-13 on a small
    strip-force component (1.8e-15 N absolute) and 5.4e-15 on a 0.016 N
    component; gamma 4.2e-16 relative; alpha_eff 3.5e-15 relative;
    nonzero totals up to 6 ulp (1.1e-15 relative); symmetry zeros up to
    2.6e-19 absolute.
    """
    from ventorum.bodies import SlenderBody
    from ventorum.gpu import engine, pipeline
    from ventorum.solvers.factory import make_solver
    from ventorum.solvers.lattice_base import assemble_system_matrix

    wing = vt.LiftingSurface(
        name="wing", semi_span=5.0, position=np.array([0.0, 0.0, 0.5]),
        sections=[vt.WingSection(y_frac=y, chord=1.0, airfoil=vt.LinearAirfoil(Cd0=0.008, Cm0=-0.04))
                  for y in (0, 1)])
    tail = vt.LiftingSurface(
        name="tail", semi_span=1.7, position=np.array([4.0, 0.0, 0.9]),
        sections=[vt.WingSection(y_frac=y, chord=0.7, airfoil=vt.LinearAirfoil(Cd0=0.008, Cm0=-0.04))
                  for y in (0, 1)])
    body = SlenderBody(name="hull", x=[-2.5, 0.0, 3.0, 5.8], width=[0.0, 0.8, 0.8, 0.0],
                       height=[0.0, 1.0, 1.0, 0.0], centerline_z=[0.0, 0.0, 0.05, 0.1],
                       separation_x=4.5)
    ac = vt.Aircraft(surfaces=[wing, tail], bodies=[body], ref_point=[0.5, 0.0, 0.0])
    ac.compute_reference_values()
    st = vt.SolverSettings(solver_type=method, n_panels=5, n_chord=1, tolerance=1e-11,
                           max_iterations=40,
                           wake_alignment="freestream" if h is not None else "body")
    conditions = [vt.FlightCondition(V_inf=30.0, alpha=alpha, h=h) for alpha in (0.05, 0.07)]
    matrices = [assemble_system_matrix(ac, c, st) for c in conditions]
    n_unknowns = int(matrices[0].shape[0])
    assert all(m.shape == (n_unknowns, n_unknowns) for m in matrices)
    assert n_unknowns <= engine.DIRECT64_MAX_N
    kappa = max(float(np.linalg.cond(m)) for m in matrices)
    eps = float(np.finfo(np.float64).eps if precision == "float64" else np.finfo(np.float32).eps)
    tol = 8.0 * n_unknowns * eps * kappa

    solver = make_solver(method)
    lattice = solver.build(ac, st, conditions[0], None, ac.moment_reference())
    sizes = []
    real = pipeline._solve_group

    def spy(solver_, lattice_, conditions_, *args, **kwargs):
        sizes.append(len(conditions_))
        return real(solver_, lattice_, conditions_, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_solve_group", spy)
    old_backend = gpu.get_kernel_backend()
    try:
        gpu.set_kernel_backend("torch")
        gpu.set_precision(precision)
        gpu.set_device("gpu")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            single = [solver.solve_batch(lattice, [c], st, ac.S_ref, ac.b_ref, ac.c_ref,
                                         ref_point=ac.moment_reference(),
                                         continuation=False)[0] for c in conditions]
            sizes_single = list(sizes)
            sizes.clear()
            paired = solver.solve_batch(lattice, conditions, st, ac.S_ref, ac.b_ref, ac.c_ref,
                                        ref_point=ac.moment_reference(),
                                        continuation=False)
    finally:
        gpu.set_kernel_backend(old_backend)
    assert sizes_single == [1, 1]
    assert sizes == [2]
    for got, ref in zip(paired, single, strict=True):
        _assert_body_batch_matches_single(got, ref, tol)


@pytest.mark.gpu
def test_nonlinear_body_sweep_with_continuation_runs_on_the_gpu(gpu_device, monkeypatch):
    """A nonlinear body sweep with continuation keeps all cases in one GPU group."""
    from ventorum.gpu import pipeline

    ac = _body_aircraft()
    st = vt.SolverSettings(solver_type="nonlinear", n_panels=5, n_chord=1, tolerance=1e-11, max_iterations=40)
    conditions = [vt.FlightCondition(V_inf=30.0, alpha=0.05 + 0.02 * k) for k in range(5)]
    solver = vt.NonlinearLLTSolver()
    lattice = solver.build(ac, st, conditions[0], None, ac.moment_reference())
    sizes = []
    real = pipeline._solve_group

    def spy(solver_, lattice_, conditions_, *args, **kwargs):
        sizes.append(len(conditions_))
        return real(solver_, lattice_, conditions_, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_solve_group", spy)
    gpu.set_device("gpu")
    gpu.set_precision("float64")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = solver.solve_batch(lattice, conditions, st, ac.S_ref, ac.b_ref, ac.c_ref,
                                     ref_point=ac.moment_reference(), continuation=True)
    assert sizes == [5]
    assert all(r.details.get("device") == "gpu" for r in results)
    assert all("solved again on the cpu" not in r.details["dispatch"]["reason"] for r in results)


def test_body_sweep_prepares_cases_once(monkeypatch):
    """A body sweep that decides CPU reuses the cases prepared for the body-work gate."""
    from ventorum.ground_effect import GroundEffectSweep
    from ventorum.ground_effect import sweep as sweep_mod

    ac = _body_aircraft()
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=2)
    old_dev = gpu.get_device()
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "has_kernels", lambda family: True)
    monkeypatch.setattr(gpu, "cost_model", lambda family: None)
    calls = []
    real = sweep_mod._prepare_sweep_cases

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(sweep_mod, "_prepare_sweep_cases", spy)
    try:
        gpu.set_device("auto")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = GroundEffectSweep(ac, settings=st, backend="serial").run_sweep(
                heights=[2.5], alphas_deg=[4.0], V_inf=30.0, compute_strike_limit=False, progress=False,
            )
    finally:
        gpu.set_device(old_dev)
    assert not res.is_strike.any()
    assert len(calls) == 1


def test_body_ground_crossover_without_a_cost_model(monkeypatch):
    """A body case without a cost model uses the measured panel crossover, not min_work alone."""
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "cost_model", lambda family: None)
    old = gpu.get_device()
    try:
        gpu.set_device("auto")
        work = gpu.min_work("vlm") * 10.0  # The work rule alone would take the GPU.
        below = gpu.BODY_GROUND_CROSSOVER - 1
        use, reason = gpu.use_gpu(work, "vlm", 1, below, return_reason=True, body_work=1.0e5)
        assert use is False
        assert "body" in reason and "100000 pairs" in reason and f"crossover {gpu.BODY_GROUND_CROSSOVER}" in reason
        use, reason = gpu.use_gpu(work, "vlm", 1, gpu.BODY_GROUND_CROSSOVER, return_reason=True, body_work=1.0e5)
        assert use is True
        assert "body" in reason
        # A batch of min_cases keeps the GPU (measured faster).
        use, reason = gpu.use_gpu(work, "vlm", gpu.min_cases("vlm"), below, return_reason=True, body_work=1.0e5)
        assert use is True
        # Without body work the present rule and its text stay.
        assert gpu.use_gpu(work, "vlm", 1, below, return_reason=True) == (
            True, f"auto: work {work:.0f} >= min_work {gpu.min_work('vlm'):.0f}")
    finally:
        gpu.set_device(old)


def test_body_ground_cost_model_adds_the_body_time(monkeypatch):
    """The cost model path adds the measured body time to both estimates and names it."""
    model = _model()
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "cost_model", lambda family: model)
    old = gpu.get_device()
    try:
        gpu.set_device("auto")
        # 100 panels, one case: CPU 1 ms, GPU 10 ms. Without a body: the CPU.
        assert gpu.use_gpu(0.0, "vlm", 1, 100, return_reason=True) == (
            False, "auto: GPU cost model 10.0 ms >= CPU 1.0 ms; GPU availability not checked")
        # 400 panels: the GPU wins the lattice (10 ms against 16 ms), but the
        # body adds more to the GPU estimate, so the CPU wins.
        b_cpu, b_gpu = gpu._body_seconds(1.0e5)
        l_cpu, l_gpu = gpu.estimate_time(model, "cpu", 400, 1), gpu.estimate_time(model, "gpu", 400, 1)
        assert l_gpu < l_cpu
        use, reason = gpu.use_gpu(0.0, "vlm", 1, 400, return_reason=True, body_work=1.0e5)
        assert use is False
        assert reason == (f"auto: GPU cost model {l_gpu * 1e3:.1f} ms + body {b_gpu * 1e3:.1f} ms "
                          f"(100000 pairs) >= CPU cost model {l_cpu * 1e3:.1f} ms + body {b_cpu * 1e3:.1f} ms; "
                          "GPU availability not checked")
        # 1000 panels: CPU 100 ms, GPU 10 ms: the GPU stays with the body.
        use, reason = gpu.use_gpu(0.0, "vlm", 1, 1000, return_reason=True, body_work=1.0e5)
        assert use is True
        assert "body" in reason and "100000 pairs" in reason
    finally:
        gpu.set_device(old)


# ----------------------------------------------------------------------------- GPU parity
@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("h,beta", [(None, 0.0), (3.0, 0.0), (None, 0.05)])
def test_gpu_linear_lifting_line_equals_cpu(gpu_device, precision, tail, h, beta):
    ac = _aircraft(tail)
    st = vt.SolverSettings(solver_type="linear", n_panels=24, spacing="cosine")
    alphas = np.radians(np.linspace(-4.0, 12.0, 9))
    ref = _sweep(vt.LinearLLTSolver(), ac, st, alphas, "cpu", h=h, beta=beta)
    new = _sweep(vt.LinearLLTSolver(), ac, st, alphas, "gpu", precision, h=h, beta=beta)
    _assert_close(ref, new, TOL[precision])


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("h,beta", [(None, 0.0), (3.0, 0.0), (None, 0.05)])
def test_gpu_nonlinear_lifting_line_equals_cpu(gpu_device, precision, tail, h, beta):
    ac = _aircraft(tail, _polar())
    st = vt.SolverSettings(solver_type="nonlinear", n_panels=24, spacing="cosine", tolerance=1e-9)
    alphas = np.radians(np.linspace(-4.0, 12.0, 9))
    ref = _sweep(vt.NonlinearLLTSolver(), ac, st, alphas, "cpu", h=h, beta=beta)
    new = _sweep(vt.NonlinearLLTSolver(), ac, st, alphas, "gpu", precision, h=h, beta=beta)
    _assert_close(ref, new, max(TOL[precision], 1e-8))
    assert [r.iterations for r in ref] == [r.iterations for r in new] or precision == "float32"


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_nonlinear_folded_case_axis_equals_cpu(gpu_device, monkeypatch):
    """With the case stride limit forced, every batched matrix takes the folded (2-D) path.

    The limit is lowered to one byte, so all matrices of the batch are passed
    as 2-D (K n, n) arrays. The results must equal the CPU results: the fold
    changes the layout only.
    """
    from ventorum.gpu import engine

    monkeypatch.setattr(engine, "MAX_CASE_STRIDE", 1)
    ac = _aircraft(False, _polar())
    st = vt.SolverSettings(solver_type="nonlinear", n_panels=20, spacing="cosine", tolerance=1e-9)
    alphas = np.radians(np.linspace(-2.0, 8.0, 5))
    ref = _sweep(vt.NonlinearLLTSolver(), ac, st, alphas, "cpu")
    new = _sweep(vt.NonlinearLLTSolver(), ac, st, alphas, "gpu", "float64")
    _assert_close(ref, new, 1e-8)


# ------------------------------------------------------------------ fold decision
def _unknown_count(solver, ac, st):
    """Return the number of unknowns of the GPU batch of *solver* for this aircraft and settings."""
    from ventorum.aero.system import make_unknown_map

    lattice = solver.build(ac, st, vt.FlightCondition(V_inf=25.0))
    return make_unknown_map(lattice, st.use_symmetry).n


def _record_launches(monkeypatch):
    """Record the kernels that the engine launches, and return the list."""
    from ventorum.gpu import engine

    launched = []
    real = engine.launch

    def record(kernel, dim, inputs):
        launched.append(kernel)
        return real(kernel, dim, inputs)

    monkeypatch.setattr(engine, "launch", record)
    return launched


def _fold_kernels(k):
    """Return the ids of the folded kernels of the lattice kernels *k*."""
    out = set()
    for ns in (k.fold, getattr(k, "free", k).fold):
        for name in ("contract", "contract2", "nl_jacobian", "residual", "wake_table", "normal_from_table"):
            out.add(id(getattr(ns, name)))
        for name in ("tensors", "normals"):
            out.update(id(x) for x in getattr(ns, name).values())
    return out


@pytest.mark.gpu
@pytest.mark.parametrize("K", [1, 2])
def test_gpu_fold_decision_uses_one_case_stride(gpu_device, monkeypatch, K):
    """A batch folds only when the case stride of one case passes the limit.

    The limit is one byte above the case stride of the vec3d velocity tensor,
    so no array passes it, whatever the number of cases. A rule that
    multiplies the stride by the number of cases folds at K = 2, which changes
    the path without need.
    """
    from ventorum.gpu import engine

    ac = _aircraft(False, _polar())
    st = vt.SolverSettings(solver_type="nonlinear", n_panels=20, spacing="cosine", tolerance=1e-9)
    n = _unknown_count(vt.NonlinearLLTSolver(), ac, st)
    monkeypatch.setattr(engine, "MAX_CASE_STRIDE", 24 * n * n + 1)
    launched = _record_launches(monkeypatch)
    _sweep(vt.NonlinearLLTSolver(), ac, st, np.radians([2.0, 4.0][:K]), "gpu", "float64")
    assert not (_fold_kernels(engine.kernels("float64")) & {id(x) for x in launched})


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("kind,elem", [("nonlinear", 24), ("linear", 24), ("vlm", 8)])
@pytest.mark.parametrize("K", [1, 2])
def test_gpu_call_sites_select_the_folded_kernels(gpu_device, monkeypatch, kind, elem, K):
    """Each GPU path launches a folded kernel when the stride of one case passes the limit.

    The limit is patched below the case stride of the largest array of the
    path: the vec3d velocity tensor of the lifting lines (24 bytes per entry)
    or the float64 matrix of the VLM (8). A call site that keeps the 3-D
    kernel fails this test, and so does a vec3d call site that passes the
    scalar element size (8): the limit is above it.
    """
    from ventorum.gpu import engine

    solver = {"nonlinear": vt.NonlinearLLTSolver, "linear": vt.LinearLLTSolver,
              "vlm": vt.VortexLatticeSolver}[kind]()
    ac = _aircraft(False, _polar())
    st = vt.SolverSettings(solver_type=kind, n_panels=20, spacing="cosine", tolerance=1e-9)
    n = _unknown_count(solver, ac, st)
    monkeypatch.setattr(engine, "MAX_CASE_STRIDE", (16 if elem == 24 else 4) * n * n)
    launched = _record_launches(monkeypatch)
    _sweep(solver, ac, st, np.radians([2.0, 4.0][:K]), "gpu", "float64")
    k = engine.kernels("float64")
    namespaces = (k.fold, getattr(k, "free", k).fold)
    if kind == "nonlinear":
        wanted = {id(k.fold.nl_jacobian), id(k.fold.contract2)}   # launched only by llt_nonlinear
    elif kind == "linear":
        wanted = {id(k.fold.contract)}                            # launched only by llt_linear
    else:
        wanted = {id(ns.normals[2]) for ns in namespaces} | {id(ns.wake_table) for ns in namespaces} | {
            id(ns.normal_from_table) for ns in namespaces}
    assert wanted & {id(x) for x in launched}


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("kind", ["linear", "nonlinear", "vlm"])
def test_gpu_single_case_fold_is_bit_identical(gpu_device, monkeypatch, kind):
    """With one case, the folded path gives bit-identical results (it changes only the shape)."""
    from ventorum.gpu import engine

    solver = {"nonlinear": vt.NonlinearLLTSolver, "linear": vt.LinearLLTSolver,
              "vlm": vt.VortexLatticeSolver}[kind]()
    ac = _aircraft(False, _polar())
    st = vt.SolverSettings(solver_type=kind, n_panels=20, n_chord=1 if kind == "vlm" else None,
                           spacing="cosine", tolerance=1e-9)
    alphas = np.radians([3.0])
    monkeypatch.setattr(engine, "MAX_CASE_STRIDE", 2 ** 62)
    ref = _sweep(solver, ac, st, alphas, "gpu", "float64")
    monkeypatch.setattr(engine, "MAX_CASE_STRIDE", 1)
    new = _sweep(solver, ac, st, alphas, "gpu", "float64")
    for r, s in zip(ref, new):
        assert np.array_equal(r.details["gamma"], s.details["gamma"])
        for a, b in zip(r.spanwise, s.spanwise):
            assert np.array_equal(a.Cl, b.Cl)
            assert np.array_equal(a.alpha_eff, b.alpha_eff)
        assert r.totals.CL == s.totals.CL
        assert r.totals.Cm == s.totals.Cm


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("h", [None, 2.5])
@pytest.mark.parametrize("n_chord,K,precision,tol", [
    (4, 4, "float64", 1e-10),
    (2, 2, "float64", 1e-10),
    (4, 4, "float32", TOL["float32"]),
    (2, 2, "float32", TOL["float32"]),
])
def test_gpu_folded_vlm_wake_table_matches_the_cpu(gpu_device, monkeypatch, backend, h, n_chord, K,
                                                    precision, tol):
    """The folded VLM wake table gives the CPU result for every case of a batch.

    With four chordwise panels the VLM matrix uses the wake table, which has
    nw rows per case (one per wake group), not n. A folded kernel that offsets
    case k by k n rows reads and writes the rows of another case: the later
    cases of a batch then get wrong values (11.6 % in CL was measured) or an
    illegal memory access. The fold is forced with a small case-stride limit,
    and four cases make the wrong offset reach past the first case. The K = 2
    case with two chordwise panels covers n == nw, where an offset error does
    not show in the row count; both precisions cover the float32 fold.
    """
    from ventorum.gpu import engine

    solver = vt.VortexLatticeSolver()
    ac = _aircraft(False)
    st = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=n_chord, spacing="cosine")
    alphas = np.radians([3.0, 4.0, 5.0, 6.0][:K])
    ref = _sweep(solver, ac, st, alphas, "cpu", "float64", h=h)
    old = gpu._kernels
    gpu.set_kernel_backend(backend)
    try:
        monkeypatch.setattr(engine, "MAX_CASE_STRIDE", 1)
        new = _sweep(solver, ac, st, alphas, "gpu", precision, h=h)
    finally:
        gpu.set_kernel_backend(old)
    assert all(r.details["device"] == "gpu" for r in new)
    _assert_close(ref, new, tol)


def test_fold_cases_folds_a_case_stride_of_exactly_2_31_bytes():
    """A case stride of 2^31 bytes or more is folded; the largest stride below it is not.

    The Warp kernels fail at a case stride of exactly 2^31 bytes (measured:
    an illegal memory access; 2^31 - 4096 bytes was correct). A float64
    matrix with n = 16384 has a case stride of 2^31 bytes and must fold;
    n = 16383 (2^31 - 262136 bytes) must not. Element sizes 4 and 1 cover
    the other boundaries.
    """
    from ventorum.gpu import engine

    assert engine.MAX_CASE_STRIDE == 2**31 - 1
    assert engine.fold_cases(16384, 8) is True     # 2^31 bytes (float64)
    assert engine.fold_cases(16383, 8) is False    # 2^31 - 262136 bytes
    assert engine.fold_cases(46341, 1) is True     # 2^31 + 4633 bytes
    assert engine.fold_cases(46340, 1) is False    # 2^31 - 88048 bytes
    assert engine.fold_cases(23171, 4) is True     # 2^31 + 97316 bytes (float32)
    assert engine.fold_cases(23170, 4) is False    # 2^31 - 88048 bytes
    assert engine.fold_cases(16384, 4) is False    # 2^30 bytes
    assert engine.fold_cases(8192, 8) is False     # 2^29 bytes


def test_fold_decision_uses_the_vector_element_size():
    """The case stride of a vec3d view is n^2 * 24 bytes, not the scalar 8.

    n = 9,462 with 2 cases is the smallest measured size where the case stride
    passes 2^31 bytes and the 3-D path of the branch gave an illegal memory
    access. A meta tensor has the real shape and strides without an
    allocation.
    """
    torch = pytest.importorskip("torch")
    from ventorum.gpu import engine, kernels_torch

    n = 9462
    Vt = torch.empty((2, n, n, 3), dtype=torch.float64, device="meta")
    assert Vt.element_size() == 8
    types = [kernels_torch.TYPES.vec3d]
    try:
        import warp as wp
    except ImportError:
        pass
    else:
        types.append(wp.vec3d)
    for dtype in types:
        assert engine.elem_bytes(Vt, dtype) == 24
        assert engine.fold_cases(n, engine.elem_bytes(Vt, dtype))
    assert engine.elem_bytes(Vt, kernels_torch.TYPES.float64) == 8


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_case_stride_above_2_31_gives_correct_values():
    """A vec3d tensor with a case stride above 2^31 bytes gives correct contractions.

    The smallest size above the limit that fits a 6 GB card: two cases of
    9,462 rows (4.3 GB). Without the fold, the case stride wrapped: the
    launch gave an illegal memory access (or wrong values).
    """
    torch = pytest.importorskip("torch")
    warp = pytest.importorskip("warp")
    from ventorum.gpu import engine
    from ventorum.gpu.kernels import kernels

    if not gpu.warp_available():
        pytest.skip("the probe is a Warp kernel")
    _need_gpu()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    n, K = 9462, 2
    need = K * n * n * 3 * 8 + 384 * 1024 ** 2
    if free < need:
        pytest.skip(f"the probe needs {need / 2**30:.1f} GiB of the GPU; {free / 2**30:.1f} GiB are free")
    old_backend = gpu.get_kernel_backend()
    gpu.set_kernel_backend("warp")
    assert engine.fold_cases(n, 24)
    k = kernels("float64")
    dev = "cuda:0"
    gen = torch.Generator(device=dev).manual_seed(0)
    Vt = torch.empty((K, n, n, 3), dtype=torch.float64, device=dev).uniform_(-1.0, 1.0, generator=gen)
    g = torch.empty((K, n), dtype=torch.float64, device=dev).uniform_(-1.0, 1.0, generator=gen)
    out = torch.zeros((K, n, 3), dtype=torch.float64, device=dev)
    engine.launch(k.fold.contract, (K, n),
                  [engine.view_fold(Vt, warp.vec3d, True), engine.view(g, warp.float64),
                   engine.view(out, warp.vec3d)])
    warp.synchronize_device(dev)
    i = n - 1
    for kk in range(K):
        ref = Vt[kk, :, i, :].cpu().numpy().T @ g[kk].cpu().numpy()
        got = out[kk, i].cpu().numpy()
        assert np.max(np.abs(got - ref)) <= 1e-12 * max(1e-300, np.max(np.abs(ref)))
    del Vt, g, out
    torch.cuda.empty_cache()
    gpu.set_kernel_backend(old_backend)


@pytest.mark.gpu
def test_gpu_nonlinear_nan_state_is_not_converged(gpu_device, monkeypatch):
    """A NaN circulation has an infinite residual (formerly 0: converged True with NaN circulation).

    The start circulation of case 1 is set to NaN. The Newton solve must
    report the case as not converged, and the pipeline then solves it on
    the CPU, so the sweep equals the CPU sweep.
    """
    import torch

    from ventorum.gpu import engine

    ac = _aircraft(False, _polar())
    st = vt.SolverSettings(solver_type="nonlinear", n_panels=16, spacing="cosine", tolerance=1e-9)
    alphas = np.radians(np.linspace(0.0, 6.0, 4))
    ref = _sweep(vt.NonlinearLLTSolver(), ac, st, alphas, "cpu")
    real_prepare = engine.llt_nonlinear_prepare
    real_solve = engine.llt_nonlinear
    seen = []

    def nan_prepare(*args, **kwargs):  # type: ignore[no-untyped-def]
        prep = real_prepare(*args, **kwargs)
        prep["g_lin"][1, :] = float("nan")
        return prep

    def record(*args, **kwargs):  # type: ignore[no-untyped-def]
        out = real_solve(*args, **kwargs)
        seen.append((out["converged"].cpu().numpy().copy(), torch.isfinite(out["g"]).all(dim=1).cpu().numpy()))
        return out

    monkeypatch.setattr(engine, "llt_nonlinear_prepare", nan_prepare)
    monkeypatch.setattr(engine, "llt_nonlinear", record)
    new = _sweep(vt.NonlinearLLTSolver(), ac, st, alphas, "gpu", "float64")
    assert seen
    for conv, finite in seen:
        # A case with a non-finite state is never reported as converged.
        assert not np.any(conv.astype(bool) & ~finite)
    assert not bool(seen[0][0][1])
    assert all(np.all(np.isfinite(r.details["gamma"])) for r in new)
    _assert_close(ref, new, 1e-8)


@pytest.mark.gpu
def test_gpu_nonlinear_lifting_line_past_stall_follows_the_cpu_branch(gpu_device):
    ac = _aircraft(False, _polar(stall=True))
    st = vt.SolverSettings(solver_type="nonlinear", n_panels=20, spacing="cosine")
    alphas = np.radians(np.linspace(6.0, 18.0, 13))
    ref = _sweep(vt.NonlinearLLTSolver(), ac, st, alphas, "cpu")
    new = _sweep(vt.NonlinearLLTSolver(), ac, st, alphas, "gpu", "float64")
    a = np.array([r.totals.CL for r in ref])
    b = np.array([r.totals.CL for r in new])
    assert np.max(np.abs(a - b)) <= 1e-5 * np.max(np.abs(a))
    assert [r.converged for r in ref] == [r.converged for r in new]


@pytest.mark.gpu
def test_gpu_nonlinear_fallback_stall_18_deg_is_blockwise_and_equals_cpu(gpu_device, monkeypatch):
    """The GPU fallback of the stalling polar at 18 deg uses the blockwise CPU solve.

    The wing and the polar are the study case: tapered wing, root chord 2 m,
    tip chord 1 m, twist -0.05 rad, polar stalling at 12 deg, alpha 18 deg,
    symmetric, float32 GPU. The GPU hands the case to the CPU. The option
    ``nonlinear_low_memory=True`` selects the blockwise CPU solve, and a small
    block size makes the fallback use several blocks.
    """
    from ventorum.solvers import core
    import ventorum.solvers.nonlinear as nonlinear

    a_deg = np.linspace(-12.0, 30.0, 85)
    a_rad = np.radians(a_deg)
    a_s = np.radians(12.0)
    slope = 2.0 * np.pi
    cl = np.where(a_rad <= a_s, slope * a_rad, slope * a_s - 1.5 * (a_rad - a_s))
    cd = np.where(a_rad <= a_s, 0.01 + 0.005 * a_rad**2,
                  0.01 + 0.005 * a_s**2 + 0.4 * (a_rad - a_s))
    polar = vt.TabulatedAirfoil(name="StallPolar12", alpha=a_rad, Cl_data=cl, Cd_data=cd, Re=1e6)
    wing = vt.LiftingSurface(
        name="BenchWing",
        semi_span=5.0,
        sections=[vt.WingSection(y_frac=0.0, chord=2.0, x_le=0.0, airfoil=polar),
                  vt.WingSection(y_frac=1.0, chord=1.0, x_le=0.25, twist=-0.05, airfoil=polar)],
    )
    condition = vt.FlightCondition(V_inf=50.0, alpha=np.radians(18.0))
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=32, use_symmetry=True,
                                 nonlinear_low_memory=True)
    monkeypatch.setattr(core, "_LLT_BLOCK_ROWS", 7)
    gpu.set_device("cpu")
    gpu.set_precision("float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = vt.analyze(wing, condition=condition, settings=settings)

    def forbidden(*args, **kwargs):
        raise AssertionError("llt_velocity_tensors must not be called by the CPU fallback")

    monkeypatch.setattr(core, "llt_velocity_tensors", forbidden)
    if hasattr(nonlinear, "llt_velocity_tensors"):
        monkeypatch.setattr(nonlinear, "llt_velocity_tensors", forbidden)
    gpu.set_device("gpu")
    gpu.set_precision("float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new = vt.analyze(wing, condition=condition, settings=settings)
    dispatch = new.details["dispatch"]
    assert dispatch["device"] == "cpu"
    assert "solved again on the cpu" in dispatch["reason"]
    np.testing.assert_array_equal(new.details["gamma"], ref.details["gamma"])
    np.testing.assert_array_equal(new.spanwise[0].alpha_eff, ref.spanwise[0].alpha_eff)
    assert new.converged == ref.converged
    assert new.iterations == ref.iterations
    assert new.residual_history == ref.residual_history
    for name in ("CL", "CDi", "Cm", "CD_total"):
        np.testing.assert_allclose(getattr(new.totals, name), getattr(ref.totals, name), rtol=1e-7, atol=1e-9)


def _study_fallback_case():
    """Return the wing and the condition of the study fallback case (stall polar at 18 deg)."""
    a_rad = np.radians(np.linspace(-12.0, 30.0, 85))
    a_s = np.radians(12.0)
    cl = np.where(a_rad <= a_s, 2.0 * np.pi * a_rad, 2.0 * np.pi * a_s - 1.5 * (a_rad - a_s))
    cd = np.where(a_rad <= a_s, 0.01 + 0.005 * a_rad**2, 0.01 + 0.005 * a_s**2 + 0.4 * (a_rad - a_s))
    polar = vt.TabulatedAirfoil(name="StallPolar12", alpha=a_rad, Cl_data=cl, Cd_data=cd, Re=1e6)
    wing = vt.LiftingSurface(
        name="BenchWing",
        semi_span=5.0,
        sections=[vt.WingSection(y_frac=0.0, chord=2.0, x_le=0.0, airfoil=polar),
                  vt.WingSection(y_frac=1.0, chord=1.0, x_le=0.25, twist=-0.05, airfoil=polar)],
    )
    return wing, vt.FlightCondition(V_inf=50.0, alpha=np.radians(18.0))


@pytest.mark.gpu
def test_gpu_nonlinear_fallback_default_option_uses_the_full_velocity_tensor(gpu_device, monkeypatch):
    """The CPU fallback of the GPU nonlinear solve keeps the full-tensor path by default.

    The blockwise path is an explicit opt-in, so the default option must not
    build the blockwise influence. The case is the study fallback case,
    which the GPU hands to the CPU.
    """
    from ventorum.solvers import core
    import ventorum.solvers.nonlinear as nonlinear

    wing, condition = _study_fallback_case()
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=32, use_symmetry=True)
    assert settings.nonlinear_low_memory is False
    calls = []
    real = nonlinear.llt_velocity_tensors

    def recording(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("the default path must not build the blockwise influence")

    monkeypatch.setattr(nonlinear, "llt_velocity_tensors", recording)
    for module in (core, nonlinear):
        monkeypatch.setattr(module, "_llt_velocity_blocks", forbidden)
        monkeypatch.setattr(module, "_linear_llt_from_blocks", forbidden)
    gpu.set_device("gpu")
    gpu.set_precision("float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = vt.analyze(wing, condition=condition, settings=settings)
    dispatch = result.details["dispatch"]
    assert dispatch["device"] == "cpu"
    assert "solved again on the cpu" in dispatch["reason"]
    assert calls, "the default CPU fallback must build the full velocity tensor"


def _gpu_host_term_messages(caught) -> list[str]:
    return [str(w.message) for w in caught if "GPU runtime buffers" in str(w.message)]


def _record_gpu_groups(monkeypatch) -> list:
    """Record the calls of the GPU group solve; return the list of the solver names."""
    import ventorum.gpu.pipeline as pipeline_module

    seen = []
    real_group = pipeline_module._solve_group

    def recording_group(*args, **kwargs):
        seen.append(args[0].name)
        return real_group(*args, **kwargs)

    monkeypatch.setattr(pipeline_module, "_solve_group", recording_group)
    return seen


@pytest.mark.gpu
def test_gpu_pipeline_host_term_uses_the_low_memory_fallback_case(gpu_device, monkeypatch):
    """The GPU pipeline passes the option to its host term: the CPU fallback case uses the low count.

    The host limit is one byte below the GPU host term with the low-memory
    CPU case, so every host-term warning of the solve (the lattice checks
    and the check of the GPU pipeline) must give the low-memory case. The
    size (192 unknowns) puts the low-memory estimate below the default one.
    """
    from ventorum.solvers.factory import make_solver
    from ventorum.solvers.lattice_base import _unknown_count
    from ventorum.utils import validation

    wing, condition = _study_fallback_case()
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=192, use_symmetry=True,
                                 nonlinear_low_memory=True)
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lattice = make_solver("nonlinear").build(aircraft, settings, condition, None, aircraft.moment_reference())
    n = _unknown_count(lattice, condition, None, settings)
    assert n == 192
    low = validation.dense_work_bytes(n, "nonlinear", low_memory=True)
    assert validation.dense_work_bytes(n, "nonlinear") > low
    fixed = validation.GPU_HOST_FIXED_BYTES
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: fixed + low - 1)
    seen = _record_gpu_groups(monkeypatch)
    gpu.set_device("gpu")
    gpu.set_precision("float32")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vt.analyze(wing, condition=condition, settings=settings)
    assert seen, "the GPU pipeline must run"
    messages = _gpu_host_term_messages(caught)
    assert len(messages) >= 3, messages
    for message in messages:
        assert f"plus {low} bytes of one CPU dense case" in message, message
        assert "nonlinear_low_memory" not in message, message


@pytest.mark.gpu
def test_gpu_body_tail_in_ground_effect_host_term_counts_the_full_tensor(gpu_device, monkeypatch):
    """A body with a washed tail in ground effect: the GPU host term counts the default CPU case.

    The CPU fallback of such a case builds the full velocity tensor whatever
    the option, so every host-term check (the lattice checks and the check
    of the GPU pipeline) uses the default count with the option on, and the
    warnings do not name the option.
    """
    from ventorum.aero.system import ground_plane_from_condition
    from ventorum.bodies import SlenderBody
    from ventorum.solvers.factory import make_solver
    from ventorum.solvers.lattice_base import _unknown_count
    from ventorum.utils import validation

    polar = _polar(stall=True)
    wing = vt.LiftingSurface(name="wing", semi_span=5.0, position=np.array([0.0, 0.0, 0.5]), n_panels=144,
                             sections=[vt.WingSection(y_frac=y, chord=1.0, airfoil=polar) for y in (0, 1)])
    tail = vt.LiftingSurface(name="tail", semi_span=1.7, position=np.array([4.0, 0.0, 0.9]), n_panels=48,
                             sections=[vt.WingSection(y_frac=y, chord=0.7, airfoil=polar) for y in (0, 1)])
    body = SlenderBody(name="hull", x=[-2.5, 0.0, 3.0, 5.8], width=[0.0, 0.8, 0.8, 0.0],
                       height=[0.0, 1.0, 1.0, 0.0], centerline_z=[0.0, 0.0, 0.05, 0.1], separation_x=4.5)
    aircraft = vt.Aircraft(surfaces=[wing, tail], bodies=[body], ref_point=[0.5, 0.0, 0.0])
    aircraft.compute_reference_values()
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(6.0), h=2.5)
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=144, max_iterations=40,
                                 nonlinear_low_memory=True)
    gpu.set_device("gpu")
    gpu.set_precision("float32")
    solver = make_solver("nonlinear")
    rp = aircraft.moment_reference()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lattice = solver.build(aircraft, settings, condition, None, rp)
    assert lattice.geom_cache["body_model"].tail.any()
    n = _unknown_count(lattice, condition, ground_plane_from_condition(lattice, condition, rp), settings)
    default = validation.dense_work_bytes(n, "nonlinear")
    assert default > validation.dense_work_bytes(n, "nonlinear", low_memory=True)
    fixed = validation.GPU_HOST_FIXED_BYTES
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: fixed + default - 1)
    seen = _record_gpu_groups(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vt.analyze(aircraft, condition=condition, settings=settings)
    assert seen, "the GPU pipeline must run"
    messages = _gpu_host_term_messages(caught)
    assert len(messages) >= 3, messages
    for message in messages:
        assert f"plus {default} bytes of one CPU dense case" in message, message
        assert "nonlinear_low_memory" not in message, message


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("h,beta", [(None, 0.0), (1.0, 0.0), (None, 0.05)])
def test_gpu_vortex_lattice_equals_cpu(gpu_device, precision, tail, h, beta):
    ac = _aircraft(tail)
    st = vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=3, spacing="cosine")
    alphas = np.radians(np.linspace(-4.0, 12.0, 7))
    ref = _sweep(vt.VortexLatticeSolver(), ac, st, alphas, "cpu", h=h, beta=beta)
    new = _sweep(vt.VortexLatticeSolver(), ac, st, alphas, "gpu", precision, h=h, beta=beta)
    _assert_close(ref, new, TOL[precision])


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("kind", ["linear", "nonlinear", "vlm"])
def test_gpu_solver_options_equal_cpu(gpu_device, precision, kind):
    """Parity with the body-axis wake, no symmetry folding, bank in ground effect and one chordwise panel.

    The VLM case uses a single chordwise panel; the lifting-line solvers
    ignore the chordwise count. The bank (phi) tilts the ground plane, so
    the case is asymmetric and in ground effect.
    """
    solver = {"linear": vt.LinearLLTSolver, "nonlinear": vt.NonlinearLLTSolver, "vlm": vt.VortexLatticeSolver}[kind]()
    ac = _aircraft(True, _polar() if kind == "nonlinear" else None)
    st = vt.SolverSettings(solver_type=kind, n_panels=16, n_chord=1 if kind == "vlm" else None,
                           wake_alignment="body", use_symmetry=False,
                           tolerance=1e-9 if kind == "nonlinear" else 1e-6)
    alphas = np.radians(np.linspace(-4.0, 12.0, 7))
    ref = _sweep(solver, ac, st, alphas, "cpu", h=3.0, phi=0.05)
    new = _sweep(solver, ac, st, alphas, "gpu", precision, h=3.0, phi=0.05)
    tol = max(TOL[precision], 1e-8) if kind == "nonlinear" else TOL[precision]
    _assert_close(ref, new, tol)
    if kind == "nonlinear":
        assert [r.iterations for r in ref] == [r.iterations for r in new] or precision == "float32"


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["linear", "nonlinear", "vlm"])
def test_gpu_single_solve_equals_cpu(gpu_device, kind):
    solver = {"linear": vt.LinearLLTSolver, "nonlinear": vt.NonlinearLLTSolver, "vlm": vt.VortexLatticeSolver}[kind]()
    ac = _aircraft(True, _polar() if kind == "nonlinear" else None)
    st = vt.SolverSettings(solver_type=kind, n_panels=20, n_chord=3 if kind == "vlm" else None)
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(5.0))
    gpu.set_device("cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = solver.solve(ac, cond, st)
        gpu.set_device("gpu")
        gpu.set_precision("float64")
        new = solver.solve(ac, cond, st)
    assert new.details["device"] == "gpu"
    _assert_close([ref], [new], TOL["float64"])


@pytest.mark.gpu
def test_gpu_batch_is_split_into_chunks(gpu_device, monkeypatch):
    from ventorum.gpu import engine

    ac = _aircraft(False)
    st = vt.SolverSettings(solver_type="linear", n_panels=16)
    alphas = np.radians(np.linspace(-4.0, 12.0, 11))
    ref = _sweep(vt.LinearLLTSolver(), ac, st, alphas, "gpu", "float64")
    monkeypatch.setattr(engine, "CHUNK_BYTES", 1)   # one case per chunk
    new = _sweep(vt.LinearLLTSolver(), ac, st, alphas, "gpu", "float64")
    _assert_close(ref, new, 1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("min_n", [0, 128])
def test_gpu_batch_solve_equals_a_direct_solve(gpu_device, monkeypatch, dtype, min_n):
    import torch

    from ventorum.gpu import engine
    from ventorum.gpu.engine import kernels

    # min_n 0: the iterative solve (reference inverse and defect correction);
    # 128: the direct solve of small systems.
    monkeypatch.setattr(engine, "REF_MIN_N", min_n)
    rng = np.random.default_rng(0)
    n, K = 40, 24
    base = rng.normal(size=(n, n)) + n * np.eye(n)
    M = np.stack([base + 0.05 * k / K * rng.normal(size=(n, n)) for k in range(K)]).astype(dtype)
    diag = n + rng.random((K, n))
    b = rng.normal(size=(K, n))
    MT = torch.as_tensor(np.ascontiguousarray(M.transpose(0, 2, 1)), device="cuda")
    for d in (None, diag):
        x = engine.batched_solve(MT, torch.as_tensor(b, device="cuda"),
                                 diag64=None if d is None else torch.as_tensor(d, device="cuda"),
                                 kern=kernels(dtype)).cpu().numpy()
        A = M.astype(float) if d is None else d[:, :, None] * np.eye(n) - M.astype(float)
        ref = np.linalg.solve(A, b[..., None])[..., 0]
        tol = 1e-12 if dtype == "float64" else 1e-9
        assert np.max(np.abs(x - ref)) <= tol * np.max(np.abs(ref))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("singular", [4, 1])
def test_gpu_batch_solve_raises_for_a_singular_case(gpu_device, dtype, singular):
    """A singular case raises LinAlgError (a singular reference formerly gave NaN in all cases, without an error).

    Case 4 is the reference of the one group of 8 cases: its float32
    inverse is not finite, so the preconditioner of the group was NaN and
    the acceptance test ``residual > limit`` did not find the NaN residuals.
    """
    import torch

    from ventorum.gpu import engine
    from ventorum.gpu.engine import kernels

    rng = np.random.default_rng(1)
    n, K = 200, 8
    assert n > engine.REF_MIN_N and K >= engine.REF_MIN_BATCH
    base = rng.normal(size=(n, n)) + n * np.eye(n)
    M = np.stack([base + 0.05 * rng.normal(size=(n, n)) for _ in range(K)])
    b = rng.normal(size=(K, n))
    # The reference solution uses the matrices rounded to the type of the solve.
    good = np.linalg.solve(M.astype(dtype).astype(float), b[..., None])[..., 0]
    M[singular, :, 0] = 0.0
    M[singular, 0, :] = 0.0
    MT = torch.as_tensor(np.ascontiguousarray(M.astype(dtype).transpose(0, 2, 1)), device="cuda")
    with pytest.raises(torch.linalg.LinAlgError):
        engine.batched_solve(MT, torch.as_tensor(b, device="cuda"), kern=kernels(dtype))
    # Without the singular case, the other cases give the direct solution.
    keep = [k for k in range(K) if k != singular][:4]
    x = engine.batched_solve(MT[keep].contiguous(), torch.as_tensor(b[keep], device="cuda"),
                             kern=kernels(dtype)).cpu().numpy()
    tol = 1e-12 if dtype == "float64" else 1e-9
    assert np.max(np.abs(x - good[keep])) <= tol * np.max(np.abs(good[keep]))


@pytest.mark.gpu
def test_gpu_float32_direct_solve_raises_for_a_singular_case(gpu_device):
    """The float32 LU of a large system checks its pivots (a zero pivot formerly gave NaN without an error)."""
    import torch

    from ventorum.gpu import engine
    from ventorum.gpu.engine import kernels

    rng = np.random.default_rng(2)
    n = engine.DIRECT64_MAX_N + 8
    A = rng.normal(size=(2, n, n)) + n * np.eye(n)
    b = rng.normal(size=(2, n))
    good = np.linalg.solve(A.astype("float32").astype(float), b[..., None])[..., 0]
    MT = torch.as_tensor(np.ascontiguousarray(A.astype("float32").transpose(0, 2, 1)), device="cuda")
    x = engine._direct(MT, torch.as_tensor(b, device="cuda"), None, kernels("float32")).cpu().numpy()
    assert np.max(np.abs(x - good)) <= 1e-9 * np.max(np.abs(good))
    A[1, :, 0] = 0.0
    A[1, 0, :] = 0.0
    MT = torch.as_tensor(np.ascontiguousarray(A.astype("float32").transpose(0, 2, 1)), device="cuda")
    with pytest.raises(torch.linalg.LinAlgError):
        engine._direct(MT, torch.as_tensor(b, device="cuda"), None, kernels("float32"))


@pytest.mark.gpu
def test_gpu_float32_direct_solve_deferred_check(gpu_device):
    """With the deferred check, the float32 LU marks the singular case and does not raise; without it, it raises."""
    import torch

    from ventorum.gpu import engine
    from ventorum.gpu.engine import kernels

    rng = np.random.default_rng(3)
    n = engine.DIRECT64_MAX_N + 8
    A = rng.normal(size=(2, n, n)) + n * np.eye(n)
    b = torch.as_tensor(rng.normal(size=(2, n)), device="cuda")
    MT = torch.as_tensor(np.ascontiguousarray(A.astype("float32").transpose(0, 2, 1)), device="cuda")
    x_now = engine._direct(MT, b, None, kernels("float32"))
    pending: list = []
    with engine.deferred_direct_checks(pending):
        x_held = engine._direct(MT, b, None, kernels("float32"))
    assert engine._DEFERRED_DIRECT.get() is None
    assert len(pending) == 1 and not engine.any_deferred_bad(pending)
    assert torch.equal(x_now, x_held)
    A[1, :, 0] = 0.0
    A[1, 0, :] = 0.0
    MT = torch.as_tensor(np.ascontiguousarray(A.astype("float32").transpose(0, 2, 1)), device="cuda")
    pending = []
    with engine.deferred_direct_checks(pending):
        engine._direct(MT, b, None, kernels("float32"))
    assert engine.any_deferred_bad(pending)
    assert pending[0].cpu().tolist() == [False, True]
    with pytest.raises(torch.linalg.LinAlgError):
        engine._direct(MT, b, None, kernels("float32"))


@pytest.mark.gpu
def test_gpu_vlm_solves_again_after_a_deferred_bad_case(gpu_device, monkeypatch):
    """When a deferred check marks a bad case, the VLM solves again with the check and gives the same result."""
    from ventorum.gpu import engine

    wing = vt.LiftingSurface(name="defer_probe", semi_span=5.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.25), vt.WingSection(y_frac=1.0, chord=1.25)])
    st = vt.SolverSettings(solver_type="vlm", n_panels=125, n_chord=8)
    ref = vt.analyze(wing, alpha_deg=4.0, settings=st)
    calls = []
    real = engine.vlm_solve

    def counting(*args, **kwargs):
        calls.append(engine._DEFERRED_DIRECT.get() is not None)
        return real(*args, **kwargs)

    monkeypatch.setattr(engine, "vlm_solve", counting)
    monkeypatch.setattr(engine, "any_deferred_bad", lambda pending: True)
    again = vt.analyze(wing, alpha_deg=4.0, settings=st)
    assert calls == [True, False]
    assert again.totals.CL == ref.totals.CL
    assert again.totals.CDi == ref.totals.CDi
    for a, b in zip(again.spanwise, ref.spanwise):
        assert np.array_equal(a.gamma, b.gamma)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["linear", "nonlinear", "vlm"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_gpu_iterative_solves_equal_cpu(gpu_device, monkeypatch, kind, precision):
    from ventorum.gpu import engine

    monkeypatch.setattr(engine, "REF_MIN_N", 0)   # the iterative solve also for small systems
    solver = {"linear": vt.LinearLLTSolver, "nonlinear": vt.NonlinearLLTSolver, "vlm": vt.VortexLatticeSolver}[kind]()
    ac = _aircraft(True, _polar() if kind == "nonlinear" else None)
    st = vt.SolverSettings(solver_type=kind, n_panels=20, n_chord=3 if kind == "vlm" else None, tolerance=1e-9)
    alphas = np.radians(np.linspace(-4.0, 12.0, 9))
    ref = _sweep(solver, ac, st, alphas, "cpu")
    new = _sweep(solver, ac, st, alphas, "gpu", precision)
    _assert_close(ref, new, max(TOL[precision], 1e-8))


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["linear", "nonlinear"])
def test_gpu_polars_follow_a_change_of_the_airfoils(gpu_device, kind):
    # The GPU keeps the polars of a lattice; a change of an airfoil (on the
    # same lattice object) must reach the next solve, as on the CPU.
    solver = {"linear": vt.LinearLLTSolver, "nonlinear": vt.NonlinearLLTSolver}[kind]()
    lin = vt.LinearAirfoil(Cd0=0.008, Cm0=-0.04)
    tab = _polar()
    ac = _aircraft(False, tab if kind == "nonlinear" else lin)
    st = vt.SolverSettings(solver_type=kind, n_panels=12)
    conds = [vt.FlightCondition(V_inf=25.0, alpha=np.radians(a)) for a in (0.0, 4.0, 8.0)]
    lattice = solver.build(ac, st, conds[0])
    ac.compute_reference_values()

    def batch(device):
        gpu.set_device(device)
        gpu.set_precision("float64")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return solver.solve_batch(lattice, conds, st, ac.S_ref, ac.b_ref, ac.c_ref)

    _assert_close(batch("cpu"), batch("gpu"), TOL["float64"])
    if kind == "linear":
        lin.Cd0 = 0.02
        lin.Cm0 = -0.08
    else:
        tab.Cd_data = tab.Cd_data * 1.5
        tab.Cm_data = tab.Cm_data - 0.03
    ref, new = batch("cpu"), batch("gpu")
    _assert_close(ref, new, TOL["float64"])
    assert ref[1].totals.CD_total == pytest.approx(new[1].totals.CD_total, rel=1e-11)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_gpu_ground_effect_sweep_equals_cpu(gpu_device, precision):
    from ventorum.ground_effect import GroundEffectSweep

    wing = vt.LiftingSurface(name="wing", semi_span=3.0, sections=[vt.WingSection(y_frac=0.0, chord=1.0),
                                                                   vt.WingSection(y_frac=1.0, chord=0.7)])
    st = vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=4)
    heights = [0.15, 0.4, 1.0]
    out = {}
    for device in ("cpu", "gpu"):
        gpu.set_device(device)
        gpu.set_precision(precision)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[device] = GroundEffectSweep(wing, settings=st).run_sweep(
                heights, alphas_deg=[-2.0, 4.0, 9.0], phis_deg=[0.0, 3.0], V_inf=30.0, height_ref="min")
    ref, new = out["cpu"], out["gpu"]
    assert np.array_equal(ref.is_strike, new.is_strike)
    tol = TOL[precision]
    for name in ("CL", "CDi", "Cm", "Cl", "Cn", "CY"):
        a, b = getattr(ref, name), getattr(new, name)
        ok = np.isfinite(a)
        assert np.array_equal(ok, np.isfinite(b))
        assert np.max(np.abs(a[ok] - b[ok])) <= tol * max(np.max(np.abs(ref.CL[ok])), 1e-3), name
    assert all(r.solver_result.details.get("device") == "gpu" for r in new.results if r is not None)


@pytest.mark.gpu
def test_no_nonwritable_warning(gpu_device):
    """The first GPU solve gives no torch warning about read-only arrays (review round 5, C4)."""
    gpu.set_device("gpu")
    wing = vt.LiftingSurface(semi_span=5.0, sections=[vt.WingSection(y_frac=0.0, chord=1.0),
                                                      vt.WingSection(y_frac=1.0, chord=0.5)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for solver in ("vlm", "linear", "nonlinear"):
            for h in (None, 2.0):
                cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=h)
                r = vt.analyze(wing.clone(), cond, vt.SolverSettings(solver_type=solver, n_panels=24))
                assert r.details.get("device") == "gpu"
    assert not [w for w in caught if "not writable" in str(w.message)]


def _line_points(rng) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return two horseshoes (a, b, a_te, b_te) and points on and near the extended lines of their legs.

    The first horseshoe has axis-aligned legs, so the points on the extended
    lines are exactly collinear. The second horseshoe is swept and has
    dihedral (the points are collinear to round-off). The points are before
    and after each finite leg, behind the start points of the wake legs
    (wake direction +x), on the end points, and at small distances from the
    lines.
    """
    a = np.array([[0.25, -0.5, 0.0], [0.4, 0.6, 0.05]])
    b = np.array([[0.25, 0.5, 0.0], [0.7, 1.6, 0.15]])
    a_te = a + np.array([[1.0, 0.0, 0.0], [0.8, 0.0, 0.0]])
    b_te = b + np.array([[1.0, 0.0, 0.0], [0.7, 0.0, 0.0]])
    pts = []
    for s in range(2):
        for p0, p1 in ((a[s], b[s]), (a_te[s], a[s]), (b[s], b_te[s])):
            for t in (-0.75, -0.01, -1e-4, 0.0, 1.0, 1.0 + 1e-4, 1.01, 1.6):
                pts.append(p0 + t * (p1 - p0))
        for p0 in (a_te[s], b_te[s]):
            for t in (1e-4, 0.02, 0.3, 2.0):
                pts.append(p0 - t * np.array([1.0, 0.0, 0.0]))
    pts = np.array(pts)
    near = pts + rng.normal(size=pts.shape) * np.array([1e-4, 1e-2, 0.1])[rng.integers(0, 3, len(pts))][:, None]
    return a, b, a_te, b_te, np.vstack([pts, near])


def _np_horseshoes(P, a, b, a_te, b_te, d, rc):
    """Velocity (m, n, 3) of unit horseshoes from the numpy reference kernels."""
    from ventorum.aero.vortex import ray_velocity, segment_velocity

    dd = np.broadcast_to(d, a.shape)
    return (segment_velocity(P, a, b, rc) + segment_velocity(P, a_te, a, rc) + segment_velocity(P, b, b_te, rc)
            + ray_velocity(P, b_te, dd, rc) - ray_velocity(P, a_te, dd, rc))


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("ground", [False, True])
def test_gpu_kernels_equal_numpy_on_the_extended_leg_lines(precision, ground):
    """The Warp horseshoe kernels equal the numpy reference on and near the extended lines of the legs.

    The core acts on the distance to the finite filament: outside a leg the
    kernels use the exact law times D^2 / (D^2 + rc^2). The points lie on
    the extended lines of the finite legs (exactly collinear included) and
    behind the start points of the wake legs; the ground images are the
    images of the same horseshoes.
    """
    _need_gpu()
    import torch

    from ventorum.gpu import engine
    from ventorum.gpu.engine import kernels

    rng = np.random.default_rng(11)
    a, b, a_te, b_te, P = _line_points(rng)
    n, m = a.shape[0], P.shape[0]
    rc = np.array([0.02, 0.05])
    D = np.array([[1.0, 0.0, 0.0], [np.cos(0.08), 0.0, np.sin(0.08)]])
    K = D.shape[0]
    gk = np.array([0.0, 0.0, 1.0])
    go = -0.7
    k = kernels(precision)
    T = engine.torch_dtype(precision)
    t = {"A": engine._f64(a), "B": engine._f64(b), "ATE": engine._f64(a_te), "BTE": engine._f64(b_te),
         "r0b": engine._f64(b - a).to(T).contiguous(), "r0a": engine._f64(a - a_te).to(T).contiguous(),
         "r0t": engine._f64(b_te - b).to(T).contiguous(), "rc2": engine._f64(rc ** 2).to(T).contiguous(),
         "group": engine._i32(np.zeros(n))}
    t["Ah"], t["Al"] = engine.split2(t["A"])
    src = k.Sources()
    for name in ("A", "B", "ATE", "BTE"):
        setattr(src, name, engine.view(t[name], engine.wp.vec3d))
    src.Ah = engine.view(t["Ah"], engine.wp.vec3f)
    src.Al = engine.view(t["Al"], engine.wp.vec3f)
    for name in ("r0b", "r0a", "r0t"):
        setattr(src, name, engine.view(t[name], k.vec))
    src.rc2 = engine.view(t["rc2"], k.T)
    src.group = engine.view(t["group"], engine.wp.int32)
    dl = SimpleNamespace(k=k, T=T, precision=precision, n_panels=n, t=t, sources=src)
    pts = engine.PointSet(dl, P, None, np.zeros(m), np.zeros(m), 0)
    GK = engine._f64(np.tile(gk, (K, 1)) if ground else np.zeros((K, 3)))
    GO = engine._f64(np.full(K, go) if ground else np.zeros(K))
    cs = engine.CaseData(dl, engine._f64(D), [object()] * K if ground else [None] * K, GK=GK, GO=GO)
    src_of = engine._i32(np.arange(n).reshape(n, 1))
    vT = torch.zeros((K, n, m, 3), dtype=T, device=engine._dev())
    nT = torch.zeros((K, n, m), dtype=T, device=engine._dev())
    dummy = torch.zeros((1, 1, 3), dtype=T, device=engine._dev())
    engine.launch(k.tensors[0], (K, n, m), [src, pts.struct, cs.struct(pts), engine.view(src_of, engine.wp.int32),
                                           engine.view(dummy, k.vec), 1, engine.view(vT, k.vec),
                                           engine.view(nT, k.T)])
    got = vT.double().cpu().numpy().transpose(0, 2, 1, 3)
    tol = TOL[precision]
    for kk in range(K):
        want = _np_horseshoes(P, a, b, a_te, b_te, D[kk], rc)
        if ground:
            def mirror(x):
                return x - 2.0 * ((x @ gk) - go)[:, None] * gk

            dm = D[kk] - 2.0 * (D[kk] @ gk) * gk
            want = want - _np_horseshoes(P, mirror(a), mirror(b), mirror(a_te), mirror(b_te), dm, rc)
        assert np.all(np.isfinite(got[kk]))
        scale = float(np.max(np.abs(want)))
        err = float(np.max(np.abs(got[kk] - want)))
        assert err <= tol * scale, (precision, ground, kk, err / scale)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("mach", [0.3, 0.6])
@pytest.mark.parametrize("beta", [0.0, np.radians(3.0)])
def test_gpu_mach_parity_single_case(gpu_device, precision, mach, beta):
    """Parity test of the VLM GPU pipeline with Mach against the CPU."""
    solver = vt.VortexLatticeSolver()
    ac = _aircraft(tail=True)
    st = vt.SolverSettings(solver_type="vlm", n_panels=20, n_chord=2)
    cond = vt.FlightCondition(V_inf=50.0, alpha=np.radians(4.0), beta=beta, mach=mach)
    gpu.set_device("cpu")
    ref = [solver.solve(ac, cond, st)]
    gpu.set_device("gpu")
    gpu.set_precision(precision)
    new = [solver.solve(ac, cond, st)]
    _assert_close(ref, new, TOL[precision])


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_gpu_mach_parity_mixed_sweep(gpu_device, precision):
    """Parity test of a 33-case sweep with mixed Mach numbers on the GPU."""
    solver = vt.VortexLatticeSolver()
    ac = _aircraft(tail=True)
    st = vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=2)
    machs = [0.0, 0.3, 0.6]
    alphas = np.radians(np.linspace(-2.0, 6.0, 33))
    conditions = []
    for i, a in enumerate(alphas):
        m = machs[i % len(machs)]
        b = np.radians(3.0) if i % 2 == 1 else 0.0
        conditions.append(vt.FlightCondition(V_inf=45.0 + i, alpha=a, beta=b, mach=m))
    assert len(conditions) == 33

    lattice = solver.build(ac, st, conditions[0])
    ac.compute_reference_values()

    def run_solve(device):
        gpu.set_device(device)
        gpu.set_precision(precision)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return solver.solve_batch(lattice, conditions, st, ac.S_ref, ac.b_ref, ac.c_ref)

    ref = run_solve("cpu")
    new = run_solve("gpu")
    _assert_close(ref, new, TOL[precision])


@pytest.mark.gpu
def test_mach_device_lattice_cache_keeps_one_entry():
    """A Mach sweep over many angles keeps one stretched GPU lattice per precision (no growth)."""
    from ventorum import gpu

    if not gpu.available():
        pytest.skip("no GPU")
    pytest.importorskip("warp")
    import ventorum as vt
    from ventorum.gpu import engine

    wing = vt.LiftingSurface(name="W", semi_span=4.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)])
    ac = vt.Aircraft(surfaces=[wing])
    solver = vt.VortexLatticeSolver()
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=2)
    lat = solver.build(ac, st, vt.FlightCondition(V_inf=40.0))
    for a in (1.0, 2.0, 3.0):
        mt = engine.MachTransform(0.5, np.radians(a), 0.0)
        dl = engine.device_lattice(lat, "float64", mach_transform=mt)
        assert engine.device_lattice(lat, "float64", mach_transform=mt) is dl
    keys = [k for k in lat.geom_cache if isinstance(k, tuple) and k and k[0] == "gpu_lattice_mach"]
    assert len(keys) == 1


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("solver_type, n_chord", [("vlm", 4), ("linear", None)])
@pytest.mark.parametrize("h", [None, 1.5])
def test_gpu_kernel_set_without_leg_nodes_agrees_bit_for_bit(gpu_device, monkeypatch, precision, solver_type,
                                                             n_chord, h):
    """A lattice without leg nodes gets the same bits from the kernel set without the node code as from the full set."""
    from ventorum.gpu import engine

    wing = vt.LiftingSurface(name="kernel_set_probe", semi_span=4.0, dihedral=0.05, sections=[
        vt.WingSection(y_frac=0.0, chord=1.2), vt.WingSection(y_frac=1.0, chord=0.6)])
    st = vt.SolverSettings(solver_type=solver_type, n_panels=24, n_chord=n_chord)
    gpu.set_device("gpu")
    gpu.set_precision(precision)
    alphas = np.array([-2.0, 3.0, 8.0])

    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = []
            for a in alphas:
                cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(a), h=h)
                out.append(vt.analyze(wing, condition=cond, settings=st))
            return out

    used = []
    real = engine.kernels

    def spy(precision, kinks=True):
        used.append(kinks)
        return real(precision, kinks)

    monkeypatch.setattr(engine, "kernels", spy)
    straight = run()
    assert used and not any(used)

    def drop_device_lattices(results):
        # The GPU data of a lattice is cached on it: drop it, so the next run builds it with the other set.
        for r in results:
            cache = r.details["lattice"].geom_cache
            for key in [k for k in cache if isinstance(k, tuple) and k and k[0] == "gpu_lattice"]:
                del cache[key]

    drop_device_lattices(straight)
    monkeypatch.setattr(engine, "kernels", lambda precision, kinks=True: used.append("full") or real(precision, True))
    full = run()
    assert "full" in used
    drop_device_lattices(full)
    for a, b in zip(straight, full):
        assert a.totals.CL == b.totals.CL
        assert a.totals.CDi == b.totals.CDi
        assert a.totals.Cm == b.totals.Cm
        for sa, sb in zip(a.spanwise, b.spanwise):
            assert np.array_equal(sa.gamma, sb.gamma)
            assert np.array_equal(sa.Cl, sb.Cl)


@pytest.mark.gpu
def test_gpu_lattice_with_leg_nodes_gets_the_full_kernel_set(gpu_device):
    """A deflected chordwise flap gives leg nodes: its device lattice uses the kernel set with the node code."""
    from ventorum.gpu import engine
    from ventorum.gpu.engine import kernels

    flap = vt.LiftingSurface(name="kink_probe", semi_span=4.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)],
        controls=[vt.ControlSurface(name="flap", eta_start=0.2, eta_end=0.7, hinge_x_c=0.75, deflection=0.15,
                                    symmetric=True)])
    clean = vt.LiftingSurface(name="straight_probe", semi_span=4.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)])
    gpu.set_device("gpu")
    st = vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lat_flap = vt.analyze(flap, alpha_deg=2.0, settings=st).details["lattice"]
        lat_clean = vt.analyze(clean, alpha_deg=2.0, settings=st).details["lattice"]
    prec = gpu.get_precision() if gpu.get_precision() in ("float32", "float64") else "float32"
    assert engine.device_lattice(lat_flap, prec).k is kernels(prec, True)
    assert engine.device_lattice(lat_clean, prec).k is kernels(prec, False)


@pytest.mark.gpu
@pytest.mark.parametrize("aileron_deg, beta_deg, dihedral_deg", [(2.0, 0.0, 0.0), (-2.0, 3.0, 0.0),
                                                                 (2.0, 3.0, 5.0), (None, 3.0, 5.0)])
def test_gpu_leg_forces_equal_cpu(gpu_device, aileron_deg, beta_deg, dihedral_deg):
    """The GPU loads of the legs equal the CPU loads in float64: lateral totals and strip forces.

    The GPU pipeline computes the leg forces in its own kernel, not with
    :func:`ventorum.aero.loads.compute_loads_batch`. The cases have an
    aileron (leg nodes and the edge rules of the legs), sideslip and
    dihedral. The test compares ``CY``, ``Cl``, ``Cn`` and the drag of
    each strip, the part of the strip force [N] along the free stream.
    """
    from ventorum.aero.system import freestream_direction

    controls = []
    if aileron_deg is not None:
        controls.append(vt.ControlSurface(name="aileron", eta_start=0.6, eta_end=1.0, hinge_x_c=0.75,
                                          deflection=np.radians(aileron_deg), symmetric=False))
    wing = vt.LiftingSurface(name="wing", semi_span=4.0, dihedral=np.radians(dihedral_deg), controls=controls,
                             sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)])
    ac = vt.Aircraft(name="leg_force_probe", surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
    ac.compute_reference_values()
    st = vt.SolverSettings(solver_type="vlm", n_panels=24, n_chord=8, spacing="cosine")
    gpu.set_precision("float64")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gpu.set_device("cpu")
        ref = vt.VortexLatticeSolver().solve_sweep(
            ac, vt.FlightCondition(V_inf=30.0, beta=np.radians(beta_deg)), st, np.radians([0.0, 3.0, 6.0]))
        gpu.set_device("gpu")
        new = vt.VortexLatticeSolver().solve_sweep(
            ac, vt.FlightCondition(V_inf=30.0, beta=np.radians(beta_deg)), st, np.radians([0.0, 3.0, 6.0]))
    tol = TOL["float64"]
    for r, s in zip(ref, new):
        assert s.details["device"] == "gpu"
        assert (r.details["lattice"].a_kink is not None) == (aileron_deg is not None)
        cl_scale = max(abs(r.totals.CL), 1e-3)
        for name in ("CL", "CY", "Cl", "Cn", "CDi_nearfield", "CDi"):
            a, b = getattr(r.totals, name), getattr(s.totals, name)
            assert abs(a - b) <= tol * max(abs(a), cl_scale), (name, a, b)
        d = freestream_direction(r.condition.alpha, r.condition.beta)
        f_ref, f_new = r.details["loads"].strip_force, s.details["loads"].strip_force
        assert np.max(np.abs(f_ref - f_new)) <= tol * np.max(np.abs(f_ref))
        drag_ref, drag_new = f_ref @ d, f_new @ d
        assert np.max(np.abs(drag_ref - drag_new)) <= tol * np.max(np.abs(drag_ref))
