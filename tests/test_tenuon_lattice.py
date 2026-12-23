# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU tests of the Tenuon lattice kernels (influence, tensor, induced, Trefftz).

These tests need a CUDA GPU and the Tenuon package built with CUDA and
cuSOLVER. CI has no Tenuon, so they skip with the capability reason there.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.gpu import tenuon_parity as gtp
from ventorum.gpu import tenuon_support as ts
from ventorum.hardware import profile as profile_mod
from ventorum.utils.tenuon_parity_store import ventorum_version

TOL = {"float64": 1.0e-11, "float32": 2.0e-5}


def _aircraft(tail: bool = True):
    af = vt.LinearAirfoil(Cd0=0.008, Cm0=-0.04)
    surfaces = [vt.LiftingSurface(name="wing", semi_span=5.0, sweep_le=np.radians(2.0),
                                  sections=[vt.WingSection(y_frac=0.0, chord=1.25, airfoil=af),
                                            vt.WingSection(y_frac=1.0, chord=0.9, airfoil=af,
                                                           twist=np.radians(-2.0))])]
    if tail:
        surfaces.append(vt.LiftingSurface(name="tail", semi_span=1.5, position=np.array([3.5, 0.0, 0.5]),
                                          sections=[vt.WingSection(y_frac=0.0, chord=0.6, airfoil=af),
                                                    vt.WingSection(y_frac=1.0, chord=0.4, airfoil=af)]))
    return vt.Aircraft(surfaces=surfaces)


def _need_tenuon():
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    ok, reason = gpu.tenuon_available()
    if not ok:
        pytest.skip(f"Tenuon is not available: {reason}")


@pytest.fixture
def tenuon_gpu(monkeypatch):
    """Select the Tenuon kernel backend with a valid record for this capability set (test only)."""
    _need_tenuon()
    meta = ts.tenuon_metadata()
    families = {name: True for name in ("lattice", "trefftz", "vjp", "panel3d", "panel2d", "bodies", "dense")}
    record = {"parity": "ok", "version": meta["version"], "gpu": meta["gpu"],
              "capabilities": meta["capabilities"], "tolerances": {"float64": TOL["float64"]},
              "worst": {}, "families": families, "errors": [],
              "ventorum_version": ventorum_version(), "check_suite": gtp.CHECK_SUITE_VERSION}
    real = profile_mod.tuned_setting

    def fake(*keys, default=None):
        if keys == ("gpu", "tenuon"):
            return record
        return real(*keys, default=default)

    monkeypatch.setattr(profile_mod, "tuned_setting", fake)
    old_dev, old_prec, old_k = gpu.get_device(), gpu._precision, gpu.get_kernel_backend()
    monkeypatch.setattr(gpu, "_kernels", old_k)
    monkeypatch.setattr(gpu, "_device", old_dev)
    monkeypatch.setattr(gpu, "_precision", old_prec)
    gpu.set_kernel_backend("tenuon")
    gpu.set_precision("float64")
    yield


def _fallback() -> str:
    return "warp" if gpu.warp_available() else "torch"


def _assert_close(ref, new, tol):
    cl_scale = max(float(np.max(np.abs([r.totals.CL for r in ref]))), 1e-3)
    for name in ("CL", "CDi", "Cm", "CY", "Cl", "Cn", "CDi_nearfield", "CD_total"):
        a = np.array([getattr(r.totals, name) or 0.0 for r in ref])
        b = np.array([getattr(r.totals, name) or 0.0 for r in new])
        scale = max(float(np.max(np.abs(a))), cl_scale if name not in ("CDi", "CD_total") else 1e-3)
        assert np.max(np.abs(a - b)) <= tol * scale, (name, np.max(np.abs(a - b)) / scale)
    ga = np.concatenate([r.details["gamma"] for r in ref])
    gb = np.concatenate([r.details["gamma"] for r in new])
    assert np.max(np.abs(ga - gb)) <= 20 * tol * np.max(np.abs(ga))


def _sweep(solver, ac, st, alphas, device, precision, h):
    gpu.set_device(device)
    gpu.set_precision(precision)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solver.solve_sweep(ac, vt.FlightCondition(V_inf=25.0, h=h), st, alphas)


@pytest.mark.gpu
@pytest.mark.parametrize("solver_type", ["vlm", "linear"])
@pytest.mark.parametrize("h", [None, 8.0])
def test_tenuon_lattice_matches_cpu_float64(tenuon_gpu, solver_type, h):
    """VLM and linear lifting line in float64 agree with the CPU to round-off, free and in ground effect."""
    ac = _aircraft(True)
    st = vt.SolverSettings(solver_type=solver_type, n_panels=8, n_chord=2 if solver_type == "vlm" else 1)
    solver = {"vlm": vt.VortexLatticeSolver, "linear": vt.LinearLLTSolver}[solver_type]()
    alphas = np.radians([2.0, 6.0])
    ref = _sweep(solver, ac, st, alphas, "cpu", "float64", h)
    new = _sweep(solver, ac, st, alphas, "gpu", "float64", h)
    fallback = _fallback()
    expected = {
        "vlm": {"influence": "tenuon", "induced": "tenuon", "trefftz": "tenuon",
                "loads": fallback, "dense_solve": "torch"},
        "linear": {"tensor": "tenuon", "trefftz": "tenuon", "loads": fallback, "dense_solve": "torch"},
    }[solver_type]
    for r in new:
        assert r.details["device"] == "gpu"
        assert r.details["dispatch"]["backends"] == expected
    _assert_close(ref, new, TOL["float64"])


@pytest.mark.gpu
def test_tenuon_lattice_without_symmetry_matches_cpu(tenuon_gpu):
    """A vortex lattice without symmetry uses the full unknown map on Tenuon and matches the CPU."""
    ac = _aircraft(True)
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=2, use_symmetry=False)
    solver = vt.VortexLatticeSolver()
    alphas = np.radians([3.0, 7.0])
    ref = _sweep(solver, ac, st, alphas, "cpu", "float64", None)
    new = _sweep(solver, ac, st, alphas, "gpu", "float64", None)
    for r in new:
        assert r.details["dispatch"]["backends"]["influence"] == "tenuon"
    _assert_close(ref, new, TOL["float64"])


@pytest.mark.gpu
def test_tenuon_lattice_gpu_data_counts_and_releases(tenuon_gpu):
    """The Tenuon source tables are part of the cached lattice GPU bytes and leave with gpu.release()."""
    from ventorum.geometry import lattice_cache

    # Earlier tests can leave other GPU data (panel solvers, ring nodes) that release() counts too.
    gpu.release()
    lattice_cache.clear()
    try:
        ac = _aircraft(False)
        st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=2)
        _sweep(vt.VortexLatticeSolver(), ac, st, np.radians([2.0]), "gpu", "float64", None)
        caches = []
        for lat in lattice_cache.entries():
            for key, value in lat.geom_cache.items():
                if key[0] in ("gpu_lattice", "gpu_lattice_mach"):
                    caches.append(value[1] if isinstance(value, tuple) else value)
        assert any("tenuon_vertices" in getattr(dl, "_cache", {}) for dl in caches)
        held = gpu.cache_bytes()
        assert held > 0
        assert gpu.release() == held
        assert gpu.cache_bytes() == 0
    finally:
        gpu.release()
        lattice_cache.clear()


@pytest.mark.gpu
def test_tenuon_float32_lattice_uses_the_fallback(tenuon_gpu):
    """Tenuon has no float32 lattice kernels: float32 lattice solves stay on the fallback backend."""
    ac = _aircraft(False)
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=2)
    solver = vt.VortexLatticeSolver()
    alphas = np.radians([2.0, 6.0])
    ref = _sweep(solver, ac, st, alphas, "cpu", "float64", None)
    new = _sweep(solver, ac, st, alphas, "gpu", "float32", None)
    fallback = _fallback()
    expected = {"influence": fallback, "induced": fallback, "trefftz": fallback,
                "loads": fallback, "dense_solve": "torch"}
    for r in new:
        assert r.details["dispatch"]["backends"] == expected
    _assert_close(ref, new, TOL["float32"])


@pytest.mark.gpu
def test_dense_solve_record_names_tenuon_when_its_lu_solved_the_newton_steps(tenuon_gpu, monkeypatch):
    """The record names the dense solver that ran: Tenuon DenseLU for the Newton steps, PyTorch otherwise."""
    from ventorum.gpu import linalg_tenuon

    calls = []
    real = linalg_tenuon.solve

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(linalg_tenuon, "solve", counted)
    ac = _aircraft(False)
    alphas = np.radians([2.0, 6.0])
    solvers = {"nonlinear": vt.NonlinearLLTSolver, "linear": vt.LinearLLTSolver}
    for selection in ("tenuon", "auto"):
        gpu.set_kernel_backend(selection)
        for solver_type, solver in solvers.items():
            for precision in ("float64", "float32"):
                calls.clear()
                st = vt.SolverSettings(solver_type=solver_type, n_panels=8)
                res = _sweep(solver(), ac, st, alphas, "gpu", precision, None)
                ran = len(calls) > 0
                # Newton steps use the Tenuon LU in both precisions; the small linear systems use PyTorch.
                assert ran is (selection == "tenuon" and solver_type == "nonlinear"), (selection, solver_type, precision)
                for r in res:
                    assert r.details["device"] == "gpu"
                    assert r.details["dispatch"]["backends"]["dense_solve"] == ("tenuon" if ran else "torch")


@pytest.mark.gpu
@pytest.mark.parametrize("h", [None, 8.0])
def test_tuned_tenuon_choice_keeps_the_pytorch_lu_of_the_newton_steps(tenuon_gpu, monkeypatch, h):
    """A tuned float64 choice runs the lattice kernels on Tenuon and every dense LU on PyTorch; the record says so."""
    torch = pytest.importorskip("torch")
    from tenuon import ops as tops

    from ventorum.gpu import engine

    record_lookup = profile_mod.tuned_setting

    def tuned(*keys, default=None):
        if keys == ("gpu", "kernels"):
            return {"float32": "warp", "float64": "tenuon"}
        return record_lookup(*keys, default=default)

    monkeypatch.setattr(profile_mod, "tuned_setting", tuned)
    factorized = []

    class CountingLU(tops.DenseLU):
        def factorize(self, *args, **kwargs):
            factorized.append(1)
            return super().factorize(*args, **kwargs)

    monkeypatch.setattr(tops, "DenseLU", CountingLU)
    ac = _aircraft(False)
    alphas = np.radians([2.0, 6.0, 10.0])
    st = vt.SolverSettings(solver_type="nonlinear", n_panels=12)
    ref = _sweep(vt.NonlinearLLTSolver(), ac, st, alphas, "cpu", "float64", h)
    results = {}
    for selection in ("auto", "tenuon"):
        gpu.set_kernel_backend(selection)
        gpu.set_precision("float64")
        assert gpu.kernel_backend("lattice") == "tenuon"
        factorized.clear()
        results[selection] = _sweep(vt.NonlinearLLTSolver(), ac, st, alphas, "gpu", "float64", h)
        manual = selection == "tenuon"
        assert bool(factorized) is manual
        for r in results[selection]:
            backends = r.details["dispatch"]["backends"]
            assert backends["tensor"] == backends["trefftz"] == "tenuon"
            assert backends["dense_solve"] == ("tenuon" if manual else "torch")
        _assert_close(ref, results[selection], TOL["float64"])
    # The solve of one Newton step with the tuned choice has the bits of the PyTorch path.
    gpu.set_kernel_backend("auto")
    rng = np.random.default_rng(8)
    JT = torch.as_tensor(rng.normal(size=(2, 40, 40)), dtype=torch.float64, device="cuda")
    rhs = torch.as_tensor(rng.normal(size=(2, 40)), dtype=torch.float64, device="cuda")
    factorized.clear()
    x_tuned, bad_tuned = engine.newton_solve(JT, rhs, engine.kernels("float64"))
    monkeypatch.setattr(profile_mod, "tuned_setting", record_lookup)
    assert gpu.kernel_backend("lattice") != "tenuon"
    x_torch, bad_torch = engine.newton_solve(JT, rhs, engine.kernels("float64"))
    assert factorized == []
    assert torch.equal(x_tuned, x_torch) and torch.equal(bad_tuned, bad_torch)


def test_dense_solve_marks_of_parallel_threads_do_not_mix():
    """A Tenuon dense solve in one thread does not mark the solve of another thread."""
    import threading

    pytest.importorskip("torch")
    from ventorum.gpu import linalg_tenuon

    linalg_tenuon.reset_solve_run()
    other = threading.Thread(target=linalg_tenuon._note_solve)
    other.start()
    other.join()
    assert linalg_tenuon.consume_solve_run() is False
    linalg_tenuon._note_solve()
    assert linalg_tenuon.consume_solve_run() is True
    assert linalg_tenuon.consume_solve_run() is False
