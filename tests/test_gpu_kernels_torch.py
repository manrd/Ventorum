# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the PyTorch kernels of the lattice pipelines (:mod:`ventorum.gpu.kernels_torch`).

The selection tests and the tests of the batched linear algebra helper run
everywhere. The parity tests are marked ``gpu``: they select the PyTorch
kernels on the GPU of the machine (CUDA or ROCm) and compare the results
with the CPU solvers (numpy and Numba, float64). On a machine with NVIDIA
Warp they also compare the PyTorch kernels with the Warp kernels.

Tolerances: float64 results equal the CPU results to round-off; float32
results are within the float32 floor of the GPU pipelines (the values of
``tests/test_gpu_pipeline.py``).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu

TOL = {"float64": 1e-11, "float32": 2e-5}


@pytest.fixture
def selection(monkeypatch):
    """Return a function that sets the GPU and Warp status of the selection logic (no GPU needed)."""
    monkeypatch.setattr(gpu, "_kernels", "auto")

    def set_status(torch_gpu: bool, warp: bool, tuned=None):
        monkeypatch.setattr(gpu, "_status", (torch_gpu, None if torch_gpu else "no GPU"))
        monkeypatch.setattr(gpu, "_warp_status", (warp, None if warp else "no Warp"))
        from ventorum.hardware import profile

        monkeypatch.setattr(profile, "tuned_setting",
                            lambda *keys, default=None: tuned if keys == ("gpu", "kernels") else default)

    return set_status


def test_kernel_backend_without_a_gpu(selection):
    selection(False, False)
    assert gpu.kernel_backend("lattice") is None
    assert not gpu.available()
    # Without a GPU, has_kernels leaves the answer to available().
    assert all(gpu.has_kernels(f) for f in gpu.KERNEL_FAMILIES)


def test_kernel_backend_without_warp_uses_torch_for_the_ported_families(selection):
    selection(True, False)
    assert gpu.available()
    assert gpu.kernel_backend("lattice") == "torch"
    for family in gpu.KERNEL_FAMILIES:
        if family in gpu.TORCH_FAMILIES:
            assert gpu.has_kernels(family) and gpu.kernels_reason(family) is None
        else:
            assert gpu.kernel_backend(family) is None
            assert not gpu.has_kernels(family)
            assert "Warp" in gpu.kernels_reason(family)


def test_kernel_backend_with_warp(selection, monkeypatch):
    selection(True, True)
    assert all(gpu.kernel_backend(f) == "warp" for f in gpu.KERNEL_FAMILIES)
    # The torch setting: the ported families use PyTorch, the others keep Warp.
    monkeypatch.setattr(gpu, "_kernels", "torch")
    for family in gpu.KERNEL_FAMILIES:
        assert gpu.kernel_backend(family) == ("torch" if family in gpu.TORCH_FAMILIES else "warp")


def test_kernel_backend_follows_the_tuned_profile(selection):
    selection(True, True, tuned="torch")
    assert gpu.kernel_backend("lattice") == "torch"
    # A profile value that cannot run is not used.
    selection(True, False, tuned="warp")
    assert gpu.kernel_backend("lattice") == "torch"
    selection(True, True, tuned="nonsense")
    assert gpu.kernel_backend("lattice") == "warp"


def test_set_kernel_backend_checks_its_value(selection, monkeypatch):
    selection(True, False)
    with pytest.raises(ValueError):
        gpu.set_kernel_backend("opencl")
    with pytest.raises(ValueError):
        gpu.set_kernel_backend("warp")
    gpu.set_kernel_backend("torch")
    assert gpu.get_kernel_backend() == "torch"
    with pytest.raises(ValueError):
        gpu.kernel_backend("not_a_family")
    with pytest.raises(ValueError):
        gpu.has_kernels("not_a_family")


def test_use_gpu_keeps_an_unported_family_on_the_cpu(selection, monkeypatch):
    selection(True, False)
    monkeypatch.setattr(gpu, "_device", "gpu")
    if "panel3d" not in gpu.TORCH_FAMILIES:
        use, reason = gpu.use_gpu(1e12, "panel3d", 1, 5000, return_reason=True)
        assert not use and "Warp" in reason
    use, reason = gpu.use_gpu(1e12, "vlm", 1, 100, return_reason=True)
    assert use


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_batched_linalg_in_parts_equals_one_call(monkeypatch, dtype):
    """With ROCm the batched LU runs in parts of HIP_LINALG_BATCH systems; the results equal one call."""
    import torch

    from ventorum.gpu import engine

    rng = np.random.default_rng(5)
    K, n = 11, 9
    A = torch.as_tensor(rng.normal(size=(K, n, n)) + n * np.eye(n), dtype=getattr(torch, dtype))
    B = torch.as_tensor(rng.normal(size=(K, n, 1)), dtype=getattr(torch, dtype))
    x1 = engine._solve(A, B)
    LU1, piv1, info1 = engine._lu_factor_ex(A)
    y1 = engine._lu_solve(LU1, piv1, B)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(engine, "HIP_LINALG_BATCH", 4)
    x2 = engine._solve(A, B)
    LU2, piv2, info2 = engine._lu_factor_ex(A)
    y2 = engine._lu_solve(LU2, piv2, B)
    assert torch.equal(x1, x2) and torch.equal(LU1, LU2) and torch.equal(piv1, piv2)
    assert torch.equal(info1, info2) and torch.equal(y1, y2)


# ----------------------------------------------------------------------------- parity on the GPU
@pytest.fixture
def torch_kernels():
    """Select the GPU device and the PyTorch kernels; restore the settings after the test."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    old = gpu.get_device(), gpu._precision, gpu.get_kernel_backend()
    gpu.set_kernel_backend("torch")
    yield
    gpu.set_device(old[0])
    gpu.set_precision(old[1])
    gpu.set_kernel_backend(old[2])


def _wing(flap: bool):
    af = vt.LinearAirfoil(Cd0=0.008, Cm0=-0.04)
    controls = [vt.ControlSurface(name="flap", eta_start=0.2, eta_end=0.7, hinge_x_c=0.75, deflection=0.15,
                                  symmetric=True)] if flap else []
    wing = vt.LiftingSurface(name="wing", semi_span=5.0, sweep_le=np.radians(3.0), dihedral=0.04,
                             sections=[vt.WingSection(y_frac=0.0, chord=1.25, airfoil=af),
                                       vt.WingSection(y_frac=1.0, chord=0.9, airfoil=af, twist=np.radians(-2.0))],
                             controls=controls)
    tail = vt.LiftingSurface(name="tail", semi_span=1.5, position=np.array([3.5, 0.0, 0.5]),
                             sections=[vt.WingSection(y_frac=0.0, chord=0.6, airfoil=af),
                                       vt.WingSection(y_frac=1.0, chord=0.4, airfoil=af)])
    return vt.Aircraft(surfaces=[wing, tail])


def _sweep(solver_type, ac, h, beta, device, precision, mach=0.0):
    gpu.set_device(device)
    gpu.set_precision(precision)
    st = vt.SolverSettings(solver_type=solver_type, n_panels=24, n_chord=4 if solver_type == "vlm" else None)
    solver = {"vlm": vt.VortexLatticeSolver, "linear": vt.LinearLLTSolver,
              "nonlinear": vt.NonlinearLLTSolver}[solver_type]()
    cond = vt.FlightCondition(V_inf=30.0, h=h, beta=beta, mach=mach)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solver.solve_sweep(ac, cond, st, np.radians([-3.0, 2.0, 6.0, 10.0]))


def _assert_close(ref, new, tol):
    cl_scale = max(float(np.max(np.abs([r.totals.CL for r in ref]))), 1e-3)
    for name in ("CL", "CDi", "Cm", "CY", "Cl", "Cn", "CDi_nearfield", "CD_total"):
        a = np.array([getattr(r.totals, name) or 0.0 for r in ref])
        b = np.array([getattr(r.totals, name) or 0.0 for r in new])
        scale = max(float(np.max(np.abs(a))), cl_scale if name not in ("CDi", "CD_total") else 1e-3)
        assert np.max(np.abs(a - b)) <= tol * scale, (name, np.max(np.abs(a - b)) / scale)
    for r, s in zip(ref, new):
        for sa, sb in zip(r.spanwise, s.spanwise):
            g = float(np.max(np.abs(sa.gamma))) or 1.0
            assert np.max(np.abs(sa.gamma - sb.gamma)) <= tol * g


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("solver_type", ["vlm", "linear", "nonlinear"])
@pytest.mark.parametrize("h, beta, flap", [(None, 0.0, False), (1.5, 0.0, False), (None, 0.05, True),
                                           (1.5, 0.05, True)])
def test_torch_kernels_equal_cpu(torch_kernels, precision, solver_type, h, beta, flap):
    ac = _wing(flap)
    ref = _sweep(solver_type, ac, h, beta, "cpu", "float64")
    new = _sweep(solver_type, ac, h, beta, "gpu", precision)
    assert all(r.details["dispatch"]["backends"]["loads"] == "torch" for r in new)
    _assert_close(ref, new, TOL[precision])


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_torch_kernels_equal_cpu_with_mach(torch_kernels, precision):
    ac = _wing(False)
    ref = _sweep("vlm", ac, None, 0.03, "cpu", "float64", mach=0.5)
    new = _sweep("vlm", ac, None, 0.03, "gpu", precision, mach=0.5)
    _assert_close(ref, new, TOL[precision])


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("solver_type", ["vlm", "linear"])
def test_torch_kernels_do_not_depend_on_the_chunk_size(torch_kernels, monkeypatch, precision, solver_type):
    """Chunks of few point-source pairs (the budget of a small GPU) give the results of large chunks."""
    from ventorum.gpu import kernels_torch

    ac = _wing(True)
    big = _sweep(solver_type, ac, 1.5, 0.05, "gpu", precision)
    for lat in {id(r.details["lattice"]): r.details["lattice"] for r in big}.values():
        for key in [k for k in lat.geom_cache if isinstance(k, tuple) and k and str(k[0]).startswith("gpu_")]:
            del lat.geom_cache[key]
    monkeypatch.setattr(kernels_torch, "pair_budget", lambda device=None: 257)
    monkeypatch.setattr(kernels_torch, "BLOCK_BYTES", 4096)
    small = _sweep(solver_type, ac, 1.5, 0.05, "gpu", precision)
    _assert_close(big, small, 1e-12 if precision == "float64" else 1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("solver_type", ["vlm", "linear", "nonlinear"])
def test_torch_kernels_equal_warp_kernels(torch_kernels, precision, solver_type):
    """On a machine with NVIDIA Warp, the PyTorch kernels give the results of the Warp kernels."""
    if not gpu.warp_available():
        pytest.skip("NVIDIA Warp cannot run on this machine.")
    ac = _wing(True)
    new = _sweep(solver_type, ac, 1.5, 0.05, "gpu", precision)
    gpu.set_kernel_backend("warp")
    ref = _sweep(solver_type, ac, 1.5, 0.05, "gpu", precision)
    assert all(r.details["dispatch"]["backends"]["loads"] == "warp" for r in ref)
    _assert_close(ref, new, TOL[precision])
