"""Check the panel dispatch record and the memory budget of the GPU kernels."""

import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.panel3d import gpu as panel_gpu
from ventorum.panel3d import kernels_torch
from ventorum.solvers.panel3d import PanelMethodSolver


def _wing():
    return vt.LiftingSurface(
        semi_span=3.0, sections=[vt.WingSection(0, 1.0, shape="0012"), vt.WingSection(1, 1.0, shape="0012")],
    )


@pytest.mark.parametrize("active", [False, True])
def test_panel_dispatch_reports_active_profile(monkeypatch, active):
    from ventorum.hardware import profile

    st = vt.SolverSettings(n_panels=4, n_chord=6, panel_backend="numpy")
    monkeypatch.setattr(profile, "active_profile", lambda: {} if active else None)
    result = PanelMethodSolver().solve(_wing(), vt.FlightCondition(), st)
    assert result.details["dispatch"]["profile"] is active


@pytest.mark.parametrize("device,precision", [("cpu", "float64"), ("gpu", "float32")])
def test_result_reports_dispatch(monkeypatch, device, precision):
    """Every result of a batch reports the selected device and precision."""
    solver = PanelMethodSolver()
    monkeypatch.setattr(solver, "_resolve_backend", lambda *a: ("numpy", device, precision, "test"))
    st = vt.SolverSettings(n_panels=4, n_chord=6, panel_cache=False)
    cases = [vt.FlightCondition(alpha=a) for a in (0.0, 0.05)]
    for result in solver.solve(_wing(), cases, st):
        details = result.details
        assert details["device"] == details["dispatch"]["device"] == device
        assert details["precision"] == details["dispatch"]["precision"] == precision


@pytest.mark.gpu
def test_panel_trim_gpu_float32(monkeypatch):
    """Trim reads the float32 tolerance floor from a GPU panel result."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    if not gpu.has_kernels("panel3d"):
        pytest.skip(gpu.kernels_reason("panel3d"))
    monkeypatch.setattr(gpu, "get_precision", lambda: "float32")
    wing = _wing()
    wing.controls = [vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.7)]
    st = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=8, panel_backend="gpu", panel_cache=False)
    trim = vt.trim(vt.Aircraft(surfaces=[wing]), vt.FlightCondition(V_inf=30.0), st,
                   CL_target=0.0, pitch_control="flap", tol_CL=1e-10, tol_moment=1e-10)
    assert trim.device == "gpu"
    assert trim.precision == "float32"
    assert any("float32" in note and "floor" in note for note in trim.notes)


@pytest.mark.parametrize("assembly", ["parts", "fused"])
@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("n", [32, 1024])
def test_torch_assembly_work(monkeypatch, assembly, half, dtype, n):
    """Reserve a block of float64 work tensors, also for a float32 solve."""
    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    base = panel_gpu.required_bytes(n, dtype, assembly=assembly, half=half)
    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "torch")
    sources = 2 * n if half and assembly == "fused" else n
    work = min(kernels_torch.WORK_BYTES, n * sources * kernels_torch.PAIR_VALUES * 8)
    assert panel_gpu.required_bytes(n, dtype, assembly=assembly, half=half) == base + work
    monkeypatch.setattr(panel_gpu, "resolve_device", lambda device: "cuda")
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device: base + work - 1)
    with pytest.raises(MemoryError, match="MiB"):
        panel_gpu.check_device_memory(n, dtype, assembly=assembly, half=half)
