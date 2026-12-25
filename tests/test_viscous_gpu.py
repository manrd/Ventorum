"""Device selection, response solves and parity of the viscous coupling."""

import warnings
import weakref
from dataclasses import replace

import numpy as np
import pytest

from test_alpha_correction import make_rectangular_wing, plateau_polar
from test_viscous_polar_coverage import requests as polar_source  # noqa: F401
from ventorum import gpu
from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource
from ventorum.core.datatypes import (
    ControlSurface, FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings, TabulatedAirfoil, WingSection,
)
from ventorum.core.trust import FLOAT32_RESIDUAL_WARNING
from ventorum.gpu.memory import DeviceMemoryShort
from ventorum.panel3d import gpu as panel_gpu
from ventorum.viscous.alpha_correction import REFINEMENT_FLOOR_LATTICE, REFINEMENT_FLOOR_PANEL, solve_viscous


def _case(model, flap=False):
    wing = LiftingSurface(
        name="Wing", semi_span=4.0, spacing="uniform",
        sections=[WingSection(y, 1.0, shape="0012" if model == "panel3d" else None) for y in (0, 1)],
    )
    if flap:
        wing.controls = [ControlSurface("flap", 0., 1., 0.75, np.radians(3.))]
    settings = SolverSettings(n_panels=4, n_chord=10 if model == "panel3d" else 3,
                              spacing="uniform", wake_alignment="body")
    return wing, FlightCondition(V_inf=30., alpha=np.radians(4.)), settings, LinearAirfoil(a0=5., Cm0=-0.02, Cd0=0.01)


@pytest.fixture
def cuda():
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    device, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        yield
    finally:
        gpu.set_device(device)
        gpu.set_precision(precision)
        gpu.release()


@pytest.mark.parametrize("model", ["vlm", "llt", "panel3d"])
def test_auto_cpu_reason(monkeypatch, model):
    monkeypatch.setattr(gpu, "_device", "auto")
    monkeypatch.setattr(gpu, "available", lambda: False)
    monkeypatch.setattr(gpu, "unavailable_reason", lambda: "CUDA unavailable")
    result = solve_viscous(*_case(model), model=model)
    dispatch = result.details["dispatch"]
    assert dispatch["device"] == "cpu" and dispatch["precision"] == "float64"
    assert "CUDA unavailable" in dispatch["reason"]


def test_memory_fallback_note_without_a_gpu(monkeypatch):
    """A device-memory fallback of the viscous lattice adds the result note with the device reason (CPU test).

    The GPU preparation finds the device memory short (it raises, as its
    device check does), so the test runs without a GPU. The note goes to the
    notes and to the trust warnings. The coefficients, the trust score and
    the rating are those of the CPU solve, which has no such note.
    """
    import sys
    import types

    from ventorum.gpu import memory

    def prepare(*args, **kwargs):
        raise DeviceMemoryShort("The test system", 2**20, 2**19, "cuda:0")

    fake = types.ModuleType("ventorum.gpu.viscous_lattice")
    fake.prepare = prepare
    monkeypatch.setitem(sys.modules, "ventorum.gpu.viscous_lattice", fake)
    monkeypatch.setattr(gpu, "_device", "auto")

    def use(*args, return_reason=False, **kwargs):
        return (True, "the test sends the case to the GPU") if return_reason else True

    real_use = gpu.use_gpu
    monkeypatch.setattr(gpu, "use_gpu", use)
    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        result = solve_viscous(*_case("vlm"), model="vlm")
    reason = result.details["dispatch"]["reason"]
    assert result.details["dispatch"]["device"] == "cpu" and reason.startswith("gpu: device memory short (")
    note = memory.device_memory_note(reason)
    assert result.details["notes"].count(note) == 1
    assert result.totals.trust.warnings.count(note) == 1
    monkeypatch.setattr(gpu, "use_gpu", real_use)
    monkeypatch.setattr(gpu, "_device", "cpu")
    cpu = solve_viscous(*_case("vlm"), model="vlm")
    assert cpu.details["dispatch"]["reason"] == gpu._REASON_DEVICE_CPU
    assert not any(n.startswith(memory.NOTE_DEVICE_MEMORY) for n in cpu.details["notes"])
    assert result.totals.CL == cpu.totals.CL
    np.testing.assert_array_equal(result.details["gamma"], cpu.details["gamma"])
    assert (result.totals.trust.score, result.totals.trust.rating) == (cpu.totals.trust.score, cpu.totals.trust.rating)


@pytest.mark.parametrize("error, falls_back", [
    (MemoryError("CUDA out of memory. Tried to allocate 206.00 MiB.\nMore text."), True),
    (RuntimeError("cusolver error: CUSOLVER_STATUS_ALLOC_FAILED"), True),
    (RuntimeError("another error"), False),
])
def test_out_of_memory_in_the_response_goes_to_the_cpu(monkeypatch, error, falls_back):
    """An out-of-memory error of the GPU after the memory check runs the condition again on the CPU (CPU test).

    The GPU preparation passes and its solve raises. Before the change, the
    error went to the user. The result has the bits, the factorisation count
    and the rating of a CPU solve, with one warning and one note. Another
    error still goes to the user.
    """
    import sys
    import types

    from ventorum.gpu import memory

    def solve(B, fact):
        fact.count += 1    # The GPU factorised the matrix before the error.
        raise error

    fake = types.ModuleType("ventorum.gpu.viscous_lattice")
    fake.prepare = lambda *args: types.SimpleNamespace(umap=args[6], solve=solve)
    monkeypatch.setitem(sys.modules, "ventorum.gpu.viscous_lattice", fake)
    monkeypatch.setattr(gpu, "_device", "auto")
    real_use = gpu.use_gpu
    monkeypatch.setattr(gpu, "use_gpu", lambda *args, **kwargs: (True, "the test sends the case to the GPU"))
    if not falls_back:
        with pytest.raises(RuntimeError, match="another error"):
            solve_viscous(*_case("vlm"), model="vlm")
        return
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = solve_viscous(*_case("vlm"), model="vlm")
    texts = [str(w.message) for w in caught if "memory" in str(w.message)]
    text = str(error).splitlines()[0]
    assert texts == [f"The GPU ran out of memory ({text}). The viscous lattice solve falls back to the CPU."]
    dispatch = result.details["dispatch"]
    assert (dispatch["device"], dispatch["reason"]) == ("cpu", f"gpu: out of memory ({text}); solved on the cpu")
    note = memory.device_memory_note(dispatch["reason"])
    assert result.details["notes"].count(note) == result.totals.trust.warnings.count(note) == 1
    monkeypatch.setattr(gpu, "use_gpu", real_use)
    monkeypatch.setattr(gpu, "_device", "cpu")
    cpu = solve_viscous(*_case("vlm"), model="vlm")
    assert cpu.details["dispatch"]["reason"] == gpu._REASON_DEVICE_CPU
    assert result.totals.CL == cpu.totals.CL and "device" not in result.details
    np.testing.assert_array_equal(result.details["gamma"], cpu.details["gamma"])
    assert result.details["factorization_count"] == cpu.details["factorization_count"]
    assert (result.totals.trust.score, result.totals.trust.rating) == (cpu.totals.trust.score, cpu.totals.trust.rating)


def test_auto_inside_cpu_worker(monkeypatch):
    from ventorum.utils.parallel import _local

    monkeypatch.setattr(gpu, "_device", "auto")
    monkeypatch.setattr(_local, "worker_threads", 1, raising=False)
    result = solve_viscous(*_case("vlm"))
    assert result.details["dispatch"]["device"] == "cpu"
    assert "worker" in result.details["dispatch"]["reason"]


def _compare(cpu, device, precision):
    assert cpu.converged and device.converged
    assert cpu.condition.alpha == device.condition.alpha
    assert cpu.symmetry_used == device.symmetry_used
    a, b = cpu.details, device.details
    assert a["dispatch"]["device"] == "cpu"
    assert b["dispatch"]["device"] == b["device"] == "gpu"
    assert b["dispatch"]["precision"] == b["precision"] == precision
    assert b["dispatch"]["reason"]
    assert a["factorization_count"] == b["factorization_count"]
    assert a["strip_flags"] == b["strip_flags"]
    if precision == "float32":
        if "panel_result" not in a:
            floor = REFINEMENT_FLOOR_LATTICE
        elif b.get("decambering") == "moment_only":
            floor = FLOAT32_RESIDUAL_WARNING
        else:
            floor = REFINEMENT_FLOOR_PANEL
        assert b["dispatch"]["refinement_floor"] == floor
        assert b["dispatch"]["refinement_residual"] <= floor
        assert "float32_refinement" not in device.totals.trust.factors

    def check(actual, reference):
        scale = np.max(np.abs(reference))
        limit = max(1e-14, 1e-10 * scale) if precision == "float64" else 1e-5 * max(1., scale)
        np.testing.assert_allclose(actual, reference, rtol=0, atol=limit)

    for key in ("CL", "CDi", "CDp", "Cm", "CY", "Cl", "Cn", "CDi_nearfield", "Cn_trefftz", "CY_farfield"):
        ref = getattr(cpu.totals, key)
        if ref is not None:
            check(getattr(device.totals, key), ref)
    for key in ("alpha_eff", "delta", "delta2", "cm_expected", "cm_inviscid", "gamma", "cp",
                "delta_cm", "cl_polar", "cm_section_pressure"):
        if key in a:
            check(b[key], a[key])
    for key in ("Cl", "Cm_section", "local_lift"):
        check(getattr(device.spanwise[0], key), getattr(cpu.spanwise[0], key))
    if "panel_result" in a:
        for key in ("mu", "sigma", "mu_w", "velocity"):
            check(getattr(b["panel_result"], key), getattr(a["panel_result"], key))
        if a["panel"]["kutta"] == "pressure":
            assert b["panel_result"].kutta_residual < 1e-8


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("model,mode,pressure", [
    ("vlm", "one_variable", False), ("vlm", "two_variable", False), ("llt", "one_variable", False),
    ("panel3d", "one_variable", False), ("panel3d", "one_variable", True),
    ("panel3d", "moment_only", False), ("panel3d", "moment_only", True),
])
def test_batch_lu_and_responses(cuda, monkeypatch, model, mode, pressure, precision):
    import torch

    wing, cond, st, polar = _case(model)
    if pressure:
        st.panel_kutta = "pressure"
    cases = [cond, replace(cond, alpha=np.radians(2.))]
    args = dict(model=model, decambering=mode, tol=1e-10)
    gpu.set_device("cpu")
    cpu = solve_viscous(wing, cases, st, polar, **args)
    factors = []
    factor = torch.linalg.lu_factor

    def record(matrix, *args, **kwargs):
        if matrix.is_cuda:
            factors.append(matrix.dtype)
        return factor(matrix, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "lu_factor", record)
    gpu.set_device("gpu")
    gpu.set_precision(precision)
    device = solve_viscous(wing, cases, st, polar, **args)
    assert len(device) == len(cases)
    assert factors == [getattr(torch, precision)] * cpu[0].details["factorization_count"]
    for a, b in zip(cpu, device):
        _compare(a, b, precision)
        if model == "panel3d" and mode == "one_variable":
            assert a.details["solve_rhs_count"] == b.details["solve_rhs_count"]


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("model,mode", [
    ("llt", "one_variable"), ("vlm", "two_variable"), ("panel3d", "one_variable"),
    ("panel3d", "moment_only"),
])
def test_ground_flap_rates(cuda, model, mode, precision):
    wing, cond, st, polar = _case(model, flap=True)
    cond = replace(cond, h=2., p=0.03, q=0.02, r=-0.01)
    args = dict(model=model, decambering=mode)
    gpu.set_device("cpu")
    cpu = solve_viscous(wing, cond, st, polar, **args)
    gpu.set_device("gpu")
    gpu.set_precision(precision)
    if model == "panel3d":
        st.panel_backend = "gpu"
    _compare(cpu, solve_viscous(wing, cond, st, polar, **args), precision)


@pytest.mark.gpu
@pytest.mark.usefixtures("polar_source")
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("model", ["vlm", "llt", "panel3d"])
def test_auto_gpu_and_live_extension(cuda, monkeypatch, model, precision):
    wing, cond, st, _ = _case(model)
    polar = Ventorum2DPolarSource(cache=False).polar("0012", 1e6, np.arange(0., 11.))
    cond = replace(cond, alpha=np.radians(-2.))
    gpu.set_device("cpu")
    cpu = solve_viscous(wing, cond, st, polar, model=model)
    monkeypatch.setattr(gpu, "min_cases", lambda family: 1)
    monkeypatch.setattr(gpu, "DEFAULT_PANEL3D_CROSSOVER", 1)
    gpu.set_device("auto")
    gpu.set_precision(precision)
    result = solve_viscous(wing, cond, st, polar, model=model)
    _compare(cpu, result, precision)
    assert "auto" in result.details["dispatch"]["reason"]
    assert result.details["polar_extended"]
    assert result.details["polar_extended"] == cpu.details["polar_extended"]
    assert not result.details["outside_table_strips"].any()


@pytest.mark.gpu
def test_unsupported_map_uses_cpu(cuda, monkeypatch):
    from ventorum.gpu.engine import DeviceLattice

    monkeypatch.setattr(DeviceLattice, "unknown_map", lambda *args: None)
    result = solve_viscous(*_case("vlm"))
    assert result.details["dispatch"]["device"] == "cpu"
    assert "unknown" in result.details["dispatch"]["reason"]


@pytest.mark.gpu
@pytest.mark.parametrize("custom", [False, True])
def test_stretched_vlm_and_custom_section_loads(cuda, custom):
    from ventorum.aero.vortex import _kernel_backends_for

    class CustomMoment(TabulatedAirfoil):
        def Cm(self, angle):
            return -0.01 + 0.1 * np.asarray(angle)

    wing, cond, st, polar = _case("vlm")
    if custom:
        angles = np.radians(np.arange(-10., 16.))
        polar = CustomMoment(alpha=angles, Cl_data=5. * angles, Cd_data=np.full_like(angles, 0.01),
                             Cm_data=np.zeros_like(angles))
    args = wing, replace(cond, mach=0.15), st, polar
    gpu.set_device("cpu")
    cpu = solve_viscous(*args)
    gpu.set_device("gpu")
    gpu.set_precision("float64")
    result = solve_viscous(*args)
    _compare(cpu, result, "float64")
    if custom:
        assert result.details["dispatch"]["loads_reason"]
        assert result.details["dispatch"]["backends"]["loads"] == "cpu"
        host = _kernel_backends_for(result.details["lattice"].n_panels)
        for name in ("induced", "trefftz"):
            assert result.details["dispatch"]["backends"][name] == host[name]
        np.testing.assert_allclose(result.spanwise[0].Cm_section, polar.Cm(result.details["alpha_eff"]), atol=1e-14)


@pytest.mark.gpu
def test_stalled_branches_reuse_one_gpu_solution(cuda):
    args = (make_rectangular_wing(aspect_ratio=8.0), FlightCondition(V_inf=40., alpha=np.radians(16.75)),
            SolverSettings(n_panels=4, min_panels=1, spacing="uniform"), plateau_polar())
    gpu.set_device("cpu")
    cpu = solve_viscous(*args)
    gpu.set_device("gpu")
    gpu.set_precision("float64")
    device = solve_viscous(*args)
    assert len(device.details["branches"]) == len(cpu.details["branches"]) >= 2
    for a, b in zip(cpu.details["branches"], device.details["branches"]):
        _compare(a, b, "float64")
        assert b.details["factorization_count"] == 1


@pytest.mark.gpu
def test_ground_pressure_lateral_strips_and_factor_budget(cuda, monkeypatch):
    from ventorum.panel3d import solver

    wing, cond, st, polar = _case("panel3d")
    wing.dihedral = np.radians(4.0)
    st.panel_kutta = "pressure"
    cases = [replace(cond, h=2.), replace(cond, h=3.)]
    gpu.set_device("cpu")
    cpu = solve_viscous(wing, cases, st, polar, model="panel3d")
    monkeypatch.setattr(solver, "_FACTOR_BUDGET_DEVICE_FRACTION", 0.)
    monkeypatch.setattr(gpu, "_kernels", "torch")
    gpu.set_device("gpu")
    gpu.set_precision("float32")
    results = solve_viscous(wing, cases, st, polar, model="panel3d")
    assert len(results) == 2
    for a, b in zip(cpu, results):
        _compare(a, b, "float32")
        assert b.details["dispatch"]["factors_dropped"] == 2


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_nonlinear_lifting_line_reads_its_own_polars(cuda, precision):
    from ventorum.solvers.factory import make_solver

    wing, cond, st, polar = _case("llt")
    for section in wing.sections:
        section.airfoil = polar
    solver = make_solver("nonlinear")
    gpu.set_device("cpu")
    cpu = solver.solve(wing, cond, st)
    gpu.set_device("gpu")
    gpu.set_precision(precision)
    result = solver.solve(wing, cond, st)
    assert result.details["dispatch"]["device"] == "gpu"
    assert result.converged and cpu.converged
    tol = 1e-5 if precision == "float32" else 1e-10
    np.testing.assert_allclose(result.details["gamma"], cpu.details["gamma"], rtol=tol, atol=1e-14)
    assert result.totals.CL == pytest.approx(cpu.totals.CL, rel=tol, abs=1e-14)


def test_v2_memory_estimate_counts_the_source_response(monkeypatch):
    """The V2 memory check adds the dense source response to the solve estimate."""
    from types import SimpleNamespace

    from ventorum.gpu import viscous_panel

    class Fake:
        centroids = np.zeros((100, 3))
        _gpu_dtype = None
        _gpu_device = "cpu"
        wake = SimpleNamespace(wake_up=np.zeros(2))
        budget = None

        def _trim_factors(self, budget):
            self.budget = budget

    fake = Fake()
    monkeypatch.setattr(viscous_panel.gpu, "required_bytes", lambda *a, **k: 0)
    # 8 bytes * (100 * 160 + 100 * 160) = 256000 bytes with the source
    # block (100 body panels and 2 wake strips of 30 panels), against
    # 160000 bytes without it. 200000 separates the two.
    monkeypatch.setattr(viscous_panel.gpu, "free_device_bytes", lambda device: 200_000)
    # A short device memory is the error of the CPU fallback, not a refusal.
    with pytest.raises(DeviceMemoryShort, match="MiB"):
        viscous_panel.ViscousPanelSolver._check_gpu_memory(fake, False, False, 1, False)
    monkeypatch.setattr(viscous_panel.gpu, "free_device_bytes", lambda device: 400_000)
    viscous_panel.ViscousPanelSolver._check_gpu_memory(fake, False, False, 1, False)
    assert fake.budget == (0, 256_000)


@pytest.mark.gpu
@pytest.mark.parametrize("model", ["vlm", "llt", "panel3d"])
def test_out_of_memory_at_any_time_falls_back_to_the_cpu(cuda, monkeypatch, model):
    """An out-of-memory error at any new GPU tensor of a coupling gives the CPU result, one warning and one note.

    The error comes at tensors that cover the whole solve: the preparation,
    the response and the loads. After it, the GPU solves the next case.
    """
    import torch

    from ventorum.gpu import memory

    args = _case(model)
    count, stop = [0], [None]

    def limited(real):
        def make(*a, **k):
            tensor = real(*a, **k)
            if tensor.is_cuda:
                count[0] += 1
                if count[0] == stop[0]:
                    raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB.")
            return tensor
        return make

    gpu.set_device("cpu")
    cpu = solve_viscous(*args, model=model)
    gpu.set_device("gpu")
    for name in ("empty", "zeros", "as_tensor", "cat"):
        monkeypatch.setattr(torch, name, limited(getattr(torch, name)))
    solve_viscous(*args, model=model)
    gpu.release()
    count[0] = 0
    on = solve_viscous(*args, model=model)
    total = count[0]
    assert on.details["device"] == "gpu" and total > 20
    field = "cp" if model == "panel3d" else "gamma"
    for at in np.linspace(1, total, 8).astype(int).tolist():
        gpu.release()
        count[0], stop[0] = 0, at
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = solve_viscous(*args, model=model)
        stop[0] = None
        assert sum("ran out of memory" in str(w.message) for w in caught) == 1, at
        assert result.details["dispatch"]["device"] == "cpu"
        assert "gpu: out of memory (CUDA out of memory." in result.details["dispatch"]["reason"]
        assert sum(n.startswith(memory.NOTE_DEVICE_MEMORY) for n in result.details["notes"]) == 1
        np.testing.assert_array_equal(result.details[field], cpu.details[field])
    np.testing.assert_array_equal(solve_viscous(*args, model=model).details[field], on.details[field])


@pytest.mark.gpu
def test_sweep_keeps_the_gpu_for_the_other_conditions_after_an_error(cuda, monkeypatch):
    """Only the condition of the out-of-memory error goes to the CPU; it continues the sweep, and the next one too."""
    from ventorum.gpu import memory, viscous_lattice

    wing, condition, settings, polar = _case("vlm")
    conditions = [replace(condition, alpha=np.radians(a)) for a in (1.0, 3.0, 5.0)]
    whole = solve_viscous(wing, conditions, settings, polar, model="vlm")
    real, calls = viscous_lattice._Response.solve, []

    def second_fails(self, B, fact):
        calls.append(1)
        if len(calls) == 2:
            raise MemoryError("CUDA out of memory. Tried to allocate 2.00 MiB.")
        return real(self, B, fact)

    monkeypatch.setattr(viscous_lattice._Response, "solve", second_fails)
    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        results = solve_viscous(wing, conditions, settings, polar, model="vlm")
    assert [r.details["dispatch"]["device"] for r in results] == ["gpu", "cpu", "gpu"]
    assert [sum(n.startswith(memory.NOTE_DEVICE_MEMORY) for n in r.details["notes"]) for r in results] == [0, 1, 0]
    for result, reference in zip(results, whole, strict=True):
        assert result.totals.CL == pytest.approx(reference.totals.CL, rel=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("model", ["vlm", "panel3d"])
def test_memory_fallback_and_release(cuda, monkeypatch, model):
    """A short device memory falls back to the CPU with a warning; the GPU data are released after."""
    import torch

    args = _case(model)
    with monkeypatch.context() as patch:
        patch.setattr(panel_gpu, "free_device_bytes", lambda device: 1)
        with pytest.warns(RuntimeWarning, match="device memory"):
            result = solve_viscous(*args, model=model)
    dispatch = result.details["dispatch"]
    assert dispatch["device"] == "cpu"
    assert "device memory short" in dispatch["reason"]
    from ventorum.gpu import memory

    # One note with the device reason, in the notes and the trust warnings.
    reason = dispatch["reason"][dispatch["reason"].rfind("gpu: device memory short ("):]
    note = memory.device_memory_note(reason)
    assert [n for n in result.details["notes"] if n.startswith(memory.NOTE_DEVICE_MEMORY)] == [note]
    assert [w for w in result.totals.trust.warnings if w.startswith(memory.NOTE_DEVICE_MEMORY)] == [note]
    gpu.set_device("cpu")
    cpu = solve_viscous(*args, model=model)
    gpu.set_device("gpu")
    field = "cp" if model == "panel3d" else "gamma"
    np.testing.assert_array_equal(result.details[field], cpu.details[field])
    factors = []
    factor = torch.linalg.lu_factor

    def record(matrix, *args, **kwargs):
        lu, piv = factor(matrix, *args, **kwargs)
        if matrix.is_cuda:
            factors.append(weakref.ref(lu))
        return lu, piv

    monkeypatch.setattr(torch.linalg, "lu_factor", record)
    result = solve_viscous(*args, model=model)
    assert result.details["device"] == "gpu"
    gpu.release()
    assert gpu.memory.cache_bytes() == 0
    assert factors and all(ref() is None for ref in factors)
    repeated = solve_viscous(*args, model=model)
    np.testing.assert_array_equal(result.details[field], repeated.details[field])


@pytest.mark.gpu
def test_refinement_note_on_strip_response(cuda, monkeypatch):
    from ventorum.panel3d.solver import PanelSolver

    gpu.set_precision("float32")
    original = PanelSolver._float64_unit_residuals

    def missed(self, *args):
        residuals = original(self, *args)
        residuals[-1] = 2e-5
        return residuals

    monkeypatch.setattr(PanelSolver, "_float64_unit_residuals", missed)
    result = solve_viscous(*_case("panel3d"), model="panel3d")
    assert result.details["dispatch"]["refinement_residual"] == 2e-5
    assert result.details["dispatch"]["refinement_floor"] == REFINEMENT_FLOOR_PANEL
    assert any("refinement" in note and "float32" in note for note in result.totals.trust.warnings)
    # The case is LOW before the cap. A cap never raises a rating.
    assert result.totals.trust.rating in ("LOW", "UNRELIABLE")


@pytest.mark.gpu
@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_lattice_refinement_reaches_its_floor(cuda, model):
    # Without the refinement steps the float32 LU residual is far above
    # the floor. This catches a skipped or broken refinement.
    gpu.set_precision("float32")
    result = solve_viscous(*_case(model), model=model)
    dispatch = result.details["dispatch"]
    assert dispatch["device"] == "gpu" and dispatch["precision"] == "float32"
    assert dispatch["refinement_floor"] == REFINEMENT_FLOOR_LATTICE
    assert dispatch["refinement_residual"] <= REFINEMENT_FLOOR_LATTICE
    assert not any("refinement" in note for note in result.totals.trust.warnings)


@pytest.mark.gpu
@pytest.mark.parametrize("scale,rating", [(1.9, "UNRELIABLE"), (1.0 + 1e-3, "MODERATE")])
def test_missed_lattice_refinement_caps_the_rating(cuda, monkeypatch, scale, rating):
    import torch

    gpu.set_precision("float32")
    reference = solve_viscous(*_case("vlm"))
    assert reference.totals.trust.rating == "HIGH"
    solve = torch.linalg.lu_solve

    def inexact(lu, pivots, b, **kwargs):
        # Each solve with the float32 factors has a relative error of
        # scale - 1, so two refinement steps cannot reach the floor.
        x = solve(lu, pivots, b, **kwargs)
        return x * scale if lu.is_cuda and lu.dtype == torch.float32 else x

    monkeypatch.setattr(torch.linalg, "lu_solve", inexact)
    result = solve_viscous(*_case("vlm"))
    trust = result.totals.trust
    residual = result.details["dispatch"]["refinement_residual"]
    assert residual > REFINEMENT_FLOOR_LATTICE
    assert (residual > 1e-3) == (rating == "UNRELIABLE")
    assert trust.rating == rating
    assert trust.score < reference.totals.trust.score
    assert trust.factors["float32_refinement"] == pytest.approx(reference.totals.trust.score - trust.score)
    assert any("refinement" in note and rating in note for note in trust.warnings)
    assert any("refinement" in note for note in result.details["notes"])


@pytest.mark.gpu
def test_v2_follows_the_global_gpu_device(cuda):
    """An explicit global gpu device setting runs V2 on the GPU; auto keeps the CPU.

    The default panel_backend is auto. With gpu.set_device("gpu") the V2
    panel responses must run on the device, as the steady panel solve does.
    With the global auto setting V2 keeps the CPU and its reason says auto.
    """
    wing = LiftingSurface(
        name="Wing", semi_span=2.0,
        sections=[WingSection(y, 1.0, shape="0012") for y in (0, 1)],
    )
    condition = FlightCondition(V_inf=1e6 * 1.789e-5, rho=1.0, alpha=np.radians(2.0))
    settings = SolverSettings(n_panels=2, n_chord=10, spacing="uniform")
    assert settings.panel_backend == "auto"
    args = dict(model="panel3d", coupling="v2_strip_ibl")
    device = solve_viscous(wing, condition, settings, None, **args)
    assert device.converged, device.details["notes"]
    dispatch = device.details["dispatch"]
    assert dispatch["device"] == "gpu"
    assert dispatch["precision"] == gpu.get_precision()
    assert "device setting is gpu" in dispatch["reason"]
    assert "host float64 strip layers" in dispatch["reason"]
    gpu.set_device("auto")
    cpu = solve_viscous(wing, condition, settings, None, **args)
    assert cpu.converged, cpu.details["notes"]
    dispatch = cpu.details["dispatch"]
    assert dispatch["device"] == "cpu"
    assert "panel_backend setting is auto" in dispatch["reason"]
    assert "host" in dispatch["reason"]


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("kutta", ["morino", "pressure"])
def test_v2_panel_responses_on_device(cuda, kutta, precision):
    """The V2 panel responses run on the device and the strip layers on the host.

    The strip layers are the same host code in both cases, so the loads
    agree at the level of the refined device solve. The source response of
    the device (float64 LU, or float32 LU with one float64 refinement step)
    must reproduce the CPU float64 response.
    """
    wing = LiftingSurface(
        name="Wing", semi_span=2.0,
        sections=[WingSection(y, 1.0, shape="0012") for y in (0, 1)],
    )
    condition = FlightCondition(V_inf=30., alpha=np.radians(2.))
    settings = SolverSettings(n_panels=2, n_chord=10, spacing="uniform", panel_kutta=kutta)
    args = dict(model="panel3d", coupling="v2_strip_ibl")
    gpu.set_device("cpu")
    cpu = solve_viscous(wing, condition, settings, None, **args)
    gpu.set_device("gpu")
    gpu.set_precision(precision)
    device = solve_viscous(wing, condition, replace(settings, panel_backend="GPU"), None, **args)
    assert cpu.converged and device.converged, (cpu.details["notes"], device.details["notes"])
    dispatch = device.details["dispatch"]
    assert dispatch["device"] == "gpu" and dispatch["precision"] == precision
    assert "host float64 strip layers" in dispatch["reason"]
    if precision == "float32":
        assert dispatch["refinement_residual"] <= REFINEMENT_FLOOR_PANEL
    limit = 1e-9 if precision == "float64" else 1e-5
    for key in ("CL", "CDi", "CDp", "Cm"):
        assert getattr(device.totals, key) == pytest.approx(getattr(cpu.totals, key), rel=limit, abs=1e-12)
    np.testing.assert_allclose(device.details["cp"], cpu.details["cp"], rtol=0, atol=limit * 10)
