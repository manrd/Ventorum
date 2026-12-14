# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity and work checks of the system-only boundary-condition assembly."""

from __future__ import annotations

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.sensitivity import adjoint, kernels

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def _restore_settings():
    old = gpu.get_device(), gpu._precision, kernels.get_forced_backend()
    gpu.set_device("cpu")
    gpu.set_precision("float32")
    yield
    gpu.set_device(old[0])
    gpu.set_precision(old[1])
    kernels.set_vjp_backend(old[2])


def _case(solver="vlm", ground=False):
    wing = vt.LiftingSurface(
        name="Wing", semi_span=3.0, dihedral=np.radians(3.0),
        sections=[vt.WingSection(y_frac=0.0, chord=1.5),
                  vt.WingSection(y_frac=1.0, chord=0.8)],
        controls=[vt.ControlSurface(name="flap", eta_start=0.2, eta_end=0.7,
                                    hinge_x_c=0.75, deflection=np.radians(4.0))],
    )
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), beta=np.radians(2.0),
                              h=1.0 if ground else None, q=0.01)
    settings = vt.SolverSettings(solver_type=solver, n_panels=8, n_chord=3,
                                 tolerance=1e-12)
    return wing, cond, settings


def _full_system(prep, backend=None):
    model, base = adjoint.build_reference(
        prep["aircraft"], prep["condition"], prep["settings"], prep["lattice"],
        prep["axes"], prep["device"], "float64", prep["symmetric"])
    model.b["rates"] = prep["model"].b.get("rates", False)
    model.b["vjp_backend"] = backend
    t = adjoint.make_input_tensors(model, base, (), prep["device"], "float64", prep)
    g = torch.as_tensor(prep["g_unknown"], dtype=torch.float64, device=prep["device"])
    with torch.no_grad():
        _, A, rhs = model.forward(t, g)
    return model, t, g, (A, rhs, g, model.b.get("_rhs_terms"))


def _assert_system(actual, expected):
    for a, b in zip(actual, expected):
        if b is None:
            assert a is None
        else:
            aa, bb = a.cpu().numpy(), b.cpu().numpy()
            scale = max(float(np.max(np.abs(bb))), 1e-14)
            np.testing.assert_allclose(aa, bb, rtol=0.0, atol=1e-12 * scale)


@pytest.mark.parametrize("solver,ground", [("vlm", False), ("vlm", True),
                                          ("linear", False), ("nonlinear", False)])
@pytest.mark.parametrize("backend", ["numpy", "numba", "cython", "torch"])
def test_system_only_matches_full_forward_without_load_work(monkeypatch, solver, ground, backend):
    if not kernels.available(backend, "cpu"):
        pytest.skip(f"Backend {backend} is not available.")
    prep = adjoint._prepare_case(*_case(solver, ground), "body", ("alpha", "q"), ("CL",))
    model, t, g, expected = _full_system(prep, None if backend == "torch" else backend)
    induced = model._induced
    calls = []

    def system_induced(*args, **kwargs):
        calls.append(1)
        assert solver == "nonlinear" and len(calls) == 1
        return induced(*args, **kwargs)

    def refuse_loads(*args, **kwargs):
        pytest.fail("The system check evaluated loads.")

    monkeypatch.setattr(model, "_induced", system_induced)
    monkeypatch.setattr(model, "_trefftz", refuse_loads)
    with torch.no_grad():
        outputs, A, rhs = model.forward(t, g, system_only=True)
    assert outputs == {}
    _assert_system((A, rhs, g, model.b.get("_rhs_terms")), expected)


@pytest.mark.parametrize("backend", ["numpy", "numba", "cython", "torch"])
def test_float64_check_uses_compiled_rows_and_skips_loads(monkeypatch, backend):
    if not kernels.available(backend, "cpu"):
        pytest.skip(f"Backend {backend} is not available.")
    kernels.set_vjp_backend(backend)
    method = "reference" if backend == "torch" else "kernels"
    prep = adjoint._prepare_case(*_case(ground=True), "body", ("alpha", "q"), ("CL",), method)
    _, _, _, expected = _full_system(prep)
    original = adjoint.TorchReference.forward
    calls = []

    def check_forward(self, t, g, *, system_only=False):
        calls.append((system_only, self.b.get("vjp_backend")))
        return original(self, t, g, system_only=system_only)

    monkeypatch.setattr(adjoint.TorchReference, "forward", check_forward)
    actual = adjoint.float64_check_system(prep, with_terms=True)
    _assert_system(actual, expected)
    expected_backend = kernels.default_backend("cpu") if backend == "torch" else backend
    assert calls == [(True, expected_backend)]


def test_system_check_keeps_reference_without_a_compiled_backend(monkeypatch):
    prep = adjoint._prepare_case(*_case(), "body", ("alpha",), ("CL",), "reference")
    _, _, _, expected = _full_system(prep)
    monkeypatch.setattr(kernels, "default_backend", lambda device: "torch")
    _assert_system(adjoint.float64_check_system(prep, with_terms=True), expected)


@pytest.mark.parametrize("case", ["fold", "mach", "camber"])
@pytest.mark.parametrize("backend,device", [
    ("numpy", "cpu"), ("numba", "cpu"), ("cython", "cpu"),
    pytest.param("warp", "cuda", marks=pytest.mark.gpu),
    pytest.param("torch_kernels", "cuda", marks=pytest.mark.gpu),
])
def test_system_check_with_fold_stretch_and_mean_line(case, backend, device):
    if not kernels.available(backend, device):
        pytest.skip(f"Backend {backend} is not available.")
    if device == "cuda":
        if not gpu.available():
            pytest.skip("The GPU pipelines are not available.")
        gpu.set_device("gpu")
    kernels.set_vjp_backend(backend)
    wing, cond, settings = _case()
    if case == "fold":
        cond.beta = 0.0
        cond.q = 0.0
    elif case == "mach":
        cond.mach = 0.3
    else:
        for section in wing.sections:
            section.shape = "2412"
    prep = adjoint._prepare_case(wing, cond, settings, "body", ("alpha",), ("CL",), "kernels")
    if case == "fold":
        assert prep["symmetric"]
    _, _, _, expected = _full_system(prep)
    _assert_system(adjoint.float64_check_system(prep, with_terms=True), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch_kernels"])
@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_system_check_gpu_parity(monkeypatch, backend, solver):
    if not gpu.available() or not kernels.available(backend, "cuda"):
        pytest.skip("The requested GPU backend is not available.")
    gpu.set_device("gpu")
    kernels.set_vjp_backend(backend)
    prep = adjoint._prepare_case(*_case(solver), "body", ("alpha", "q"), ("CL",), "kernels")
    _, _, _, expected = _full_system(prep)
    actual = adjoint.float64_check_system(prep, with_terms=True)
    _assert_system(actual, expected)
    assert actual[0].is_cuda
    assert actual[0].dtype == torch.float64
    assert adjoint._residual_check_float64(prep, actual) <= adjoint._float64_check_limit(prep)


@pytest.mark.parametrize("backend,device", [
    ("numpy", "cpu"), ("numba", "cpu"), ("cython", "cpu"), ("torch", "cpu"),
    pytest.param("warp", "cuda", marks=pytest.mark.gpu),
    pytest.param("torch_kernels", "cuda", marks=pytest.mark.gpu),
    pytest.param("torch", "cuda", marks=pytest.mark.gpu),
])
def test_system_only_check_keeps_gradients_identical(monkeypatch, backend, device):
    if not kernels.available(backend, device):
        pytest.skip(f"Backend {backend} is not available.")
    if device == "cuda":
        if not gpu.available():
            pytest.skip("The GPU pipelines are not available.")
        gpu.set_device("gpu")
    kernels.set_vjp_backend(backend)
    method = "reference" if backend == "torch" else "kernels"
    args = _case()
    actual = vt.gradients(*args, outputs=("CL", "CD", "Cm"), wrt=("alpha", "nodes"), method=method)

    def old_check(prep, with_terms=False):
        system = _full_system(prep)[3]
        return system if with_terms else system[:3]

    monkeypatch.setattr(adjoint, "float64_check_system", old_check)
    expected = vt.gradients(*args, outputs=("CL", "CD", "Cm"), wrt=("alpha", "nodes"), method=method)
    assert actual.values == expected.values
    for name in actual.jacobian:
        assert actual.jacobian[name]["alpha"] == expected.jacobian[name]["alpha"]
        for surface in actual.jacobian[name]["nodes"]:
            for edge in actual.jacobian[name]["nodes"][surface]:
                np.testing.assert_array_equal(actual.jacobian[name]["nodes"][surface][edge],
                                              expected.jacobian[name]["nodes"][surface][edge])
