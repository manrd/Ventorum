"""Regression tests for GPU memory recovery after unsteady assembly."""

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu

# The ring kernels need NVIDIA Warp. Skip this module where Warp is not installed.
pytest.importorskip("warp")

from ventorum.gpu import ring_kernels as RK  # noqa: E402
from ventorum.unsteady import timedomain as td  # noqa: E402
from ventorum.unsteady.harmonic import NOTE_GPU_OUT_OF_MEMORY, _HarmonicRingSystem  # noqa: E402

pytestmark = pytest.mark.gpu


@pytest.fixture
def gpu_device():
    """Restore device settings and release GPU buffers after each test."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    old_dev, old_prec = gpu.get_device(), gpu._precision
    try:
        yield
    finally:
        gpu.release()
        gpu.set_device(old_dev)
        gpu.set_precision(old_prec)


def _inputs(h=None):
    """Build a wing in m and a condition with speed in m/s and angles in rad."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=3.0, n_panels=4,
        controls=[vt.ControlSurface(
            name="flap", eta_start=0.0, eta_end=1.0,
            hinge_x_c=0.75, deflection=0.0,
        )],
        sections=[vt.WingSection(y_frac=0.0, chord=1.0),
                  vt.WingSection(y_frac=1.0, chord=1.0)],
    )
    return (
        vt.Aircraft(surfaces=[wing]),
        vt.FlightCondition(V_inf=20.0, alpha=np.radians(3.0), h=h),
        vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform"),
    )


def _assert_close(got, ref, tol=1e-10):
    """Compare arrays with a unit floor on the reference scale."""
    scale = max(1.0, float(np.max(np.abs(ref))))
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=tol * scale)


def _assert_recovery_notes(result, caught, failures):
    """Check the existing fallback warning and result notes."""
    memory_warnings = [w for w in caught if "out of memory" in str(w.message).lower()]
    if failures == 2:
        assert result.device == "cpu"
        assert result.precision == "float64"
        assert len(memory_warnings) == 1
        assert "twice" in str(memory_warnings[0].message)
        assert "CPU" in str(memory_warnings[0].message)
        assert result.notes.count(NOTE_GPU_OUT_OF_MEMORY) == 1
        assert result.trust is not None
        assert NOTE_GPU_OUT_OF_MEMORY in result.trust.warnings
    else:
        assert result.device == "gpu"
        assert not memory_warnings
        assert NOTE_GPU_OUT_OF_MEMORY not in result.notes


@pytest.mark.parametrize("api", ["time_response", "free_flight"])
@pytest.mark.parametrize("failures,precision", [(1, "float64"), (2, "float64"), (2, "float32")])
@pytest.mark.parametrize("loaded_start", [False, True])
def test_march_oom_after_successful_step(gpu_device, monkeypatch, api, failures, precision, loaded_start):
    """Restart the complete history after a late OOM, including coupled motion."""
    import torch

    inputs = _inputs(h=0.5 if loaded_start else None)
    kwargs = dict(n_steps=3, store="strengths")
    if api == "time_response":
        kwargs["motion"] = {"pitch": lambda t: 0.01 * np.sin(4.0 * t)}
    else:
        kwargs.update(mass=400.0, inertia=np.diag([80.0, 120.0, 180.0]), dofs=("z", "pitch"))
    if loaded_start:
        kwargs.update(
            initial_wake="steady", initial_wake_length=1.0,
            controls={"flap": lambda t: 0.02 * np.cos(4.0 * t)},
            gust=lambda points, t: np.broadcast_to([0.0, 0.0, 0.1 * t], points.shape).copy(),
        )
    solve = getattr(vt, api)
    gpu.set_device("cpu")
    ref = solve(*inputs, **kwargs)
    gpu.set_device("gpu")
    gpu.set_precision(precision)
    baseline = solve(*inputs, **kwargs)
    original = td._wake_normal_rhs_gpu
    original_advance = td._TimeDomainStepper._advance_gpu_step
    completed = []
    started = []
    injected = []

    def record_step(stepper, **kw):
        step = stepper.step
        started.append(step)
        result = original_advance(stepper, **kw)
        completed.append(step)
        return result

    def raise_late_oom(*args, **kw):
        # A steady starting wake also evaluates its RHS at step zero.
        if completed and started[-1] >= 1 and len(injected) < failures:
            injected.append(int(args[4]))
            raise torch.OutOfMemoryError("Injected CUDA out of memory during march")
        return original(*args, **kw)

    monkeypatch.setattr(td._TimeDomainStepper, "_advance_gpu_step", record_step)
    monkeypatch.setattr(td, "_wake_normal_rhs_gpu", raise_late_oom)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = solve(*inputs, **kwargs)
    assert len(injected) == failures
    assert completed[0] == 0
    _assert_recovery_notes(got, caught, failures)
    assert RK.device_bytes() == 0
    names = ["time", "CL", "CD", "CY", "Cl", "Cm", "Cn", "strip_cl",
             "gamma_bound", "gamma_wake", "wake_corners", "z", "pitch", "z_dot", "pitch_dot"]
    if api == "free_flight":
        names.extend(["aero_force_cg", "aero_moment_cg", "energy", "work", "angular_momentum"])
    for name in names:
        _assert_close(getattr(got, name), getattr(ref, name))
        if failures == 1:
            np.testing.assert_array_equal(getattr(got, name), getattr(baseline, name))


@pytest.mark.parametrize("h", [None, 0.5])
def test_harmonic_late_oom_rebuilds_float64(gpu_device, monkeypatch, h):
    """Retry float32 once, then rebuild all CPU data after a second OOM."""
    import torch

    inputs = _inputs(h=h)
    kwargs = dict(k=(0.0, 0.1), controls=("flap",))
    gpu.set_device("cpu")
    ref = vt.dynamic_derivatives(*inputs, **kwargs)
    gpu.set_device("gpu")
    gpu.set_precision("float32")
    baseline = vt.dynamic_derivatives(*inputs, **kwargs)
    original = _HarmonicRingSystem._solve_linear_batch_gpu
    for failures in (1, 2):
        injected = []

        def raise_late_oom(system, *args, injected=injected, failures=failures, **kw):
            if len(injected) < failures:
                assert system.device == "gpu"
                assert system.precision == "float32"
                assert system.A_bb is not None
                assert system.mean_state is not None
                injected.append(system.k0_pitch.CL)
                raise torch.OutOfMemoryError("Injected CUDA out of memory after harmonic assembly")
            return original(system, *args, **kw)

        monkeypatch.setattr(_HarmonicRingSystem, "_solve_linear_batch_gpu", raise_late_oom)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = vt.dynamic_derivatives(*inputs, **kwargs)
        assert len(injected) == failures
        _assert_recovery_notes(got, caught, failures)
        if failures == 1:
            assert got.precision == "float32"
        for group in ("derivatives", "k0", "mean_state"):
            for name, reference in getattr(ref, group).items():
                _assert_close(getattr(got, group)[name], reference, 1e-10 if failures == 2 else 2e-5)
                if failures == 1:
                    np.testing.assert_array_equal(getattr(got, group)[name], getattr(baseline, group)[name])
        for control, coefficients in ref.H_delta.items():
            for name, reference in coefficients.items():
                _assert_close(got.H_delta[control][name], reference, 1e-10 if failures == 2 else 2e-5)
                if failures == 1:
                    np.testing.assert_array_equal(got.H_delta[control][name], baseline.H_delta[control][name])
        gpu.release()
        assert RK.device_bytes() == 0
