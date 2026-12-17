"""Check CUDA wake batches, device storage and loads of both time marches."""

import numpy as np
import pytest
from test_panel3d_unsteady import _wing

import ventorum as vt
from ventorum import gpu
from ventorum.geometry.lattice import build_lattice
from ventorum.unsteady.timedomain import _TimeDomainStepper

pytestmark = pytest.mark.gpu


@pytest.fixture
def cuda(monkeypatch):
    """Require CUDA and restore the device and precision after each check."""
    if not gpu.available():
        pytest.skip("The march needs CUDA.")
    import torch

    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float64")
    yield torch
    gpu.release()


@pytest.mark.slow
@pytest.mark.parametrize("solver", ["vlm", "panel3d"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_moving_wake_and_loads(cuda, solver, precision):
    """Compare a moving wake, its strengths and the Mach history peak with the CPU."""
    panel = solver == "panel3d"
    if panel and not gpu.warp_available():
        pytest.skip("The panel march needs Warp.")
    ac = _wing(n_span=4, section="0012")
    cond = vt.FlightCondition(V_inf=20.0, alpha=0.04)
    settings = vt.SolverSettings(solver_type=solver, n_chord=6, panel_cache=False)
    # Roll and yaw give nonzero lateral loads for the relative checks.
    motion = {"pitch": lambda t: t**2, "z": lambda t: 0.1 * t,
              "roll": lambda t: 0.12 + 0.7 * t, "yaw": lambda t: 0.08 + 0.15 * t}
    options = dict(n_steps=5, motion=motion, store="strengths")
    gpu.set_device("cpu")
    ref = vt.time_response(ac, cond, settings, **options)
    gpu.set_device("gpu")
    gpu.set_precision(precision)
    result = vt.time_response(ac, cond, settings, **options)
    assert ref.device == "cpu"
    assert (result.device, result.precision) == ("gpu", precision)
    strengths = ("mu_body", "mu_wake", "sigma_body", "cp") if panel else ("gamma_bound", "gamma_wake")
    tol = 1e-12 if precision == "float64" else 1e-5
    for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn", "strip_cl", "peak_local_mach", "wake_corners", *strengths):
        expected = getattr(ref, key)
        bound = max(1e-14, tol * np.max(np.abs(expected)))
        np.testing.assert_allclose(getattr(result, key), expected, rtol=0, atol=bound, err_msg=key)


@pytest.mark.parametrize("solver", ["vlm", "panel3d"])
def test_trial_reuses_storage_and_downloads_once(cuda, solver, monkeypatch):
    """Check one load transfer per trial and repeat the step after a device release."""
    ac = _wing(n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0.04)
    if solver == "panel3d":
        if not gpu.warp_available():
            pytest.skip("The panel march needs Warp.")
        from ventorum.gpu.panel_march import GPUPanelStepper

        settings = vt.SolverSettings(solver_type=solver, n_chord=6, panel_cache=False)
        core = GPUPanelStepper.from_aircraft(
            ac, cond, settings, backend="gpu", precision="float64", n_steps=6,
        )
        state = core._state
    else:
        core = _TimeDomainStepper.from_prescribed(
            build_lattice(ac, n_chord=4), cond, S_ref=ac.S_ref, b_ref=ac.b_ref,
            c_ref=ac.c_ref, ref_point=ac.ref_point, n_steps=6,
        )
        state = core._gpu_state

    def advance(pitch):
        return core.advance(
            x=0, y=0, z=0, roll=0, pitch=pitch, yaw=0,
            x_dot=0, y_dot=0, z_dot=0, roll_dot=0, pitch_dot=0, yaw_dot=0,
        )

    advance(0)
    advance(0.01)
    advance(0.02)
    saved = core.save_state()
    transfers = []
    cpu, item = cuda.Tensor.cpu, cuda.Tensor.item

    def download(tensor, *args, **kwargs):
        if tensor.is_cuda:
            transfers.append("cpu")
        return cpu(tensor, *args, **kwargs)

    def scalar(tensor, *args, **kwargs):
        if tensor.is_cuda:
            transfers.append("item")
        return item(tensor, *args, **kwargs)

    pose = state.tensors["pose"]
    with monkeypatch.context() as patch:
        patch.setattr(cuda.Tensor, "cpu", download)
        patch.setattr(cuda.Tensor, "item", scalar)
        trial = advance(0.03)
    assert transfers == ["cpu"]
    assert pose is state.tensors["pose"]
    expected = core.wake_corners()
    core.restore_state(saved)
    advance(-0.02)
    assert gpu.release() > 0
    core.restore_state(saved)
    repeat = advance(0.03)
    np.testing.assert_array_equal(core.wake_corners(), expected)
    np.testing.assert_array_equal(repeat.F_tot, trial.F_tot)
    np.testing.assert_array_equal(repeat.M_tot, trial.M_tot)
    core.release_gpu()


@pytest.mark.parametrize("blocks", [1, 2])
def test_panel_wake_batch(cuda, monkeypatch, blocks):
    """Keep the last partial sum separate from the attached wake columns."""
    if not gpu.warp_available():
        pytest.skip("The panel march needs Warp.")
    import warp as wp

    from ventorum.gpu import panel_march_wake as wake

    monkeypatch.setattr(wake, "_CHUNKS_PER_BLOCK", 2)
    rng = np.random.default_rng(5507)
    size = 2 * wake.RHS_CHUNK
    count = (blocks - 1) * size + wake.RHS_CHUNK + 3
    p, panels, jumps = [
        cuda.as_tensor(rng.normal(size=shape), device="cuda")
        for shape in ((19, 3), (count + 7, 4, 3), (count,))
    ]
    options = dict(half=True, plane=(np.array([0.0, 0.0, 1.0]), -0.8), far_ratio=5.0)
    matrix = wake.doublet_matrix_warp(p, panels[count:], **options)
    rhs = wake.doublet_rhs_warp(p, panels[:count], jumps, **options)
    launch = wp.launch
    calls = []

    def record(kernel, *args, **kwargs):
        calls.append(kernel)
        return launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", record)
    work = wake._wake_workspace(p, count, 7)
    first, potential = wake._march_wake(p, panels, jumps, work, **options)
    assert len(calls) == 2 * blocks
    assert cuda.equal(first, matrix)
    assert cuda.equal(potential, rhs)
