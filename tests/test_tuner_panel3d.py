# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the panel device cost model and its tuner measurements."""

from __future__ import annotations

import copy
from itertools import count
from types import SimpleNamespace

import numpy as np
import pytest

from ventorum import gpu
from ventorum.hardware import profile as prof
from ventorum.hardware import tuner
from ventorum.hardware.detector import get_machine_fingerprint


def _model():
    return {"n": [500, 2000, 6440], "cpu": [0.01, 0.1, 1.0],
            "gpu": [0.02, 0.05, 0.2], "winner": ["cpu", "gpu", "gpu"],
            "crossover_panels": 1000.0}


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    prof.reset_profile_cache()
    yield tmp_path
    prof.reset_profile_cache()


def test_panel_profile_round_trip(config_dir):
    entry = {"float32": _model()}
    data = {"schema": prof.SCHEMA_VERSION, "fingerprint": get_machine_fingerprint(),
            "settings": {"gpu": {"panel3d": entry}}}
    prof.save_profile(data)
    assert prof.SCHEMA_VERSION == 4
    assert prof.read_profile() == data
    assert prof.active_profile() == data
    assert prof.tuned_setting("gpu", "panel3d") == entry


@pytest.mark.parametrize("schema", [2, 3])
def test_old_profile_uses_panel_default(config_dir, monkeypatch, schema):
    prof.save_profile({"schema": schema, "fingerprint": get_machine_fingerprint(),
                       "settings": {"gpu": {"min_work": {"vlm": 1e99}}}})
    monkeypatch.setattr(gpu, "available", lambda: True)
    gpu.set_device("auto")
    assert prof.active_profile() is not None
    threshold = gpu.DEFAULT_PANEL3D_CROSSOVER
    for panels, expected in ((threshold - 1, False), (threshold, True)):
        decision, reason = gpu.use_gpu(panels ** 2, "panel3d", 1, panels, return_reason=True)
        assert decision is expected
        assert "panel3d default" in reason
        assert str(threshold) in reason


@pytest.mark.parametrize("panels, expected", [(500, False), (2000, True), (6440, True)])
def test_panel_dispatch_uses_its_profile(config_dir, monkeypatch, panels, expected):
    prof.save_profile({"schema": 4, "fingerprint": get_machine_fingerprint(),
                       "settings": {"gpu": {"panel3d": {"float32": _model()}}}})
    monkeypatch.setattr(gpu, "available", lambda: True)
    gpu.set_device("auto")
    gpu.set_precision("float32")
    try:
        decision, reason = gpu.use_gpu(panels ** 2, "panel3d", 1, panels, return_reason=True)
        assert decision is expected
        assert gpu.use_gpu(panels ** 2, "panel3d", 1, panels) is expected
        assert "profile gpu.panel3d.float32" in reason
        assert "1 configuration" in reason
        assert "5 %" in reason
        assert gpu.cost_model("panel3d") == _model()
    finally:
        gpu.set_precision("auto")


@pytest.mark.parametrize("gpu_time, expected", [(1.0 / 1.05, False), (0.96, False), (0.9, True)])
def test_panel_dispatch_requires_gain(monkeypatch, gpu_time, expected):
    model = _model()
    model.update(cpu=[1.0] * 3, gpu=[gpu_time] * 3)
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "cost_model", lambda family: model)
    gpu.set_device("auto")
    assert gpu.use_gpu(500 ** 2, "panel3d", 1, 500) is expected
    assert gpu.estimate_time(model, "cpu", 500, 7) == 7.0
    assert gpu.estimate_time(model, "gpu", 500, 7) == pytest.approx(7.0 * gpu_time)


@pytest.mark.parametrize("key, value", [
    ("n", [500, 500, 6440]), ("n", [500, float("nan"), 6440]),
    ("cpu", [1.0]), ("gpu", [0.1, -1.0, 0.2]),
    ("gpu", [0.1, float("inf"), 0.2]), ("winner", ["gpu"]),
])
def test_invalid_panel_entry_uses_default(config_dir, monkeypatch, key, value):
    model = _model()
    model[key] = value
    prof.save_profile({"schema": 4, "fingerprint": get_machine_fingerprint(),
                       "settings": {"gpu": {"panel3d": {"float32": model}}}})
    monkeypatch.setattr(gpu, "available", lambda: True)
    gpu.set_device("auto")
    gpu.set_precision("float32")
    try:
        assert gpu.cost_model("panel3d") is None
        assert "panel3d default" in gpu.use_gpu(1, "panel3d", 1, 500, return_reason=True)[1]
    finally:
        gpu.set_precision("auto")


def test_panel_entry_does_not_cross_precision(config_dir):
    prof.save_profile({"schema": 4, "fingerprint": get_machine_fingerprint(),
                       "settings": {"gpu": {"panel3d": {"float32": _model()}}}})
    gpu.set_precision("float64")
    try:
        assert gpu.cost_model("panel3d") is None
    finally:
        gpu.set_precision("auto")


def test_panel_tuner_measures_cpu_lu_without_cuda(monkeypatch):
    """A CPU-only machine gets the CPU LU entry, and no GPU cost model."""
    pytest.importorskip("numba")
    monkeypatch.setattr(gpu, "available", lambda: False)
    monkeypatch.setattr(tuner, "_PANEL3D_CASES", [(2, 2)])
    lines = []
    settings, measurements = tuner._measure_panel3d(False, lines.append)
    choice = measurements["cpu_lu"]["choice"]
    assert choice in ("scipy", "torch")
    assert settings == {"cpu_lu": choice}
    assert gpu.get_precision() not in settings
    assert measurements["gpu_skipped"] == "GPU is not available"
    assert measurements["rows"] == [] and measurements["seconds"] == 0.0
    assert any(line.startswith("cpu_lu") for line in lines)


def test_panel_tuner_no_gpu_still_measures_cpu_lu(monkeypatch):
    """A --no-gpu run measures the CPU LU step: only the GPU rows are skipped."""
    pytest.importorskip("numba")
    monkeypatch.setattr(gpu, "available", lambda: pytest.fail("GPU check in a --no-gpu run"))
    monkeypatch.setattr(gpu, "has_kernels", lambda family: pytest.fail("GPU check in a --no-gpu run"))
    monkeypatch.setattr(tuner, "_PANEL3D_CASES", [(2, 2)])
    lines = []
    settings, measurements = tuner._measure_panel3d(False, lines.append, no_gpu=True)
    choice = measurements["cpu_lu"]["choice"]
    assert choice in ("scipy", "torch")
    assert settings == {"cpu_lu": choice}
    assert gpu.get_precision() not in settings
    assert measurements["gpu_skipped"] == "GPU rows skipped (--no-gpu)"
    assert measurements["rows"] == [] and measurements["seconds"] == 0.0
    assert any(line.startswith("cpu_lu") for line in lines)


def test_panel_tuner_gpu_entries_are_unchanged(monkeypatch):
    """With a usable GPU the panel entry keeps its keys, next to the CPU LU choice."""
    monkeypatch.setattr(tuner, "time", SimpleNamespace(perf_counter=count().__next__))
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "has_kernels", lambda family: True)
    monkeypatch.setattr(tuner, "_PANEL3D_CASES", [(2, 2)])
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: 1.0)
    monkeypatch.setattr(tuner, "_time_warm", lambda fn, repeats, warm_seconds=0.5: 2.0)
    monkeypatch.setattr(tuner, "_measure_cpu_lu", lambda say: ("scipy", {"choice": "scipy"}))
    settings, measurements = tuner._measure_panel3d(False, lambda *args: None)
    entry = settings[gpu.get_precision()]
    assert set(settings) == {gpu.get_precision(), "cpu_lu"}
    assert set(entry) == {"n", "cpu", "gpu", "winner", "crossover_panels", "cpu_lu"}
    assert entry["cpu_lu"] == settings["cpu_lu"] == "scipy"
    assert set(measurements) == {"rows", "seconds", "cpu_lu"}


def test_panel_tuner_checks_numba_before_gpu(monkeypatch):
    """A missing Numba is reported before any GPU check."""
    import builtins

    real_import = builtins.__import__

    def without_numba(name, *args, **kwargs):
        if name == "numba":
            raise ImportError("Numba is not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(gpu, "available", lambda: False)
    monkeypatch.setattr(gpu, "has_kernels", lambda family: pytest.fail("GPU check before the Numba check"))
    monkeypatch.setattr(builtins, "__import__", without_numba)
    assert tuner._measure_panel3d(False, print) == ({}, {"skipped": "Numba is not available"})


def test_panel_tuner_quick_keeps_default():
    settings, measurements = tuner._measure_panel3d(True, print)
    assert settings == {}
    assert measurements == {"skipped": "quick mode"}


def test_panel_tuner_skips_without_numba(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def without_numba(name, *args, **kwargs):
        if name == "numba":
            raise ImportError("Numba is not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(builtins, "__import__", without_numba)
    assert tuner._measure_panel3d(False, print) == ({}, {"skipped": "Numba is not available"})


def test_panel_default_without_explicit_count(config_dir, monkeypatch):
    monkeypatch.setattr(gpu, "available", lambda: True)
    gpu.set_device("auto")
    threshold = gpu.DEFAULT_PANEL3D_CROSSOVER
    assert gpu.use_gpu(3 * threshold ** 2, "panel3d", 3)
    assert not gpu.use_gpu(3 * (threshold - 1) ** 2, "panel3d", 3)
    assert gpu.use_gpu(3 * threshold ** 2, "panel3d", 3, return_reason=True)[0]


@pytest.mark.parametrize("check_gpu, expected", [(0.5, "gpu"), (1.03, "cpu"), (0.96, "cpu")])
def test_panel_tuner_self_check(monkeypatch, check_gpu, expected):
    monkeypatch.setattr(tuner, "time", SimpleNamespace(perf_counter=count().__next__))
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(tuner, "_PANEL3D_CASES", [(2, 2)])
    cpu_times = iter([1.0, 1.0])
    gpu_times = iter([0.5, check_gpu])
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: next(cpu_times))
    monkeypatch.setattr(tuner, "_time_warm", lambda fn, repeats, warm_seconds=0.5: next(gpu_times))
    settings, measurements = tuner._measure_panel3d(False, lambda *args: None)
    entry = settings[gpu.get_precision()]
    assert entry["winner"] == [expected]
    assert measurements["rows"][0]["self_check"]["kept"] is (expected == "gpu")
    assert (entry["crossover_panels"] is not None) is (expected == "gpu")
    assert entry["gpu"][0] == max(0.5, check_gpu)


def test_panel_tuner_cpu_winner_needs_no_self_check(monkeypatch):
    monkeypatch.setattr(tuner, "time", SimpleNamespace(perf_counter=count().__next__))
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(tuner, "_PANEL3D_CASES", [(2, 2)])
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: 1.0)
    monkeypatch.setattr(tuner, "_time_warm", lambda fn, repeats, warm_seconds=0.5: 2.0)
    settings, measurements = tuner._measure_panel3d(False, lambda *args: None)
    assert settings[gpu.get_precision()]["winner"] == ["cpu"]
    assert measurements["rows"][0]["self_check"] == {"skipped": "CPU wins the gain gate"}


@pytest.mark.parametrize("backend", ["numba", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_panel_tuner_workload_is_cold(backend):
    if backend == "gpu" and not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    mesh, run = tuner._panel3d_workload(3, 4, backend, "float32")
    first = run()
    second = run()
    assert len(mesh.panels) < 2000
    assert first["factorizations"] == second["factorizations"] == 1
    assert np.array_equal(first["cp"], second["cp"])
    assert np.isfinite(first["cp"]).all()


def test_panel_tuner_default_mesh_sizes():
    counts = [(2 * n_span + 1) * n_chord for n_span, n_chord in tuner._PANEL3D_CASES]
    assert counts == [510, 2025, 6440]


def test_panel_cost_model_does_not_change_lattice_model(config_dir):
    entry = _model()
    original = copy.deepcopy(entry)
    prof.save_profile({"schema": 4, "fingerprint": get_machine_fingerprint(),
                       "settings": {"gpu": {"panel3d": {"float32": entry}}}})
    assert gpu.cost_model("vlm") is None
    assert entry == original


@pytest.mark.parametrize("scipy_s, torch_s, expected", [
    ({"default": 1.0, "4 threads": 1.0}, {"default": 0.5, "4 threads": 0.5}, "torch"),
    ({"default": 1.0, "4 threads": 1.0}, {"default": 0.5, "4 threads": 3.9}, "scipy"),
    ({"default": 1.0, "4 threads": 1.0}, {"default": 2.0, "4 threads": 0.5}, "scipy"),
    ({"default": 1.0, "4 threads": 1.0}, {"default": 0.98, "4 threads": 0.5}, "scipy"),
    ({}, {}, "scipy"),
])
def test_cpu_lu_criterion(scipy_s, torch_s, expected):
    """PyTorch must win by more than the tie margin at every thread count."""
    assert tuner._pick_cpu_lu(scipy_s, torch_s) == expected


@pytest.mark.parametrize("slow_threads, expected", [("none", "torch"), ("four", "scipy"), ("default", "scipy")])
def test_cpu_lu_measure_uses_both_thread_counts(monkeypatch, slow_threads, expected):
    """The choice follows the timed LU steps of the largest mesh at both thread counts."""
    pytest.importorskip("torch")
    pytest.importorskip("numba")
    monkeypatch.setattr(tuner, "_PANEL3D_CASES", [(2, 2), (3, 2)])
    monkeypatch.setattr("ventorum.utils.parallel.cpu_cores", lambda: 8)
    calls = []

    def fake(solver, mat, rhs, backend, threads, repeats):
        calls.append((mat.shape[0], rhs.shape, backend, threads, repeats))
        if backend == "scipy":
            return 1.0
        slow = (slow_threads == "default" and threads is None) or (slow_threads == "four" and threads == 4)
        return 2.0 if slow else 0.5

    monkeypatch.setattr(tuner, "_cpu_lu_seconds", fake)
    choice, meas = tuner._measure_cpu_lu(lambda *args: None)
    assert choice == expected == meas["choice"]
    assert meas["sizes"] == [10, 14]
    assert meas["threads"] == ["default", "4 threads"]
    assert set(meas["scipy_seconds"]) == set(meas["torch_seconds"]) == {"default", "4 threads"}
    # Each mesh: both backends at the default count and at 4 threads, three
    # symmetric unit onsets, the repeats of the panel step.
    assert [(n, b, t) for n, _, b, t, _ in calls] == [
        (n, b, t) for n in (10, 14) for t in (None, 4) for b in ("scipy", "torch")
    ]
    assert all(shape == (n, 3) and r == tuner._PANEL3D_REPEATS for n, shape, _, _, r in calls)


def _blas_thread_counts():
    """Return the thread counts [-] of the BLAS libraries that are loaded now."""
    from threadpoolctl import threadpool_info

    return [lib["num_threads"] for lib in threadpool_info() if lib["user_api"] == "blas"]


@pytest.mark.parametrize("controller", ["threadpoolctl", "none"])
def test_lu_threads_limit_and_restore(monkeypatch, controller):
    """The thread limit is in force inside the block and is restored after it, also after an error."""
    torch = pytest.importorskip("torch")
    if controller == "none":
        # No BLAS controller: only the PyTorch threads are limited and restored.
        monkeypatch.setattr("ventorum.utils.parallel._blas_controller", lambda: None)
    default_threads = torch.get_num_threads()
    default_blas = _blas_thread_counts()
    threads = 1 if default_threads != 1 else 2
    with tuner._lu_threads(None):
        assert torch.get_num_threads() == default_threads
        assert _blas_thread_counts() == default_blas
    with tuner._lu_threads(threads):
        assert torch.get_num_threads() == threads
        if controller == "threadpoolctl":
            assert all(n <= threads for n in _blas_thread_counts())
    assert torch.get_num_threads() == default_threads
    assert _blas_thread_counts() == default_blas
    with pytest.raises(RuntimeError, match="step failed"), tuner._lu_threads(threads):
        raise RuntimeError("step failed")
    assert torch.get_num_threads() == default_threads
    assert _blas_thread_counts() == default_blas


def test_cpu_lu_step_times_copy_factor_and_solve(monkeypatch):
    """One timed LU step copies, factorizes and solves three columns, as a cold solve.

    Each step uses the requested LU backend (the type of its factors) and
    the requested thread limit (PyTorch and BLAS threads) while it runs;
    the solver and the limits are as before afterwards.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("numba")
    solver, mat, rhs = tuner._panel_lu_system(2, 2)
    events = []
    seen = []
    clock = count()

    def perf_counter():
        events.append("clock")
        return float(next(clock))

    monkeypatch.setattr(tuner, "time", SimpleNamespace(perf_counter=perf_counter))
    for name in ("_copy", "_factorize", "_lu_solve"):
        method = getattr(solver, name)

        def wrapped(*args, _name=name, _method=method):
            events.append(_name)
            if _name == "_lu_solve":
                assert args[1].shape == (mat.shape[0], 3)
            result = _method(*args)
            seen.append((_name, solver.cpu_lu, torch.get_num_threads(), _blas_thread_counts(),
                         type(result[0]) if _name == "_factorize" else None))
            return result

        monkeypatch.setattr(solver, name, wrapped)

    default_threads = torch.get_num_threads()
    default_blas = _blas_thread_counts()
    # A thread count that differs from the default: a step without the limit shows it.
    threads = 1 if default_threads != 1 else 2
    factor_types = {"scipy": np.ndarray, "torch": torch.Tensor}
    for backend in ("scipy", "torch"):
        events.clear()
        seen.clear()
        seconds = tuner._cpu_lu_seconds(solver, mat, rhs, backend, threads, 3)
        # One warm-up step, then three timed steps of one clock tick each.
        step = ["_copy", "_factorize", "_lu_solve"]
        assert events == step + ["clock", *step, "clock"] * 3
        assert seconds == 1.0
        assert len(seen) == 4 * len(step)
        for name, cpu_lu, torch_threads, blas, factor_type in seen:
            # The backend and the limits are in force during every step.
            assert cpu_lu == backend
            assert torch_threads == threads
            assert all(n <= threads for n in blas)
            if name == "_factorize":
                assert factor_type is factor_types[backend]
        assert solver.cpu_lu == "scipy"
        assert torch.get_num_threads() == default_threads
        assert _blas_thread_counts() == default_blas

    # The default thread count (None) sets no limit.
    seen.clear()
    tuner._cpu_lu_seconds(solver, mat, rhs, "torch", None, 1)
    assert seen and all(entry[2] == default_threads and entry[3] == default_blas for entry in seen)
