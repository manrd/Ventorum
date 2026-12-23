"""Check the worker plans with synthetic measurements and CPU limits."""

import ctypes
from types import SimpleNamespace

import pytest

import ventorum as vt
from ventorum.hardware import detector, profile, tuner
from ventorum.utils import parallel as par


def test_independent_cases_and_sweeps_have_separate_winners(monkeypatch):
    """A batched sweep can win even when two independent cases run faster in a pool."""
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    monkeypatch.setattr(par, "cpu_cores", lambda: 2)
    monkeypatch.setattr(par, "estimate_panels", lambda *args: 160)
    monkeypatch.setattr(detector, "scan_hardware", lambda **kw: SimpleNamespace(
        fingerprint="test", public_dict=lambda: {}))
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 2**32)
    monkeypatch.setattr(tuner, "time", SimpleNamespace(perf_counter=iter(range(100)).__next__))
    monkeypatch.setattr(tuner, "_measure_kernels", lambda *a, **kw: ({"tensor": "numpy"}, {}))
    monkeypatch.setattr(tuner, "_measure_batch_threads", lambda *a: (None, {}))
    monkeypatch.setattr(tuner, "_measure_kernel_backend", lambda *a: (None, {}))
    for name in ("_measure_gpu", "_measure_panel3d", "_measure_chunks"):
        monkeypatch.setattr(tuner, name, lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(tuner, "_gpu_info", lambda: {})
    monkeypatch.setattr(tuner, "_grad_available", lambda: False)
    monkeypatch.setattr(tuner, "_torch_device", lambda: None)
    monkeypatch.setattr(tuner, "_cython_threads", lambda: None)
    calls = []
    run_cases = par.run_cases

    def cases(func, items, n_panels, n_jobs):
        assert profile.tuned_setting("kernels", "small", "tensor") == "numpy"
        values = run_cases(func, items, n_panels, n_jobs)
        calls.append(("batch", n_jobs, values))
        return 3 - n_jobs

    def sweep(ac, alphas, settings, n_jobs):
        calls.append(("sweep", n_jobs, list(alphas)))
        return n_jobs

    monkeypatch.setattr(par, "run_cases", cases)
    monkeypatch.setattr(vt, "analyze", lambda ac, alpha_deg, settings: alpha_deg)
    monkeypatch.setattr(vt, "analyze_sweep", sweep)
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: abs(fn()))
    data = tuner.tune_machine(quick=True, save=False, verbose=False)
    for cls in ("small", "medium"):
        assert data["settings"]["batch"][cls] == {"workers": 2, "threads": 1}
        assert data["settings"]["sweep"][cls] == {"workers": 1, "threads": 2}
        for key, winner in (("batch", "2"), ("sweep", "1")):
            rates = data["measurements"][key][cls]["cases_per_second"]
            assert set(rates) == {"1", "2"}
            assert max(rates, key=rates.get) == winner
    for size in (8, 4):
        rows = [(kind, workers, angles) for kind, workers, angles in calls if len(angles) == size]
        assert {(kind, workers) for kind, workers, _ in rows} == {
            ("batch", 1), ("batch", 2), ("sweep", 1), ("sweep", 2)}
        assert all(angles == rows[0][2] and len(set(angles)) == size for _, _, angles in rows)


@pytest.mark.parametrize("batch_workers,sweep_workers", [(1, 2), (2, 1)])
def test_dispatch_uses_the_plan_for_the_workload(monkeypatch, batch_workers, sweep_workers):
    """A large enough VLM sweep and run_cases read different entries of the same profile."""
    monkeypatch.setattr(par, "cpu_cores", lambda: 2)
    settings = {
        "batch": {"medium": {"workers": batch_workers, "threads": 1}},
        "sweep": {"medium": {"workers": sweep_workers, "threads": 2 // sweep_workers}},
    }
    for plans in settings.values():
        plans["small"] = plans["medium"]
    monkeypatch.setattr(profile, "active_profile", lambda: {"settings": settings})
    monkeypatch.setattr("ventorum.aero.vortex.get_kernel_backend", lambda: "numba")

    def dispatch(_):
        with par.solve_threads(480):
            return par._dispatch_plan(480)

    assert par.run_cases(dispatch, range(3), 480) == [(batch_workers, 1, "profile")] * 3
    assert par.resolve_workers(3) == batch_workers
    ac, st = tuner._wing(30, 8)
    results = vt.analyze_sweep(ac, [1.0, 2.0], settings=st)
    assert [r.details["dispatch"]["workers"] for r in results] == [sweep_workers] * 2
    assert par.run_cases(dispatch, range(2), 480, 1) == [(1, 2, "user")] * 2


@pytest.mark.parametrize("jobs,source", [(1, "user"), ("auto", "profile")])
def test_serial_cases_apply_the_thread_count_of_each_solve(monkeypatch, jobs, source):
    """A serial plan sets the dispatch source. The solve selects its thread count."""
    monkeypatch.setattr(par, "cpu_cores", lambda: 2)
    monkeypatch.setattr("ventorum.aero.vortex.get_kernel_backend", lambda: "numba")
    settings = {
        "batch": {"small": {"workers": 1, "threads": 2}},
        "single": {"small": {"threads": 1}, "medium": {"threads": 2}},
        "batch_threads": {"vlm": {"small": 2}},
    }
    monkeypatch.setattr(profile, "active_profile", lambda: {"settings": settings})
    # Use a local counter even on a machine with one available Numba thread.
    count = [2]

    def set_threads(n):
        previous, count[0] = count[0], n
        return previous

    monkeypatch.setattr(par, "_set_kernel_threads", set_threads)
    monkeypatch.setattr(par, "kernel_threads", lambda: count[0])

    def dispatch(item):
        panels, batch = item
        with par.solve_threads(panels, batch, "vlm"):
            return par._dispatch_plan(panels, batch, "vlm")

    items = [(160, 1), (960, 1), (160, 3)]
    assert par.run_cases(dispatch, items, 160, jobs) == [(1, n, source) for n in (1, 2, 2)]
    with par.forced_single_threads(1):
        assert par.run_cases(dispatch, items, 160, jobs) == [(1, 1, source)] * 3
    assert count == [2]
    assert getattr(par._local, "plan", None) is None


@pytest.mark.parametrize("mask,limit,expected", [
    (0b101000, "8", 2), (0b101010, "2", 2), (1 << 40, "8", 1), (0, "2", 2),
])
def test_windows_affinity_and_numba_limit(monkeypatch, mask, limit, expected):
    """The plan counts set bits, including bits above the first 32 processors."""
    monkeypatch.delattr(par.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(par.os, "cpu_count", lambda: 64)
    monkeypatch.setenv("NUMBA_NUM_THREADS", limit)

    def affinity(handle, process, system):
        ctypes.cast(process, ctypes.POINTER(ctypes.c_size_t))[0] = mask
        return bool(mask)

    kernel = SimpleNamespace(GetCurrentProcess=lambda: -1, GetProcessAffinityMask=affinity)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel), raising=False)
    assert par.cpu_cores() == expected
    assert par.plan_parallel(64, n_jobs="max").workers == expected
    settings = {"single": {"small": {"threads": 32}}, "batch": {"small": {"workers": 12, "threads": 4}}}
    monkeypatch.setattr(profile, "active_profile", lambda: {"settings": settings})
    plan = par.plan_parallel(64)
    assert plan.workers * plan.threads_per_worker <= expected
    assert par.single_case_threads(100) == expected


def test_affinity_fallback_and_invalid_environment(monkeypatch):
    """Retain the OS count when the thread limit cannot be read."""
    monkeypatch.setattr(par.os, "sched_getaffinity", lambda pid: {0, 4, 7}, raising=False)
    monkeypatch.setenv("NUMBA_NUM_THREADS", "bad")
    assert par.cpu_cores() == 3
    monkeypatch.setenv("NUMBA_NUM_THREADS", "1")
    assert par.cpu_cores() == 1
    monkeypatch.delattr(par.os, "sched_getaffinity")
    monkeypatch.delattr(ctypes, "windll", raising=False)
    monkeypatch.setattr(par.os, "cpu_count", lambda: None)
    assert par.cpu_cores() == 1
