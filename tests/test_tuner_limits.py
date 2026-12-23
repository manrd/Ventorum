"""Check the tuner with simulated memory limits, workloads and clocks."""

import ctypes
import io
import os
from itertools import count
from types import SimpleNamespace

import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.hardware import __main__, detector, profile, tuner
from ventorum.utils import parallel as par


@pytest.fixture(autouse=True)
def synthetic_clock(monkeypatch):
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    monkeypatch.setattr(tuner, "time", SimpleNamespace(perf_counter=count().__next__))


def test_windows_free_memory_uses_commit_and_ram(monkeypatch):
    monkeypatch.setattr(detector.platform, "system", lambda: "Windows")
    available = iter([(20, 5), (4, 21), (10, 0), None])

    def read(pointer):
        pair = next(available)
        if pair is None:
            return False
        stat = pointer._obj
        assert stat.dwLength == ctypes.sizeof(stat)
        stat.ullAvailPhys, stat.ullAvailPageFile = pair
        return True

    kernel = SimpleNamespace(GlobalMemoryStatusEx=read)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel), raising=False)
    assert [detector._available_memory_bytes() for _ in range(4)] == [5, 4, 0, None]


@pytest.mark.parametrize("info,expected", [
    ("MemTotal: 900 kB\nMemAvailable: 12 kB\n", 12 * 1024),
    ("MemTotal: 900 kB\n", None),
    ("MemAvailable: invalid kB\n", None),
])
def test_linux_available_memory(monkeypatch, info, expected):
    monkeypatch.setattr(detector.platform, "system", lambda: "Linux")
    monkeypatch.setattr(detector, "_sysconf_free_bytes", lambda: None)
    monkeypatch.setattr(detector, "open", lambda *a, **kw: io.StringIO(info), raising=False)
    assert detector._available_memory_bytes() == expected


@pytest.mark.parametrize("names,expected", [
    ({"SC_AVPHYS_PAGES": 1, "SC_PAGE_SIZE": 2}, 3 * 4096), ({"SC_PAGE_SIZE": 2}, None), ({}, None),
])
def test_other_systems_use_free_pages_when_they_exist(monkeypatch, names, expected):
    """macOS has no reading; other systems use the free pages when they exist."""
    monkeypatch.setattr(detector.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(os, "sysconf_names", names, raising=False)
    monkeypatch.setattr(os, "sysconf", lambda name: {"SC_AVPHYS_PAGES": 3, "SC_PAGE_SIZE": 4096}[name],
                        raising=False)
    assert detector._available_memory_bytes() is None
    monkeypatch.setattr(detector.platform, "system", lambda: "Linux")
    monkeypatch.setattr(detector, "open", lambda *a, **kw: io.StringIO("MemTotal: 9 kB\n"), raising=False)
    assert detector._available_memory_bytes() == expected


def test_memory_estimate_covers_the_peak_of_a_sweep():
    """Trace the numpy arrays of a CPU sweep with the numpy reference kernels."""
    import tracemalloc

    import numpy as np

    ac, st = tuner._wing(30, 6)
    n = par.estimate_panels(ac, st)
    data = {}
    with tuner._kernel_backend("numpy"), _cpu_device():
        vt.analyze_sweep(tuner._wing(30, 6)[0], np.linspace(-2.0, 6.0, 4), settings=st, n_jobs=1)
        tracemalloc.start()
        try:
            vt.analyze_sweep(ac, np.linspace(-4.0, 10.0, 12), settings=st, n_jobs=1)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    tuner._memory_limit(n, 1, "test", data, print)
    assert 8 * n * n < peak < data["bytes_per_worker"]
    print("sweep peak", peak, "bytes, estimate", data["bytes_per_worker"], "bytes per worker")


def _cpu_device():
    import contextlib

    @contextlib.contextmanager
    def device():
        old = gpu.get_device()
        gpu.set_device("cpu")
        try:
            yield
        finally:
            gpu.set_device(old)

    return device()


def _plans(monkeypatch, panels, memory, *, fail_at=None):
    calls, messages = [], []
    settings, records = ({"batch": {}, "sweep": {}} for _ in range(2))
    monkeypatch.setattr(detector, "_available_memory_bytes", memory)
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: fn())

    def trial(*args, n_jobs, **kwargs):
        calls.append(n_jobs)
        if n_jobs == fail_at:
            raise MemoryError
        return 1 / n_jobs

    monkeypatch.setattr(par, "run_cases", trial)
    monkeypatch.setattr(vt, "analyze_sweep", trial)
    ac, st = tuner._wing(10, 2)
    tuner._measure_plans("large", ac, st, panels, 12, settings, records, messages.append)
    return calls, messages, settings, records


def test_plans_fit_free_memory_and_check_again_for_sweep(monkeypatch):
    # The reported failure involved twelve large systems and little free commit.
    free = iter([8_700_000_000, 1])
    calls, messages, settings, records = _plans(monkeypatch, 3200, free.__next__)
    batch = records["batch"]["large"]
    assert 1 < max(calls) < 12
    assert settings["batch"]["large"]["workers"] == max(calls)
    assert max(calls) * batch["bytes_per_worker"] < batch["available_bytes"]
    assert not settings["sweep"] and "memory" in records["sweep"]["large"]["skipped"]
    assert any("batch" in s and "memory" in s for s in messages)
    assert any("sweep" in s and "skip" in s for s in messages)
    calls, _, _, smaller = _plans(monkeypatch, 1600, lambda: 8_700_000_000)
    assert max(calls) == 12
    from ventorum.aero.vortex import _CHUNK_BUDGET

    chunk = 8 * _CHUNK_BUDGET
    assert (smaller["batch"]["large"]["bytes_per_worker"] - chunk) * 4 == batch["bytes_per_worker"] - chunk


def test_unknown_memory_and_allocation_failure(monkeypatch):
    calls, messages, settings, records = _plans(monkeypatch, 3200, lambda: None)
    assert calls == [1, 2, 4, 8, 12] * 2
    assert all(settings[key]["large"]["workers"] == 12 for key in settings)
    assert all("unknown" in records[key]["large"]["memory_reason"] for key in settings)
    assert any("memory" in s for s in messages)
    calls, messages, settings, records = _plans(monkeypatch, 160, lambda: 2**32, fail_at=2)
    assert calls == [1, 2, 1, 2]
    for key in settings:
        assert settings[key]["large"]["workers"] == 1
        assert "MemoryError" in records[key]["large"]["memory_reason"]
    assert any("MemoryError" in s for s in messages)
    calls, _, settings, records = _plans(monkeypatch, None, lambda: 2**32, fail_at=1)
    assert calls == [1, 1]
    for key in settings:
        assert not settings[key] and "MemoryError" in records[key]["large"]["skipped"]


def test_memory_shortage_skips_batches_before_allocation(monkeypatch):
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 0)
    monkeypatch.setattr(tuner, "_batch_threads_solver", lambda *a: pytest.fail("started a batch"))
    messages = []
    ac, st = tuner._wing(10, 2)
    winner, data = tuner._measure_batch_threads("vlm", "small", ac, st, 2, messages.append)
    assert winner is None and "memory" in data["skipped"]
    split, data = tuner._measure_panel2d(False, 2, messages.append)
    assert not split and "memory" in data["skipped"]
    assert len(messages) == 2


def test_allocation_failure_during_batch_warmup(monkeypatch):
    def fail(*a, **kw):
        raise MemoryError

    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 2**32)
    monkeypatch.setattr(tuner, "_batch_threads_solver", lambda family: SimpleNamespace(
        build=lambda *a: None, solve_batch=fail))
    ac, st = tuner._wing(10, 2)
    winner, data = tuner._measure_batch_threads("linear", "small", ac, st, 2, print)
    assert winner is None and "MemoryError" in data["skipped"]


def test_tuner_options_reach_the_run(monkeypatch):
    import ventorum.hardware as hardware

    seen = []
    monkeypatch.setattr(hardware, "tune_machine", lambda **kw: seen.append(kw))
    assert __main__.main(["--quick", "--max-threads", "2", "--no-gpu"]) == 0
    assert seen == [{"quick": True, "max_threads": 2, "no_gpu": True}]
    with pytest.raises(SystemExit):
        __main__.main(["--max-threads", "one"])


def test_the_command_fails_when_the_profile_is_not_saved(monkeypatch):
    """A script that runs ``ventorum-tune`` must not take a lost profile for a saved one."""
    import ventorum.hardware as hardware

    monkeypatch.setattr(hardware, "tune_machine", lambda **kw: {"settings": {}, "saved": False})
    assert __main__.main(["--quick"]) == 1
    monkeypatch.setattr(hardware, "tune_machine", lambda **kw: {"settings": {}})
    assert __main__.main(["--quick"]) == 0


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_bad_load_cap_stops_before_tuning(monkeypatch, bad):
    monkeypatch.setattr(detector, "scan_hardware", lambda **kw: pytest.fail("started tuning"))
    with pytest.raises(ValueError, match="max.threads"):
        tuner.tune_machine(quick=True, save=False, max_threads=bad)


def test_quick_cpu_run_caps_the_work_and_flushes(monkeypatch):
    torch = pytest.importorskip("torch")
    import threadpoolctl
    from ventorum.sensitivity import kernels

    original = par.cpu_cores(), par.kernel_threads(), torch.get_num_threads(), gpu.get_device()
    monkeypatch.setenv("VENTORUM_TORCH_DEVICE", "cuda:1")
    monkeypatch.setattr(detector, "_detect_gpu_capabilities", lambda *args, **kwargs: {
        "name": "Test GPU", "available": True, "count": 1, "vram_gb": 8,
        "compute_capability": None, "cuda_version": None,
    })
    monkeypatch.setattr(detector, "_get_physical_cpu_cores", lambda n: 2)
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 2**32)
    lines = []
    monkeypatch.setattr(tuner, "print", lambda msg, **kw: lines.append((msg, kw)), raising=False)
    monkeypatch.setattr(tuner, "_CASES", {"small": (6, 2), "medium": (8, 2)})
    monkeypatch.setattr(tuner, "_grad_fn", lambda ac, st, device: lambda backend: None)
    monkeypatch.setattr(kernels, "available", lambda b, d: d == "cpu" or pytest.fail("CUDA VJP"))
    for name in ("_measure_gpu", "_measure_kernel_backend"):
        monkeypatch.setattr(tuner, name, lambda *args: pytest.fail("GPU measurement"))
    panel_calls = []
    measure_panel3d = tuner._measure_panel3d

    def panel(quick, say, no_gpu=False):
        panel_calls.append((quick, no_gpu))
        return measure_panel3d(quick, say, no_gpu=no_gpu)

    monkeypatch.setattr(tuner, "_measure_panel3d", panel)

    def check_cap(cls, ac, st, cores, quick):
        assert quick and cores == par.cpu_cores() == par.kernel_threads() == torch.get_num_threads() == 1
        assert par.plan_parallel(10, n_jobs="max").workers == 1
        assert gpu.get_device() == tuner._torch_device() == "cpu"
        assert all(lib["num_threads"] <= 1 for lib in threadpoolctl.threadpool_info() if lib["user_api"] == "blas")
        return {"tensor": "numba"}, {}

    monkeypatch.setattr(tuner, "_measure_kernels", check_cap)
    data = tuner.tune_machine(quick=True, max_threads=1, no_gpu=True, save=False)
    assert lines and all(kw.get("flush") is True for _, kw in lines)
    assert original == (par.cpu_cores(), par.kernel_threads(), torch.get_num_threads(), gpu.get_device())
    assert os.environ["VENTORUM_TORCH_DEVICE"] == "cuda:1"
    assert data["fingerprint"] == detector.get_machine_fingerprint()
    assert data["settings"]["torch_device"] == "cpu"
    assert "model" not in data["settings"]["gpu"]
    for name in ("gpu_kernels", "gpu"):
        assert "no-gpu" in data["measurements"][name]["skipped"]
    assert panel_calls == [(True, True)]
    assert data["measurements"]["panel3d"] == {"skipped": "quick mode"}
    assert set(data["settings"]["grad_vjp"]["small"]) == {"cpu"}
    assert data["settings"]["batch"]["small"] == {"workers": 1, "threads": 1}


def test_load_cap_restored_on_failure(monkeypatch):
    monkeypatch.delenv("VENTORUM_TORCH_DEVICE", raising=False)
    monkeypatch.setattr(detector, "scan_hardware", lambda **kw: None)
    original = par.cpu_cores(), par.kernel_threads(), gpu.get_device()

    def fail(*args):
        assert par.cpu_cores() == 1
        assert os.environ["VENTORUM_TORCH_DEVICE"] == "cpu"
        raise RuntimeError("interrupted")

    monkeypatch.setattr(tuner, "_tune_steps", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        tuner.tune_machine(quick=True, max_threads=1, no_gpu=True, save=False, verbose=False)
    assert original == (par.cpu_cores(), par.kernel_threads(), gpu.get_device())
    assert "VENTORUM_TORCH_DEVICE" not in os.environ


def test_cpu_only_skips_gpu_gradient_trials_even_when_available(monkeypatch):
    """Simulate the gradient step alone with both devices available."""
    from ventorum.sensitivity import kernels

    devices = []

    def gradient(ac, st, device):
        devices.append(device)
        return lambda backend: None

    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(kernels, "available", lambda *a: True)
    monkeypatch.setattr(tuner, "_grad_fn", gradient)
    monkeypatch.setattr(tuner, "_time_warm", tuner._time)
    for no_gpu in (True, False):
        devices.clear()
        choice, times = tuner._measure_grad_vjp("small", None, None, 1, print, no_gpu=no_gpu)
        # The GPU partials are built once per precision.
        assert devices == (["cpu"] if no_gpu else ["cpu", "cuda", "cuda"])
        assert set(choice) == set(times) == ({"cpu"} if no_gpu else {"cpu", "gpu"})


class _Clock:
    """Advance only when a synthetic workload runs."""

    def __init__(self):
        self.now = 0.0
        self.calls = []

    def perf_counter(self):
        return self.now

    def run(self, threads, duration):
        self.calls.append(threads)
        self.now += duration


@pytest.mark.parametrize("baseline,kept", [
    ((1.25, 1.25), True), ((1.03125, 1.03125), False), ((0.75, 1.5), False),
])
def test_interleaved_gain_must_exceed_noise(monkeypatch, baseline, kept):
    clock = _Clock()
    monkeypatch.setattr(tuner, "time", clock)
    trials = count()

    def run():
        threads = par.single_case_threads(160)
        duration = 1.0 if threads == 1 else baseline[next(trials) % 2]
        clock.run(threads, duration / 256)

    result = tuner._check_threads(run, 1, 2, 5, 0.05)
    assert result["kept"] is kept
    # One warm-up per side. The faster side needs 52 repeats to reach 0.2 s.
    assert result["pairs"] == 52
    assert clock.calls == [1, 2] + [1, 2, 2, 1] * 26
    assert result["noise_s"] == pytest.approx(abs(baseline[1] - baseline[0]) / 512)
    assert par._forced_single[0] is None
    print("paired check", result["pairs"], "pairs, kept", result["kept"])


def test_fixed_checks_drop_only_the_losing_entry(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(tuner, "time", clock)
    monkeypatch.setattr(par, "cpu_cores", lambda: 2)
    settings = {
        "single": {"small": {"threads": 1}, "medium": {"threads": 1}, "large": {"threads": 1}},
        "batch_threads": {"vlm": {"small": 1}, "linear": {"small": 1}, "nonlinear": {"small": 1}},
    }

    def solve(wing, *args, settings, **kw):
        panels = 2 * settings.n_panels * (settings.n_chord or 1)
        family = settings.solver_type
        threads = par.single_case_threads(panels, 33 if args else 1, family)
        slower = family == "linear" or panels > 400
        clock.run(threads, 1.0 if threads == 2 else 1.25 if slower else 0.75)

    monkeypatch.setattr(vt, "analyze", solve)
    monkeypatch.setattr(vt, "analyze_sweep", solve)
    hw = SimpleNamespace(fingerprint="test", public_dict=lambda: {})
    old = profile._cached
    messages = []
    for check in (tuner._self_check_single_threads, tuner._self_check_batch_threads):
        record = check(settings, hw, False, messages.append, profile, vt)
        assert (record["before"], record["after"]) == (3, 2)
        assert sorted(row["kept"] for row in record["workloads"].values()) == [False, True]
        pairs = [row["pairs"] for row in record["workloads"].values()]
        # Both checks use at least six pairs.
        assert pairs == [6, 6]
        print(check.__name__, "before", record["before"], "after", record["after"], "pairs", pairs)
        assert profile._cached is old
    assert set(settings["single"]) == {"small", "large"}
    assert settings["batch_threads"] == {"vlm": {"small": 1}, "nonlinear": {"small": 1}}
    assert any("slower" in line for line in messages)


def test_fixed_check_keeps_a_count_when_noise_explains_the_loss(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(tuner, "time", clock)
    monkeypatch.setattr(par, "cpu_cores", lambda: 2)
    durations = iter([1.0] + [0.75, 1.5] * 3)
    settings = {"single": {"small": {"threads": 1}}}

    def run(*args, **kw):
        threads = par.single_case_threads(160)
        clock.run(threads, next(durations) if threads == 1 else 1.0)

    monkeypatch.setattr(vt, "analyze", run)
    hw = SimpleNamespace(fingerprint="test", public_dict=lambda: {})
    result = tuner._self_check_single_threads(settings, hw, False, print, profile, vt)
    assert result["kept"] and settings["single"]["small"]["threads"] == 1
    row = result["workloads"]["single_vlm_n20_c4"]
    assert row["with_s"] > 1.02 * row["without_s"]
    assert row["noise_s"] > -row["gain_s"] > 0


def test_quick_run_checks_each_proposed_thread_count(monkeypatch):
    """Keep stable gains. Reject a noisy sweep without losing another solver family."""
    clock = _Clock()
    monkeypatch.setattr(tuner, "time", clock)
    monkeypatch.setattr(par, "cpu_cores", lambda: 2)
    monkeypatch.setattr(detector, "scan_hardware", lambda **kw: SimpleNamespace(
        fingerprint="test", public_dict=lambda: {}))
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 2**32)
    monkeypatch.setattr(tuner, "_CASES", {"small": (6, 2), "medium": (8, 2)})
    monkeypatch.setattr(tuner, "_measure_kernels", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(tuner, "_measure_plans", lambda *a: None)
    monkeypatch.setattr(tuner, "_grad_available", lambda: False)
    monkeypatch.setattr(tuner, "_gpu_info", lambda: {})
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: fn())
    trials = count()

    def trial(family):
        threads = par.single_case_threads(160)
        duration = 1.0 if threads == 1 else 1.25
        if family == "linear" and threads == 2:
            clock.run(threads, (1.5, 0.75)[next(trials) % 2])
        else:
            clock.run(threads, duration)
        return duration

    monkeypatch.setattr(vt, "analyze", lambda *a, **kw: trial("single"))
    monkeypatch.setattr(tuner, "_batch_threads_solver", lambda family: SimpleNamespace(
        build=lambda *a: None, solve_batch=lambda *a, **kw: trial(family)))
    data = tuner.tune_machine(quick=True, no_gpu=True, save=False, verbose=False)
    settings = data["settings"]
    assert settings["single"]["small"] == {"threads": 1}
    assert settings["batch_threads"]["vlm"] == {"small": 1, "medium": 1}
    assert "linear" not in settings["batch_threads"]
    measurements = data["measurements"]
    assert measurements["single"]["small"]["check"]["kept"]
    rejected = measurements["batch_threads"]["linear"]["small"]
    assert rejected["choice"] is None and not rejected["check"]["kept"]
    assert rejected["check"]["noise_s"] > 0
    assert measurements["thread_entries"]["batch_threads"] == {"proposed": 6, "confirmed": 4, "kept": 4}
    print("quick synthetic counts", measurements["thread_entries"])
