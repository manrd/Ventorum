# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the tuner GPU kernel-backend choice with the optional Tenuon candidates.

The GPU probes and the timings are replaced by test doubles: these tests run
without a GPU and without Tenuon. The profile is a temporary folder.
"""

from __future__ import annotations

import json

import pytest

from ventorum import gpu
from ventorum.gpu import tenuon_support as ts
from ventorum.hardware import profile as prof
from ventorum.hardware import tuner


def _record(ok=True):
    meta = {"version": "0.7.0", "gpu": "Test GPU",
            "capabilities": {"version": "0.7.0", "backends": ["cpu", "cuda"], "cuda_compiled": True,
                             "cusolver_compiled": True, "rocm_compiled": False, "rocsolver_compiled": False}}
    families = {name: True for name in ("lattice", "trefftz", "vjp", "panel3d", "panel2d", "bodies", "dense")}
    return {"parity": "ok" if ok else "failed", "version": meta["version"], "gpu": meta["gpu"],
            "capabilities": meta["capabilities"], "tolerances": {"float64": 1e-11},
            "worst": {}, "families": families if ok else {**families, "lattice": False},
            "errors": [] if ok else ["lattice.normal_free: relative error 1e-3 > tolerance 1e-11"],
            "seconds": 1.0}


def _report(ok=True):
    meta = _record(ok)
    families = {name: {"ok": True, "worst": {}, "cases": {}} for name in meta["families"]}
    if not ok:
        families["lattice"] = {"ok": False, "worst": {}, "cases": {}}
    return {"ok": ok, "parity": "ok" if ok else "failed", "version": meta["version"], "gpu": meta["gpu"],
            "capabilities": meta["capabilities"], "tolerances": {"float64": 1e-11},
            "worst": {}, "families": families,
            "errors": [] if ok else ["lattice.normal_free: relative error 1e-3 > tolerance 1e-11"],
            "seconds": 1.0}


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    prof.reset_profile_cache()
    yield tmp_path
    prof.reset_profile_cache()


@pytest.fixture
def gpu_doubles(monkeypatch, config_dir):
    """Replace the GPU probes, the kernel backend switch and the timers."""
    state = {"kb": "auto", "dev": "cpu", "times": {"warp": 1.0, "torch": 2.0, "tenuon": 0.5}}
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    monkeypatch.setattr(gpu, "_check_warp", lambda: (True, None))
    monkeypatch.setattr(gpu, "get_device", lambda: state["dev"])
    monkeypatch.setattr(gpu, "set_device", lambda d: state.__setitem__("dev", d))
    monkeypatch.setattr(gpu, "get_kernel_backend", lambda: state["kb"])
    monkeypatch.setattr(gpu, "set_kernel_backend", lambda k: state.__setitem__("kb", k))
    monkeypatch.setattr(tuner, "_time_warm", lambda fn, reps, warm=0.5: state["times"][state["kb"]])
    monkeypatch.setattr(ts, "tenuon_metadata", lambda: {"version": "0.7.0", "gpu": "Test GPU",
                                                        "capabilities": _record()["capabilities"]})
    monkeypatch.setattr(ts, "tenuon_capabilities", lambda: _record()["capabilities"])
    monkeypatch.setattr(gpu, "tenuon_available", lambda: (True, None))
    monkeypatch.setattr(gpu, "_tenuon_record_state", lambda: ("ok", None, _record()))
    monkeypatch.setattr(gpu, "check_tenuon_parity", lambda families=None, device=None, record=True: _report(True))
    return state


def test_tuner_tenuon_must_beat_the_incumbent(gpu_doubles):
    """Tenuon is timed at float64 only, and wins only by more than the tie margin."""
    say = []
    state = gpu_doubles
    choice, meas = tuner._measure_kernel_backend(True, say.append)
    assert choice == {"float32": "warp", "float64": "tenuon"}
    assert meas["choice"] == choice
    assert set(meas["seconds"]) == {"float32", "float64"}
    assert set(meas["seconds"]["float32"]) == {"warp", "torch"}
    assert set(meas["seconds"]["float64"]) == {"warp", "torch", "tenuon"}
    assert meas["tenuon_record"]["parity"] == "ok"
    assert state == {"kb": "auto", "dev": "cpu", "times": state["times"]}
    # Within the tie margin (Tenuon 2 % faster than Warp) the incumbent Warp stays at float64.
    state["times"]["tenuon"] = 0.98
    assert tuner._measure_kernel_backend(True, say.append)[0] == {"float32": "warp", "float64": "warp"}
    # More than 3 % faster: Tenuon wins at float64; a float32 choice is never Tenuon.
    state["times"]["tenuon"] = 0.95
    assert tuner._measure_kernel_backend(True, say.append)[0] == {"float32": "warp", "float64": "tenuon"}
    # PyTorch is much faster than Warp: the incumbent is PyTorch, and Tenuon must beat it at float64.
    state["times"] = {"warp": 5.0, "torch": 1.0, "tenuon": 1.02}
    assert tuner._measure_kernel_backend(True, say.append)[0] == {"float32": "torch", "float64": "torch"}
    state["times"]["tenuon"] = 0.9
    assert tuner._measure_kernel_backend(True, say.append)[0] == {"float32": "torch", "float64": "tenuon"}


def test_tuner_times_tenuon_only_in_float64_and_stores_per_precision(gpu_doubles, monkeypatch):
    """A fake timer records the precision of every timed candidate: Tenuon runs only at float64."""
    say = []
    state = gpu_doubles
    state["prec"] = "auto"
    seen = []

    def timed(fn, reps, warm=0.5):
        seen.append((state["prec"], state["kb"]))
        return state["times"][state["kb"]]

    monkeypatch.setattr(gpu, "get_precision", lambda: state["prec"])
    monkeypatch.setattr(gpu, "set_precision", lambda p: state.__setitem__("prec", p))
    monkeypatch.setattr(tuner, "_time_warm", timed)
    state["times"] = {"warp": 1.0, "torch": 2.0, "tenuon": 0.5}
    choice, meas = tuner._measure_kernel_backend(True, say.append)
    assert choice == {"float32": "warp", "float64": "tenuon"}
    assert ("float32", "tenuon") not in seen
    assert all(p == "float64" for p, kb in seen if kb == "tenuon")
    assert {"float32", "float64"} <= {p for p, _ in seen}
    assert meas["seconds"].keys() == {"float32", "float64"}
    assert state["prec"] == "auto"
    assert state["kb"] == "auto" and state["dev"] == "cpu"


def test_tuner_tenuon_without_warp_keeps_torch_on_a_tie(monkeypatch, config_dir):
    """Where Warp cannot run, PyTorch is the incumbent and wins a tie with Tenuon at float64."""
    state = {"kb": "auto", "dev": "cpu", "times": {"torch": 1.0, "tenuon": 1.0}}
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "warp_available", lambda: False)
    monkeypatch.setattr(gpu, "_check_warp", lambda: (False, "NVIDIA Warp cannot run on this GPU (test)."))
    monkeypatch.setattr(gpu, "get_device", lambda: state["dev"])
    monkeypatch.setattr(gpu, "set_device", lambda d: state.__setitem__("dev", d))
    monkeypatch.setattr(gpu, "get_kernel_backend", lambda: state["kb"])
    monkeypatch.setattr(gpu, "set_kernel_backend", lambda k: state.__setitem__("kb", k))
    monkeypatch.setattr(tuner, "_time_warm", lambda fn, reps, warm=0.5: state["times"][state["kb"]])
    monkeypatch.setattr(ts, "tenuon_metadata", lambda: {"version": "0.7.0", "gpu": "Test GPU",
                                                        "capabilities": _record()["capabilities"]})
    monkeypatch.setattr(ts, "tenuon_capabilities", lambda: _record()["capabilities"])
    monkeypatch.setattr(gpu, "tenuon_available", lambda: (True, None))
    monkeypatch.setattr(gpu, "_tenuon_record_state", lambda: ("ok", None, _record()))
    monkeypatch.setattr(gpu, "check_tenuon_parity", lambda families=None, device=None, record=True: _report(True))
    say = []
    choice, meas = tuner._measure_kernel_backend(True, say.append)
    assert choice == {"float32": "torch", "float64": "torch"}
    assert set(meas["seconds"]["float32"]) == {"torch"}
    assert set(meas["seconds"]["float64"]) == {"torch", "tenuon"}
    state["times"]["tenuon"] = 0.9
    assert tuner._measure_kernel_backend(True, say.append)[0] == {"float32": "torch", "float64": "tenuon"}


def test_tuner_tenuon_not_timed_when_parity_failed(gpu_doubles, monkeypatch):
    """The tuner measures again after a failed record: a failed check keeps Tenuon out of the timings."""
    say = []
    state = gpu_doubles
    calls = []

    def recheck(families=None, device=None, record=True):
        calls.append(record)
        return _report(False)

    monkeypatch.setattr(gpu, "check_tenuon_parity", recheck)
    monkeypatch.setattr(gpu, "_tenuon_record_state", lambda: (
        "failed", "Tenuon is not chosen: the parity check of this machine failed.", _record(ok=False)))
    state["times"] = {"warp": 1.0, "torch": 2.0, "tenuon": 0.1}
    choice, meas = tuner._measure_kernel_backend(True, say.append)
    assert calls == [False]
    assert choice == {"float32": "warp", "float64": "warp"}
    assert set(meas["seconds"]["float32"]) == {"warp", "torch"}
    assert set(meas["seconds"]["float64"]) == {"warp", "torch"}
    assert "lattice.normal_free" in meas["tenuon_reason"]
    assert meas["tenuon_record"]["parity"] == "failed"


def test_tuner_remeasures_and_returns_the_new_record(gpu_doubles, monkeypatch):
    """A tuner measurement runs the parity check even when an ok record is stored."""
    say = []
    calls = []

    def recheck(families=None, device=None, record=True):
        calls.append(record)
        return _report(True)

    monkeypatch.setattr(gpu, "check_tenuon_parity", recheck)
    monkeypatch.setattr(gpu, "_tenuon_record_state", lambda: ("ok", None, _record(True)))
    choice, meas = tuner._measure_kernel_backend(True, say.append)
    assert calls == [False]
    assert choice == {"float32": "warp", "float64": "tenuon"}
    assert meas["tenuon_record"]["parity"] == "ok"


def test_tuner_uses_its_new_record_and_not_an_older_one_in_memory(config_dir, monkeypatch):
    """An older failed check of this process does not keep Tenuon out of a tuner run whose check passes, and v.v."""
    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import detector

    meta = {"version": "0.7.0", "gpu": "Test GPU", "capabilities": _record()["capabilities"]}
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    monkeypatch.setattr(gpu, "_status", (True, None))
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    monkeypatch.setattr(gpu, "tenuon_available", lambda: (True, None))
    monkeypatch.setattr(gpu, "_kernels", "auto")
    monkeypatch.setattr(gpu, "_device", "cpu")
    monkeypatch.setattr(gpu, "_precision", "auto")
    monkeypatch.setattr(ts, "tenuon_metadata", lambda: dict(meta))
    monkeypatch.setattr(ts, "tenuon_capabilities", lambda: dict(meta["capabilities"]))
    seconds = {"warp": 1.0, "torch": 2.0, "tenuon": 0.5}
    monkeypatch.setattr(tuner, "_time_warm", lambda fn, reps, warm=0.5: seconds[gpu.kernel_backend("lattice")])
    for older, newer in ((False, True), (True, False)):
        # A check of this process that was recorded before the tuner run (without a profile: the parity file and memory).
        tenuon_parity.record_tenuon_parity(_report(older))
        assert gpu._tenuon_record_state()[0] == ("ok" if older else "failed")
        monkeypatch.setattr(tenuon_parity, "check_tenuon_parity", lambda ok=newer, **kwargs: _report(ok))
        choice, meas = tuner._measure_kernel_backend(True, [].append)
        assert choice == {"float32": "warp", "float64": "tenuon" if newer else "warp"}
        assert ("tenuon" in meas["seconds"]["float64"]) is newer
        assert meas["tenuon_record"]["parity"] == ("ok" if newer else "failed")
        # The record of the tuner run is the newest one of this process, also when the run saves no profile.
        assert gpu._tenuon_record_state()[0] == ("ok" if newer else "failed")
        assert (gpu._kernels, gpu._device, gpu._precision) == ("auto", "cpu", "auto")


@pytest.mark.parametrize("error", [RuntimeError("CUDA error: out of memory"), ValueError("bad shape")])
def test_tuner_tenuon_timing_error_skips_the_candidate(gpu_doubles, monkeypatch, error):
    """An error inside a Tenuon timing call drops Tenuon and keeps the incumbent backend."""
    say = []
    state = gpu_doubles
    calls = {"tenuon": 0}

    def timed(fn, reps, warm=0.5):
        if state["kb"] == "tenuon":
            calls["tenuon"] += 1
            if calls["tenuon"] > 1:
                raise error
            return 0.1
        return state["times"][state["kb"]]

    monkeypatch.setattr(tuner, "_time_warm", timed)
    choice, meas = tuner._measure_kernel_backend(True, say.append)
    assert choice == {"float32": "warp", "float64": "warp"}
    assert calls["tenuon"] == 2
    assert set(meas["seconds"]["float32"]) == {"warp", "torch"}
    assert set(meas["seconds"]["float64"]) == {"warp", "torch"}
    assert "tenuon" not in meas["seconds"]["float64"]
    assert "Tenuon" in meas["tenuon_reason"]
    assert state == {"kb": "auto", "dev": "cpu", "times": state["times"]}


def test_tuner_runs_the_parity_check_once_without_writing_a_profile(gpu_doubles, monkeypatch):
    """A missing record runs the parity check (not recorded to the file by the timing step)."""
    say = []
    state = gpu_doubles
    state["times"] = {"warp": 1.0, "torch": 2.0, "tenuon": 0.5}
    calls = []

    def check(*, record=False):
        calls.append(record)
        return _report(True)

    monkeypatch.setattr(gpu, "check_tenuon_parity", check)
    monkeypatch.setattr(gpu, "_tenuon_record_state", lambda: ("missing", "no record", None))
    choice, meas = tuner._measure_kernel_backend(True, say.append)
    assert calls == [False]
    assert choice == {"float32": "warp", "float64": "tenuon"}
    assert meas["tenuon_record"]["parity"] == "ok"
    assert meas["tenuon_record"]["version"] == "0.7.0"
    assert not (prof.config_dir() / prof.PROFILE_FILENAME).exists()


def test_tuner_failed_parity_check_is_not_timed(gpu_doubles, monkeypatch):
    """A failed parity check skips the Tenuon timing and records the measured errors."""
    say = []
    state = gpu_doubles
    state["times"] = {"warp": 1.0, "torch": 2.0, "tenuon": 0.1}
    monkeypatch.setattr(gpu, "check_tenuon_parity", lambda *, record=False: _report(False))
    monkeypatch.setattr(gpu, "_tenuon_record_state", lambda: ("missing", "no record", None))
    choice, meas = tuner._measure_kernel_backend(True, say.append)
    assert choice == {"float32": "warp", "float64": "warp"}
    assert set(meas["seconds"]["float32"]) == {"warp", "torch"}
    assert set(meas["seconds"]["float64"]) == {"warp", "torch"}
    assert "lattice.normal_free" in meas["tenuon_reason"]
    assert meas["tenuon_record"]["parity"] == "failed"


@pytest.mark.parametrize("save", [True, False])
def test_tuner_removes_the_gpu_parity_file_entry_it_replaced(monkeypatch, tmp_path, save):
    """A saved tuner run with a new GPU record removes the GPU entry of tenuon_parity.json; nothing else."""
    import itertools
    import json
    from types import SimpleNamespace

    import ventorum as vt
    from ventorum.gpu import tenuon_parity as gpu_parity
    from ventorum.hardware import detector
    from ventorum.utils import parallel as par
    from ventorum.utils import tenuon_parity as cpu_parity
    from ventorum.utils import tenuon_parity_store as store

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    prof.reset_profile_cache()
    record = _record(True)
    monkeypatch.setattr(par, "cpu_cores", lambda: 1)
    monkeypatch.setattr(par, "estimate_panels", lambda *args: 160)
    monkeypatch.setattr(detector, "scan_hardware", lambda **kw: SimpleNamespace(
        fingerprint="test", public_dict=lambda: {}))
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test")
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 2**32)
    monkeypatch.setattr(tuner, "time", SimpleNamespace(perf_counter=itertools.count().__next__))
    monkeypatch.setattr(tuner, "_measure_kernels", lambda *a, **kw: ({"tensor": "numpy"}, {}))
    monkeypatch.setattr(tuner, "_measure_plans", lambda *a, **kw: None)
    monkeypatch.setattr(tuner, "_measure_batch_threads", lambda *a: (None, {}))
    monkeypatch.setattr(tuner, "_measure_kernel_backend", lambda *a: (
        {"float32": "warp", "float64": "tenuon"},
        {"choice": {"float32": "warp", "float64": "tenuon"}, "seconds": {}, "tenuon_record": record}))
    monkeypatch.setattr(tuner, "_measure_gpu", lambda *a, **kw: ({"available": True, "precision": "float64"}, {}))
    monkeypatch.setattr(tuner, "_measure_panel3d", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(tuner, "_measure_chunks", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(tuner, "_gpu_info", lambda: {})
    monkeypatch.setattr(tuner, "_grad_available", lambda: False)
    monkeypatch.setattr(tuner, "_torch_device", lambda: None)
    monkeypatch.setattr(tuner, "_cython_threads", lambda: None)
    monkeypatch.setattr(vt, "analyze", lambda ac, alpha_deg, settings: alpha_deg)
    monkeypatch.setattr(vt, "analyze_sweep", lambda ac, alphas, settings, n_jobs: n_jobs)
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: 1.0)
    # An older failed GPU entry and a CPU entry that this run does not measure (no CPU Tenuon step).
    path = tmp_path / "tenuon_parity.json"
    gpu_keys = {"ventorum_version": vt.__version__, "check_suite": gpu_parity.CHECK_SUITE_VERSION}
    cpu_keys = {"ventorum_version": vt.__version__, "check_suite": cpu_parity.CHECK_SUITE_VERSION}
    path.write_text(json.dumps({
        "schema": 1,
        "gpu": {"version": "0.7.0", "capability_key": "k", "fingerprint": "test", "gpu": "Test GPU",
                **gpu_keys, "record": _record(False)},
        "cpu": {"version": "0.7.0", "capability_key": "c", "fingerprint": "test", **cpu_keys,
                "record": {"parity_ok": False}},
    }), encoding="utf-8")
    store.reset_cache()
    try:
        tuner.tune_machine(quick=True, save=save, verbose=False)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert "cpu" in data
        assert ("gpu" in data) is (not save)
        if save:
            assert prof.read_profile()["settings"]["gpu"]["tenuon"] == record
    finally:
        store.reset_cache()
        prof.reset_profile_cache()


def test_tuner_stores_the_tenuon_record_in_the_profile(monkeypatch, tmp_path):
    """A tuner run with an ok parity record writes settings.gpu.tenuon and its measurement."""
    from types import SimpleNamespace

    import ventorum as vt
    from ventorum.hardware import detector
    from ventorum.utils import parallel as par

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    prof.reset_profile_cache()
    record = _record(True)
    monkeypatch.setattr(par, "cpu_cores", lambda: 1)
    monkeypatch.setattr(par, "estimate_panels", lambda *args: 160)
    monkeypatch.setattr(detector, "scan_hardware", lambda **kw: SimpleNamespace(
        fingerprint="test", public_dict=lambda: {}))
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test")
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 2**32)
    monkeypatch.setattr(tuner, "time", SimpleNamespace(perf_counter=iter(range(200)).__next__))
    monkeypatch.setattr(tuner, "_measure_kernels", lambda *a, **kw: ({"tensor": "numpy"}, {}))
    monkeypatch.setattr(tuner, "_measure_plans", lambda *a, **kw: None)
    monkeypatch.setattr(tuner, "_measure_batch_threads", lambda *a: (None, {}))
    monkeypatch.setattr(tuner, "_measure_kernel_backend", lambda *a: (
        {"float32": "warp", "float64": "tenuon"},
        {"choice": {"float32": "warp", "float64": "tenuon"}, "seconds": {}, "tenuon_record": record}))
    monkeypatch.setattr(tuner, "_measure_gpu", lambda *a, **kw: ({"available": True, "precision": "float64"}, {}))
    monkeypatch.setattr(tuner, "_measure_panel3d", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(tuner, "_measure_chunks", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(tuner, "_gpu_info", lambda: {})
    monkeypatch.setattr(tuner, "_grad_available", lambda: False)
    monkeypatch.setattr(tuner, "_torch_device", lambda: None)
    monkeypatch.setattr(tuner, "_cython_threads", lambda: None)
    monkeypatch.setattr(vt, "analyze", lambda ac, alpha_deg, settings: alpha_deg)
    monkeypatch.setattr(vt, "analyze_sweep", lambda ac, alphas, settings, n_jobs: n_jobs)
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: 1.0)
    prof.save_profile({"schema": prof.SCHEMA_VERSION, "fingerprint": "test",
                       "settings": {"gpu": {"tenuon": _record(False)}}, "measurements": {}})
    prof.reset_profile_cache()
    data = tuner.tune_machine(quick=True, save=True, verbose=False)
    assert data["schema"] == prof.SCHEMA_VERSION == 5
    assert data["settings"]["gpu"]["tenuon"] == record
    assert data["measurements"]["gpu_tenuon_parity"] == record
    assert data["settings"]["gpu"]["kernels"] == {"float32": "warp", "float64": "tenuon"}
    saved = prof.read_profile()
    assert saved["settings"]["gpu"]["tenuon"] == record
    assert saved["settings"]["gpu"]["kernels"] == {"float32": "warp", "float64": "tenuon"}
    prof.reset_profile_cache()
    assert prof.tuned_setting("gpu", "tenuon") == record
    prof.reset_profile_cache()


@pytest.fixture
def short_tuner(monkeypatch, config_dir):
    """Run ``tune_machine`` without a measurement: the CPU steps, the GPU cost model and the timers are doubles.

    The kernel choices, the parity records and the settings of the process are real. The dict ``seen`` holds the
    kernel settings that the later GPU step and the solves of the CPU steps find.
    """
    import itertools
    from types import SimpleNamespace

    import ventorum as vt
    from ventorum.aero import vortex
    from ventorum.hardware import detector
    from ventorum.utils import parallel as par
    from ventorum.utils import tenuon_parity as cpu_parity

    seen = {"gpu": [], "cpu": []}
    monkeypatch.setattr(par, "cpu_cores", lambda: 1)
    monkeypatch.setattr(par, "estimate_panels", lambda *args: 160)
    monkeypatch.setattr(detector, "scan_hardware", lambda **kw: SimpleNamespace(
        fingerprint="test-fingerprint", public_dict=lambda: {}))
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 2**32)
    monkeypatch.setattr(tuner, "time", SimpleNamespace(perf_counter=itertools.count().__next__))
    monkeypatch.setattr(tuner, "_measure_plans", lambda *a, **kw: None)
    monkeypatch.setattr(tuner, "_measure_batch_threads", lambda *a: (None, {}))
    monkeypatch.setattr(tuner, "_measure_panel3d", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(tuner, "_measure_chunks", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(tuner, "_gpu_info", lambda: {})
    monkeypatch.setattr(tuner, "_grad_available", lambda: False)
    monkeypatch.setattr(tuner, "_torch_device", lambda: None)
    monkeypatch.setattr(tuner, "_cython_threads", lambda: None)

    def measure_kernels(*args, **kwargs):
        return {kernel: "numpy" for kernel in vortex.KERNELS}, {"tenuon": tuner._tenuon_gate()["reason"]}

    def solve(ac, alpha_deg, settings):
        # A solve asks for the backend of each kernel, as the real solvers do.
        seen["cpu"].append({vortex.kernel_backend_for(kernel) for kernel in vortex.KERNELS})
        return alpha_deg

    def measure_gpu(*args, **kwargs):
        seen["gpu"].append({family: gpu.kernel_backend(family) for family in ("lattice", "panel3d")})
        return {"available": True, "precision": gpu.get_precision()}, {}

    monkeypatch.setattr(tuner, "_measure_kernels", measure_kernels)
    monkeypatch.setattr(vt, "analyze", solve)
    monkeypatch.setattr(vt, "analyze_sweep", lambda ac, alphas, settings, n_jobs: n_jobs)
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: (fn(), 1.0)[1])
    monkeypatch.setattr(tuner, "_measure_gpu", measure_gpu)
    monkeypatch.setattr(gpu, "_status", (True, None))
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    for name, value in (("_device", "auto"), ("_precision", "auto"), ("_kernels", "auto")):
        monkeypatch.setattr(gpu, name, value)
    monkeypatch.setattr(vortex, "_kernel_backend", "auto")
    seconds = {"warp": 1.0, "torch": 2.0, "tenuon": 0.5}
    monkeypatch.setattr(tuner, "_time_warm", lambda fn, reps, warm=0.5: seconds[gpu.kernel_backend("lattice")])
    cpu_parity.reset_cache()
    tuner.reset_tenuon_gate()
    yield seen
    tuner.reset_tenuon_gate()
    cpu_parity.reset_cache()


@pytest.mark.parametrize("case", ["absent", "saved_failure", "check_fails", "check_cannot_run", "usable"])
def test_tune_machine_runs_with_a_manual_gpu_tenuon_selection(short_tuner, monkeypatch, case):
    """The refusal of a GPU Tenuon selection sends the user to the tuner, so it must run; no setting changes."""
    from ventorum.gpu import tenuon_parity

    meta = {"version": "0.7.0", "gpu": "Test GPU", "capabilities": _record()["capabilities"]}
    available = (False, "Tenuon is not installed (optional package 'tenuon').") if case == "absent" else (True, None)
    monkeypatch.setattr(gpu, "tenuon_available", lambda: available)
    monkeypatch.setattr(ts, "tenuon_available", lambda: available)
    monkeypatch.setattr(ts, "tenuon_metadata", lambda: dict(meta))
    monkeypatch.setattr(ts, "tenuon_capabilities", lambda: dict(meta["capabilities"]))

    def check(**kwargs):
        if case == "check_cannot_run":
            raise RuntimeError("Not enough free GPU memory for the Tenuon parity check: 0.10 GiB free.")
        return _report(case != "check_fails")

    monkeypatch.setattr(tenuon_parity, "check_tenuon_parity", check)
    if case == "saved_failure":
        tenuon_parity.record_tenuon_parity(_report(False))
    # The start value of VENTORUM_GPU_KERNELS=tenuon.
    monkeypatch.setattr(gpu, "_kernels", "tenuon")
    if case not in ("usable", "check_fails"):
        with pytest.raises((ValueError, RuntimeError)):
            gpu.kernel_backend("lattice")
    data = tuner.tune_machine(quick=True, save=True, verbose=False)
    tuned = {"float32": "warp", "float64": "tenuon" if case in ("saved_failure", "usable") else "warp"}
    assert data["settings"]["gpu"]["kernels"] == tuned
    assert prof.read_profile()["settings"]["gpu"]["kernels"] == tuned
    # The later GPU steps run with the choice of the tuner at the default precision, not with the manual selection.
    assert short_tuner["gpu"] == [{"lattice": "warp", "panel3d": "warp"}]
    assert (gpu._kernels, gpu._precision, gpu._device) == ("tenuon", "auto", "auto")
    if case in ("saved_failure", "usable"):
        # The new record of the profile makes the selection usable, also in this process.
        assert gpu.kernel_backend("lattice") == "tenuon"
    else:
        with pytest.raises((ValueError, RuntimeError)):
            gpu.kernel_backend("lattice")


def test_tune_machine_restores_the_settings_after_an_error(short_tuner, monkeypatch):
    """An error or a keyboard interrupt in a step gives back the kernels, the precision and the device by assignment."""
    from ventorum.aero import vortex

    monkeypatch.setattr(gpu, "tenuon_available", lambda: (False, "Tenuon is not installed."))
    monkeypatch.setattr(gpu, "_kernels", "tenuon")
    monkeypatch.setattr(gpu, "_precision", "float64")
    monkeypatch.setattr(vortex, "_kernel_backend", "tenuon")

    def stopped(*args, **kwargs):
        gpu.set_precision("float32")
        assert gpu._kernels == vortex._kernel_backend == "auto"
        raise KeyboardInterrupt

    monkeypatch.setattr(tuner, "_measure_gpu", stopped)
    with pytest.raises(KeyboardInterrupt):
        tuner.tune_machine(quick=True, save=True, verbose=False)
    assert (gpu._kernels, gpu._precision, gpu._device) == ("tenuon", "float64", "auto")
    assert vortex._kernel_backend == "tenuon"
    assert prof.read_profile() is None


def test_tune_machine_runs_with_a_refused_cpu_tenuon_selection(short_tuner, monkeypatch):
    """VENTORUM_KERNEL=tenuon with a failed CPU parity check does not stop the tuner; the setting is the same after it."""
    from ventorum.aero import vortex
    from ventorum.utils import tenuon as probe
    from ventorum.utils import tenuon_parity as cpu_parity

    monkeypatch.setattr(probe, "_result", probe.ProbeResult(ok=True, version="0.7.0", backends=("cpu",), capability_key="build"))
    monkeypatch.setattr(cpu_parity, "_CHECKS", {name: (lambda: 1.0) for name in cpu_parity._CHECKS})
    monkeypatch.setattr(gpu, "tenuon_available", lambda: (False, "Tenuon is not installed."))
    # The start value of VENTORUM_KERNEL=tenuon: its first use runs the check, which fails.
    monkeypatch.setattr(vortex, "_kernel_backend", "tenuon")
    with pytest.raises(ValueError, match="parity check failed"):
        vortex.kernel_backend_for("tensor")
    data = tuner.tune_machine(quick=True, save=True, verbose=False)
    assert data["settings"]["tenuon"]["parity_ok"] is False
    assert data["settings"]["kernels"]["small"] == {kernel: "numpy" for kernel in vortex.KERNELS}
    # The solves of the thread steps ran with the kernel choices of the tuner.
    assert short_tuner["cpu"] and all(backends == {"numpy"} for backends in short_tuner["cpu"])
    assert vortex._kernel_backend == "tenuon"
    with pytest.raises(ValueError, match="parity check failed.*in the machine profile"):
        vortex.kernel_backend_for("tensor")


def test_kernel_step_restores_a_setting_that_cannot_run(short_tuner, monkeypatch):
    """The kernel step alone also gives back every setting: Tenuon that is refused and a Warp build that cannot run."""
    from ventorum.gpu import tenuon_parity

    capabilities = _record()["capabilities"]
    monkeypatch.setattr(gpu, "tenuon_available", lambda: (True, None))
    monkeypatch.setattr(ts, "tenuon_metadata", lambda: {"version": "0.7.0", "gpu": "Test GPU", "capabilities": capabilities})
    monkeypatch.setattr(ts, "tenuon_capabilities", lambda: dict(capabilities))
    monkeypatch.setattr(gpu, "_precision", "float32")
    for kernels, warp, ok in (("tenuon", True, False), ("warp", False, True)):
        monkeypatch.setattr(gpu, "warp_available", lambda warp=warp: warp)
        monkeypatch.setattr(gpu, "_check_warp", lambda warp=warp: (warp, None if warp else "NVIDIA Warp cannot run (test)."))
        monkeypatch.setattr(tenuon_parity, "check_tenuon_parity", lambda ok=ok, **kwargs: _report(ok))
        monkeypatch.setattr(gpu, "_kernels", kernels)
        choice, _ = tuner._measure_kernel_backend(True, [].append)
        assert choice == {"float32": "warp" if warp else "torch", "float64": "tenuon" if ok else "warp"}
        assert (gpu._kernels, gpu._precision, gpu._device) == (kernels, "float32", "auto")


def test_tune_machine_with_a_gpu_request_and_no_gpu_saves_its_profile(short_tuner, monkeypatch):
    """VENTORUM_DEVICE=gpu on a machine without a usable GPU: the run ends, saves and keeps the setting."""
    monkeypatch.setattr(gpu, "_status", (False, "PyTorch finds no GPU (CUDA or ROCm)."))
    monkeypatch.setattr(gpu, "tenuon_available", lambda: (False, "Tenuon is not installed."))
    monkeypatch.setattr(tuner, "_measure_gpu", lambda *a, **kw: ({"available": False}, {}))
    monkeypatch.setattr(gpu, "_device", "gpu")
    with pytest.raises(ValueError, match="cannot run"):
        gpu.set_device("gpu")
    data = tuner.tune_machine(quick=True, save=True, verbose=False)
    assert data["settings"]["gpu"]["available"] is False
    assert prof.read_profile() is not None and gpu._device == "gpu"


def test_tune_machine_returns_the_profile_when_the_folder_denies_writes(short_tuner, monkeypatch, config_dir,
                                                                        deny_file_creation, capsys):
    """The run ends with one warning, the caller gets the settings, and the former profile and records stay.

    Regression: the write tried new file names without end after minutes of measurements.
    """
    monkeypatch.setattr(gpu, "_status", (False, "PyTorch finds no GPU (CUDA or ROCm)."))
    monkeypatch.setattr(gpu, "tenuon_available", lambda: (False, "Tenuon is not installed."))
    monkeypatch.setattr(tuner, "_measure_gpu", lambda *a, **kw: ({"available": False}, {}))
    monkeypatch.setattr(tuner, "_forget_replaced_parity_entries", lambda profile: pytest.fail("The records must stay."))
    before = {p.name: p.read_bytes() for p in config_dir.iterdir()}
    deny_file_creation(config_dir)
    with pytest.warns(RuntimeWarning, match="cannot write the machine profile") as caught:
        data = tuner.tune_machine(quick=True, save=True, verbose=True)
    assert len([w for w in caught if "machine profile" in str(w.message)]) == 1
    assert data["saved"] is False and set(data["settings"]["kernels"]) == {"small", "medium"}
    out = capsys.readouterr().out
    assert "The profile is not saved." in out and "Profile saved" not in out
    assert {p.name: p.read_bytes() for p in config_dir.iterdir()} == before


def test_tune_machine_adds_no_key_to_a_saved_profile(short_tuner, monkeypatch):
    """The returned profile is the profile of the file."""
    monkeypatch.setattr(gpu, "_status", (False, "PyTorch finds no GPU (CUDA or ROCm)."))
    monkeypatch.setattr(gpu, "tenuon_available", lambda: (False, "Tenuon is not installed."))
    monkeypatch.setattr(tuner, "_measure_gpu", lambda *a, **kw: ({"available": False}, {}))
    data = tuner.tune_machine(quick=True, save=True, verbose=False)
    assert "saved" not in data and prof.read_profile() == json.loads(json.dumps(data))
    assert "saved" not in tuner.tune_machine(quick=True, save=False, verbose=False)


def test_tuner_grad_vjp_tie_keeps_the_gpu_incumbent(monkeypatch):
    """The GPU VJP step times Tenuon at float64; on a tie the incumbent (Warp, else PyTorch) stays."""
    from ventorum.sensitivity import kernels as K

    state = {"backend": None}
    table = {"numba": 1.0, "torch": 5.0, "warp": 0.5, "torch_kernels": 1.0, "tenuon": 0.2}

    def grad_fn(ac, st, dev):
        def fn(backend):
            state["backend"] = backend
            return None

        return fn

    def fake_time(fn, reps, warm=0.5):
        fn()
        return table[state["backend"]]

    monkeypatch.setattr(tuner, "_grad_fn", grad_fn)
    monkeypatch.setattr(tuner, "_time_warm", fake_time)
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: (fn(), 1.0)[1])
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(K, "available", lambda b, dev: True)
    choices, times = tuner._measure_grad_vjp("small", None, None, 1, lambda *_: None, quick=False)
    assert choices["gpu"] == {"float32": "warp", "float64": "tenuon"}
    assert "tenuon" in times["gpu"]["float64"] and "tenuon" not in times["gpu"]["float32"]
    # Tenuon ties with Warp: Warp stays.
    table["tenuon"] = 0.5
    choices, _ = tuner._measure_grad_vjp("small", None, None, 1, lambda *_: None, quick=False)
    assert choices["gpu"] == {"float32": "warp", "float64": "warp"}
    # Warp cannot run: PyTorch kernels are the incumbent and win a tie with Tenuon.
    monkeypatch.setattr(K, "available", lambda b, dev: b != "warp")
    table["tenuon"] = 1.0
    choices, _ = tuner._measure_grad_vjp("small", None, None, 1, lambda *_: None, quick=False)
    assert choices["gpu"] == {"float32": "torch_kernels", "float64": "torch_kernels"}


def test_tuner_grad_vjp_gpu_torch_reference_fastest_is_chosen(monkeypatch):
    """The PyTorch reference VJP wins when it is the only GPU backend close to the best."""
    from ventorum.sensitivity import kernels as K

    state = {"backend": None}
    table = {"numba": 4.0, "torch": 0.2, "warp": 1.0, "torch_kernels": 1.5, "tenuon": 1.1}

    def grad_fn(ac, st, dev):
        def fn(backend):
            state["backend"] = backend
            return None

        return fn

    def fake_time(fn, reps, warm=0.5):
        fn()
        return table[state["backend"]]

    monkeypatch.setattr(tuner, "_grad_fn", grad_fn)
    monkeypatch.setattr(tuner, "_time_warm", fake_time)
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: (fn(), 1.0)[1])
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(K, "available", lambda b, dev: True)
    choices, times = tuner._measure_grad_vjp("small", None, None, 1, lambda *_: None, quick=False)
    assert choices["gpu"] == {"float32": "torch", "float64": "torch"}
    assert "torch" in times["gpu"]["float32"] and "torch" in times["gpu"]["float64"]


def _vjp_step_doubles(monkeypatch, seconds):
    """Replace the partials and the timer of the GPU VJP step; return the list of the (precision, backend) calls.

    ``seconds`` maps (precision, backend) to a time [s] or to an exception.
    The precision is the one at the build of the partials.
    """
    from ventorum.sensitivity import kernels as K

    seen, last = [], {}

    def grad_fn(ac, st, dev):
        built = gpu.get_precision() if dev == "cuda" else "cpu"

        def fn(backend):
            last["key"] = (built, backend)
            seen.append(last["key"])

        return fn

    def timed(fn, reps, warm=0.5):
        fn()
        value = seconds[last["key"]]
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(tuner, "_grad_fn", grad_fn)
    monkeypatch.setattr(tuner, "_time_warm", timed)
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: (fn(), 1.0)[1])
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(K, "available", lambda b, dev: True)
    return seen


def test_tuner_grad_vjp_times_each_precision_and_tenuon_only_in_float64(monkeypatch):
    """The GPU VJP step builds and times the partials per precision; the Tenuon wrappers run Tenuon only in float64."""
    seconds = {("float32", "warp"): 1.0, ("float32", "torch_kernels"): 0.5, ("float32", "torch"): 9.0,
               ("float64", "warp"): 1.0, ("float64", "torch_kernels"): 2.0, ("float64", "tenuon"): 0.5,
               ("float64", "torch"): 9.0}
    seen = _vjp_step_doubles(monkeypatch, seconds)
    monkeypatch.setattr(gpu, "_precision", "auto")
    lines = []
    choices, times = tuner._measure_grad_vjp("small", None, None, 1, lines.append, quick=False)
    assert choices["gpu"] == {"float32": "torch_kernels", "float64": "tenuon"}
    assert set(times["gpu"]["float32"]) == {"warp", "torch_kernels", "torch"}
    assert set(times["gpu"]["float64"]) == {"warp", "torch_kernels", "tenuon", "torch"}
    assert ("float32", "tenuon") not in seen
    assert isinstance(choices["cpu"], str)
    # The precision setting of the user is back, also the setting "auto".
    assert gpu._precision == "auto"
    assert any("float32" in line and "torch_kernels" in line for line in lines)
    assert any("float64" in line and "tenuon" in line for line in lines)


def test_tuner_grad_vjp_skips_a_candidate_without_gpu_memory(monkeypatch):
    """A candidate that runs out of GPU memory is not timed; another error still stops the tuner."""
    seconds = {("float32", "warp"): 1.0, ("float32", "torch_kernels"): 2.0, ("float32", "torch"): 9.0,
               ("float64", "warp"): 1.0, ("float64", "torch_kernels"): 2.0, ("float64", "tenuon"): 3.0,
               ("float64", "torch"): RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB.")}
    _vjp_step_doubles(monkeypatch, seconds)
    lines = []
    choices, times = tuner._measure_grad_vjp("large", None, None, 1, lines.append, quick=False)
    assert choices["gpu"] == {"float32": "warp", "float64": "warp"}
    assert "torch" in times["gpu"]["float32"] and "torch" not in times["gpu"]["float64"]
    assert any("memory" in line for line in lines)
    # Without memory for any candidate the precision gets no choice: the built-in default applies.
    for name in ("warp", "torch_kernels", "tenuon"):
        seconds[("float64", name)] = seconds[("float64", "torch")]
    choices, times = tuner._measure_grad_vjp("large", None, None, 1, lines.append, quick=False)
    assert choices["gpu"] == {"float32": "warp"} and times["gpu"]["float64"] == {}
    seconds[("float64", "warp")] = RuntimeError("bad shape")
    old = gpu._precision
    with pytest.raises(RuntimeError, match="bad shape"):
        tuner._measure_grad_vjp("large", None, None, 1, lines.append, quick=False)
    assert gpu._precision == old
