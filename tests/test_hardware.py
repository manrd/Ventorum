# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the machine profile, the tuner and the two-level parallel plan."""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest

import ventorum as vt
from ventorum.hardware import profile as prof
from ventorum.hardware.detector import get_machine_fingerprint
from ventorum.utils import parallel as par


def test_available_memory_is_unknown_on_macos(monkeypatch):
    """macOS has no available-memory reading, so the caps keep their defaults.

    Regression: the platform fell through to the free-page count of
    ``os.sysconf``, which is far below the memory that a process can use.
    """
    from ventorum.hardware import detector

    monkeypatch.setattr(detector.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(detector, "_sysconf_free_bytes", lambda: 12345)
    assert detector._available_memory_bytes() is None


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    prof.reset_profile_cache()
    yield tmp_path
    prof.reset_profile_cache()


@pytest.fixture
def large_free_memory(monkeypatch):
    """Report 48 GiB of available memory, so each memory cap is its tuned or built-in value.

    A cap is the smaller of that value and a share of the available memory of
    the machine (:mod:`ventorum.utils.memory`; ``tests/test_memory_caps.py``
    tests the share). Without this fixture the caps depend on the other
    programs that run at the time of the test.
    """
    from ventorum.hardware import detector

    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 48 * 2**30)


def _profile(fingerprint, workers=1, threads=1):
    return {"schema": prof.SCHEMA_VERSION, "fingerprint": fingerprint,
            "settings": {"single": {"small": {"threads": threads}},
                         "batch": {"small": {"workers": workers, "threads": threads}}}}


def test_profile_is_used_only_on_its_own_machine(config_dir):
    prof.save_profile(_profile(get_machine_fingerprint(), workers=1, threads=1))
    assert prof.active_profile() is not None
    assert par.plan_parallel(8, 100).source == "profile"
    prof.save_profile(_profile("another-machine"))
    with pytest.warns(RuntimeWarning, match="retune"):
        assert prof.active_profile() is None
    assert par.plan_parallel(8, 100).source == "default"


def test_profile_can_be_disabled(config_dir, monkeypatch):
    prof.save_profile(_profile(get_machine_fingerprint()))
    monkeypatch.setenv("VENTORUM_DISABLE_AUTOTUNE", "1")
    prof.reset_profile_cache()
    assert prof.active_profile() is None


def test_disabled_tuner_refuses_before_measurements(config_dir, monkeypatch, capsys):
    from ventorum.hardware import __main__, detector, tuner

    monkeypatch.setenv("VENTORUM_DISABLE_AUTOTUNE", "1")
    monkeypatch.setattr(detector, "scan_hardware", lambda **kwargs: pytest.fail("The tuner started."))
    with pytest.raises(ValueError, match="VENTORUM_DISABLE_AUTOTUNE"):
        tuner.tune_machine(save=False)
    assert __main__.main(["tune", "--quick"]) != 0
    assert "VENTORUM_DISABLE_AUTOTUNE" in capsys.readouterr().err
    assert not prof.profile_path().exists()


def test_tuner_and_profile_check_use_the_same_gpu(config_dir, monkeypatch):
    from ventorum.hardware import detector, tuner

    monkeypatch.setattr(detector, "_detect_gpu_capabilities", lambda *args, **kwargs: {
        "available": True, "name": "Test GPU", "count": 1, "vram_gb": 8.0,
        "cuda_version": None, "compute_capability": None,
    })

    def no_measurements(quick, say, hw, *args):
        return tuner._make_profile(prof, {}, {}, hw, quick, 0.0, vt)

    monkeypatch.setattr(tuner, "_tune_steps", no_measurements)
    data = tuner.tune_machine(save=False, verbose=False)
    assert data["hardware"]["gpu_available"] is True
    assert data["hardware"]["gpu_name"] == "Test GPU"
    assert data["fingerprint"] == get_machine_fingerprint()


def test_profile_file_does_not_store_the_machine_identity(config_dir):
    from ventorum.hardware.detector import scan_hardware

    d = scan_hardware(detect_gpu=False).public_dict()
    assert "machine_guid" not in d and "node_name" not in d


def test_plan_never_oversubscribes_the_cores(config_dir):
    """Automatic plans keep workers times threads at or below the core count."""
    cores = par.cpu_cores()
    for n_jobs in ("auto", -1, "max"):
        for n_panels in (None, 100, 1000, 5000):
            p = par.plan_parallel(50, n_panels, n_jobs)
            assert 1 <= p.workers <= max(cores, 1)
            assert p.workers * p.threads_per_worker <= max(cores, 1)
    with pytest.raises(ValueError):
        par.plan_parallel(4, 100, 0)


@pytest.mark.parametrize("cores", [1, 2, 8])
def test_explicit_worker_count_is_the_documented_exception(config_dir, monkeypatch, cores):
    """An explicit n_jobs gives that many workers, at most one per task.

    Up to the core count the product stays at or below the cores; above it
    each worker gets one thread (the documented exception).
    """
    monkeypatch.setattr(par, "cpu_cores", lambda: cores)
    for n_jobs in (1, 2, cores, cores + 1, 64):
        for n_tasks in (1, 10, 100):
            p = par.plan_parallel(n_tasks, 1000, n_jobs)
            assert p.workers == min(n_jobs, n_tasks)
            if p.workers <= cores:
                assert p.workers * p.threads_per_worker <= cores
            else:
                assert p.threads_per_worker == 1


def test_no_nested_pools_inside_a_worker(config_dir):
    plan = par.ParallelPlan(2, 1, "user")
    with par.case_executor(plan) as ex:
        inner = list(ex.map(lambda _: par.plan_parallel(10, 100, "auto"), range(2)))
    assert all(p.workers == 1 and p.source == "nested" for p in inner)


def test_run_cases_keeps_the_input_order(config_dir):
    seen = set()

    def f(i):
        seen.add(threading.get_ident())
        return i * i

    assert par.run_cases(f, range(20), 100, 4) == [i * i for i in range(20)]


def test_parallel_sweep_equals_serial_sweep(config_dir):
    wing = vt.LiftingSurface(semi_span=4.0, sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=0.6)])
    st = vt.SolverSettings(n_panels=12, n_chord=3)
    alphas = np.linspace(-2.0, 8.0, 6)
    a = vt.analyze_sweep(wing, alphas, settings=st, n_jobs=1)
    b = vt.analyze_sweep(wing, alphas, settings=st, n_jobs=3)
    for ra, rb in zip(a, b):
        assert ra.totals.CL == pytest.approx(rb.totals.CL, rel=1e-12)


@pytest.mark.slow
def test_quick_tuner_writes_a_matching_profile(config_dir, monkeypatch):
    from ventorum.aero import vortex as V
    from ventorum.hardware import tuner

    monkeypatch.setattr(tuner, "_CASES", {"small": (6, 2), "medium": (8, 2), "large": (10, 2)})
    monkeypatch.setattr(tuner, "_REPEATS", {"small": 1, "medium": 1, "large": 1})
    p = tuner.tune_machine(quick=True, verbose=False)
    data = json.loads((config_dir / prof.PROFILE_FILENAME).read_text())
    assert data["fingerprint"] == get_machine_fingerprint() == p["fingerprint"]
    assert set(data["settings"]["single"]) <= {"small", "medium"}
    assert set(data["settings"]["kernels"]) == {"small", "medium"}
    for cls in ("small", "medium"):
        assert set(data["settings"]["kernels"][cls]) == set(V.KERNELS)
    assert set(data["measurements"]["kernels"]) == {"small", "medium"}
    for cls in ("small", "medium"):
        for kernel in V.KERNELS:
            assert data["measurements"]["kernels"][cls][kernel]
    assert "torch_device" in data["settings"]
    assert prof.active_profile() is not None
    assert "machine_guid" not in json.dumps(data)


def test_profile_selects_the_backend_per_kernel(config_dir):
    from ventorum.aero import vortex as V

    fp = get_machine_fingerprint()
    compiled = "cython" if V._HAVE_CYTHON else "numba"
    kernels = {"tensor": compiled, "influence": "numpy", "induced": "numba", "trefftz": compiled}
    prof.save_profile({"schema": prof.SCHEMA_VERSION, "fingerprint": fp,
                       "settings": {"kernels": {"small": kernels}}})
    try:
        for k, v in kernels.items():
            assert V.kernel_backend_for(k) == v

        wing = vt.LiftingSurface(semi_span=4.0, sections=[
            vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=0.6)])
        st = vt.SolverSettings(n_panels=12, n_chord=3)
        cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(5.0))
        old = V._kernel_backend  # the setting ("auto" stays "auto"), not the resolved backend
        try:
            V.set_kernel_backend("numpy")
            ref = vt.analyze(wing, condition=cond, settings=st).totals
            V.set_kernel_backend("auto")
            new = vt.analyze(wing, condition=cond, settings=st).totals
        finally:
            V.set_kernel_backend(old)
        for name in ("CL", "CDi", "Cm", "CY", "Cl", "Cn"):
            assert getattr(new, name) == pytest.approx(getattr(ref, name), rel=1e-12)
    finally:
        prof.reset_profile_cache()


def test_forced_backend_overrides_the_profile(config_dir):
    from ventorum.aero import vortex as V

    fp = get_machine_fingerprint()
    prof.save_profile({"schema": prof.SCHEMA_VERSION, "fingerprint": fp,
                       "settings": {"kernels": {"small": {"tensor": "numpy", "influence": "numpy",
                                                         "induced": "numpy", "trefftz": "numpy"}}}})
    old = V._kernel_backend  # the setting ("auto" stays "auto"), not the resolved backend
    try:
        V.set_kernel_backend("numba")
        for k in V.KERNELS:
            assert V.kernel_backend_for(k) == "numba"
    finally:
        V.set_kernel_backend(old)
        prof.reset_profile_cache()


def test_unavailable_backend_in_profile_falls_back(config_dir, monkeypatch):
    from ventorum.aero import vortex as V

    fp = get_machine_fingerprint()
    prof.save_profile({"schema": prof.SCHEMA_VERSION, "fingerprint": fp,
                       "settings": {"kernels": {"small": {"tensor": "cython", "influence": "cython",
                                                         "induced": "cython", "trefftz": "cython"}}}})
    monkeypatch.setattr(V, "_HAVE_CYTHON", False)
    try:
        # Without Cython, the default is Numba where it is installed, else numpy.
        expected = "numba" if V._nb.HAVE_NUMBA else "numpy"
        for k in V.KERNELS:
            assert V.kernel_backend_for(k) == expected
    finally:
        prof.reset_profile_cache()


def test_default_backend_without_profile(config_dir, monkeypatch):
    from ventorum.aero import vortex as V

    # No profile: the resolver follows the platform default.
    # macOS branch: numba, then cython, then numpy.
    monkeypatch.setattr(V, "_is_macos", lambda: True)
    monkeypatch.setattr(V._nb, "HAVE_NUMBA", True)
    monkeypatch.setattr(V, "_HAVE_CYTHON", True)
    assert V.kernel_backend_for("tensor") == "numba"
    monkeypatch.setattr(V._nb, "HAVE_NUMBA", False)
    assert V.kernel_backend_for("tensor") == "cython"
    monkeypatch.setattr(V, "_HAVE_CYTHON", False)
    assert V.kernel_backend_for("tensor") == "numpy"

    # Other systems: cython, then numba, then numpy.
    monkeypatch.setattr(V, "_is_macos", lambda: False)
    monkeypatch.setattr(V, "_HAVE_CYTHON", True)
    assert V.kernel_backend_for("tensor") == "cython"
    monkeypatch.setattr(V, "_HAVE_CYTHON", False)
    monkeypatch.setattr(V._nb, "HAVE_NUMBA", True)
    assert V.kernel_backend_for("tensor") == "numba"
    monkeypatch.setattr(V._nb, "HAVE_NUMBA", False)
    assert V.kernel_backend_for("tensor") == "numpy"


def test_schema_1_profile_is_ignored(config_dir):
    fp = get_machine_fingerprint()
    prof.save_profile({"schema": 1, "fingerprint": fp, "settings": {}})
    assert prof.active_profile() is None


def test_solve_threads_sets_the_size_hint(config_dir):
    from ventorum.aero import vortex as V

    fp = get_machine_fingerprint()
    large = "cython" if V._HAVE_CYTHON else "numpy"
    prof.save_profile({"schema": prof.SCHEMA_VERSION, "fingerprint": fp,
                       "settings": {"kernels": {
                           "small": {"tensor": "numba", "influence": "numba", "induced": "numba", "trefftz": "numba"},
                           "large": {"tensor": large, "influence": large, "induced": large, "trefftz": large}}}})
    try:
        # Outside a solve: small class (no thread-local value, no n_panels).
        assert V.kernel_backend_for("tensor") == "numba"
        with par.solve_threads(3000):
            assert V.kernel_backend_for("tensor") == large
        # After the context: the old value is back.
        assert V.kernel_backend_for("tensor") == "numba"

        # In a worker of case_executor.
        def run(_):
            with par.solve_threads(3000):
                return V.kernel_backend_for("tensor")

        plan = par.ParallelPlan(1, 1, "user")
        with par.case_executor(plan) as ex:
            results = list(ex.map(run, range(1)))
        assert results == [large]
    finally:
        prof.reset_profile_cache()


def test_unknown_kernel_key_raises():
    from ventorum.aero import vortex as V

    with pytest.raises(ValueError):
        V.kernel_backend_for("bad")


def test_forced_backend_that_is_not_available_falls_back(monkeypatch):
    """Regression test: VENTORUM_KERNEL=cython without the extension must not select it."""
    from ventorum.aero import vortex as V

    monkeypatch.setattr(V, "_kernel_backend", "cython")  # the value VENTORUM_KERNEL=cython sets
    monkeypatch.setattr(V, "_HAVE_CYTHON", False)
    for k in V.KERNELS:
        assert V.kernel_backend_for(k) == V.get_kernel_backend() != "cython"


@pytest.mark.slow
def test_tuner_uses_its_kernel_choices_without_a_file(config_dir, monkeypatch):
    """Regression test: steps 2 and 3 use the kernel choices of step 1, also with save=False."""
    from ventorum.aero import vortex as V
    from ventorum.hardware import tuner

    monkeypatch.setattr(tuner, "_CASES", {"small": (6, 2), "medium": (8, 2), "large": (10, 2)})
    monkeypatch.setattr(tuner, "_REPEATS", {"small": 1, "medium": 1, "large": 1})
    numpy_everywhere = {k: "numpy" for k in V.KERNELS}
    monkeypatch.setattr(tuner, "_measure_kernels", lambda cls, ac, st, cores, quick=False: (dict(numpy_everywhere), {}))
    seen = []
    real = V.kernel_backend_for

    def spy(kernel, n_panels=None):
        seen.append(real(kernel, n_panels))
        return seen[-1]

    monkeypatch.setattr(V, "kernel_backend_for", spy)
    prof.reset_profile_cache()
    try:
        tuner.tune_machine(quick=True, save=False, verbose=False)
    finally:
        prof.reset_profile_cache()
    assert seen and set(seen) == {"numpy"}
    assert not (config_dir / prof.PROFILE_FILENAME).exists()
    assert prof.active_profile() is None


def test_profile_can_select_torch(config_dir, monkeypatch):
    pytest.importorskip("torch")
    from ventorum.aero import vortex as V
    from ventorum.aero import vortex_torch as vtorch

    if not vtorch.HAVE_TORCH:
        pytest.skip("PyTorch is not installed.")
    monkeypatch.setenv("VENTORUM_TORCH_DEVICE", "cpu")
    fp = get_machine_fingerprint()
    kernels = {k: "torch" for k in V.KERNELS}
    prof.save_profile({"schema": prof.SCHEMA_VERSION, "fingerprint": fp,
                       "settings": {"kernels": {"small": kernels}}})
    try:
        for k in V.KERNELS:
            assert V.kernel_backend_for(k) == "torch"
    finally:
        prof.reset_profile_cache()


def test_schema_2_profile_still_loads(config_dir, large_free_memory):
    fp = get_machine_fingerprint()
    prof.save_profile({"schema": 2, "fingerprint": fp,
                       "settings": {"single": {"small": {"threads": 1}},
                                    "batch": {"small": {"workers": 1, "threads": 1}}}})
    assert prof.active_profile() is not None
    assert prof.tuned_setting("batch_threads", "small", default=None) is None
    assert prof.tuned_setting("chunk_mib", "ground_cpu", default=None) is None
    # Missing keys use the defaults: all cores, 256 MiB, the gradient default.
    assert par.single_case_threads(100, batch=8) == par.cpu_cores()
    from ventorum import gpu
    from ventorum.ground_effect import sweep as _sweep
    from ventorum.sensitivity import reference as _ref

    assert gpu.min_work("vlm") == gpu.DEFAULT_MIN_WORK["vlm"]
    assert gpu.min_cases("linear") == gpu.DEFAULT_MIN_CASES["linear"]
    assert _sweep._chunk_size("vlm", 100) == 256 * 1024 * 1024 // (100 * 100 * 8)
    assert _ref.chunk_budget() == _ref._DEFAULT_CHUNK_VALUES


def test_batch_threads_come_from_the_profile(config_dir, monkeypatch):
    # A tuned count is never above the core count: do not depend on the cores of this machine.
    monkeypatch.setattr(par, "cpu_cores", lambda: 8)
    fp = get_machine_fingerprint()
    prof.save_profile({"schema": prof.SCHEMA_VERSION, "fingerprint": fp,
                       "settings": {"batch_threads": {"vlm": {"small": 2}}}})
    try:
        assert par.single_case_threads(100, batch=8, family="vlm") == 2
        assert par.single_case_threads(100, batch=1, family="vlm") == par.cpu_cores()
        assert par.single_case_threads(1000, batch=8, family="vlm") == par.cpu_cores()
        assert par.single_case_threads(100, batch=8, family="linear") == par.cpu_cores()
        assert par.single_case_threads(100, batch=8) == par.cpu_cores()
    finally:
        prof.reset_profile_cache()


def test_old_flat_batch_threads_are_ignored(config_dir):
    """A schema-3 profile with the old flat batch_threads form uses all cores."""
    fp = get_machine_fingerprint()
    prof.save_profile({"schema": prof.SCHEMA_VERSION, "fingerprint": fp,
                       "settings": {"batch_threads": {"small": 2}}})
    try:
        for family in ("vlm", "linear", "nonlinear"):
            assert par.single_case_threads(100, batch=8, family=family) == par.cpu_cores()
    finally:
        prof.reset_profile_cache()


def test_bad_batch_threads_fall_back_to_all_cores(config_dir):
    fp = get_machine_fingerprint()
    for bad in (0, -2, "many", None):
        prof.save_profile({"schema": prof.SCHEMA_VERSION, "fingerprint": fp,
                           "settings": {"batch_threads": {"vlm": {"small": bad}}}})
        try:
            assert par.single_case_threads(100, batch=8, family="vlm") == par.cpu_cores()
        finally:
            prof.reset_profile_cache()


def test_gpu_thresholds_come_from_the_profile(config_dir):
    from ventorum import gpu

    fp = get_machine_fingerprint()
    prof.save_profile({"schema": prof.SCHEMA_VERSION, "fingerprint": fp,
                       "settings": {"gpu": {"available": False, "min_work": {"vlm": 12345.0},
                                            "min_cases": {"linear": 7}}}})
    try:
        assert gpu.min_work("vlm") == 12345.0
        assert gpu.min_work("linear") == gpu.DEFAULT_MIN_WORK["linear"]
        assert gpu.min_cases("linear") == 7
        assert gpu.min_cases("vlm") == gpu.DEFAULT_MIN_CASES["vlm"]
    finally:
        prof.reset_profile_cache()


def test_ground_chunk_cap_comes_from_the_profile(config_dir, large_free_memory):
    from ventorum.ground_effect import sweep as _sweep

    fp = get_machine_fingerprint()
    prof.save_profile({"schema": prof.SCHEMA_VERSION, "fingerprint": fp,
                       "settings": {"chunk_mib": {"ground_cpu": 1.0}}})
    try:
        assert _sweep._chunk_cap_bytes() == 1024 * 1024
        assert _sweep._chunk_size("linear", 1000) == 1
    finally:
        prof.reset_profile_cache()
    (config_dir / prof.PROFILE_FILENAME).unlink()
    assert _sweep._chunk_cap_bytes() == 256 * 1024 * 1024


def test_gradient_chunk_budget_profile_and_environment(config_dir, monkeypatch):
    from ventorum.sensitivity import reference as _ref

    fp = get_machine_fingerprint()
    prof.save_profile({"schema": prof.SCHEMA_VERSION, "fingerprint": fp,
                       "settings": {"chunk_mib": {"gradient": 80.0}}})
    try:
        assert _ref.chunk_budget() == 80.0 * 1024 * 1024 / 8.0
        # The environment variable still wins over the profile.
        monkeypatch.setenv("VENTORUM_GRAD_CHUNK", "5e5")
        assert _ref.chunk_budget() == 5e5
    finally:
        prof.reset_profile_cache()


def test_profile_without_single_threads_falls_back_to_all_cores(config_dir):
    """A profile with no single threads entry uses all cores for single solves."""
    fp = get_machine_fingerprint()
    prof.save_profile({"schema": prof.SCHEMA_VERSION, "fingerprint": fp,
                       "settings": {"single": {}}})
    try:
        assert par.single_case_threads(100, batch=1) == par.cpu_cores()
        assert par.single_case_threads(1000, batch=1) == par.cpu_cores()
    finally:
        prof.reset_profile_cache()
