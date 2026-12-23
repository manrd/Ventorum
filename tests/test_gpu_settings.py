# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Regression tests of the GPU settings: profile checks, environment values, auto precision.

- A lattice cost model with a repeated panel count, or with times that are
  not finite, is ignored with one warning; the dispatch then uses the
  built-in rule (before, the interpolation divided by zero).
- Profile values of ``min_work`` and ``min_cases`` that are not finite
  numbers give the defaults with one warning.
- An unknown ``VENTORUM_DEVICE`` or ``VENTORUM_GPU_PRECISION`` value gives
  one warning, and ``"auto"`` is used.
- ``"auto"`` precision is the precision stored in the profile, else float32.
"""

from __future__ import annotations

import warnings

import pytest

from ventorum import gpu
from ventorum.hardware import profile as profile_mod


@pytest.mark.parametrize("package", ["torch", "warp"])
def test_unavailable_reason_omits_import_paths(monkeypatch, package):
    import builtins
    import importlib.util
    from types import SimpleNamespace

    original = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == package:
            raise ImportError("Missing library in /private/lib or C:\\private\\lib")
        if name == "torch":
            return SimpleNamespace(version=SimpleNamespace(hip=None))
        return original(name, *args, **kwargs)

    monkeypatch.setattr(gpu, "_status", None if package == "torch" else (True, None))
    monkeypatch.setattr(gpu, "_warp_status", None)
    # The driver check must not decide here: this test is about the import path of the reason.
    monkeypatch.setattr(gpu, "_driver_library", lambda: "test-driver", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(builtins, "__import__", broken_import)
    if package == "torch":
        reason = gpu.unavailable_reason()
    else:
        reason = gpu._check_warp()[1]
    assert "ImportError" in reason
    assert "private" not in reason and "Missing library" not in reason


def _good_model(n=(100, 1000)):
    return {"n": list(n),
            "cpu": {"k": [1, 33], "t": [[1e-3, 3e-2], [1e-2, 3e-1]]},
            "gpu": {"k": [1, 33], "t": [[5e-3, 6e-3], [6e-3, 7e-3]]}}


@pytest.fixture
def profile_settings(monkeypatch):
    """Replace the machine profile with the settings dict that the test fills in."""
    settings: dict = {}

    def fake(*keys, default=None):
        node = settings
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node

    monkeypatch.setattr(profile_mod, "tuned_setting", fake)
    monkeypatch.setattr(gpu, "_precision", "float32")
    monkeypatch.setattr(gpu, "_warned", set())
    return settings


def _runtime_warnings(record):
    return [str(w.message) for w in record if issubclass(w.category, RuntimeWarning)]


def test_valid_cost_model_is_used(profile_settings):
    profile_settings["gpu"] = {"model": {"vlm": {"float32": _good_model()}}}
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        assert gpu.cost_model("vlm") == _good_model()
    assert not _runtime_warnings(record)


@pytest.mark.parametrize("family", ["vlm", "panel3d"])
def test_cost_model_warns_once_for_another_gpu(profile_settings, monkeypatch, family):
    import torch

    model = _good_model()
    if family == "panel3d":
        model = {"n": [100], "cpu": [0.01], "gpu": [0.02], "winner": ["cpu"], "crossover_panels": None}
    settings = {"name": f"Previous GPU ({family})", "model": {"vlm": {"float32": model}}, "panel3d": {"float32": model}}
    profile_settings["gpu"] = settings
    monkeypatch.setattr(gpu, "available", lambda: True)
    queries = []

    def name(index):
        queries.append(index)
        return "Current GPU"

    monkeypatch.setattr(torch.cuda, "get_device_name", name)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        assert gpu.cost_model(family) is model
        assert gpu.cost_model(family) is model
    msgs = _runtime_warnings(record)
    assert len(msgs) == 1 and "Previous GPU" in msgs[0] and "Current GPU" in msgs[0]
    assert "ventorum-tune" in msgs[0]
    assert queries == [0]


def test_forced_gpu_warns_once_at_first_solve(profile_settings, monkeypatch):
    monkeypatch.setenv("VENTORUM_DEVICE", "gpu")
    monkeypatch.setattr(gpu, "_device", gpu._env("VENTORUM_DEVICE", gpu.DEVICES, "auto"))
    monkeypatch.setattr(gpu, "_status", (False, "No test GPU."))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        assert not gpu.available() and not gpu.info()["available"]
        assert not _runtime_warnings(record)
        use, reason = gpu.use_gpu(1.0, return_reason=True)
        assert not use and "No test GPU." in reason
        assert len(_runtime_warnings(record)) == 1
        assert not gpu.use_gpu(2.0, "panel3d")
    msgs = _runtime_warnings(record)
    assert len(msgs) == 1
    assert "VENTORUM_DEVICE=gpu" in msgs[0] and "No test GPU." in msgs[0] and "CPU" in msgs[0]


@pytest.mark.parametrize("bad", [
    _good_model(n=(100, 100)),                       # repeated panel count
    _good_model(n=(1000, 100)),                      # decreasing panel count
    _good_model(n=(100, float("inf"))),              # count that is not finite
    {**_good_model(), "cpu": {"k": [1, 33], "t": [[float("inf"), 3e-2], [1e-2, 3e-1]]}},  # time inf
    {**_good_model(), "gpu": {"k": [1, 33], "t": [[float("nan"), 6e-3], [6e-3, 7e-3]]}},  # time nan
    {**_good_model(), "gpu": {"k": [1, float("inf")], "t": [[5e-3, 6e-3], [6e-3, 7e-3]]}},  # batch inf
])
def test_invalid_cost_model_is_ignored_with_one_warning(profile_settings, bad):
    profile_settings["gpu"] = {"model": {"vlm": {"float32": bad}}}
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        assert gpu.cost_model("vlm") is None
        assert gpu.cost_model("vlm") is None
    msgs = _runtime_warnings(record)
    assert len(msgs) == 1 and "gpu.model.vlm.float32" in msgs[0]


def test_repeated_panel_count_falls_back_to_the_built_in_rule(profile_settings, monkeypatch):
    """The auto dispatch with a broken model uses min_work and min_cases (no ZeroDivisionError)."""
    profile_settings["gpu"] = {"model": {"vlm": {"float32": _good_model(n=(100, 100))}}}
    monkeypatch.setattr(gpu, "_device", "auto")
    monkeypatch.setattr(gpu, "available", lambda: True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        use, reason = gpu.use_gpu(1.0, "vlm", n_cases=1, n_panels=50, return_reason=True)
    assert use is False
    assert reason.startswith("auto: work 1 < min_work")


@pytest.mark.parametrize("key, value", [("min_work", float("inf")), ("min_work", float("nan")),
                                        ("min_work", "x"), ("min_cases", float("inf")),
                                        ("min_cases", "x"), ("min_cases", True)])
def test_invalid_threshold_values_give_the_defaults(profile_settings, key, value):
    profile_settings["gpu"] = {key: {"vlm": value}}
    func = gpu.min_work if key == "min_work" else gpu.min_cases
    default = (gpu.DEFAULT_MIN_WORK if key == "min_work" else gpu.DEFAULT_MIN_CASES)["vlm"]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        assert func("vlm") == default
        assert func("vlm") == default
    msgs = _runtime_warnings(record)
    assert len(msgs) == 1 and f"gpu.{key}.vlm" in msgs[0]


def test_valid_threshold_values_are_used(profile_settings):
    profile_settings["gpu"] = {"min_work": {"vlm": 1.5e5}, "min_cases": {"vlm": 7}}
    assert gpu.min_work("vlm") == 1.5e5
    assert gpu.min_cases("vlm") == 7


@pytest.mark.parametrize("name, allowed", [("VENTORUM_DEVICE", gpu.DEVICES),
                                           ("VENTORUM_GPU_PRECISION", gpu.PRECISIONS)])
def test_unknown_environment_value_warns_and_uses_auto(monkeypatch, name, allowed):
    monkeypatch.setenv(name, "cuda")
    with pytest.warns(RuntimeWarning, match=rf"'cuda'.*{name}") as record:
        assert gpu._env(name, allowed, "auto") == "auto"
    assert len(record) == 1
    assert str(allowed) in str(record[0].message)


@pytest.mark.parametrize("value", ["gpu", " CPU ", "auto"])
def test_known_environment_value_gives_no_warning(monkeypatch, value):
    monkeypatch.setenv("VENTORUM_DEVICE", value)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert gpu._env("VENTORUM_DEVICE", gpu.DEVICES, "auto") == value.strip().lower()


def test_auto_precision_is_the_profile_precision(profile_settings, monkeypatch):
    monkeypatch.setattr(gpu, "_precision", "auto")
    assert gpu.get_precision() == gpu.AUTO_PRECISION == "float32"
    profile_settings["gpu"] = {"precision": "float64"}
    assert gpu.get_precision() == "float64"
    profile_settings["gpu"] = {"precision": "half"}
    assert gpu.get_precision() == "float32"
    monkeypatch.setattr(gpu, "_precision", "float32")
    profile_settings["gpu"] = {"precision": "float64"}
    assert gpu.get_precision() == "float32"


def test_tuner_kernel_backend_step(monkeypatch):
    """The tuner step of the GPU kernel backend: no GPU, no Warp, and the faster of two timed backends."""
    from ventorum import gpu as gpu_mod
    from ventorum.hardware import tuner

    say = []
    monkeypatch.setattr(gpu_mod, "available", lambda: False)
    monkeypatch.setattr(gpu_mod, "unavailable_reason", lambda: "no GPU (test)")
    monkeypatch.setattr(gpu_mod, "tenuon_available", lambda: (False, "Tenuon is not available (test)."))
    assert tuner._measure_kernel_backend(True, say.append)[0] is None

    monkeypatch.setattr(gpu_mod, "available", lambda: True)
    monkeypatch.setattr(gpu_mod, "warp_available", lambda: False)
    monkeypatch.setattr(gpu_mod, "_check_warp", lambda: (False, "NVIDIA Warp cannot run on this GPU (test)."))
    choice, meas = tuner._measure_kernel_backend(True, say.append)
    assert choice == {"float32": "torch", "float64": "torch"} and "not measured" in meas["reason"]
    assert "NVIDIA Warp cannot run on this GPU (test)." in meas["reason"]

    # Both backends can run: the smaller sum of the times wins per precision; Warp wins a tie.
    times = {"warp": 1.0, "torch": 2.0}
    state = {"kb": "auto", "dev": "cpu"}
    monkeypatch.setattr(gpu_mod, "warp_available", lambda: True)
    monkeypatch.setattr(gpu_mod, "get_device", lambda: state["dev"])
    monkeypatch.setattr(gpu_mod, "set_device", lambda d: state.__setitem__("dev", d))
    monkeypatch.setattr(gpu_mod, "get_kernel_backend", lambda: state["kb"])
    monkeypatch.setattr(gpu_mod, "set_kernel_backend", lambda k: state.__setitem__("kb", k))
    monkeypatch.setattr(tuner, "_time_warm", lambda fn, reps, warm=0.5: times[state["kb"]])
    choice, meas = tuner._measure_kernel_backend(True, say.append)
    assert choice == {"float32": "warp", "float64": "warp"}
    assert set(meas["seconds"]["float32"]) == {"warp", "torch"}
    assert set(meas["seconds"]["float64"]) == {"warp", "torch"}
    assert state == {"kb": "auto", "dev": "cpu"}
    times = {"warp": 2.0, "torch": 1.0}
    assert tuner._measure_kernel_backend(True, say.append)[0] == {"float32": "torch", "float64": "torch"}
    times = {"warp": 1.02, "torch": 1.0}
    assert tuner._measure_kernel_backend(True, say.append)[0] == {"float32": "warp", "float64": "warp"}


def test_tuner_saves_a_profile_without_warp(tmp_path, monkeypatch):
    """The tuner writes a profile that names the PyTorch kernels when Warp cannot run."""
    import json

    from ventorum.hardware import detector
    from ventorum.hardware import profile as prof
    from ventorum.hardware import tuner

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    prof.reset_profile_cache()
    try:
        monkeypatch.setattr(detector, "_detect_gpu_capabilities", lambda *args, **kwargs: {
            "available": True, "name": "Test GPU", "count": 1, "vram_gb": 8.0,
            "cuda_version": None, "compute_capability": None})
        monkeypatch.setattr(gpu, "available", lambda: True)
        monkeypatch.setattr(gpu, "warp_available", lambda: False)
        monkeypatch.setattr(gpu, "tenuon_available", lambda: (False, "Tenuon is not available (test)."))
        monkeypatch.setattr(gpu, "_check_warp",
                            lambda: (False, "NVIDIA Warp cannot run on this GPU (test)."))

        def steps(quick, say, hw, cores, classes, meas, settings, t_start, profile_mod, par, vt_mod,
                  warnings, no_gpu):
            choice, record = tuner._measure_kernel_backend(quick, say)
            meas["gpu_kernels"] = record
            settings["gpu"] = {"kernels": choice}
            return tuner._make_profile(profile_mod, settings, meas, hw, quick, 0.0, vt_mod)

        monkeypatch.setattr(tuner, "_tune_steps", steps)
        tuner.tune_machine(quick=True, save=True, verbose=False)
        data = json.loads((tmp_path / prof.PROFILE_FILENAME).read_text())
        assert data["settings"]["gpu"]["kernels"] == {"float32": "torch", "float64": "torch"}
        assert "not measured" in data["measurements"]["gpu_kernels"]["reason"]
        assert prof.active_profile() is not None
    finally:
        prof.reset_profile_cache()
