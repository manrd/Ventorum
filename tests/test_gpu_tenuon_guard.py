# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Regression tests of the Tenuon GPU capability check and kernel-backend name.

Tenuon is optional and inert: without Tenuon, or with Tenuon not selected,
``import ventorum`` does not import it, the backend list and the kernel
choices stay unchanged, and a manual ``"tenuon"`` selection is refused with
the reason when the capability check fails or the parity record is absent.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import inspect
import json
import os
import subprocess
import sys
import types
import warnings
from pathlib import Path

import pytest

from ventorum import gpu
from ventorum.aero import vortex  # keeps the settings lookup that it finds at its import: before a test replaces it
from ventorum.gpu import tenuon_support as ts
from ventorum.hardware import profile as profile_mod

#: The real settings lookup of the profile module (the fixture ``tenuon_env`` replaces it with a test dict).
_REAL_TUNED_SETTING = profile_mod.tuned_setting


def _signature(keywords):
    params = [inspect.Parameter("targets", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    params += [inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None) for name in keywords]
    return inspect.Signature(params)


def _fake_tenuon(monkeypatch, *, backends=("cpu", "cuda"), cuda=True, cusolver=True, version="0.7.0",
                 drop=None, drop_kw=None):
    """Put a fake Tenuon package in sys.modules with the required operator signatures."""
    module = types.ModuleType("tenuon")
    module.__spec__ = importlib.machinery.ModuleSpec("tenuon", None)
    module.__version__ = version
    module.available_backends = lambda: list(backends)
    module.cuda_compiled = lambda: cuda
    module.cusolver_compiled = lambda: cusolver
    module.rocm_compiled = lambda: False
    module.rocsolver_compiled = lambda: False
    ops = types.ModuleType("tenuon.ops")
    for name, keywords in ts.TENUON_API.items():
        if name == drop:
            continue
        keys = [key for key in keywords if not (drop_kw and (name, key) == drop_kw)]
        sig = _signature(keys)

        def fn(*args, **kwargs):
            return None

        fn.__signature__ = sig
        setattr(ops, name, fn)
    if drop != "DenseLU":
        ops.DenseLU = type("DenseLU", (), {"factorize": lambda self, *a, **k: None,
                                            "solve": lambda self, *a, **k: None})
    module.ops = ops
    monkeypatch.setitem(sys.modules, "tenuon", module)
    monkeypatch.setitem(sys.modules, "tenuon.ops", ops)
    return module, ops


def _caps_key(capabilities) -> str:
    """Return the short stable hash of a Tenuon capability set used to key the parity file."""
    text = json.dumps(capabilities if isinstance(capabilities, dict) else {}, sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _ok_report(meta, ok=True):
    """Return a complete GPU parity report for *meta*."""
    families = {name: {"ok": bool(ok), "worst": {}, "cases": {}} for name in (
        "lattice", "trefftz", "vjp", "panel3d", "panel2d", "bodies", "dense")}
    return {
        "ok": bool(ok), "version": meta["version"], "gpu": meta["gpu"],
        "capabilities": meta["capabilities"], "tolerances": {"float64": 1.0e-11},
        "worst": {}, "families": families,
        "errors": [] if ok else ["lattice.normal_free: relative error 1.0e-3 > tolerance 1.0e-11"],
        "seconds": 0.0,
    }


@pytest.fixture
def tenuon_env(monkeypatch, tmp_path):
    """Reset the GPU and Tenuon probes and make the profile settings controllable."""
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    profile_mod.reset_profile_cache()
    settings: dict = {}

    def fake(*keys, default=None):
        node = settings
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    import torch

    props = types.SimpleNamespace(name="Test GPU", total_memory=8 * 1024 ** 3, major=7, minor=5, gcnArchName=None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    monkeypatch.setattr(ts, "_tenuon_status", None)
    monkeypatch.setattr(ts, "_tenuon_meta", {})
    monkeypatch.setattr(gpu, "_status", (True, None))
    monkeypatch.setattr(gpu, "_warp_status", None)
    monkeypatch.setattr(gpu, "_check_warp", lambda: (False, "NVIDIA Warp is not used in this test."))
    monkeypatch.setattr(gpu, "_device", "auto")
    monkeypatch.setattr(gpu, "_kernels", "auto")
    monkeypatch.setattr(gpu, "_warned", set())
    monkeypatch.setattr(profile_mod, "tuned_setting", fake)
    yield settings
    profile_mod.reset_profile_cache()


def _all_families_ok():
    return {name: True for name in ("lattice", "trefftz", "vjp", "panel3d", "panel2d", "bodies", "dense")}


def _suite_keys():
    """Return the Ventorum version and the check-suite version that key a GPU parity record."""
    import ventorum
    from ventorum.gpu import tenuon_parity

    return {"ventorum_version": ventorum.__version__, "check_suite": tenuon_parity.CHECK_SUITE_VERSION}


def _valid_record(meta):
    return {"parity": "ok", "version": meta["version"], "gpu": meta["gpu"],
            "capabilities": meta["capabilities"], "tolerances": {}, "worst": {},
            "families": _all_families_ok(), "errors": [], **_suite_keys()}


def test_import_ventorum_does_not_import_tenuon():
    """Importing Ventorum and its GPU module does not load the optional Tenuon package."""
    root = Path(__import__("ventorum").__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    code = ("import sys, ventorum, ventorum.gpu\n"
            "assert 'tenuon' not in sys.modules, sorted(m for m in sys.modules if 'tenuon' in m)\n"
            "print('IMPORT_OK')\n")
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "IMPORT_OK" in proc.stdout
    assert "tenuon" not in proc.stdout


def test_missing_tenuon_is_unavailable_and_refused(tenuon_env, monkeypatch):
    """Without the package, the reason says it is not installed and the setting is refused."""
    monkeypatch.delitem(sys.modules, "tenuon", raising=False)
    real_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name == "tenuon" else real_find(name, *a, **k))
    ok, reason = gpu.tenuon_available()
    assert ok is False and "Tenuon is not installed" in reason
    assert gpu.tenuon_available() == (False, reason)
    info = gpu.info()
    assert info["tenuon"]["available"] is False and info["tenuon"]["reason"] == reason
    assert info["tenuon"]["version"] is None and info["tenuon"]["parity"] is None
    with pytest.raises(ValueError, match="Tenuon is not installed"):
        gpu.set_kernel_backend("tenuon")
    assert gpu.get_kernel_backend() == "auto"
    assert gpu.kernel_backend("lattice") != "tenuon"


def test_cpu_only_build_is_unavailable(tenuon_env, monkeypatch):
    """The CPU-only Tenuon build is not a GPU kernel set; the info gives its version."""
    _fake_tenuon(monkeypatch, backends=("cpu",), cuda=False, cusolver=False, version="0.7.0")
    ok, reason = gpu.tenuon_available()
    assert ok is False and "no GPU backend" in reason and "cpu" in reason
    info = gpu.info()["tenuon"]
    assert info["available"] is False and info["version"] == "0.7.0"
    assert info["cuda_compiled"] is False and info["cusolver_compiled"] is False
    with pytest.raises(ValueError, match="no GPU backend"):
        gpu.set_kernel_backend("tenuon")


def test_cuda_build_without_cusolver_is_unavailable(tenuon_env, monkeypatch):
    """A CUDA build without cuSOLVER lacks DenseLU and is refused."""
    _fake_tenuon(monkeypatch, cuda=True, cusolver=False)
    ok, reason = gpu.tenuon_available()
    assert ok is False and "CUDA or cuSOLVER" in reason


def test_outside_version_range_is_unavailable(tenuon_env, monkeypatch):
    """A Tenuon version outside the supported range is refused (capabilities are checked too)."""
    _fake_tenuon(monkeypatch, version="0.6.9")
    ok, reason = gpu.tenuon_available()
    assert ok is False and "outside the supported range" in reason
    _fake_tenuon(monkeypatch, version="1.0.0")
    monkeypatch.setattr(ts, "_tenuon_status", None)
    ok, reason = gpu.tenuon_available()
    assert ok is False and "outside the supported range" in reason


def test_missing_operator_is_unavailable(tenuon_env, monkeypatch):
    """A build without a required operator is refused, and the reason names it."""
    _fake_tenuon(monkeypatch, drop="laplace_polygon_matrices")
    ok, reason = gpu.tenuon_available()
    assert ok is False and "laplace_polygon_matrices" in reason
    assert "lack" in reason or "lacks" in reason


def test_missing_vjp_forward_operator_is_unavailable(tenuon_env, monkeypatch):
    """The masked forward operator of the VJP wrapper is part of the required capability set."""
    _fake_tenuon(monkeypatch, drop="biot_savart_open_polyline_masked_forward")
    ok, reason = gpu.tenuon_available()
    assert ok is False and "biot_savart_open_polyline_masked_forward" in reason


def test_missing_operator_keyword_is_unavailable(tenuon_env, monkeypatch):
    """A build without a required keyword argument is refused, and the reason names it."""
    _fake_tenuon(monkeypatch, drop_kw=("biot_savart_open_polyline_matrix", "col_index"))
    ok, reason = gpu.tenuon_available()
    assert ok is False and "biot_savart_open_polyline_matrix(col_index)" in reason


def test_import_failure_is_unavailable_without_paths(tenuon_env, monkeypatch):
    """An import failure (for example a missing CUDA library) is unavailable, without the message paths."""
    monkeypatch.delitem(sys.modules, "tenuon", raising=False)
    # The package is found, also on a machine without Tenuon: only its import fails.
    real_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: importlib.machinery.ModuleSpec("tenuon", None) if name == "tenuon"
                        else real_find(name, *a, **k))

    def broken(name, *args, **kwargs):
        raise ImportError("DLL load failed: C:\\private\\cuda.dll and /home/private/libcuda.so")

    monkeypatch.setattr(importlib, "import_module", broken)
    ok, reason = gpu.tenuon_available()
    assert ok is False and "Tenuon cannot be imported (ImportError)" in reason
    assert "private" not in reason and "cuda.dll" not in reason


def test_capable_build_probes_available_with_metadata(tenuon_env, monkeypatch):
    """A capable build is available with the version, backends and capability set."""
    _fake_tenuon(monkeypatch)
    ok, reason = gpu.tenuon_available()
    assert ok is True and reason is None
    meta = ts.tenuon_metadata()
    assert meta["version"] == "0.7.0" and meta["backends"] == ["cpu", "cuda"]
    assert meta["cuda_compiled"] is True and meta["cusolver_compiled"] is True
    caps = ts.tenuon_capabilities()
    assert caps == meta["capabilities"] and caps["version"] == "0.7.0"


def _capable(tenuon_env, monkeypatch):
    _fake_tenuon(monkeypatch)
    ok, reason = gpu.tenuon_available()
    assert ok is True and reason is None
    return ts.tenuon_metadata()


def test_tuned_tenuon_needs_a_valid_parity_record(tenuon_env, monkeypatch):
    """A tuned Tenuon choice is used only at float64 and with an ok record of the same capability set and GPU."""
    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    tenuon_env["gpu"] = {"precision": "float64", "kernels": {"float64": "tenuon", "float32": "warp"}}
    # No record: Warp (the other backend that can run) stays chosen.
    assert gpu.kernel_backend("lattice") == "warp"
    # Failed parity record: never chosen.
    tenuon_env["gpu"]["tenuon"] = {**_valid_record(meta), "parity": "failed"}
    assert gpu.kernel_backend("lattice") == "warp"
    # Another capability set: never chosen.
    caps = dict(meta["capabilities"], version="0.7.1")
    tenuon_env["gpu"]["tenuon"] = {**_valid_record(meta), "capabilities": caps}
    assert gpu.kernel_backend("lattice") == "warp"
    assert gpu.kernel_backend("vjp") == "warp"
    # Another GPU: never chosen.
    tenuon_env["gpu"]["tenuon"] = {**_valid_record(meta), "gpu": "Another GPU"}
    assert gpu.kernel_backend("lattice") == "warp"
    # The valid record of this capability set and GPU selects Tenuon for the families that a tuned choice may switch.
    tenuon_env["gpu"]["tenuon"] = _valid_record(meta)
    assert gpu.kernel_backend("lattice") == "tenuon"
    assert gpu.kernel_backend("vjp") == "tenuon"
    # The GPU 3D panel kernels use Tenuon only after a manual selection.
    assert gpu.kernel_backend("panel3d") == "warp"
    # Tenuon has no ring kernels: the ring family uses Warp when it can run.
    assert gpu.kernel_backend("ring") == "warp"


def test_tuned_gpu_kernels_are_per_precision_and_float32_never_selects_tenuon(tenuon_env, monkeypatch):
    """The choice is per precision; float32 never selects Tenuon from the tuned profile."""
    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    tenuon_env["gpu"] = {"precision": "float32",
                         "kernels": {"float32": "torch", "float64": "tenuon"},
                         "tenuon": _valid_record(meta)}
    assert gpu.kernel_backend("lattice") == "torch"
    tenuon_env["gpu"]["precision"] = "float64"
    assert gpu.kernel_backend("lattice") == "tenuon"
    # Even a profile entry that names tenuon for float32 does not select it there.
    tenuon_env["gpu"] = {"precision": "float32",
                         "kernels": {"float32": "tenuon", "float64": "tenuon"},
                         "tenuon": _valid_record(meta)}
    assert gpu.kernel_backend("lattice") == "warp"
    assert gpu.kernel_backend("vjp") == "warp"
    # An old schema-4 scalar choice: warp and torch apply to both precisions; tenuon only to float64.
    tenuon_env["gpu"] = {"precision": "float32", "kernels": "tenuon", "tenuon": _valid_record(meta)}
    assert gpu.kernel_backend("lattice") == "warp"
    tenuon_env["gpu"]["precision"] = "float64"
    assert gpu.kernel_backend("lattice") == "tenuon"
    tenuon_env["gpu"] = {"precision": "float32", "kernels": "torch"}
    assert gpu.kernel_backend("lattice") == "torch"
    tenuon_env["gpu"]["precision"] = "float64"
    assert gpu.kernel_backend("lattice") == "torch"


def test_tuned_tenuon_choice_does_not_select_manual_only_families(tenuon_env, monkeypatch):
    """A tuned Tenuon choice at float64 leaves the manual-only 3D panel, 2D panel and body families off."""
    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    tenuon_env["gpu"] = {"precision": "float64",
                         "kernels": {"float32": "warp", "float64": "tenuon"},
                         "tenuon": _valid_record(meta)}
    assert gpu.get_kernel_backend() == "auto"
    assert gpu.kernel_backend("lattice") == "tenuon"
    assert gpu.kernel_backend("panel3d") == "warp"
    assert ts.tenuon_selected() is True and ts.tenuon_selected("panel3d") is False
    assert ts.tenuon_manual_selected() is False
    # A manual selection switches the manual-only families on.
    gpu.set_kernel_backend("tenuon")
    assert gpu.get_kernel_backend() == "tenuon"
    assert gpu.kernel_backend("panel3d") == "tenuon"
    assert ts.tenuon_selected("panel3d") is True
    assert ts.tenuon_manual_selected() is True
    # The automatic switch keeps the tuned choice and the manual-only families off.
    gpu.set_kernel_backend("auto")
    assert gpu.kernel_backend("lattice") == "tenuon"
    assert gpu.kernel_backend("panel3d") == "warp"
    assert ts.tenuon_manual_selected() is False
    # Without Warp, the 3D panel family uses the PyTorch kernels.
    monkeypatch.setattr(gpu, "warp_available", lambda: False)
    assert gpu.kernel_backend("lattice") == "tenuon"
    assert gpu.kernel_backend("panel3d") == "torch"


def test_dense_solves_use_tenuon_only_after_a_manual_selection(tenuon_env, monkeypatch):
    """A tuned Tenuon choice switches the lattice kernels and keeps the LU of PyTorch in every dense GPU solve."""
    import torch

    from ventorum.gpu import linalg_tenuon

    class DeviceTensor(torch.Tensor):
        """A tensor that says that it is on a CUDA device (no GPU is necessary)."""

        is_cuda = True

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    tenuon_env["gpu"] = {"precision": "float64", "kernels": {"float32": "warp", "float64": "tenuon"},
                         "tenuon": _valid_record(meta)}
    matrices = [torch.eye(3, dtype=dtype).as_subclass(DeviceTensor) for dtype in (torch.float64, torch.float32)]
    assert gpu.kernel_backend("lattice") == "tenuon"
    for matrix in matrices:
        assert linalg_tenuon.ready(matrix) is False
        assert linalg_tenuon.ready(matrix, "panel3d") is False
    # A manual selection switches the dense solves on, in both precisions.
    gpu.set_kernel_backend("tenuon")
    for precision in ("float64", "float32"):
        tenuon_env["gpu"]["precision"] = precision
        for matrix in matrices:
            assert linalg_tenuon.ready(matrix) is True
            assert linalg_tenuon.ready(matrix, "panel3d") is True
    assert linalg_tenuon.ready(torch.eye(3)) is False
    gpu.set_kernel_backend("auto")
    assert not any(linalg_tenuon.ready(matrix) for matrix in matrices)


def test_ring_family_falls_back_to_torch_without_warp(tenuon_env, monkeypatch):
    """With Tenuon selected at float64 and no Warp, the ring family uses the PyTorch kernels."""
    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(gpu, "warp_available", lambda: False)
    monkeypatch.setattr(gpu, "_check_warp", lambda: (False, "NVIDIA Warp cannot run (test)."))
    tenuon_env["gpu"] = {"precision": "float64",
                         "kernels": {"float32": "torch", "float64": "tenuon"},
                         "tenuon": _valid_record(meta)}
    assert gpu.kernel_backend("ring") == "torch"
    assert gpu.kernel_backend("lattice") == "tenuon"


def test_manual_tenuon_with_valid_record_is_selected(tenuon_env, monkeypatch):
    """A manual tenuon setting with an ok parity record selects it; families without Tenuon kernels fall back."""
    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    tenuon_env["gpu"] = {"tenuon": _valid_record(meta)}
    gpu.set_kernel_backend("tenuon")
    assert gpu.get_kernel_backend() == "tenuon"
    assert gpu.kernel_backend("lattice") == "tenuon"
    assert gpu.kernel_backend("ring") == "warp"


def test_bad_backend_name_still_refused(tenuon_env):
    """The new name does not change the unknown-backend error."""
    with pytest.raises(ValueError, match="Unknown kernel backend"):
        gpu.set_kernel_backend("triton")


def _fake_check(tenuon_env, monkeypatch, ok=True):
    """Replace the parity check and its record write with a fake that updates the test settings."""
    meta = _capable(tenuon_env, monkeypatch)
    calls = []

    def check(families=None, device=None, record=True):
        calls.append({"families": families, "device": device, "record": record})
        report = {"ok": ok, "version": meta["version"], "gpu": meta["gpu"],
                  "capabilities": meta["capabilities"], "tolerances": {"float64": 1.0e-11},
                  "worst": {}, "families": _all_families_ok(), "errors": [] if ok else
                  ["lattice.normal_free: relative error 4.200e-05 > tolerance 1.0e-11"],
                  "seconds": 1.0}
        if record:
            tenuon_env.setdefault("gpu", {})["tenuon"] = {
                "parity": "ok" if ok else "failed", "version": meta["version"], "gpu": meta["gpu"],
                "capabilities": meta["capabilities"], "tolerances": report["tolerances"],
                "worst": report["worst"], "families": report["families"], "errors": report["errors"],
                **_suite_keys()}
        return report

    monkeypatch.setattr(gpu, "check_tenuon_parity", check)
    return calls


def test_manual_tenuon_without_record_runs_the_check_once(tenuon_env, monkeypatch):
    """A manual selection without a parity record runs the check once, records it and selects Tenuon."""
    calls = _fake_check(tenuon_env, monkeypatch, ok=True)
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    gpu.set_kernel_backend("tenuon")
    assert len(calls) == 1 and calls[0]["record"] is True
    assert gpu.get_kernel_backend() == "tenuon"
    assert gpu.kernel_backend("lattice") == "tenuon"
    # The recorded ok result of the same capability set is used again: no second check.
    gpu.set_kernel_backend("tenuon")
    assert len(calls) == 1


def test_env_tenuon_selection_runs_the_parity_check_on_first_use(tenuon_env, monkeypatch):
    """A manual tenuon start value (VENTORUM_GPU_KERNELS=tenuon) runs the parity check on first use."""
    calls = _fake_check(tenuon_env, monkeypatch, ok=True)
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    monkeypatch.setattr(gpu, "_kernels", "tenuon")
    assert gpu.kernel_backend("lattice") == "tenuon"
    assert len(calls) == 1 and calls[0]["record"] is True
    # The recorded ok result is used again: no second check.
    assert gpu.kernel_backend("lattice") == "tenuon"
    assert len(calls) == 1


def test_env_tenuon_selection_failed_check_refuses_with_measured_errors(tenuon_env, monkeypatch):
    """A manual tenuon start value refuses with the measured errors when the parity check fails."""
    calls = _fake_check(tenuon_env, monkeypatch, ok=False)
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    monkeypatch.setattr(gpu, "_kernels", "tenuon")
    with pytest.raises(ValueError, match="4.200e-05"):
        gpu.kernel_backend("lattice")
    assert len(calls) == 1 and calls[0]["record"] is True
    assert gpu.get_kernel_backend() == "tenuon"


def test_env_tenuon_selection_without_tenuon_refuses(tenuon_env, monkeypatch):
    """A manual tenuon start value is refused when Tenuon is not available."""
    monkeypatch.setattr(gpu, "tenuon_available",
                        lambda: (False, "Tenuon is not installed (optional package 'tenuon')."))
    monkeypatch.setattr(gpu, "_kernels", "tenuon")
    with pytest.raises(ValueError, match="Tenuon is not installed"):
        gpu.kernel_backend("lattice")


def test_forced_vjp_tenuon_on_gpu_falls_back_with_a_warning(tenuon_env, monkeypatch):
    """A forced GPU Tenuon VJP backend without a GPU parity record falls back with a warning that gives the reason."""
    from ventorum.sensitivity import kernels as K

    _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    monkeypatch.setattr(K, "_warp_state", None)  # An earlier test on a machine without CUDA can leave False here.
    monkeypatch.setattr(K, "_HAVE_TORCH", True)
    monkeypatch.setattr(K.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(K, "_forced", "tenuon")
    with pytest.warns(RuntimeWarning, match="parity record"):
        path, backend = K.resolve("auto", "cuda")
    assert path == "kernels" and backend == "warp"


@pytest.mark.parametrize("source", ["forced", "tuned", "default"])
@pytest.mark.parametrize("warp", [True, False])
def test_gpu_tenuon_vjp_choice_names_the_kernels_that_run(tenuon_env, monkeypatch, source, warp):
    """The GPU Tenuon VJP kernels run in float64 only: float32 partials name the Warp or PyTorch kernels and the reason."""
    from ventorum.sensitivity import kernels as K

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(gpu, "warp_available", lambda: warp)
    monkeypatch.setattr(K, "_warp_state", None)
    monkeypatch.setattr(K, "_HAVE_TORCH", True)
    monkeypatch.setattr(K.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(K, "_forced", "tenuon" if source == "forced" else None)
    tenuon_env["gpu"] = {"tenuon": _valid_record(meta)}
    if source == "tuned":
        # A profile that names Tenuon for float32 cannot select it there: the default applies.
        tenuon_env["grad_vjp"] = {"small": {"gpu": {"float32": "warp" if warp else "torch_kernels", "float64": "tenuon"}}}
    if source == "default":
        gpu.set_kernel_backend("tenuon")
    fallback = "warp" if warp else "torch_kernels"
    for method in ("auto", "kernels"):
        if source == "tuned" and method == "kernels":
            continue  # "kernels" does not read the profile.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert K.resolve(method, "cuda", 100, "float64") == ("kernels", "tenuon")
            assert K.resolve(method, "cuda", 100, "float32") == ("kernels", fallback)
            path, backend, note = K._resolve(method, "cuda", 100, "float64")
            assert (path, backend, note) == ("kernels", "tenuon", None)
            path, backend, note = K._resolve(method, "cuda", 100, "float32")
        assert (path, backend) == ("kernels", fallback)
        if source == "tuned":
            assert note is None  # The profile chose this backend: nothing fell back.
        else:
            assert "float64" in note and "Tenuon" in note and fallback in note
    # Without a precision, the GPU precision setting decides (float32 is the default).
    monkeypatch.setattr(gpu, "_precision", "float64")
    assert K.resolve("auto", "cuda", 100)[1] == "tenuon"
    monkeypatch.setattr(gpu, "_precision", "float32")
    assert K.resolve("auto", "cuda", 100)[1] == fallback


def test_manual_tenuon_failed_check_refuses_with_measured_errors(tenuon_env, monkeypatch):
    """A failed parity check is recorded once and the selection raises with the measured errors."""
    calls = _fake_check(tenuon_env, monkeypatch, ok=False)
    with pytest.raises(ValueError, match="4.200e-05"):
        gpu.set_kernel_backend("tenuon")
    assert len(calls) == 1
    assert gpu.get_kernel_backend() == "auto"
    assert tenuon_env["gpu"]["tenuon"]["parity"] == "failed"
    # The recorded failed result is refused again without a new check.
    with pytest.raises(ValueError, match="parity check failed"):
        gpu.set_kernel_backend("tenuon")
    assert len(calls) == 1


def test_manual_tenuon_stale_record_runs_the_check_again(tenuon_env, monkeypatch):
    """A record of another capability set is stale: the check runs again and replaces it."""
    calls = _fake_check(tenuon_env, monkeypatch, ok=True)
    meta = ts.tenuon_metadata()
    tenuon_env["gpu"] = {"tenuon": {**_valid_record(meta), "capabilities": dict(meta["capabilities"], version="0.6.0")}}
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    gpu.set_kernel_backend("tenuon")
    assert len(calls) == 1
    assert tenuon_env["gpu"]["tenuon"]["capabilities"] == meta["capabilities"]
    assert gpu.get_kernel_backend() == "tenuon"


def test_manual_tenuon_selection_works_with_autotune_disabled(tenuon_env, monkeypatch, tmp_path):
    """With autotuning disabled the record goes to the parity file and no profile is created."""
    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import detector

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("VENTORUM_DISABLE_AUTOTUNE", "1")
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    profile_mod.reset_profile_cache()
    try:
        meta = _capable(tenuon_env, monkeypatch)
        calls = []
        report = _ok_report(meta)

        def check(families=None, device=None, record=True):
            calls.append(record)
            if record:
                tenuon_parity.record_tenuon_parity(report)
            return report

        monkeypatch.setattr(gpu, "check_tenuon_parity", check)
        gpu.set_kernel_backend("tenuon")
        assert calls == [True]
        assert gpu.get_kernel_backend() == "tenuon"
        assert gpu.kernel_backend("lattice") == "tenuon"
        assert not (tmp_path / "machine_profile.json").exists()
        assert profile_mod.active_profile() is None
        data = json.loads((tmp_path / "tenuon_parity.json").read_text(encoding="utf-8"))
        assert data["gpu"]["record"]["parity"] == "ok"
        assert data["gpu"]["version"] == meta["version"]
        assert data["gpu"]["capability_key"] == _caps_key(meta["capabilities"])
        assert data["gpu"]["fingerprint"] == "test-fingerprint"
        assert data["gpu"]["gpu"] == meta["gpu"]
        # The recorded result is used again: a second selection does not run the check again.
        gpu.set_kernel_backend("tenuon")
        assert calls == [True]
    finally:
        profile_mod.reset_profile_cache()


def test_record_tenuon_parity_writes_the_profile_record(tmp_path, monkeypatch):
    """record_tenuon_parity keeps the other profile keys and writes the parity summary under gpu.tenuon."""
    from ventorum.hardware import detector
    from ventorum.hardware import profile as prof
    from ventorum.gpu import tenuon_parity

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    prof.reset_profile_cache()
    try:
        prof.save_profile({"schema": 4, "fingerprint": "test-fingerprint",
                           "settings": {"gpu": {"kernels": "torch"}}, "measurements": {}})
        report = {"ok": False, "version": "0.7.0", "gpu": "Test GPU",
                  "capabilities": {"version": "0.7.0", "backends": ["cpu", "cuda"]},
                  "tolerances": {"float64": 1.0e-11}, "worst": {"lattice": {"case": "normal_free", "rel": 4.2e-5}},
                  "families": {"lattice": {"ok": False}, "dense": {"ok": True}},
                  "errors": ["lattice.normal_free: relative error 4.200e-05 > tolerance 1.0e-11"], "seconds": 8.0}
        record = tenuon_parity.record_tenuon_parity(report)
        data = prof.read_profile()
        assert data["settings"]["gpu"]["kernels"] == "torch"
        saved = data["settings"]["gpu"]["tenuon"]
        assert saved == record
        assert saved["parity"] == "failed" and saved["version"] == "0.7.0" and saved["gpu"] == "Test GPU"
        assert saved["families"]["lattice"] is False and saved["families"]["dense"] is True
        assert saved["errors"] == report["errors"] and saved["tolerances"] == report["tolerances"]
        assert prof.active_profile() is not None
        # A partial check (not every family) is not an ok record.
        partial = {**report, "ok": True, "errors": [],
                   "families": {name: {"ok": True} for name in tenuon_parity.FAMILIES if name != "vjp"}}
        saved = tenuon_parity.record_tenuon_parity(partial)
        assert saved["parity"] == "failed" and "did not cover every kernel family" in saved["errors"][-1]
        # Without an active profile the record goes to tenuon_parity.json; no profile is written.
        prof.profile_path().unlink()
        prof.reset_profile_cache()
        report["ok"] = True
        report["errors"] = []
        report["families"] = {name: {"ok": True} for name in tenuon_parity.FAMILIES}
        saved = tenuon_parity.record_tenuon_parity(report)
        assert not prof.profile_path().exists()
        assert prof.active_profile() is None
        parity_path = tmp_path / "tenuon_parity.json"
        data = json.loads(parity_path.read_text(encoding="utf-8"))
        entry = data["gpu"]
        assert entry["version"] == "0.7.0"
        assert entry["capability_key"] == _caps_key(report["capabilities"])
        assert entry["fingerprint"] == "test-fingerprint"
        assert entry["gpu"] == "Test GPU"
        assert entry["record"] == saved and saved["parity"] == "ok"
    finally:
        prof.reset_profile_cache()


def test_gpu_parity_record_file_without_profile_reads_once(tenuon_env, monkeypatch, tmp_path):
    """Without an active profile the GPU record goes to tenuon_parity.json and is reused."""
    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import detector

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    report = _ok_report(meta)
    record = tenuon_parity.record_tenuon_parity(report)
    parity_path = tmp_path / "tenuon_parity.json"
    assert not (tmp_path / "machine_profile.json").exists()
    assert profile_mod.active_profile() is None
    assert parity_path.exists()
    data = json.loads(parity_path.read_text(encoding="utf-8"))
    entry = data["gpu"]
    assert entry["version"] == meta["version"]
    assert entry["capability_key"] == _caps_key(meta["capabilities"])
    assert entry["fingerprint"] == "test-fingerprint"
    assert entry["gpu"] == meta["gpu"]
    assert entry["record"] == record and record["parity"] == "ok"

    # A new process reads the stored record and does not run the check again.
    profile_mod.reset_profile_cache()
    state, reason, found = gpu._tenuon_record_state()
    assert state == "ok" and reason is None and found == record
    calls = []

    def check(families=None, device=None, record=True):
        calls.append(record)
        return report

    monkeypatch.setattr(gpu, "check_tenuon_parity", check)
    gpu.set_kernel_backend("tenuon")
    assert calls == []
    assert gpu.get_kernel_backend() == "tenuon"
    assert not (tmp_path / "machine_profile.json").exists()

    # A stale entry is no record: the selection runs the check again and replaces the file.
    data = json.loads(parity_path.read_text(encoding="utf-8"))
    data["gpu"]["capability_key"] = "0000000000000000"
    parity_path.write_text(json.dumps(data), encoding="utf-8")
    profile_mod.reset_profile_cache()
    state, _, _ = gpu._tenuon_record_state()
    assert state in ("missing", "stale")

    def writing_check(families=None, device=None, record=True):
        calls.append(record)
        if record:
            tenuon_parity.record_tenuon_parity(report)
        return report

    monkeypatch.setattr(gpu, "check_tenuon_parity", writing_check)
    gpu.set_kernel_backend("tenuon")
    assert calls == [True]
    data = json.loads(parity_path.read_text(encoding="utf-8"))
    assert data["gpu"]["capability_key"] == _caps_key(meta["capabilities"])
    assert not (tmp_path / "machine_profile.json").exists()

    # An unreadable file is no record: the check runs again and replaces the file.
    parity_path.write_text("{not json", encoding="utf-8")
    profile_mod.reset_profile_cache()
    state, _, _ = gpu._tenuon_record_state()
    assert state in ("missing", "stale")
    gpu.set_kernel_backend("tenuon")
    assert calls == [True, True]
    data = json.loads(parity_path.read_text(encoding="utf-8"))
    assert data["gpu"]["record"]["parity"] == "ok"
    assert not (tmp_path / "machine_profile.json").exists()


def test_gpu_parity_file_write_failure_keeps_memory(tenuon_env, monkeypatch, tmp_path):
    """A failed parity file write warns once, keeps the record in memory and leaves no temporary file."""
    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import detector

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    target = tmp_path / "tenuon_parity.json"

    def no_replace(src, dst):
        raise PermissionError("read-only configuration folder")

    monkeypatch.setattr(os, "replace", no_replace)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        record = tenuon_parity.record_tenuon_parity(_ok_report(meta))
        again = tenuon_parity.record_tenuon_parity(_ok_report(meta))
    assert record["parity"] == "ok" and again == record
    text = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(text) == 1
    assert "tenuon_parity.json" in text[0]
    assert not target.exists()
    assert not list(tmp_path.glob("*.tmp"))
    state, _, found = gpu._tenuon_record_state()
    assert state == "ok" and found == record
    assert not (tmp_path / "machine_profile.json").exists()


def test_gpu_parity_record_creates_a_missing_config_folder(tenuon_env, monkeypatch, tmp_path):
    """Without a configuration folder the GPU record creates it for tenuon_parity.json only."""
    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import detector

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    missing = tmp_path / "user_config" / "Ventorum"
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(missing))
    profile_mod.reset_profile_cache()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        record = tenuon_parity.record_tenuon_parity(_ok_report(meta))
    assert record["parity"] == "ok"
    assert not [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert sorted(p.name for p in missing.iterdir()) == ["tenuon_parity.json"]
    assert profile_mod.active_profile() is None
    # A new process reads the record from the file.
    profile_mod.reset_profile_cache()
    state, _, found = gpu._tenuon_record_state()
    assert state == "ok" and found == record


@pytest.mark.parametrize("with_profile", [False, True])
def test_gpu_parity_record_in_a_write_denied_folder_keeps_memory(tenuon_env, monkeypatch, tmp_path,
                                                                 deny_file_creation, with_profile):
    """A folder that refuses new files: one open per write, one warning, the record stays in memory."""
    import tempfile

    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import detector

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    if with_profile:
        # A profile without a Tenuon record, as one that an administrator tuned and made read-only.
        profile_mod.save_profile({"schema": profile_mod.SCHEMA_VERSION, "fingerprint": "test-fingerprint",
                                  "settings": {}, "measurements": {}})
    profile_mod.reset_profile_cache()
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    deny_file_creation(tmp_path)
    # On Windows tempfile retries a refused name up to TMP_MAX (2**31 - 1) times, because
    # os.access does not read the folder ACL. The bound makes such a retry loop fail at once.
    monkeypatch.setattr(tempfile, "TMP_MAX", 50)
    opened = []
    real_open = os.open

    def counting_open(path, flags, *args, **kwargs):
        if Path(path).parent == tmp_path:
            opened.append(Path(path).name)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", counting_open)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        record = tenuon_parity.record_tenuon_parity(_ok_report(meta))
        again = tenuon_parity.record_tenuon_parity(_ok_report(meta))
    assert record["parity"] == "ok" and again == record
    assert len(opened) == 2, opened
    text = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(text) == 1, text
    assert "PermissionError" in text[0]
    assert ("machine_profile.json" if with_profile else "tenuon_parity.json") in text[0]
    state, _, found = gpu._tenuon_record_state()
    assert state == "ok" and found == record
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_gpu_failed_parity_record_file_saved_and_reused(tenuon_env, monkeypatch, tmp_path):
    """A failed GPU check without a profile is saved in tenuon_parity.json and refused with its reason."""
    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import detector

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    failed = _ok_report(meta, ok=False)
    record = tenuon_parity.record_tenuon_parity(failed)
    parity_path = tmp_path / "tenuon_parity.json"
    assert not (tmp_path / "machine_profile.json").exists()
    assert profile_mod.active_profile() is None
    entry = json.loads(parity_path.read_text(encoding="utf-8"))["gpu"]
    assert entry["fingerprint"] == "test-fingerprint"
    assert entry["record"] == record
    assert record["parity"] == "failed"
    assert record["families"]["lattice"] is False
    assert record["errors"] == failed["errors"]

    # A new process reuses the matching failed record and never runs the check again.
    profile_mod.reset_profile_cache()
    state, reason, found = gpu._tenuon_record_state()
    assert state == "failed" and "failed" in reason and found == record
    calls = []

    def check(families=None, device=None, record=True):
        calls.append(record)
        return failed

    monkeypatch.setattr(gpu, "check_tenuon_parity", check)
    with pytest.raises(ValueError, match="lattice.normal_free"):
        gpu.set_kernel_backend("tenuon")
    assert calls == []
    assert gpu.get_kernel_backend() == "auto"


def test_gpu_parity_file_entry_of_another_machine_is_not_used(tenuon_env, monkeypatch, tmp_path):
    """A failed GPU entry of another machine fingerprint (a copied folder) is no record: the check runs."""
    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import detector

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    tenuon_parity.record_tenuon_parity(_ok_report(meta, ok=False))
    parity_path = tmp_path / "tenuon_parity.json"
    data = json.loads(parity_path.read_text(encoding="utf-8"))
    data["gpu"]["fingerprint"] = "another-machine"
    parity_path.write_text(json.dumps(data), encoding="utf-8")
    profile_mod.reset_profile_cache()
    assert gpu._tenuon_record_state()[0] == "missing"
    calls = []

    def check(families=None, device=None, record=True):
        calls.append(record)
        if record:
            tenuon_parity.record_tenuon_parity(_ok_report(meta))
        return _ok_report(meta)

    monkeypatch.setattr(gpu, "check_tenuon_parity", check)
    gpu.set_kernel_backend("tenuon")
    assert calls == [True]
    assert gpu.get_kernel_backend() == "tenuon"
    entry = json.loads(parity_path.read_text(encoding="utf-8"))["gpu"]
    assert entry["fingerprint"] == "test-fingerprint" and entry["record"]["parity"] == "ok"


def test_gpu_refusal_from_a_saved_failed_record_says_so(tenuon_env, monkeypatch, tmp_path):
    """The refusal from a saved failed GPU record gives its date, says that no check ran and how to check again."""
    import re

    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import detector

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    calls = []

    def check(families=None, device=None, record=True):
        calls.append(record)
        report = _ok_report(meta, ok=False)
        if record:
            tenuon_parity.record_tenuon_parity(report)
        return report

    monkeypatch.setattr(gpu, "check_tenuon_parity", check)
    with pytest.raises(ValueError, match="parity check failed") as fresh:
        gpu.set_kernel_backend("tenuon")
    assert calls == [True]
    assert "lattice.normal_free" in str(fresh.value) and "no new check ran" not in str(fresh.value)
    parity_path = tmp_path / "tenuon_parity.json"
    date = json.loads(parity_path.read_text(encoding="utf-8"))["gpu"]["record"]["date"]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", date)
    # A new process reads the saved failed record.
    profile_mod.reset_profile_cache()
    with pytest.raises(ValueError, match="parity check failed") as saved:
        gpu.set_kernel_backend("tenuon")
    assert calls == [True]
    text = str(saved.value)
    assert "no new check ran" in text and "lattice.normal_free" in text
    assert f"on {date}" in text
    assert "ventorum-tune" in text and str(parity_path) in text


@pytest.mark.parametrize("where", ["file", "file_with_cpu_entry", "profile", "profile_not_writable"])
def test_gpu_refusal_names_the_place_of_the_failed_record(tenuon_env, monkeypatch, tmp_path, where):
    """The refusal names the place where the record is: a write that failed leaves it in memory only."""
    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import detector

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    monkeypatch.setattr(profile_mod, "tuned_setting", _REAL_TUNED_SETTING)
    parity_path, profile_path = tmp_path / "tenuon_parity.json", tmp_path / "machine_profile.json"
    if where == "file_with_cpu_entry":
        parity_path.write_text(json.dumps({"schema": 1, "cpu": {"version": "0.7.0", "record": {"parity_ok": True}}}),
                               encoding="utf-8")
    elif where == "profile":
        profile_mod.save_profile({"schema": profile_mod.SCHEMA_VERSION, "fingerprint": "test-fingerprint",
                                  "settings": {}, "measurements": {}})
    elif where == "profile_not_writable":
        _stale_profile(meta)
    profile_mod.reset_profile_cache()
    calls = []

    def check(families=None, device=None, record=True):
        calls.append(record)
        tenuon_parity.record_tenuon_parity(_ok_report(meta, ok=False))
        return _ok_report(meta, ok=False)

    monkeypatch.setattr(gpu, "check_tenuon_parity", check)
    if where in ("file_with_cpu_entry", "profile_not_writable"):
        def no_replace(src, dst):
            raise PermissionError("read-only configuration folder")

        monkeypatch.setattr(os, "replace", no_replace)
    texts = []
    for _ in range(2):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with pytest.raises(ValueError, match="parity check failed") as refusal:
                gpu.set_kernel_backend("tenuon")
        texts.append(str(refusal.value))
    assert calls == [True]
    assert "no new check ran" not in texts[0] and "no new check ran" in texts[1]
    places = {"file": f"in {parity_path}", "file_with_cpu_entry": "in the memory of this process",
              "profile": f"in the machine profile {profile_path}",
              "profile_not_writable": "in the memory of this process"}
    for text in texts:
        assert places[where] in text, text
        assert not any(other in text for other in set(places.values()) - {places[where]}), text
        # This process keeps the failed record, so the advice needs a new process.
        assert "start a new process" in text, text


def test_gpu_failed_record_stays_in_this_process_after_the_file_is_deleted(tenuon_env, monkeypatch, tmp_path):
    """After the deletion that the text names, a new process checks again; the same process still refuses."""
    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import detector

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    outcome = {"ok": False}
    calls = []

    def check(families=None, device=None, record=True):
        calls.append(record)
        tenuon_parity.record_tenuon_parity(_ok_report(meta, ok=outcome["ok"]))
        return _ok_report(meta, ok=outcome["ok"])

    monkeypatch.setattr(gpu, "check_tenuon_parity", check)
    with pytest.raises(ValueError, match="parity check failed"):
        gpu.set_kernel_backend("tenuon")
    (tmp_path / "tenuon_parity.json").unlink()
    outcome["ok"] = True
    with pytest.raises(ValueError, match="no new check ran.*start a new process"):
        gpu.set_kernel_backend("tenuon")
    assert calls == [True]
    profile_mod.reset_profile_cache()  # A new process.
    gpu.set_kernel_backend("tenuon")
    assert calls == [True, True] and gpu.get_kernel_backend() == "tenuon"


def test_gpu_parity_records_follow_the_ventorum_version_and_check_suite(tenuon_env, monkeypatch, tmp_path):
    """A Ventorum update, a new check suite or a record without these keys makes a saved GPU record stale."""
    import ventorum
    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import detector

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    parity_path = tmp_path / "tenuon_parity.json"
    record = tenuon_parity.record_tenuon_parity(_ok_report(meta, ok=False))
    entry = json.loads(parity_path.read_text(encoding="utf-8"))["gpu"]
    for node in (entry, record):
        assert node["ventorum_version"] == ventorum.__version__
        assert node["check_suite"] == tenuon_parity.CHECK_SUITE_VERSION
    profile_mod.reset_profile_cache()
    assert gpu._tenuon_record_state()[0] == "failed"
    calls = []

    def check(families=None, device=None, record=True):
        calls.append(record)
        if record:
            tenuon_parity.record_tenuon_parity(_ok_report(meta))
        return _ok_report(meta)

    monkeypatch.setattr(gpu, "check_tenuon_parity", check)
    # A new check suite: the saved failed record does not refuse; the selection checks again.
    monkeypatch.setattr(tenuon_parity, "CHECK_SUITE_VERSION", tenuon_parity.CHECK_SUITE_VERSION + 1)
    profile_mod.reset_profile_cache()
    assert gpu._tenuon_record_state()[0] in ("missing", "stale")
    gpu.set_kernel_backend("tenuon")
    assert calls == [True]
    assert gpu._tenuon_record_state()[0] == "ok"
    # A Ventorum update: the saved ok record is stale.
    monkeypatch.setattr(ventorum, "__version__", ventorum.__version__ + ".post1")
    profile_mod.reset_profile_cache()
    assert gpu._tenuon_record_state()[0] in ("missing", "stale")
    # A profile record without the two keys (from an older Ventorum) is stale.
    old = {key: value for key, value in _valid_record(meta).items() if key not in ("ventorum_version", "check_suite")}
    tenuon_env["gpu"] = {"tenuon": old}
    state, reason, _ = gpu._tenuon_record_state()
    assert state == "stale" and "Ventorum version" in reason
    tenuon_env["gpu"] = {"tenuon": _valid_record(meta)}
    assert gpu._tenuon_record_state()[0] == "ok"


def _stale_profile(meta):
    """Save a profile with a GPU Tenuon record of an older Ventorum version, as after a Ventorum update."""
    stale = {**_valid_record(meta), "ventorum_version": "0.0.1",
             "worst": {"lattice": {"case": "normal_free", "rel": 1.0e-16, "tolerance": 1.0e-11}}}
    profile_mod.save_profile({"schema": profile_mod.SCHEMA_VERSION, "fingerprint": "test-fingerprint",
                              "settings": {"gpu": {"tenuon": stale}}, "measurements": {}})
    profile_mod.reset_profile_cache()


@pytest.mark.parametrize("folder", ["open", "denied", "replaced"])
def test_gpu_selection_with_a_stale_profile_record_uses_the_new_check(tenuon_env, monkeypatch, tmp_path,
                                                                       deny_file_creation, folder):
    """A check that passes is accepted, also when the profile on disk does not give its record.

    ``"denied"``: the folder refuses new files, so the stale record stays on
    disk. ``"replaced"``: another process replaces the file just after the
    write of this process, so this process cannot read it for a moment (seen
    on Windows with two processes).
    """
    from ventorum.gpu import tenuon_parity
    from ventorum.hardware import detector

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    monkeypatch.setattr(profile_mod, "tuned_setting", _REAL_TUNED_SETTING)
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    _stale_profile(meta)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    calls = []

    def check(families=None, device=None, record=True):
        calls.append(record)
        tenuon_parity.record_tenuon_parity(_ok_report(meta))
        return _ok_report(meta)

    monkeypatch.setattr(gpu, "check_tenuon_parity", check)
    if folder == "denied":
        deny_file_creation(tmp_path)
    if folder == "replaced":
        real_save, real_read = profile_mod.save_profile, profile_mod.read_profile

        def save_and_lose_sight(*args, **kwargs):
            out = real_save(*args, **kwargs)
            monkeypatch.setattr(profile_mod, "read_profile", lambda path=None: None)
            return out

        monkeypatch.setattr(profile_mod, "save_profile", save_and_lose_sight)
    assert gpu._tenuon_record_state()[0] == "stale"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gpu.set_kernel_backend("tenuon")
        assert gpu.kernel_backend("lattice") == "tenuon"
        gpu.set_kernel_backend("tenuon")
        # The start value VENTORUM_GPU_KERNELS=tenuon asks for the record in every kernel choice.
        assert [gpu.kernel_backend("lattice") for _ in range(3)] == ["tenuon"] * 3
    assert calls == [True]
    state, reason, record = gpu._tenuon_record_state()
    assert state == "ok" and reason is None and record["ventorum_version"] != "0.0.1"
    assert gpu.info()["tenuon"]["parity"] == record
    text = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    if folder == "denied":
        assert len(text) == 1 and "machine_profile.json" in text[0] and "PermissionError" in text[0], text
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    else:
        assert text == []
        read = real_read if folder == "replaced" else profile_mod.read_profile
        assert read()["settings"]["gpu"]["tenuon"] == record


def _current_profile(meta, ok=True, record=None):
    """Save a profile with a GPU Tenuon record of this version and a tuned float64 Tenuon choice; return the record."""
    from ventorum.gpu import tenuon_parity

    record = record or {**tenuon_parity.parity_record(_ok_report(meta, ok=ok)), "date": "2026-01-01T00:00:00Z"}
    profile_mod.save_profile({"schema": profile_mod.SCHEMA_VERSION, "fingerprint": "test-fingerprint", "measurements": {},
                              "settings": {"gpu": {"precision": "float64", "tenuon": record,
                                                   "kernels": {"float32": "warp", "float64": "tenuon"}}}})
    profile_mod.reset_profile_cache()
    return record


@pytest.fixture
def profile_env(tenuon_env, monkeypatch):
    """Use the real profile reader with a fake capable Tenuon build; return the capability data of the build."""
    from ventorum.hardware import detector

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    monkeypatch.setattr(profile_mod, "tuned_setting", _REAL_TUNED_SETTING)
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    return meta


def _change_gpu_key(monkeypatch, key):
    """Start a new process whose *key* differs from the one of the saved GPU records; return the new capability data."""
    import ventorum
    from ventorum.gpu import tenuon_parity

    meta = ts.tenuon_metadata()
    if key == "ventorum_version":
        monkeypatch.setattr(ventorum, "__version__", ventorum.__version__ + ".post1")
    elif key == "check_suite":
        monkeypatch.setattr(tenuon_parity, "CHECK_SUITE_VERSION", tenuon_parity.CHECK_SUITE_VERSION + 1)
    elif key == "gpu":
        meta["gpu"] = "Another GPU"
    else:
        meta["capabilities"] = {**meta["capabilities"], "backends": ["cpu", "cuda", "rocm"]}
    monkeypatch.setattr(ts, "_tenuon_meta", meta)
    profile_mod.reset_profile_cache()
    return meta


@pytest.mark.parametrize("place", ["profile", "file"])
@pytest.mark.parametrize("ok", [True, False])
@pytest.mark.parametrize("key", ["ventorum_version", "check_suite", "gpu", "capabilities"])
def test_a_gpu_record_with_another_key_is_stale(profile_env, monkeypatch, tmp_path, key, ok, place):
    """Each key of a GPU record counts: a saved ok record selects nothing and a failed one refuses nothing."""
    from ventorum.gpu import tenuon_parity

    if place == "profile":
        _current_profile(profile_env, ok=ok)
    else:
        tenuon_parity.record_tenuon_parity(_ok_report(profile_env, ok=ok))
        profile_mod.reset_profile_cache()
    assert gpu._tenuon_record_state()[0] == ("ok" if ok else "failed")
    meta = _change_gpu_key(monkeypatch, key)
    state, reason, _ = gpu._tenuon_record_state()
    assert state == ("stale" if place == "profile" else "missing")
    if place == "profile":
        words = {"gpu": "another GPU", "capabilities": "capability set"}.get(key, "Ventorum version or parity check suite")
        assert words in reason
        # The tuned float64 Tenuon choice of the profile does not apply.
        assert gpu.kernel_backend("lattice") == "warp"
    checks = []

    def check(families=None, device=None):
        checks.append(families)
        return _ok_report(meta)

    monkeypatch.setattr(tenuon_parity, "check_tenuon_parity", check)
    gpu.set_kernel_backend("tenuon")
    gpu.set_kernel_backend("tenuon")
    assert checks == [None]
    # A new process with the new key accepts the new record.
    profile_mod.reset_profile_cache()
    state, _, record = gpu._tenuon_record_state()
    assert state == "ok" and record["gpu"] == meta["gpu"] and record["capabilities"] == meta["capabilities"]


@pytest.mark.parametrize("key", ["ventorum_version", "check_suite", "gpu", "capabilities"])
def test_a_stale_profile_record_does_not_hide_the_record_of_the_file(profile_env, monkeypatch, key):
    """With another key, the record of the profile is stale: a matching record of ``tenuon_parity.json`` applies."""
    from ventorum.gpu import tenuon_parity

    old = _current_profile(profile_env, ok=False)
    meta = _change_gpu_key(monkeypatch, key)
    assert gpu._tenuon_record_state()[::2] == ("stale", old)
    # A selection of a process that ignores the profile writes the file.
    monkeypatch.setenv("VENTORUM_DISABLE_AUTOTUNE", "1")
    new = tenuon_parity.record_tenuon_parity(_ok_report(meta))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE")
    profile_mod.reset_profile_cache()
    assert profile_mod.active_profile()["settings"]["gpu"]["tenuon"] == old
    assert gpu._tenuon_record_state() == ("ok", None, new)
    assert gpu.kernel_backend("lattice") == "tenuon"


def test_a_check_with_other_keys_gives_no_failure_text(profile_env, monkeypatch):
    """The refusal gives the errors of a failed check only: a record with other keys stays stale and names the reason."""
    from ventorum.gpu import tenuon_parity

    meta = profile_env
    _current_profile(meta, record={**_valid_record(meta), "gpu": "Another GPU", "parity": "failed",
                                   "errors": ["lattice.normal_free: relative error 1.0e-3 > tolerance 1.0e-12"]})
    monkeypatch.setattr(tenuon_parity, "check_tenuon_parity",
                        lambda **kwargs: _ok_report({**meta, "gpu": "A third GPU"}, ok=False))
    with pytest.raises(ValueError, match="another GPU") as refusal:
        gpu.set_kernel_backend("tenuon")
    assert "check failed" not in str(refusal.value) and "normal_free" not in str(refusal.value)


@pytest.mark.parametrize("writable", [True, False])
@pytest.mark.parametrize("passes", [True, False])
def test_a_new_gpu_check_wins_over_the_record_of_the_profile(profile_env, monkeypatch, tmp_path, deny_file_creation,
                                                             passes, writable):
    """The last check decides: a failed one stops Tenuon and a passed one clears a failed record, also without a write."""
    from ventorum.gpu import tenuon_parity

    meta = profile_env
    old = _current_profile(meta, ok=not passes)
    if not writable:
        deny_file_creation(tmp_path)
    assert gpu._tenuon_record_state()[::2] == ("failed" if passes else "ok", old)
    assert gpu.kernel_backend("lattice") == ("warp" if passes else "tenuon")
    checks = []

    def check(families=None, device=None):
        checks.append(families)
        return _ok_report(meta, ok=passes)

    monkeypatch.setattr(tenuon_parity, "check_tenuon_parity", check)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        report = gpu.check_tenuon_parity()
    assert report["ok"] is passes
    on_disk = profile_mod.read_profile()["settings"]["gpu"]["tenuon"]
    assert (on_disk == old) is not writable
    state, _, record = gpu._tenuon_record_state()
    assert state == ("ok" if passes else "failed") and record != old
    assert gpu.info()["tenuon"]["parity"] == record
    # The tuned choice and a manual selection follow the new record, without one more check.
    assert gpu.kernel_backend("lattice") == ("tenuon" if passes else "warp")
    if passes:
        gpu.set_kernel_backend("tenuon")
        assert gpu.kernel_backend("lattice") == "tenuon"
    else:
        with pytest.raises(ValueError, match="no new check ran") as refusal:
            gpu.set_kernel_backend("tenuon")
        assert "lattice.normal_free" in str(refusal.value)
        assert ("in the machine profile" if writable else "in the memory of this process") in str(refusal.value)
    assert checks == [None]


def _partial_check(monkeypatch, meta, checks, *, ok=True):
    """Replace the GPU check by one that reports the families of the call; a partial check has the result *ok*."""
    from ventorum.gpu import tenuon_parity

    def check(families=None, device=None):
        checks.append(families)
        report = _ok_report(meta, ok=ok or families is None)
        if families is not None:
            report["families"] = {name: report["families"][name] for name in families}
        return report

    monkeypatch.setattr(tenuon_parity, "check_tenuon_parity", check)


@pytest.mark.parametrize("place", ["profile", "file", "memory"])
@pytest.mark.parametrize("ok", [True, False])
def test_a_partial_check_that_passes_keeps_the_complete_record(profile_env, monkeypatch, tmp_path, deny_file_creation,
                                                               place, ok):
    """``check_tenuon_parity(families=...)`` says nothing about the other families: it changes no complete record."""
    from ventorum.gpu import tenuon_parity

    meta = profile_env
    if place == "profile":
        old = _current_profile(meta, ok=ok)
    else:
        if place == "memory":
            deny_file_creation(tmp_path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            old = tenuon_parity.record_tenuon_parity(_ok_report(meta, ok=ok))
        if place == "file":
            profile_mod.reset_profile_cache()
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    checks = []
    _partial_check(monkeypatch, meta, checks)
    report = gpu.check_tenuon_parity(families=("dense", "vjp"))
    assert report["ok"] is True and set(report["families"]) == {"dense", "vjp"}
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert gpu._tenuon_record_state()[::2] == ("ok" if ok else "failed", old)
    if ok:
        gpu.set_kernel_backend("tenuon")
    else:
        with pytest.raises(ValueError, match="no new check ran"):
            gpu.set_kernel_backend("tenuon")
    assert checks == [("dense", "vjp")]


def test_a_partial_check_that_passes_is_no_record(profile_env, monkeypatch, tmp_path):
    """Without a complete record, a partial check that passes leaves none: the first selection runs every family."""
    checks = []
    _partial_check(monkeypatch, profile_env, checks)
    gpu.check_tenuon_parity(families=("lattice",))
    assert gpu._tenuon_record_state()[0] == "missing" and list(tmp_path.iterdir()) == []
    gpu.set_kernel_backend("tenuon")
    assert checks == [("lattice",), None] and gpu._tenuon_record_state()[0] == "ok"


@pytest.mark.parametrize("saved", [True, False])
def test_a_partial_check_that_fails_stops_tenuon(profile_env, monkeypatch, saved):
    """A failed family of a partial check is a failed check: it is recorded, also over a complete passed record."""
    if saved:
        _current_profile(profile_env, ok=True)
    checks = []
    _partial_check(monkeypatch, profile_env, checks, ok=False)
    report = gpu.check_tenuon_parity(families=("lattice",))
    assert report["ok"] is False
    assert gpu._tenuon_record_state()[0] == "failed"
    assert gpu.kernel_backend("lattice") == "warp"
    with pytest.raises(ValueError, match="no new check ran.*lattice.normal_free"):
        gpu.set_kernel_backend("tenuon")
    assert checks == [("lattice",)]


def test_a_write_of_another_record_keeps_the_newer_gpu_record(profile_env, monkeypatch):
    """A failed GPU record that could not be saved stays when the CPU record or a profile is written after it."""
    from ventorum.gpu import tenuon_parity
    from ventorum.utils import tenuon_parity as cpu_parity

    meta = profile_env
    old = _current_profile(meta, ok=True)
    real_replace, refused = os.replace, []

    def replace_later(src, dst):
        # Another process holds the file during the first write only.
        if not refused:
            refused.append(dst)
            raise PermissionError("the file is in use")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace_later)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tenuon_parity.record_tenuon_parity(_ok_report(meta, ok=False))
    assert refused and gpu._tenuon_record_state()[0] == "failed"
    cpu_record = {"parity_ok": True, "capability_key": "k", "version": "0.7.0", "checks": [], "failed": {}}
    assert cpu_parity._save_active_profile(cpu_record) is True
    saved = profile_mod.read_profile()["settings"]
    assert saved["tenuon"]["parity_ok"] is True and saved["gpu"]["tenuon"] == old
    assert gpu._tenuon_record_state()[0] == "failed"
    assert gpu.kernel_backend("lattice") == "warp"
    # A new process reads the profile.
    profile_mod.reset_profile_cache()
    assert gpu._tenuon_record_state()[0] == "ok"


def test_gpu_selections_of_two_processes_at_the_same_time_are_accepted(tmp_path):
    """Two processes replace the stale record of one profile at the same moment: both select Tenuon.

    On Windows the rename of the second process fails while the first one
    replaces the file (``PermissionError``). The process then keeps its
    record in memory, and its selection must not be refused.
    """
    root = Path(__import__("ventorum").__file__).resolve().parents[1]
    meta = {"version": "0.7.0", "gpu": "Test GPU", "capabilities": {"version": "0.7.0", "backends": ["cpu", "cuda"]}}
    code = f"""
import json, os, sys, time, warnings
from pathlib import Path
import ventorum
from ventorum import gpu
from ventorum.gpu import tenuon_parity, tenuon_support
from ventorum.hardware import detector, profile

warnings.simplefilter("ignore")
root, me, other, rounds, meta = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), {meta!r}
detector.get_machine_fingerprint = lambda: "test-fingerprint"
gpu.tenuon_available = lambda: (True, None)
tenuon_support.tenuon_metadata = lambda: dict(meta)
tenuon_support.tenuon_capabilities = lambda: dict(meta["capabilities"])
families = {{name: {{"ok": True}} for name in tenuon_parity.FAMILIES}}
report = {{"ok": True, **meta, "tolerances": {{}}, "worst": {{}}, "families": families, "errors": [], "seconds": 0.0}}


def meet(name):
    (root / f"{{name}}.{{me}}").touch()
    limit = time.monotonic() + 60.0
    while not (root / f"{{name}}.{{other}}").exists():
        assert time.monotonic() < limit, "the other process did not come"


refused = []
for k in range(rounds):
    os.environ["VENTORUM_CONFIG_DIR"] = str(root / f"r{{k}}")
    profile.reset_profile_cache()
    assert gpu._tenuon_record_state()[0] == "stale"

    def check(families=None, device=None, record=True, k=k):
        meet(f"write{{k}}")
        return tenuon_parity.record_tenuon_parity(report)

    gpu.check_tenuon_parity = check
    try:
        gpu.set_kernel_backend("tenuon")
    except ValueError as exc:
        refused.append(f"round {{k}}: {{exc}}")
    gpu.set_kernel_backend("auto")
    meet(f"end{{k}}")
print("REFUSED", refused) if refused else print("ALL ACCEPTED")
"""
    rounds = 12
    stale = {"schema": profile_mod.SCHEMA_VERSION, "fingerprint": "test-fingerprint", "measurements": {},
             "settings": {"gpu": {"tenuon": {**_valid_record(meta), "ventorum_version": "0.0.1"}}}}
    for k in range(rounds):
        (tmp_path / f"r{k}").mkdir()
        (tmp_path / f"r{k}" / "machine_profile.json").write_text(json.dumps(stale), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(root) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    env.pop("VENTORUM_DISABLE_AUTOTUNE", None)
    env.pop("VENTORUM_GPU_KERNELS", None)
    procs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path), me, other, str(rounds)], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for me, other in (("a", "b"), ("b", "a"))]
    try:
        results = [proc.communicate(timeout=180) for proc in procs]
    finally:
        for proc in procs:
            proc.kill()
    for proc, (out, err) in zip(procs, results):
        assert proc.returncode == 0, err[-3000:]
        assert out.strip() == "ALL ACCEPTED", out[-3000:]
    versions = []
    for k in range(rounds):
        # The file is always complete, and no temporary file stays. (Another
        # program that reads the file, for example a virus scanner, can make
        # both renames of a round fail: that round keeps the old file.)
        assert [p.name for p in (tmp_path / f"r{k}").iterdir()] == ["machine_profile.json"]
        saved = json.loads((tmp_path / f"r{k}" / "machine_profile.json").read_text(encoding="utf-8"))
        versions.append(saved["settings"]["gpu"]["tenuon"]["ventorum_version"])
    assert any(version != "0.0.1" for version in versions)


@pytest.mark.parametrize("case", ["absent", "failed", "no_memory"])
def test_info_reports_a_tenuon_selection_that_cannot_run(tenuon_env, monkeypatch, case):
    """gpu.info() and the agent machine tool give the reason of the refusal and do not raise."""
    from ventorum.agent import call_tool

    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    if case == "absent":
        monkeypatch.setattr(gpu, "tenuon_available",
                            lambda: (False, "Tenuon is not installed (optional package 'tenuon')."))
        expected = "Tenuon is not installed"
    elif case == "failed":
        _fake_check(tenuon_env, monkeypatch, ok=False)
        expected = "relative error 4.200e-05"
    else:
        _capable(tenuon_env, monkeypatch)

        def check(families=None, device=None, record=True):
            raise RuntimeError("Not enough free GPU memory for the Tenuon parity check: 0.10 GiB free.")

        monkeypatch.setattr(gpu, "check_tenuon_parity", check)
        expected = "Not enough free GPU memory"
    monkeypatch.setattr(gpu, "_kernels", "tenuon")
    info = gpu.info()
    assert info["available"] is True
    assert info["kernels"] == {family: None for family in gpu.KERNEL_FAMILIES}
    assert expected in info["kernels_reason"]
    out = call_tool("ventorum_machine_capabilities", {})
    assert out["status"] == "success"
    assert expected in out["gpu_pipeline"]["kernels_reason"]
    assert expected in out["executive_summary"]
    # A GPU solve still refuses the selection, and a usable selection has no such key.
    with pytest.raises((ValueError, RuntimeError), match=expected):
        gpu.kernel_backend("lattice")
    monkeypatch.setattr(gpu, "_kernels", "auto")
    info = gpu.info()
    assert info["kernels"]["lattice"] == "warp" and "kernels_reason" not in info


def test_first_parity_check_runs_once_for_parallel_threads(tenuon_env, monkeypatch):
    """Threads that use a Tenuon start value at the same time wait for one parity check and share its record."""
    import threading
    import time

    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    monkeypatch.setattr(gpu, "_kernels", "tenuon")
    calls = []

    def check(families=None, device=None, record=True):
        calls.append(record)
        time.sleep(0.2)
        tenuon_env.setdefault("gpu", {})["tenuon"] = _valid_record(meta)

    monkeypatch.setattr(gpu, "check_tenuon_parity", check)
    start = threading.Barrier(4)
    results = []

    def use():
        start.wait(timeout=30.0)
        results.append(gpu.kernel_backend("lattice"))

    threads = [threading.Thread(target=use) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60.0)
    assert results == ["tenuon"] * 4
    assert calls == [True]


def test_overlapping_parity_checks_keep_the_cpu_kernel_backend(tenuon_env, monkeypatch):
    """Two GPU checks in parallel threads: each one uses numpy for its references, and the CPU setting never changes."""
    import threading
    import time

    import torch

    from ventorum.gpu import tenuon_parity

    _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(vortex, "_kernel_backend", "auto")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (4 * 1024 ** 3, 8 * 1024 ** 3))
    inside = []

    def family(*args):
        # The references of the check are numpy; a solve of another thread finds the setting of the process.
        inside.append((vortex.get_kernel_backend(), vortex._kernel_backend))
        time.sleep(0.03)
        return {"ok": True, "worst": {}, "cases": {}}, []

    for name in tenuon_parity.FAMILIES:
        monkeypatch.setattr(tenuon_parity, f"_check_{name}", family)
    reports = []

    def run(delay):
        time.sleep(delay)
        reports.append(tenuon_parity.check_tenuon_parity())

    # The second check starts while the first one runs, and it ends later.
    threads = [threading.Thread(target=run, args=(delay,)) for delay in (0.0, 0.1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60.0)
    assert [report["ok"] for report in reports] == [True, True]
    assert set(inside) == {("numpy", "auto")}
    assert vortex._kernel_backend == "auto"


@pytest.fixture
def two_gpus(profile_env, monkeypatch):
    """Pretend that the machine has two GPUs and that the second one is the current CUDA device.

    The list ``used`` gets the device of each family of a parity check and of its memory question.
    """
    import torch

    from ventorum.gpu import tenuon_parity

    names = {"cuda:0": "First GPU", "cuda:1": "Second GPU"}
    used = []

    def memory(device=None):
        used.append(str(device))
        return 4 * 1024 ** 3, 8 * 1024 ** 3

    def family(*args):
        used.append(str(args[-1]))
        return {"ok": True, "worst": {}, "cases": {}}, []

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", memory)
    monkeypatch.setattr(torch.cuda, "get_device_name",
                        lambda device=None: names[f"cuda:{device}" if isinstance(device, int) else str(device or "cuda:1")])
    for name in tenuon_parity.FAMILIES:
        monkeypatch.setattr(tenuon_parity, f"_check_{name}", family)
    monkeypatch.setattr(ts, "_tenuon_status", None)
    monkeypatch.setattr(ts, "_tenuon_meta", {})
    return used


def test_the_parity_check_runs_on_the_gpu_of_the_lattice(two_gpus, monkeypatch):
    """With another current CUDA device, the check, the key of the record and the lattice kernels use one device."""
    from ventorum.gpu import engine

    assert engine.DEVICE == "cuda:0" and ts.tenuon_metadata()["gpu"] == "First GPU"
    gpu.set_kernel_backend("tenuon")
    assert two_gpus and set(two_gpus) == {"cuda:0"}
    record = gpu._tenuon_record()
    assert record["parity"] == "ok" and record["gpu"] == "First GPU"
    # The device of the lattice pipelines is the source: another one needs its own check.
    two_gpus.clear()
    monkeypatch.setattr(engine, "DEVICE", "cuda:1")
    monkeypatch.setattr(ts, "_tenuon_status", None)
    assert ts.tenuon_metadata()["gpu"] == "Second GPU"
    assert gpu._tenuon_record_state()[0] in ("missing", "stale")
    gpu.set_kernel_backend("tenuon")
    assert set(two_gpus) == {"cuda:1"} and gpu._tenuon_record()["gpu"] == "Second GPU"


@pytest.mark.parametrize("device", ["cuda:1", "cuda", "device"])
@pytest.mark.parametrize("saved", [True, False])
def test_a_parity_check_on_another_gpu_is_no_record_of_the_lattice(two_gpus, monkeypatch, device, saved):
    """The report of a check on the second GPU names that GPU; the record of the lattice GPU stays as it is."""
    import torch

    if saved:
        gpu.check_tenuon_parity()
    old = gpu._tenuon_record_state()
    two_gpus.clear()
    # "cuda" is the current device, here the second GPU.
    report = gpu.check_tenuon_parity(device=torch.device("cuda", 1) if device == "device" else device)
    assert set(two_gpus) == {"cuda:1"}
    assert report["ok"] is True and (report["device"], report["gpu"]) == ("cuda:1", "Second GPU")
    assert gpu._tenuon_record_state() == old and old[0] == ("ok" if saved else "missing")
    # The device of the lattice by its name is recorded.
    report = gpu.check_tenuon_parity(device="cuda:0")
    assert (report["device"], report["gpu"]) == ("cuda:0", "First GPU")
    assert gpu._tenuon_record_state()[0] == "ok"


@pytest.mark.parametrize("module,note,reset,consume", [
    ("ventorum.gpu.bodies", "_note_tenuon_line_run", "reset_tenuon_line_run", "consume_tenuon_line_run"),
    ("ventorum.bodies.aerodynamics", "_note_tenuon_run", "reset_tenuon_run", "consume_tenuon_run"),
])
def test_body_tenuon_marks_of_parallel_solves_do_not_mix(module, note, reset, consume):
    """A Tenuon body kernel run marks the solve of its own thread only, and a reset clears only that mark."""
    import threading

    mod = importlib.import_module(module)
    note, reset, consume = getattr(mod, note), getattr(mod, reset), getattr(mod, consume)

    def in_thread(fn):
        out = []
        thread = threading.Thread(target=lambda: out.append(fn()))
        thread.start()
        thread.join(timeout=30.0)
        return out[0]

    reset()
    in_thread(note)
    assert consume() is False
    note()
    in_thread(reset)
    assert in_thread(consume) is False
    assert consume() is True
    assert consume() is False


#: Content of each GPU parity check suite by its version number: tolerances and the case names of each family.
#: A change of a family, a case or a tolerance needs a new version number here and in ventorum.gpu.tenuon_parity:
#: the records of the older suite are then stale.
_GPU_SUITES = {
    2: {
        "tolerances": {"float64": 1.0e-12, "float32": 2.0e-5, "float32_output": 2.0e-7},
        "cases": {
            "lattice": ("normal_free", "tensor_free", "eval_free", "tensor_projected_free", "normal_ground",
                        "tensor_ground", "eval_ground", "tensor_projected_ground", "kinked_6vertex"),
            "trefftz": ("wash_free", "wash_ground"),
            "vjp": ("g_targets", "g_target_vec", "g_target_rc2", "g_seg_a", "g_seg_b", "g_end_a", "g_end_b",
                    "g_ray_dir", "g_src_rc2", "g_weight", "gq", "gqn", "g_tg_rc2", "gp", "ggamma", "g_rc2", "gd",
                    "masked_forward_matrix", "masked_forward_vector"),
            "panel3d": ("B", "C", "source_rhs", "pair_C", "pair_R", "double_sets", "B_float32_output",
                        "C_float32_output", "pair_C_float32_output", "double_sets_float32_output"),
            "panel2d": ("stream1_float64", "stream2_float64", "velocity1_float64", "velocity2_float64",
                        "stream1_float32", "stream2_float32", "velocity1_float32", "velocity2_float32"),
            "bodies": ("line_velocity_float64", "line_velocity_float32"),
            "dense": ("float64", "float64_backward", "float32", "mixed_float64_precision"),
        },
    },
}
#: The same for the CPU parity check suite (ventorum.utils.tenuon_parity): the tolerance of each check.
_CPU_SUITES = {
    1: dict.fromkeys(("bodies.line_velocity", "panel2d.kernels", "panel3d.kernels", "ring.kernels", "vjp.kernels",
                      "vortex.induced", "vortex.influence", "vortex.tensor", "vortex.trefftz",
                      "wake.polyline_diff"), 64 * 64 * 2.0 ** -52),
}


def test_parity_check_suites_are_pinned_to_their_version_numbers():
    """A changed parity check keeps no old record: its content belongs to one version number of the suite."""
    from ventorum.gpu import tenuon_parity as gpu_parity
    from ventorum.utils import tenuon_parity as cpu_parity

    suite = {"tolerances": gpu_parity.TOLERANCES, "cases": gpu_parity.CASES}
    assert tuple(gpu_parity.CASES) == gpu_parity.FAMILIES
    assert gpu_parity.CHECK_SUITE_VERSION == max(_GPU_SUITES)
    assert suite == _GPU_SUITES[gpu_parity.CHECK_SUITE_VERSION], (
        "The GPU parity check changed: raise CHECK_SUITE_VERSION and add the new content under the new number.")
    assert cpu_parity.CHECK_SUITE_VERSION == max(_CPU_SUITES)
    assert {name: cpu_parity._TOL[name] for name in cpu_parity.check_names()} == _CPU_SUITES[
        cpu_parity.CHECK_SUITE_VERSION], "The CPU parity check changed: raise its CHECK_SUITE_VERSION as well."


def test_gpu_records_of_the_first_check_suite_are_stale(tenuon_env, monkeypatch):
    """The suite of version 1 had fewer cases and the float64 tolerance 1e-11: its ok record is not accepted."""
    meta = _capable(tenuon_env, monkeypatch)
    tenuon_env["gpu"] = {"tenuon": {**_valid_record(meta), "check_suite": 1}}
    state, reason, _ = gpu._tenuon_record_state()
    assert state == "stale" and "check suite" in reason


def test_a_parity_case_that_does_not_run_fails_the_check():
    """An operator that returns fewer outputs cannot hide a case: a missing case is an error of its family."""
    from ventorum.gpu import tenuon_parity

    good = {"max_abs": 0.0, "rel": 0.0, "tolerance": 1.0e-12, "pass": True}
    report, errors = tenuon_parity._finish_family("trefftz", {"wash_free": good, "wash_ground": good})
    assert report["ok"] is True and errors == []
    report, errors = tenuon_parity._finish_family("trefftz", {"wash_free": good})
    assert report["ok"] is False
    assert len(errors) == 1 and "wash_ground" in errors[0] and "did not run" in errors[0]


def test_step_backend_routes_the_tenuon_lattice_steps(tenuon_env, monkeypatch):
    """Only the float64 lattice steps without leg chains use Tenuon; the others use the fallback backend."""
    from ventorum.gpu import engine

    monkeypatch.setattr(gpu, "kernel_backend", lambda family="lattice": "tenuon")
    monkeypatch.setattr(gpu, "warp_available", lambda: False)
    assert engine.step_backend("influence", "float64") == "tenuon"
    assert engine.step_backend("tensor", "float64") == "tenuon"
    assert engine.step_backend("induced", "float64") == "tenuon"
    assert engine.step_backend("trefftz", "float64") == "tenuon"
    assert engine.step_backend("influence", "float32") == "torch"
    assert engine.step_backend("loads", "float64") == "torch"
    assert engine.step_backend("influence", "float64", chains=True) == "torch"
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    assert engine.step_backend("influence", "float32") == "warp"
    assert engine.step_backend("loads", "float64") == "warp"
    monkeypatch.setattr(gpu, "kernel_backend", lambda family="lattice": "warp")
    assert engine.step_backend("influence", "float64") == "warp"


def test_info_tenuon_reports_parity_record(tenuon_env, monkeypatch):
    """gpu.info() reports the Tenuon availability, version, compiled flags and parity record."""
    meta = _capable(tenuon_env, monkeypatch)
    record = _valid_record(meta)
    tenuon_env["gpu"] = {"tenuon": record}
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    monkeypatch.setattr(gpu, "_check_warp", lambda: (True, None))
    info = gpu.info()
    t = info["tenuon"]
    assert t["available"] is True and t["reason"] is None and t["version"] == "0.7.0"
    assert t["cuda_compiled"] is True and t["cusolver_compiled"] is True
    assert t["parity"] == record
    assert info["kernels"]["lattice"] == "warp"  # auto with no tuned kernel choice keeps Warp
