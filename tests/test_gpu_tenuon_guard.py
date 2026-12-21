# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Regression tests of the Tenuon GPU capability check and kernel-backend name.

Tenuon is optional and inert: without Tenuon, or with Tenuon not selected,
``import ventorum`` does not import it, the backend list and the kernel
choices stay unchanged, and a manual ``"tenuon"`` selection is refused with
the reason when the capability check fails or the parity record is absent.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import inspect
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from ventorum import gpu
from ventorum.gpu import tenuon_support as ts
from ventorum.hardware import profile as profile_mod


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


@pytest.fixture
def tenuon_env(monkeypatch):
    """Reset the GPU and Tenuon probes and make the profile settings controllable."""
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
    return settings


def _valid_record(meta):
    return {"parity": "ok", "version": meta["version"], "gpu": meta["gpu"],
            "capabilities": meta["capabilities"], "tolerances": {}, "worst": {}}


def test_import_ventorum_does_not_import_tenuon():
    """Importing Ventorum and its GPU module does not load the optional Tenuon package."""
    root = Path(__import__("ventorum").__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    code = ("import sys, ventorum, ventorum.gpu\n"
            "assert 'tenuon' not in sys.modules, sorted(m for m in sys.modules if 'tenuon' in m)\n"
            "print(ventorum.__file__)\n")
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-3000:]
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


def test_missing_operator_keyword_is_unavailable(tenuon_env, monkeypatch):
    """A build without a required keyword argument is refused, and the reason names it."""
    _fake_tenuon(monkeypatch, drop_kw=("biot_savart_open_polyline_matrix", "col_index"))
    ok, reason = gpu.tenuon_available()
    assert ok is False and "biot_savart_open_polyline_matrix(col_index)" in reason


def test_import_failure_is_unavailable_without_paths(tenuon_env, monkeypatch):
    """An import failure (for example a missing CUDA library) is unavailable, without the message paths."""
    monkeypatch.delitem(sys.modules, "tenuon", raising=False)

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
    """A tuned Tenuon choice is used only with an ok record of the same capability set and GPU."""
    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    tenuon_env["gpu"] = {"kernels": "tenuon"}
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
    # The valid record of this capability set and GPU selects Tenuon for its families.
    tenuon_env["gpu"]["tenuon"] = _valid_record(meta)
    assert gpu.kernel_backend("lattice") == "tenuon"
    assert gpu.kernel_backend("vjp") == "tenuon"
    assert gpu.kernel_backend("panel3d") == "tenuon"
    # Tenuon has no ring kernels: the ring family uses Warp when it can run.
    assert gpu.kernel_backend("ring") == "warp"


def test_ring_family_falls_back_to_torch_without_warp(tenuon_env, monkeypatch):
    """With Tenuon selected and no Warp, the ring family uses the PyTorch kernels."""
    meta = _capable(tenuon_env, monkeypatch)
    monkeypatch.setattr(gpu, "warp_available", lambda: False)
    monkeypatch.setattr(gpu, "_check_warp", lambda: (False, "NVIDIA Warp cannot run (test)."))
    tenuon_env["gpu"] = {"kernels": "tenuon", "tenuon": _valid_record(meta)}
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
