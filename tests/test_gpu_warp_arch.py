# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity and regression tests of the Warp build check (:func:`ventorum.gpu._check_warp`).

NVIDIA Warp can initialise and report a CUDA device on a GPU that its build
cannot run on: a CUDA 13 build needs sm_75 or higher, so it fails at the first
kernel launch on a Pascal (sm_6x) or Volta (sm_70) card. These tests patch the
Warp build (a small fake module) and the device architecture, so they run
without an old GPU. The parity test pins the choice on an architecture that
the build supports: it passes before and after the check.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types

import pytest

from ventorum import gpu
from ventorum.hardware import profile as profile_mod


def _fake_warp(monkeypatch, *, arch=75, archs=(50, 75, 80), toolkit=(12, 9), version="1.17.0",
               launch_error=None, calls=None):
    """Put a small fake warp module in sys.modules and return it.

    *arch* is the architecture that the CUDA device reports (75 for sm_75),
    *archs* the compilation targets of the build, *toolkit* its CUDA toolkit
    version. *launch_error* is raised by ``wp.launch``. *calls* counts the
    calls of the module (a dict of lists).
    """
    calls = {} if calls is None else calls
    module = types.ModuleType("warp")
    module.__spec__ = importlib.machinery.ModuleSpec("warp", None)
    module.__version__ = version
    module.config = types.SimpleNamespace(log_level=0)
    module.LOG_WARNING = 40
    module.init = lambda: calls.setdefault("init", []).append(1)
    module.is_cuda_available = lambda: True
    module.get_cuda_supported_archs = lambda: calls.setdefault("archs", []).append(1) or list(archs)
    module.get_cuda_toolkit_version = lambda: toolkit
    module.get_cuda_device = lambda: types.SimpleNamespace(arch=arch)

    def kernel(fn):
        return fn

    module.kernel = kernel
    module.tid = lambda: 0
    module.int32 = "int32"
    module.array = lambda dtype: dtype
    module.zeros = lambda *args, **kwargs: object()

    def launch(*args, **kwargs):
        calls.setdefault("launch", []).append(1)
        if launch_error is not None:
            raise launch_error

    module.launch = launch
    module.synchronize_device = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "warp", module)
    return module


@pytest.fixture
def auto_selection(monkeypatch):
    """Forget the cached answers and select the automatic device and backend."""
    monkeypatch.setattr(gpu, "_warp_status", None)
    monkeypatch.setattr(gpu, "_status", (True, None))
    monkeypatch.setattr(gpu, "_device", "auto")
    monkeypatch.setattr(gpu, "_kernels", "auto")
    monkeypatch.setattr(gpu, "_warned", set())
    monkeypatch.setattr(profile_mod, "tuned_setting", lambda *keys, default=None: default)


def test_supported_architecture_keeps_warp(auto_selection, monkeypatch):
    """Parity: the build runs on an architecture in its list, so Warp stays chosen."""
    _fake_warp(monkeypatch, arch=75, archs=(50, 75, 80))
    assert gpu._check_warp() == (True, None)
    assert gpu.warp_available() is True
    assert gpu.kernel_backend("lattice") == "warp"
    assert gpu.kernel_backend("ring") == "warp"


def test_old_gpu_with_a_cuda13_build_uses_the_torch_kernels(auto_selection, monkeypatch):
    """sm_61 with a CUDA 13 build: Warp is unavailable with a clear reason, and PyTorch runs."""
    calls: dict = {}
    _fake_warp(monkeypatch, arch=61, archs=(75, 80, 86, 89, 100, 120), toolkit=(13, 0), calls=calls)
    ok, reason = gpu._check_warp()
    assert ok is False
    # The reason names the device, the Warp build and what to install.
    assert "compute capability 6.1" in reason and "sm_61" in reason
    assert "sm_75" in reason and "NVIDIA Warp 1.17.0" in reason and "CUDA 13.0" in reason
    assert "CUDA 12 build of Warp" in reason and "NVIDIA release page" in reason
    assert gpu.warp_available() is False
    # The automatic choice uses the PyTorch kernels of every family.
    assert gpu.kernel_backend("lattice") == "torch"
    assert gpu.kernel_backend("panel3d") == "torch"
    with pytest.raises(ValueError, match="sm_61"):
        gpu.set_kernel_backend("warp")
    # No kernel launch was needed: the architecture list decided.
    assert "launch" not in calls


def test_sm75_with_a_cuda13_build_keeps_warp(auto_selection, monkeypatch):
    """The device at the lowest architecture of a CUDA 13 build keeps Warp."""
    calls: dict = {}
    _fake_warp(monkeypatch, arch=75, archs=(75, 80, 100, 120), toolkit=(13, 0), calls=calls)
    assert gpu._check_warp() == (True, None)
    assert gpu.kernel_backend("lattice") == "warp"
    assert "launch" not in calls


def test_a_failing_tiny_launch_gives_the_reason(auto_selection, monkeypatch):
    """Without an architecture list, one tiny launch decides; a failure gives the reason and the message."""
    calls: dict = {}
    _fake_warp(monkeypatch, arch=61, archs=(), toolkit=(12, 9), calls=calls,
               launch_error=RuntimeError("CUDA 13.x requires sm_75 or higher"))
    ok, reason = gpu._check_warp()
    assert ok is False
    assert "first kernel launch failed (RuntimeError: CUDA 13.x requires sm_75 or higher)" in reason
    assert "compute capability 6.1" in reason and "NVIDIA Warp 1.17.0" in reason
    assert "CUDA 12 build of Warp" in reason
    assert gpu.warp_available() is False
    # The answer is cached: one initialisation and one launch per process.
    assert gpu._check_warp() == (False, reason)
    assert len(calls["init"]) == 1 and len(calls["launch"]) == 1


def test_a_launch_failure_message_omits_paths(auto_selection, monkeypatch):
    """The launch failure reason names the error line but not the absolute paths of the message."""
    _fake_warp(monkeypatch, arch=61, archs=(), toolkit=(12, 9),
               launch_error=RuntimeError("Cannot open C:\\private\\cache\\k.bin or /home/private/lib/k.so\nmore"))
    ok, reason = gpu._check_warp()
    assert ok is False
    assert "Cannot open" in reason and "private" not in reason
    assert "first kernel launch failed (RuntimeError" in reason


def test_the_launch_success_path_has_no_reason(auto_selection, monkeypatch):
    """A successful tiny launch with no architecture list makes Warp available with no reason."""
    calls: dict = {}
    _fake_warp(monkeypatch, arch=75, archs=(), toolkit=(12, 9), calls=calls)
    assert gpu._check_warp() == (True, None)
    assert gpu.warp_available() is True
    assert "launch" in calls and len(calls["launch"]) == 1


def test_the_advice_names_the_lowest_architecture_of_the_build(auto_selection, monkeypatch):
    """The advice uses the lowest architecture of the build, not a fixed sm_75."""
    _fake_warp(monkeypatch, arch=61, archs=(80, 86, 89), toolkit=(13, 0))
    ok, reason = gpu._check_warp()
    assert ok is False
    assert "below sm_80" in reason and "below sm_75" not in reason


def test_dispatch_reason_names_the_warp_fallback(monkeypatch):
    """The GPU dispatch reason names the Warp reason when Warp cannot run and PyTorch runs the kernels."""
    from ventorum.gpu import pipeline

    assert pipeline._dispatch_reason.__name__ == "_dispatch_reason"
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    assert pipeline._dispatch_reason("device setting is gpu") == "device setting is gpu"
    monkeypatch.setattr(gpu, "warp_available", lambda: False)
    monkeypatch.setattr(gpu, "_check_warp", lambda: (False, "NVIDIA Warp cannot run on this GPU (test)."))
    reason = pipeline._dispatch_reason("device setting is gpu")
    assert reason == "device setting is gpu; NVIDIA Warp cannot run on this GPU (test)."


def test_the_toolkit_rule_decides_without_an_architecture_list(auto_selection, monkeypatch):
    """A CUDA 13 build without the architecture list still refuses sm_61 (no launch)."""
    calls: dict = {}
    fake = _fake_warp(monkeypatch, arch=61, archs=(), toolkit=(13, 0), calls=calls)
    del fake.get_cuda_supported_archs
    ok, reason = gpu._check_warp()
    assert ok is False and "sm_75" in reason and "sm_61" in reason
    assert "launch" not in calls


def test_info_gives_the_warp_reason(auto_selection, monkeypatch):
    """gpu.info() reports the Warp answer and its reason next to the kernel choice."""
    import torch

    _fake_warp(monkeypatch, arch=61, archs=(75, 80), toolkit=(13, 0))
    monkeypatch.setattr(gpu, "_check", lambda: (True, None))
    props = types.SimpleNamespace(name="Test GPU", total_memory=8 * 1024 ** 3, major=6, minor=1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    info = gpu.info()
    assert info["warp"]["available"] is False
    assert "sm_61" in info["warp"]["reason"]
    assert info["kernels"]["lattice"] == "torch"


@pytest.mark.gpu
def test_real_warp_agrees_with_the_architecture_list():
    """The real Warp of this machine runs on its GPU (sm_75), so its kernels stay chosen."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    if importlib.util.find_spec("warp") is None:
        pytest.skip("NVIDIA Warp is not installed")
    import torch
    import warp as wp

    wp.init()
    archs = wp.get_cuda_supported_archs()
    major, minor = torch.cuda.get_device_capability()
    if not archs:
        pytest.skip("the Warp build reports no architecture list")
    assert gpu.warp_available() is (major * 10 + minor >= archs[0])
    if major * 10 + minor >= archs[0]:
        assert gpu.kernel_backend("lattice") == "warp"


@pytest.mark.gpu
def test_the_fallback_launch_runs_on_the_real_warp():
    """The tiny launch of the fallback check succeeds on a GPU that the build supports."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    if importlib.util.find_spec("warp") is None:
        pytest.skip("NVIDIA Warp is not installed")
    import warp as wp

    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("NVIDIA Warp finds no CUDA device")
    can_run, _ = gpu._warp_arch_check(wp)
    if can_run is False:
        pytest.skip("the Warp build cannot run on this GPU")
    assert gpu._warp_launch_check(wp) is None

