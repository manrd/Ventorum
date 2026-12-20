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
