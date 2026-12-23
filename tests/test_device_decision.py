# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The device decision asks the GPU only when it can use it.

With the ``"auto"`` device and a tuned cost model, the cost model decides
first. When it keeps the solve on the CPU, PyTorch and Warp are not imported:
their import is the largest part of a first solve. The device and the reason
string of each decision stay the same.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from ventorum import gpu

ROOT = Path(gpu.__file__).resolve().parents[2]

# A cost model where the CPU wins at 100 panels and one case, and the GPU
# wins at 1000 panels and one case.
MODEL = {
    "n": [100, 1000],
    "cpu": {"k": [1, 33], "t": [[1e-3, 33e-3], [1e-1, 3.3]]},
    "gpu": {"k": [1, 33], "t": [[1e-2, 1.1e-2], [1e-2, 1.1e-2]]},
}


@pytest.fixture
def auto_device(monkeypatch):
    """Select the auto device for one test."""
    monkeypatch.setattr(gpu, "_device", "auto")


def _reason(device: str, n_panels: int, n_cases: int) -> tuple[float, float, str]:
    """Return the two estimated times [s] and the reason string of the model."""
    t_gpu = gpu.estimate_time(MODEL, "gpu", n_panels, n_cases)
    t_cpu = gpu.estimate_time(MODEL, "cpu", n_panels, n_cases)
    op = "<" if t_gpu < t_cpu else ">="
    note = "; GPU availability not checked" if op == ">=" else ""
    return t_gpu, t_cpu, f"auto: GPU cost model {t_gpu * 1e3:.1f} ms {op} CPU {t_cpu * 1e3:.1f} ms{note}"


def test_cpu_decision_does_not_ask_the_gpu(auto_device, monkeypatch):
    """A CPU decision of the cost model gives its reason without available() or has_kernels()."""
    def refused(*args, **kwargs):
        raise AssertionError("the device decision asked for the GPU when the cost model chose the CPU")

    monkeypatch.setattr(gpu, "cost_model", lambda family, **kwargs: MODEL)
    monkeypatch.setattr(gpu, "available", refused)
    monkeypatch.setattr(gpu, "has_kernels", refused)
    t_gpu, t_cpu, reason = _reason("cpu", 100, 1)
    assert t_gpu >= t_cpu
    assert gpu.use_gpu(0.0, "vlm", 1, 100, return_reason=True) == (False, reason)
    assert gpu.use_gpu(0.0, "vlm", 1, 100) is False


def test_gpu_decision_keeps_its_reason(auto_device, monkeypatch):
    """A GPU decision of the cost model gives the same reason as before."""
    monkeypatch.setattr(gpu, "cost_model", lambda family, **kwargs: MODEL)
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "has_kernels", lambda family: True)
    monkeypatch.setattr(gpu, "_check_model_gpu", lambda name: None)
    t_gpu, t_cpu, reason = _reason("gpu", 1000, 1)
    assert t_gpu < t_cpu
    assert gpu.use_gpu(0.0, "vlm", 1, 1000, return_reason=True) == (True, reason)
    assert gpu.use_gpu(0.0, "vlm", 1, 1000) is True


def test_gpu_decision_without_a_gpu_keeps_the_unavailable_reason(auto_device, monkeypatch):
    """A GPU decision of the cost model on a machine without a GPU names the missing GPU."""
    monkeypatch.setattr(gpu, "cost_model", lambda family, **kwargs: MODEL)
    monkeypatch.setattr(gpu, "available", lambda: False)
    monkeypatch.setattr(gpu, "unavailable_reason", lambda: "no CUDA device")
    assert gpu.use_gpu(0.0, "vlm", 1, 1000, return_reason=True) == (
        False, "GPU is not available: no CUDA device")
    assert gpu.use_gpu(0.0, "vlm", 1, 1000) is False


def test_cpu_decision_keeps_the_device_setting_reason(monkeypatch):
    """The explicit CPU device still gives its reason before any model."""
    monkeypatch.setattr(gpu, "_device", "cpu")
    assert gpu.use_gpu(0.0, "vlm", 1, 100, return_reason=True) == (False, "device setting is cpu")


_CHILD = r"""
import sys

from ventorum import gpu

model = {
    "n": [100, 1000],
    "cpu": {"k": [1, 33], "t": [[1e-3, 33e-3], [1e-1, 3.3]]},
    "gpu": {"k": [1, 33], "t": [[1e-2, 1.1e-2], [1e-2, 1.1e-2]]},
}
gpu.cost_model = lambda family, **kwargs: model
gpu._device = "auto"
use, reason = gpu.use_gpu(0.0, "vlm", 1, 100, return_reason=True)
assert use is False and reason.startswith("auto: GPU cost model"), (use, reason)
assert "torch" not in sys.modules, "the CPU decision imported torch"
use, reason = gpu.use_gpu(0.0, "vlm", 1, 1000, return_reason=True)
assert use is False, (use, reason)
assert reason.startswith("GPU is not available:"), reason
print("OK")
"""


@pytest.mark.slow
def test_cuda_hidden_cpu_decision_without_torch():
    """With CUDA hidden, the CPU decision gives its reason and imports no torch."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(_CHILD)],
                          capture_output=True, text=True, env=env, timeout=600)
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert proc.stdout.strip().endswith("OK"), proc.stdout[-4000:]


_CPU_DECISION = r"""
import sys

from ventorum import gpu
from ventorum.hardware import profile

model = {
    "n": [100, 1000],
    "cpu": {"k": [1, 33], "t": [[1e-3, 33e-3], [1e-1, 3.3]]},
    "gpu": {"k": [1, 33], "t": [[1e-2, 1.1e-2], [1e-2, 1.1e-2]]},
}
profile.active_profile = lambda: {"settings": {"gpu": {"name": "Fake GPU",
                                                      "model": {"vlm": {"float32": model}}}}}
gpu._device = "auto"
use, reason = gpu.use_gpu(0.0, "vlm", 1, 100, return_reason=True)
assert use is False and reason.startswith("auto: GPU cost model"), (use, reason)
assert "torch" not in sys.modules, "the CPU decision imported PyTorch"
print("OK")
"""


@pytest.mark.slow
def test_cpu_decision_of_the_real_cost_model_without_torch():
    """The cost model of the profile does not import PyTorch for a CPU decision."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(_CPU_DECISION)],
                          capture_output=True, text=True, env=env, timeout=600)
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert proc.stdout.strip().endswith("OK"), proc.stdout[-4000:]


_SMALL_AUTO_SOLVE = r"""
import sys

import ventorum as vt
from ventorum import gpu

model = {
    "n": [1, 10000],
    "cpu": {"k": [1, 33], "t": [[1e-6, 3.3e-5], [1e-6, 3.3e-5]]},
    "gpu": {"k": [1, 33], "t": [[1.0, 1.1], [1.0, 1.1]]},
}
gpu.cost_model = lambda family, **kwargs: model
gpu._device = "auto"
wing = vt.LiftingSurface(
    semi_span=3.0,
    sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
    n_panels=6,
)
result = vt.analyze(wing, vt.FlightCondition(alpha=0.02), vt.SolverSettings(n_panels=6, n_chord=1))
dispatch = result.details["dispatch"]
assert dispatch["device"] == "cpu", dispatch
reason = dispatch["reason"]
assert "GPU availability not checked" in reason, reason
assert "torch" not in sys.modules, "the small auto solve imported PyTorch"
print("OK")
"""


@pytest.mark.slow
def test_small_auto_solve_does_not_import_torch():
    """A small auto solve kept on the CPU by the cost model imports no PyTorch, and its reason is true."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(_SMALL_AUTO_SOLVE)],
                          capture_output=True, text=True, env=env, timeout=600)
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert proc.stdout.strip().endswith("OK"), proc.stdout[-4000:]
