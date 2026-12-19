# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for the hardware fields used by the machine fingerprint."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

from ventorum.hardware import detector, profile

ROOT = Path(detector.__file__).resolve().parents[2]


@pytest.mark.parametrize("processor, cores", [("Test CPU", 12), ("", None)])
def test_fingerprint_matches_scan_without_unrelated_queries(monkeypatch, processor, cores):
    """The direct fingerprint keeps the scan inputs and their fallbacks."""
    monkeypatch.setattr(detector.platform, "system", lambda: "Windows")
    monkeypatch.setattr(detector.platform, "release", lambda: "test release")
    monkeypatch.setattr(detector.platform, "machine", lambda: "test architecture")
    monkeypatch.setattr(detector.platform, "node", lambda: "test node")
    monkeypatch.setattr(detector.platform, "processor", lambda: processor)
    monkeypatch.setattr(detector.os, "cpu_count", lambda: cores)
    monkeypatch.setattr(detector, "_get_physical_cpu_cores", lambda logical: 6)
    monkeypatch.setattr(detector, "_get_total_ram_gb", lambda: 15.75)
    monkeypatch.setattr(detector, "_get_system_machine_id", lambda: "synthetic test value")
    expected = detector.scan_hardware(detect_gpu=False).fingerprint

    def unused(*args, **kwargs):
        raise AssertionError("The fingerprint must not query an unused field.")

    monkeypatch.setattr(detector, "scan_hardware", unused)
    monkeypatch.setattr(detector, "_get_physical_cpu_cores", unused)
    monkeypatch.setattr(detector, "_detect_gpu_capabilities", lambda *args, **kwargs: {"name": None})
    monkeypatch.setattr(detector.platform, "release", unused)
    monkeypatch.setattr(detector.platform, "machine", unused)
    monkeypatch.setattr(detector.platform, "node", unused)
    monkeypatch.setattr(detector.subprocess, "check_output", unused)
    assert detector.get_machine_fingerprint() == expected


@pytest.mark.parametrize("field", ["system", "processor", "cores", "ram", "identity"])
def test_fingerprint_reads_current_inputs(monkeypatch, field):
    """Each input is read on every call, so a changed input changes the hash."""
    values = {
        "system": "Windows",
        "processor": "Test CPU",
        "cores": 12,
        "ram": 15.75,
        "identity": "synthetic test value",
    }
    monkeypatch.setattr(detector.platform, "system", lambda: values["system"])
    monkeypatch.setattr(detector.platform, "processor", lambda: values["processor"])
    monkeypatch.setattr(detector.os, "cpu_count", lambda: values["cores"])
    monkeypatch.setattr(detector, "_get_total_ram_gb", lambda: values["ram"])
    monkeypatch.setattr(detector, "_get_system_machine_id", lambda: values["identity"])
    monkeypatch.setattr(detector, "_get_physical_cpu_cores", lambda logical: 6)
    before = detector.get_machine_fingerprint()
    old = values[field]
    values[field] = old + " changed" if isinstance(old, str) else old + 4
    assert detector.get_machine_fingerprint() != before


def test_gpu_change_invalidates_the_profile(tmp_path, monkeypatch):
    """A scan and a profile check use the same GPU, including when it is absent."""
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    monkeypatch.setattr(detector, "_get_physical_cpu_cores", lambda logical: 2)
    gpu = {"name": "First GPU", "available": True, "count": 1, "vram_gb": 8,
           "cuda_version": None, "compute_capability": None}
    monkeypatch.setattr(detector, "_detect_gpu_capabilities", lambda *args, **kwargs: gpu)
    first = detector.scan_hardware().fingerprint
    assert first == detector.get_machine_fingerprint()
    profile.save_profile({"schema": profile.SCHEMA_VERSION, "fingerprint": first})
    try:
        assert profile.active_profile() is not None
        gpu["name"] = "Second GPU"
        second = detector.scan_hardware().fingerprint
        assert second == detector.get_machine_fingerprint() != first
        profile.reset_profile_cache()
        with pytest.warns(RuntimeWarning, match="retune"):
            assert profile.active_profile() is None
        gpu.update(name=None, available=False, count=0)
        assert detector.get_machine_fingerprint() == detector.scan_hardware(detect_gpu=False).fingerprint
        assert detector.get_machine_fingerprint() not in (first, second)
    finally:
        profile.reset_profile_cache()


def test_old_cpu_fingerprint_gives_one_retune_note(tmp_path, monkeypatch):
    """The previous hash always used the constant GPU field, even on a CPU-only machine."""
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    monkeypatch.setattr(detector, "_detect_gpu_capabilities", lambda *args, **kwargs: {"name": None})
    monkeypatch.setattr(detector, "_get_physical_cpu_cores", lambda logical: 2)
    hw = detector.scan_hardware(detect_gpu=False)
    fields = {"system": hw.system.strip().lower(), "machine_id": hw.machine_guid.strip(),
              "cpu_processor": hw.cpu_processor.strip(), "logical_cores": hw.logical_cores,
              "ram_gb": round(hw.total_ram_gb), "gpu": "none"}
    old = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:32]
    profile.save_profile({"schema": 4, "fingerprint": old, "settings": {"batch": {}}})
    try:
        with pytest.warns(RuntimeWarning, match="retune") as notes:
            for _ in range(2):
                assert profile.active_profile() is None
        assert len(notes) == 1 and "ventorum-tune" in str(notes[0].message)
        assert profile.read_profile()["fingerprint"] == old
    finally:
        profile.reset_profile_cache()


def _run(code: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run *code* in a new process that imports this tree of ventorum."""
    env = dict(os.environ)
    env.update(extra_env or {})
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
                          capture_output=True, text=True, env=env, timeout=900)


# A PyTorch stand-in that a child imports without loading the real one: it is
# found on import, so sys.modules has no "torch" before that import.
_FAKE_TORCH = r'''
import sys
import types

_fake_torch = types.SimpleNamespace(
    cuda=types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda index: "Fake GPU",
        get_device_properties=lambda index: types.SimpleNamespace(total_memory=8 * 1024 ** 3),
        get_device_capability=lambda index: (8, 6),
    ),
    version=types.SimpleNamespace(cuda="12.1", hip=None),
    backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
)


class _FakeTorchFinder:
    """Find the fake PyTorch on import without putting it in sys.modules first."""

    def find_spec(self, name, path=None, target=None):
        if name != "torch":
            return None
        from importlib.machinery import ModuleSpec

        return ModuleSpec(name, self)

    def create_module(self, spec):
        return _fake_torch

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _FakeTorchFinder())
'''

_CHILD_NO_TORCH = _FAKE_TORCH + r'''
import os
import tempfile

from ventorum.hardware import detector, profile

detector._nvidia_smi_gpu_info = lambda: {"available": True, "vendor": "nvidia", "name": "Fake GPU",
                                        "count": 1, "vram_gb": 8.0}
with tempfile.TemporaryDirectory() as folder:
    os.environ["VENTORUM_CONFIG_DIR"] = folder
    profile.reset_profile_cache()
    fingerprint = detector.get_machine_fingerprint()
    assert "torch" not in sys.modules, "the machine fingerprint loaded PyTorch"
    profile.save_profile({"schema": profile.SCHEMA_VERSION, "fingerprint": fingerprint,
                          "settings": {"batch": {"small": {"workers": 1, "threads": 1}}}})
    assert profile.active_profile() is not None
    assert "torch" not in sys.modules, "the active profile loaded PyTorch"
print("OK")
'''

_CHILD_SCAN = _FAKE_TORCH + r'''
from ventorum.hardware import detector

detector._nvidia_smi_gpu_info = lambda: {"available": True, "vendor": "nvidia", "name": "Fake GPU",
                                        "count": 1, "vram_gb": 8.0}
hardware = detector.scan_hardware()
assert hardware.cuda_version == "12.1", hardware.cuda_version
assert hardware.cuda_compute_capability == (8, 6), hardware.cuda_compute_capability
print("OK")
'''


@pytest.mark.slow
def test_fingerprint_and_active_profile_do_not_load_torch():
    """The fingerprint and the profile check ask nvidia-smi, not PyTorch."""
    proc = _run(_CHILD_NO_TORCH)
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert proc.stdout.strip().endswith("OK"), proc.stdout[-4000:]


@pytest.mark.slow
def test_scan_fills_the_cuda_fields_from_torch():
    """The full scan asks PyTorch for the CUDA version and the compute capability."""
    proc = _run(_CHILD_SCAN)
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert proc.stdout.strip().endswith("OK"), proc.stdout[-4000:]


# The same stand-in with a CUDA device that is not usable: a hidden device, a
# CPU-only build or a failed init gives this.
_FAKE_TORCH_NO_CUDA = _FAKE_TORCH.replace("is_available=lambda: True", "is_available=lambda: False")

_CHILD_HIDDEN_CUDA = _FAKE_TORCH_NO_CUDA + r'''
from ventorum.hardware import detector

detector._nvidia_smi_gpu_info = lambda: {"available": True, "vendor": "nvidia", "name": "Fake GPU",
                                        "count": 1, "vram_gb": 8.0}
before = detector.get_machine_fingerprint()
import torch
assert torch.cuda.is_available() is False
after = detector.get_machine_fingerprint()
assert before == after, (before, after)
hardware = detector.scan_hardware()
assert hardware.gpu_available and hardware.gpu_name == "Fake GPU", (hardware.gpu_available, hardware.gpu_name)
print(before)
'''


@pytest.mark.slow
def test_fingerprint_is_stable_after_torch_without_a_usable_cuda_device():
    """A loaded PyTorch without CUDA does not hide the GPU that nvidia-smi sees.

    The fingerprint uses one source in every import order, so the tuned
    profile stays active. The stand-in PyTorch makes the test run without a
    GPU, and the stand-in nvidia-smi makes it run without an NVIDIA GPU.
    """
    hidden = _run(_CHILD_HIDDEN_CUDA, extra_env={"CUDA_VISIBLE_DEVICES": "-1"})
    assert hidden.returncode == 0, hidden.stderr[-4000:]
    visible = _run(_CHILD_HIDDEN_CUDA)
    assert visible.returncode == 0, visible.stderr[-4000:]
    assert hidden.stdout.strip() == visible.stdout.strip(), (hidden.stdout, visible.stdout)


def test_no_nvidia_smi_when_torch_is_loaded(monkeypatch):
    """PyTorch gives the GPU data when it is loaded: nvidia-smi does not run."""
    fake = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda index: "Fake GPU",
            get_device_properties=lambda index: types.SimpleNamespace(total_memory=8 * 1024 ** 3),
            get_device_capability=lambda index: (8, 6)),
        version=types.SimpleNamespace(cuda="12.1", hip=None),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(detector, "_nvidia_smi_gpu_info",
                        lambda: pytest.fail("nvidia-smi ran while PyTorch is loaded"))
    info = detector._detect_gpu_capabilities()
    assert info["name"] == "Fake GPU"
    assert info["cuda_version"] == "12.1"
    assert info["compute_capability"] == (8, 6)
