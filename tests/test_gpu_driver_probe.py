# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity and regression tests of the driver check before the PyTorch import.

The driver check skips the PyTorch import only when no CUDA or ROCm driver
library can be loaded (see :mod:`ventorum.gpu`). These tests pin the
answers of ``_check``, ``use_gpu`` and ``info`` when a driver is present or
the check is off: they pass with and without the driver check. The tests of
the check itself run it in a new process, because ``_status`` keeps the
first answer of a process.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

from ventorum import gpu

ROOT = Path(gpu.__file__).resolve().parents[2]

#: Reason of ``_check`` when no CUDA or ROCm driver library is found.
NO_DRIVER = "No CUDA or ROCm driver library was found; PyTorch was not imported."


def _fake_torch(monkeypatch, cuda_available: bool, archs=None, capability=None, hip=None) -> types.ModuleType:
    """Put a small fake torch module in sys.modules; return it."""
    import importlib.machinery

    fake = types.ModuleType("torch")
    fake.__spec__ = importlib.machinery.ModuleSpec("torch", None)
    cuda = types.SimpleNamespace(is_available=lambda: cuda_available)
    if archs is not None:
        cuda.get_arch_list = lambda: archs
    if capability is not None:
        cuda.get_device_capability = lambda: capability
    fake.cuda = cuda
    fake.version = types.SimpleNamespace(hip=hip)
    monkeypatch.setitem(sys.modules, "torch", fake)
    return fake


@pytest.fixture
def fresh_status(monkeypatch):
    """Forget the cached GPU status and select the auto device with the check on."""
    monkeypatch.setattr(gpu, "_status", None)
    monkeypatch.setattr(gpu, "_device", "auto")
    monkeypatch.delenv("VENTORUM_GPU_PROBE", raising=False)


@pytest.fixture
def torch_not_imported(monkeypatch):
    """Hide an imported PyTorch, so the check sees a process that has not imported it.

    Another test file of the same session can import PyTorch first; the check
    then keeps the PyTorch answer by design, and these tests would depend on the
    order of the test files.
    """
    monkeypatch.delitem(sys.modules, "torch", raising=False)


def _driver_present(monkeypatch) -> None:
    """Make the driver check find a driver, also before the check exists."""
    monkeypatch.setattr(gpu, "_driver_library", lambda: "test-driver", raising=False)


# ---------------------------------------------------------------- parity ---
# The results below do not change with the driver check: a driver is found,
# so the PyTorch question decides, as before.


def test_check_keeps_the_pytorch_reasons(fresh_status, monkeypatch):
    """With a driver, _check gives the same answers as before."""
    _driver_present(monkeypatch)
    # The fake torch in sys.modules would hide the driver check: keep it needed.
    monkeypatch.setattr(gpu, "_driver_check_needed", lambda: True)
    _fake_torch(monkeypatch, True)
    assert gpu._check() == (True, None)

    monkeypatch.setattr(gpu, "_status", None)
    _fake_torch(monkeypatch, False)
    assert gpu._check() == (False, "PyTorch finds no GPU (CUDA or ROCm).")

    monkeypatch.setattr(gpu, "_status", None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert gpu._check() == (False, "PyTorch is not installed.")


def test_check_keeps_the_broken_import_reason(fresh_status, monkeypatch):
    """With a driver, a broken PyTorch import gives the same reason as before."""
    _driver_present(monkeypatch)
    import builtins

    original = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("broken torch")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    assert gpu._check() == (False, "PyTorch cannot be imported (ImportError).")


def test_use_gpu_keeps_the_unavailable_reason(fresh_status, monkeypatch):
    """Without a GPU, use_gpu keeps its decision and its reason text."""
    monkeypatch.setattr(gpu, "_status", (False, "PyTorch finds no GPU (CUDA or ROCm)."))
    assert gpu.available() is False
    assert gpu.unavailable_reason() == "PyTorch finds no GPU (CUDA or ROCm)."
    expected = "GPU is not available: PyTorch finds no GPU (CUDA or ROCm)."
    assert gpu.use_gpu(0.0, "vlm", 1, None, return_reason=True) == (False, expected)
    assert gpu.use_gpu(0.0, "vlm", 1, None) is False
    assert gpu.has_kernels("lattice") is True


def test_info_keeps_the_unavailable_fields(fresh_status, monkeypatch):
    """info() of a machine without a GPU keeps its fields and its reason."""
    monkeypatch.setattr(gpu, "_status", (False, "PyTorch finds no GPU (CUDA or ROCm)."))
    info = gpu.info()
    assert info["available"] is False
    assert info["reason"] == "PyTorch finds no GPU (CUDA or ROCm)."
    assert info["device"] == "auto"
    assert info["precision"] in ("float32", "float64")
    assert set(info["min_work"]) == {"vlm", "linear", "nonlinear"}
    assert set(info["min_cases"]) == {"vlm", "linear", "nonlinear"}
    assert set(info["cost_model"]) == {"vlm", "linear", "nonlinear", "panel3d"}


@pytest.mark.parametrize("archs, capability, ok", [
    (["sm_60", "sm_70", "sm_86"], (8, 9), True),   # a binary image of the same major, lower minor
    (["sm_60", "sm_70"], (8, 9), False),           # no image of major 8
    (["compute_70"], (8, 9), True),                # PTX of a lower capability is compiled
    (["compute_90"], (8, 9), False),               # PTX of a higher capability is not
    (["sm_90a"], (9, 0), True),                    # exact architecture-specific image
    (["sm_90a"], (8, 9), False),
    (["sm_120"], (12, 0), True),                   # two-digit major
    (["sm_100"], (12, 0), False),
])
def test_arch_check_names_a_missing_kernel(fresh_status, monkeypatch, archs, capability, ok):
    """A PyTorch build without a kernel for the card is unavailable, with a reason that names it."""
    _fake_torch(monkeypatch, True, archs=archs, capability=capability)
    available, reason = gpu._check()
    assert available is ok
    if ok:
        assert reason is None
    else:
        assert f"{capability[0]}.{capability[1]}" in reason
        assert "CPU" in reason
        assert gpu.unavailable_reason() == reason


def test_arch_check_keeps_a_rocm_build(fresh_status, monkeypatch):
    """A ROCm build is compiled for the card's architecture: no arch reason."""
    _fake_torch(monkeypatch, True, archs=["gfx906"], capability=(9, 0), hip="6.2")
    assert gpu._check() == (True, None)


def test_arch_check_without_the_queries_keeps_the_gpu(fresh_status, monkeypatch):
    """An old PyTorch without the arch queries stays available (no false reason)."""
    _fake_torch(monkeypatch, True)
    assert gpu._check() == (True, None)


# ------------------------------------------------------- driver check ---


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_driver_check_needed_on_windows_and_linux(fresh_status, torch_not_imported, monkeypatch, platform):
    """The check runs on Windows and Linux when nothing forces the PyTorch answer."""
    monkeypatch.setattr(sys, "platform", platform)
    assert gpu._driver_check_needed() is True


@pytest.mark.parametrize("platform", ["darwin", "freebsd"])
def test_driver_check_not_needed_on_other_platforms(fresh_status, monkeypatch, platform):
    """Other platforms keep the PyTorch answer (macOS: MPS is not a pipeline)."""
    monkeypatch.setattr(sys, "platform", platform)
    assert gpu._driver_check_needed() is False


def test_driver_check_not_needed_for_an_explicit_gpu_request(fresh_status, monkeypatch):
    """VENTORUM_DEVICE=gpu still asks PyTorch."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(gpu, "_device", "gpu")
    assert gpu._driver_check_needed() is False


def test_driver_check_not_needed_when_torch_is_imported(fresh_status, monkeypatch):
    """An imported PyTorch costs nothing more, so the check gives its answer."""
    monkeypatch.setattr(sys, "platform", "win32")
    _fake_torch(monkeypatch, False)
    assert gpu._driver_check_needed() is False


@pytest.mark.parametrize("value, enabled", [
    ("0", False), ("false", False), ("NO", False), ("off", False),
    ("", True), ("1", True), ("yes", True),
])
def test_probe_environment_values(monkeypatch, value, enabled):
    """VENTORUM_GPU_PROBE=0 (and the other off words) turns the check off."""
    monkeypatch.setenv("VENTORUM_GPU_PROBE", value)
    assert gpu._driver_probe_enabled() is enabled


def test_driver_library_tries_names_then_folders(fresh_status, monkeypatch, tmp_path):
    """The first loadable name wins; a versioned file in a folder is found."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(gpu, "_load_library", lambda name: None)
    assert gpu._driver_library() is None
    loaded = []

    def load(name):
        loaded.append(name)
        return object() if name.endswith("nvcuda.dll") else None

    monkeypatch.setattr(gpu, "_load_library", load)
    assert gpu._driver_library() == "nvcuda.dll"
    assert loaded[0] == "nvcuda.dll"
    path = tmp_path / "amdhip64_6.dll"
    path.touch()
    monkeypatch.setattr(gpu, "_driver_folders", lambda: [str(tmp_path)])
    monkeypatch.setattr(gpu, "_load_library", lambda name: object() if name == str(path) else None)
    assert gpu._driver_library() == str(path)


def test_driver_library_finds_a_versioned_nvcuda(fresh_status, monkeypatch, tmp_path):
    """A versioned nvcuda file in a folder counts when the bare name does not load."""
    monkeypatch.setattr(sys, "platform", "win32")
    path = tmp_path / "nvcuda_12.dll"
    path.touch()
    monkeypatch.setattr(gpu, "_driver_folders", lambda: [str(tmp_path)])
    monkeypatch.setattr(gpu, "_load_library", lambda name: object() if name == str(path) else None)
    assert gpu._driver_library() == str(path)


def test_driver_folders_search_the_windows_hip_sdk(fresh_status, monkeypatch):
    """The default HIP SDK install folder is searched without HIP_PATH."""
    import glob

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    folder = r"C:\Program Files\AMD\ROCm\6.2\bin"
    pattern = os.path.join(r"C:\Program Files", "AMD", "ROCm", "*", "bin")
    real_glob = glob.glob
    monkeypatch.setattr(glob, "glob", lambda p: [folder] if p == pattern else real_glob(p))
    assert folder in gpu._driver_folders()


def test_driver_folders_search_the_versioned_rocm_installs(fresh_status, monkeypatch):
    """The ROCm installs of /opt are searched, the newest first."""
    import glob

    monkeypatch.setattr(sys, "platform", "linux")
    for name in ("HIP_PATH", "ROCM_PATH", "LD_LIBRARY_PATH"):
        monkeypatch.delenv(name, raising=False)
    installs = ["/opt/rocm-6.2.0/lib", "/opt/rocm-6.10.0/lib", "/opt/rocm-5.7.1/lib"]
    real_glob = glob.glob
    monkeypatch.setattr(glob, "glob",
                        lambda pattern: installs if pattern == "/opt/rocm*/lib" else real_glob(pattern))
    folders = gpu._driver_folders()
    assert folders[:3] == ["/usr/lib/wsl/lib", "/usr/local/nvidia/lib64", "/opt/rocm/lib"]
    assert [path for path in folders if path.startswith("/opt/rocm")] == [
        "/opt/rocm/lib", "/opt/rocm-6.10.0/lib", "/opt/rocm-6.2.0/lib", "/opt/rocm-5.7.1/lib"]


def test_driver_folders_search_the_torch_library_folder(fresh_status, monkeypatch, tmp_path):
    """The lib folder of the installed PyTorch package is searched, without an import."""
    import importlib.machinery

    monkeypatch.setattr(sys, "platform", "win32")
    origin = tmp_path / "site-packages" / "torch" / "__init__.py"
    origin.parent.mkdir(parents=True)
    origin.touch()
    spec = importlib.machinery.ModuleSpec("torch", None, origin=str(origin))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec if name == "torch" else None)
    imported = "torch" in sys.modules
    assert os.path.join(str(origin.parent), "lib") in gpu._driver_folders()
    assert ("torch" in sys.modules) is imported


def test_macos_keeps_the_pytorch_answer(fresh_status, monkeypatch):
    """macOS does not use the driver check."""
    monkeypatch.setattr(sys, "platform", "darwin")

    def refuse():
        raise AssertionError("the driver check ran on macOS")

    monkeypatch.setattr(gpu, "_driver_library", refuse, raising=False)
    _fake_torch(monkeypatch, False)
    assert gpu._check() == (False, "PyTorch finds no GPU (CUDA or ROCm).")


def test_no_driver_reason_is_cached(fresh_status, torch_not_imported, monkeypatch):
    """The driver check runs once per process, and the reason is kept."""
    monkeypatch.setattr(sys, "platform", "win32")
    calls = []

    def no_driver():
        calls.append(1)
        return None

    monkeypatch.setattr(gpu, "_driver_library", no_driver)
    assert gpu._check() == (False, NO_DRIVER)
    assert gpu._check() == (False, NO_DRIVER)
    assert len(calls) == 1


def test_probe_off_invalidates_the_cached_driver_reason(fresh_status, monkeypatch):
    """Turning the check off after a driver reason gives the PyTorch answer."""
    monkeypatch.setattr(gpu, "_status", (False, NO_DRIVER))
    _fake_torch(monkeypatch, True)
    monkeypatch.setenv("VENTORUM_GPU_PROBE", "0")
    assert gpu._check() == (True, None)


def test_imported_torch_invalidates_the_cached_driver_reason(fresh_status, monkeypatch):
    """PyTorch imported after a cached driver reason gives the PyTorch answer."""
    monkeypatch.setattr(gpu, "_status", (False, NO_DRIVER))

    def refuse():
        raise AssertionError("the driver check ran with PyTorch imported")

    monkeypatch.setattr(gpu, "_driver_library", refuse, raising=False)
    _fake_torch(monkeypatch, True)
    assert gpu._check() == (True, None)


def test_cached_pytorch_reason_is_kept(fresh_status, monkeypatch):
    """A PyTorch answer is kept: the driver check does not run again."""
    monkeypatch.setattr(gpu, "_status", (False, "PyTorch finds no GPU (CUDA or ROCm)."))

    def refuse():
        raise AssertionError("the driver check ran after the PyTorch answer")

    monkeypatch.setattr(gpu, "_driver_library", refuse, raising=False)
    assert gpu._check() == (False, "PyTorch finds no GPU (CUDA or ROCm).")


def test_set_device_gpu_forces_the_pytorch_answer(fresh_status, monkeypatch):
    """An explicit GPU request replaces a cached driver reason with PyTorch's answer."""
    monkeypatch.setattr(gpu, "_status", (False, NO_DRIVER))
    # Without the force, the cached driver reason stands: the request must override it.
    monkeypatch.setattr(gpu, "_driver_check_needed", lambda: True)

    def refuse():
        raise AssertionError("set_device('gpu') used the driver check")

    monkeypatch.setattr(gpu, "_driver_library", refuse, raising=False)
    _fake_torch(monkeypatch, True)
    gpu.set_device("gpu")
    assert gpu.get_device() == "gpu"
    assert gpu._check() == (True, None)


def test_set_device_gpu_raises_the_pytorch_reason(fresh_status, monkeypatch):
    """An explicit GPU request without a usable GPU raises the PyTorch reason."""
    monkeypatch.setattr(gpu, "_status", (False, NO_DRIVER))
    # Without the force, the cached driver reason is raised instead of PyTorch's.
    monkeypatch.setattr(gpu, "_driver_check_needed", lambda: True)
    monkeypatch.setattr(gpu, "_driver_library", lambda: None)
    _fake_torch(monkeypatch, False)
    with pytest.raises(ValueError, match="PyTorch finds no GPU"):
        gpu.set_device("gpu")
    assert gpu.get_device() == "auto"


# --------------------------------------------- driver check, new process ---
# _status keeps the first answer of a process, so each case runs in a new one.

_CHILD = """
import sys

from ventorum import gpu

{setup}
available = gpu.available()
print(available, gpu.unavailable_reason())
{checks}
print("OK")
"""


def _run_child(body: str, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    """Run *body* in a new process with this tree on PYTHONPATH."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update(env_extra or {})
    return subprocess.run([sys.executable, "-c", textwrap.dedent(body)],
                          capture_output=True, text=True, env=env, timeout=600)


def _check_child(proc: subprocess.CompletedProcess) -> None:
    """Assert that the child ended without error and printed OK."""
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert proc.stdout.strip().endswith("OK"), proc.stdout[-4000:]


def test_no_driver_in_a_new_process_imports_no_torch():
    """With no driver library, the reason is the new text and PyTorch is not imported."""
    checks = (
        f"assert gpu.unavailable_reason() == {NO_DRIVER!r}\n"
        'assert "torch" not in sys.modules, "the driver check imported PyTorch"\n'
        'assert "warp" not in sys.modules, "the driver check imported Warp"\n'
        "assert gpu.warp_available() is False\n"
        'expected = "GPU is not available: " + gpu.unavailable_reason()\n'
        'assert gpu.use_gpu(1e6, "vlm", 1, None, return_reason=True) == (False, expected)\n'
        'assert gpu.info()["available"] is False\n'
        'assert gpu.info()["reason"] == gpu.unavailable_reason()\n'
    )
    body = _CHILD.format(setup="gpu._driver_library = lambda: None\n", checks=checks)
    proc = _run_child(body, {"VENTORUM_DEVICE": "auto", "VENTORUM_GPU_PROBE": ""})
    _check_child(proc)
    assert f"False {NO_DRIVER}" in proc.stdout, proc.stdout


_REFUSE_SETUP = """\
def _refuse():
    raise AssertionError("driver check ran")

gpu._driver_library = _refuse
"""


@pytest.mark.slow
def test_driver_present_in_a_new_process_imports_torch():
    """With a driver, PyTorch is imported, as before."""
    body = _CHILD.format(
        setup='gpu._driver_library = lambda: "test-driver"\n',
        checks='assert "torch" in sys.modules, "the driver check skipped the PyTorch import"',
    )
    _check_child(_run_child(body, {"VENTORUM_DEVICE": "auto", "VENTORUM_GPU_PROBE": ""}))


@pytest.mark.slow
def test_forced_gpu_in_a_new_process_imports_torch():
    """VENTORUM_DEVICE=gpu imports PyTorch even when the driver check would not."""
    body = _CHILD.format(
        setup=_REFUSE_SETUP,
        checks='assert "torch" in sys.modules, "VENTORUM_DEVICE=gpu did not import PyTorch"',
    )
    _check_child(_run_child(body, {"VENTORUM_DEVICE": "gpu", "VENTORUM_GPU_PROBE": ""}))


@pytest.mark.slow
def test_probe_off_in_a_new_process_imports_torch():
    """VENTORUM_GPU_PROBE=0 turns the check off, so PyTorch is imported."""
    body = _CHILD.format(
        setup=_REFUSE_SETUP,
        checks='assert "torch" in sys.modules, "the check was not off"',
    )
    _check_child(_run_child(body, {"VENTORUM_DEVICE": "auto", "VENTORUM_GPU_PROBE": "0"}))
