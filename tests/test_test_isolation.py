# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the fixtures that keep the tests independent of their order (``tests/conftest.py``).

``_keep_process_settings``: a test that leaves a kernel backend, a device, a
precision or a cache limit forced changes the code path of each later test in
the process. Regression: one fixture restored the resolved kernel backend
instead of the setting. Each later test file then ran with the forced Cython
backend, and the tests of the batched sweep kernels failed in some file orders.
In the same way, several test files left the resolved precision forced, and a
tuner test failed after them.

``_forget_probe_answers``: a test with a fake machine must not leave the
answer of a machine check. Regression: a test of a machine without a GPU left
the answer that Tenuon cannot run, so the later Tenuon GPU tests skipped. A
test with a fake NVIDIA Warp left the answer that its gradient kernels can run.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent

#: Test file of the child process: each setter leaves its setting changed, then the settings are checked.
_CASES = """
import pytest

from ventorum import gpu
from ventorum.aero import vortex
from ventorum.gpu import memory, tenuon_support
from ventorum.panel2d import kernels_tenuon
from ventorum.sensitivity import kernels

RESOLVED = {
    "kernel_backend": lambda: vortex.set_kernel_backend(vortex.get_kernel_backend()),
    "precision": lambda: gpu.set_precision(gpu.get_precision()),
    "cache_limit": lambda: memory.set_cache_limit(memory.get_cache_limit()),
}
SETTERS = {
    "kernel_backend": lambda: vortex.set_kernel_backend("numpy"),
    "vjp_backend": lambda: kernels.set_vjp_backend("numpy"),
    "device": lambda: gpu.set_device("cpu"),
    "precision": lambda: gpu.set_precision("float64"),
    "gpu_kernels": lambda: setattr(gpu, "_kernels", "torch"),
    "cache_limit": lambda: memory.set_cache_limit(1024),
    "panel2d_tenuon": lambda: kernels_tenuon.set_enabled(False),
}


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.gpu) if n == "device" else n for n in SETTERS])
def test_leaves_a_setting_changed(name):
    SETTERS[name]()


def test_without_the_gpu_marker_can_change_the_device():
    gpu.set_device("auto")


@pytest.mark.parametrize("name", list(RESOLVED))
def test_leaves_the_resolved_value(name):
    test_the_next_test_has_the_start_values()
    RESOLVED[name]()


def test_the_next_test_has_the_start_values():
    assert (vortex._kernel_backend, kernels._forced, gpu._device, gpu._precision, gpu._kernels) == (
        "auto", None, "cpu", "auto", "auto")
    assert memory._limit is None and kernels_tenuon._ENABLED is None


@pytest.fixture
def numpy_kernels():
    old = vortex._kernel_backend
    vortex.set_kernel_backend("numpy")
    yield
    vortex.set_kernel_backend(old)


def test_a_restored_setting_passes(numpy_kernels):
    assert vortex._kernel_backend == "numpy"


def test_asks_the_checks_on_a_fake_machine(monkeypatch):
    monkeypatch.setattr(gpu, "_status", (False, "no GPU in this test"))
    monkeypatch.setattr(kernels, "_HAVE_TORCH", False)
    assert "no GPU in this test" in gpu.tenuon_available()[1]
    assert kernels._warp_ok() is False
    assert tenuon_support._tenuon_status is not None and kernels._warp_state is False


def test_the_answers_of_the_fake_machine_are_gone():
    assert tenuon_support._tenuon_status is None and tenuon_support._tenuon_meta == {}
    assert kernels._warp_state is None
"""


@pytest.mark.slow
def test_no_test_changes_the_start_of_the_next_one(tmp_path):
    """A test that leaves a setting changed fails, and the next test starts with each start value."""
    shutil.copy(TESTS / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_cases.py").write_text(_CASES, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("VENTORUM_")}
    env["PYTHONPATH"] = str(TESTS.parent)
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rE", "-p", "no:cacheprovider", str(tmp_path)],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300, check=False)
    out = proc.stdout + proc.stderr
    assert "15 passed" in out and "7 errors" in out, out
    for name, change in (("vortex._kernel_backend", "'auto' before the test and 'numpy' after it"),
                         ("kernels._forced", "None before the test and 'numpy' after it"),
                         ("gpu._device", "'auto' before the test and 'cpu' after it"),
                         ("gpu._precision", "'auto' before the test and 'float64' after it"),
                         ("gpu._kernels", "'auto' before the test and 'torch' after it"),
                         ("memory._limit", "None before the test and 1024 after it"),
                         ("kernels_tenuon._ENABLED", "None before the test and False after it")):
        assert f"{name} was {change}" in out, (name, out)
