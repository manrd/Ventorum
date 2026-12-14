"""Regression tests for the optional build and test collection."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_pytest_adds_repository_root(pytestconfig):
    """Make validation importable when pytest starts in another folder."""
    assert ROOT in [path.resolve() for path in pytestconfig.getini("pythonpath")]


@pytest.fixture
def kernel_build(monkeypatch):
    """Load the registered build command without generating C files."""
    import setuptools

    options = {}
    monkeypatch.setattr(setuptools, "setup", options.update)
    monkeypatch.setitem(sys.modules, "Cython.Build", SimpleNamespace(cythonize=lambda exts, **kwargs: exts))
    runpy.run_path(str(ROOT / "setup.py"))
    dist = setuptools.Distribution(options)
    cmd = dist.get_command_obj("build_ext")
    cmd.ensure_finalized()
    assert {ext.name for ext in cmd.extensions} == {
        "ventorum.aero.vortex_cython", "ventorum.aero.vortex_vjp_cython",
    }
    return cmd


@pytest.mark.parametrize("error", ["PlatformError", "CompileError", "LinkError"])
def test_optional_kernels_warn_once_on_compiler_failure(kernel_build, monkeypatch, capsys, error):
    from setuptools import errors
    from setuptools.command.build_ext import build_ext

    reason = "Unable to find a compatible Visual Studio installation" if error == "PlatformError" else error

    def fail(self):
        raise getattr(errors, error)(reason)

    monkeypatch.setattr(build_ext, "run", fail)
    kernel_build.run()
    note = capsys.readouterr().err
    assert note.count("Cython") == 1
    assert reason in note
    assert "Numba" in note and "numpy" in note
    assert not kernel_build.get_outputs()


def test_optional_build_propagates_unrelated_errors(kernel_build, monkeypatch):
    from setuptools.command.build_ext import build_ext

    def fail(self):
        raise ValueError("invalid extension")

    monkeypatch.setattr(build_ext, "run", fail)
    with pytest.raises(ValueError, match="invalid extension"):
        kernel_build.run()


def test_backends_without_compiled_kernels(monkeypatch):
    from ventorum.aero import vortex

    monkeypatch.setattr(vortex, "_HAVE_CYTHON", False)
    monkeypatch.setattr(vortex, "_kernel_backend", "auto")
    assert vortex.kernel_backend_for("induced") == "numba"
    monkeypatch.setattr(vortex._nb, "HAVE_NUMBA", False)
    assert vortex.kernel_backend_for("induced") == "numpy"
