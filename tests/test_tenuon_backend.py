# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity and inertness tests for the optional Tenuon CPU kernel backend."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from ventorum.utils import tenuon as tp


def _require_tenuon() -> None:
    """Skip the test with a reason when the optional Tenuon package is unavailable."""
    result = tp.probe()
    if not result.ok:
        detail = result.error or ", ".join(result.missing) or "unknown reason"
        pytest.skip(f"Tenuon is not available: {detail}")


@pytest.fixture
def fresh_probe():
    """Reset the cached probe result before and after a test."""
    tp.reset()
    yield
    tp.reset()


def test_capability_probe_reports_the_installed_build(fresh_probe):
    """Probe passes on the installed Tenuon, reports its version and backends and a key."""
    _require_tenuon()
    result = tp.probe(refresh=True)
    assert result.ok
    assert result.version
    assert result.missing == ()
    assert result.error is None
    assert "cpu" in result.backends
    assert result.capability_key
    assert "cpu_has_avx2" in result.capabilities
    assert tp.available()
    assert tp.load().__version__ == result.version


def test_capability_probe_fails_on_missing_function_or_keyword(fresh_probe, monkeypatch):
    """A build that lacks one operator or one keyword is refused and names the gap."""
    _require_tenuon()
    import tenuon

    # Copy the public attributes of the real module into a namespace.
    ops_attrs = {name: getattr(tenuon.ops, name) for name in dir(tenuon.ops) if not name.startswith("__")}
    fake_ops = SimpleNamespace(**ops_attrs)
    delattr(fake_ops, "linear_residual_check")
    fake = SimpleNamespace(
        __version__=tenuon.__version__,
        ops=fake_ops,
        _tenuon=tenuon._tenuon,
        available_backends=tenuon.available_backends,
        cpu_has_avx2=tenuon.cpu_has_avx2,
        cpu_has_avx512=tenuon.cpu_has_avx512,
        cuda_compiled=tenuon.cuda_compiled,
        cusolver_compiled=tenuon.cusolver_compiled,
    )
    monkeypatch.setitem(sys.modules, "tenuon", fake)
    result = tp.probe(refresh=True)
    assert not result.ok
    assert any("linear_residual_check" in item and "missing" in item for item in result.missing)

    # A function without one required keyword fails the signature check.
    def _eval_without_rays(
        targets, vertices, *, ray_dir=None, strength=None, rc2=0.0, src_group=None,
        target_group=None, target_rc2=None, use_cross_group=False, include_segments=True,
        regularization="finite_scully",
    ):
        return None

    fake_ops2 = SimpleNamespace(**ops_attrs)
    fake_ops2.biot_savart_open_polyline_eval = _eval_without_rays
    fake2 = SimpleNamespace(**{**vars(fake), "ops": fake_ops2})
    monkeypatch.setitem(sys.modules, "tenuon", fake2)
    result2 = tp.probe(refresh=True)
    assert not result2.ok
    assert any("biot_savart_open_polyline_eval" in item and "include_rays" in item for item in result2.missing)
    assert result2.capability_key != result.capability_key


def test_capability_probe_handles_hidden_and_broken_tenuon(fresh_probe, monkeypatch):
    """A hidden package or a broken binary reports unavailable and never raises."""
    monkeypatch.setitem(sys.modules, "tenuon", None)
    result = tp.probe(refresh=True)
    assert not result.ok
    assert result.error is not None and ("ImportError" in result.error or "ModuleNotFoundError" in result.error)
    assert result.missing == ()
    assert not tp.available()
    with pytest.raises(RuntimeError, match="not available"):
        tp.require()
    assert tp.ops() is None
    assert tp.core() is None

    monkeypatch.delitem(sys.modules, "tenuon")
    monkeypatch.setattr(tp, "_import_tenuon", lambda: (_ for _ in ()).throw(OSError("DLL load failed")))
    result = tp.probe(refresh=True)
    assert not result.ok
    assert result.error is not None and "OSError" in result.error


def test_import_does_not_load_tenuon():
    """Importing Ventorum and its kernel modules must not import Tenuon."""
    code = (
        "import sys, ventorum, ventorum.aero.vortex, ventorum.aero.vortex_ring, "
        "ventorum.bodies.aerodynamics, ventorum.panel2d.solver, ventorum.panel2d.vii, "
        "ventorum.panel2d.coupling, ventorum.panel3d.solver, ventorum.hardware.tuner, "
        "ventorum.utils.tenuon; print('tenuon' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
