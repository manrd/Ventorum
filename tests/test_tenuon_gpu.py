# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU tests of the Tenuon parity check and its machine profile record.

These tests need a CUDA GPU and the Tenuon package built with CUDA and
cuSOLVER. CI has no Tenuon, so they skip with the capability reason there.
"""

from __future__ import annotations

import json

import pytest

from ventorum import gpu


def _requires_tenuon():
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    ok, reason = gpu.tenuon_available()
    if not ok:
        pytest.skip(f"Tenuon is not available: {reason}")


@pytest.mark.gpu
@pytest.mark.slow
def test_tenuon_parity_check_passes_on_the_gpu():
    """Every fixed parity case of Tenuon passes against the Ventorum reference kernels."""
    _requires_tenuon()
    report = gpu.check_tenuon_parity(record=False)
    assert report["ok"] is True, report["errors"]
    assert report["parity"] == "ok" and report["errors"] == []
    assert set(report["families"]) == {"lattice", "trefftz", "vjp", "panel3d", "panel2d", "bodies", "dense"}
    for name, family in report["families"].items():
        assert family["ok"] is True, (name, family)
        assert family["cases"]
        for case_name, rec in family["cases"].items():
            assert rec["rel"] <= rec["tolerance"], (name, case_name, rec)
    assert set(report["tolerances"]) == {"float64", "float32", "float32_output"}
    assert report["version"] and report["gpu"]
    assert isinstance(report["capabilities"], dict) and report["capabilities"]["cuda_compiled"] is True


@pytest.mark.gpu
def test_tenuon_parity_record_is_written_and_accepted(tmp_path, monkeypatch):
    """A real parity check wrote to a temporary profile becomes an ok record of this machine."""
    _requires_tenuon()
    from ventorum.hardware import profile as prof

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    prof.reset_profile_cache()
    try:
        report = gpu.check_tenuon_parity(families=["dense"], record=True)
        assert report["ok"] is True, report["errors"]
        data = json.loads(prof.profile_path().read_text(encoding="utf-8"))
        record = data["settings"]["gpu"]["tenuon"]
        assert record["parity"] == "ok" and record["version"] == report["version"]
        assert record["capabilities"] == report["capabilities"]
        assert record["families"] == {"dense": True}
        state, reason, _ = gpu._tenuon_record_state()
        assert state == "ok" and reason is None
    finally:
        prof.reset_profile_cache()
