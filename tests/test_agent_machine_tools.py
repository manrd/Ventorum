# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Tests of the agent machine-capability and tuning tools.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace

import pytest

from ventorum.agent import call_tool, handle_message
from ventorum.agent import tools as agent_tools
from ventorum.hardware import detector, tuner
from ventorum.hardware import profile as prof


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    prof.reset_profile_cache()
    yield tmp_path
    prof.reset_profile_cache()


def strict_json(payload):
    """The payload must be strict JSON (no NaN, no infinity)."""
    return json.loads(json.dumps(payload, allow_nan=False))


def assert_error(payload, kind, text=None):
    assert payload["status"] == "error", payload
    assert payload["error"]["type"] == kind, payload
    if text is not None:
        assert text in payload["error"]["message"], payload["error"]["message"]
    strict_json(payload)


def test_capabilities_without_profile(config_dir):
    p = call_tool("ventorum_machine_capabilities", {})
    strict_json(p)
    assert p["status"] == "success"
    assert p["tool"] == "ventorum_machine_capabilities"
    assert p["profile"]["status"] == "none"
    assert isinstance(p["advice"], str) and p["advice"]
    assert p["executive_summary"].startswith("[Ventorum RESULT]")
    assert "machine_guid" not in p["hardware"] and "node_name" not in p["hardware"]
    assert "numpy" in p["kernel_backends"]
    assert p["cython_threads"] in ("openmp", "python", None)


def test_capabilities_never_contain_the_machine_id(config_dir):
    from ventorum.hardware.detector import scan_hardware

    p = call_tool("ventorum_machine_capabilities", {})
    strict_json(p)
    assert p["status"] == "success"
    blob = json.dumps(p)
    assert "machine_guid" not in blob and "node_name" not in blob
    hw = scan_hardware(detect_gpu=False)
    assert hw.machine_guid and hw.machine_guid not in blob


@pytest.mark.parametrize("usable", [False, True])
def test_summary_distinguishes_gpu_detection_from_pipeline_support(config_dir, monkeypatch, usable):
    hw = replace(detector.scan_hardware(detect_gpu=False), gpu_available=True, gpu_vendor="nvidia",
                 gpu_name="Test GPU", gpu_count=1)
    monkeypatch.setattr(detector, "scan_hardware", lambda: hw)
    reason = None if usable else "PyTorch finds no GPU."
    monkeypatch.setattr("ventorum.gpu.info", lambda: {"available": usable, "reason": reason,
                                                     "device": "auto", "precision": "float32"})
    p = call_tool("ventorum_machine_capabilities", {})
    assert p["gpu"]["available"] is True
    assert p["gpu_pipeline"]["available"] is usable
    summary = p["executive_summary"]
    if usable:
        assert "GPU pipeline: available" in summary
        assert "not usable" not in summary
    else:
        assert "not usable by PyTorch" in summary
        assert "GPU pipeline: unavailable" in summary and reason in summary


def test_tune_tool_reports_only_the_file_name(config_dir, monkeypatch):
    monkeypatch.setattr(tuner, "tune_machine", lambda **kwargs: {"settings": {}, "tuning_seconds": 0.0})
    p = call_tool("ventorum_tune_machine", {})
    assert p["profile_path"] == prof.PROFILE_FILENAME
    assert str(config_dir) not in str(p)
    assert "profile_path" not in call_tool("ventorum_tune_machine", {"save": False})


def test_tune_tool_says_when_the_profile_is_not_saved(config_dir, monkeypatch):
    """The payload has the measured settings, but no file name and no claim of a saved profile."""
    monkeypatch.setattr(tuner, "tune_machine", lambda **kwargs: {"settings": {}, "tuning_seconds": 0.0, "saved": False})
    p = call_tool("ventorum_tune_machine", {})
    assert p["status"] == "success" and "profile_path" not in p
    assert "saved=False" in p["executive_summary"] and "The system refused the profile file" in p["executive_summary"]
    monkeypatch.setattr(tuner, "tune_machine", lambda **kwargs: {"settings": {}, "tuning_seconds": 0.0})
    assert "saved=True" in call_tool("ventorum_tune_machine", {})["executive_summary"]
    summary = call_tool("ventorum_tune_machine", {"save": False})["executive_summary"]
    assert "saved=False" in summary and "refused" not in summary


def test_tune_tool_refuses_disabled_autotune(config_dir, monkeypatch):
    monkeypatch.setenv("VENTORUM_DISABLE_AUTOTUNE", "yes")
    monkeypatch.setattr(detector, "scan_hardware", lambda **kwargs: pytest.fail("The tuner started."))
    p = call_tool("ventorum_tune_machine", {})
    assert_error(p, "invalid_input", "VENTORUM_DISABLE_AUTOTUNE")
    assert not prof.profile_path().exists()
    assert not agent_tools._TUNE_LOCK.locked()
    assert not agent_tools._GATE_STATE["tuning"]


@pytest.mark.slow
def test_tune_tool_writes_a_profile_and_capabilities_see_it(config_dir, monkeypatch):
    from ventorum.hardware import tuner

    monkeypatch.setattr(tuner, "_CASES", {"small": (6, 2), "medium": (8, 2), "large": (10, 2)})
    monkeypatch.setattr(tuner, "_REPEATS", {"small": 1, "medium": 1, "large": 1})
    p = call_tool("ventorum_tune_machine", {"quick": True, "save": True})
    strict_json(p)
    assert p["status"] == "success", p
    assert (config_dir / prof.PROFILE_FILENAME).exists()
    assert set(p["kernels"]) == {"small", "medium"}
    assert p["tuning_seconds"] is not None and p["tuning_seconds"] >= 0
    c = call_tool("ventorum_machine_capabilities", {})
    assert c["status"] == "success"
    assert c["profile"]["status"] == "valid"
    assert c["profile"]["quick"] is True
    assert c["profile"]["created_utc"]


def test_second_tuning_call_is_refused(config_dir):
    agent_tools._TUNE_LOCK.acquire()
    try:
        p = call_tool("ventorum_tune_machine", {"quick": True, "save": False})
    finally:
        agent_tools._TUNE_LOCK.release()
    assert_error(p, "invalid_input", "a tuning run is in progress")


def test_tune_tool_passes_the_load_limits(config_dir, monkeypatch):
    seen = []

    def fake(**kwargs):
        seen.append(kwargs)
        limits = {"threads": kwargs["max_threads"] or 4, "no_gpu": kwargs["no_gpu"]}
        return {"settings": {}, "tuning_seconds": 0.0, "measurements": {"limits": limits}}

    monkeypatch.setattr(tuner, "tune_machine", fake)
    p = call_tool("ventorum_tune_machine", {"save": False, "max_threads": 2, "no_gpu": True})
    assert p["status"] == "success", p
    assert p["limits"] == {"threads": 2, "no_gpu": True}
    p = call_tool("ventorum_tune_machine", {"save": False})
    assert p["limits"] == {"threads": 4, "no_gpu": False}
    assert [(k["max_threads"], k["no_gpu"]) for k in seen] == [(2, True), (None, False)]
    for bad in (0, -1, 1.5, "2", True):
        assert_error(call_tool("ventorum_tune_machine", {"max_threads": bad}), "invalid_input", "max_threads")
    assert_error(call_tool("ventorum_tune_machine", {"no_gpu": "yes"}), "invalid_input", "no_gpu")
    assert len(seen) == 2


def test_tune_tool_refuses_non_boolean_inputs(config_dir):
    assert_error(call_tool("ventorum_tune_machine", {"quick": "yes"}), "invalid_input", "quick")
    assert_error(call_tool("ventorum_tune_machine", {"save": 1}), "invalid_input", "save")
    assert_error(call_tool("ventorum_tune_machine", {"speed": True}), "invalid_input", "speed")


def test_both_tools_are_listed_by_the_mcp_server():
    line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    reply = json.loads(handle_message(line))
    names = [t["name"] for t in reply["result"]["tools"]]
    assert "ventorum_machine_capabilities" in names
    assert "ventorum_tune_machine" in names
    by_name = {t["name"]: t for t in reply["result"]["tools"]}
    assert by_name["ventorum_machine_capabilities"]["inputSchema"]["additionalProperties"] is False
    tune = by_name["ventorum_tune_machine"]
    assert tune["inputSchema"]["additionalProperties"] is False
    assert set(tune["inputSchema"]["properties"]) == {"quick", "save", "max_threads", "no_gpu"}
    assert tune["inputSchema"]["properties"]["max_threads"] == {
        "type": "integer", "minimum": 1, "description": tune["inputSchema"]["properties"]["max_threads"]["description"]}
    strict_json(reply)


def test_profile_status_accepts_all_shared_schemas(config_dir):
    """_profile_status and active_profile share the same tuple of accepted schemas."""
    from ventorum.hardware.detector import get_machine_fingerprint

    fp = get_machine_fingerprint()
    assert hasattr(prof, "ACCEPTED_SCHEMAS")
    assert set(prof.ACCEPTED_SCHEMAS) == {2, 3, 4, prof.SCHEMA_VERSION}

    for schema_ver in prof.ACCEPTED_SCHEMAS:
        prof.save_profile({"schema": schema_ver, "fingerprint": fp, "created_utc": "2026-01-01T00:00:00Z", "quick": True})
        assert prof.active_profile() is not None
        status, _ = agent_tools._profile_status(fp)
        assert status["status"] == "valid", f"schema {schema_ver} returned {status}"

    prof.save_profile({"schema": 1, "fingerprint": fp, "created_utc": "2026-01-01T00:00:00Z"})
    assert prof.active_profile() is None
    status_old, _ = agent_tools._profile_status(fp)
    assert status_old["status"] == "old schema"


@pytest.mark.parametrize("loaded", [False, True])
def test_profile_status_tracks_the_process_until_reload(config_dir, loaded):
    fp = detector.get_machine_fingerprint()
    data = {"schema": prof.SCHEMA_VERSION, "fingerprint": fp, "ventorum_version": "0.1.0", "quick": True}
    path = prof.profile_path()
    if loaded:
        prof.save_profile(data)
        os.utime(path, (1_600_000_000, 1_600_000_000))
    active = prof.active_profile()
    # Another process writes a profile without resetting this process.
    path.write_text(json.dumps({**data, "ventorum_version": "0.2.0", "quick": False}), encoding="utf-8")
    p = call_tool("ventorum_machine_capabilities", {})
    assert p["profile"]["status"] == ("valid" if loaded else "none")
    assert "newer" in p["advice"] and "restart" in p["advice"].lower()
    assert prof.active_profile() is active
    if loaded:
        assert p["profile"]["ventorum_version"] == "0.1.0"
        assert p["profile"]["quick"] is True
    prof.reset_profile_cache()
    status, advice = agent_tools._profile_status(fp)
    assert status["status"] == "valid" and status["ventorum_version"] == "0.2.0"
    assert status["quick"] is False and "newer" not in advice

