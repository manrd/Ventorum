# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for the hardware fields used by the machine fingerprint."""

from __future__ import annotations

import hashlib
import json

import pytest

from ventorum.hardware import detector, profile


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
    monkeypatch.setattr(detector, "_detect_gpu_capabilities", lambda: {"name": None})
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
    monkeypatch.setattr(detector, "_detect_gpu_capabilities", lambda: gpu)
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
    monkeypatch.setattr(detector, "_detect_gpu_capabilities", lambda: {"name": None})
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
