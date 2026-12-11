# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for the hardware fields used by the machine fingerprint."""

from __future__ import annotations

import pytest

from ventorum.hardware import detector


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
    monkeypatch.setattr(detector, "_detect_gpu_capabilities", unused)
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
