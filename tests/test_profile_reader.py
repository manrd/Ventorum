# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the profile reader while another process replaces the file.

A process loads the machine profile once. When it misses the file in the
moment of a replacement, it uses the built-in defaults until it ends.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ventorum.hardware import detector, profile
from ventorum.utils import tenuon_parity_store as store


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    profile.reset_profile_cache()
    yield tmp_path
    profile.reset_profile_cache()


@pytest.fixture
def refused_reads(monkeypatch):
    """Let the next reads of a text file fail; return the plan (errors of the next reads) and the log of the pauses."""
    plan, pauses = [], []
    real = Path.read_text

    def read_text(self, *args, **kwargs):
        if plan:
            error = plan.pop(0)
            if error is not None:
                raise error
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(profile, "_RETRY_REFUSED_READS", True)
    monkeypatch.setattr(profile.time, "sleep", pauses.append)
    return plan, pauses


def _saved(data=None):
    data = data or {"schema": profile.SCHEMA_VERSION, "fingerprint": "test-fingerprint",
                    "settings": {"gpu": {"precision": "float64"}}, "measurements": {}}
    profile.save_profile(data)
    return data


def test_the_reader_tries_again_after_a_refused_read(config_dir, refused_reads):
    """Windows refuses the read while another process replaces the file: the process still gets its profile."""
    plan, pauses = refused_reads
    data = _saved()
    for refusals in range(1, len(profile._READ_PAUSES) + 1):
        plan[:] = [PermissionError(13, "Permission denied")] * refusals
        pauses.clear()
        assert profile.read_profile() == data
        assert pauses == list(profile._READ_PAUSES[:refusals])
    # The profile of the process is this one, not the built-in defaults.
    profile.reset_profile_cache()
    plan[:] = [PermissionError(13, "Permission denied")] * 2
    assert profile.active_profile() == data
    assert profile.tuned_setting("gpu", "precision") == "float64"
    # The file of the parity records has the same reader.
    entry = {"record": {"parity_ok": True}}
    assert store.save_entry("cpu", entry) is True
    plan[:] = [PermissionError(13, "Permission denied")] * 3
    assert store._parse_file(store.parity_file_path())["cpu"] == entry


def test_the_reader_ends_after_a_short_time(config_dir, refused_reads):
    """A profile that the user cannot read gives None after a bounded time, with the defaults and no error."""
    plan, pauses = refused_reads
    _saved()
    plan[:] = [PermissionError(13, "Permission denied")] * 100
    assert profile.read_profile() is None
    assert pauses == list(profile._READ_PAUSES) and sum(pauses) <= 0.1
    assert len(plan) == 100 - len(profile._READ_PAUSES) - 1


def test_only_a_refused_read_on_windows_is_tried_again(config_dir, refused_reads, monkeypatch):
    """A missing file, a broken file and a refused read of another system give None at once."""
    plan, pauses = refused_reads
    assert profile.read_profile() is None  # no file
    (config_dir / profile.PROFILE_FILENAME).write_text("{not json", encoding="utf-8")
    assert profile.read_profile() is None
    _saved()
    plan[:] = [IsADirectoryError(21, "Is a directory")]
    assert profile.read_profile() is None
    # Another system gives the old or the new file during a replacement: a refused read is a missing permission there.
    monkeypatch.setattr(profile, "_RETRY_REFUSED_READS", False)
    plan[:] = [PermissionError(13, "Permission denied"), None]
    assert profile.read_profile() is None
    assert pauses == []


def test_the_reader_does_not_miss_a_profile_that_another_process_replaces(config_dir):
    """Two real processes: the second one replaces the profile all the time; no read of this process misses it."""
    data = _saved()
    data["settings"]["padding"] = ["x" * 80] * 200
    (config_dir / "data.json").write_text(json.dumps(data), encoding="utf-8")
    stop = config_dir / "stop"
    code = ("import json, os, sys, time\n"
            "from pathlib import Path\n"
            "from ventorum.hardware import profile\n"
            "folder = Path(sys.argv[1])\n"
            "data = json.loads((folder / 'data.json').read_text(encoding='utf-8'))\n"
            "count, end = 0, time.monotonic() + 60.0\n"
            "while not (folder / 'stop').exists() and time.monotonic() < end:\n"
            "    try:\n"
            "        profile.save_profile(data)\n"
            "        count += 1\n"
            "    except OSError:\n"
            "        pass\n"
            "    (folder / 'ready').touch()\n"
            "    time.sleep(0.002)\n"
            "print(count)\n")
    root = Path(profile.__file__).resolve().parents[2]
    writer = subprocess.Popen([sys.executable, "-c", code, str(config_dir)], stdout=subprocess.PIPE, text=True,
                              env={**os.environ, "PYTHONPATH": str(root)})
    try:
        limit = time.monotonic() + 60.0
        while not (config_dir / "ready").exists():
            assert writer.poll() is None and time.monotonic() < limit, "the writer did not start"
            time.sleep(0.01)
        missed = sum(profile.read_profile() is None for _ in range(1500))
    finally:
        stop.touch()
        out = writer.communicate(timeout=60)[0]
    assert int(out) >= 5, "the writer replaced the file too seldom"
    assert missed == 0
