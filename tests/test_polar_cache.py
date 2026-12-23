# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Writer of the disk cache of section polars: one attempt, atomic replace, no temporary file left."""

import errno
import json
import os
import stat
import subprocess
import sys
import threading
import warnings
from pathlib import Path

import numpy as np
import pytest

from ventorum.aero.polar_cache import PolarCache, _polar_to_dict
from ventorum.core.datatypes import TabulatedAirfoil

REPO = Path(__file__).resolve().parents[1]


def _polar(shift=0.0):
    a = np.radians(np.arange(-4.0, 9.0, 2.0))
    return TabulatedAirfoil(name="section", alpha=a, Cl_data=2 * np.pi * a + shift, Cd_data=0.01 + 0 * a, Cm_data=0 * a, Re=1e6)


def _entries(folder):
    return sorted(p.name for p in Path(folder).iterdir())


@pytest.fixture
def opened(monkeypatch):
    """Record the temporary files that the writer tries to open. Stop a writer that tries again and again."""
    names = []
    real = os.open

    def counted(path, flags, *args, **kwargs):
        if str(path).endswith(".tmp"):
            names.append(Path(path))
            if len(names) > 5:
                pytest.fail("The writer repeats the open of a temporary file.")
        return real(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", counted)
    return names


@pytest.fixture
def denied(tmp_path, deny_file_creation):
    """Return a folder that denies a new file and a new folder (a real access rule, or the mode bits)."""
    folder = tmp_path / "denied"
    folder.mkdir()
    return deny_file_creation(folder)


def test_folder_that_denies_writes_gives_one_attempt_and_a_warning(denied, opened):
    """The polar stays usable when the folder denies writes.

    Regression: on Windows the writer took the permission error for a name
    collision and tried again without end. The error then ended the run.
    """
    cache = PolarCache(denied)
    with pytest.warns(UserWarning, match="Could not write polar cache entry") as caught:
        cache.put({"key": 1}, _polar())
        cache.put({"key": 2}, _polar())
    assert len(opened) == 2
    message, = [str(w.message) for w in caught]
    assert str(denied) in message and "The polar is not saved, and the next run solves it again." in message
    assert _entries(denied) == []
    assert cache.get({"key": 1}) is None


def test_a_process_gives_one_warning_for_each_folder_and_kind_of_failure(denied, tmp_path, monkeypatch):
    """Regression: the solvers use ``warnings.catch_warnings``, and Python then forgets the shown warnings.

    A run with many polars gave the same text again and again.
    """
    def messages(cache, count):
        out = []
        for key in range(count):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                cache.put({"key": key}, _polar())
            out += [str(w.message) for w in caught]
        return out

    text, = messages(PolarCache(denied), 4)
    assert text.endswith("Later failures of this kind in this folder give no warning.")
    assert messages(PolarCache(denied), 1) == []

    def refused(*args):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", refused)
    other, = messages(PolarCache(tmp_path / "other"), 2)
    assert "Could not replace" in other and str(tmp_path / "other") in other


@pytest.mark.parametrize("access_rule", [False, True], ids=["below a file", "in a folder that denies it"])
def test_cache_folder_that_cannot_be_made_gives_a_warning_and_the_polar(tmp_path, monkeypatch, request, access_rule):
    """The default sources work when the system refuses the cache folder, for example in a read-only home folder.

    Regression: the constructor of the cache raised the error, so these calls gave no polar.
    """
    from ventorum.aero.polar_source import XfoilPolarSource
    from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource

    if access_rule:
        parent = request.getfixturevalue("denied")
        try:
            (parent / "probe").mkdir()
        except PermissionError:
            pass
        else:
            (parent / "probe").rmdir()
            pytest.skip("this account can make a folder there (the restore privilege of an administrator session)")
    else:
        parent = tmp_path / "file"
        parent.write_text("")
    monkeypatch.setenv("VENTORUM_CACHE", str(parent / "new"))
    cache = PolarCache()
    assert cache.directory == parent / "new" / "polars" and not cache.directory.exists()
    assert cache.get({"key": 1}) is None and cache.clear() == 0
    XfoilPolarSource()
    want = Ventorum2DPolarSource(cache=False, n_panels=80).polar("NACA 0012", 1e6, [0.0, 2.0])
    with pytest.warns(UserWarning, match="Could not write polar cache entry"):
        got = Ventorum2DPolarSource(n_panels=80).polar("NACA 0012", 1e6, [0.0, 2.0])
    np.testing.assert_array_equal(got.Cl_data, want.Cl_data)
    assert not cache.directory.exists()


def test_polar_source_returns_the_polar_when_the_folder_denies_writes(denied, opened):
    """A solve with a cache that cannot be written gives the same polar as a solve without a cache."""
    from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource

    want = Ventorum2DPolarSource(cache=False, n_panels=80).polar("NACA 0012", 1e6, [0.0, 2.0])
    with pytest.warns(UserWarning, match="Could not write polar cache entry"):
        got = Ventorum2DPolarSource(cache=PolarCache(denied), n_panels=80).polar("NACA 0012", 1e6, [0.0, 2.0])
    np.testing.assert_array_equal(got.Cl_data, want.Cl_data)
    np.testing.assert_array_equal(got.Cd_data, want.Cd_data)


def test_temporary_name_is_unique_short_and_in_the_cache_folder(tmp_path, opened):
    """The replace is atomic only in one folder. The name is not longer than the name of the entry."""
    cache = PolarCache(tmp_path)
    for _ in range(3):
        path = cache.put({"key": 1}, _polar())
    assert len(opened) == len(set(opened)) == 3
    assert {p.parent for p in opened} == {tmp_path}
    assert all(len(p.name) <= len(path.name) for p in opened)
    assert _entries(tmp_path) == [path.name]


def test_long_folder_path_that_holds_the_entry_also_holds_the_temporary_file(tmp_path):
    """Regression: the temporary name was longer than the entry, so a long folder path refused each write.

    Windows without the long-path setting accepts 259 characters.
    """
    pad = 259 - len("/" + "0" * 64 + ".json") - len(str(tmp_path)) - 1
    if pad < 1:
        pytest.skip("The test folder is too long.")
    folder = tmp_path / ("x" * min(pad, 200))
    cache = PolarCache(folder)
    path = cache.put({"key": 1}, _polar())
    assert _entries(folder) == [path.name]
    np.testing.assert_array_equal(cache.get({"key": 1}).Cl_data, _polar().Cl_data)


def test_entry_keeps_its_bytes(tmp_path):
    """The file is the same text as before, with the line ends of the platform."""
    path = PolarCache(tmp_path).put({"key": 1}, _polar())
    text = json.dumps(_polar_to_dict(_polar()), indent=2)
    assert path.read_bytes() == text.replace("\n", os.linesep).encode("utf-8")


@pytest.mark.parametrize("error", [OSError(errno.ENOSPC, "No space left on device"), KeyboardInterrupt()])
def test_failed_write_leaves_no_temporary_file(tmp_path, monkeypatch, error):
    """The former entry stays and the temporary file goes. An interrupt goes to the caller, a full disk gives a warning."""
    cache = PolarCache(tmp_path)
    path = cache.put({"key": 1}, _polar())
    before = path.read_bytes()
    real = os.fdopen

    def broken(fd, *args, **kwargs):
        handle = real(fd, *args, **kwargs)
        handle.write("{")

        def fail(text):
            raise error

        handle.write = fail
        return handle

    monkeypatch.setattr(os, "fdopen", broken)
    disk = isinstance(error, OSError)
    with (pytest.warns(UserWarning, match="No space left on device") if disk else pytest.raises(type(error))):
        cache.put({"key": 1}, _polar(0.1))
    monkeypatch.undo()
    assert path.read_bytes() == before
    assert _entries(tmp_path) == [path.name]


@pytest.mark.parametrize("entry", [False, True])
def test_the_warning_says_what_stays(tmp_path, monkeypatch, entry):
    """Regression: the text promised a new solve also when a good entry with the same key was on the disk.

    On Windows this occurs when two runs write the same polar at the same time.
    """
    def refused(*args):
        raise PermissionError(errno.EACCES, "Permission denied")

    cache = PolarCache(tmp_path)
    if entry:
        cache.put({"key": 1}, _polar())
    monkeypatch.setattr(os, "replace", refused)
    with pytest.warns(UserWarning, match="Could not replace polar cache entry") as caught:
        cache.put({"key": 1}, _polar())
    text = str(caught[0].message)
    assert ("The former entry stays." in text) is entry
    assert ("the next run solves it again" in text) is not entry
    assert (cache.get({"key": 1}) is not None) is entry


def test_the_writer_does_not_use_a_file_that_exists(tmp_path, monkeypatch):
    """The open is exclusive: a file with the temporary name belongs to another writer."""
    monkeypatch.setattr(os, "urandom", lambda size: bytes(size))
    other = tmp_path / f"{os.getpid():x}-{threading.get_ident():x}-{'0' * 8}.tmp"
    other.write_text("another writer")
    with pytest.warns(UserWarning, match="Could not write polar cache entry"):
        PolarCache(tmp_path).put({"key": 1}, _polar())
    assert _entries(tmp_path) == [other.name] and other.read_text() == "another writer"


def test_temporary_file_that_cannot_be_removed(tmp_path, monkeypatch):
    """The error of the removal does not reach the caller. ``clear`` removes the file later."""
    def refused(*args):
        raise PermissionError(errno.EACCES, "Permission denied")

    cache = PolarCache(tmp_path)
    monkeypatch.setattr(os, "replace", refused)
    monkeypatch.setattr(os, "unlink", refused)
    with pytest.warns(UserWarning, match="Could not replace polar cache entry"):
        cache.put({"key": 1}, _polar())
    monkeypatch.undo()
    name, = _entries(tmp_path)
    assert name.endswith(".tmp")
    assert cache.clear() == 0 and _entries(tmp_path) == []


def test_clear_removes_the_entries_and_the_temporary_files(tmp_path):
    """A process that stops during a write leaves its temporary file. Other files of the folder stay."""
    cache = PolarCache(tmp_path)
    first, _ = (cache.put({"key": key}, _polar()) for key in (1, 2))
    (tmp_path / "1a2c-1f40-0011aabb.tmp").write_text("{")
    (tmp_path / f"{first.stem}.k3_x9ab2.tmp").write_text("{")  # the name of the former writer
    (tmp_path / "notes.tmp").write_text("a file of the user")
    assert cache.clear() == 2
    assert _entries(tmp_path) == ["notes.tmp"]


def test_clear_leaves_a_temporary_file_in_use(tmp_path):
    """Windows refuses to remove a file that a writer has open. ``clear`` then gives no error."""
    path = tmp_path / "1a2c-1f40-0011aabb.tmp"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT)
    try:
        assert PolarCache(tmp_path).clear() == 0
        assert path.exists() is (os.name == "nt")
    finally:
        os.close(fd)


def test_read_only_entry(tmp_path):
    """Windows refuses to replace a read-only entry: the warning says so and the entry stays."""
    cache = PolarCache(tmp_path)
    path = cache.put({"key": 1}, _polar())
    before = path.read_bytes()
    path.chmod(stat.S_IREAD)
    try:
        if os.name == "nt":
            with pytest.warns(UserWarning, match="Could not replace polar cache entry"):
                assert cache.put({"key": 1}, _polar(0.1)) == path
            assert path.read_bytes() == before
        else:
            # The rule of the folder applies, not the mode bits of the entry.
            assert cache.put({"key": 1}, _polar(0.1)) == path
            assert path.read_bytes() != before
    finally:
        path.chmod(stat.S_IREAD | stat.S_IWRITE)
    assert _entries(tmp_path) == [path.name]


_WRITER = """
import sys, warnings
import numpy as np
from ventorum.aero.polar_cache import PolarCache
from ventorum.core.datatypes import TabulatedAirfoil

warnings.simplefilter("ignore")
cache = PolarCache(sys.argv[1])
a = np.radians(np.arange(-90.0, 90.5, 0.5))
polar = TabulatedAirfoil(name="section", alpha=a, Cl_data=np.sin(2 * a), Cd_data=0.01 + 0 * a, Cm_data=0 * a, Re=1e6)
print("ready", flush=True)
sys.stdin.readline()
for _ in range(150):
    cache.put({"key": 1}, polar)
    hit = cache.get({"key": 1})
    # A reader sees no entry or a complete entry.
    assert hit is None or np.array_equal(hit.Cl_data, polar.Cl_data)
"""


@pytest.mark.slow
def test_two_processes_write_the_same_entry(tmp_path):
    """Both processes finish, the entry is complete and no temporary file stays."""
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    writers = [subprocess.Popen([sys.executable, "-c", _WRITER, str(tmp_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, env=env) for _ in range(2)]
    for w in writers:
        assert w.stdout.readline().strip() == "ready"
    for w in writers:
        w.stdin.write("\n")
        w.stdin.flush()
    for w in writers:
        _, err = w.communicate(timeout=120)
        assert w.returncode == 0, err
    names = _entries(tmp_path)
    assert len(names) == 1 and names[0].endswith(".json")
    assert len(PolarCache(tmp_path).get({"key": 1}).alpha) == 361
