# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Writer of the disk cache of section polars: one attempt, atomic replace, no temporary file left."""

import errno
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ventorum.aero.polar_cache import PolarCache, _polar_to_dict
from ventorum.core.datatypes import TabulatedAirfoil

REPO = Path(__file__).resolve().parents[1]
#: Access rule (write data or add a file) of Windows for all users: the well-known identifier of "Everyone".
EVERYONE = "*S-1-1-0"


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
def denied(tmp_path):
    """Return a folder that denies a new file: an access rule on Windows, the mode bits elsewhere."""
    folder = tmp_path / "denied"
    folder.mkdir()
    if os.name == "nt":
        subprocess.run(["icacls", str(folder), "/deny", f"{EVERYONE}:(WD)"], check=True, capture_output=True)
    else:
        folder.chmod(0o555)
    try:
        try:
            (folder / "probe").write_text("x")
        except PermissionError:
            pass
        else:
            pytest.skip("This account can write in a folder that denies writes.")
        yield folder
    finally:
        if os.name == "nt":
            subprocess.run(["icacls", str(folder), "/remove:d", EVERYONE], check=True, capture_output=True)
        else:
            folder.chmod(0o755)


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
    # The same text for each entry: Python then shows it once.
    assert len({str(w.message) for w in caught}) == 1 and str(denied) in str(caught[0].message)
    assert _entries(denied) == []
    assert cache.get({"key": 1}) is None


def test_polar_source_returns_the_polar_when_the_folder_denies_writes(denied):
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
