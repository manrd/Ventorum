# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The one writer of small text files: one attempt, a temporary file in the same folder and an atomic rename."""

import errno
import os
import re
import threading

import pytest

from ventorum.utils.files import write_text_atomic


@pytest.fixture
def opened(monkeypatch):
    """Record the files that the writer opens. Stop a writer that tries again and again."""
    names = []
    real = os.open

    def counted(path, flags, *args, **kwargs):
        if str(path).endswith(".tmp"):
            names.append(os.fspath(path))
            if len(names) > 5:
                pytest.fail("The writer repeats the open of a temporary file.")
        return real(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", counted)
    return names


def _names(folder):
    return sorted(p.name for p in folder.iterdir())


def test_the_three_writers_use_one_function():
    """The machine profile, the record file of the parity checks and the polar cache have the same writer."""
    from ventorum.aero import polar_cache
    from ventorum.hardware import profile
    from ventorum.utils import tenuon_parity_store

    for module in (profile, tenuon_parity_store, polar_cache):
        assert module.write_text_atomic is write_text_atomic


def test_each_write_has_its_own_temporary_file_in_the_folder(tmp_path, opened):
    target = tmp_path / "data.json"
    for text in ("one\n", "two\n", "gr\u00f6\u00dfer\n"):
        write_text_atomic(target, text)
        assert target.read_bytes() == text.replace("\n", os.linesep).encode("utf-8")
    assert len(opened) == len(set(opened)) == 3
    for name in opened:
        assert os.path.dirname(name) == str(tmp_path)
        assert re.fullmatch(rf"{os.getpid():x}-{threading.get_ident():x}-[0-9a-f]{{8}}\.tmp", os.path.basename(name))
    assert _names(tmp_path) == ["data.json"]


def test_a_refused_open_goes_to_the_caller_at_once(tmp_path, opened, deny_file_creation):
    """A folder that denies new files. ``tempfile`` tries other names without end there on Windows."""
    target = tmp_path / "data.json"
    write_text_atomic(target, "one")
    deny_file_creation(tmp_path)
    opened.clear()  # the fixture tried a file too
    with pytest.raises(PermissionError) as caught:
        write_text_atomic(target, "two")
    assert len(opened) == 1 and caught.value.failed_step == "write"
    assert target.read_text() == "one" and _names(tmp_path) == ["data.json"]


@pytest.mark.parametrize("step", ["write", "replace"])
@pytest.mark.parametrize("error", [OSError(errno.ENOSPC, "No space left on device"), KeyboardInterrupt()])
def test_a_failed_step_keeps_the_former_file_and_removes_the_temporary_file(tmp_path, monkeypatch, step, error):
    target = tmp_path / "data.json"
    write_text_atomic(target, "one")
    real = os.fdopen

    def fail(*args):
        raise error

    def broken(fd, *args, **kwargs):
        handle = real(fd, *args, **kwargs)
        handle.write("part")
        handle.write = fail
        return handle

    monkeypatch.setattr(os, *(("fdopen", broken) if step == "write" else ("replace", fail)))
    with pytest.raises(type(error)) as caught:
        write_text_atomic(target, "two")
    monkeypatch.undo()
    if isinstance(error, OSError):
        assert caught.value is error and error.failed_step == step
    assert target.read_text() == "one" and _names(tmp_path) == ["data.json"]


def test_a_missing_folder_is_an_error(tmp_path):
    """The caller makes the folder when it needs one."""
    with pytest.raises(FileNotFoundError):
        write_text_atomic(tmp_path / "missing" / "data.json", "one")
