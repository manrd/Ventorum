# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Storage of Tenuon parity records in ``tenuon_parity.json`` without a machine profile.

The machine profile holds the Tenuon parity records when one is active for
this machine. Without an active profile the records live in their own small
file in the Ventorum configuration folder (the folder of the machine profile).
The file has one entry per backend (``"cpu"`` and ``"gpu"``). Each entry is
keyed by the Tenuon version, the capability key, the machine fingerprint, the
Ventorum version and the version number of the parity check suite of the
backend; the GPU entry also stores the GPU name. Thus a Ventorum update or a
changed check suite makes a saved ok or failed record stale, and an entry
without these keys (from an older Ventorum) is stale too.

The memory of a process holds the record of its last check of each backend.
This record is newer than the machine profile and the file that the process
loaded, also when its write failed, so it is the first one that applies.

The file is read once at the first Tenuon selection of a process. A missing,
stale or unreadable file gives no record. The file is written atomically with
a temporary file and a rename. If the configuration folder does not exist,
the write creates it for this file only: it never writes a machine profile,
so ``details["dispatch"]["profile"]`` stays False for users without a
profile. If the folder cannot be created or the file cannot be written,
Ventorum warns once and keeps the record in memory for the process.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import warnings
from pathlib import Path
from typing import Any

#: Name of the parity record file in the Ventorum configuration folder.
PARITY_FILENAME = "tenuon_parity.json"
#: Schema number of the parity record file.
SCHEMA = 1

#: One Tenuon parity check (CPU or GPU) runs at a time in a process. A thread
#: that waits for the lock uses the new record. A check uses the numpy
#: reference kernels in its own thread only, so a solve of another thread that
#: does not need the record runs on, with its own kernels.
check_lock = threading.RLock()

_lock = threading.Lock()
_file_cache: dict[str, dict[str, Any]] = {}
_fp_cache: dict[str, str] = {}
_memory: dict[str, dict[str, dict[str, Any]]] = {}
_warned_paths: set[str] = set()


def parity_file_path() -> Path:
    """Return the path of ``tenuon_parity.json`` in the Ventorum configuration folder."""
    from ventorum.hardware import profile

    return profile.config_dir() / PARITY_FILENAME


def capability_key(capabilities: Any) -> str:
    """Return a short stable key of a Tenuon capability set.

    Parameters
    ----------
    capabilities : dict or None
        Capability dictionary of the installed Tenuon build [-].

    Returns
    -------
    str
        The first 16 hexadecimal digits of the SHA-1 hash of the capability
        dictionary in sorted JSON order.
    """
    payload = capabilities if isinstance(capabilities, dict) else {}
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def ventorum_version() -> str:
    """Return the version of the running Ventorum package, a key of every parity record."""
    import ventorum

    return str(getattr(ventorum, "__version__", "unknown"))


def utc_date() -> str:
    """Return the current UTC date and time in ISO 8601 form, the date of a new parity record.

    Example: ``"2026-12-21T22:40:03Z"``.
    """
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def machine_fingerprint() -> str:
    """Return the machine fingerprint, cached for the current parity file path."""
    path = str(parity_file_path())
    with _lock:
        cached = _fp_cache.get(path)
    if cached is not None:
        return cached
    from ventorum.hardware.detector import get_machine_fingerprint

    value = get_machine_fingerprint()
    with _lock:
        _fp_cache.setdefault(path, value)
        return _fp_cache[path]


def _parse_file(path: Path) -> dict[str, Any]:
    """Return the content of the parity file *path* as it is on disk; an empty dict when unusable."""
    from ventorum.hardware import profile

    try:
        # As for the profile: a process that replaces the file must not hide its entries.
        parsed = json.loads(profile._read_text(path))
    except (OSError, ValueError):
        parsed = None
    if isinstance(parsed, dict) and parsed.get("schema") == SCHEMA:
        return parsed
    return {}


def _read_file_locked(key: str, path: Path) -> dict[str, Any]:
    """Return the parsed parity file *path*, cached for the process (caller holds the lock)."""
    cached = _file_cache.get(key)
    if cached is not None:
        return cached
    data = _parse_file(path)
    _file_cache[key] = data
    return data


def _entry_matches(entry: Any, version: Any, cap_key: Any, fingerprint: str, gpu: Any, check_suite: Any) -> bool:
    """Return True when *entry* is a record entry with the current keys."""
    if not isinstance(entry, dict) or not isinstance(entry.get("record"), dict):
        return False
    if entry.get("version") != version:
        return False
    if entry.get("capability_key") != cap_key:
        return False
    if entry.get("fingerprint") != fingerprint:
        return False
    if entry.get("ventorum_version") != ventorum_version():
        return False
    if entry.get("check_suite") != check_suite:
        return False
    if gpu is not None or "gpu" in entry:
        return entry.get("gpu") == gpu
    return True


def in_memory(backend: str) -> bool:
    """Return True when a check of this process left a parity record of *backend* in its memory."""
    key = str(parity_file_path())
    with _lock:
        return backend in _memory.get(key, {})


def load_entry(backend: str, version: Any, cap_key: Any, *, check_suite: int,
               gpu: Any = None, memory_only: bool = False) -> dict[str, Any] | None:
    """Return the matching parity record of *backend*, or None.

    The in-memory entry of this process is checked first (the record of its
    last check). Then the parsed ``tenuon_parity.json`` is checked; the file is
    read once per process. A missing, stale or unreadable file gives None. An
    entry of another Ventorum version or check suite, or an entry without
    these keys, is stale.

    Parameters
    ----------
    backend : {"cpu", "gpu"}
        Backend of the record.
    version : str or None
        Tenuon version string of the installed build.
    cap_key : str or None
        Capability key of the backend probe (CPU) or of the capability set (GPU).
    check_suite : int
        Version number of the parity check suite of the backend.
    gpu : str or None, optional
        GPU name of the GPU entry. None for the CPU entry.
    memory_only : bool, optional
        If True, do not read the file: only the record of the last check of
        this process counts. Default False.

    Returns
    -------
    dict or None
        The stored parity record, or None when there is no matching record.
    """
    path = parity_file_path()
    key = str(path)
    with _lock:
        entry = _memory.get(key, {}).get(backend)
        if entry is None and not memory_only:
            data = _read_file_locked(key, path)
            entry = data.get(backend)
    if not isinstance(entry, dict):
        return None
    fingerprint = machine_fingerprint()
    with _lock:
        if not _entry_matches(entry, version, cap_key, fingerprint, gpu if backend == "gpu" else None, check_suite):
            return None
        return entry["record"]


def entry_place(backend: str, record: Any) -> str:
    """Return where the parity record *record* of *backend* is: ``"file"`` or ``"memory"``.

    ``"file"`` means that ``tenuon_parity.json`` holds this record. A record
    whose write failed is only in the memory of this process, also when the
    file exists (for example with the entry of the other backend).
    """
    path = parity_file_path()
    with _lock:
        entry = _read_file_locked(str(path), path).get(backend)
    return "file" if isinstance(entry, dict) and entry.get("record") == record else "memory"


def place_text(where: str) -> tuple[str, str]:
    """Return (place of a failed record, how to check again) for a refusal text.

    A process keeps its failed record in memory. A deleted file or a new
    tuner run therefore helps a new process only.

    Parameters
    ----------
    where : {"file", "profile", "memory"}
        Place of the record: ``tenuon_parity.json``, the active machine
        profile, or only the memory of this process.
    """
    from ventorum.hardware import profile

    if where == "file":
        path = parity_file_path()
        return f"in {path}", f"run ventorum-tune or delete {path}, then start a new process"
    if where == "profile":
        return (f"in the machine profile {profile.profile_path()}",
                "run ventorum-tune (it replaces the record in the machine profile), then start a new process")
    return ("in the memory of this process",
            "start a new process (ventorum-tune also runs the check again and saves the record in the machine profile)")


def remember_entry(backend: str, entry: dict[str, Any]) -> None:
    """Keep *entry* in memory for this process under the current parity file path."""
    key = str(parity_file_path())
    with _lock:
        _memory.setdefault(key, {})[backend] = entry


def save_entry(backend: str, entry: dict[str, Any]) -> bool:
    """Write *entry* under *backend* in ``tenuon_parity.json`` and return True on success.

    The write reads the file again from disk and merges the other backend
    entry, so an entry that another process wrote after the first read of
    this process stays. It uses a temporary file in the same folder followed
    by ``os.replace``. A missing
    configuration folder is created first (for this file only; no machine
    profile is written). The temporary file is opened once with a unique
    name: a folder that refuses new files (``PermissionError``) is a failed
    write at once, with no new try under another name. The entry is kept in
    memory even when the folder cannot be created or the write fails. A
    failed write warns once per path and never raises.

    Parameters
    ----------
    backend : {"cpu", "gpu"}
        Backend of the record.
    entry : dict
        Entry with the keys ``version``, ``capability_key``, ``fingerprint``,
        ``ventorum_version``, ``check_suite``, ``record`` and, for the GPU,
        ``gpu``.

    Returns
    -------
    bool
        True when the file was written.
    """
    from ventorum.hardware import profile

    path = parity_file_path()
    key = str(path)
    parent = path.parent
    failed: OSError | Exception | None = None
    with _lock:
        if not isinstance(entry, dict) or not isinstance(entry.get("record"), dict):
            failed = ValueError("invalid parity record entry")
            ok = False
        else:
            _memory.setdefault(key, {})[backend] = entry
            data = _parse_file(path)
            merged = dict(data)
            merged["schema"] = SCHEMA
            merged[backend] = entry
            try:
                text = json.dumps(merged, indent=2, sort_keys=True)
                parent.mkdir(parents=True, exist_ok=True)
                profile._write_text_atomic(path, text)
                _file_cache[key] = merged
                ok = True
            except (OSError, TypeError, ValueError) as exc:
                failed = exc
                ok = False
    if failed is not None:
        warn_write_failed(path, failed)
    return ok


def remove_entries(backends) -> bool:
    """Remove the entries of *backends* from ``tenuon_parity.json`` and from the memory of this process.

    A tuner run that saves a profile calls this for each backend that it
    measured again: the new record is in the profile, and the older entry of
    the file must not apply again when the profile is ignored
    (``VENTORUM_DISABLE_AUTOTUNE``) or deleted. The file is read again from
    disk first, so an entry that another process wrote stays. When no backend
    entry stays, the file is deleted. A failed write warns once per path and
    never raises.

    Parameters
    ----------
    backends : iterable of {"cpu", "gpu"}
        Backends of the entries to remove.

    Returns
    -------
    bool
        True when the file holds none of these entries now.
    """
    from ventorum.hardware import profile

    names = set(backends)
    path = parity_file_path()
    key = str(path)
    failed: OSError | None = None
    with _lock:
        memory = _memory.get(key)
        if memory is not None:
            for name in names:
                memory.pop(name, None)
        data = _parse_file(path)
        if not names & set(data):
            _file_cache[key] = data
            return True
        rest = {name: value for name, value in data.items() if name not in names}
        try:
            if set(rest) <= {"schema"}:
                path.unlink(missing_ok=True)
                rest = {}
            else:
                profile._write_text_atomic(path, json.dumps(rest, indent=2, sort_keys=True))
            _file_cache[key] = rest
            ok = True
        except OSError as exc:
            failed = exc
            ok = False
    if failed is not None:
        warn_write_failed(path, failed)
    return ok


def warn_write_failed(path: Path | str, exc: BaseException) -> None:
    """Warn once per *path* that the Tenuon parity record could not be written."""
    key = str(path)
    with _lock:
        if key in _warned_paths:
            return
        _warned_paths.add(key)
    warnings.warn(
        f"Ventorum cannot write the Tenuon parity record to {path} ({type(exc).__name__}: {exc}). "
        "The record stays in memory for this process.",
        RuntimeWarning,
        stacklevel=3,
    )


def reset_cache() -> None:
    """Forget the parsed parity file, the cached fingerprint and the in-memory entries."""
    with _lock:
        _file_cache.clear()
        _fp_cache.clear()
        _memory.clear()
