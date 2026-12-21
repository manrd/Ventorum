# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Storage of Tenuon parity records in ``tenuon_parity.json`` without a machine profile.

The machine profile holds the Tenuon parity records when one is active for
this machine. Without an active profile the records live in their own small
file in the Ventorum configuration folder (the folder of the machine profile).
The file has one entry per backend (``"cpu"`` and ``"gpu"``). Each entry is
keyed by the Tenuon version, the capability key and the machine fingerprint;
the GPU entry also stores the GPU name.

The file is read once at the first Tenuon selection of a process. A missing,
stale or unreadable file gives no record. The file is written atomically with
a temporary file and a rename. If the file cannot be written, Ventorum warns
once and keeps the record in memory for the process.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import warnings
from pathlib import Path
from typing import Any

#: Name of the parity record file in the Ventorum configuration folder.
PARITY_FILENAME = "tenuon_parity.json"
#: Schema number of the parity record file.
SCHEMA = 1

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


def _read_file_locked(key: str, path: Path) -> dict[str, Any]:
    """Return the parsed parity file *path*, cached for the process (caller holds the lock)."""
    cached = _file_cache.get(key)
    if cached is not None:
        return cached
    data: dict[str, Any] = {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        parsed = None
    if isinstance(parsed, dict) and parsed.get("schema") == SCHEMA:
        data = parsed
    _file_cache[key] = data
    return data


def _entry_matches(entry: Any, version: Any, cap_key: Any, fingerprint: str, gpu: Any) -> bool:
    """Return True when *entry* is a record entry with the current keys."""
    if not isinstance(entry, dict) or not isinstance(entry.get("record"), dict):
        return False
    if entry.get("version") != version:
        return False
    if entry.get("capability_key") != cap_key:
        return False
    if entry.get("fingerprint") != fingerprint:
        return False
    if gpu is not None or "gpu" in entry:
        return entry.get("gpu") == gpu
    return True


def load_entry(backend: str, version: Any, cap_key: Any, *, gpu: Any = None) -> dict[str, Any] | None:
    """Return the matching parity record of *backend*, or None.

    The in-memory entry of this process is checked first (a record of a failed
    write). Then the parsed ``tenuon_parity.json`` is checked; the file is read
    once per process. A missing, stale or unreadable file gives None.

    Parameters
    ----------
    backend : {"cpu", "gpu"}
        Backend of the record.
    version : str or None
        Tenuon version string of the installed build.
    cap_key : str or None
        Capability key of the backend probe (CPU) or of the capability set (GPU).
    gpu : str or None, optional
        GPU name of the GPU entry. None for the CPU entry.

    Returns
    -------
    dict or None
        The stored parity record, or None when there is no matching record.
    """
    path = parity_file_path()
    key = str(path)
    with _lock:
        entry = _memory.get(key, {}).get(backend)
        if entry is None:
            data = _read_file_locked(key, path)
            entry = data.get(backend)
    if not isinstance(entry, dict):
        return None
    fingerprint = machine_fingerprint()
    with _lock:
        if not _entry_matches(entry, version, cap_key, fingerprint, gpu if backend == "gpu" else None):
            return None
        return entry["record"]


def remember_entry(backend: str, entry: dict[str, Any]) -> None:
    """Keep *entry* in memory for this process under the current parity file path."""
    key = str(parity_file_path())
    with _lock:
        _memory.setdefault(key, {})[backend] = entry


def save_entry(backend: str, entry: dict[str, Any]) -> bool:
    """Write *entry* under *backend* in ``tenuon_parity.json`` and return True on success.

    The write merges the other backend entry of the cached file and uses a
    temporary file in the same folder followed by ``os.replace``. The entry is
    kept in memory even when the write fails. A failed write warns once per
    path and never raises.

    Parameters
    ----------
    backend : {"cpu", "gpu"}
        Backend of the record.
    entry : dict
        Entry with the keys ``version``, ``capability_key``, ``fingerprint``,
        ``record`` and, for the GPU, ``gpu``.

    Returns
    -------
    bool
        True when the file was written.
    """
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
            data = _read_file_locked(key, path)
            merged = dict(data)
            merged["schema"] = SCHEMA
            merged[backend] = entry
            text = json.dumps(merged, indent=2, sort_keys=True)
            tmp_name: str | None = None
            try:
                if not parent.is_dir():
                    raise FileNotFoundError(f"The configuration folder does not exist: {parent}")
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=parent,
                    prefix=f"{path.stem}.",
                    suffix=".tmp",
                    delete=False,
                ) as fh:
                    tmp_name = fh.name
                    fh.write(text)
                os.replace(tmp_name, path)
                tmp_name = None
                _file_cache[key] = merged
                ok = True
            except (OSError, TypeError, ValueError) as exc:
                failed = exc
                if tmp_name is not None:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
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
        f"Ventorum cannot write the Tenuon parity record to {path} ({exc}). "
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
