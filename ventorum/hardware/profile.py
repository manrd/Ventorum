# Author: Manuel Alejandro Rodriguez Diaz, PhD
r"""Machine profile: the tuned execution settings of one machine.

The tuner (:mod:`ventorum.hardware.tuner`) measures the machine and writes
a profile. The dispatcher reads it, and uses it only when its fingerprint
matches this machine. Without a matching profile Ventorum uses built-in
defaults, which work on any machine. Ventorum never depends on the profile.

The profile is a JSON file in the user configuration folder:

* ``VENTORUM_CONFIG_DIR`` if this environment variable is set;
* Windows: ``%LOCALAPPDATA%\Ventorum``;
* macOS: ``~/Library/Application Support/Ventorum``;
* other systems: ``$XDG_CONFIG_HOME/ventorum`` or ``~/.config/ventorum``.

Set ``VENTORUM_DISABLE_AUTOTUNE=1`` to ignore the profile and prevent tuning.
"""

from __future__ import annotations

import json
import os
import platform
import threading
import time
import uuid
import warnings
from pathlib import Path
from typing import Any

PROFILE_FILENAME = "machine_profile.json"
SCHEMA_VERSION = 5
ACCEPTED_SCHEMAS = (2, 3, 4, SCHEMA_VERSION)
# Schemas 2, 3 and 4 still load. Schema 4 adds the GPU ``panel3d`` cost
# model, per precision, and the optional ``gpu.tenuon`` parity record (the
# Tenuon capability set, GPU name, tolerances, worst errors and family
# results of the machine parity check; a missing, stale or failed record
# keeps Tenuon unselected). Without that entry the panel method uses its
# fixed default crossover. Schema 2 lacks the keys of schema 3 (the GPU
# thresholds ``min_work`` and ``min_cases``, ``chunk_mib`` per path and
# ``batch_threads`` per solver family and size class); readers use built-in
# defaults for them. A schema-3 profile with the old flat ``batch_threads``
# form (per size class, without the family) still loads; the reader ignores
# that form and uses all cores. Schema 5 stores the GPU kernel backend
# choice per precision (``settings.gpu.kernels.<precision>``) and the GPU
# backend of the vector-Jacobian products per precision
# (``settings.grad_vjp.<size class>.gpu.<precision>``). The scalar choice of
# an older schema still loads: it applies to both precisions, and tenuon
# applies to float64 only.

# Case classes by the number of panels of the lattice.
SIZE_CLASSES = ("small", "medium", "large")
SMALL_MAX_PANELS = 400
MEDIUM_MAX_PANELS = 2000

# Windows refuses the read of a file for a moment while another process
# replaces it (PermissionError). Pauses [s] before the next tries of the read.
# Other systems give the old or the new file: a refused read is a missing
# permission there, and a new try cannot help.
_RETRY_REFUSED_READS = os.name == "nt"
_READ_PAUSES = (0.001, 0.002, 0.005, 0.01, 0.02, 0.04)

_lock = threading.Lock()
_cached: dict[str, Any] | None = None
_cached_loaded = False
_loaded_mtime_ns: int | None = None


def size_class(n_panels: int | None) -> str:
    """Return the case class of a lattice with *n_panels* panels."""
    if n_panels is None or n_panels <= SMALL_MAX_PANELS:
        return "small"
    if n_panels <= MEDIUM_MAX_PANELS:
        return "medium"
    return "large"


def config_dir() -> Path:
    """Return the folder of the machine profile."""
    env = os.environ.get("VENTORUM_CONFIG_DIR")
    if env:
        return Path(env)
    system = platform.system()
    if system == "Windows":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Ventorum"
    if system == "Darwin":
        return Path.home() / "Library" / "Application Support" / "Ventorum"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "ventorum"


def profile_path() -> Path:
    """Return the path of the machine profile file."""
    return config_dir() / PROFILE_FILENAME


def autotune_disabled() -> bool:
    """Return True if the environment variable ``VENTORUM_DISABLE_AUTOTUNE`` switches the profile off."""
    return os.environ.get("VENTORUM_DISABLE_AUTOTUNE", "").strip().lower() in ("1", "true", "yes", "on")


def _remove_quietly(path: Path) -> None:
    """Remove the file *path*; ignore an error."""
    try:
        os.unlink(path)
    except OSError:
        pass


def _write_text_atomic(path: Path, text: str) -> None:
    """Write *text* to *path* through a new temporary file in the same folder and a rename.

    The temporary file gets a unique name (the process id and a random UUID)
    and is opened once with ``O_CREAT | O_EXCL``. An error of this open goes
    to the caller at once, without a new try under another name. Thus a
    folder in which the user cannot create files gives ``PermissionError``
    at once. (The ``tempfile`` module tries other names after a refused name
    on Windows while ``os.access`` says that the folder is writable, and
    ``os.access`` does not read the folder ACL there. With ``TMP_MAX`` =
    2**31 - 1 such a folder kept the write in that loop for days.) The
    temporary file is removed when the write or the rename fails.

    Parameters
    ----------
    path : Path
        File to write.
    text : str
        Text to write, encoded as UTF-8.

    Raises
    ------
    OSError
        If the temporary file cannot be created or written, or the rename
        fails (for example ``PermissionError`` in a folder that refuses new
        files).
    """
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
             | getattr(os, "O_NOINHERIT", 0) | getattr(os, "O_NOFOLLOW", 0))
    fd = os.open(tmp, flags, 0o600)
    try:
        handle = open(fd, "w", encoding="utf-8")
    except BaseException:
        os.close(fd)
        _remove_quietly(tmp)
        raise
    try:
        with handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        _remove_quietly(tmp)
        raise


def save_profile(profile: dict[str, Any], path: str | Path | None = None) -> Path:
    """Write *profile* to the profile file and make it the active profile of this process.

    The write goes through a temporary file in the same folder and an atomic
    rename (see :func:`_write_text_atomic`).

    Raises
    ------
    OSError
        If the folder or the file cannot be written, for example
        ``PermissionError`` in a folder that refuses new files. The old
        profile file then stays as it was.
    """
    p = Path(path) if path is not None else profile_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(profile, indent=2, sort_keys=True)
    _write_text_atomic(p, text)
    # The Tenuon parity records in the memory of this process stay: a write of
    # one record must not lose a newer record of the other backend.
    _forget_loaded_profile()
    return p


def _read_text(path: Path) -> str:
    """Return the text of the file *path*, also while another process replaces it.

    Windows refuses a read in the moment of the replacement. The read is then
    tried again after each pause of :data:`_READ_PAUSES` (less than 0.1 s
    together).

    Raises
    ------
    OSError
        If the file does not exist or cannot be read, also after the last try.
    """
    for pause in _READ_PAUSES if _RETRY_REFUSED_READS else ():
        try:
            return path.read_text(encoding="utf-8")
        except PermissionError:
            time.sleep(pause)
    return path.read_text(encoding="utf-8")


def read_profile(path: str | Path | None = None) -> dict[str, Any] | None:
    """Read the profile file. Return None if it does not exist or cannot be read.

    A read that Windows refuses while another process replaces the file is
    tried again for a short time.
    """
    p = Path(path) if path is not None else profile_path()
    try:
        data = json.loads(_read_text(p))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _forget_loaded_profile() -> None:
    """Forget the loaded profile only (the next call reads the file again)."""
    global _cached, _cached_loaded, _loaded_mtime_ns
    with _lock:
        _cached = None
        _cached_loaded = False
        _loaded_mtime_ns = None


def reset_profile_cache() -> None:
    """Forget the profile that this process loaded (the next call reads the file again).

    The records of :mod:`ventorum.utils.tenuon_parity_store` are forgotten
    too, as in a new process.
    """
    _forget_loaded_profile()
    import sys

    store = sys.modules.get("ventorum.utils.tenuon_parity_store")
    if store is not None:
        store.reset_cache()


def _profile_mtime_ns() -> int | None:
    """Return the modification time [ns] of the profile file, or None if unavailable."""
    try:
        return profile_path().stat().st_mtime_ns
    except OSError:
        return None


def _profile_file_newer() -> bool:
    """Check the file only for a status request, never on a cached solve."""
    with _lock:
        current = _profile_mtime_ns()
        return _cached_loaded and current is not None and (_loaded_mtime_ns is None or current > _loaded_mtime_ns)


def active_profile() -> dict[str, Any] | None:
    """Return the profile of this machine, or None.

    The profile is used only if it exists, its schema is known, autotuning is
    not disabled, and its fingerprint matches this machine. The result is
    kept for the life of the process.
    """
    global _cached, _cached_loaded, _loaded_mtime_ns
    if autotune_disabled():
        return None
    with _lock:
        if _cached_loaded:
            return _cached
        _loaded_mtime_ns = _profile_mtime_ns()
        data = read_profile()
        mismatch = False
        if data is not None and data.get("schema") in ACCEPTED_SCHEMAS:
            from ventorum.hardware.detector import get_machine_fingerprint

            mismatch = data.get("fingerprint") != get_machine_fingerprint()
            if mismatch:
                data = None
        else:
            data = None
        _cached, _cached_loaded = data, True
    if mismatch:
        warnings.warn(
            "The machine profile has an old or different fingerprint. The fingerprint now includes the GPU name. "
            "Ventorum uses the defaults. Run ventorum-tune once on a quiet machine to retune.",
            RuntimeWarning, stacklevel=2,
        )
    return data


def _tuned_for_precision(precision: str, tuned: Any, names: tuple[str, ...]) -> str | None:
    """Return the backend name for *precision* from the GPU profile entry *tuned*, or None.

    *tuned* is a mapping from the precision to a name of *names* (schema 5),
    or one name for both precisions (older schemas). The Tenuon GPU kernels
    that the tuner can choose run in float64 only, so ``"tenuon"`` applies to
    float64 only.
    """
    value = tuned.get(precision) if isinstance(tuned, dict) else tuned
    if not isinstance(value, str) or value not in names:
        return None
    if value == "tenuon" and precision != "float64":
        return None
    return value


def tuned_gpu_vjp(precision: str, tuned: Any) -> str | None:
    """Return the tuned GPU backend of the vector-Jacobian products for *precision*, or None.

    Schema 5 stores ``settings.grad_vjp.<size class>.gpu`` as a mapping from
    the precision (``"float32"`` or ``"float64"``) to a backend name. One
    name of an older profile still loads: it applies to both precisions, and
    ``"tenuon"`` applies to float64 only.

    Parameters
    ----------
    precision : str
        Precision of the gradient partials (``"float32"`` or ``"float64"``).
    tuned : Any
        Value of ``settings.grad_vjp.<size class>.gpu`` of the machine profile.

    Returns
    -------
    str or None
        ``"warp"``, ``"torch_kernels"``, ``"tenuon"`` or ``"torch"`` (the
        PyTorch reference copy), or None when there is no valid choice for
        *precision*.
    """
    return _tuned_for_precision(precision, tuned, ("warp", "torch_kernels", "tenuon", "torch"))


def tuned_gpu_kernels(precision: str, tuned: Any) -> str | None:
    """Return the tuned GPU kernel backend for *precision* from the profile entry *tuned*, or None.

    Schema 5 stores ``settings.gpu.kernels`` as a mapping from the precision
    (``"float32"`` or ``"float64"``) to a backend name. A schema-4 scalar
    entry still loads: ``"warp"`` and ``"torch"`` apply to both precisions,
    and ``"tenuon"`` applies to float64 only. A float32 run never selects
    Tenuon from the tuned profile entry.

    Parameters
    ----------
    precision : str
        GPU precision (``"float32"`` or ``"float64"``).
    tuned : Any
        Value of ``settings.gpu.kernels`` of the machine profile.

    Returns
    -------
    str or None
        ``"warp"``, ``"torch"`` or ``"tenuon"``, or None when there is no
        valid choice for *precision*.
    """
    return _tuned_for_precision(precision, tuned, ("warp", "torch", "tenuon"))


def tuned_setting(*keys: str, default: Any = None) -> Any:
    """Return a value from the ``settings`` of the active profile, or *default*.

    Example: ``tuned_setting("batch", "small", "workers", default=None)``.
    """
    prof = active_profile()
    node: Any = prof.get("settings") if prof else None
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node
