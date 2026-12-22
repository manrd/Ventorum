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
import tempfile
import threading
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
# choice per precision (``settings.gpu.kernels.<precision>``); a schema-4
# scalar choice still loads (warp and torch for both precisions, and tenuon
# for float64 only).

# Case classes by the number of panels of the lattice.
SIZE_CLASSES = ("small", "medium", "large")
SMALL_MAX_PANELS = 400
MEDIUM_MAX_PANELS = 2000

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


def save_profile(profile: dict[str, Any], path: str | Path | None = None) -> Path:
    """Write *profile* to the profile file and make it the active profile of this process."""
    p = Path(path) if path is not None else profile_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(profile, indent=2, sort_keys=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=p.parent,
        prefix=f"{p.stem}.",
        suffix=".tmp",
        delete=False,
    ) as fh:
        tmp_name = fh.name
        fh.write(text)
    try:
        os.replace(tmp_name, p)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    reset_profile_cache()
    return p


def read_profile(path: str | Path | None = None) -> dict[str, Any] | None:
    """Read the profile file. Return None if it does not exist or cannot be read."""
    p = Path(path) if path is not None else profile_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def reset_profile_cache() -> None:
    """Forget the profile that this process loaded (the next call reads the file again)."""
    global _cached, _cached_loaded, _loaded_mtime_ns
    with _lock:
        _cached = None
        _cached_loaded = False
        _loaded_mtime_ns = None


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
    if isinstance(tuned, dict):
        value = tuned.get(precision)
    elif isinstance(tuned, str):
        value = tuned
    else:
        return None
    if value not in ("warp", "torch", "tenuon"):
        return None
    if value == "tenuon" and precision != "float64":
        return None
    if value == "tenuon" and isinstance(tuned, str):
        # The old scalar form came from one timing run; use it for float64 only.
        return "tenuon"
    return value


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
