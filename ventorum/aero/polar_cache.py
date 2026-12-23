# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Disk cache for airfoil section polars.

The key is the sha256 of a canonical JSON of the inputs. The value is the
TabulatedAirfoil stored as JSON (no pickle), so cache files stay readable
and safe to share.

Sources: the cache design follows the standard content-addressable store
pattern; no aerodynamic source is needed for this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ventorum.core.datatypes import TabulatedAirfoil


def _polar_to_dict(polar: TabulatedAirfoil) -> dict[str, Any]:
    """Serialise a TabulatedAirfoil to plain JSON types (angles in [rad]).

    The circulation lift, the gap mask and the two-solution rating are
    stored under the keys ``"Cl_circulation"``, ``"gap_mask"`` and
    ``"two_solution_rating"`` only when the polar has them, so a polar
    without them gives the same file as before.
    """
    out = {
        "name": polar.name,
        "alpha": np.asarray(polar.alpha, dtype=float).tolist(),
        "Cl": np.asarray(polar.Cl_data, dtype=float).tolist(),
        "Cd": np.asarray(polar.Cd_data, dtype=float).tolist(),
        "Cm": (
            None
            if polar.Cm_data is None
            else np.asarray(polar.Cm_data, dtype=float).tolist()
        ),
        "Re": polar.Re,
    }
    if polar.Cl_circulation_data is not None:
        out["Cl_circulation"] = np.asarray(polar.Cl_circulation_data, dtype=float).tolist()
    if polar.gap_mask is not None:
        out["gap_mask"] = np.asarray(polar.gap_mask, dtype=bool).tolist()
    if polar.two_solution_rating is not None:
        out["two_solution_rating"] = [None if v is None else str(v) for v in polar.two_solution_rating]
    return out


def _polar_from_dict(data: dict[str, Any]) -> TabulatedAirfoil:
    """Rebuild a TabulatedAirfoil from :func:`_polar_to_dict` output.

    A file without the keys ``"Cl_circulation"``, ``"gap_mask"`` or
    ``"two_solution_rating"`` gives a polar without circulation lift data,
    without a gap mask or without two-solution flags.
    """
    return TabulatedAirfoil(
        name=data.get("name", ""),
        alpha=np.asarray(data["alpha"], dtype=float),
        Cl_data=np.asarray(data["Cl"], dtype=float),
        Cd_data=np.asarray(data["Cd"], dtype=float),
        Cm_data=(
            None if data.get("Cm") is None else np.asarray(data["Cm"], dtype=float)
        ),
        Re=data.get("Re"),
        Cl_circulation_data=(
            None
            if data.get("Cl_circulation") is None
            else np.asarray(data["Cl_circulation"], dtype=float)
        ),
        gap_mask=(
            None
            if data.get("gap_mask") is None
            else np.asarray(data["gap_mask"], dtype=bool)
        ),
        two_solution_rating=(
            None
            if data.get("two_solution_rating") is None
            else np.asarray(data["two_solution_rating"], dtype=object)
        ),
    )


def _open_temporary(folder: Path) -> tuple[int, Path]:
    """Create a new temporary file in *folder* with one attempt.

    The name holds the process, the thread and a random part, so no other
    writer uses it. ``tempfile.mkstemp`` does not fit here: on Windows it
    takes a refused write for a name that exists, and it tries again,
    practically without end. The name is shorter than the name of a cache
    entry, because Windows limits the length of a path.

    Parameters
    ----------
    folder : Path
        Cache folder.

    Returns
    -------
    int
        Descriptor of the open file.
    Path
        Path of the file.

    Raises
    ------
    OSError
        If the system refuses the file, for example in a folder that denies
        writes.
    """
    path = folder / f"{os.getpid():x}-{threading.get_ident():x}-{os.urandom(4).hex()}.tmp"
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), path


#: Names of the temporary files of :func:`_open_temporary` and of the former
#: writer (the key of the entry and a random part).
_TEMPORARY_NAME = re.compile(r"(?:[0-9a-f]+-[0-9a-f]+-[0-9a-f]{8}|[0-9a-f]{64}\.\w+)\.tmp")

#: Failed writes that gave a warning in this process: folder, action and error
#: number. Python itself forgets the shown warnings each time a program uses
#: ``warnings.catch_warnings``, and the solvers of this package use it.
_WARNED: set[tuple[str, str, int | None]] = set()


class PolarCache:
    """Content-addressed disk cache for section polars.

    Parameters
    ----------
    directory : str, Path or None
        Cache folder. None uses the environment variable ``VENTORUM_CACHE``
        plus ``/polars``, else ``~/.cache/ventorum/polars``. When the system
        refuses to make this folder, the cache holds no polar: :meth:`get`
        finds nothing and the first :meth:`put` gives a warning.
    """

    def __init__(self, directory: str | Path | None = None) -> None:
        if directory is not None:
            self._directory = Path(directory)
        elif os.environ.get("VENTORUM_CACHE"):
            self._directory = Path(os.environ["VENTORUM_CACHE"]) / "polars"
        else:
            self._directory = Path.home() / ".cache" / "ventorum" / "polars"
        try:
            self._directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            # The cache only saves time: the sources also work without it.
            pass

    @property
    def directory(self) -> Path:
        """Cache folder."""
        return self._directory

    @staticmethod
    def key(payload: Mapping[str, Any]) -> str:
        """Return the sha256 of the canonical JSON of *payload*.

        Parameters
        ----------
        payload : Mapping[str, Any]
            JSON-serialisable inputs (coordinates rounded to 1e-9 or the
            NACA string, Re, Mach, ncrit, xtr, flap, alpha grid, n_panels,
            sweep, and the XFOIL version line).

        Returns
        -------
        str
            Hex digest of the canonical JSON (sorted keys, compact).
        """
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def path_for(self, payload: Mapping[str, Any]) -> Path:
        """Return the cache file path for *payload*."""
        return self._directory / (self.key(payload) + ".json")

    def get(self, payload: Mapping[str, Any]) -> TabulatedAirfoil | None:
        """Return the cached polar for *payload*, or None on a miss.

        Parameters
        ----------
        payload : Mapping[str, Any]
            JSON-serialisable inputs (see :meth:`key`).

        Returns
        -------
        TabulatedAirfoil or None
            The stored polar, or None when absent or unreadable.
        """
        try:
            data = json.loads(self.path_for(payload).read_text())
        except (OSError, ValueError):
            return None
        try:
            return _polar_from_dict(data)
        except (KeyError, TypeError, ValueError):
            return None

    def put(self, payload: Mapping[str, Any], polar: TabulatedAirfoil) -> Path:
        """Store *polar* under *payload* and return the file path.

        Parameters
        ----------
        payload : Mapping[str, Any]
            JSON-serialisable inputs (see :meth:`key`).
        polar : TabulatedAirfoil
            The polar to store.

        Returns
        -------
        Path
            The intended cache path. A failed write or a failed atomic
            replace emits a warning after one attempt (for example a folder
            that denies writes, or a full disk). A process gives this warning
            once for each folder and kind of failure. The cache only saves
            time: the solved polar remains usable, and the prior entry stays
            intact.

        Notes
        -----
        The temporary file of a failed write is removed. It stays only in a
        folder that permits new files but denies their removal, or when the
        system stops the process during the write. :meth:`clear` removes it.
        """
        path = self.path_for(payload)
        text = json.dumps(_polar_to_dict(polar), indent=2)
        tmp_name = None
        action = "write"
        try:
            fd, tmp_name = _open_temporary(self._directory)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            action = "replace"
            os.replace(tmp_name, path)
        except BaseException as error:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            if not isinstance(error, OSError):
                raise
            failure = (str(self._directory), action, error.errno)
            if failure not in _WARNED:
                _WARNED.add(failure)
                # A second process with the same polar can have the entry open: then a good entry exists.
                effect = ("The former entry stays." if os.path.exists(path)
                          else "The polar is not saved, and the next run solves it again.")
                warnings.warn(f"Could not {action} polar cache entry in {self._directory}: {error.strerror or error}. "
                              f"{effect} Later failures of this kind in this folder give no warning.",
                              UserWarning, stacklevel=2)
        return path

    def clear(self) -> int:
        """Remove all cached polars and return their number.

        The method also removes the temporary files that stopped or failed
        writes left in the folder. A polar that another process writes at the
        same time can be lost: that process then gives the warning of
        :meth:`put`.

        Returns
        -------
        int
            Number of cached polars removed, without the temporary files.
        """
        count = 0
        for path in self._directory.glob("*.json"):
            path.unlink()
            count += 1
        for path in self._directory.glob("*.tmp"):
            if _TEMPORARY_NAME.fullmatch(path.name):
                try:
                    path.unlink()
                except OSError:
                    # Windows does not remove a file that a writer has open.
                    pass
        return count
