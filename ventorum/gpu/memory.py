# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU memory of the lattice cache.

The GPU pipelines keep the GPU data of a lattice (:class:`ventorum.gpu.engine.DeviceLattice`:
the lattice arrays, the unknown maps and the GPU kernel cache of the fixed
legs) in ``lattice.geom_cache``. The lattice cache
(:mod:`ventorum.geometry.lattice_cache`) keeps up to
:data:`ventorum.geometry.lattice_cache.MAX_ENTRIES` lattices, so without a
limit their GPU data stay on the GPU for the life of the process: about
300 MiB for a lattice of 4000 panels in both float32 and float64.

Rules:

* The GPU data of the cached lattices have a byte limit
  (:func:`get_cache_limit`). The default is :data:`CACHE_FRACTION` of the
  total memory of the GPU. The environment variable
  ``VENTORUM_GPU_CACHE_BYTES`` or :func:`set_cache_limit` change it.
* After each GPU batch, :func:`trim` releases the GPU data of the least
  recently used cached lattices until the total is below the limit. The
  most recent lattice is released only when it alone is above the limit.
  The CPU lattice stays in the lattice cache: the next GPU solve of that
  geometry copies its data to the GPU again.
* A lattice that the lattice cache drops also loses its GPU data, so a
  result that keeps the lattice (``details["lattice"]``) does not keep GPU
  memory.
* :func:`release` (also ``ventorum.gpu.release``) releases the GPU data of
  all cached lattices and of the 3D panel cache, and gives the cached blocks
  of the PyTorch memory pool back to the driver.

A solve that runs while its GPU data are released keeps its own reference
to them, so it ends normally; the memory is freed when it ends. Releasing
GPU data never changes a result: the data are computed again with the same
arithmetic.
"""

from __future__ import annotations

import os
import sys
import threading
import warnings
from typing import Any

#: Default limit of the GPU data of the cached lattices, as a fraction of the total GPU memory.
CACHE_FRACTION = 0.25

#: Environment variable of the limit [bytes]. The value is an integer number of
#: bytes, or a number with one of the units KiB, MiB or GiB (for example ``"1.5GiB"``).
ENV_CACHE_BYTES = "VENTORUM_GPU_CACHE_BYTES"

#: First element of the ``geom_cache`` keys of the GPU data (see :func:`ventorum.gpu.engine.device_lattice`).
GPU_KEYS = ("gpu_lattice", "gpu_lattice_mach")

_UNITS = {"": 1, "b": 1, "kib": 1024, "mib": 1024 ** 2, "gib": 1024 ** 3}

_lock = threading.Lock()
_limit: int | None = None


class DeviceMemoryShort(MemoryError):
    """A dense work space does not fit in the free memory of the GPU.

    The owner decided (decision of 2026-12-19: a case that needs more memory
    than is available is not refused; Ventorum warns and solves it): the GPU
    paths fall back to the CPU with one warning when this error is raised.

    Parameters
    ----------
    what : str
        Name of the solve or of the array, for the message.
    need_bytes : int
        Estimated device memory [B].
    free_bytes : int
        Free device memory at the check [B].
    device : str or object
        The device, for the message.
    hint : str or None, optional
        One more sentence, for example the largest size that would fit.
    full_bytes : int or None, optional
        Estimated device memory without the device data that the solve can
        use again [B] (see *Attributes*). None (default) uses *need_bytes*.

    Attributes
    ----------
    what : str
        Name of the solve or of the array.
    need_bytes : int
        Estimated device memory [B].
    free_bytes : int
        Free device memory at the check [B].
    device : str or object
        The device.
    hint : str or None
        One more sentence or None.
    full_bytes : int
        Estimated device memory of the solve after a release of the cached
        GPU data [B]. It is larger than *need_bytes* when the check left out
        device data that the lattice holds: a release drops them, and the
        solve makes them again.
    """

    def __init__(self, what: str, need_bytes: int, free_bytes: int, device: Any, hint: str | None = None,
                 full_bytes: int | None = None):
        self.what = str(what)
        self.need_bytes = int(need_bytes)
        self.free_bytes = int(free_bytes)
        self.device = device
        self.hint = hint
        self.full_bytes = self.need_bytes if full_bytes is None else int(full_bytes)
        super().__init__(self.message())

    def message(self) -> str:
        """Return the message of the error (the estimate, the free memory and the device)."""
        text = (f"{self.what} needs about {self.need_bytes / 2**20:.1f} MiB of device memory, "
                f"but only {self.free_bytes / 2**20:.1f} MiB is free on {self.device}.")
        return text if not self.hint else f"{text} {self.hint}"


#: Start of the dispatch-record reason of :func:`device_memory_reason`.
_REASON_DEVICE_MEMORY_START = "gpu: device memory short ("
#: Start of the dispatch-record reason of :func:`warn_out_of_memory_fallback`.
_REASON_OUT_OF_MEMORY_START = "gpu: out of memory ("


def device_memory_reason(exc: DeviceMemoryShort) -> str:
    """Return the dispatch-record reason of a CPU fallback after short device memory.

    Parameters
    ----------
    exc : DeviceMemoryShort
        The error of the device memory check.

    Returns
    -------
    str
        One sentence with the estimate, the free memory and the device.
    """
    return (f"{_REASON_DEVICE_MEMORY_START}{exc.what}: about {exc.need_bytes / 2**20:.1f} MiB needed, "
            f"{exc.free_bytes / 2**20:.1f} MiB free on {exc.device}); solved on the cpu")


def warn_device_memory_fallback(exc: DeviceMemoryShort, where: str = "the solve") -> str:
    """Warn that *where* falls back to the CPU, and return the dispatch-record reason.

    Parameters
    ----------
    exc : DeviceMemoryShort
        The error of the device memory check.
    where : str, optional
        Name of the solve for the warning. Default "the solve".

    Returns
    -------
    str
        The reason of :func:`device_memory_reason`.
    """
    warnings.warn(f"{exc.message()} {where} falls back to the CPU.",
                  RuntimeWarning, stacklevel=3)
    return device_memory_reason(exc)


def warn_out_of_memory_fallback(exc: BaseException, where: str = "the solve") -> str:
    """Warn that *where* falls back to the CPU after a GPU out-of-memory error, and return the reason.

    Parameters
    ----------
    exc : BaseException
        The out-of-memory error of the GPU solve: a torch out-of-memory
        error, or a RuntimeError or MemoryError whose message says "out of
        memory" (see :func:`ventorum.gpu.pipeline.is_out_of_memory`).
    where : str, optional
        Name of the solve for the warning. Default "the solve".

    Returns
    -------
    str
        The dispatch-record reason: the first line of the error and the CPU
        fallback.
    """
    text = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    warnings.warn(f"The GPU ran out of memory ({text}). {where} falls back to the CPU.",
                  RuntimeWarning, stacklevel=3)
    return f"{_REASON_OUT_OF_MEMORY_START}{text}); solved on the cpu"


#: Start of the result note of a CPU fallback after a device memory problem
#: of the GPU: a short device memory at the device check, or one GPU
#: out-of-memory error (:func:`device_memory_note`).
NOTE_DEVICE_MEMORY = "GPU device memory short"


def is_memory_fallback_reason(reason: str | None) -> bool:
    """Return True if *reason* is the reason of a CPU fallback after a device memory problem.

    The reasons of :func:`device_memory_reason` (a short device memory at the
    device check) and of :func:`warn_out_of_memory_fallback` (one GPU
    out-of-memory error) are such reasons. The lattice reason of two GPU
    out-of-memory errors (:data:`ventorum.gpu.pipeline.REASON_OUT_OF_MEMORY`)
    is not: that fallback has its own note
    (:data:`ventorum.gpu.pipeline.NOTE_OUT_OF_MEMORY`).

    Parameters
    ----------
    reason : str or None
        A dispatch-record reason.

    Returns
    -------
    bool
        True for the reason of a device-memory fallback.
    """
    return isinstance(reason, str) and reason.startswith((_REASON_DEVICE_MEMORY_START, _REASON_OUT_OF_MEMORY_START))


def device_memory_note(reason: str) -> str:
    """Return the result note of a CPU fallback after a device memory problem of the GPU.

    The owner decided that each such fallback gives a result note with the
    device reason, as the lattice fallback after two GPU out-of-memory errors
    does (:data:`ventorum.gpu.pipeline.NOTE_OUT_OF_MEMORY`).

    Parameters
    ----------
    reason : str
        The dispatch-record reason of the fallback (:func:`device_memory_reason`:
        the estimate, the free memory and the device; or the reason of
        :func:`warn_out_of_memory_fallback`).

    Returns
    -------
    str
        The note: :data:`NOTE_DEVICE_MEMORY`, the CPU solve and *reason*.
    """
    return f"{NOTE_DEVICE_MEMORY}: this case was solved on the CPU ({reason})."


def add_device_memory_note(results: list, reason: str) -> list:
    """Add :func:`device_memory_note` of *reason* to each result, once.

    The note goes to ``details["notes"]`` and to the warnings of the trust
    score, as :func:`ventorum.gpu.pipeline.add_out_of_memory_note` does. The
    trust rating, the trust score and the coefficients do not change.

    Parameters
    ----------
    results : list of SolverResult
        The results of the CPU solve after the fallback.
    reason : str
        The dispatch-record reason of the fallback.

    Returns
    -------
    list of SolverResult
        *results*.
    """
    note = device_memory_note(reason)
    for res in results:
        notes = res.details.setdefault("notes", [])
        if note not in notes:
            notes.append(note)
        trust = getattr(getattr(res, "totals", None), "trust", None)
        if trust is not None and note not in trust.warnings:
            trust.warnings.append(note)
    return results


#: Last sentence of the memory note of a combined result when only some of its solves have the note.
_PART_OF_THE_SOLVES = " This is the case for a part of the solves of this result."


def is_memory_note(note: str) -> bool:
    """Return True if *note* is the note of a CPU fallback after a memory problem of the GPU.

    Parameters
    ----------
    note : str
        A note of a solver result, or of a result of :func:`combined_memory_notes`.

    Returns
    -------
    bool
        True for the note of :func:`device_memory_note` and for the note of
        two out-of-memory errors (:data:`ventorum.gpu.pipeline.NOTE_OUT_OF_MEMORY`).
    """
    from ventorum.gpu.pipeline import NOTE_OUT_OF_MEMORY

    return note.startswith((NOTE_DEVICE_MEMORY, NOTE_OUT_OF_MEMORY))


def combined_memory_notes(note_lists) -> list[str]:
    """Return the GPU memory notes of a result that combines several solves.

    A derivative, a trim or a mesh study combines several solver results and
    has its own notes. These notes must also say that the CPU solved cases
    because of the GPU memory.

    Parameters
    ----------
    note_lists : iterable of iterable of str
        The notes of each solve (``details["notes"]`` of its result), or the
        notes of each part when a result joins combined results.

    Returns
    -------
    list of str
        At most two notes: one of a short device memory (or of one
        out-of-memory error) and one of two out-of-memory errors. The first
        note of each kind stands for all: the estimate and the free memory of
        the other solves can be different. When not all solves have the note,
        a last sentence says so.
    """
    first: dict[bool, str] = {}
    full: dict[bool, int] = {}
    total = 0
    for notes in note_lists:
        total += 1
        found: dict[bool, str] = {}
        for note in notes:
            if is_memory_note(note):
                found.setdefault(note.startswith(NOTE_DEVICE_MEMORY), note)
        for kind, note in found.items():
            text = note.removesuffix(_PART_OF_THE_SOLVES)
            first.setdefault(kind, text)
            full[kind] = full.get(kind, 0) + (text == note)
    return [note if full[kind] == total else note + _PART_OF_THE_SOLVES for kind, note in first.items()]


def parse_bytes(text: str) -> int:
    """Return the number of bytes that *text* gives.

    Parameters
    ----------
    text : str
        An integer number of bytes, or a number followed by ``B``, ``KiB``,
        ``MiB`` or ``GiB`` (case does not matter), for example ``"800MiB"``.

    Returns
    -------
    int
        The number of bytes [B].

    Raises
    ------
    ValueError
        If *text* is not a non-negative number with a known unit.
    """
    raw = str(text).strip().lower().replace(" ", "")
    i = len(raw)
    while i > 0 and raw[i - 1].isalpha():
        i -= 1
    number, unit = raw[:i], raw[i:]
    if unit not in _UNITS:
        raise ValueError(f"Unknown unit {unit!r} in {text!r}; use B, KiB, MiB or GiB.")
    try:
        value = float(number)
    except ValueError:
        raise ValueError(f"{text!r} is not a number of bytes.") from None
    if not (value >= 0.0 and value != float("inf")):
        raise ValueError(f"The number of bytes must be finite and not negative, got {text!r}.")
    return int(value * _UNITS[unit])


def set_cache_limit(nbytes: int | str | None) -> None:
    """Set the byte limit of the GPU data of the cached lattices.

    Parameters
    ----------
    nbytes : int, str or None
        The limit [B], or a text for :func:`parse_bytes` (for example
        ``"1GiB"``). 0 keeps no GPU data after a batch. None removes the
        setting: the limit then comes from ``VENTORUM_GPU_CACHE_BYTES`` or
        the default (:data:`CACHE_FRACTION` of the total GPU memory).

    Raises
    ------
    ValueError
        If *nbytes* is negative or not a number of bytes.
    """
    global _limit
    if nbytes is None:
        value = None
    elif isinstance(nbytes, str):
        value = parse_bytes(nbytes)
    else:
        value = int(nbytes)
        if value < 0:
            raise ValueError(f"The cache limit must not be negative, got {nbytes!r}.")
    with _lock:
        _limit = value
    trim()


def _total_memory() -> int:
    """Return the total memory of the GPU [B], or 0 when PyTorch has no CUDA GPU."""
    torch = sys.modules.get("torch")
    if torch is None:
        from ventorum import gpu

        if not gpu.available():
            return 0
        import torch
    try:
        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.get_device_properties(0).total_memory)
    except Exception:  # noqa: BLE001 - a broken CUDA installation: no GPU data
        return 0


def get_cache_limit() -> int:
    """Return the byte limit of the GPU data of the cached lattices [B].

    The value of :func:`set_cache_limit`, else the value of the environment
    variable ``VENTORUM_GPU_CACHE_BYTES``, else :data:`CACHE_FRACTION` of
    the total memory of the GPU (0 without a GPU). An invalid environment
    value gives one warning, and the default is used.

    Returns
    -------
    int
        The limit [B].
    """
    with _lock:
        value = _limit
    if value is not None:
        return value
    raw = os.environ.get(ENV_CACHE_BYTES)
    if raw is not None and raw.strip():
        try:
            return parse_bytes(raw)
        except ValueError as exc:
            from ventorum import gpu

            gpu._warn_once(f"env:{ENV_CACHE_BYTES}:{raw}",
                           f"Invalid value {raw!r} of the environment variable {ENV_CACHE_BYTES} ({exc}). "
                           f"Ventorum uses {CACHE_FRACTION:g} of the total GPU memory.")
    return int(CACHE_FRACTION * _total_memory())


def free_device_bytes(device=None) -> int:
    """Return the free device memory [B] (driver free plus unused cached blocks).

    The query is the one of the 3D panel device helper
    (:func:`ventorum.panel3d.gpu.free_device_bytes`), so every GPU path
    measures the same value. Without a usable GPU the result is 0.

    Parameters
    ----------
    device : optional
        CUDA device. None selects the current CUDA device.

    Returns
    -------
    int
        Free device memory [B], or 0 without a GPU.
    """
    from ventorum.panel3d.gpu import free_device_bytes as _free_device_bytes

    try:
        return int(_free_device_bytes(device))
    except RuntimeError:
        return 0


def _is_gpu_key(key: Any) -> bool:
    """Return True for a ``geom_cache`` key of GPU data."""
    return isinstance(key, tuple) and bool(key) and key[0] in GPU_KEYS


def _tensor_bytes(obj: Any, seen: set, depth: int = 0) -> int:
    """Return the bytes of the CUDA tensors that *obj* holds, each storage counted once [B]."""
    if depth > 6 or obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return 0
    module = type(obj).__module__
    if module.startswith("torch"):
        if not getattr(obj, "is_cuda", False) or not hasattr(obj, "untyped_storage"):
            return 0
        storage = obj.untyped_storage()
        key = ("storage", storage.data_ptr())
        if key in seen:
            return 0
        seen.add(key)
        return int(storage.nbytes())
    if module.startswith(("warp", "numpy")):
        return 0   # Warp arrays here are views of torch tensors; numpy arrays are host memory.
    key = ("object", id(obj))
    if key in seen:
        return 0
    seen.add(key)
    if isinstance(obj, dict):
        return sum(_tensor_bytes(v, seen, depth + 1) for v in list(obj.values()))
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_bytes(v, seen, depth + 1) for v in obj)
    attrs = getattr(obj, "__dict__", None)
    if attrs:
        return sum(_tensor_bytes(v, seen, depth + 1) for v in list(attrs.values()))
    return 0


def lattice_bytes(lattice: Any) -> int:
    """Return the bytes of the GPU data that *lattice* holds in its ``geom_cache`` [B].

    Parameters
    ----------
    lattice : VortexLattice
        A lattice (cached or not).

    Returns
    -------
    int
        The bytes of the CUDA tensors of its GPU data [B].
    """
    cache = getattr(lattice, "geom_cache", None) or {}
    seen: set = set()
    return sum(_tensor_bytes(v, seen) for k, v in list(cache.items()) if _is_gpu_key(k))


def _device_data(lattice: Any, precision: str, stretched: bool = False) -> list:
    """Return the device data of *lattice* that a solve with *precision* and the present kernel backend uses again.

    With *stretched*, these are the data of the stretched lattice of a solve
    at a Mach number above zero. The lattice keeps one of them
    (:func:`ventorum.gpu.engine.device_lattice`). A solve at another Mach
    number or direction replaces it, so its memory is free for this solve too.
    """
    from ventorum import gpu

    backend = gpu.kernel_backend("lattice") or "torch"
    name = GPU_KEYS[1] if stretched else GPU_KEYS[0]
    data = [value for key, value in list((getattr(lattice, "geom_cache", None) or {}).items())
            if _is_gpu_key(key) and key[0] == name and key[2:4] == (precision, backend)]
    return [value[1] for value in data] if stretched else data


def fixed_tensor_bytes(lattice: Any, precision: str, n_unknowns: int, stretched: bool = False) -> int:
    """Return the bytes of the fixed velocity tensors on the GPU that a solve of *lattice* can use again [B].

    A lattice that the GPU solved before keeps these tensors (see
    :meth:`ventorum.gpu.engine.DeviceLattice.fixed`) in its device data. The
    next solve with the same precision, kernel backend and unknown count
    does not allocate them again.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice of the solve.
    precision : str
        Precision of the solve, ``"float32"`` or ``"float64"``.
    n_unknowns : int
        Number of unknowns of the solve after symmetry [-].
    stretched : bool, optional
        True for a solve at a Mach number above zero. Default False.

    Returns
    -------
    int
        Bytes of the tensors [B]; 0 for a lattice without such device data.
    """
    total = 0
    for data in _device_data(lattice, precision, stretched):
        for tensors in list(data._fixed.values()):
            if tensors[1].shape[0] == int(n_unknowns):
                total += sum(int(t.numel()) * int(t.element_size()) for t in tensors)
    return total


def uses_section_points(lattice: Any) -> bool:
    """Return True if a strip of a lifting-line lattice uses the section points of Weissinger.

    With these three-quarter-chord points (see
    :mod:`ventorum.solvers.linear`) the GPU solve keeps a second set of
    fixed velocity tensors, and the nonlinear solve evaluates one more
    velocity tensor for the forces. Without them it needs less device memory.

    Parameters
    ----------
    lattice : VortexLattice
        A lifting-line lattice with the section-point rule of its settings.

    Returns
    -------
    bool
        True for the default rule. False when all strips use the
        quarter-chord points: the rule ``"quarter_chord"``, or ``"auto"``
        when no surface has a swept quarter-chord line.
    """
    from ventorum.core.trust import _llt_weissinger_mask

    return bool(_llt_weissinger_mask(lattice).any())


#: Device bytes of the section polar tables (:func:`ventorum.gpu.engine.polar_struct`) [B]: one float64
#: angle per table point, and per interval the four float64 coefficients of the cubic pieces of four
#: curves (lift, lift slope, drag and pitching moment).
_POLAR_POINT_BYTES = 8
_POLAR_INTERVAL_BYTES = 4 * 4 * 8


def _table_bytes(airfoils) -> int:
    """Return the device bytes of the polar tables of a list of airfoils [B].

    The tables have one row per distinct tabulated airfoil of the list, and
    each row has the size of the largest table. A list without a tabulated
    airfoil gets one row of two points.
    """
    from ventorum.core.datatypes import TabulatedAirfoil

    points: list[int] = []
    if any(issubclass(kind, TabulatedAirfoil) for kind in set(map(type, airfoils))):
        distinct = {id(af): af for af in airfoils}
        points = [int(af.tables()[0].size) for af in distinct.values() if isinstance(af, TabulatedAirfoil)]
    size = max(points, default=2)
    return max(len(points), 1) * (_POLAR_POINT_BYTES * size + _POLAR_INTERVAL_BYTES * (size - 1))


def load_panels(lattice: Any, n_unknowns: int, condition: Any, ground: Any) -> int:
    """Return the number of panels at which the GPU loads of the vortex lattice evaluate the velocity [-].

    A symmetric case evaluates only the panels of the right half, also when
    its solve does not fold the unknowns (``use_symmetry=False``).

    Parameters
    ----------
    lattice : VortexLattice
        The lattice of the solve.
    n_unknowns : int
        Number of unknowns of the solve after symmetry [-].
    condition : FlightCondition or None
        A flight condition of the solve. None gives *n_unknowns*.
    ground : GroundPlane or None
        The ground plane of the solve.

    Returns
    -------
    int
        Number of panels [-].
    """
    if condition is None or int(n_unknowns) < int(lattice.n_panels):
        return int(n_unknowns)
    from ventorum.aero.system import is_symmetric_condition

    body = lattice.geom_cache.get("body_model")
    if is_symmetric_condition(condition, ground) and (body is None or body.symmetric) and lattice.can_fold_symmetry():
        return int(lattice.strip_is_right[lattice.panel_strip].sum())
    return int(n_unknowns)


def held_point_bytes(lattice: Any, precision: str, panels: int, stretched: bool = False) -> int:
    """Return the bytes of the fixed velocities at the load points that a vortex-lattice solve can use again [B].

    The GPU loads keep this tensor in the device data of the lattice
    (:func:`ventorum.gpu.engine._fixed_points`). *panels* is the result of
    :func:`load_panels`; the other parameters are those of
    :func:`fixed_tensor_bytes`.
    """
    total = 0
    for data in _device_data(lattice, precision, stretched):
        for fold in (False, True):
            kept = data._cache.get(("fixed_points", fold))
            if kept is not None and kept[0].shape[1] == int(panels):
                total += int(kept[0].numel()) * int(kept[0].element_size())
    return total


def _polar_lists(lattice: Any, solver: str, n_unknowns: int) -> dict:
    """Return the airfoil lists of the polar tables that a lattice solve keeps on the GPU.

    The loads read the polars of all strips. The nonlinear solve reads the
    polars of the strips of its unknowns (the right half of a folded solve),
    with the circulation lift curve, from a second set of tables. The keys
    are those of :func:`ventorum.gpu.engine.polar_struct` in the device data.
    """
    lists = {("polars", "all", False): lattice.airfoils}
    if solver == "nonlinear":
        strips = lattice.panel_strip
        folded = int(n_unknowns) < int(lattice.n_panels)
        if folded:
            strips = strips[lattice.strip_is_right[strips]]
        lists[("polars", ("unknowns", folded), True)] = [lattice.airfoils[s] for s in strips]
    return lists


def polar_table_bytes(lattice: Any, solver: str, n_unknowns: int) -> int:
    """Return the device bytes of the section polar tables of a lattice solve [B].

    The tables have one row per distinct section polar. A wing with one
    polar has one row. A wing with other polars at two sections has a
    blended polar on each strip between them, so the tables have about one
    row per strip, and their size is not small next to the dense arrays:
    8 bytes per table point and 128 bytes per interval for each strip, once
    for the vortex lattice and the linear lifting line, and twice for the
    nonlinear lifting line.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice of the solve.
    solver : str
        ``"vlm"``, ``"linear"`` or ``"nonlinear"``.
    n_unknowns : int
        Number of unknowns of the solve after symmetry [-].

    Returns
    -------
    int
        Bytes of the tables [B].
    """
    return sum(_table_bytes(airfoils) for airfoils in _polar_lists(lattice, solver, n_unknowns).values())


def held_polar_bytes(lattice: Any, precision: str, solver: str, n_unknowns: int, stretched: bool = False) -> int:
    """Return the bytes of the section polar tables on the GPU that a solve of *lattice* can use again [B].

    The device data of a lattice that the GPU solved before keep the tables
    with a token of their airfoils
    (:func:`ventorum.gpu.engine.polar_struct`). The next solve makes new
    tables only when an airfoil or its values changed.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice of the solve.
    precision : str
        Precision of the solve, ``"float32"`` or ``"float64"``.
    solver : str
        ``"vlm"``, ``"linear"`` or ``"nonlinear"``.
    n_unknowns : int
        Number of unknowns of the solve after symmetry [-].
    stretched : bool, optional
        True for a solve at a Mach number above zero. Default False.

    Returns
    -------
    int
        Bytes of the tables [B]; 0 for a lattice without such device data.
    """
    held = _device_data(lattice, precision, stretched)
    if not held:
        return 0
    from ventorum.gpu.engine import _airfoil_token

    total = 0
    for key, airfoils in _polar_lists(lattice, solver, n_unknowns).items():
        token = _airfoil_token(airfoils)[0]
        total += sum(_table_bytes(airfoils) for data in held if data._cache.get(key, (None,))[0] == token)
    return total


def held_bytes(lattice: Any, precision: str, solver: str, n_unknowns: int, stretched: bool = False) -> int:
    """Return the bytes on the GPU that the device term counts and that a solve of *lattice* can use again [B].

    The parameters are those of :func:`held_polar_bytes`. The result is the
    sum of :func:`fixed_tensor_bytes` and :func:`held_polar_bytes`. The fixed
    velocities at the load points of the vortex lattice are not in it
    (:func:`held_point_bytes`): only the loads need them.
    """
    return (fixed_tensor_bytes(lattice, precision, n_unknowns, stretched)
            + held_polar_bytes(lattice, precision, solver, n_unknowns, stretched))


def drop(lattice: Any) -> bool:
    """Remove the GPU data of *lattice* from its ``geom_cache``.

    The shallow copies of a cached lattice share one ``geom_cache``, so the
    data leave all copies. The CPU data stay.

    Parameters
    ----------
    lattice : VortexLattice
        A lattice (cached or not).

    Returns
    -------
    bool
        True if the lattice had GPU data.
    """
    cache = getattr(lattice, "geom_cache", None)
    if not cache:
        return False
    keys = [k for k in list(cache) if _is_gpu_key(k)]
    for k in keys:
        cache.pop(k, None)
    return bool(keys)


def _empty_pool() -> None:
    """Give the cached blocks of the PyTorch memory pool back to the driver (if CUDA is in use)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001 - the pool stays as it is
        warnings.warn(f"The PyTorch GPU memory pool was not emptied: {exc}", RuntimeWarning, stacklevel=3)


def _cached_lattices() -> list:
    """Return the cached lattices, the least recently used first."""
    from ventorum.geometry import lattice_cache

    return lattice_cache.entries()


def tenuon_geometry_bytes() -> int:
    """Return the corner bytes of the cached Tenuon panel geometry handles [B].

    The Tenuon panel kernels cache one geometry handle per panel set (see
    :mod:`ventorum.panel3d.kernels_tenuon`). Without a loaded panel Tenuon
    module the result is 0. The value counts the float64 corner array of each
    handle, the part of the handle memory that its interface exposes.
    """
    module = sys.modules.get("ventorum.panel3d.kernels_tenuon")
    if module is None:
        return 0
    return int(module.geometry_bytes())


def cache_bytes() -> int:
    """Return the bytes of the GPU data of all cached lattices and Tenuon panel geometry handles [B]."""
    seen: set = set()
    total = 0
    for lat in _cached_lattices():
        cache = getattr(lat, "geom_cache", None) or {}
        total += sum(_tensor_bytes(v, seen) for k, v in list(cache.items()) if _is_gpu_key(k))
    return total + tenuon_geometry_bytes()


def _allocated_bytes() -> int | None:
    """Return the bytes that the PyTorch CUDA allocator holds for live tensors on all GPUs [B].

    The GPU data of the cached lattices are PyTorch tensors (the Warp arrays
    are views of them), so this value is an upper bound of
    :func:`cache_bytes`. The call is cheap: it reads the allocator counters.

    Returns
    -------
    int or None
        The bytes [B], or None when PyTorch has not started CUDA, the
        counters cannot be read, or the caching allocator is off
        (``PYTORCH_NO_CUDA_MEMORY_CACHING`` set): then the counters stay at 0
        and are no bound.
    """
    if os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING", "").strip() not in ("", "0"):
        return None
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return None
        # The nested statistics read the counters without the flat copy that
        # torch.cuda.memory_allocated makes (about 0.02 ms against 0.37 ms).
        total = 0
        for i in range(torch.cuda.device_count()):
            stats = torch.cuda.memory_stats_as_nested_dict(i)
            total += int(stats.get("allocated_bytes", {}).get("all", {}).get("current", 0))
        return total
    except Exception:  # noqa: BLE001 - no counters: trim counts the cache entries
        return None


def release_can_help(exc: DeviceMemoryShort) -> bool:
    """Return True if a release of the cached GPU data can give the memory that *exc* asks for.

    :func:`release` frees at most the live tensors of the PyTorch allocator,
    and the free memory of the check counts the unused blocks of its pool
    already. A solve that needs more than the free memory plus these tensors
    can never fit: a release would only remove the GPU data of the other
    cached lattices.

    Parameters
    ----------
    exc : DeviceMemoryShort
        The error of the device memory check.

    Returns
    -------
    bool
        True when the full need of the solve can fit after a release, and
        when the memory that a release frees is not known (no allocator
        counters, or panel geometry of the optional Tenuon kernels outside
        the PyTorch allocator).
    """
    live = _allocated_bytes()
    if live is None or tenuon_geometry_bytes() > 0:
        return True
    return exc.full_bytes <= exc.free_bytes + live


def trim(limit: int | None = None) -> int:
    """Release the GPU data of the least recently used cached lattices until the total is at or below the limit.

    The most recently used lattice is released only when it alone is above
    the limit. The pipelines call this function after each GPU batch.

    When all memory that the PyTorch allocator holds is at or below the
    limit, the GPU data of the cached lattices are also at or below it, and
    the function returns at once. Only above that bound does it count the
    bytes of each cached lattice. The released data are the same in both
    cases.

    Parameters
    ----------
    limit : int or None, optional
        The limit [B]. None (default) uses :func:`get_cache_limit`.

    Returns
    -------
    int
        The bytes of the released GPU data [B].
    """
    allocated = _allocated_bytes()
    if allocated is not None:
        limit = get_cache_limit() if limit is None else int(limit)
        if allocated <= limit:
            return 0
    held = [(lat, lattice_bytes(lat)) for lat in _cached_lattices()]
    held = [(lat, size) for lat, size in held if size > 0]
    if not held:
        return 0
    limit = get_cache_limit() if limit is None else int(limit)
    total = sum(size for _, size in held)
    freed = 0
    for lat, size in held:
        if total <= limit:
            break
        if drop(lat):
            total -= size
            freed += size
    if freed:
        _empty_pool()
    return freed


def _release_panel3d() -> int:
    """Release the GPU entries of the 3D panel cache if its module is loaded [B]."""
    panel_cache = sys.modules.get("ventorum.panel3d.cache")
    if panel_cache is None:
        return 0
    return int(panel_cache.release_gpu())


def _release_ring_kernels() -> int:
    """Release the registered GPU arrays of the vortex-ring kernels if loaded [B]."""
    ring_kernels = sys.modules.get("ventorum.gpu.ring_kernels")
    if ring_kernels is None:
        return 0
    return int(ring_kernels.release_gpu())


def _release_tenuon_geometry() -> int:
    """Release the cached Tenuon panel geometry handles if the module is loaded [B]."""
    module = sys.modules.get("ventorum.panel3d.kernels_tenuon")
    if module is None:
        return 0
    return int(module.release_geometry())


def release() -> int:
    """Release cached GPU data (lattices, 3D panel cache, ring arrays and Tenuon panel geometry) and empty the pool.

    The CPU lattices stay in the lattice cache, and CPU-only entries stay in
    the 3D panel cache. GPU entries of the 3D panel cache, registered
    vortex-ring device arrays and cached Tenuon panel geometry handles are
    removed because they keep matrices, factorisations and geometry on the
    GPU. The Tenuon lattice tables are part of the GPU data of the cached
    lattices and leave with them. A later GPU solve builds its GPU data again;
    its results do not change. Without a GPU, the function does nothing.

    The release changes the free device memory, so the next device memory
    check of the solve that calls it (the second try of a GPU path after a
    short device memory) reads the free memory again
    (:func:`ventorum.utils.validation._forget_free_device_memory`).

    Returns
    -------
    int
        The bytes of the released GPU data (cached lattices, 3D panel cache,
        vortex-ring arrays and Tenuon panel geometry) [B].
    """
    freed = 0
    for lat in _cached_lattices():
        size = lattice_bytes(lat)
        if drop(lat):
            freed += size
    freed += _release_panel3d()
    freed += _release_ring_kernels()
    freed += _release_tenuon_geometry()
    _empty_pool()
    validation = sys.modules.get("ventorum.utils.validation")
    if validation is not None:
        validation._forget_free_device_memory()
    return freed
