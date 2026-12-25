# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Vortex-filament kernels for the lattice solvers.

All solvers use one horseshoe shape (a "bent" horseshoe)::

    infinity --(along d)--> TE_a --(along chord)--> A --(bound)--> B
             --(along chord)--> TE_b --(along d)--> infinity

* ``A -> B`` is the bound vortex (on the 1/4-chord line of the panel).
* ``TE_a -> A`` and ``B -> TE_b`` follow the local chord to the trailing edge.
  They stay in the plane of the wing, so a control point never sits just
  below or above a trailing leg. The old straight legs, which left the bound
  vortex along the free stream, did that at angle of attack and made the
  matrix near-singular for narrow panels.
* From the trailing edge the legs go to infinity along the wake direction
  ``d`` (the free-stream direction). In ground effect the free stream is
  parallel to the ground, so the wake is parallel to the ground too.

Image systems (ground plane) and y-symmetry are handled by the caller, which
gives extra "source" horseshoes with a sign of +1 or -1.

The reference kernels of this module are plain numpy; the production paths
call the Numba, Cython or PyTorch backends. The numpy kernels process the evaluation points in chunks,
so memory stays bounded for large lattices.

Regularisation: each source has a core radius ``rc``. The core acts on the
distance ``D`` from the point to the finite filament (not on the distance
``h`` from the extended line of the filament):

* Over the filament (the foot of the perpendicular from the point lies on
  the segment, or the point is in front of the start of a semi-infinite
  line), ``D = h``. The finite-segment kernel uses the denominator
  ``|r1 x r2|^2 + (rc |r0|)^2`` and the semi-infinite kernel uses
  ``|d x r|^2 + rc^2``. This is the exact law times ``h^2 / (h^2 + rc^2)``.
* Outside the filament, ``D`` is the distance to the nearest end point, and
  the velocity is the exact law times ``D^2 / (D^2 + rc^2)``. The exact law
  there is computed in a form without cancellation: for a segment
  ``(r1 x r2) (|r1| + |r2|) / (4 pi |r1| |r2| (|r1| |r2| + r1 . r2))``, for a
  semi-infinite line ``(d x r) / (4 pi |r| (|r| - d . r))``.

The factor ``D^2 / (D^2 + rc^2)`` is the Scully core profile (the case
n = 1 of the Vatistas family). ``D^2`` and its first derivative are
continuous at the end points, so the velocity and its derivatives with
respect to the geometry have no jump there. A point on the extended line of
a filament, outside the filament, gets the exact law times the factor; the
core does not remove its velocity. When ``rc`` is much smaller than ``D``,
the kernels are the exact Biot-Savart law.

References
----------
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge University
  Press, 2001: the Biot-Savart law of a straight vortex segment and of a
  semi-infinite vortex, and the horseshoe vortex.
* L. Rosenhead, "The spread of vorticity in the wake behind a cylinder",
  Proceedings of the Royal Society of London A 127 (1930) 590-612: a
  positive term in the denominator of the Biot-Savart law removes the
  singularity on the filament. R. Krasny, "Desingularization of periodic
  vortex sheet roll-up", Journal of Computational Physics 65 (1986)
  292-313, uses the same idea for vortex sheets. The core term of Ventorum is a
  regularisation of this kind; its form above and the size of the
  cross-surface core (half the strip width, from a core-size study) are
  choices of Ventorum, verified against the exact law in the tests.
* M. P. Scully, "Computation of helicopter rotor wake geometry and its
  influence on rotor harmonic airloads", ASRL TR 178-1, Massachusetts
  Institute of Technology, 1975: the core velocity profile
  ``r^2 / (r^2 + rc^2)``.
* G. H. Vatistas, V. Kozel and W. C. Mih, "A simpler model for concentrated
  vortices", Experiments in Fluids 11 (1991) 73-76: the family of core
  profiles; its case n = 1 is the Scully profile.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from ventorum.aero import vortex_numba as _nb
from ventorum.core.errors import ValidityError
from ventorum.hardware.profile import active_profile as _active_profile
from ventorum.hardware.profile import size_class as _size_class
from ventorum.hardware.profile import tuned_setting as _tuned_setting
from ventorum.utils import tenuon as _tn_probe
from ventorum.utils.parallel import _local as _parallel_local

try:
    from ventorum.aero import vortex_cython as _cy
    _HAVE_CYTHON = True
except ImportError:  # pragma: no cover - the extension is optional
    _cy = None
    _HAVE_CYTHON = False

# PyTorch is optional and slow to import (seconds), so the torch backend
# loads it on its first use only (see _torch). _HAVE_TORCH only says that the
# package is installed; _torch() sets it to False if the import fails.
_HAVE_TORCH = importlib.util.find_spec("torch") is not None
_th = None


def _torch():
    """Return the module :mod:`ventorum.aero.vortex_torch`; import it on the first call.

    Raises
    ------
    ValueError
        If PyTorch is not installed or cannot be imported.
    """
    global _th, _HAVE_TORCH
    if _th is None:
        mod = None
        if _HAVE_TORCH:
            try:
                from ventorum.aero import vortex_torch as mod
            except ImportError:  # pragma: no cover - a broken torch installation
                mod = None
        if mod is None or not mod.HAVE_TORCH:
            _HAVE_TORCH = False
            raise ValueError("The torch kernel backend needs the torch package.")
        _th = mod
    return _th


# Tenuon is optional and loads on its first use (see _tenuon).
_tn = None


def _tenuon():
    """Return the module :mod:`ventorum.aero.vortex_tenuon`; import it on the first call.

    Raises
    ------
    RuntimeError
        If Tenuon is not installed or its capability probe fails.
    """
    global _tn
    if _tn is None:
        _tn_probe.require()
        from ventorum.aero import vortex_tenuon as _mod

        _tn = _mod
    return _tn


# How the Cython kernels use threads. With OpenMP, the kernel splits its
# rows itself (num_threads). Without OpenMP (the default macOS build, see
# setup.py), Ventorum splits the rows into blocks and runs one kernel call per
# block on Python threads; the kernels release the GIL, so the blocks run in
# parallel. Each row is computed alone, so both paths give the same bits.
_CY_OPENMP = bool(_HAVE_CYTHON and _cy.openmp_enabled())

# Arguments of each Cython kernel that have one row per evaluation point.
_CY_ROW_ARGS = {
    "fold_wake_kernel": (0,),
    "induced_velocity_kernel": (0, 9, 10),
    "normal_influence_kernel": (0, 1, 12, 13),
    "velocity_tensor_kernel": (0, 9, 10),
    "velocity_unknowns_kernel": (0, 11, 12),
    "trefftz_normalwash_kernel": (0, 1, 7, 8),
}
_CY_MIN_ROWS = 8  # smallest block of rows for one Python thread
_cy_pool: ThreadPoolExecutor | None = None
_cy_pool_lock = threading.Lock()

_INV_4PI = 1.0 / (4.0 * np.pi)
_INV_2PI = 1.0 / (2.0 * np.pi)

# Target number of float64 values per temporary array in a chunk.
_CHUNK_BUDGET = 2_000_000

# Kernel backend: "numba" (compiled, parallel), "cython" (compiled C with
# OpenMP threads), "torch" (PyTorch tensors on the CPU or on a CUDA GPU) or
# "numpy" (the reference). "auto" selects the platform default or the machine
# profile. The environment variable VENTORUM_KERNEL sets the start value.
_KERNEL_BACKENDS = ("auto", "numba", "numpy", "cython", "torch", "tenuon")
_kernel_backend = os.environ.get("VENTORUM_KERNEL", "auto").lower()
if _kernel_backend not in _KERNEL_BACKENDS:
    _kernel_backend = "auto"
# Kernel backend of the calling thread only (see _backend_in_this_thread).
_thread_backend = threading.local()


@contextlib.contextmanager
def _backend_in_this_thread(name: str):
    """Use the kernel backend *name* in the calling thread; the setting of the process does not change.

    The parity checks of Tenuon compute their numpy references with it, so
    the solves of the other threads keep their kernels during a check.
    """
    old = getattr(_thread_backend, "name", None)
    _thread_backend.name = name
    try:
        yield
    finally:
        _thread_backend.name = old


def _backend_setting() -> str:
    """Return the kernel backend setting that applies in the calling thread (``"auto"`` is not resolved)."""
    return getattr(_thread_backend, "name", None) or _kernel_backend


def _tenuon_manual_ready() -> bool:
    """Return True when a forced Tenuon selection is available and has a parity record."""
    if not _tn_probe.available():
        return False
    from ventorum.utils import tenuon_parity as _tu_parity

    _tu_parity.ensure_parity()
    return True


def set_kernel_backend(name: str) -> None:
    """Select the vortex kernel backend: ``"auto"``, ``"numba"``, ``"numpy"``, ``"cython"``, ``"torch"`` or ``"tenuon"``."""
    key = str(name).lower()
    if key not in _KERNEL_BACKENDS:
        raise ValueError(f"Unknown kernel backend {name!r}; use one of {_KERNEL_BACKENDS}.")
    if key == "numba" and not _nb.HAVE_NUMBA:
        raise ValueError("The Numba kernel backend needs the numba package.")
    if key == "cython" and not _HAVE_CYTHON:
        raise ValueError("The Cython kernel backend needs the compiled ventorum.aero.vortex_cython extension.")
    if key == "torch":
        if not _HAVE_TORCH:
            raise ValueError("The torch kernel backend needs the torch package.")
        _torch()  # import it now, so that a broken installation fails here
    if key == "tenuon":
        if not _tn_probe.available():
            raise ValueError("The tenuon kernel backend needs the tenuon package.")
        _tenuon_manual_ready()  # runs the parity check once without a record
    global _kernel_backend
    _kernel_backend = key


def get_kernel_backend() -> str:
    """Return the kernel backend in use.

    For a forced backend (``set_kernel_backend``), it returns that backend.
    With ``"auto"``, it returns the default of the platform (see
    :func:`_default_backend`), not the profile.
    """
    setting = _backend_setting()
    if setting == "numpy":
        return "numpy"
    if setting == "cython" and _HAVE_CYTHON:
        return "cython"
    if setting == "torch" and _HAVE_TORCH:
        return "torch"
    if setting == "tenuon" and _tenuon_manual_ready():
        return "tenuon"
    if setting == "numba" and _nb.HAVE_NUMBA:
        return "numba"
    return _default_backend()


# The four kernel functions and their keys in the machine profile.
KERNELS = ("tensor", "influence", "induced", "trefftz")


def _is_macos() -> bool:
    """Return True when this process runs on macOS."""
    return sys.platform == "darwin"


def _default_backend() -> str:
    """Return the default backend when no profile matches.

    On macOS, Numba comes first (the Cython build has no OpenMP there, see
    docs/user/performance_limits.md). On other systems, Cython comes first
    (it was about 2 times faster than Numba on the one machine measured).
    """
    if _is_macos():
        if _nb.HAVE_NUMBA:
            return "numba"
        if _HAVE_CYTHON:
            return "cython"
        return "numpy"
    if _HAVE_CYTHON:
        return "cython"
    if _nb.HAVE_NUMBA:
        return "numba"
    return "numpy"


def kernel_backend_for(kernel: str, n_panels: int | None = None) -> str:
    """Return the backend ("numba", "cython", "torch", "tenuon" or "numpy") for one kernel call.

    A forced backend (``set_kernel_backend``) applies to all kernels. With
    ``"auto"``, the machine profile gives the backend for the kernel and the
    size class. Without a profile, or when the profile names a backend that
    is not available, the default of the platform is used. A tuned
    ``"tenuon"`` entry is used only when the capability probe passes and the
    active machine profile holds a valid Tenuon parity record.

    Parameters
    ----------
    kernel : str
        One of ``"tensor"``, ``"influence"``, ``"induced"``, ``"trefftz"``.
    n_panels : int or None
        Panel count that selects the size class. None means the thread-local
        value of ``ventorum.utils.parallel.solve_threads``, else small.

    Returns
    -------
    str
        The backend name.
    """
    if kernel not in KERNELS:
        raise ValueError(f"Unknown kernel {kernel!r}; use one of {KERNELS}.")
    if _backend_setting() != "auto":
        # A forced backend that is not available (for example VENTORUM_KERNEL=cython
        # without the compiled extension) falls back as in get_kernel_backend.
        return get_kernel_backend()
    hint = getattr(_parallel_local, "n_panels", None)
    cls = _size_class(hint if hint is not None else n_panels)
    return _usable_backend(_tuned_setting("kernels", cls, kernel, default=None))


def _usable_backend(backend: object) -> str:
    """Return the *backend* of a machine profile when it can run, else the default of the platform."""
    if backend == "tenuon":
        from ventorum.utils import tenuon_parity as _tu_parity

        if not _tu_parity.tuned_tenuon_allowed():
            return _default_backend()
        return "tenuon"
    if (backend not in ("numba", "cython", "torch", "numpy")
            or (backend == "cython" and not _HAVE_CYTHON)
            or (backend == "torch" and not _HAVE_TORCH)
            or (backend == "numba" and not _nb.HAVE_NUMBA)):
        return _default_backend()
    return backend


def _all_kernel_backends(n_panels: int | None = None) -> dict[str, str]:
    """Return :func:`kernel_backend_for` of each kernel, with one read of the setting and of the machine profile."""
    if _backend_setting() != "auto":
        return dict.fromkeys(KERNELS, get_kernel_backend())
    hint = getattr(_parallel_local, "n_panels", None)
    tuned = _tuned_setting("kernels", _size_class(hint if hint is not None else n_panels), default=None)
    names = tuned if isinstance(tuned, dict) else {}
    return {kernel: _usable_backend(names.get(kernel)) for kernel in KERNELS}


def _kernel_backends_for(n_panels: int | None = None, batched=()) -> dict[str, str]:
    """Return the backend of each vortex kernel, for the dispatch record of a result.

    Parameters
    ----------
    n_panels : int or None, optional
        Panel count that selects the size class (see
        :func:`kernel_backend_for`). None means the thread-local value of
        ``ventorum.utils.parallel.solve_threads``, else small.
    batched : collection of str, optional
        The kernels that ran as one batched Numba call for several cases of
        the solve (see :func:`_batch_kernel_record`). They get the name
        ``"numba-batch"`` (:data:`BATCH_BACKEND`).

    Returns
    -------
    dict of str to str
        Each kernel name of ``KERNELS`` (``"tensor"``, ``"influence"``,
        ``"induced"``, ``"trefftz"``) mapped to its backend (``"numba"``,
        ``"cython"``, ``"torch"``, ``"tenuon"``, ``"numpy"`` or
        ``"numba-batch"``).
    """
    return {k: BATCH_BACKEND if k in batched else name for k, name in _all_kernel_backends(n_panels).items()}


def _kernel_threads() -> int:
    """Return the kernel thread count of the calling thread.

    The count is the thread-local Numba setting that
    :func:`ventorum.utils.parallel.solve_threads` and
    :func:`ventorum.utils.parallel.case_executor` apply. The Cython
    kernels take it as their ``num_threads`` argument.
    """
    from ventorum.utils.parallel import kernel_threads
    return kernel_threads()


def _cython_pool() -> ThreadPoolExecutor:
    """Return the shared thread pool for the Cython row blocks (created on first use)."""
    global _cy_pool
    if _cy_pool is None:
        with _cy_pool_lock:
            if _cy_pool is None:
                from ventorum.utils.parallel import cpu_cores
                _cy_pool = ThreadPoolExecutor(max_workers=cpu_cores(), thread_name_prefix="ventorum-cython")
    return _cy_pool


def _cy_call(name: str, *args, **kwargs) -> np.ndarray:
    """Call the Cython kernel *name* with the kernel threads of the calling thread.

    With OpenMP the kernel gets the thread count. Without OpenMP the rows
    are split into blocks that run on Python threads (see ``_CY_OPENMP``).
    The keyword arguments (the leg nodes) go to every call unchanged.
    """
    kernel = getattr(_cy, name)
    threads = _kernel_threads()
    if _CY_OPENMP:
        return kernel(*args, threads, **kwargs)
    rows = _CY_ROW_ARGS[name]
    m = args[rows[0]].shape[0]
    blocks = min(threads, m // _CY_MIN_ROWS)
    if blocks <= 1:
        return kernel(*args, 1, **kwargs)
    edges = np.linspace(0, m, blocks + 1).astype(int)

    def run(k: int) -> np.ndarray:
        i0, i1 = edges[k], edges[k + 1]
        part = list(args)
        for r in rows:
            part[r] = args[r][i0:i1]
        return kernel(*part, 1, **kwargs)

    return np.concatenate(list(_cython_pool().map(run, range(blocks))), axis=0)


def _cy_has_kinks() -> bool:
    """Return True if the compiled Cython kernels take the leg nodes (``a_kink``, ``b_kink``)."""
    return bool(_HAVE_CYTHON and getattr(_cy, "has_leg_kinks", lambda: False)())


def _cy_has_chains() -> bool:
    """Return True if the compiled Cython kernels take the leg chains (``leg_next``)."""
    return bool(_HAVE_CYTHON and getattr(_cy, "has_leg_chains", lambda: False)())


def _kernel_call(name: str, backend: str, args: tuple, parts: int, kin: tuple) -> np.ndarray:
    """Call the compiled kernel *name* of *backend* on the packed *args* with the part selector *parts*.

    *kin* is the tuple of :func:`ventorum.aero.vortex_numba.pack_kinks`:
    ``(a_kink, b_kink, has_kinks, a_end, b_end, leg_next, has_chains)``.
    Without nodes the Cython and torch kernels get the arguments of the
    kernels without nodes, and without chains the arguments without chains.
    A Cython build without node or chain support (compiled from an older
    source) is not used for such a set: the Numba kernel computes it.
    """
    a_k, b_k, kink, a_e, b_e, nxt, chain = kin
    if backend == "cython" and ((kink and not _cy_has_kinks()) or (chain and not _cy_has_chains())):
        backend = "numba"
    if backend in ("torch", "tenuon", "cython"):
        kw = {}
        if kink:
            kw = {"a_kink": a_k, "b_kink": b_k}
        if chain:
            kw.update(a_end=a_e, b_end=b_e, leg_next=nxt)
        if backend == "torch":
            return getattr(_torch(), name)(*args, parts, **kw)
        if backend == "tenuon":
            return getattr(_tenuon(), name)(*args, parts, **kw)
        return _cy_call(name, *args, parts, **kw)
    return getattr(_nb, name)(*args, parts, a_k, b_k, kink, a_e, b_e, nxt, chain)


def _normal_influence(backend: str, args: tuple, parts: int, kin: tuple) -> np.ndarray:
    """Call the normal-influence kernel of *backend* on the packed *args* with the part selector *parts*."""
    return _kernel_call("normal_influence_kernel", backend, args, parts, kin)


@dataclass(slots=True)
class HorseshoeSet:
    """A set of bent horseshoe vortices (the "sources").

    Attributes
    ----------
    a, b : (n, 3)
        Bound-vortex end points. Positive circulation runs from ``a`` to ``b``.
    a_te, b_te : (n, 3)
        Trailing-edge points where the legs turn into the wake.
    wake_dir : (n, 3)
        Unit wake direction for each horseshoe (image horseshoes in a ground
        plane have the reflected direction).
    rc : (n,)
        Core radius of each horseshoe [m].
    sign : (n,)
        Multiplier on the circulation (+1 real, -1 ground image).
    column : (n,)
        Index of the unknown that gives this horseshoe its circulation.
    group : (n,) or None
        Surface index of each horseshoe (images keep the index of their
        surface). Used for the cross-surface core, see :class:`Targets`.
    a_kink, b_kink : (n, 3) or None
        Nodes of the chordwise legs. The left leg runs ``a_te -> a_kink ->
        a`` and the right leg ``b -> b_kink -> b_te``: one extra straight
        segment per leg. A horseshoe with straight legs has ``a_kink`` equal
        to ``a_te`` and ``b_kink`` equal to ``b_te``, bit for bit; its legs
        are then computed as without the nodes. None means no horseshoe of
        the set has a node.
    leg_next : (n,) bool or None
        Node chains of the legs (needs ``a_kink``). Where ``leg_next[j]`` is
        True, the legs of horseshoe ``j`` end at the bound points of
        horseshoe ``j + 1`` and continue on its legs: the left leg runs
        ``(left leg of j + 1) -> a[j + 1] -> a_kink[j] -> a[j]``, the right
        leg ``b[j] -> b_kink[j] -> b[j + 1] -> (right leg of j + 1)``. The
        chain ends at a horseshoe with ``leg_next`` False, whose legs end at
        its trailing-edge points. The horseshoes of one chain have the same
        trailing-edge points, wake direction and core group. Each segment of
        a chain has the core of the horseshoe that owns it (the one whose
        bound point starts it), so the segments are shared filaments, as in
        a vortex-ring lattice (Katz and Plotkin 2001, section 12.3). A node
        equal to the end of its segment adds no segment. None means no
        chains.
    """

    a: np.ndarray
    b: np.ndarray
    a_te: np.ndarray
    b_te: np.ndarray
    wake_dir: np.ndarray
    rc: np.ndarray
    sign: np.ndarray
    column: np.ndarray
    group: np.ndarray | None = None
    a_kink: np.ndarray | None = None
    b_kink: np.ndarray | None = None
    leg_next: np.ndarray | None = None

    @property
    def n(self) -> int:
        """Return the number of horseshoes."""
        return int(self.a.shape[0])

    @property
    def has_kinks(self) -> bool:
        """Return True if the set has leg nodes (``a_kink`` and ``b_kink`` are not None)."""
        return self.a_kink is not None

    def kinks(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the leg nodes ``(a_kink, b_kink)``; without nodes, ``(a_te, b_te)``."""
        if self.a_kink is None:
            return self.a_te, self.b_te
        return self.a_kink, self.b_kink

    @property
    def has_chains(self) -> bool:
        """Return True if some legs continue on the legs of the next horseshoe (see ``leg_next``)."""
        return self.leg_next is not None and bool(np.any(self.leg_next))

    def chain_flags(self) -> np.ndarray:
        """Return ``leg_next`` as a bool array, shape (n,) (all False without chains)."""
        if self.leg_next is None:
            return np.zeros(self.n, dtype=bool)
        return np.asarray(self.leg_next, dtype=bool)

    def leg_ends(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the aft end points ``(a_end, b_end)`` [m] of the own leg segments, shape (n, 3).

        The own segments of the left leg of horseshoe ``j`` run ``a_end ->
        a_kink -> a``, those of the right leg ``b -> b_kink -> b_end``.
        ``a_end`` is ``a[j + 1]`` where ``leg_next[j]`` is True, else
        ``a_te[j]`` (the same for ``b_end``). Without chains the arrays are
        ``a_te`` and ``b_te``.
        """
        if not self.has_chains:
            return self.a_te, self.b_te
        return chain_ends(self.a, self.b, self.a_te, self.b_te, self.leg_next)

    def kinked(self) -> np.ndarray:
        """Return the indices of the horseshoes whose own legs have an aft segment (node to end), shape (k,)."""
        if self.a_kink is None:
            return np.zeros(0, dtype=np.int64)
        a_e, b_e = self.leg_ends()
        return np.flatnonzero(np.any(self.a_kink != a_e, axis=1) | np.any(self.b_kink != b_e, axis=1))

    def concatenate(self, other: HorseshoeSet) -> HorseshoeSet:
        """Return a new set with the horseshoes of this set, then of *other*."""
        kinks = self.has_kinks or other.has_kinks
        chains = self.has_chains or other.has_chains
        return HorseshoeSet(
            a=np.vstack([self.a, other.a]),
            b=np.vstack([self.b, other.b]),
            a_te=np.vstack([self.a_te, other.a_te]),
            b_te=np.vstack([self.b_te, other.b_te]),
            wake_dir=np.vstack([self.wake_dir, other.wake_dir]),
            rc=np.concatenate([self.rc, other.rc]),
            sign=np.concatenate([self.sign, other.sign]),
            column=np.concatenate([self.column, other.column]),
            group=(None if self.group is None or other.group is None
                   else np.concatenate([self.group, other.group])),
            a_kink=np.vstack([self.kinks()[0], other.kinks()[0]]) if kinks else None,
            b_kink=np.vstack([self.kinks()[1], other.kinks()[1]]) if kinks else None,
            leg_next=np.concatenate([self.chain_flags(), other.chain_flags()]) if chains else None,
        )


def chain_ends(a, b, a_te, b_te, leg_next) -> tuple[np.ndarray, np.ndarray]:
    """Return the aft end points of the own leg segments (see :meth:`HorseshoeSet.leg_ends`).

    Parameters
    ----------
    a, b, a_te, b_te : numpy.ndarray
        Bound-vortex and trailing-edge points [m], shape (n, 3).
    leg_next : numpy.ndarray
        Chain flags, shape (n,).

    Returns
    -------
    a_end, b_end : numpy.ndarray
        ``a[j + 1]`` (``b[j + 1]``) where ``leg_next[j]`` is True, else the
        trailing-edge point [m], shape (n, 3).
    """
    nxt = np.asarray(leg_next, dtype=bool)[:, None]
    a_next = np.concatenate([a[1:], a[-1:]])
    b_next = np.concatenate([b[1:], b[-1:]])
    return np.where(nxt, a_next, a_te), np.where(nxt, b_next, b_te)


def chain_depth(leg_next: np.ndarray) -> np.ndarray:
    """Return per horseshoe the number of horseshoes after it on its leg chain.

    Parameters
    ----------
    leg_next : numpy.ndarray
        Chain flags of :class:`HorseshoeSet`, shape (n,).

    Returns
    -------
    numpy.ndarray
        Integer depth, shape (n,): 0 at the end of a chain and on a
        horseshoe without a chain, ``depth[j + 1] + 1`` where
        ``leg_next[j]`` is True.
    """
    nxt = np.asarray(leg_next, dtype=bool)
    depth = np.zeros(nxt.size, dtype=np.int64)
    for j in range(nxt.size - 2, -1, -1):
        if nxt[j]:
            depth[j] = depth[j + 1] + 1
    return depth


def chain_position(leg_next: np.ndarray) -> np.ndarray:
    """Return per horseshoe the number of horseshoes before it on its leg chain, shape (n,)."""
    nxt = np.asarray(leg_next, dtype=bool)
    pos = np.zeros(nxt.size, dtype=np.int64)
    for j in range(1, nxt.size):
        if nxt[j - 1]:
            pos[j] = pos[j - 1] + 1
    return pos


def _halves(hs: HorseshoeSet) -> tuple[HorseshoeSet, HorseshoeSet] | None:
    """Split a ground source set (the real horseshoes, then their images) into its two halves.

    The real half is the first ``n // 2`` horseshoes, the image half the rest
    (see :func:`ventorum.aero.system.build_sources`). The fields of each half
    are views of the fields of *hs*, so the split copies nothing.

    Parameters
    ----------
    hs : HorseshoeSet
        Source set with an even number of horseshoes: the real sources and
        their ground images.

    Returns
    -------
    tuple of (HorseshoeSet, HorseshoeSet) or None
        The real half and the image half, or None when the split is not
        valid: an odd number of horseshoes, or a leg chain that crosses from
        the real half into the image half (a chain ends at a trailing edge,
        so this does not occur for the lattice sets; the caller then keeps
        the uncached path).
    """
    n = hs.n
    if n < 2 or n % 2:
        return None
    half = n // 2
    if hs.leg_next is not None and bool(np.any(np.asarray(hs.leg_next, dtype=bool)[half - 1:half])):
        return None

    def part(i0: int, i1: int) -> HorseshoeSet:
        return HorseshoeSet(
            a=hs.a[i0:i1],
            b=hs.b[i0:i1],
            a_te=hs.a_te[i0:i1],
            b_te=hs.b_te[i0:i1],
            wake_dir=hs.wake_dir[i0:i1],
            rc=hs.rc[i0:i1],
            sign=hs.sign[i0:i1],
            column=hs.column[i0:i1],
            group=None if hs.group is None else hs.group[i0:i1],
            a_kink=None if hs.a_kink is None else hs.a_kink[i0:i1],
            b_kink=None if hs.b_kink is None else hs.b_kink[i0:i1],
            leg_next=None if hs.leg_next is None else hs.leg_next[i0:i1],
        )

    return part(0, half), part(half, n)


def chain_suffix(x: np.ndarray, leg_next: np.ndarray, axis: int = 1) -> np.ndarray:
    """Return per horseshoe the sum of *x* over the horseshoes after it on its leg chain.

    ``out[j] = x[j + 1] + out[j + 1]`` where ``leg_next[j]`` is True, else
    zero. The sums run from the end of each chain to its start.

    Parameters
    ----------
    x : numpy.ndarray
        Values per horseshoe along *axis* (for example the velocity of the
        own leg segments).
    leg_next : numpy.ndarray
        Chain flags, shape (n,).
    axis : int
        Axis of the horseshoes in *x*.

    Returns
    -------
    numpy.ndarray
        Array with the shape of *x*.
    """
    x = np.moveaxis(np.asarray(x), axis, 0)
    out = np.zeros_like(x)
    depth = chain_depth(leg_next)
    for t in range(1, int(depth.max(initial=0)) + 1):
        j = np.flatnonzero(depth == t)
        out[j] = x[j + 1] + out[j + 1]
    return np.moveaxis(out, 0, axis)


def chain_prefix(x: np.ndarray, leg_next: np.ndarray, axis: int = 0) -> np.ndarray:
    """Return per horseshoe the sum of *x* over it and the horseshoes before it on its leg chain.

    ``out[j] = x[j] + out[j - 1]`` where ``leg_next[j - 1]`` is True, else
    ``x[j]``. The own leg segments of horseshoe ``j`` are on the legs of
    every horseshoe before it on its chain: with the circulations as *x*,
    the result is the strength of these shared segments.

    Parameters
    ----------
    x : numpy.ndarray
        Values per horseshoe along *axis*.
    leg_next : numpy.ndarray
        Chain flags, shape (n,).
    axis : int
        Axis of the horseshoes in *x*.

    Returns
    -------
    numpy.ndarray
        Array with the shape of *x*.
    """
    x = np.moveaxis(np.asarray(x), axis, 0)
    out = x.copy()
    pos = chain_position(leg_next)
    for t in range(1, int(pos.max(initial=0)) + 1):
        j = np.flatnonzero(pos == t)
        out[j] = x[j] + out[j - 1]
    return np.moveaxis(out, 0, axis)


@dataclass(slots=True)
class Targets:
    """Evaluation points that belong to a surface.

    A vortex of one surface that acts on a point of another surface (for
    example a wing trailing vortex that passes through the tail) gets the
    extra core ``rc`` of the target point: ``rc_total^2 = rc_source^2 +
    rc_target^2``. The target core is a fraction of the target strip width,
    so the result does not depend on where a filament falls between two
    control points. Points of the same surface use the source core only.
    """

    group: np.ndarray   # (m,) group index of each point (surface index)
    rc: np.ndarray      # (m,) core radius added for sources of other surfaces [m]
    # Signed strip rows [1/m] and target panel indices. Only the square
    # boundary system uses them. Physical induced velocities stay unchanged.
    section: tuple[np.ndarray, np.ndarray] | None = None

    def rows(self, i0: int, i1: int) -> Targets:
        """Return the targets from index *i0* up to (not including) *i1*."""
        return Targets(group=self.group[i0:i1], rc=self.rc[i0:i1])


def _dot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[..., 0] * v[..., 0] + u[..., 1] * v[..., 1] + u[..., 2] * v[..., 2]


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    out = np.empty(np.broadcast_shapes(u.shape, v.shape))
    out[..., 0] = u[..., 1] * v[..., 2] - u[..., 2] * v[..., 1]
    out[..., 1] = u[..., 2] * v[..., 0] - u[..., 0] * v[..., 2]
    out[..., 2] = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    return out


def segment_velocity(
    P: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    rc: np.ndarray | float,
) -> np.ndarray:
    """Velocity at points *P* from unit-strength finite segments *A* -> *B*.

    The core acts on the distance from the point to the finite segment (see
    the module notes): over the segment the denominator is
    ``|r1 x r2|^2 + (rc |r0|)^2``; outside it the exact law is multiplied by
    ``D^2 / (D^2 + rc^2)``, with ``D`` the distance to the nearest end point.

    Parameters
    ----------
    P : numpy.ndarray
        Evaluation points [m], shape (m, 3).
    A, B : numpy.ndarray
        Segment end points [m], shape (n, 3).
    rc : numpy.ndarray or float
        Core radius [m], shape (n,), (m, n) or a scalar.

    Returns
    -------
    numpy.ndarray
        Induced velocity for unit circulation [m/s per m^2/s], shape (m, n, 3).
    """
    m, n = P.shape[0], A.shape[0]
    r1 = P[:, None, :] - A[None, :, :]
    r2 = P[:, None, :] - B[None, :, :]
    r0 = B - A
    # Speed trick: components of r1 x r2 in place (one temporary per component).
    # Formula: cr = r1 x r2 (Katz and Plotkin).
    r1x, r1y, r1z = r1[..., 0], r1[..., 1], r1[..., 2]
    r2x, r2y, r2z = r2[..., 0], r2[..., 1], r2[..., 2]
    cx = r1y * r2z
    cx -= r1z * r2y
    cy = r1z * r2x
    cy -= r1x * r2z
    cz = r1x * r2y
    cz -= r1y * r2x
    cr2 = cx * cx
    cr2 += cy * cy
    cr2 += cz * cz
    r0sq = r0[:, 0] * r0[:, 0] + r0[:, 1] * r0[:, 1] + r0[:, 2] * r0[:, 2]
    rc2 = _rc2(rc, m, n)
    # A tiny floor keeps the unit vectors finite when P is on an end point.
    # Speed trick: squared norms in place (no extra temporaries for the sums).
    d1 = r1x * r1x
    d1 += r1y * r1y
    d1 += r1z * r1z
    d1 += 1e-300
    d2 = r2x * r2x
    d2 += r2y * r2y
    d2 += r2z * r2z
    d2 += 1e-300
    n1 = np.sqrt(d1)
    n2 = np.sqrt(d2)
    # Outside the segment: the point is before A (r0 . r1 < 0) or after B
    # (r0 . r2 > 0). D^2 is the squared distance to the nearest end point.
    # Speed trick: the masks come first, so each branch runs only where needed.
    d01 = r0[None, :, 0] * r1x
    d01 += r0[None, :, 1] * r1y
    d01 += r0[None, :, 2] * r1z
    d02 = r0[None, :, 0] * r2x
    d02 += r0[None, :, 1] * r2y
    d02 += r0[None, :, 2] * r2z
    before = d01 < 0.0
    after = d02 > 0.0
    outside = before | after
    n_out = int(np.count_nonzero(outside))
    total = m * n
    k = np.empty((m, n))
    if n_out == 0:
        # All over the segment: inside law only.
        # Formula: k = proj / (4 pi (|r1 x r2|^2 + rc^2 |r0|^2)).
        # Speed trick: one reciprocal per norm (not six divisions).
        inv1 = 1.0 / n1
        inv2 = 1.0 / n2
        t = r1x * inv1
        t -= r2x * inv2
        proj = r0[None, :, 0] * t
        t = r1y * inv1
        t -= r2y * inv2
        proj += r0[None, :, 1] * t
        t = r1z * inv1
        t -= r2z * inv2
        proj += r0[None, :, 2] * t
        denom = cr2 + rc2 * r0sq
        ok = denom > 1e-300
        # Speed trick: indexed assignment (no safe-denominator temporary).
        k[~ok] = 0.0
        k[ok] = _INV_4PI * proj[ok] / denom[ok]
    elif n_out == total:
        # All outside the segment: outside law only.
        # Formula: k = (n1 + n2) / (4 pi n1 n2 e) D^2 / (D^2 + rc^2),
        # e = n1 n2 + r1 . r2 (no cancellation form).
        e = n1 * n2
        e += r1x * r2x
        e += r1y * r2y
        e += r1z * r2z
        D2 = np.where(before, d1, d2)
        ok = e > 1e-300
        k[~ok] = 0.0
        denom2 = D2 + rc2
        D2 /= denom2
        k[ok] = _INV_4PI * (n1[ok] + n2[ok]) / (n1[ok] * n2[ok] * e[ok]) * D2[ok]
    elif n_out < 0.1 * total:
        # Speed trick: outside fraction is small, so the outside law runs
        # on flat indexed blocks only (few pairs, contiguous per block).
        inv1 = 1.0 / n1
        inv2 = 1.0 / n2
        t = r1x * inv1
        t -= r2x * inv2
        proj = r0[None, :, 0] * t
        t = r1y * inv1
        t -= r2y * inv2
        proj += r0[None, :, 1] * t
        t = r1z * inv1
        t -= r2z * inv2
        proj += r0[None, :, 2] * t
        denom = cr2 + rc2 * r0sq
        ok = denom > 1e-300
        k[~ok] = 0.0
        k[ok] = _INV_4PI * proj[ok] / denom[ok]
        idx = np.flatnonzero(outside)
        r1b = r1.reshape(-1, 3)[idx]
        r2b = r2.reshape(-1, 3)[idx]
        n1b = n1.flat[idx]
        n2b = n2.flat[idx]
        D2b = np.where(d01.flat[idx] < 0.0, d1.flat[idx], d2.flat[idx])
        eb = n1b * n2b + (r1b[:, 0] * r2b[:, 0] + r1b[:, 1] * r2b[:, 1] + r1b[:, 2] * r2b[:, 2])
        if rc2.size == total:
            rcb = rc2.flat[idx]
        else:
            rcb = np.asarray(rc2).ravel()[idx % n]
        okb = eb > 1e-300
        k.flat[idx[~okb]] = 0.0
        v = idx[okb]
        ev, Dv, rv = eb[okb], D2b[okb], rcb[okb]
        a1, a2 = n1b[okb], n2b[okb]
        k.flat[v] = _INV_4PI * (a1 + a2) / (a1 * a2 * ev) * (Dv / (Dv + rv))
    elif n_out > 0.9 * total:
        # Speed trick: inside fraction is small, so the inside law runs
        # on flat indexed blocks only.
        e = n1 * n2
        e += r1x * r2x
        e += r1y * r2y
        e += r1z * r2z
        D2 = np.where(before, d1, d2)
        ok = e > 1e-300
        k[~ok] = 0.0
        denom2 = D2 + rc2
        D2 /= denom2
        ovalid = outside & ok
        k[ovalid] = _INV_4PI * (n1[ovalid] + n2[ovalid]) / (n1[ovalid] * n2[ovalid] * e[ovalid]) * D2[ovalid]
        idx = np.flatnonzero(~outside)
        r1b = r1.reshape(-1, 3)[idx]
        r2b = r2.reshape(-1, 3)[idx]
        n1b = n1.flat[idx]
        n2b = n2.flat[idx]
        cr2b = cr2.flat[idx]
        col = idx % n
        r0b = r0[col]
        if rc2.size == total:
            rcb = rc2.flat[idx]
        else:
            rcb = np.asarray(rc2).ravel()[col]
        r0sqb = r0sq[col]
        projb = (r0b[:, 0] * (r1b[:, 0] / n1b - r2b[:, 0] / n2b)
                 + r0b[:, 1] * (r1b[:, 1] / n1b - r2b[:, 1] / n2b)
                 + r0b[:, 2] * (r1b[:, 2] / n1b - r2b[:, 2] / n2b))
        denomb = cr2b + rcb * r0sqb
        okb = denomb > 1e-300
        k.flat[idx[~okb]] = 0.0
        k.flat[idx[okb]] = _INV_4PI * projb[okb] / denomb[okb]
    else:
        # Mixed fractions: both laws on all pairs, but with fewer
        # temporaries (in-place sums, indexed assignment, no safe arrays).
        inv1 = 1.0 / n1
        inv2 = 1.0 / n2
        t = r1x * inv1
        t -= r2x * inv2
        proj = r0[None, :, 0] * t
        t = r1y * inv1
        t -= r2y * inv2
        proj += r0[None, :, 1] * t
        t = r1z * inv1
        t -= r2z * inv2
        proj += r0[None, :, 2] * t
        denom = cr2 + rc2 * r0sq
        ok = denom > 1e-300
        k[~ok] = 0.0
        k[ok] = _INV_4PI * proj[ok] / denom[ok]
        e = n1 * n2
        e += r1x * r2x
        e += r1y * r2y
        e += r1z * r2z
        D2 = np.where(before, d1, d2)
        ok_out = outside & (e > 1e-300)
        k[outside & ~ok_out] = 0.0
        denom2 = D2 + rc2
        D2 /= denom2
        k[ok_out] = _INV_4PI * (n1[ok_out] + n2[ok_out]) / (n1[ok_out] * n2[ok_out] * e[ok_out]) * D2[ok_out]
    out = np.empty_like(r1)
    out[..., 0] = cx * k
    out[..., 1] = cy * k
    out[..., 2] = cz * k
    return out


def ray_velocity(
    P: np.ndarray,
    A: np.ndarray,
    d: np.ndarray,
    rc: np.ndarray | float,
) -> np.ndarray:
    """Velocity at *P* from unit-strength semi-infinite lines that start at *A*.

    The vorticity points along the unit vector *d* (from *A* to infinity).
    The core acts on the distance from the point to the line (see the module
    notes): in front of the start point (``d . r >= 0``) the denominator is
    ``|d x r|^2 + rc^2``; behind it the exact law is multiplied by
    ``D^2 / (D^2 + rc^2)`` with ``D = |r|``.

    Parameters
    ----------
    P : numpy.ndarray
        Evaluation points [m], shape (m, 3).
    A : numpy.ndarray
        Start points [m], shape (n, 3).
    d : numpy.ndarray
        Unit directions, shape (n, 3).
    rc : numpy.ndarray or float
        Core radius [m], shape (n,), (m, n) or a scalar.

    Returns
    -------
    numpy.ndarray
        Induced velocity for unit circulation [m/s per m^2/s], shape (m, n, 3).
    """
    m, n = P.shape[0], A.shape[0]
    r = P[:, None, :] - A[None, :, :]
    dd = d[None, :, :]
    rx, ry, rz = r[..., 0], r[..., 1], r[..., 2]
    dx, dy, dz = dd[..., 0], dd[..., 1], dd[..., 2]
    # Speed trick: components of d x r in place (one temporary per component).
    # Formula: cr = d x r (Katz and Plotkin).
    cx = dy * rz
    cx -= dz * ry
    cy = dz * rx
    cy -= dx * rz
    cz = dx * ry
    cz -= dy * rx
    cr2 = cx * cx
    cr2 += cy * cy
    cr2 += cz * cz
    # Speed trick: squared norm in place.
    D2 = rx * rx
    D2 += ry * ry
    D2 += rz * rz
    D2 += 1e-300
    rn = np.sqrt(D2)
    dr = dx * rx
    dr += dy * ry
    dr += dz * rz
    # Speed trick: the mask comes first, so each branch runs only where needed.
    behind = dr < 0.0
    n_beh = int(np.count_nonzero(behind))
    total = m * n
    rc2 = _rc2(rc, m, n)
    k = np.empty((m, n))
    if n_beh == 0:
        # All in front of the start point: inside law only.
        # Formula: k = (1 + d . r / |r|) / (4 pi (|d x r|^2 + rc^2)).
        cos_t = dr / rn
        denom = cr2 + rc2
        ok = denom > 1e-300
        k[~ok] = 0.0
        k[ok] = _INV_4PI * (1.0 + cos_t[ok]) / denom[ok]
    elif n_beh == total:
        # All behind the start point: outside law only.
        # Formula: k = D^2 / (4 pi |r| (|r| - d . r) (D^2 + rc^2)), D = |r|.
        e = rn * (rn - dr)
        ok = e > 1e-300
        k[~ok] = 0.0
        denom2 = D2 + rc2
        D2 /= denom2
        k[ok] = _INV_4PI / e[ok] * D2[ok]
    elif n_beh < 0.1 * total:
        # Speed trick: behind fraction is small, so the outside law runs
        # on flat indexed blocks only.
        cos_t = dr / rn
        denom = cr2 + rc2
        ok = denom > 1e-300
        k[~ok] = 0.0
        k[ok] = _INV_4PI * (1.0 + cos_t[ok]) / denom[ok]
        idx = np.flatnonzero(behind)
        rnb = rn.flat[idx]
        drb = dr.flat[idx]
        D2b = D2.flat[idx]
        eb = rnb * (rnb - drb)
        if rc2.size == total:
            rcb = rc2.flat[idx]
        else:
            rcb = np.asarray(rc2).ravel()[idx % n]
        okb = eb > 1e-300
        k.flat[idx[~okb]] = 0.0
        v = idx[okb]
        ev, Dv, rv = eb[okb], D2b[okb], rcb[okb]
        k.flat[v] = _INV_4PI / ev * (Dv / (Dv + rv))
    elif n_beh > 0.9 * total:
        # Speed trick: front fraction is small, so the inside law runs
        # on flat indexed blocks only.
        e = rn * (rn - dr)
        ok = e > 1e-300
        denom2 = D2 + rc2
        D2 /= denom2
        k[~ok] = 0.0
        ovalid = behind & ok
        k[ovalid] = _INV_4PI / e[ovalid] * D2[ovalid]
        idx = np.flatnonzero(~behind)
        drb = dr.flat[idx]
        rnb = rn.flat[idx]
        cr2b = cr2.flat[idx]
        if rc2.size == total:
            rcb = rc2.flat[idx]
        else:
            rcb = np.asarray(rc2).ravel()[idx % n]
        cosb = drb / rnb
        denomb = cr2b + rcb
        okb = denomb > 1e-300
        k.flat[idx[~okb]] = 0.0
        k.flat[idx[okb]] = _INV_4PI * (1.0 + cosb[okb]) / denomb[okb]
    else:
        # Mixed fractions: both laws on all pairs, but with fewer
        # temporaries (in-place sums, indexed assignment, no safe arrays).
        cos_t = dr / rn
        denom = cr2 + rc2
        ok = denom > 1e-300
        k[~ok] = 0.0
        k[ok] = _INV_4PI * (1.0 + cos_t[ok]) / denom[ok]
        e = rn * (rn - dr)
        ok_out = behind & (e > 1e-300)
        k[behind & ~ok_out] = 0.0
        denom2 = D2 + rc2
        D2 /= denom2
        k[ok_out] = _INV_4PI / e[ok_out] * D2[ok_out]
    out = np.empty_like(r)
    out[..., 0] = cx * k
    out[..., 1] = cy * k
    out[..., 2] = cz * k
    return out


def _rc2(rc, m: int, n: int) -> np.ndarray:
    """Squared core radius as an array that broadcasts to (m, n)."""
    rc = np.asarray(rc, dtype=float)
    if rc.ndim == 2:
        return rc ** 2
    return np.broadcast_to(rc ** 2, (n,))[None, :]


def _core(hs: HorseshoeSet, tg: Targets | None) -> np.ndarray:
    """Core radius per (point, source): (n,) or (m, n)."""
    if tg is None or hs.group is None:
        return hs.rc
    other = tg.group[:, None] != hs.group[None, :]
    return np.sqrt(hs.rc[None, :] ** 2 + np.where(other, tg.rc[:, None] ** 2, 0.0))


def _horseshoe_block(P: np.ndarray, hs: HorseshoeSet, tg: Targets | None = None) -> np.ndarray:
    """Unit-circulation velocity of every horseshoe at every point: (m, n, 3)."""
    a, b, a_te, b_te, d = hs.a, hs.b, hs.a_te, hs.b_te, hs.wake_dir
    rc = _core(hs, tg)
    a_k, b_k = hs.kinks()
    v = segment_velocity(P, a, b, rc)
    v += segment_velocity(P, a_k, a, rc)
    v += segment_velocity(P, b, b_k, rc)
    _add_kink_legs(v, P, hs, rc)
    _add_chain_legs(v, P, hs, rc)
    v += ray_velocity(P, b_te, d, rc)
    v -= ray_velocity(P, a_te, d, rc)
    return v


def _add_kink_legs(v: np.ndarray, P: np.ndarray, hs: HorseshoeSet, rc) -> None:
    """Add the aft segments ``a_end -> a_kink`` and ``b_kink -> b_end`` of the legs with a node to *v* (m, n, 3).

    The ends are the trailing-edge points, or on a chain the bound points of
    the next horseshoe (:meth:`HorseshoeSet.leg_ends`).
    """
    idx = hs.kinked()
    if idx.size == 0:
        return
    a_e, b_e = hs.leg_ends()
    rc_k = rc[:, idx] if np.ndim(rc) == 2 else np.broadcast_to(np.asarray(rc, dtype=float), (hs.n,))[idx]
    v[:, idx] += (segment_velocity(P, a_e[idx], hs.a_kink[idx], rc_k)
                  + segment_velocity(P, hs.b_kink[idx], b_e[idx], rc_k))


def _own_legs(P: np.ndarray, hs: HorseshoeSet, rc) -> np.ndarray:
    """Return the velocity of the own leg segments of every horseshoe (no bound vortex, no rays): (m, n, 3)."""
    a_k, b_k = hs.kinks()
    v = segment_velocity(P, a_k, hs.a, rc)
    v += segment_velocity(P, hs.b, b_k, rc)
    _add_kink_legs(v, P, hs, rc)
    return v


def _add_chain_legs(v: np.ndarray, P: np.ndarray, hs: HorseshoeSet, rc) -> None:
    """Add to *v* (m, n, 3) the leg segments that each horseshoe has from the horseshoes after it on its chain."""
    if not hs.has_chains:
        return
    v += chain_suffix(_own_legs(P, hs, rc), hs.leg_next, axis=1)


def _chunk_rows(m: int, n: int) -> int:
    # About 12 temporaries of shape (rows, n, 3) live at the same time.
    return max(1, min(m, _CHUNK_BUDGET // max(1, 36 * n)))


# Merge of coincident wake-ray pairs. In a vortex-lattice lattice the
# chordwise panels of one strip share their two trailing-edge points, and
# every wake ray leaves in the same wake direction. The panels of one strip
# therefore share their pair of semi-infinite wake rays when they also share
# the core radius and the core group. The merge evaluates each shared pair
# once (see _wake_pair_groups). It never changes a core radius or a group:
# sources merge only when their keys match bit for bit. Test hook: False
# keeps the unmerged source sets.
_WAKE_MERGE_ENABLED = True


def _wake_pair_groups(hs: HorseshoeSet) -> tuple[HorseshoeSet, np.ndarray] | None:
    """Group the sources whose pair of wake rays coincides.

    Two sources share their wake pair when their trailing-edge points
    (``a_te``, ``b_te``), wake direction, core radius and core group are
    equal bit for bit. The sign and the unknown column are not keys: the
    loads apply them when the pair is evaluated (see :func:`_induced_parts`). Sources come ordered strip by strip, so
    shared pairs form runs of equal rows; only runs merge (a non-adjacent
    duplicate keeps its own evaluation). The group index enters the key as
    a float; surface indices are far below 2**53, so the conversion is
    exact. A NaN key never merges.

    Parameters
    ----------
    hs : HorseshoeSet
        Source horseshoes.

    Returns
    -------
    tuple of (HorseshoeSet, numpy.ndarray) or None
        The representative set (first source of each pair, with unit sign
        and one column per pair) and the pair index of each source. None
        when every pair is unique (for example a lattice with one
        chordwise panel) or when the merge is disabled.
    """
    if not _WAKE_MERGE_ENABLED:
        return None
    n = hs.n
    if n < 2:
        return None
    # Distinct adjacent span stations rule out a shared pair. This is
    # usual for a lifting line and for an already merged wake.
    y = np.asarray(hs.a_te, dtype=float)[:, 1]
    if not (y[1:] == y[:-1]).any():
        return None
    key = np.concatenate(
        [np.asarray(hs.a_te, dtype=float), np.asarray(hs.b_te, dtype=float),
         np.asarray(hs.wake_dir, dtype=float),
         np.asarray(hs.rc, dtype=float).reshape(n, 1),
         (np.zeros((n, 1)) if hs.group is None
          else np.asarray(hs.group, dtype=np.int64).reshape(n, 1).astype(float))], axis=1)
    # Sources are ordered strip by strip, so shared pairs form runs of equal
    # rows. One adjacent-row comparison finds them (a NaN key never merges).
    same = np.all(key[1:] == key[:-1], axis=1)
    if not bool(np.any(same)):
        return None
    inverse = np.empty(n, dtype=np.int64)
    inverse[0] = 0
    inverse[1:] = np.cumsum(~same)
    first = np.flatnonzero(np.concatenate((np.ones(1, dtype=bool), ~same)))
    n_groups = int(first.size)
    rep = HorseshoeSet(
        a=np.asarray(hs.a)[first],
        b=np.asarray(hs.b)[first],
        a_te=np.asarray(hs.a_te)[first],
        b_te=np.asarray(hs.b_te)[first],
        wake_dir=np.asarray(hs.wake_dir)[first],
        rc=np.asarray(hs.rc, dtype=float)[first],
        sign=np.ones(n_groups),
        column=np.arange(n_groups),
        group=None if hs.group is None else np.asarray(hs.group)[first],
        a_kink=None if hs.a_kink is None else np.asarray(hs.a_kink)[first],
        b_kink=None if hs.b_kink is None else np.asarray(hs.b_kink)[first],
    )
    return rep, inverse


def _fixed_block(P: np.ndarray, hs: HorseshoeSet, tg: Targets | None = None) -> np.ndarray:
    """Unit-circulation velocity of the bound vortices and chordwise legs: (m, n, 3)."""
    rc = _core(hs, tg)
    a_k, b_k = hs.kinks()
    v = segment_velocity(P, hs.a, hs.b, rc)
    v += segment_velocity(P, a_k, hs.a, rc)
    v += segment_velocity(P, hs.b, b_k, rc)
    _add_kink_legs(v, P, hs, rc)
    _add_chain_legs(v, P, hs, rc)
    return v


def _wake_pair_table(P: np.ndarray, rep: HorseshoeSet, tg: Targets | None = None) -> np.ndarray:
    """Unit-circulation velocity of the wake-ray pairs of a representative set: (m, G, 3)."""
    rc = _core(rep, tg)
    return ray_velocity(P, rep.b_te, rep.wake_dir, rc) - ray_velocity(P, rep.a_te, rep.wake_dir, rc)


def _sweep_wake_pairs(hs: HorseshoeSet, cache: dict | None, key):
    """Reuse the representative geometry of a uniform wake in one sweep.

    The fixed kernel cache requires the same sources except for their
    directions. Give each case its own direction array. The cache can
    be shared by workers. Nonuniform directions can split a group.
    """
    if cache is None or not _WAKE_MERGE_ENABLED or not (hs.wake_dir == hs.wake_dir[:1]).all():
        return _wake_pair_groups(hs)
    cached = cache.get(key)
    if cached is not None:
        rep, inverse, first = cached
        return replace(rep, wake_dir=hs.wake_dir[first]), inverse
    grouped = _wake_pair_groups(hs)
    if grouped is not None:
        rep, inverse = grouped
        first = np.flatnonzero(np.diff(inverse, prepend=-1))
        cache[key] = rep, inverse, first
    return grouped


def _wake_influence(backend: str, args: tuple, kin: tuple, hs: HorseshoeSet, cache, cache_key) -> np.ndarray:
    """Return the wake influence [1/m], with each shared pair evaluated once.

    The representative kernel uses the same target cores and normal
    projection as the full source set. The fold reads each source's pair
    value, so signs and additions retain their original source order.
    The unmerged path remains available when no pair can be shared.
    """
    if backend == "cython" and not hasattr(_cy, "fold_wake_kernel"):
        return _normal_influence(backend, args, 2, kin)
    grouped = _sweep_wake_pairs(hs, cache, ("A_wake", cache_key))
    if grouped is None:
        return _normal_influence(backend, args, 2, kin)
    rep, inverse = grouped
    if args[0].shape[0] * rep.n * 8 > _CACHE_LIMIT_BYTES:
        return _normal_influence(backend, args, 2, kin)
    a, b, a_te, b_te, d, rc2, grp, sign = _nb.pack_sources(rep)
    pair_args = (args[0], args[1], a, b, a_te, b_te, d, rc2, grp, sign,
                 np.ascontiguousarray(rep.column, dtype=np.int64), rep.n, *args[12:])
    table = _normal_influence(backend, pair_args, 2, _nb.pack_kinks(rep))
    fold_args = (table, inverse, args[9], args[10], args[11])
    if backend == "numba":
        return _nb.fold_wake_kernel(*fold_args)
    if backend == "cython":
        return _cy_call("fold_wake_kernel", *fold_args)
    return _fold_columns(np.take(table, inverse, axis=1) * hs.sign[None, :], hs.column, args[11])


def horseshoe_velocity_tensor(P: np.ndarray, hs: HorseshoeSet, targets: Targets | None = None) -> np.ndarray:
    """Velocity at *P* per source horseshoe, with the source sign applied.

    Returns an array of shape ``(m, n_sources, 3)``. Use this only for small
    problems; the other functions do not store the full tensor.
    """
    m, n = P.shape[0], hs.n
    backend = kernel_backend_for("tensor", n)
    if backend in ("numba", "cython", "torch", "tenuon"):
        a, b, a_te, b_te, d, rc2, grp, sign = _nb.pack_sources(hs)
        tg_group, tg_rc2, use_tg = _nb.pack_targets(m, hs, targets)
        Pc = np.ascontiguousarray(P, dtype=float)
        return _kernel_call("velocity_tensor_kernel", backend,
                            (Pc, a, b, a_te, b_te, d, rc2, grp, sign, tg_group, tg_rc2, use_tg), 0,
                            _nb.pack_kinks(hs))
    out = np.empty((m, n, 3))
    step = _chunk_rows(m, n)
    for i0 in range(0, m, step):
        i1 = min(m, i0 + step)
        tg = targets.rows(i0, i1) if targets is not None else None
        out[i0:i1] = _horseshoe_block(P[i0:i1], hs, tg) * hs.sign[None, :, None]
    return out


# Largest cached tensor [bytes]. A larger problem is solved without the cache.
_CACHE_LIMIT_BYTES = 512 * 1024 ** 2


class KernelCache(dict):
    """Kernel cache of one sweep: the fixed parts of the vortex system, by key.

    A dict that also accepts weak references, so that a test or a caller
    can see when the cache is freed. :func:`kernel_cache_scope` gives a
    lattice a new kernel cache for one sweep only.
    """

    __slots__ = ("__weakref__",)


def new_kernel_cache() -> KernelCache:
    """Return a new kernel cache.

    Use this instead of ``KernelCache()`` in the other modules: a test that
    replaces :class:`KernelCache` to track the caches then sees them.
    """
    return KernelCache()


@contextlib.contextmanager
def kernel_cache_scope(lattice):
    """Give *lattice* a new kernel cache for the duration of the block.

    The block (a sweep) owns the cache. At the end of the block, the
    lattice gets its old ``kernel_cache`` value again (usually None).
    The results of the sweep keep the lattice in ``details["lattice"]``,
    but that lattice no longer refers to the kernel cache. Thus kept
    results do not keep the fixed influence matrices alive (about 38
    bytes per panel squared). The cache only changes how the fixed part
    is computed, not the values: the results of the sweep do not change.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice of the sweep (a copy that the caller owns, for example
        from :func:`ventorum.geometry.lattice_cache.get_or_build`).

    Yields
    ------
    KernelCache
        The new kernel cache, set as ``lattice.kernel_cache`` in the block.
    """
    previous = lattice.kernel_cache
    cache = KernelCache()
    lattice.kernel_cache = cache
    try:
        yield cache
    finally:
        lattice.kernel_cache = previous


# Whether the current block may keep the induced-velocity tensor in the kernel
# cache. The tensor is one matrix of the fixed legs per source and target
# component, so it is large. It pays only when several cases use it.
_tensor_cache_local = threading.local()


@contextlib.contextmanager
def _tensor_cache_policy(allow: bool):
    """Allow or forbid the induced-velocity tensor cache for the block.

    The tensor cache pays only when more than one case reads the same fixed
    tensor (see :func:`_induced`). The loads batch of one case has no such
    reuse, so it forbids the cache. The default (outside any block) is to
    allow it. Nested blocks restore the value of the outer block.

    Parameters
    ----------
    allow : bool
        True keeps the tensor in the kernel cache, False drops it after its
        one use.

    Yields
    ------
    None
    """
    previous = getattr(_tensor_cache_local, "allow", True)
    _tensor_cache_local.allow = bool(allow)
    try:
        yield
    finally:
        _tensor_cache_local.allow = previous


def _tensor_cache_allowed() -> bool:
    """Return True if the current block may keep the induced-velocity tensor in the kernel cache."""
    return getattr(_tensor_cache_local, "allow", True)


_CACHE_TAG = "kernel-backends"


def _kernel_cache_tag(cache_key: object, n: int) -> object:
    """Add the resolved kernel backends to a kernel cache key.

    The cached matrices and tensors depend on the backend that computed
    them. A caller can change the backend inside one cache scope, so the key
    names the backend of each kernel and the Tenuon capability set when
    Tenuon runs. An already tagged key is returned unchanged.
    """
    if cache_key is None:
        return None
    if isinstance(cache_key, tuple) and cache_key and cache_key[0] == _CACHE_TAG:
        return cache_key
    backends = tuple(_all_kernel_backends(n).items())
    build = None
    if any(b == "tenuon" for _, b in backends):
        build = _tn_probe.capability_key()
    return (_CACHE_TAG, backends, build, cache_key)


_WAKE_FOLD_MESSAGE = (
    "The projected VLM wake turns back over the wing at a curved trailing edge. "
    "Check the tip load on a second mesh. In free air, compare with wake_alignment='body'."
)


def _wake_outflow_width(
    left: np.ndarray, right: np.ndarray, direction: np.ndarray, normal: np.ndarray | None = None,
) -> np.ndarray:
    """Return the width of the wake that each strip sheds, measured in its own surface [m].

    The value is ``d . (t x n)``. ``t`` goes from the left end to the right
    end of the trailing edge of the strip, ``n`` is the strip normal and ``d``
    is the wake direction. ``t x n`` points out of the strip through its
    trailing edge. A positive width is an outflow edge: the stream leaves the
    surface there. A negative width is an inflow edge: the stream enters the
    surface through this part of the trailing edge, and a wake in the direction
    ``d`` then lies over the surface (see "Wake outflow in sideslip" in
    docs/theory/vortex_lattice.md).

    Parameters
    ----------
    left, right : numpy.ndarray
        Trailing-edge ends of the strips [m], shape (n, 3).
    direction : numpy.ndarray
        Unit wake direction [-], shape (3,).
    normal : numpy.ndarray or None, optional
        Unit normals of the strips [-], shape (n, 3). None uses the z axis (the
        plan view of a wing).

    Returns
    -------
    numpy.ndarray
        Signed widths [m], shape (n,).
    """
    t = right - left
    dx, dy, dz = direction
    if normal is None:
        return dx * t[:, 1] - dy * t[:, 0]
    # d . (t x n) = t . (n x d). The matrix gives n x d.
    return np.einsum("ij,ij->i", t, normal @ np.array([[0.0, -dz, dy], [dz, 0.0, -dx], [-dy, dx, 0.0]]))


def _check_wake_outflow(
    left: np.ndarray, right: np.ndarray, direction: np.ndarray, normal: np.ndarray | None = None,
    surface: np.ndarray | None = None,
) -> None:
    """Report a projected fold to the case setup for its trust notes.

    Use the bound and free legs of L. R. Miranda, R. D. Elliot and
    W. M. Baker (NASA CR-2865, 1977, Fig. 7). The outflow check is
    specific to Ventorum. Take the width of the wake of each strip
    (:func:`_wake_outflow_width`) with the strip normals *normal* [-]. A
    vertical strip has no width in the plan view, so its fold needs the
    normals. None uses the plan view.
    A change of sign of the width need not be a crossing in 3D.

    A fold is such a change where the right end of one strip is the left
    end of another strip, in any order of the strips. *surface* is the
    surface index of each strip [-], shape (n,), or None for one surface.
    Where the ends of three or more strips meet, only two strips of one
    surface can form a fold.
    """
    edge = right - left
    width = _wake_outflow_width(left, right, direction, normal)
    inflow = np.flatnonzero(~(width > 0.0))
    if not inflow.size:
        return
    # A fold needs an inflow strip. Take its neighbours at both ends: strip `first` ends where `second` starts.
    i, j = np.nonzero(np.all(right[inflow, None] == left, axis=2))
    k, m = np.nonzero(np.all(left[inflow, None] == right, axis=2))
    first, second = np.concatenate([inflow[i], m]), np.concatenate([j, inflow[k]])
    turn = (width[first] > 0.0) != (width[second] > 0.0)
    first, second = first[turn], second[turn]
    if surface is not None:
        ends = np.concatenate([left, right])
        count = np.count_nonzero(np.all(right[first, None] == ends, axis=2), axis=1)
        one_edge = (surface[first] == surface[second]) | (count == 2)
        first, second = first[one_edge], second[one_edge]
    # A sharp apex between opposite sweeps is not a rounded edge.
    forward = np.sum(edge[first] * edge[second], axis=1) > 0.0
    # Two straight tangent strips can have opposite widths at round-off.
    # Include the scale of the end points in the subtraction error [m].
    size = np.maximum(np.abs(left), np.abs(right)).sum(axis=1)
    tol = 8 * np.finfo(float).eps * size
    resolved = (abs(width[first]) > tol[first]) | (abs(width[second]) > tol[second])
    if np.any(forward & resolved):
        raise ValidityError(_WAKE_FOLD_MESSAGE)


def influence_matrix(
    P: np.ndarray,
    normals: np.ndarray,
    hs: HorseshoeSet,
    n_unknowns: int,
    targets: Targets | None = None,
    cache: dict | None = None,
    cache_key: object = None,
    *,
    ground: bool = False,
    margin: dict | None = None,
) -> np.ndarray:
    """Assemble the normal-velocity matrix and any local VLM boundary terms.

    Add the section correction once after the backend folds its sources.
    The fixed kernel cache contains only physical influences. Set *ground*
    when the second half of *hs* holds the ground images of the first half.
    Then the section correction is checked, and *margin*, if given, gets
    the smallest feedback margin [-] under the key ``"margin"``.
    """
    matrix = _normal_matrix(P, normals, hs, n_unknowns, targets, cache, cache_key, split=ground)
    if targets is None or targets.section is None or P.shape[0] != n_unknowns:
        return matrix
    from ventorum.aero.section_slope import check_ground

    all_rows, panels = targets.section
    nc = all_rows.shape[1]
    rows = all_rows.reshape(-1)[panels].reshape(-1, nc)
    if ground:
        value = check_ground(matrix, rows)
        if n_unknowns < all_rows.size:
            # With symmetry the first solve sees only the even modes.
            # Reverse the other half and its images to test the odd modes.
            signs = -hs.sign.copy()
            signs[panels] *= -1
            signs[panels + all_rows.size] *= -1
            odd = _normal_matrix(P, normals, replace(hs, sign=signs), n_unknowns, targets)
            value = min(value, check_ground(odd, rows))
        if margin is not None:
            margin["margin"] = value
    ids = np.arange(n_unknowns).reshape(-1, nc)
    matrix[ids[:, :, None], ids[:, None, :]] += rows[:, :, None]
    return matrix


def _normal_args(
    P: np.ndarray, normals: np.ndarray, hs: HorseshoeSet, n_unknowns: int, targets: Targets | None,
) -> tuple[tuple, tuple]:
    """Pack the arguments of one normal-influence kernel call.

    Parameters
    ----------
    P : numpy.ndarray
        Evaluation points [m], shape (m, 3).
    normals : numpy.ndarray
        Unit normals [-], shape (m, 3).
    hs : HorseshoeSet
        Source horseshoes.
    n_unknowns : int
        Number of unknowns.
    targets : Targets or None
        Target cores (and section rows, which the kernel does not use).

    Returns
    -------
    args : tuple
        The arguments of the kernel, as ``_kernel_call`` takes them.
    kin : tuple
        The leg nodes (:func:`ventorum.aero.vortex_numba.pack_kinks`).
    """
    a, b, a_te, b_te, d, rc2, grp, sign = _nb.pack_sources(hs)
    tg_group, tg_rc2, use_tg = _nb.pack_targets(P.shape[0], hs, targets)
    args = (np.ascontiguousarray(P, dtype=float), np.ascontiguousarray(normals, dtype=float),
            a, b, a_te, b_te, d, rc2, grp, sign,
            np.ascontiguousarray(hs.column, dtype=np.int64), int(n_unknowns), tg_group, tg_rc2, use_tg)
    return args, _nb.pack_kinks(hs)


def _normal_matrix(
    P: np.ndarray,
    normals: np.ndarray,
    hs: HorseshoeSet,
    n_unknowns: int,
    targets: Targets | None = None,
    cache: dict | None = None,
    cache_key: object = None,
    split: bool = False,
) -> np.ndarray:
    """Normal-velocity influence matrix.

    ``A[i, j]`` is the velocity normal to ``normals[i]`` at ``P[i]`` for unit
    circulation of unknown ``j``. Several sources can map to one unknown
    (mirror images, ground images); their contributions are added.

    With a *cache* (a dict) and a *cache_key*, the part of the matrix from
    the bound vortices and the chordwise legs is computed once and kept;
    only the wake legs are computed again. The caller must use the same key
    only for the same points, normals, sources and targets (the wake
    direction can change). The compiled backends evaluate each shared
    wake-ray pair once per target, then add its signed contributions in
    source order. The numpy reference keeps the full horseshoe calculation.

    With *split*, *hs* holds the real sources and then their ground images
    (see :func:`_halves`). The fixed part of the real half is cached as
    above, and the wake of the real half and the whole image half are added
    for each case. The real fixed part does not depend on the ground plane,
    the angle of attack or the height, so a sweep computes it once. The
    order of the sums changes (real fixed part, then the other parts): the
    result changes at round-off only. Without a valid split (an odd source
    count or a crossing leg chain) the full set is evaluated uncached.
    """
    m, n = P.shape[0], hs.n
    backend = kernel_backend_for("influence", n)
    if backend in ("numba", "cython", "torch", "tenuon"):
        cache_key = _kernel_cache_tag(cache_key, n)
        cached = cache is not None and cache_key is not None and m * n_unknowns * 8 <= _CACHE_LIMIT_BYTES
        if split and cached:
            halves = _halves(hs)
            if halves is not None:
                real, image = halves
                args, kin = _normal_args(P, normals, real, n_unknowns, targets)
                fixed = cache.get(("A", cache_key))
                if fixed is None:
                    fixed = _normal_influence(backend, args, 1, kin)
                    cache[("A", cache_key)] = fixed
                wake = _wake_influence(backend, args, kin, real, cache, cache_key)
                image_args, image_kin = _normal_args(P, normals, image, n_unknowns, targets)
                return fixed + wake + _normal_influence(backend, image_args, 0, image_kin)
        args, kin = _normal_args(P, normals, hs, n_unknowns, targets)
        if cached:
            fixed = cache.get(("A", cache_key))
            if fixed is None:
                fixed = _normal_influence(backend, args, 1, kin)
                cache[("A", cache_key)] = fixed
            return fixed + _wake_influence(backend, args, kin, hs, cache, cache_key)
        return _normal_influence(backend, args, 0, kin)
    A_src = np.empty((m, n))
    step = _chunk_rows(m, n)
    for i0 in range(0, m, step):
        i1 = min(m, i0 + step)
        tg = targets.rows(i0, i1) if targets is not None else None
        v = _horseshoe_block(P[i0:i1], hs, tg)
        A_src[i0:i1] = _dot(v, normals[i0:i1, None, :]) * hs.sign[None, :]
    return _fold_columns(A_src, hs.column, n_unknowns)


def velocity_tensor_unknowns(
    P: np.ndarray, hs: HorseshoeSet, n_unknowns: int, targets: Targets | None = None,
) -> np.ndarray:
    """Velocity at *P* per unknown: shape ``(m, n_unknowns, 3)``.

    The Numba and Cython backends add each source into its unknown inside the
    kernel (no tensor per source); the other backends fold the tensor per
    source. Both add the sources of an unknown in source order.
    """
    m, n = P.shape[0], hs.n
    backend = kernel_backend_for("tensor", n)
    if backend in ("numba", "cython"):
        a, b, a_te, b_te, d, rc2, grp, sign = _nb.pack_sources(hs)
        tg_group, tg_rc2, use_tg = _nb.pack_targets(m, hs, targets)
        Pc = np.ascontiguousarray(P, dtype=float)
        col = np.ascontiguousarray(hs.column, dtype=np.int64)
        return _kernel_call("velocity_unknowns_kernel", backend,
                            (Pc, a, b, a_te, b_te, d, rc2, grp, sign, col, int(n_unknowns), tg_group, tg_rc2,
                             use_tg), 0, _nb.pack_kinks(hs))
    V = horseshoe_velocity_tensor(P, hs, targets)
    return _fold_columns(V, hs.column, n_unknowns)


def induced_velocity(
    P: np.ndarray, hs: HorseshoeSet, gamma_unknowns: np.ndarray, targets: Targets | None = None,
    cache: dict | None = None, cache_key: object = None,
    repeat: tuple[np.ndarray, np.ndarray] | None = None,
    split: bool = False,
) -> np.ndarray:
    """Return the total induced velocity at *P* for the circulation of the unknowns: (m, 3).

    *cache* and *cache_key* work as in :func:`influence_matrix`: the
    velocity per source from the bound vortices and chordwise legs is kept,
    and only the wake legs are computed again.

    *repeat* = ``(keep, inverse)`` tells that the points repeat:
    ``P[keep][inverse]`` equals *P*, also for the targets. The kernel then
    runs only on ``P[keep]``. Each kernel row is computed alone, so the result
    has the same bits as without *repeat*. With a cache, the cached part keeps
    all rows (its matrix-vector product can round differently when the rows
    change); only the wake legs use the points without repeats.

    *split* works as in :func:`_normal_matrix`: *hs* holds the real sources
    and then their ground images, the cached fixed part of the real half is
    computed once, and the other parts are added per call. The result then
    changes at round-off only (a different order of the sums).
    """
    if split and cache is not None and cache_key is not None:
        halves = _halves(hs)
        if halves is not None:
            real, image = halves
            if repeat is None:
                fixed = _induced(P, real, gamma_unknowns, targets, cache, cache_key, True)
                if fixed is not None:
                    return (fixed + _induced_parts(P, real, gamma_unknowns, targets, 2, cache, cache_key)
                            + _induced(P, image, gamma_unknowns, targets, None, None, False))
            else:
                keep, inverse = repeat
                fixed = _induced(P, real, gamma_unknowns, targets, cache, cache_key, True)
                if fixed is not None:
                    tg_keep = None if targets is None else Targets(group=targets.group[keep], rc=targets.rc[keep])
                    v = fixed + _induced_parts(P[keep], real, gamma_unknowns, tg_keep, 2, cache, cache_key)[inverse]
                    return v + _induced(P[keep], image, gamma_unknowns, tg_keep, None, None, False)[inverse]
    if repeat is None:
        return _induced(P, hs, gamma_unknowns, targets, cache, cache_key, False)
    keep, inverse = repeat
    tg_keep = None if targets is None else Targets(group=targets.group[keep], rc=targets.rc[keep])
    if cache is not None and cache_key is not None:
        fixed = _induced(P, hs, gamma_unknowns, targets, cache, cache_key, True)
        if fixed is None:   # no cache for this case (numpy backend or too large)
            return _induced(P, hs, gamma_unknowns, targets, cache, cache_key, False)
        return fixed + _induced_parts(P[keep], hs, gamma_unknowns, tg_keep, 2, cache, cache_key)[inverse]
    return _induced(P[keep], hs, gamma_unknowns, tg_keep, None, None, False)[inverse]


# Batched kernels of the sweeps. The cases of a sweep can share their
# source geometry (or the core data of their Trefftz-plane vortices) and
# differ only in the wake direction and the circulation. One Numba call then
# evaluates all cases (vortex_numba.induced_velocity_batch_kernel and
# trefftz_normalwash_batch_kernel). Each (case, point) row has the
# operations of the kernel of one case in the same order, so each case keeps
# its bits. The batched kernel replaces the per-case calls where the
# selected backend of the kernel is a compiled CPU backend (Numba or Cython:
# their kernels give the same bits, see tests/test_batched_sweep_kernels.py)
# and a machine profile is active. The numpy reference and the torch backend
# keep one call per case. Test hook: False gives one call of the single-case
# kernel per case.
_BATCH_KERNELS_ENABLED = True

#: Dispatch-record name of a kernel that ran as one batched Numba call.
BATCH_BACKEND = "numba-batch"

_batch_local = threading.local()


def _batch_kernel_ok(kernel: str, n: int) -> bool:
    """Return True if one batched Numba call replaces the per-case calls of *kernel* for *n* sources.

    Parameters
    ----------
    kernel : str
        ``"induced"`` or ``"trefftz"`` (see :data:`KERNELS`).
    n : int
        Number of sources (horseshoes or Trefftz-plane vortices) of one case.
        It selects the size class when no thread-local hint is set (see
        :func:`kernel_backend_for`).

    Returns
    -------
    bool
        True when the batch is enabled, Numba is available, a machine
        profile is active, and the backend of *kernel* for this size is
        ``"numba"``, or ``"cython"`` from the automatic selection. A forced
        Cython backend (``set_kernel_backend`` or ``VENTORUM_KERNEL``) keeps
        one Cython call per case, because a forced backend applies to all
        kernels. The batched Numba rows give the same values as the Cython
        kernel, bit for bit. Without a machine profile the default backend
        keeps one call per case: the first call of a batched kernel compiles
        it, and the tuner has not measured the kernels on this machine (see
        PL-20 in ``docs/user/performance_limits.md``).
    """
    if not (_BATCH_KERNELS_ENABLED and _nb.HAVE_NUMBA) or _active_profile() is None:
        return False
    backend = kernel_backend_for(kernel, n)
    if backend == "cython":
        return _backend_setting() == "auto"
    return backend == "numba"


def _note_batch_kernel(kernel: str) -> None:
    """Record in the calling thread that *kernel* ran as one batched Numba call (see :func:`_batch_kernel_record`)."""
    used = getattr(_batch_local, "used", None)
    if used is not None:
        used.add(kernel)


@contextlib.contextmanager
def _batch_kernel_record():
    """Collect the kernels that run as one batched Numba call in the calling thread.

    The solve of a batch of cases uses it for its dispatch record (see
    :func:`_kernel_backends_for`). A record inside another record also adds
    its kernels to the outer record.

    Yields
    ------
    set of str
        The kernel names (``"induced"``, ``"trefftz"``) that ran as a batch.
    """
    outer = getattr(_batch_local, "used", None)
    used: set[str] = set()
    _batch_local.used = used
    try:
        yield used
    finally:
        _batch_local.used = outer
        if outer is not None:
            outer.update(used)


def _case_directions(wake_dirs: np.ndarray, n: int) -> np.ndarray:
    """Return the wake direction [-] of each source of each case, shape (K, n, 3), from *wake_dirs* (K, 3)."""
    wd = np.asarray(wake_dirs, dtype=float).reshape(-1, 3)
    return np.ascontiguousarray(np.broadcast_to(wd[:, None, :], (wd.shape[0], n, 3)))


def _case_sources(hs: HorseshoeSet, wake_dir: np.ndarray) -> HorseshoeSet:
    """Return *hs* with the wake direction *wake_dir* [-] (3,) for every source."""
    return replace(hs, wake_dir=np.tile(np.asarray(wake_dir, dtype=float), (hs.n, 1)))


def _induced_kernel_batch(P, hs: HorseshoeSet, wake_dirs, g_src, targets, parts: int) -> np.ndarray:
    """Call the batched induced-velocity kernel: velocity [m/s] (K, m, 3).

    *g_src* (K, n) holds the source strengths [m^2/s] of each case, sign
    included, and *wake_dirs* (K, 3) the wake direction of each case.
    """
    m, n = P.shape[0], hs.n
    a, b, a_te, b_te, _, rc2, grp, _ = _nb.pack_sources(hs)
    tg_group, tg_rc2, use_tg = _nb.pack_targets(m, hs, targets)
    _note_batch_kernel("induced")
    return _nb.induced_velocity_batch_kernel(
        np.ascontiguousarray(P, dtype=float), a, b, a_te, b_te, _case_directions(wake_dirs, n), rc2, grp,
        np.ascontiguousarray(g_src, dtype=float), tg_group, tg_rc2, use_tg, parts, *_nb.pack_kinks(hs))


def _induced_velocity_batch(
    P: np.ndarray, hs: HorseshoeSet, gammas: np.ndarray, wake_dirs: np.ndarray, targets: Targets | None = None,
    cache: dict | None = None, cache_key: object = None,
    repeat: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray | None:
    """Return the induced velocity [m/s] at *P* of K cases that differ only in the wake direction: (K, m, 3).

    The sources of case ``k`` are *hs* with the wake direction
    ``wake_dirs[k]`` for every source; ``gammas[k]`` is the circulation
    [m^2/s] of its unknowns. Each case gets the bits of
    :func:`induced_velocity` for its own sources with the same *targets*,
    *cache*, *cache_key* and *repeat*: the steps are the same, and one
    batched kernel call evaluates each kernel part for all cases.

    Parameters
    ----------
    P : numpy.ndarray
        Evaluation points [m], shape (m, 3).
    hs : HorseshoeSet
        Source horseshoes with one wake direction for all sources (for
        example free-air sources of :func:`ventorum.aero.system.build_sources`).
        The direction is replaced by the direction of each case.
    gammas : numpy.ndarray
        Circulation of the unknowns [m^2/s], shape (K, n_unknowns).
    wake_dirs : numpy.ndarray
        Unit wake direction [-] of each case, shape (K, 3).
    targets, cache, cache_key, repeat
        As in :func:`induced_velocity`.

    Returns
    -------
    numpy.ndarray or None
        The velocities, shape (K, m, 3). None when the backend of the
        induced-velocity kernel has no batched kernel (the numpy reference
        and torch), no machine profile is active, or the batch is disabled:
        the caller then calls :func:`induced_velocity` for each case.

    Raises
    ------
    ValueError
        If the sources of *hs* do not all have the same wake direction (for
        example ground images): the function would replace these directions.
    """
    wd = np.asarray(hs.wake_dir, dtype=float).reshape(-1, 3)
    if not bool(np.all(wd == wd[:1])):
        raise ValueError("The batched induced velocity needs one wake direction for all sources; "
                         "the sources have different directions (for example ground images).")
    if not _batch_kernel_ok("induced", hs.n):
        return None
    gammas = np.asarray(gammas, dtype=float)
    wake_dirs = np.asarray(wake_dirs, dtype=float).reshape(-1, 3)
    # Uniform directions: the shared wake pairs are then those of every case.
    hs = _case_sources(hs, wake_dirs[0])
    if repeat is None:
        return _induced_batch(P, hs, gammas, wake_dirs, targets, cache, cache_key, False)
    keep, inverse = repeat
    tg_keep = None if targets is None else Targets(group=targets.group[keep], rc=targets.rc[keep])
    if cache is not None and cache_key is not None:
        fixed = _induced_batch(P, hs, gammas, wake_dirs, targets, cache, cache_key, True)
        if fixed is None:   # no cache for this size
            return _induced_batch(P, hs, gammas, wake_dirs, targets, cache, cache_key, False)
        return fixed + _induced_parts_batch(P[keep], hs, gammas, wake_dirs, tg_keep, 2, cache, cache_key)[:, inverse]
    return _induced_batch(P[keep], hs, gammas, wake_dirs, tg_keep, None, None, False)[:, inverse]


def _induced_batch(P, hs, gammas, wake_dirs, targets, cache, cache_key, fixed_only: bool) -> np.ndarray | None:
    """Return :func:`_induced` for K cases (see :func:`_induced_velocity_batch`): (K, m, 3), or None."""
    m, n = P.shape[0], hs.n
    K = gammas.shape[0]
    backend = kernel_backend_for("induced", n)
    cache_key = _kernel_cache_tag(cache_key, n)
    Pc = np.ascontiguousarray(P, dtype=float)
    if (cache is not None and cache_key is not None and _tensor_cache_allowed()
            and m * n * 3 * 8 <= _CACHE_LIMIT_BYTES):
        T = cache.get(("T", cache_key))
        if T is None:
            a, b, a_te, b_te, d, rc2, grp, sign = _nb.pack_sources(hs)
            tg_group, tg_rc2, use_tg = _nb.pack_targets(m, hs, targets)
            T3 = _kernel_call("velocity_tensor_kernel", backend,
                              (Pc, a, b, a_te, b_te, d, rc2, grp, sign, tg_group, tg_rc2, use_tg), 1,
                              _nb.pack_kinks(hs))
            T = np.ascontiguousarray(T3.transpose(0, 2, 1).reshape(m * 3, n))
            cache[("T", cache_key)] = T
        v = np.empty((K, m, 3))
        for k in range(K):
            # One matrix-vector product per case, as in _induced.
            g_col = np.ascontiguousarray(gammas[k][hs.column], dtype=float)
            v[k] = (T @ g_col).reshape(m, 3)
        if fixed_only:
            return v
        return v + _induced_parts_batch(Pc, hs, gammas, wake_dirs, targets, 2, cache, cache_key)
    if fixed_only:
        return None
    g_src = gammas[:, hs.column] * hs.sign
    grouped = _wake_pair_groups(hs)
    if grouped is None:
        return _induced_kernel_batch(Pc, hs, wake_dirs, g_src, targets, 0)
    rep, inverse = grouped
    # The representative set has unique pairs, so its call takes the direct path.
    merged = np.stack([np.bincount(inverse, weights=g_src[k], minlength=rep.n) for k in range(K)])
    return (_induced_parts_batch(Pc, hs, gammas, wake_dirs, targets, 1)
            + _induced_parts_batch(Pc, rep, merged, wake_dirs, targets, 2))


def _induced_parts_batch(P, hs, gammas, wake_dirs, targets, parts: int, cache=None, cache_key=None) -> np.ndarray:
    """Return :func:`_induced_parts` for K cases: velocity [m/s] (K, m, 3).

    The steps are those of :func:`_induced_parts` (the shared wake pairs
    with ``parts == 2``). A backend without a batched kernel for the size of
    the call gets one call of :func:`_induced_parts` per case.
    """
    K = gammas.shape[0]
    cache_key = _kernel_cache_tag(cache_key, hs.n)
    grouped = _sweep_wake_pairs(hs, cache, ("T_wake", cache_key)) if parts == 2 else None
    if grouped is not None:
        rep, inverse = grouped
        g_src = gammas[:, np.asarray(hs.column)] * np.asarray(hs.sign, dtype=float)
        gammas = np.stack([np.bincount(inverse, weights=g_src[k], minlength=rep.n) for k in range(K)])
        hs = rep
    if not _batch_kernel_ok("induced", hs.n):
        return np.stack([_induced_parts(P, _case_sources(hs, wake_dirs[k]), gammas[k], targets, parts)
                         for k in range(K)])
    return _induced_kernel_batch(P, hs, wake_dirs, gammas[:, hs.column] * hs.sign, targets, parts)


def _induced_uniform_batch(P, hs, wake_dirs, gamma, targets) -> np.ndarray | None:
    """Return induced velocities [m/s] for uniform free-air wakes on one source set.

    Each case has one direction [-] for all its sources. Thus the pairs
    that can merge are the same in every case. Use the single-case path
    for merged wakes and for the numpy reference. The compiled kernels
    keep their source order and get the same packed arrays in each case.
    With a Numba or Cython backend, one batched kernel call evaluates all
    cases (see :func:`_batch_kernel_ok`), with the bits of one call per case.
    """
    m, n = P.shape[0], hs.n
    backend = kernel_backend_for("induced", n)
    if backend == "numpy" or _wake_pair_groups(hs) is not None:
        return None
    a, b, a_te, b_te, _, rc2, grp, sign = _nb.pack_sources(hs)
    tg = _nb.pack_targets(m, hs, targets)
    kin = _nb.pack_kinks(hs)
    points = np.ascontiguousarray(P, dtype=float)
    if _batch_kernel_ok("induced", n):
        strength = np.ascontiguousarray(np.asarray(gamma, dtype=float)[:, hs.column] * sign)
        _note_batch_kernel("induced")
        return _nb.induced_velocity_batch_kernel(points, a, b, a_te, b_te, _case_directions(wake_dirs, n), rc2,
                                                 grp, strength, *tg, 0, *kin)
    direction = np.empty((n, 3))
    out = np.empty((len(gamma), m, 3))
    for k, wd in enumerate(wake_dirs):
        direction[:] = wd
        strength = gamma[k, hs.column] * sign
        out[k] = _kernel_call("induced_velocity_kernel", backend,
                              (points, a, b, a_te, b_te, direction, rc2, grp, strength, *tg), 0, kin)
    return out


def _induced_parts(P, hs, gamma_unknowns, targets, parts: int, cache=None, cache_key=None) -> np.ndarray:
    """Return one part (1 fixed legs, 2 wake legs) of the induced velocity with a compiled backend.

    With ``parts == 2`` each shared wake-ray pair (see
    :func:`_wake_pair_groups`) is evaluated once, with the summed signed
    circulation of its sources. A representative set has unique pairs, so
    the merged call takes the direct path.
    """
    cache_key = _kernel_cache_tag(cache_key, hs.n)
    grouped = _sweep_wake_pairs(hs, cache, ("T_wake", cache_key)) if parts == 2 else None
    if grouped is not None:
        rep, inverse = grouped
        g_src = np.asarray(gamma_unknowns, dtype=float)[np.asarray(hs.column)] * np.asarray(hs.sign, dtype=float)
        gamma_unknowns = np.bincount(inverse, weights=g_src, minlength=rep.n)
        hs = rep
    m, n = P.shape[0], hs.n
    g_src = gamma_unknowns[hs.column] * hs.sign
    backend = kernel_backend_for("induced", n)
    a, b, a_te, b_te, d, rc2, grp, sign = _nb.pack_sources(hs)
    tg_group, tg_rc2, use_tg = _nb.pack_targets(m, hs, targets)
    Pc = np.ascontiguousarray(P, dtype=float)
    gc = np.ascontiguousarray(g_src, dtype=float)
    return _kernel_call("induced_velocity_kernel", backend,
                        (Pc, a, b, a_te, b_te, d, rc2, grp, gc, tg_group, tg_rc2, use_tg), parts,
                        _nb.pack_kinks(hs))


def _induced(P, hs, gamma_unknowns, targets, cache, cache_key, fixed_only: bool) -> np.ndarray | None:
    """Body of :func:`induced_velocity`. With *fixed_only*, return only the cached part (None if there is none).

    The fixed-leg velocity tensor is kept in *cache* only when the current
    block allows it (:func:`_tensor_cache_policy`): it pays only when more
    than one case reads it.
    """
    m, n = P.shape[0], hs.n
    backend = kernel_backend_for("induced", n)
    if backend in ("numba", "cython", "torch", "tenuon"):
        cache_key = _kernel_cache_tag(cache_key, n)
        Pc = np.ascontiguousarray(P, dtype=float)
        if (cache is not None and cache_key is not None and _tensor_cache_allowed()
                and m * n * 3 * 8 <= _CACHE_LIMIT_BYTES):
            T = cache.get(("T", cache_key))
            if T is None:
                a, b, a_te, b_te, d, rc2, grp, sign = _nb.pack_sources(hs)
                tg_group, tg_rc2, use_tg = _nb.pack_targets(m, hs, targets)
                T3 = _kernel_call("velocity_tensor_kernel", backend,
                                  (Pc, a, b, a_te, b_te, d, rc2, grp, sign, tg_group, tg_rc2, use_tg), 1,
                                  _nb.pack_kinks(hs))
                # Rows (point, component), columns source: one matrix-vector product per call.
                T = np.ascontiguousarray(T3.transpose(0, 2, 1).reshape(m * 3, n))
                cache[("T", cache_key)] = T
            g_col = np.ascontiguousarray(gamma_unknowns[hs.column], dtype=float)
            v = (T @ g_col).reshape(m, 3)
            if fixed_only:
                return v
            return v + _induced_parts(Pc, hs, gamma_unknowns, targets, 2, cache, cache_key)
        if fixed_only:
            return None
        g_src = gamma_unknowns[hs.column] * hs.sign
        grouped = _wake_pair_groups(hs)
        if grouped is None:
            a, b, a_te, b_te, d, rc2, grp, sign = _nb.pack_sources(hs)
            tg_group, tg_rc2, use_tg = _nb.pack_targets(m, hs, targets)
            gc = np.ascontiguousarray(g_src, dtype=float)
            return _kernel_call("induced_velocity_kernel", backend,
                                (Pc, a, b, a_te, b_te, d, rc2, grp, gc, tg_group, tg_rc2, use_tg), 0,
                                _nb.pack_kinks(hs))
        rep, inverse = grouped
        # The representative set has unique pairs, so its call takes the direct path.
        merged_gamma = np.bincount(inverse, weights=g_src, minlength=rep.n)
        return (_induced_parts(Pc, hs, gamma_unknowns, targets, 1)
                + _induced_parts(Pc, rep, merged_gamma, targets, 2))
    if fixed_only:
        return None
    g_src = gamma_unknowns[hs.column] * hs.sign
    grouped = _wake_pair_groups(hs)
    if grouped is None:
        out = np.zeros((m, 3))
        step = _chunk_rows(m, n)
        for i0 in range(0, m, step):
            i1 = min(m, i0 + step)
            tg = targets.rows(i0, i1) if targets is not None else None
            v = _horseshoe_block(P[i0:i1], hs, tg)
            out[i0:i1] = np.einsum("mnk,n->mk", v, g_src)
        return out
    rep, inverse = grouped
    merged_gamma = np.bincount(inverse, weights=g_src, minlength=rep.n)
    out = np.zeros((m, 3))
    step = _chunk_rows(m, n)
    for i0 in range(0, m, step):
        i1 = min(m, i0 + step)
        tg = targets.rows(i0, i1) if targets is not None else None
        v = _fixed_block(P[i0:i1], hs, tg)
        out[i0:i1] = np.einsum("mnk,n->mk", v, g_src)
        t = _wake_pair_table(P[i0:i1], rep, tg)
        out[i0:i1] += np.einsum("mnk,n->mk", t, merged_gamma)
    return out


def _fold_columns(A_src: np.ndarray, column: np.ndarray, n_unknowns: int) -> np.ndarray:
    """Add the columns (axis 1) of *A_src* that belong to the same unknown.

    *A_src* has shape ``(m, n_sources)`` or ``(m, n_sources, k)``; the result
    has ``n_unknowns`` in place of ``n_sources``. The sources of one unknown
    are added in the order in which they appear in *column*, starting from
    zero: the same operations as ``np.add.at``, so the result is the same to
    the last bit, but one vectorised addition per occurrence rank replaces
    the element-by-element loop of ``np.add.at``.
    """
    column = np.asarray(column)
    if A_src.shape[1] == n_unknowns and np.array_equal(column, np.arange(n_unknowns)):
        return A_src
    order = np.argsort(column, kind="stable")
    col_sorted = column[order]
    rank = np.arange(order.size) - np.searchsorted(col_sorted, col_sorted, side="left")
    counts = np.bincount(column, minlength=n_unknowns)
    if counts.size == n_unknowns and np.all(counts == counts[0]) and counts[0] > 0:
        # Every unknown has the same number of sources (for example the two
        # halves of a symmetric surface): gather and add, no scatter. The
        # sources are added in the same order; only the sign of an exact
        # zero can differ from np.add.at (0.0 + -0.0 = 0.0).
        per = order.reshape(n_unknowns, int(counts[0]))  # sources of each unknown, in column order
        out = np.take(A_src, per[:, 0], axis=1)
        for r in range(1, int(counts[0])):
            out = out + np.take(A_src, per[:, r], axis=1)
        return np.ascontiguousarray(out)
    out = np.zeros((A_src.shape[0], n_unknowns) + A_src.shape[2:])
    for r in range(int(rank.max()) + 1 if rank.size else 0):
        sel = order[rank == r]  # at most one source per unknown at each rank
        out[:, column[sel]] += A_src[:, sel]
    return out


def trefftz_normalwash(
    q: np.ndarray,
    q_normal: np.ndarray,
    p: np.ndarray,
    gamma: np.ndarray,
    d: np.ndarray,
    rc: np.ndarray | float,
    group: np.ndarray | None = None,
    targets: Targets | None = None,
) -> np.ndarray:
    """Compute the normal wash at Trefftz-plane points from 2-D point vortices.

    Parameters
    ----------
    q : numpy.ndarray
        Evaluation points [m], shape (m, 3). The points are already
        projected onto the plane.
    q_normal : numpy.ndarray
        Unit normals at the evaluation points, shape (m, 3). The normals are
        in the plane.
    p : numpy.ndarray
        Vortex positions [m], shape (n, 3). The positions are projected
        onto the plane.
    gamma : numpy.ndarray
        Circulation about the axis *d* [m^2/s], shape (n,). The sign follows
        the right-hand rule.
    d : numpy.ndarray
        Unit normal of the Trefftz plane (the wake direction), shape (3,).
    rc : numpy.ndarray or float
        2-D core radius [m], shape (n,) or a scalar.
    group : numpy.ndarray or None
        Core group of each vortex, shape (n,). Use it with *targets*.
    targets : Targets or None
        Core group and cross-surface core radius [m] of each evaluation
        point, shape (m,). Between a point and a vortex of a different core
        group, the squared core radius is ``rc**2 + targets.rc**2``: the
        same rule as the near field (see :func:`horseshoe_velocity_tensor`).
        None (or *group* None) uses *rc* only.

    Returns
    -------
    numpy.ndarray
        Velocity component along ``q_normal`` [m/s], shape (m,).
    """
    prep = trefftz_prepare(q.shape[0], p.shape[0], rc, group, targets)
    return trefftz_normalwash_prepared(q, q_normal, p, gamma, d, prep)


def trefftz_prepare(
    m: int,
    n: int,
    rc: np.ndarray | float,
    group: np.ndarray | None = None,
    targets: Targets | None = None,
) -> tuple:
    """Return the core data of :func:`trefftz_normalwash` as contiguous arrays.

    The data depend only on the vortices and the points, not on their
    positions: a caller that evaluates the same vortex set many times (for
    example the angles of a sweep) prepares it once. The arguments are those
    of :func:`trefftz_normalwash`; *m* and *n* are the numbers of points and
    vortices.
    """
    use_tg = targets is not None and group is not None
    src_group = np.ascontiguousarray(group, dtype=np.int64) if use_tg else np.zeros(n, dtype=np.int64)
    if use_tg:
        tg_group = np.ascontiguousarray(targets.group, dtype=np.int64)
        tg_rc2 = np.ascontiguousarray(np.broadcast_to(np.asarray(targets.rc, dtype=float) ** 2, (m,)))
    else:
        tg_group, tg_rc2 = np.zeros(m, dtype=np.int64), np.zeros(m)
    rc2_arr = np.ascontiguousarray(np.broadcast_to(np.asarray(rc, dtype=float) ** 2, (n,)))
    return rc2_arr, src_group, tg_group, tg_rc2, bool(use_tg)


def trefftz_normalwash_prepared(
    q: np.ndarray,
    q_normal: np.ndarray,
    p: np.ndarray,
    gamma: np.ndarray,
    d: np.ndarray,
    prep: tuple,
) -> np.ndarray:
    """Compute :func:`trefftz_normalwash` with the core data *prep* of :func:`trefftz_prepare`."""
    rc2_arr, src_group, tg_group, tg_rc2, use_tg = prep
    n = p.shape[0]
    backend = kernel_backend_for("trefftz", n)
    if backend in ("numba", "cython", "torch", "tenuon"):
        args = (np.ascontiguousarray(q, dtype=float), np.ascontiguousarray(q_normal, dtype=float),
                np.ascontiguousarray(p, dtype=float), np.ascontiguousarray(gamma, dtype=float),
                np.ascontiguousarray(d, dtype=float), rc2_arr, src_group, tg_group, tg_rc2, use_tg)
        if backend == "torch":
            return _torch().trefftz_normalwash_kernel(*args)
        if backend == "tenuon":
            return _tenuon().trefftz_normalwash_kernel(*args)
        if backend == "cython":
            return _cy_call("trefftz_normalwash_kernel", *args)
        return _nb.trefftz_normalwash_kernel(*args)
    r = q[:, None, :] - p[None, :, :]
    v = _cross(np.broadcast_to(d, r.shape), r)
    rc2 = rc2_arr[None, :]
    if use_tg:
        rc2 = rc2 + np.where(tg_group[:, None] != src_group[None, :], tg_rc2[:, None], 0.0)
    k = _INV_2PI * gamma[None, :] / (_dot(r, r) + rc2)
    wn = _dot(v, q_normal[:, None, :]) * k
    return wn.sum(axis=1)


def _trefftz_normalwash_batch(
    q: np.ndarray,
    q_normal: np.ndarray,
    p: np.ndarray,
    gamma: np.ndarray,
    d: np.ndarray,
    prep: tuple,
) -> np.ndarray | None:
    """Compute :func:`trefftz_normalwash_prepared` for K cases with the same core data *prep*.

    One batched kernel call evaluates all cases. Each case gets the bits of
    :func:`trefftz_normalwash_prepared` with its own inputs.

    Parameters
    ----------
    q : numpy.ndarray
        Evaluation points [m] of each case, shape (K, m, 3).
    q_normal : numpy.ndarray
        Unit normals at the evaluation points, shape (K, m, 3).
    p : numpy.ndarray
        Vortex positions [m] of each case, shape (K, n, 3).
    gamma : numpy.ndarray
        Circulation [m^2/s] of each vortex of each case, shape (K, n).
    d : numpy.ndarray
        Unit normal of the Trefftz plane of each case, shape (K, 3).
    prep : tuple
        Core data of :func:`trefftz_prepare` for m points and n vortices.

    Returns
    -------
    numpy.ndarray or None
        Normal wash [m/s], shape (K, m). None when the backend of the
        Trefftz kernel has no batched kernel (the numpy reference and torch),
        no machine profile is active, or the batch is disabled: the caller
        then evaluates each case alone.
    """
    rc2_arr, src_group, tg_group, tg_rc2, use_tg = prep
    if not _batch_kernel_ok("trefftz", p.shape[1]):
        return None
    _note_batch_kernel("trefftz")
    return _nb.trefftz_normalwash_batch_kernel(
        np.ascontiguousarray(q, dtype=float), np.ascontiguousarray(q_normal, dtype=float),
        np.ascontiguousarray(p, dtype=float), np.ascontiguousarray(gamma, dtype=float),
        np.ascontiguousarray(d, dtype=float), rc2_arr, src_group, tg_group, tg_rc2, use_tg)
