# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Memory budgets of the batched solvers.

The batch solvers keep a stack of dense matrices for the cases of one chunk
(see :mod:`ventorum.solvers.core` and :mod:`ventorum.ground_effect.sweep`).
The cap of one chunk follows the memory of the machine: it is the smallest
of the tuned default and a share of the available memory. On a machine with
enough memory the cap is the default, so the chunks and the bits of the
results do not change.

The shares are conservative because the matrices of a chunk are not the
only memory of a solve: the kernel cache of the fixed influence parts, the
loads and the result objects live at the same time. A measured VLM chunk of
256 MiB peaked at 292 MiB of tracked allocations, and the loads tensor of a
sweep added about 140 MiB at 2000 panels. One eighth of the available
memory keeps the stack well under the memory that the process can have.
"""

from __future__ import annotations

import contextlib
import warnings

DEFAULT_BATCH_BYTES = 256 * 1024 ** 2

#: Share of the available memory that the dense matrices of one chunk may use [-].
MEMORY_DIVISOR = 8

#: Share of the available memory that one case may need [-]. A batch always
#: needs one case; a case above this share cannot run safely in the process.
CASE_DIVISOR = 2


def available_memory_bytes() -> int | None:
    """Return the available host memory [bytes], or None if the machine cannot report it.

    See :func:`ventorum.hardware.detector._available_memory_bytes`: Windows
    gives the smaller of the available RAM and the remaining commit charge,
    Linux gives ``MemAvailable``.
    """
    from ventorum.hardware.detector import _available_memory_bytes

    return _available_memory_bytes()


def batch_cap_bytes(default: int = DEFAULT_BATCH_BYTES) -> int:
    """Return the largest dense matrices of one chunk [bytes].

    The cap is *default*, or ``available // MEMORY_DIVISOR`` when that is
    smaller. A machine that cannot report its memory keeps *default*.

    Parameters
    ----------
    default : int, optional
        Default cap [bytes] (a tuned value for example). Default 256 MiB.

    Returns
    -------
    int
        Cap of one chunk [bytes], at least 1.
    """
    available = available_memory_bytes()
    if available is None:
        return max(1, int(default))
    return max(1, min(int(default), int(available) // MEMORY_DIVISOR))


def chunk_size(per_case_bytes: int, n_cases: int, default: int = DEFAULT_BATCH_BYTES) -> int:
    """Return the number of cases of one chunk that keeps its matrices under the cap.

    Parameters
    ----------
    per_case_bytes : int
        Dense-matrix memory of one case [bytes].
    n_cases : int
        Number of cases of the batch [-].
    default : int, optional
        Default cap of one chunk [bytes], passed to :func:`batch_cap_bytes`.

    Returns
    -------
    int
        Cases of one chunk [-], between 1 and *n_cases* (0 for no cases).
    """
    n_cases = int(n_cases)
    if n_cases <= 0:
        return 0
    per_case_bytes = max(1, int(per_case_bytes))
    return max(1, min(n_cases, batch_cap_bytes(default) // per_case_bytes))


def warn_memory_short(what: str, estimate_bytes: int, limit_bytes: int, limit_source: str,
                      *, hint: str | None = None) -> None:
    """Warn that *what* needs more memory than the machine should give it.

    The owner decided (decision of 2026-12-19: warn and solve when memory
    is short) that a case above a memory estimate is not refused. The solve
    continues, and the warning says that it can be slow or fail.

    Parameters
    ----------
    what : str
        Name of the solve or of the array, for the message.
    estimate_bytes : int
        Estimated memory of the case or of the array [bytes].
    limit_bytes : int
        Memory limit that the estimate exceeds [bytes].
    limit_source : str
        Plain words that say where the limit comes from, for the message.
    hint : str or None, optional
        One more sentence for the end of the warning, or None for no
        sentence.
    """
    message = (
        f"{what} needs about {int(estimate_bytes)} bytes of memory; the limit is {int(limit_bytes)} "
        f"bytes ({limit_source}). The solve continues and it may be slow because memory is short."
    )
    if hint:
        message = f"{message} {hint}"
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _memory_error(what: str, estimate_bytes: int, limit_bytes: int | None) -> MemoryError:
    """Return the clear error of a failed allocation."""
    limit = available_memory_bytes() if limit_bytes is None else int(limit_bytes)
    have = "an unknown amount of memory" if limit is None else f"{int(limit)} bytes of memory"
    return MemoryError(
        f"{what}: the allocation failed. The memory estimate is about {int(estimate_bytes)} bytes, "
        f"and the machine has {have}. Close other programs, or use a smaller case.")


def _is_size_error(exc: ValueError) -> bool:
    """Return True for the numpy error of an array that is too large to allocate."""
    text = str(exc).lower()
    return "maximum allowed size" in text or "array is too big" in text


@contextlib.contextmanager
def allocation_guard(what: str, estimate_bytes: int, limit_bytes: int | None = None):
    """Give a clear error when a large allocation fails.

    A ``MemoryError`` from numpy or LAPACK, an overflow, or the numpy error
    of an array that is too large is re-raised as a ``MemoryError`` that
    names the estimate and the memory. The guard never falls back to
    another method.

    Parameters
    ----------
    what : str
        Name of the solve or of the array, for the message.
    estimate_bytes : int
        Estimated memory of the allocation [bytes].
    limit_bytes : int or None, optional
        Memory limit to name in the message [bytes]. None reads the
        available memory when the allocation fails.
    """
    try:
        yield
    except (MemoryError, OverflowError) as exc:
        raise _memory_error(what, estimate_bytes, limit_bytes) from exc
    except ValueError as exc:
        if not _is_size_error(exc):
            raise
        raise _memory_error(what, estimate_bytes, limit_bytes) from exc


def check_case_fits(per_case_bytes: int, n_unknowns: int, what: str) -> None:
    """Warn when one case needs more than the memory budget.

    The limit is ``available // CASE_DIVISOR``: the case's matrices are not
    the only memory of the process (the interpreter, the lattice arrays and
    the kernel cache are already there). The owner decided (decision of
    2026-12-19: warn and solve when memory is short) that the case is not
    refused: the warning gives the estimate, the limit and the memory, and
    the solve continues. A machine that cannot report its memory cannot be
    checked, and the solve continues without a warning.

    Parameters
    ----------
    per_case_bytes : int
        Dense-matrix memory of one case [bytes].
    n_unknowns : int
        Number of unknowns of the case [-], for the message.
    what : str
        Name of the solve, for the message.
    """
    available = available_memory_bytes()
    if available is None:
        return
    limit = max(1, int(available) // CASE_DIVISOR)
    if int(per_case_bytes) > limit:
        warn_memory_short(
            f"{what} with one case of {int(n_unknowns)} unknowns",
            per_case_bytes, limit,
            f"half of the {int(available)} bytes available on this machine")

