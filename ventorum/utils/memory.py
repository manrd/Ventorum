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


def check_case_fits(per_case_bytes: int, n_unknowns: int, what: str) -> None:
    """Raise ``InputError`` when one case cannot fit in the available memory.

    The limit is ``available // CASE_DIVISOR``: the case's matrices are not
    the only memory of the process (the interpreter, the lattice arrays and
    the kernel cache are already there). A machine that cannot report its
    memory cannot be checked, and the solve continues as before.

    Parameters
    ----------
    per_case_bytes : int
        Dense-matrix memory of one case [bytes].
    n_unknowns : int
        Number of unknowns of the case [-], for the message.
    what : str
        Name of the solve, for the message.

    Raises
    ------
    InputError
        If one case needs more than the limit.
    """
    available = available_memory_bytes()
    if available is None:
        return
    limit = max(1, int(available) // CASE_DIVISOR)
    if int(per_case_bytes) > limit:
        from ventorum.core.errors import InputError

        raise InputError(
            f"{what}: one case of {int(n_unknowns)} unknowns needs about {int(per_case_bytes)} bytes "
            f"of dense matrices; the memory budget is {limit} bytes (a share of the {int(available)} "
            f"bytes available on this machine). Reduce the panel count, or run on a machine with "
            "more memory.")
