# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Dense LU factorization and solve with the optional Tenuon kernel library.

The Tenuon operator ``DenseLU`` factorizes one square matrix in place (cuSOLVER
``getrf``) and solves right-hand sides in place (cuSOLVER ``getrs``). The
matrix and the right-hand sides must be Fortran-contiguous (column-major). For
float64 matrices of 256 rows or more the mixed-precision mode keeps a float32
factor and the float64 matrix and refines the solution in float64. The
mixed-precision iterative refinement follows J. Langou et al., "Exploiting the
performance of 32 bit floating point arithmetic in obtaining 64 bit accuracy",
Proc. SC 2006, and N. J. Higham, "Accuracy and Stability of Numerical
Algorithms", 2nd ed., SIAM, 2002, chapter 12. This module gives the
Fortran-order copy helper, a small stored-factor type and the factorize and
solve functions that the GPU dense paths call after a manual selection of the
Tenuon kernel backend (see :func:`ready`). A tuned Tenuon choice keeps the LU
of PyTorch. Without Tenuon, or with another kernel backend, nothing here
imports Tenuon.
"""

from __future__ import annotations

import threading

import numpy as np
import torch

#: Smallest row count of the Tenuon mixed-precision float64 mode (smaller matrices use the float64 LU).
MIXED_MIN_SIZE = 256

__all__ = [
    "TenuonFactor",
    "MIXED_MIN_SIZE",
    "consume_solve_run",
    "factorize",
    "factor_bytes",
    "f_order_copy",
    "is_factor",
    "ready",
    "reset_solve_run",
    "solve",
    "solve_like",
]

# Tenuon solves since the last reset, per thread: the marks of GPU solves in
# parallel threads do not mix.
_run_state = threading.local()


def _note_solve() -> None:
    """Record that one Tenuon dense solve ran in this thread."""
    _run_state.count = int(getattr(_run_state, "count", 0)) + 1


def reset_solve_run() -> None:
    """Forget the Tenuon dense solves of earlier GPU solves in this thread."""
    _run_state.count = 0


def consume_solve_run() -> bool:
    """Return True when a Tenuon dense solve ran in this thread since the reset, and reset the mark."""
    used = int(getattr(_run_state, "count", 0)) > 0
    _run_state.count = 0
    return used


class TenuonFactor:
    """Stored Tenuon ``DenseLU`` factorization of one square matrix.

    Attributes
    ----------
    lu : tenuon.ops.DenseLU
        The Tenuon factorization object.
    dtype : torch.dtype
        Floating type of the matrix and of the solutions (float32 or float64).
    device : torch.device
        CUDA device of the factorization.
    n : int
        Order of the matrix [-].
    nbytes : int
        Device bytes that the factorization holds [B].
    mixed : bool
        True when the float64 mixed-precision mode is active.
    last_refinement_iterations : int
        Refinement iterations of the last solve [-]. Zero before the first
        solve, for the plain LU (float32 or float64 below 256 rows) and when
        the float64 LU fallback ran.
    refinement_fallback : bool
        True when the operator used the float64 LU fallback, because the
        float32 factor was singular or the refinement did not converge.
    """

    __slots__ = ("lu", "dtype", "device", "n", "nbytes", "mixed", "last_refinement_iterations",
                 "refinement_fallback", "_work")
    #: Marker used by the panel solver to tell a Tenuon factor from a torch ``(LU, piv)`` tuple.
    is_tenuon_factor = True

    def __init__(self, lu, dtype: torch.dtype, device: torch.device, n: int, nbytes: int, mixed: bool,
                 work: torch.Tensor, last_refinement_iterations: int = 0, refinement_fallback: bool = False):
        self.lu = lu
        self.dtype = dtype
        self.device = device
        self.n = int(n)
        self.nbytes = int(nbytes)
        self.mixed = bool(mixed)
        self.last_refinement_iterations = int(last_refinement_iterations)
        self.refinement_fallback = bool(refinement_fallback)
        # The Tenuon operator keeps the address of its matrix buffer: keep the buffer alive.
        self._work = work


def is_factor(value) -> bool:
    """Return True when *value* is a Tenuon factorization of this module."""
    return isinstance(value, TenuonFactor)


def ready(tensor, family: str = "lattice") -> bool:
    """Return True when the Tenuon DenseLU wrapper serves *tensor* for the kernel *family*.

    The tensor must be a CUDA tensor of float32 or float64, and the user must
    have selected Tenuon by hand (``gpu.set_kernel_backend("tenuon")`` or
    ``VENTORUM_GPU_KERNELS=tenuon``). A tuned Tenuon choice of the machine
    profile gives False for every family: the tuner times the lattice
    kernels, not these dense solves, so they keep the LU of PyTorch. The
    check does not import Tenuon.
    """
    if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
        return False
    if tensor.dtype not in (torch.float32, torch.float64):
        return False
    from ventorum import gpu
    from ventorum.gpu import tenuon_support

    return gpu.get_kernel_backend() == "tenuon" and tenuon_support.tenuon_selected(family)


def _tenuon_stream(stream):
    """Return *stream* as a Tenuon stream (or None for the legacy default stream)."""
    if stream is None:
        return None
    import tenuon

    if isinstance(stream, tenuon.Stream):
        return stream
    if hasattr(stream, "hip_stream"):
        raw = int(stream.hip_stream)
        return None if raw == 0 else tenuon.Stream.from_raw_handle(raw, "rocm")
    raw = int(getattr(stream, "cuda_stream", 0))
    if raw == 0:
        return None
    backend = "rocm" if tenuon.rocm_compiled() else "cuda"
    return tenuon.Stream.from_raw_handle(raw, backend)


def f_order_copy(a: torch.Tensor) -> torch.Tensor:
    """Return a Fortran-contiguous (column-major) copy of the 2-D tensor *a*.

    Parameters
    ----------
    a : torch.Tensor
        A 2-D tensor of any strides.

    Returns
    -------
    torch.Tensor
        A new column-major tensor with the values of *a*.

    Raises
    ------
    ValueError
        If *a* is not a 2-D torch tensor.
    """
    if not isinstance(a, torch.Tensor) or a.dim() != 2:
        raise ValueError("The Tenuon DenseLU wrapper needs a 2-D torch tensor.")
    rows, cols = int(a.shape[0]), int(a.shape[1])
    out = torch.empty_strided((rows, cols), (1, rows), dtype=a.dtype, device=a.device)
    out.copy_(a)
    return out


def factorize(matrix: torch.Tensor, *, mixed_precision: bool | None = None, stream=None) -> TenuonFactor:
    """Factorize the square matrix *matrix* with the Tenuon ``DenseLU`` operator.

    The caller's matrix is not changed: the operator overwrites its input, so
    a Fortran-contiguous copy is factorized. For float64 matrices of
    :data:`MIXED_MIN_SIZE` rows or more, *mixed_precision* defaults to True
    (float32 factor with float64 refinement); below that size Tenuon uses the
    float64 LU.

    Parameters
    ----------
    matrix : torch.Tensor
        Square matrix with shape (n, n) on the CUDA device, float32 or float64.
    mixed_precision : bool or None, optional
        Mixed-precision mode of the float64 operator. None selects it for
        n >= :data:`MIXED_MIN_SIZE`.
    stream : torch.cuda.Stream or None, optional
        CUDA stream of the factorization. None uses the current stream.

    Returns
    -------
    TenuonFactor
        The stored factorization.

    Raises
    ------
    ValueError
        If *matrix* is not a square CUDA float32 or float64 tensor.
    RuntimeError
        If the matrix is singular (a zero pivot).
    """
    if not isinstance(matrix, torch.Tensor) or matrix.dim() != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("DenseLU.factorize requires a square 2-D torch tensor.")
    if matrix.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"DenseLU uses float32 or float64, not {matrix.dtype}.")
    if not matrix.is_cuda:
        raise ValueError("The Tenuon DenseLU wrapper runs on a CUDA tensor.")
    n = int(matrix.shape[0])
    dtype_name = "float64" if matrix.dtype == torch.float64 else "float32"
    if matrix.dtype == torch.float64:
        want_mixed = (n >= MIXED_MIN_SIZE) if mixed_precision is None else bool(mixed_precision)
        mixed = want_mixed and n >= MIXED_MIN_SIZE
    else:
        mixed = False
    from tenuon import ops

    lu = ops.DenseLU(dtype_name, mixed_precision=mixed)
    work = f_order_copy(matrix)
    if stream is None:
        stream = torch.cuda.current_stream(matrix.device)
    lu.factorize(work, stream=_tenuon_stream(stream))
    item = 4 if matrix.dtype == torch.float32 else (12 if mixed else 8)
    return TenuonFactor(lu, matrix.dtype, matrix.device, n, item * n * n, mixed, work,
                        refinement_fallback=bool(getattr(lu, "refinement_fallback", False)))


def solve(factor: TenuonFactor, rhs: torch.Tensor, *, stream=None) -> torch.Tensor:
    """Solve ``A x = rhs`` with the stored Tenuon factorization *factor*.

    The caller's right-hand side is not changed: a Fortran-contiguous copy is
    solved in place.

    Parameters
    ----------
    factor : TenuonFactor
        A factorization from :func:`factorize`.
    rhs : torch.Tensor
        Right-hand sides with shape (n,) or (n, k) on the CUDA device, float32
        or float64. Other dtypes or devices are converted to those of *factor*.
    stream : torch.cuda.Stream or None, optional
        CUDA stream of the solve. None uses the current stream.

    Returns
    -------
    torch.Tensor
        The solution with the shape of *rhs*, in the dtype of *factor*. The
        solve updates ``factor.last_refinement_iterations`` and
        ``factor.refinement_fallback`` from the Tenuon operator after the
        solve.

    Raises
    ------
    ValueError
        If *factor* is not a Tenuon factorization or the shape of *rhs* does
        not agree with the order of the matrix.
    """
    if not is_factor(factor):
        raise ValueError("DenseLU.solve needs a Tenuon factorization from factorize.")
    if not isinstance(rhs, torch.Tensor):
        raise TypeError("DenseLU.solve requires a torch tensor right-hand side.")
    if rhs.dim() not in (1, 2) or int(rhs.shape[0]) != factor.n:
        raise ValueError(f"DenseLU.solve needs a right-hand side of shape ({factor.n},) or ({factor.n}, k).")
    squeeze = rhs.dim() == 1
    b = rhs.unsqueeze(-1) if squeeze else rhs
    if b.device != factor.device or b.dtype != factor.dtype:
        b = b.to(device=factor.device, dtype=factor.dtype)
    work = f_order_copy(b)
    if stream is None:
        stream = torch.cuda.current_stream(factor.device)
    factor.lu.solve(work, stream=_tenuon_stream(stream))
    _note_solve()
    factor.last_refinement_iterations = int(getattr(factor.lu, "last_refinement_iterations", 0))
    factor.refinement_fallback = bool(getattr(factor.lu, "refinement_fallback", False))
    return work.squeeze(-1) if squeeze else work


def solve_like(factor: TenuonFactor, rhs) -> torch.Tensor | np.ndarray:
    """Solve with *factor* and return the shape and host or device form of ``PanelSolver._lu_solve``.

    A numpy right-hand side gives a float64 numpy result on the host; a torch
    right-hand side gives a torch tensor on the factor device in the factor
    dtype. One-dimensional inputs keep their shape.

    Parameters
    ----------
    factor : TenuonFactor
        A factorization from :func:`factorize`.
    rhs : numpy.ndarray or torch.Tensor
        Right-hand sides with shape (n,) or (n, k).

    Returns
    -------
    numpy.ndarray or torch.Tensor
        The solution with the shape of *rhs*.
    """
    if isinstance(rhs, np.ndarray):
        is_1d = rhs.ndim == 1
        arr = rhs if rhs.flags.c_contiguous else np.ascontiguousarray(rhs)
        rhs_t = torch.from_numpy(arr)
        if is_1d:
            rhs_t = rhs_t.unsqueeze(-1)
        if factor.device.type != "cpu" or rhs_t.dtype != factor.dtype:
            rhs_t = rhs_t.to(device=factor.device, dtype=factor.dtype)
        sol_t = solve(factor, rhs_t)
        if factor.device.type != "cpu":
            sol_t = sol_t.to(torch.float64).cpu()
        return sol_t.squeeze(-1).numpy() if is_1d else sol_t.numpy()
    is_1d = rhs.ndim == 1
    rhs_t = rhs.unsqueeze(-1) if is_1d else rhs
    if rhs_t.device != factor.device or rhs_t.dtype != factor.dtype:
        rhs_t = rhs_t.to(device=factor.device, dtype=factor.dtype)
    sol_t = solve(factor, rhs_t)
    return sol_t.squeeze(-1) if is_1d else sol_t


def factor_bytes(value) -> int:
    """Return the device bytes of a Tenuon factorization from :func:`factorize` [B], or 0 for another object."""
    if is_factor(value):
        return int(value.nbytes)
    return 0
