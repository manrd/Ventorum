# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Dense solvers of PyTorch for tensors on the GPU, one thread at a time.

The functions take the arguments and give the results of the functions of
``torch.linalg`` with the same names. A call with a tensor on the GPU holds
one lock of the process. The dense GPU solvers of PyTorch need this for three
reasons:

* The Linux CUDA builds load the library of these solvers at the first call
  of a process. When several threads make this call at the same time, one
  passes and the others raise "lazy wrapper should be called at most once"
  (https://github.com/pytorch/pytorch/issues/90613).
* The LU factorisation of a batch of small systems can give wrong pivots
  when several threads call the solvers at the same time. It raises no error,
  and the solution is wrong. A larger solve that runs at the same time in
  another thread can get a wrong solution too. ``tests/test_gpu_linalg.py``
  has a PyTorch program that shows it.
* A batched call keeps the addresses of its matrices in pinned host memory and
  gives this memory back before the GPU has read it. The LU factorisation of a
  batch waits for the GPU, but a solve of a large batch does not, and the next
  call of another thread can write over the addresses. The solution is then
  NaN or wrong, without an error. PyTorch 2.6.0 does this in float64 for more
  than 8 systems with more than 512 unknowns. Float32 batches gave correct
  results without the wait. The lock of a large batch of each other type is
  therefore free only when the GPU has finished the call.

Solver instances in threads (:func:`ventorum.run_parallel_instances`) make
such calls. All modules of the package use the functions below for each
factorisation or solve of a tensor that can be on the GPU. A call with a CPU
tensor takes no lock.

The lock does not cover two cases. A backward pass of PyTorch makes its solves
in the thread of autograd, without the functions below. Pinned memory that
another thread of the user allocates (``pin_memory=True``) comes from the same
pool, and it can spoil a batched call of this module.
"""

from __future__ import annotations

import threading

import torch

_lock = threading.Lock()

#: Batches with more unknowns per system than this wait for the GPU before the lock is free, except float32
#: batches. PyTorch 2.6.0 needs it in float64 above 512 unknowns for more than 8 systems, and the limit has a margin for
#: other versions. The complex types wait too: nothing shows that they can do without it. A float32 batch does not
#: wait, because the wait would slow the large nonlinear batches down.
_WAIT_ABOVE = 256


def _call(name: str, matrix: torch.Tensor, *args, **kwargs):
    """Return ``torch.linalg.<name>(matrix, ...)``; the call holds the lock when *matrix* is on the GPU."""
    function = getattr(torch.linalg, name)
    if not matrix.is_cuda:
        return function(matrix, *args, **kwargs)
    with _lock:
        result = function(matrix, *args, **kwargs)
        if matrix.dtype != torch.float32 and matrix.shape[-1] > _WAIT_ABOVE and matrix.shape[:-2].numel() > 1:
            torch.cuda.current_stream(matrix.device).synchronize()
        return result


def solve(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Return X of ``A X = B`` (``torch.linalg.solve``).

    On the GPU the host waits for the result to test it for a singular
    system. For one system, or a batch of small systems, this wait is outside
    the lock, so the other threads can queue their work.
    """
    if not A.is_cuda:
        return torch.linalg.solve(A, B)
    X, info = _call("solve_ex", A, B)
    if info.cpu().any():  # The copy to the host costs less than a reduction on the GPU.
        return _call("solve", A, B)  # It raises the error of PyTorch for the singular system.
    return X


def lu_factor(A: torch.Tensor):
    """Return the LU factors and the pivots of *A* (``torch.linalg.lu_factor``)."""
    return _call("lu_factor", A)


def lu_factor_ex(A: torch.Tensor):
    """Return the LU factors, the pivots and the error codes of *A* (``torch.linalg.lu_factor_ex``)."""
    return _call("lu_factor_ex", A)


def lu_solve(LU: torch.Tensor, pivots: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Return X of ``A X = B`` from the factors of *A* (``torch.linalg.lu_solve``)."""
    return _call("lu_solve", LU, pivots, B)


def inv_ex(A: torch.Tensor):
    """Return the inverse and the error codes of *A* (``torch.linalg.inv_ex``)."""
    return _call("inv_ex", A)


def det(A: torch.Tensor) -> torch.Tensor:
    """Return the determinant of *A* (``torch.linalg.det``, from an LU factorisation)."""
    return _call("det", A)


def lstsq(A: torch.Tensor, B: torch.Tensor):
    """Return the least-squares solution of ``A X = B`` (``torch.linalg.lstsq``)."""
    return _call("lstsq", A, B)


def solve_triangular(A: torch.Tensor, B: torch.Tensor, *, upper: bool, unitriangular: bool = False) -> torch.Tensor:
    """Return X of ``A X = B`` for a triangular *A* (``torch.linalg.solve_triangular``)."""
    return _call("solve_triangular", A, B, upper=upper, unitriangular=unitriangular)
