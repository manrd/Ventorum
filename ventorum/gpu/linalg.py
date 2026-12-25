# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Dense solvers of PyTorch for tensors on the GPU, one thread at a time.

The functions take the arguments and give the results of the functions of
``torch.linalg`` with the same names. A call with a tensor on the GPU holds
one lock of the process while the host queues the work. The dense GPU
solvers of PyTorch need this for two reasons:

* The Linux CUDA builds load the library of these solvers at the first call
  of a process. When several threads make this call at the same time, one
  passes and the others raise "lazy wrapper should be called at most once"
  (https://github.com/pytorch/pytorch/issues/90613).
* The LU factorisation of a batch of small systems can give wrong pivots
  when several threads call the solvers at the same time. It raises no error,
  and the solution is wrong. A larger solve that runs at the same time in
  another thread can get a wrong solution too. ``tests/test_gpu_linalg.py``
  has a PyTorch program that shows it.

Solver instances in threads (:func:`ventorum.run_parallel_instances`) make
such calls. All modules of the package use the functions below for each
factorisation or solve of a tensor that can be on the GPU. A call with a CPU
tensor takes no lock.
"""

from __future__ import annotations

import threading

import torch

_lock = threading.Lock()


def _call(name: str, matrix: torch.Tensor, *args, **kwargs):
    """Return ``torch.linalg.<name>(matrix, ...)``; the call holds the lock when *matrix* is on the GPU."""
    function = getattr(torch.linalg, name)
    if not matrix.is_cuda:
        return function(matrix, *args, **kwargs)
    with _lock:
        return function(matrix, *args, **kwargs)


def solve(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Return X of ``A X = B`` (``torch.linalg.solve``).

    On the GPU the host waits for the result to test it for a singular
    system. The wait is outside the lock, so the other threads can queue
    their work.
    """
    if not A.is_cuda:
        return torch.linalg.solve(A, B)
    X, info = _call("solve_ex", A, B)
    if bool(info.any()):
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
