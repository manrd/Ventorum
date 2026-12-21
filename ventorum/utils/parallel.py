# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parallel execution: two levels, chosen by Ventorum.

* **Inside one case**: the compiled (Numba) vortex kernels run on several
  threads. BLAS runs on one thread inside a solve, so that the two thread
  pools do not compete for the same cores.
* **Across cases**: independent cases (the angles of a sweep, the cases of
  a batch or of a ground-effect grid) run in parallel worker threads.

:func:`plan_parallel` decides how many workers to use and how many kernel
threads each worker gets. It uses the tuned values of the machine profile
(see :mod:`ventorum.hardware`) when one matches this machine, and the
built-in defaults otherwise. With ``n_jobs`` "auto", "max" or -1, the
product of workers and threads per worker never exceeds the number of
cores. An explicit integer ``n_jobs`` gives that many workers (at most one
per task); up to the number of cores the same rule holds. A larger integer
is the exception: each worker then gets one thread, and the product is
larger than the number of cores.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import numbers
import os
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

_controller = None
_controller_lock = threading.Lock()
_local = threading.local()
_tuner_thread_limit: int | None = None
# Keys of the profile warnings already given (one warning per key and process).
_warned: set[str] = set()
_warned_lock = threading.Lock()


def _warn_once(key: str, message: str) -> None:
    """Give *message* as a RuntimeWarning, once per *key* in this process."""
    with _warned_lock:
        if key in _warned:
            return
        _warned.add(key)
    warnings.warn(message, RuntimeWarning, stacklevel=4)


def _profile_count(value, name: str) -> int | None:
    """Return a machine-profile count as an int, or None when the value is not valid.

    A valid value is a finite number (or a numeric string), not a boolean.
    A value that is not valid gives one RuntimeWarning per *name* and
    process; the caller then uses its default.

    Parameters
    ----------
    value : object
        Value of the machine profile.
    name : str
        Name of the profile value, for the warning.

    Returns
    -------
    int or None
        The value truncated to an int, or None when it is not valid.
    """
    try:
        number = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number):
        _warn_once(name, f"The machine profile value {name} = {value!r} is not a finite number; "
                   "Ventorum uses the default.")
        return None
    return int(number)


def _affinity_count() -> int:
    """Count the logical processors in the process mask, or use the system count."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    try:
        kernel = ctypes.windll.kernel32
        process, system = ctypes.c_size_t(), ctypes.c_size_t()
        handle = ctypes.c_void_p(kernel.GetCurrentProcess())
        if kernel.GetProcessAffinityMask(handle, ctypes.byref(process), ctypes.byref(system)) and process.value:
            return process.value.bit_count()
    except (AttributeError, OSError):
        pass
    return os.cpu_count() or 1


def cpu_cores() -> int:
    """Return the CPU budget after affinity, the tuner cap and the Numba limit."""
    cores = max(1, _affinity_count())
    if _tuner_thread_limit is not None:
        cores = min(cores, _tuner_thread_limit)
    try:
        limit = int(os.environ.get("NUMBA_NUM_THREADS", "0"))
    except ValueError:
        return cores
    return min(cores, limit) if limit > 0 else cores


@contextlib.contextmanager
def _tuner_threads(limit: int):
    """Limit the tuner and its workers without changing the Numba pool size."""
    global _tuner_thread_limit
    previous = _tuner_thread_limit
    old = _set_kernel_threads(limit)
    _tuner_thread_limit = limit
    try:
        yield
    finally:
        _tuner_thread_limit = previous
        if old is not None:
            _set_kernel_threads(old)


def _blas_controller():
    """Return a cached threadpoolctl controller, or None if threadpoolctl is not installed."""
    global _controller
    if _controller is None:
        with _controller_lock:
            if _controller is None:
                try:
                    from threadpoolctl import ThreadpoolController
                except ImportError:  # pragma: no cover - threadpoolctl is a dependency
                    _controller = False
                else:
                    _controller = ThreadpoolController()
    return _controller or None


def _set_kernel_threads(n: int) -> int | None:
    """Set the Numba thread count of the calling thread. Return the old value, or None."""
    try:
        import numba
    except ImportError:  # pragma: no cover - numba is a dependency
        return None
    n = max(1, min(int(n), numba.config.NUMBA_NUM_THREADS))
    old = numba.get_num_threads()
    numba.set_num_threads(n)
    return old


def kernel_threads() -> int:
    """Return the number of kernel threads of the calling thread.

    This is the thread-local Numba count that :func:`solve_threads` and
    :func:`case_executor` set, or ``cpu_cores()`` when Numba is not
    installed. The Cython kernels take it as their ``num_threads`` argument.
    """
    try:
        import numba
    except ImportError:  # pragma: no cover - numba is a dependency
        return cpu_cores()
    return int(numba.get_num_threads())


_forced_single: list[int | None] = [None]


@contextlib.contextmanager
def forced_single_threads(n: int | None):
    """Force the kernel threads of a case that runs alone (used by the tuner)."""
    old = _forced_single[0]
    _forced_single[0] = n
    try:
        yield
    finally:
        _forced_single[0] = old


def _tuned_batch_threads(n_panels: int | None, family: str | None = None) -> int | None:
    """Return the tuned kernel threads of one case inside a multi-case batch, or None.

    The tuner writes the value per solver family and size class (key
    ``"batch_threads"`` as ``settings["batch_threads"][family][size_class]``
    with *family* one of ``"vlm"``, ``"linear"`` or ``"nonlinear"``); a
    missing or bad value gives None, and the caller uses all cores. A
    profile with the old flat form (``settings["batch_threads"][size_class]``)
    is ignored: it gives None. Without a family (None or unknown) it gives
    None.
    """
    from ventorum.hardware.profile import size_class, tuned_setting

    if family not in ("vlm", "linear", "nonlinear"):
        return None
    cls = size_class(n_panels)
    tuned = tuned_setting("batch_threads", family, cls, default=None)
    if tuned is None:
        return None
    value = _profile_count(tuned, f"batch_threads.{family}.{cls}")
    if value is None or value < 1:
        return None
    return max(1, min(value, cpu_cores()))


def single_case_threads(n_panels: int | None, batch: int = 1, family: str | None = None) -> int:
    """Return the number of kernel threads for one case (or one batch of cases) that runs alone.

    A batch of more than one case (for example the angles of a lifting-line
    sweep, computed in one kernel call) uses the tuned thread count of its
    solver family and size class, or all cores without one. Its kernel calls do the work of
    many cases.
    """
    if _forced_single[0] is not None:
        return int(_forced_single[0])
    if batch > 1:
        return _tuned_batch_threads(n_panels, family) or cpu_cores()
    cores = cpu_cores()
    return min(_tuned_single_threads(n_panels) or cores, cores)


def _tuned_single_threads(n_panels: int | None) -> int | None:
    """Return the valid tuned single-case thread count of the profile, or None.

    A missing, malformed, zero or negative value gives None (with one
    warning for a malformed value), so the caller uses its default.
    """
    from ventorum.hardware.profile import size_class, tuned_setting

    cls = size_class(n_panels)
    tuned = tuned_setting("single", cls, "threads")
    if tuned is None:
        return None
    value = _profile_count(tuned, f"single.{cls}.threads")
    return value if value is not None and value >= 1 else None


_blas_lock = threading.Lock()
_blas_depth = 0  # Number of threads inside blas_single_thread
_blas_limiter = None  # The threadpoolctl limit of the first entry


@contextlib.contextmanager
def blas_single_thread():
    """Run the BLAS and LAPACK calls inside the context on one thread.

    A dense solve of the size that Ventorum uses (up to a few hundred
    unknowns) is fastest on one thread: on a 12-core machine, OpenBLAS with
    all threads was 5 to 23 times slower for 100 to 400 unknowns. Without
    threadpoolctl the context does nothing.

    The BLAS thread count is a setting of the whole process, and the
    workers of :func:`case_executor` enter and leave the context at
    different times. The context therefore counts the threads that are
    inside it: the first entry sets one BLAS thread, and the last exit
    restores the count of the process from before the first entry. A
    limit per worker would restore the counts in the wrong order (a worker
    would get all BLAS threads again while it still runs, and the process
    would keep one BLAS thread after the run).
    """
    global _blas_depth, _blas_limiter
    ctl = _blas_controller()
    if ctl is None:
        yield
        return
    with _blas_lock:
        if _blas_depth == 0:
            _blas_limiter = ctl.limit(limits=1, user_api="blas")
        _blas_depth += 1
    try:
        yield
    finally:
        with _blas_lock:
            _blas_depth -= 1
            if _blas_depth == 0 and _blas_limiter is not None:
                _blas_limiter.restore_original_limits()
                _blas_limiter = None


@contextlib.contextmanager
def solve_threads(n_panels: int | None = None, batch: int = 1, family: str | None = None):
    """Set the thread policy inside one solve (or one batch of *batch* cases on the same lattice).

    * BLAS runs on one thread while the compiled kernels run (on a 4-core
      machine a vortex-lattice solve took 64 ms with both on 4 threads, and
      24 ms with BLAS on 1 thread).
    * In a worker of :func:`case_executor` the kernels keep the thread count
      of the worker. A case that runs alone uses the tuned thread count for
      its size (all cores by default); a batch uses the tuned
      ``batch_threads`` count of its solver family and size class (all cores by default, see
      :func:`single_case_threads`). The thread count does not change the
      results (each kernel row is computed by one thread).
    * The panel count is stored in a thread-local variable for the duration
      of the context, so that the kernel backend resolver can use the size
      class of the solve. The old value is restored after the context.

    The settings apply only inside the context; the caller's settings are
    restored after it.
    """
    from ventorum.aero.vortex import get_kernel_backend

    old_n_panels = getattr(_local, "n_panels", None)
    _local.n_panels = n_panels
    try:
        old_threads = None
        if get_kernel_backend() in ("numba", "cython") and getattr(_local, "worker_threads", None) is None:
            plan = getattr(_local, "plan", None)
            if plan is not None and _forced_single[0] is None and batch == 1:
                # A serial run_cases plan supplies a fallback for this solve.
                tuned = _tuned_single_threads(n_panels)
                threads = min(tuned, cpu_cores()) if tuned is not None else plan.threads_per_worker
            else:
                threads = single_case_threads(n_panels, batch, family)
            old_threads = _set_kernel_threads(threads)
        try:
            # BLAS on one thread for every kernel backend: the dense solves of
            # Ventorum are small, and a multi-threaded OpenBLAS solve of 100 to
            # 400 unknowns was 5 to 23 times slower than on one thread.
            with blas_single_thread():
                yield
        finally:
            if old_threads is not None:
                _set_kernel_threads(old_threads)
    finally:
        _local.n_panels = old_n_panels


@dataclass(frozen=True)
class ParallelPlan:
    """How to run a set of independent cases."""

    workers: int              # cases that run at the same time
    threads_per_worker: int   # kernel threads of each case
    source: str               # "user", "profile" or "default"


def _panel2d_plan(n_tasks: int, workers: int | None = None) -> ParallelPlan:
    """Select the measured split for independent viscous airfoil sequences.

    The 2D solver uses dense CPU solves. A lattice plan does not predict
    their cost. Keep the serial batch path until the full tuner measures
    this workload. When fewer cases run, keep the measured thread count.

    Parameters
    ----------
    n_tasks : int
        Number of independent airfoil sequences.
    workers : int or None
        Requested worker count. With None, use the measured split if available.

    Returns
    -------
    ParallelPlan
        Worker count, kernel threads per worker and source of the plan.
    """
    from ventorum.hardware.profile import tuned_setting

    if workers is not None:
        plan = _plan_parallel(n_tasks, None, workers, "panel2d_batch")
        # A table worker count alone has no measured row split.
        return ParallelPlan(plan.workers, 1, "user") if plan.source == "user" else plan
    inner = getattr(_local, "worker_threads", None)
    if inner is not None:
        return ParallelPlan(1, inner, "nested")
    cores = cpu_cores()
    default = ParallelPlan(1, cores, "default")
    if n_tasks <= 1:
        return default
    entry = tuned_setting("panel2d_batch")
    if not isinstance(entry, dict):
        return default
    w = _profile_count(entry.get("workers"), "panel2d_batch.workers")
    t = _profile_count(entry.get("threads"), "panel2d_batch.threads")
    if w is None or t is None:
        return default
    if w < 1 or t < 1:
        _warn_once("panel2d_batch.counts", "The machine profile panel2d_batch counts must be positive. "
                   "Ventorum uses the default.")
        return default
    w = min(w, cores, n_tasks)
    return ParallelPlan(w, min(t, cores // w), "profile")


_panel2d_lock = threading.Lock()
_local_lu = threading.local()


@contextlib.contextmanager
def _panel2d_lu():
    """Keep torch CPU LU on one thread for bitwise agreement across case splits.

    A multi-threaded LU can sum in a different order, and it can return
    invalid pivots for a near-singular float32 matrix. The context is
    re-entrant: nested calls set the count once and restore it at the last
    exit. The thread count of torch is thread-local (torch 2.6), so each
    thread saves and restores its own value; the lock serialises the access
    for torch versions with a process-wide count.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a dependency
        yield
        return
    depth = getattr(_local_lu, "depth", 0)
    if depth == 0:
        with _panel2d_lock:
            _local_lu.previous = torch.get_num_threads()
            if _local_lu.previous != 1:
                torch.set_num_threads(1)
    _local_lu.depth = depth + 1
    try:
        yield
    finally:
        _local_lu.depth = depth
        if depth == 0:
            previous, _local_lu.previous = _local_lu.previous, None
            if previous != 1:
                with _panel2d_lock:
                    torch.set_num_threads(previous)


def _panel2d_parallel_rows() -> bool:
    """Return whether a viscous batch worker has several threads for independent rows."""
    return getattr(_local, "panel2d_rows", False)


def _run_panel2d_cases(func, items, plan: ParallelPlan) -> list:
    """Run complete airfoil sequences in input order with one CPU thread policy.

    Keep the LU thread limit for the life of the pool. Each worker
    applies it to its local runtime. The measured thread count controls
    independent rows of the Newton step.

    Parameters
    ----------
    func : callable
        Function that solves one sequence.
    items : iterable
        Independent sequence inputs.
    plan : ParallelPlan
        Worker and kernel thread counts for these sequences.

    Returns
    -------
    list
        One result from ``func`` per input, in input order.
    """
    if plan.source in ("nested", "default") or (plan.workers == 1 and plan.source == "user"):
        return [func(item) for item in items]

    import torch

    def run(item):
        with _panel2d_lock:
            torch.init_num_threads()
        _local.panel2d_rows = plan.threads_per_worker > 1
        with _panel2d_lu():
            return func(item)

    with _panel2d_lu(), blas_single_thread():
        if plan.workers > 1:
            with case_executor(plan) as pool:
                return list(pool.map(run, items))
        old = _set_kernel_threads(plan.threads_per_worker)
        _local.worker_threads = plan.threads_per_worker
        _local.panel2d_rows = plan.threads_per_worker > 1
        try:
            return [func(item) for item in items]
        finally:
            _local.worker_threads = None
            _local.panel2d_rows = False
            if old is not None:
                _set_kernel_threads(old)


def _default_plan(n_tasks: int, n_panels: int | None, cores: int) -> tuple[int, int]:
    """Return the built-in plan (workers, threads per worker) for a machine with no profile.

    Small cases cannot use many kernel threads well, so they run side by
    side; large cases run one at a time on all cores.
    """
    from ventorum.hardware.profile import size_class

    cls = size_class(n_panels)
    if cls == "small":
        workers = min(n_tasks, cores)
    elif cls == "medium":
        workers = min(n_tasks, max(1, cores // 2))
    else:
        workers = 1
    return workers, max(1, cores // max(1, workers))


def plan_parallel(n_tasks: int, n_panels: int | None = None, n_jobs: int | str | None = "auto") -> ParallelPlan:
    """Return the plan for a sweep of *n_tasks* cases of about *n_panels* panels each.

    A sweep can share a lattice and solve all angles as one batch.
    :func:`run_cases` uses a separate plan for independent cases.

    Parameters
    ----------
    n_tasks : int
        Number of independent cases.
    n_panels : int or None
        Panels of one case (it selects the size class); None means small.
    n_jobs : int, str or None
        ``"auto"`` (or None): the tuned plan of this machine, else the
        built-in default. A positive integer: that many workers. ``-1`` or
        ``"max"``: one worker per core. ``1``: one case at a time. Explicit
        and default plans divide the cores among the workers. A tuned plan
        keeps its thread count unless the active worker count is reduced;
        then the kernel threads per worker are the cores divided by the workers.
    """
    return _plan_parallel(n_tasks, n_panels, n_jobs, "sweep")


def _plan_parallel(n_tasks: int, n_panels: int | None, n_jobs: int | str | None, entry: str) -> ParallelPlan:
    """Read the worker split for the requested workload and apply the process limits."""
    from ventorum.hardware.profile import size_class, tuned_setting

    if n_jobs is not None:
        if isinstance(n_jobs, str):
            valid_jobs = n_jobs.lower() in ("auto", "max")
        else:
            valid_jobs = (not isinstance(n_jobs, bool) and isinstance(n_jobs, numbers.Integral)
                          and (n_jobs == -1 or n_jobs >= 1))
        if not valid_jobs:
            raise ValueError(f"n_jobs={n_jobs!r} must be a positive integer, -1, 'auto' or 'max'.")
    cores = cpu_cores()
    inner = getattr(_local, "worker_threads", None)
    if inner is not None:
        # Already inside a worker: no nested pool, the worker's threads only.
        return ParallelPlan(1, inner, "nested")
    if n_tasks <= 1:
        return ParallelPlan(1, cores, "default")
    if n_jobs is None or (isinstance(n_jobs, str) and n_jobs.lower() == "auto"):
        cls = size_class(n_panels)
        tuned = tuned_setting(entry, cls)
        # Profiles with only the original batch entry have no separate sweep plan.
        if entry == "sweep" and not isinstance(tuned, dict):
            entry = "batch"
            tuned = tuned_setting(entry, cls)
        if isinstance(tuned, dict) and tuned.get("workers") is not None:
            # A profile value that is not a finite number gives the default with one warning.
            workers = _profile_count(tuned["workers"], f"{entry}.{cls}.workers")
            threads = tuned.get("threads")
            t_value = None if threads is None else _profile_count(threads, f"{entry}.{cls}.threads")
            if (workers is not None and workers >= 1
                    and (t_value is None or t_value >= 1)):
                w = max(1, min(workers, n_tasks, cores))
                # Fewer active workers need a new division of the core budget.
                # Otherwise keep the valid tuned thread count.
                t = max(1, cores // w if w < workers or t_value is None
                        else min(t_value, cores // w))
                return ParallelPlan(w, t, "profile")
            if ((workers is not None and workers < 1)
                    or (t_value is not None and t_value < 1)):
                _warn_once(f"{entry}.{cls}.counts", f"The machine profile {entry} counts must be positive; "
                           "Ventorum uses the default.")
        w, t = _default_plan(n_tasks, n_panels, cores)
        return ParallelPlan(w, t, "default")
    if isinstance(n_jobs, str):
        if n_jobs.lower() != "max":
            raise ValueError(f"n_jobs={n_jobs!r} must be a positive integer, -1, 'auto' or 'max'.")
        w = min(n_tasks, cores)
    else:
        n = int(n_jobs)
        if n == -1:
            w = min(n_tasks, cores)
        elif n < 1:
            raise ValueError(f"n_jobs={n_jobs!r} must be a positive integer, -1, 'auto' or 'max'.")
        else:
            w = min(n, n_tasks)
    return ParallelPlan(w, max(1, cores // w), "user")


def estimate_panels(aircraft, settings) -> int | None:
    """Return the panel count of the vortex lattice of *aircraft* (an estimate for the parallel plan).

    An automatic ``n_chord`` counts as 4, the free-air count without a
    deflected control. In ground effect and with a deflected control the
    solve uses more chordwise panels (at least 16 with a control), so the
    count is too small there. A caller that knows the case condition must
    give the plan the panel count of the solved mesh instead (the agent
    tools use the automatic count of the condition).

    Parameters
    ----------
    aircraft : Aircraft
        Aircraft of the cases.
    settings : SolverSettings
        Solver settings of the cases.

    Returns
    -------
    int or None
        Panel count [-], or None when the lattice cannot be built.
    """
    try:
        from ventorum.geometry import lattice_cache
        from ventorum.geometry.lattice import build_lattice

        n_chord = settings.n_chord if settings.n_chord else 4
        chord_spacing = getattr(settings, "chord_spacing", "uniform")
        key = lattice_cache.lattice_key(aircraft, settings, "vlm", n_chord, chord_spacing)
        lat = lattice_cache.get_or_build(key, lambda: build_lattice(
            aircraft, settings, collocation="vlm", n_chord=n_chord, chord_spacing=chord_spacing,
        ))
        return int(lat.n_panels)
    except Exception:  # noqa: BLE001 - only an estimate
        return None


def run_cases(func, items, n_panels: int | None = None, n_jobs: int | str | None = "auto") -> list:
    """Run *func* on each item with the parallel plan, and return the results in input order.

    When the plan runs the cases one at a time and comes from the user or
    the machine profile, the plan is kept in a thread-local variable while
    the cases run, so that the dispatch record of each result names it
    (see :func:`_dispatch_plan`). A forced or tuned single-case count
    takes precedence over the thread count of this serial plan.
    """
    items = list(items)
    plan = _plan_parallel(len(items), n_panels, n_jobs, "batch")
    if plan.workers <= 1:
        if plan.source not in ("user", "profile"):
            return [func(it) for it in items]
        old = getattr(_local, "plan", None)
        _local.plan = plan
        try:
            return [func(it) for it in items]
        finally:
            _local.plan = old
    with case_executor(plan) as ex:
        return list(ex.map(func, items))


def _worker_init(plan: ParallelPlan) -> None:
    """Set the kernel threads of a worker thread and keep the plan of its pool."""
    _local.worker_threads = plan.threads_per_worker
    _local.plan = plan
    _set_kernel_threads(plan.threads_per_worker)


@contextlib.contextmanager
def case_executor(plan: ParallelPlan):
    """Yield a thread pool that runs cases with the thread counts of *plan*.

    Each worker thread sets its own Numba thread count and keeps *plan* in
    a thread-local variable (the dispatch record of the results names it).
    Use ``executor.map`` or ``executor.submit`` as with any
    ``concurrent.futures`` executor.
    """
    with ThreadPoolExecutor(max_workers=plan.workers, initializer=_worker_init,
                            initargs=(plan,)) as ex:
        yield ex


def _dispatch_plan(n_panels: int | None, batch: int = 1, family: str | None = None) -> tuple[int, int, str]:
    """Return the plan that runs the calling solve, for the dispatch record.

    Call it inside :func:`solve_threads`, so that the kernel thread count is
    the count of the solve.

    Parameters
    ----------
    n_panels : int or None
        Panel count of the lattice (it selects the size class).
    batch : int, optional
        Number of cases that the solve computes together.
    family : str or None, optional
        Solver family (``"vlm"``, ``"linear"`` or ``"nonlinear"``); it selects
        the tuned ``batch_threads`` entry with the size class. None uses all
        cores.

    Returns
    -------
    tuple of (int, int, str)
        ``(workers, threads, source)``. *workers* is the number of cases
        that run at the same time, *threads* the kernel threads of the
        calling thread and *source* the source of the plan: ``"user"``,
        ``"profile"``, ``"default"`` or ``"nested"``. In a worker of
        :func:`case_executor` the plan of the pool applies. A serial
        :func:`run_cases` keeps the plan source and reports the actual
        thread count of the solve. In a worker
        thread without a known plan, the source is ``"nested"``. A solve
        that runs alone has one worker; its thread count comes from the
        user (:func:`forced_single_threads`), from the tuned single-case
        setting of the profile, or from the default (all cores). A batch of
        several cases uses the tuned ``batch_threads`` setting of its solver
        family and size class when the profile has one, else all cores.
    """
    threads = max(1, kernel_threads())
    plan = getattr(_local, "plan", None)
    if plan is not None:
        return max(1, int(plan.workers)), threads, plan.source
    if getattr(_local, "worker_threads", None) is not None:
        return 1, threads, "nested"
    if _forced_single[0] is not None:
        return 1, threads, "user"
    if batch > 1:
        return 1, threads, "profile" if _tuned_batch_threads(n_panels, family) else "default"
    return 1, threads, "profile" if _tuned_single_threads(n_panels) else "default"


def resolve_workers(n_tasks: int, n_jobs: int | str | None = "auto", max_cap: int = 16) -> int:
    """Return the number of workers for *n_tasks* independent cases.

    Kept for callers that need only the worker count; new code should use
    :func:`plan_parallel` and :func:`case_executor`, which also set the
    kernel threads of each worker.
    """
    return min(_plan_parallel(n_tasks, None, n_jobs, "batch").workers, max(1, max_cap))
