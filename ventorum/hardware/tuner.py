# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Machine tuner: measure this machine and write its profile.

The tuner runs only when it is called: at setup (``ventorum-tune``), or when a
user or an AI agent asks for it (:func:`tune_machine`). It never runs before
an ordinary analysis. A full run takes many minutes (more than ten on the
reference machine). A quick run is shorter. It skips the large cases and
reduces the repeats, the GPU batches and the number of gradient devices.

It measures, for each case size (see :data:`ventorum.hardware.profile.SIZE_CLASSES`):

* the kernel backend for each kernel function (tensor, influence, induced,
  trefftz), among the available compiled backends and numpy;
* the best number of kernel threads for one case that runs alone, with a
  paired check of the gain against the CPU budget;
* the split of workers and threads per worker for independent cases
  (``batch``), and separately for angles on one lattice (``sweep``);
* the kernel threads of one case inside a multi-case batch that runs alone
  (a 33-case batch of each solver family on one lattice, on the sweep
  path). A single or batch count must beat the CPU budget by more than
  5 % plus the noise of the paired trials;
* with a GPU and the GPU pipelines (:mod:`ventorum.gpu`, CUDA or ROCm),
  the kernel backend of the GPU for each precision (entry
  ``gpu.kernels.<precision>``: ``"warp"`` or ``"torch"``, and ``"tenuon"``
  at float64 when its parity record is ok; the candidates are timed per
  precision and Tenuon is timed only at float64) and a cost model of the
  CPU and GPU paths per solver family (the rule of the ``"auto"`` device);
* in full mode, cold panel solves on three half meshes, with Numba on the
  CPU and the default solve precision on the GPU; a separate gain gate
  and self-check keep only GPU winners that beat the CPU by more than 5 %;
* the backend of the vector-Jacobian products of the adjoint gradients
  (entry ``grad_vjp``: per size class and device, the fastest of the
  compiled VJP kernels and the PyTorch reference copy, see
  :mod:`ventorum.sensitivity.kernels`). The GPU candidates are timed per
  precision, Tenuon only at float64 (its VJP kernels run in float64 only),
  and the GPU entry has one choice per precision. A profile without this
  entry, or with one GPU name for both precisions (an older profile), still
  loads; without an entry the gradients use the built-in default.

It measures once per machine, from the rows of the GPU step (no extra
timing), the smallest work where the GPU median beats the CPU median per
solver family (``min_work`` at 1 case, ``min_cases`` at 33 cases). The full
mode also times the chunk caps of the CPU ground-effect batch and of the
adjoint gradients per path. It measures the CPU worker and thread counts
for independent Ventorum-2D viscous sequences (``panel2d_batch``). A quick
run keeps the defaults for these steps.

It also records the GPUs that it finds. Tuning changes the speed. With
float32, the GPU results agree with the float64 results of the CPU within the
parity tolerance of the GPU tests, 2e-5 relative (the GPU guide gives the
measured differences and their cases).

The design (fingerprint, stored profile, safe defaults) follows the original
Ventorum tuner (ventorum.legacy.hardware).
"""

from __future__ import annotations

import contextlib
import copy
import datetime as _dt
import math
import os
import subprocess
import sys
import time
from typing import Any

import numpy as np

# Lattice sizes of the test cases: (panels per semi-span, chordwise panels).
_CASES = {
    "small": (20, 4),     # 160 panels
    "medium": (60, 8),    # 960 panels
    "large": (100, 16),   # 3200 panels
}
_REPEATS = {"small": 7, "medium": 3, "large": 2}
# Repeats of a quick run.
_QUICK_REPEATS = {"small": 3, "medium": 2}
_TIE = 0.03  # a setting with fewer threads wins if it is less than 3 % slower


def _repeats(cls: str, quick: bool) -> int:
    """Return the timed repeats of one timing for case class *cls*."""
    if quick:
        return _QUICK_REPEATS.get(cls, _REPEATS[cls])
    return _REPEATS[cls]


def _wing(n_panels: int, n_chord: int):
    import ventorum as vt

    wing = vt.LiftingSurface(name="TuningWing", semi_span=5.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.6), vt.WingSection(y_frac=1.0, chord=0.9, twist=np.radians(-2.0)),
    ])
    st = vt.SolverSettings(solver_type="vlm", n_panels=n_panels, n_chord=n_chord)
    return vt.Aircraft(name="TuningWing", surfaces=[wing]), st


def _time(fn, repeats: int) -> float:
    fn()  # warm-up (compilation, caches)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def _time_warm(fn, repeats: int, warm_seconds: float = 0.5) -> float:
    """Return the median time of *fn* after it ran for *warm_seconds* (a GPU comes out of its idle clocks)."""
    t_end = time.perf_counter() + warm_seconds
    fn()
    while time.perf_counter() < t_end:
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def _thread_candidates(cores: int) -> list[int]:
    c = {1, cores}
    k = 2
    while k < cores:
        c.add(k)
        k *= 2
    return sorted(c)


def _pick(timings: dict[int, float]) -> int:
    """Return the key with the smallest time; fewer threads win a tie."""
    best = min(timings.values())
    return min(k for k, t in timings.items() if t <= best * (1.0 + _TIE))


@contextlib.contextmanager
def _kernel_backend(name: str):
    from ventorum.aero import vortex

    old = vortex._kernel_backend
    vortex.set_kernel_backend(name)
    try:
        yield
    finally:
        vortex._kernel_backend = old


@contextlib.contextmanager
def _own_kernel_settings():
    """Run without a manual Tenuon selection, and give back the settings of the user at the end.

    A manual Tenuon selection (``set_kernel_backend("tenuon")``,
    ``ventorum.gpu.set_kernel_backend("tenuon")`` or the environment variables
    ``VENTORUM_KERNEL`` and ``VENTORUM_GPU_KERNELS``) refuses every solve
    while Tenuon cannot run or its last parity check failed, and the text of
    the refusal sends the user to the tuner. The tuner checks Tenuon again
    and applies each candidate itself, so it uses the automatic choice
    instead. The kernel settings, the GPU precision and the device come back
    by assignment, also after an error: a setter checks its value and can
    refuse it.
    """
    from ventorum import gpu
    from ventorum.aero import vortex

    old = gpu._kernels, gpu._precision, gpu._device, vortex._kernel_backend
    try:
        if gpu._kernels == "tenuon":
            gpu._kernels = "auto"
        if vortex._kernel_backend == "tenuon":
            vortex._kernel_backend = "auto"
        yield
    finally:
        gpu._kernels, gpu._precision, gpu._device, vortex._kernel_backend = old


_tenuon_gate_cache: dict[str, Any] | None = None


def reset_tenuon_gate() -> None:
    """Forget the cached Tenuon capability and parity gate of this process."""
    global _tenuon_gate_cache
    _tenuon_gate_cache = None


def _tenuon_gate(refresh: bool = False) -> dict[str, Any]:
    """Run the capability probe and the fixed-input parity check of Tenuon once.

    The parity check compares every wrapped kernel family against the numpy
    reference kernels on small fixed inputs. The result is kept for the
    process, so that the tuner times Tenuon only after one check. A failed
    capability probe or parity check gives ``parity_ok`` False and a reason.

    Returns
    -------
    dict
        Keys ``available``, ``version``, ``capabilities``, ``capability_key``,
        ``parity_ok``, ``checks``, ``max_rel``, ``tolerance``, ``failed``,
        ``ventorum_version``, ``check_suite``, ``date`` (of the check, UTC),
        ``seconds`` and ``reason``.
    """
    global _tenuon_gate_cache
    if _tenuon_gate_cache is not None and not refresh:
        return _tenuon_gate_cache
    from ventorum.utils import tenuon as tp

    from ventorum.utils import tenuon_parity as tup
    from ventorum.utils import tenuon_parity_store as store

    result = tp.probe(refresh=refresh)
    if not result.ok:
        detail = result.error or ", ".join(result.missing) or "unknown reason"
        _tenuon_gate_cache = {
            "available": False,
            "version": result.version,
            "capabilities": dict(result.capabilities),
            "capability_key": result.capability_key,
            "parity_ok": False,
            "checks": [],
            "max_rel": {},
            "tolerance": {},
            "failed": {},
            "ventorum_version": store.ventorum_version(),
            "check_suite": tup.CHECK_SUITE_VERSION,
            "seconds": 0.0,
            "reason": f"Tenuon is not available: {detail}",
        }
        return _tenuon_gate_cache

    try:
        record = tup.run_parity_check()
    except Exception as exc:  # noqa: BLE001 - a failed check excludes Tenuon
        record = {
            "version": result.version,
            "capability_key": result.capability_key,
            "parity_ok": False,
            "checks": tup.check_names(),
            "max_rel": {},
            "tolerance": {},
            "failed": {"probe": f"{type(exc).__name__}: {exc}"},
            "ventorum_version": store.ventorum_version(),
            "check_suite": tup.CHECK_SUITE_VERSION,
            "date": store.utc_date(),
            "seconds": 0.0,
        }
    ok = bool(record.get("parity_ok"))
    tup.remember(record)
    _tenuon_gate_cache = {
        "available": True,
        "version": result.version,
        "capabilities": dict(result.capabilities),
        "capability_key": result.capability_key,
        "parity_ok": ok,
        "checks": list(record.get("checks", [])),
        "max_rel": dict(record.get("max_rel", {})),
        "tolerance": dict(record.get("tolerance", {})),
        "failed": dict(record.get("failed", {})),
        "ventorum_version": record.get("ventorum_version"),
        "check_suite": record.get("check_suite"),
        "date": record.get("date"),
        "seconds": float(record.get("seconds", 0.0)),
        "reason": None if ok else "Tenuon parity check failed: " + tup.failure_text(record),
    }
    return _tenuon_gate_cache


def _tenuon_ok() -> bool:
    """Return True when the Tenuon capability probe and parity check pass on this machine."""
    return bool(_tenuon_gate()["parity_ok"])


def _tenuon_profile_keys(gate: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the profile ``settings`` and ``measurements`` entries of a Tenuon gate record."""
    settings = {
        "parity_ok": bool(gate.get("parity_ok")),
        "capability_key": gate.get("capability_key"),
        "version": gate.get("version"),
        "checks": list(gate.get("checks", [])),
        "ventorum_version": gate.get("ventorum_version"),
        "check_suite": gate.get("check_suite"),
        "date": gate.get("date"),
    }
    if not settings["parity_ok"]:
        settings["failed"] = dict(gate.get("failed", {}))
        settings["reason"] = gate.get("reason")
    measurements = dict(gate)
    return settings, measurements


def _available_backends() -> list[str]:
    """Return the available kernel backends in preference order.

    Tenuon is added only when its capability probe and parity check pass on
    this machine.
    """
    from ventorum.aero import vortex as V

    backends = []
    if V._nb.HAVE_NUMBA:
        backends.append("numba")
    if V._HAVE_CYTHON:
        backends.append("cython")
    if _tenuon_ok():
        backends.append("tenuon")
    if V._HAVE_TORCH:
        backends.append("torch")
    backends.append("numpy")
    return backends


def _pick_backend(timings: dict[str, float]) -> str:
    """Return the fastest backend; numba wins a tie, then cython, then tenuon, then torch, then numpy.

    Numba comes first because it needs no C compiler on reinstall. Tenuon
    must beat the earlier backends by more than the tie window ``_TIE``.
    """
    best = min(timings.values())
    close = [b for b, t in timings.items() if t <= best * (1.0 + _TIE)]
    for pref in ("numba", "cython", "tenuon", "torch", "numpy"):
        if pref in close:
            return pref
    return min(timings, key=timings.get)


def _measure_kernels(cls: str, ac, st, cores: int, quick: bool = False) -> tuple[dict[str, str], dict[str, dict[str, float]]]:
    """Time each kernel function for each backend of one case size.

    Returns the chosen backend per kernel and the raw times in seconds.
    """
    from ventorum.aero import vortex as V
    from ventorum.aero.system import UnknownMap, build_sources, panel_targets
    from ventorum.geometry.lattice import build_lattice
    from ventorum.utils import parallel as par

    lat = build_lattice(ac, st, collocation="vlm", n_chord=st.n_chord)
    n = lat.n_panels
    src = build_sources(lat, np.array([1.0, 0.0, 0.05]), UnknownMap(np.arange(n), np.arange(n), False), None)
    tg = panel_targets(lat, np.arange(n))
    gamma = np.linspace(0.5, 2.0, n)
    reps = _repeats(cls, quick)

    backends = _available_backends()
    if cls != "small" and len(backends) > 1:
        # Numpy is about 10 times slower at medium and large; skip it when a
        # compiled backend is available.
        backends = [b for b in backends if b != "numpy"]

    choices: dict[str, str] = {}
    times: dict[str, dict[str, float]] = {}
    for kernel in V.KERNELS:
        times[kernel] = {}
        for backend in backends:
            with _kernel_backend(backend), par.forced_single_threads(cores), par.solve_threads(n):
                times[kernel][backend] = _time(_kernel_fn(kernel, lat, src, tg, gamma, n), reps)
        choices[kernel] = _pick_backend(times[kernel])
    return choices, times


def _kernel_fn(kernel: str, lat, src, tg, gamma, n: int):
    """Return a zero-argument function that calls one kernel of the lattice."""
    from ventorum.aero import vortex as V

    if kernel == "tensor":
        def fn():
            return V.horseshoe_velocity_tensor(lat.cp, src, tg)
    elif kernel == "influence":
        def fn():
            return V.influence_matrix(lat.cp, lat.normal_bc, src, n, tg)
    elif kernel == "induced":
        def fn():
            return V.induced_velocity(lat.force_points, src, gamma, tg)
    else:  # trefftz
        q = lat.force_points
        q_normal = np.tile([0.0, 0.0, 1.0], (q.shape[0], 1))

        def fn():
            return V.trefftz_normalwash(q, q_normal, q[::-1].copy(), gamma[: q.shape[0]],
                                        np.array([1.0, 0.0, 0.0]), 0.01)
    return fn


def _grad_available() -> bool:
    """Return True when the gradient step can run (PyTorch is installed)."""
    import importlib.util

    return importlib.util.find_spec("torch") is not None


def _cython_threads() -> str | None:
    """Return the Cython thread mode: "openmp", "python" or None."""
    from ventorum.aero import vortex as V

    if not V._HAVE_CYTHON:
        return None
    return "openmp" if V._cy.openmp_enabled() else "python"


def _torch_device() -> str | None:
    """Return the torch device string of the tuner run, or None without torch."""
    from ventorum.aero import vortex as V

    if not V._HAVE_TORCH:
        return None
    return V._torch().torch_device()


def _make_profile(prof, settings, meas, hw, quick, tuning_seconds, vt) -> dict[str, Any]:
    """Return the profile dict."""
    return {
        "schema": prof.SCHEMA_VERSION,
        "ventorum_version": vt.__version__,
        "created_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "fingerprint": hw.fingerprint,
        "hardware": hw.public_dict(),
        "quick": bool(quick),
        "tuning_seconds": round(tuning_seconds, 2),
        "settings": settings,
        "measurements": meas,
    }


@contextlib.contextmanager
def _profile_in_process(profile: dict[str, Any]):
    """Make *profile* the active profile of this process, without a file.

    The thread and batch steps of the tuner must run with the kernel
    choices of step 1. This context applies them in memory, also when
    ``save=False``, and restores the previous state after it.
    """
    from ventorum.hardware import profile as prof

    with prof._lock:
        old = (prof._cached, prof._cached_loaded)
        prof._cached, prof._cached_loaded = profile, True
    try:
        yield
    finally:
        with prof._lock:
            prof._cached, prof._cached_loaded = old


def _gpu_info() -> dict[str, Any]:
    from ventorum.hardware.detector import _detect_gpu_capabilities

    info = _detect_gpu_capabilities()
    info["compute_capability"] = list(info["compute_capability"]) if info.get("compute_capability") else None
    return info


# Lattices of the GPU step, per solver family: (panels per semi-span,
# chordwise panels of the vortex lattice).
_GPU_CASES = {
    True: {"vlm": [(10, 4), (40, 4)], "linear": [(10, None), (40, None), (160, None)],
           "nonlinear": [(10, None), (40, None), (160, None)]},
    False: {"vlm": [(10, 4), (40, 4), (100, 4)], "linear": [(10, None), (40, None), (160, None), (400, None)],
            "nonlinear": [(10, None), (40, None), (160, None), (400, None)]},
}
# Batch sizes (cases) of the GPU step, per device. The CPU time of a batch
# grows linearly with its cases; the GPU time does not (a small batch does
# not fill the GPU), so the GPU has a third, large batch. A quick run keeps
# the first two GPU batches (the cost model needs at least two sizes).
_GPU_BATCHES = {"cpu": (1, 33), "gpu": (1, 33, 257)}

# Half meshes of the panel step: (spanwise panels, chordwise panels).
# The last mesh is the factory default. These are not vortex lattices.
_PANEL3D_CASES = [(25, 10), (40, 25), (80, 40)]
_PANEL3D_REPEATS = 3


def _panel3d_workload(n_span: int, n_chord: int, backend: str, precision: str):
    """Return a half mesh and a cold free-air panel solve callable.

    The rectangular wing has semi-span 4 m and chord 1 m. The condition is
    4 deg angle of attack at 30 m/s. Each call constructs a new PanelSolver:
    assembly, LU and evaluation all run, without the factory solver cache,
    and with all BLAS threads, as in the factory.
    """
    import ventorum as vt
    from ventorum.airfoil import airfoil
    from ventorum.panel3d.mesh import mesh_lifting_surface
    from ventorum.panel3d.solver import PanelSolver

    wing = vt.LiftingSurface(name="PanelTuningWing", semi_span=4.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.0, shape="0012"),
        vt.WingSection(y_frac=1.0, chord=1.0, shape="0012"),
    ])
    mesh = mesh_lifting_surface(wing, airfoil("0012").coords, n_chord=n_chord, n_span=n_span, half=True)
    cond = vt.FlightCondition(V_inf=30.0, alpha=float(np.radians(4.0)))

    def run():
        # Time the solve as the panel factory runs it: the dense LU of a panel
        # solve uses all BLAS threads (the one-thread BLAS rule is for many
        # small lattice solves, not for one large panel system).
        solver = PanelSolver(mesh, backend=backend, dtype=precision, S_ref=8.0, b_ref=8.0, c_ref=1.0)
        result = solver.solve(cond)
        if backend == "gpu":
            import torch

            torch.cuda.synchronize()
        return {"cp": result.cp, "factorizations": solver.factorization_count}

    return mesh, run


def _time_lu(fn, repeats: int) -> float:
    """Return the median time of LU factorization callable *fn*."""
    fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


#: Thread counts of the CPU LU step: None is the default count of the
#: process (the factory solve), 4 is a reduced count (a machine that
#: shares its cores with other work).
_CPU_LU_THREADS = (None, 4)


@contextlib.contextmanager
def _lu_threads(threads: int | None):
    """Limit the BLAS (SciPy) and PyTorch CPU threads; None keeps the defaults."""
    if threads is None:
        yield
        return
    from ventorum.utils import parallel as par

    ctl = par._blas_controller()
    limiter = ctl.limit(limits=threads, user_api="blas") if ctl is not None else None
    torch = None
    with contextlib.suppress(ImportError):
        import torch
    old = torch.get_num_threads() if torch is not None else None
    if torch is not None:
        torch.set_num_threads(threads)
    try:
        yield
    finally:
        if torch is not None:
            torch.set_num_threads(old)
        if limiter is not None:
            limiter.restore_original_limits()


def _panel_lu_system(n_span: int, n_chord: int):
    """Return a panel solver and its symmetric free-air system of a half mesh.

    The matrix [-] with shape (N, N) and the three symmetric unit onset
    source sums [m^2/s per unit onset] with shape (N, 3) are those that a
    cold free-air solve factorizes and solves, without the wake strips (the
    strips change only the trailing-edge columns, not the work of the LU).
    """
    from ventorum.panel3d.solver import PanelSolver

    mesh, _ = _panel3d_workload(n_span, n_chord, "numba", "float64")
    solver = PanelSolver(mesh, backend="numba", cpu_lu="scipy", S_ref=8.0, b_ref=8.0, c_ref=1.0)
    mat, rhs = solver._body_system("sym")
    return solver, mat, -np.ascontiguousarray(rhs)


def _cpu_lu_seconds(solver, mat: np.ndarray, rhs: np.ndarray, backend: str,
                    threads: int | None, repeats: int) -> float:
    """Return the median time [s] of one cold LU step of the panel solver.

    One step is what a cold solve does with the system: the Fortran work
    copy of the matrix, its factorization with the CPU LU *backend* and one
    solve of the three unit onset columns. The step uses the solver code
    (``PanelSolver._copy``, ``_factorize`` and ``_lu_solve``).
    """
    previous = solver.cpu_lu
    solver.cpu_lu = backend

    def step():
        factors = solver._factorize(solver._copy(mat))
        return solver._lu_solve(factors, rhs)

    try:
        with _lu_threads(threads):
            return _time_lu(step, repeats)
    finally:
        solver.cpu_lu = previous


def _pick_cpu_lu(scipy_times: dict[str, float], torch_times: dict[str, float],
                 import_seconds: float | None = None) -> str:
    """Return "torch" only if PyTorch beats SciPy by more than _TIE in every timing.

    The keys of both dicts are the thread settings of the largest mesh.
    A tie, or a loss at one thread count, keeps SciPy (the default).
    *import_seconds* [s] is the one-time PyTorch import cost that a machine
    without a GPU driver adds to each PyTorch time (None or 0 adds nothing).
    """
    extra = 0.0 if import_seconds is None else float(import_seconds)
    wins = [(torch_times[key] + extra) * (1.0 + _TIE) < scipy_times[key] for key in scipy_times]
    return "torch" if wins and all(wins) else "scipy"


#: Time limit [s] of the fresh process that measures the PyTorch import.
_TORCH_IMPORT_TIMEOUT = 600.0

#: The program of that process: it prints the time [s] of ``import torch``.
_TORCH_IMPORT_PROGRAM = (
    "import time\n"
    "start = time.perf_counter()\n"
    "import torch\n"
    "print(repr(time.perf_counter() - start))\n"
)


def _torch_import_seconds() -> float | None:
    """Return the time [s] of ``import torch`` in a fresh Python process, or None.

    The process is a new interpreter (``sys.executable``) with the environment
    of the tuner, so the time is the one-time import cost that a new process
    pays on its first PyTorch use. The time does not include the start of
    the interpreter. A failed process, a timeout (:data:`_TORCH_IMPORT_TIMEOUT`)
    or an output without a finite, non-negative number gives None. An
    embedded interpreter that does not know its program (``sys.executable``
    None or empty) gives None too.

    Returns
    -------
    float or None
        The import time [s], or None.
    """
    if not sys.executable:
        return None
    try:
        proc = subprocess.run([sys.executable, "-c", _TORCH_IMPORT_PROGRAM], capture_output=True, text=True,
                              timeout=_TORCH_IMPORT_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    lines = (proc.stdout or "").strip().splitlines()
    try:
        value = float(lines[-1]) if lines else math.nan
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0.0 else None


def _measure_cpu_lu(say, no_gpu: bool = False) -> tuple[str, dict[str, Any]]:
    """Measure the SciPy and PyTorch CPU LU steps of real panel systems.

    Each timing is one cold LU step of a free-air solve
    (:func:`_cpu_lu_seconds`: work copy, factorization and a three-column
    solve of the symmetric system of a half mesh). Both LUs run at each
    panel size, with the default thread count of the process and with 4
    threads (3 repeats, median time). An LU measured on random matrices
    with the factorization only chose PyTorch on a machine where a whole
    panel solve with 4 threads was 3.9 times faster with SciPy. PyTorch
    wins only if it is faster at the largest panel size with both thread
    counts; ties and missing PyTorch fall back to SciPy.

    On a machine without a GPU driver (and in a *no_gpu* run, which does not
    ask the GPU) a 3D panel solve needs PyTorch only for this LU, so the
    PyTorch LU brings the PyTorch import into a process that does not use
    PyTorch for another reason (for example a gradient). The owner decided
    that the tuner then adds the one-time import cost to each PyTorch time:
    the tuner measures it once per run in a fresh process
    (:func:`_torch_import_seconds`) and records it. When that measurement
    fails, the tuner keeps SciPy. With a driver library the automatic device
    decision of a panel solve imports PyTorch anyway, also when PyTorch then
    finds no usable GPU (for example a CPU-only PyTorch build), and the cost
    is not added (:func:`ventorum.gpu._auto_decision_imports_torch`).

    Parameters
    ----------
    say : callable
        Progress output (one line per call).
    no_gpu : bool, optional
        True for a ``--no-gpu`` run (default False).

    Returns
    -------
    tuple
        The chosen backend ("scipy" or "torch") and the measurements dict
        (times in s; ``torch_import_seconds``, ``torch_import_added`` and
        ``torch_import_reason`` give the import cost and its use).
    """
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        say("cpu_lu: PyTorch is not available: scipy default")
        return "scipy", {"choice": "scipy", "reason": "PyTorch is not available"}

    from ventorum import gpu
    from ventorum.utils.parallel import cpu_cores

    if no_gpu:
        add_import, import_reason = True, "--no-gpu run: a panel solve needs PyTorch only for this LU"
    elif gpu.available():
        add_import, import_reason = False, "a usable GPU: the device decision of a panel solve imports PyTorch"
    elif gpu._auto_decision_imports_torch():
        add_import, import_reason = False, ("no usable GPU, but the driver check does not exclude one: the device "
                                            "decision of a panel solve imports PyTorch")
    else:
        add_import, import_reason = True, "no GPU driver: a panel solve needs PyTorch only for this LU"
    import_seconds = _torch_import_seconds() if add_import else None
    if add_import:
        shown = "failed" if import_seconds is None else f"{import_seconds:.3f} s"
        say(f"cpu_lu: PyTorch import in a fresh process: {shown} ({import_reason})")

    settings = [None if t is None else min(t, cpu_cores()) for t in _CPU_LU_THREADS]
    labels = ["default" if t is None else f"{t} threads" for t in settings]
    scipy_times: dict[str, dict[str, float]] = {label: {} for label in labels}
    torch_times: dict[str, dict[str, float]] = {label: {} for label in labels}
    sizes = []
    for n_span, n_chord in _PANEL3D_CASES:
        solver, mat, rhs = _panel_lu_system(n_span, n_chord)
        n = mat.shape[0]
        sizes.append(n)
        for threads, label in zip(settings, labels, strict=True):
            t_s = _cpu_lu_seconds(solver, mat, rhs, "scipy", threads, _PANEL3D_REPEATS)
            t_t = _cpu_lu_seconds(solver, mat, rhs, "torch", threads, _PANEL3D_REPEATS)
            scipy_times[label][str(n)] = t_s
            torch_times[label][str(n)] = t_t
            say(f"cpu_lu {n:5d} panels, {label}: SciPy {t_s:.4f} s, PyTorch {t_t:.4f} s")
        del solver, mat, rhs

    largest = str(sizes[-1])
    if add_import and import_seconds is None:
        # No import measurement: a PyTorch win cannot be shown, keep SciPy.
        winner = "scipy"
    else:
        winner = _pick_cpu_lu({label: scipy_times[label][largest] for label in labels},
                              {label: torch_times[label][largest] for label in labels},
                              import_seconds=import_seconds)
    say(f"cpu_lu winner: {winner}")
    meas = {
        "sizes": sizes,
        "step": "work copy, LU factorization and a three-column solve of a panel system",
        "threads": labels,
        "scipy_seconds": scipy_times,
        "torch_seconds": torch_times,
        "torch_import_seconds": import_seconds,
        "torch_import_added": add_import,
        "torch_import_reason": import_reason,
        "choice": winner,
    }
    return winner, meas


def _measure_panel3d(quick: bool, say, no_gpu: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Measure cold CPU and GPU panel solves and check each GPU winner again.

    Return the profile entries per precision and the raw times [s]. A GPU
    median must beat the CPU median by more than 5 % in both measurements.
    The table keeps the smaller CPU and larger GPU median of the two, so
    interpolation cannot turn a rejected measured GPU row into a winner.
    A quick run keeps the default crossover and does not time panel solves.
    The CPU LU step runs also without a GPU and in a *no_gpu* run: the GPU
    rows and the CPU against GPU table need a usable GPU, the CPU LU does not.
    """
    from ventorum import gpu

    if quick:
        return {}, {"skipped": "quick mode"}
    try:
        import numba  # noqa: F401 - the measured CPU backend is required
    except ImportError:
        return {}, {"skipped": "Numba is not available"}
    # The GPU rows need a GPU and its panel kernels. The CPU LU step below
    # needs neither.
    if no_gpu:
        reason = "GPU rows skipped (--no-gpu)"
    elif not gpu.available():
        reason = "GPU is not available"
    elif not gpu.has_kernels("panel3d"):
        reason = gpu.kernels_reason("panel3d")
    else:
        reason = None
    entry: dict[str, Any] = {"n": [], "cpu": [], "gpu": [], "winner": []}
    rows = []
    precision = None
    elapsed = 0.0
    if reason is None:
        start = time.perf_counter()
        precision = gpu.get_precision()
        for n_span, n_chord in _PANEL3D_CASES:
            mesh, cpu_fn = _panel3d_workload(n_span, n_chord, "numba", precision)
            _, gpu_fn = _panel3d_workload(n_span, n_chord, "gpu", precision)
            n = len(mesh.panels)
            cpu = _time(cpu_fn, _PANEL3D_REPEATS)
            device = _time_warm(gpu_fn, _PANEL3D_REPEATS)
            row = {"panels": n, "cpu_s": cpu, "gpu_s": device}
            if device * (1.0 + gpu.PANEL3D_MIN_GAIN) < cpu:
                # Reverse the order for the independent check. Each timed call
                # still constructs a cold solver; the GPU stays at active clocks.
                check_gpu = _time_warm(gpu_fn, _PANEL3D_REPEATS)
                check_cpu = _time(cpu_fn, _PANEL3D_REPEATS)
                cpu, device = min(cpu, check_cpu), max(device, check_gpu)
                kept = device * (1.0 + gpu.PANEL3D_MIN_GAIN) < cpu
                row["self_check"] = {"cpu_s": check_cpu, "gpu_s": check_gpu, "kept": kept}
            else:
                row["self_check"] = {"skipped": "CPU wins the gain gate"}
            winner = "gpu" if device * (1.0 + gpu.PANEL3D_MIN_GAIN) < cpu else "cpu"
            entry["n"].append(n)
            entry["cpu"].append(cpu)
            entry["gpu"].append(device)
            entry["winner"].append(winner)
            rows.append(row)
            say(f"panel3d {n:5d} panels: CPU {cpu:.4f} s, GPU {device:.4f} s; {winner} after gain gate and self-check")
        entry["crossover_panels"] = crossover_work(
            entry["n"], entry["cpu"], [t * (1.0 + gpu.PANEL3D_MIN_GAIN) for t in entry["gpu"]],
        )
        elapsed = time.perf_counter() - start
        say(f"panel3d crossover {entry['crossover_panels']} panels; tuner step {elapsed:.2f} s")
    else:
        note = reason if no_gpu else f"GPU rows skipped ({reason})"
        say(f"panel3d: {note}")
    cpu_lu_choice, cpu_lu_meas = _measure_cpu_lu(say, no_gpu=no_gpu)
    if reason is not None:
        # No GPU rows: keep the CPU LU entry alone. The profile reader takes
        # it from settings.gpu.panel3d.cpu_lu. The record keeps the shape of
        # the GPU record and names the skipped GPU part.
        return {"cpu_lu": cpu_lu_choice}, {
            "rows": [], "seconds": 0.0, "cpu_lu": cpu_lu_meas, "gpu_skipped": reason,
        }
    entry["cpu_lu"] = cpu_lu_choice
    return {precision: entry, "cpu_lu": cpu_lu_choice}, {"rows": rows, "seconds": elapsed, "cpu_lu": cpu_lu_meas}


def _measure_panel3d_cpu(quick: bool, say) -> tuple[str | None, dict[str, Any]]:
    """Choose the CPU kernel backend of the 3D panel solver between Numba and Tenuon.

    One cold free-air panel solve of each half mesh is timed with both
    backends. Tenuon is chosen only when the capability probe and parity
    check pass and it is faster than Numba by more than the tie window
    ``_TIE`` for every mesh (A3 rule). A quick run and a machine without
    Numba keep the default backend (no entry).

    Returns
    -------
    tuple of (str or None, dict)
        The chosen backend and the measurements dict.
    """
    if quick:
        return None, {"skipped": "quick mode"}
    try:
        import numba  # noqa: F401 - the incumbent CPU backend is Numba
    except ImportError:
        return None, {"skipped": "Numba is not available"}
    if not _tenuon_ok():
        return None, {"skipped": _tenuon_gate().get("reason") or "Tenuon is not available"}
    sizes = []
    numba_times: list[float] = []
    tenuon_times: list[float] = []
    start = time.perf_counter()
    for n_span, n_chord in _PANEL3D_CASES:
        mesh, numba_fn = _panel3d_workload(n_span, n_chord, "numba", "float64")
        _, tenuon_fn = _panel3d_workload(n_span, n_chord, "tenuon", "float64")
        n = len(mesh.panels)
        t_numba = _time(numba_fn, _PANEL3D_REPEATS)
        t_tenuon = _time(tenuon_fn, _PANEL3D_REPEATS)
        sizes.append(n)
        numba_times.append(t_numba)
        tenuon_times.append(t_tenuon)
        say(f"panel3d CPU {n:5d} panels: Numba {t_numba:.4f} s, Tenuon {t_tenuon:.4f} s")
    won = all(t_t * (1.0 + _TIE) < t_n for t_n, t_t in zip(numba_times, tenuon_times, strict=True))
    choice = "tenuon" if won else "numba"
    elapsed = time.perf_counter() - start
    say(f"panel3d CPU winner: {choice}; step {elapsed:.2f} s")
    return choice, {
        "choice": choice, "n": sizes, "numba_s": numba_times, "tenuon_s": tenuon_times, "seconds": elapsed,
    }


def crossover_work(works: list[float], cpu_times: list[float], gpu_times: list[float]) -> float | None:
    """Return the smallest work where the GPU median beats the CPU median, or None.

    Parameters
    ----------
    works : list of float
        Work of each measured lattice (horseshoe evaluations, dimensionless
        count), in any order.
    cpu_times, gpu_times : list of float
        Median times [s] on the CPU and on the GPU at each work.

    Returns
    -------
    float or None
        The crossover work: log-linear interpolation of the log time ratio
        between the bracketing sizes. The smallest work when the GPU wins at
        every size; None when the CPU wins at every size.
    """
    import math

    if not (len(works) == len(cpu_times) == len(gpu_times)) or not works:
        raise ValueError("works, cpu_times and gpu_times must be non-empty lists of the same length.")
    prev: tuple[float, float, float] | None = None
    for w, c, g in sorted(zip(works, cpu_times, gpu_times), key=lambda p: p[0]):
        if g < c:
            if prev is None:
                return float(w)
            w0, c0, g0 = prev
            r0 = math.log(c0 / g0)
            r1 = math.log(c / g)
            f = r0 / (r0 - r1)
            return math.exp(math.log(w0) + f * (math.log(w) - math.log(w0)))
        prev = (w, c, g)
    return None


def crossover_cases(cpu_1: float, cpu_33: float, gpu_1: float, gpu_33: float) -> float | None:
    """Return the smallest case count where the GPU batch beats the CPU batch, or None.

    Linear interpolation of the time difference between 1 and 33 cases [s].
    1.0 when the GPU already wins at 1 case; None when the CPU still wins
    at 33 cases.
    """
    d1 = cpu_1 - gpu_1
    d33 = cpu_33 - gpu_33
    if d1 >= 0.0:
        return 1.0
    if d33 <= 0.0:
        return None
    return 1.0 + 32.0 * (-d1) / (d33 - d1)


def crossover_from_rows(rows: list[dict[str, Any]]) -> tuple[dict[str, float], dict[str, int], dict[str, Any]]:
    """Return the GPU crossover thresholds per solver family from the GPU step rows.

    For each family, ``min_work`` is the crossover work at 1 case (free-air
    work: cases times panels squared) and ``min_cases`` is the crossover
    case count at the smallest measured lattice. A family without a measured
    crossover keeps the built-in default (no entry). The third value holds
    the details for the measurements record.
    """
    min_work: dict[str, float] = {}
    min_cases: dict[str, int] = {}
    details: dict[str, Any] = {}
    by_family: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_family.setdefault(row["family"], []).append(row)
    for family, fam_rows in by_family.items():
        fam_rows = sorted(fam_rows, key=lambda r: r["panels"])
        ordered = [(r["panels"] * r["panels"], r["seconds"]["cpu_1"], r["seconds"]["gpu_1"]) for r in fam_rows]
        w = crossover_work([p[0] for p in ordered], [p[1] for p in ordered], [p[2] for p in ordered])
        first = fam_rows[0]["seconds"]
        k = crossover_cases(first["cpu_1"], first["cpu_33"], first["gpu_1"], first["gpu_33"])
        details[family] = {"panels": [r["panels"] for r in fam_rows],
                           "crossover_work": w, "crossover_cases": k}
        if w is not None:
            min_work[family] = float(w)
        if k is not None:
            # The first case count where the GPU strictly wins: above the
            # interpolated crossover (a tie at an integer is not a win).
            min_cases[family] = 1 if k <= 1.0 else int(math.floor(k)) + 1
    return min_work, min_cases, details


def _tuning_airfoil():
    """Return the tabulated airfoil of the nonlinear GPU step (a smooth lift curve with its maximum at 16 deg)."""
    import ventorum as vt

    a = np.radians(np.arange(-12.0, 22.0, 1.0))
    a_max = np.radians(16.0)
    cl = 2.0 * np.pi * (a - a ** 3 / (3.0 * a_max ** 2))
    cd = 0.008 + 0.01 * (a / np.radians(10.0)) ** 2
    return vt.TabulatedAirfoil(alpha=a, Cl_data=cl, Cd_data=cd, Cm_data=np.full_like(a, -0.05))


# Workloads of the kernel-backend step: (solver family, panels per
# semi-span, chordwise panels of the vortex lattice) and the cases of a sweep.
_KERNEL_BACKEND_CASES = [("vlm", 40, 4), ("linear", 160, None)]
_KERNEL_BACKEND_SWEEP = 33


@_own_kernel_settings()
def _measure_kernel_backend(quick: bool, say) -> tuple[dict[str, str] | None, dict[str, Any]]:
    """Choose the kernel backend of the GPU pipelines for each precision; return the choices and the measurements.

    Where NVIDIA Warp and the PyTorch kernels can both run, the step times
    sweeps of the lattice pipelines on a few lattices with each backend
    (after a warm-up, the median of the repeats) and chooses the smaller
    sum of the times for float32 and for float64; Warp wins a tie
    (``_TIE``). The optional Tenuon kernel set is a candidate only at
    float64, when its capability probe passes and the machine parity check
    passes. The step runs the GPU parity check on every tuner run and does
    not reuse a saved record; the new ok or failed record goes to the
    profile (``settings.gpu.tenuon``) when the tuner saves it, and the tuner
    then removes the GPU entry of ``tenuon_parity.json``. Tenuon must beat
    the incumbent backend (Warp when it can run, else PyTorch) by more than
    the tie margin (``_TIE``); on a tie the incumbent stays. A float32
    choice is never Tenuon. Elsewhere (no Warp and no usable Tenuon) both
    choices are ``"torch"`` without a measurement. Without a GPU the choice
    is None.
    """
    import ventorum as vt
    from ventorum import gpu

    if not gpu.available():
        return None, {"reason": gpu.unavailable_reason()}
    warp_ok = gpu.warp_available()
    base_candidates = ["warp", "torch"] if warp_ok else ["torch"]
    candidates = list(base_candidates)
    tenuon_record = None
    tenuon_note = None
    ok_t, reason_t = gpu.tenuon_available()
    if not ok_t:
        tenuon_note = f"Tenuon is not available: {reason_t}"
    else:
        from ventorum.gpu import tenuon_parity
        from ventorum.gpu.tenuon_support import tenuon_capabilities, tenuon_metadata

        record = None
        report = None
        try:
            report = gpu.check_tenuon_parity(record=False)
            record = tenuon_parity.parity_record(report)
        except Exception as exc:  # noqa: BLE001 - a failed check only skips Tenuon
            tenuon_note = f"Tenuon parity check failed ({type(exc).__name__})."
            record = None
        if isinstance(record, dict):
            # The record is newer than the one of an earlier check in this process.
            tenuon_parity.remember_tenuon_parity(record)
            meta = tenuon_metadata()
            ok_record = (
                record.get("capabilities") == tenuon_capabilities()
                and record.get("gpu") == meta.get("gpu")
                and record.get("parity") == "ok"
            )
            tenuon_record = record
            if ok_record:
                candidates.append("tenuon")
            else:
                detail = "; ".join(str(e) for e in record.get("errors", [])[:2])
                if not detail and report is not None:
                    detail = "; ".join(str(e) for e in report.get("errors", [])[:2])
                tenuon_note = "Tenuon parity check failed" + (f": {detail}" if detail else ".")
        elif tenuon_note is None:
            tenuon_note = "Tenuon is not chosen."
    if not warp_ok and "tenuon" not in candidates:
        reason = gpu._check_warp()[1] or "NVIDIA Warp cannot run"
        say(f"gpu    kernels: torch (NVIDIA Warp cannot run, not measured: {reason})")
        choice = {"float32": "torch", "float64": "torch"}
        out: dict[str, Any] = {"choice": choice, "reason": f"NVIDIA Warp cannot run: {reason}; not measured"}
        if tenuon_note is not None:
            out["tenuon_reason"] = tenuon_note
        return choice, out
    candidates_by_precision = {"float32": list(base_candidates), "float64": list(candidates)}
    solvers = {"vlm": vt.VortexLatticeSolver, "linear": vt.LinearLLTSolver}
    reps = 3 if quick else 5
    warm = 0.3 if quick else 0.5
    old_dev, old_kernels, old_prec = gpu.get_device(), gpu.get_kernel_backend(), gpu._precision
    seconds: dict[str, dict[str, dict[str, float]]] = {"float32": {}, "float64": {}}
    from ventorum.hardware import profile as prof

    base_profile = prof.active_profile()
    temp_profile = copy.deepcopy(base_profile) if isinstance(base_profile, dict) else {
        "schema": prof.SCHEMA_VERSION, "fingerprint": None, "settings": {}, "measurements": {}}
    if tenuon_record is not None:
        settings_node = temp_profile.setdefault("settings", {})
        if isinstance(settings_node, dict):
            gpu_node = settings_node.setdefault("gpu", {})
            if isinstance(gpu_node, dict):
                gpu_node["tenuon"] = tenuon_record
    try:
        with _profile_in_process(temp_profile):
            gpu.set_device("gpu")
            for precision in ("float32", "float64"):
                gpu.set_precision(precision)
                for name in candidates_by_precision[precision]:
                    try:
                        gpu.set_kernel_backend(name)
                    except ValueError as exc:
                        if name == "tenuon":
                            tenuon_note = str(exc)
                            continue
                        raise
                    seconds[precision][name] = {}
                    try:
                        for family, n, nc in _KERNEL_BACKEND_CASES:
                            wing = vt.LiftingSurface(name="TuningWing", semi_span=5.0, sections=[
                                vt.WingSection(y_frac=0.0, chord=1.6), vt.WingSection(y_frac=1.0, chord=0.9)])
                            ac = vt.Aircraft(name="TuningWing", surfaces=[wing])
                            st = vt.SolverSettings(solver_type=family, n_panels=n, n_chord=nc)
                            solver = solvers[family]()
                            cond = vt.FlightCondition(V_inf=30.0)
                            alphas = np.radians(np.linspace(-4.0, 10.0, _KERNEL_BACKEND_SWEEP))

                            def fn(solver=solver, ac=ac, cond=cond, st=st, alphas=alphas):
                                return solver.solve_sweep(ac, cond, st, alphas)

                            seconds[precision][name][f"{family}_{n}"] = _time_warm(fn, reps, warm)
                    except (RuntimeError, ValueError) as exc:
                        if name != "tenuon":
                            raise
                        del seconds[precision][name]
                        tenuon_note = f"Tenuon timing failed ({type(exc).__name__})."
                        continue
    finally:
        # _own_kernel_settings gives back a value that the setter refuses now (a Warp build that cannot run).
        with contextlib.suppress(ValueError):
            gpu.set_kernel_backend(old_kernels)
        gpu.set_precision(old_prec)
        gpu.set_device(old_dev)
    choices: dict[str, str] = {}
    for precision in ("float32", "float64"):
        total = {name: sum(t.values()) for name, t in seconds[precision].items()}
        if "warp" in total:
            base = "warp" if total["warp"] <= total["torch"] * (1.0 + _TIE) else "torch"
        else:
            base = "torch"
        choice = base
        if (precision == "float64" and "tenuon" in total
                and total["tenuon"] * (1.0 + _TIE) < total[base]):
            choice = "tenuon"
        choices[precision] = choice
        say(f"gpu    kernels {precision}: {choice} ("
            + ", ".join(f"{k} {1e3 * t:.1f} ms" for k, t in total.items()) + ")")
    out = {"choice": choices, "seconds": seconds}
    if tenuon_note is not None:
        out["tenuon_reason"] = tenuon_note
    if tenuon_record is not None:
        out["tenuon_record"] = tenuon_record
    return choices, out


def _measure_gpu(quick: bool, say) -> tuple[dict[str, Any], dict[str, Any]]:
    """Measure the cost model of the GPU pipelines; return the GPU settings and the measurements.

    For each solver family (``"vlm"``, ``"linear"``, ``"nonlinear"``) and a
    few lattices, the time of sweeps of a few batch sizes on the CPU and on
    the GPU (the precision of ``"auto"``; the GPU times after a warm-up, at
    the clocks of a GPU in use). The model (key ``"model"``, see
    :func:`ventorum.gpu.cost_model`) lets the ``"auto"`` device compare the
    estimated times (:func:`ventorum.gpu.use_gpu`).
    """
    import ventorum as vt
    from ventorum import gpu

    if not gpu.available():
        return {"available": False, "reason": gpu.unavailable_reason()}, {}
    # A quick run keeps two batch sizes (the cost model needs at least two),
    # a shorter warm-up and fewer repeats.
    batches = {"cpu": _GPU_BATCHES["cpu"], "gpu": _GPU_BATCHES["gpu"][:2] if quick else _GPU_BATCHES["gpu"]}
    warm = 0.3 if quick else 0.5
    gpu_reps = 3 if quick else 5
    old_dev, old_prec = gpu.get_device(), gpu._precision
    precision = gpu.get_precision()
    solvers = {"vlm": vt.VortexLatticeSolver, "linear": vt.LinearLLTSolver, "nonlinear": vt.NonlinearLLTSolver}
    rows = []
    model: dict[str, dict[str, Any]] = {}
    try:
        for family, lattices in _GPU_CASES[bool(quick)].items():
            sec = {"airfoil": _tuning_airfoil()} if family == "nonlinear" else {}
            entry: dict[str, Any] = {"n": []}
            entry.update({dev: {"k": list(ks), "t": []} for dev, ks in batches.items()})
            for n, nc in lattices:
                wing = vt.LiftingSurface(name="TuningWing", semi_span=5.0, sections=[
                    vt.WingSection(y_frac=0.0, chord=1.6, **sec), vt.WingSection(y_frac=1.0, chord=0.9, **sec)])
                ac = vt.Aircraft(name="TuningWing", surfaces=[wing])
                st = vt.SolverSettings(solver_type=family, n_panels=n, n_chord=nc)
                solver = solvers[family]()
                cond = vt.FlightCondition(V_inf=30.0)
                n_p = int(solver.build(ac, st, cond).n_panels)
                entry["n"].append(n_p)
                seconds = {}
                for dev, ks in batches.items():
                    gpu.set_device(dev)
                    times = []
                    for K in ks:
                        alphas = np.radians(np.linspace(-4.0, 10.0, K))

                        def fn(solver=solver, ac=ac, cond=cond, st=st, alphas=alphas):
                            return solver.solve_sweep(ac, cond, st, alphas)

                        # A GPU after an idle time runs at low clocks: the
                        # model holds the times of a GPU in use.
                        times.append(_time_warm(fn, gpu_reps, warm) if dev == "gpu" else _time(fn, 3))
                        seconds[f"{dev}_{K}"] = times[-1]
                    entry[dev]["t"].append(times)
                rows.append({"family": family, "panels": n_p, "seconds": seconds})
                say(f"gpu    {family:9s} {n_p:5d} panels: " + ", ".join(
                    f"{key.replace('_', ' ')} cases {1e3 * t:.1f} ms" for key, t in seconds.items()))
            model[family] = {precision: entry}
    finally:
        gpu.set_device(old_dev)
        gpu.set_precision(old_prec)
    return {"available": True, "precision": precision, "model": model}, {"lattices": rows}


# VJP backends of the gradient step that are not measured per size class and
# device: numpy and the PyTorch reference copy are 10 to 100 times slower than
# the compiled kernels on the CPU at medium and large sizes.
_GRAD_SKIP = {"cpu": {"medium": ("numpy", "torch"), "large": ("numpy", "torch")}, "gpu": {}}


def _grad_fn(ac, st, device: str):
    """Return fn(backend) that runs one forward and backward pass of the gradient partials.

    The pass is the one of :func:`ventorum.gradients` for the outputs CL,
    CD and Cm with respect to alpha and the nodes: the differentiable
    reference copy with its O(n^2) parts (system rows, load points,
    Trefftz points) in the VJP backend *backend* (``"torch"`` is the
    PyTorch reference copy).
    """
    import torch

    import ventorum as vt
    from ventorum.sensitivity import adjoint

    wrt, outs = ("alpha", "nodes"), ("CL", "CD", "Cm")
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    prep = adjoint._prepare_case(ac, cond, st, "body", wrt, outs, "reference")
    model, base = adjoint.build_reference(prep["aircraft"], cond, prep["settings"], prep["lattice"], "body",
                                          device, prep["precision"], prep["symmetric"])
    g = torch.as_tensor(prep["g_unknown"], dtype=model.b["dtype"], device=model.b["device"])
    t = adjoint.make_input_tensors(model, base, wrt, device, prep["precision"])
    leaves = [v for v in t.values() if isinstance(v, torch.Tensor) and v.requires_grad]

    def fn(backend: str):
        model.b["vjp_backend"] = None if backend == "torch" else backend
        out, A, rhs = model.forward(t, g)
        loss = sum(out[o] for o in outs) + (A @ g - rhs).sum()
        grads = torch.autograd.grad(loss, leaves, allow_unused=True)
        if device == "cuda":
            torch.cuda.synchronize()
        return grads

    return fn


# Preference order of the VJP backends whose times are within the tie margin
# (_TIE) of the fastest one. On the GPU the incumbent (Warp, or PyTorch where
# Warp cannot run) stays on a tie, so Tenuon must win by more than _TIE. The
# PyTorch reference copy ("torch") comes last.
_VJP_ORDER = {"cpu": ("numba", "cython", "tenuon", "numpy", "torch"),
              "gpu": ("warp", "torch_kernels", "tenuon", "torch")}


def _pick_vjp(times: dict[str, float], order: tuple[str, ...]) -> str:
    """Return the fastest VJP backend of *times* [s]; within the tie margin the first name of *order* wins."""
    best = min(times.values())
    close = [b for b, t in times.items() if t <= best * (1.0 + _TIE)]
    return next((b for b in order if b in close), min(close, key=times.get))


def _time_gpu_vjp(ac, st, names: list[str], cores: int, reps: int) -> tuple[dict[str, float], list[str]]:
    """Return the median times [s] of the GPU VJP backends *names* in the GPU precision setting.

    A candidate that runs out of GPU memory is not timed (the float64
    partials need about twice the memory of the float32 ones). The second
    return value names these candidates.
    """
    from ventorum.gpu import memory
    from ventorum.gpu.pipeline import is_out_of_memory
    from ventorum.utils import parallel as par

    times: dict[str, float] = {}
    short: list[str] = []
    fn = _grad_fn(ac, st, "cuda")
    for backend in names:
        try:
            with par.forced_single_threads(cores), par.solve_threads(None):
                times[backend] = _time_warm(lambda b=backend, f=fn: f(b), reps)
        except (RuntimeError, MemoryError) as exc:
            if not is_out_of_memory(exc):
                raise
            short.append(backend)
        if short and short[-1] == backend:
            memory.release()
    return times, short


def _measure_grad_vjp(cls: str, ac, st, cores: int, say, quick: bool = False,
                      no_gpu: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Time the VJP backends of the gradient partials for one case size; return the choices and the times.

    The CPU choice (key ``"cpu"``) is one backend name: the CPU kernels
    evaluate every pair in float64. The GPU choice (key ``"gpu"``) has one
    name per precision (``"float32"`` and ``"float64"``): the step builds the
    partials and times the candidates in each precision. Tenuon is a GPU
    candidate only at float64, because the Tenuon VJP wrappers run the Warp
    or PyTorch kernels for float32 partials. The choice is the fastest
    backend (a compiled backend wins a tie with the reference copy, see
    :data:`_VJP_ORDER`). A precision without a timed candidate has no choice.
    A quick run measures the CPU device only.
    """
    from ventorum import gpu
    from ventorum.sensitivity import kernels as K
    from ventorum.utils import parallel as par

    choices: dict[str, Any] = {}
    times: dict[str, Any] = {}
    devices = ["cpu"]
    if not quick and not no_gpu and gpu.available() and any(K.available(b, "cuda") for b in K.GPU_BACKENDS):
        devices.append("gpu")
    reps = _repeats(cls, quick)
    for dev in devices:
        torch_dev = "cuda" if dev == "gpu" else "cpu"
        names = list(K.GPU_BACKENDS if dev == "gpu" else K.CPU_BACKENDS) + ["torch"]
        names = [b for b in names if K.available(b, torch_dev) and b not in _GRAD_SKIP[dev].get(cls, ())]
        if dev == "cpu":
            if "tenuon" in names and not _tenuon_ok():
                names = [b for b in names if b != "tenuon"]
            fn = _grad_fn(ac, st, torch_dev)
            times[dev] = {}
            for backend in names:
                with par.forced_single_threads(cores), par.solve_threads(None):
                    times[dev][backend] = _time(lambda b=backend, f=fn: f(b), reps)
            choices[dev] = _pick_vjp(times[dev], _VJP_ORDER[dev])
            say(f"{cls:6s} gradient VJP cpu: {choices[dev]} (" + ", ".join(
                f"{b} {1e3 * t:.1f} ms" for b, t in times[dev].items()) + ")")
            continue
        choices[dev], times[dev] = {}, {}
        old_precision = gpu._precision
        try:
            for precision in ("float32", "float64"):
                gpu.set_precision(precision)
                candidates = [b for b in names if b != "tenuon" or precision == "float64"]
                timed, short = _time_gpu_vjp(ac, st, candidates, cores, reps)
                times[dev][precision] = timed
                if timed:
                    choices[dev][precision] = _pick_vjp(timed, _VJP_ORDER[dev])
                text = ", ".join(f"{b} {1e3 * t:.1f} ms" for b, t in timed.items())
                if short:
                    text += ("; " if text else "") + "too little GPU memory for " + ", ".join(short)
                say(f"{cls:6s} gradient VJP gpu {precision}: {choices[dev].get(precision, 'default')} ({text})")
        finally:
            gpu.set_precision(old_precision)
    return choices, times


# Cases of one batch in the batch-threads step: the sweep size of the fixed
# workloads, so the measurement uses the same path as the sweeps.
_BATCH_THREADS_CASES = 33
# Solver families measured in the batch-threads step.
_BATCH_THREADS_FAMILIES = ("vlm", "linear", "nonlinear")
# A thread count is written only when it beats all cores by more than
# this fraction (median times).
_BATCH_THREADS_MIN_GAIN = 0.05
_SINGLE_THREADS_MIN_GAIN = 0.05
# Allow this slowdown on the separate fixed workloads.
_SELF_CHECK_MAX_SLOWDOWN = 0.02
# Minimum accumulated time [s] per side, as in Python timeit.autorange.
_MIN_CHECK_SECONDS = 0.2
# Repeats of one timing of the thread steps and of the self-check.
_BATCH_THREADS_REPEATS = 3
_SINGLE_THREADS_REPEATS = 5
# Minimum interleaved pairs of the paired checks of batch thread counts.
_MIN_BATCH_PAIRS = 6
# Scale factor from the median absolute deviation to the standard deviation
# for normal noise (Rousseeuw and Croux, J. Am. Stat. Assoc. 88(424), 1993).
_MAD_TO_SIGMA = 1.4826
# Multiple of sigma / sqrt(pairs) that a paired gain or loss must exceed.
# For normal noise this is about 1.6 standard errors of the median.
_NOISE_K = 2.0
# Dense float64 arrays of order n per worker of a memory-checked trial.
_DENSE_ARRAYS_PER_WORKER = 12
# Candidate chunk caps [MiB] of the ground-effect step.
_CHUNK_CANDIDATES_MIB = (64.0, 256.0, 1024.0)
_DEFAULT_CHUNK_MIB = 256.0


def _memory_limit(n: int, workers: int, label: str, data: dict, say) -> int:
    """Return the number of workers that fit in the free host memory.

    Parameters
    ----------
    n : int
        Order of the dense system of one worker [-].
    workers : int
        Requested number of workers [-].
    label : str
        Name of the step in the progress lines.
    data : dict
        Measurement record. The function adds the memory estimate [bytes].
    say : callable
        Progress printer.

    Returns
    -------
    int
        Number of workers [-]. Zero skips the step. When the free memory is
        unknown, all requested workers are tried; a MemoryError then stops
        the larger trials.
    """
    from ventorum.aero.vortex import _CHUNK_BUDGET
    from ventorum.hardware.detector import _available_memory_bytes

    # The measured peak of a vortex-lattice sweep with the Numba kernels
    # was 9.2 to 9.6 dense float64 arrays of order n per worker (n = 960,
    # 6 to 24 angles, 1 and 3 workers). Allow 12 arrays. Add the float64
    # temporaries of one kernel chunk (_CHUNK_BUDGET elements), which set
    # the peak of small systems. Reserve a quarter of the free memory for
    # other allocations and changes in load.
    per_worker = _DENSE_ARRAYS_PER_WORKER * 8 * n * n + 8 * _CHUNK_BUDGET
    free = _available_memory_bytes()
    limit = workers if free is None else min(workers, (free * 3 // 4) // per_worker)
    data.update(bytes_per_worker=per_worker, available_bytes=free, worker_limit=limit)
    if free is None:
        data["memory_reason"] = "free memory unknown: try all worker counts"
        if workers > 1:
            say(f"{label}: {data['memory_reason']}")
    elif limit < workers:
        reason = f"{free} bytes of available memory, estimate {per_worker} bytes per worker"
        data["memory_reason"] = reason
        if not limit:
            data["skipped"] = reason
        action = f"limit to {limit} workers" if limit else "skip"
        say(f"{label}: {reason}, {action}")
    return limit


def _measure_plans(cls, ac, st, n_panels, cores, settings, meas, say):
    """Measure independent solves and shared-lattice sweeps in cases per second."""
    import ventorum as vt
    from ventorum.utils import parallel as par

    count = {"small": 4 * cores, "medium": 2 * cores, "large": max(2, cores)}[cls]
    alphas = np.linspace(-4.0, 10.0, count)
    n = n_panels or 2 * st.n_panels * st.n_chord

    def solve(case):
        aircraft, options, alpha = case
        return vt.analyze(aircraft, alpha_deg=alpha, settings=options)

    def batch(workers):
        return par.run_cases(solve, cases, n_panels, n_jobs=workers)

    def sweep(workers):
        return vt.analyze_sweep(ac, alphas, settings=st, n_jobs=workers)

    # With one worker only the sweep can use solve_sweep. Warm each path
    # before its measurement so compilation does not decide the winner.
    for key, run in (("batch", batch), ("sweep", sweep)):
        data = meas[key][cls] = {"panels": n}
        limit = _memory_limit(n, cores, f"{cls} {key}", data, say)
        if not limit:
            continue
        rates = {}
        try:
            if key == "batch":
                # Each solve can fill the reference values of its aircraft.
                cases = [(*_wing(*_CASES[cls]), angle) for angle in alphas]
            for workers in _thread_candidates(limit):
                rates[workers] = count / _time(lambda run=run, workers=workers: run(workers), 1)
        except MemoryError:
            # Free memory can decrease after the check. Keep completed trials.
            data["memory_reason"] = "MemoryError: skip the remaining worker counts"
            say(f"{cls} {key}: {data['memory_reason']}")
            if not rates:
                data["skipped"] = data["memory_reason"]
                continue
        best = max(rates, key=rates.get)
        settings[key][cls] = {"workers": best, "threads": cores // best}
        data["cases_per_second"] = {str(k): v for k, v in rates.items()}
        say(f"{cls:6s} {key}: {best} cases in parallel x {cores // best} threads, {rates[best]:.0f} cases/s")


def _same_panel2d_values(a, b) -> bool:
    """Check each result field, including the bits of the wake distributions."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_panel2d_values(a[key], b[key]) for key in a)
    x, y = np.asarray(a), np.asarray(b)
    return x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()


def _measure_panel2d(quick: bool, cores: int, say) -> tuple[dict[str, int], dict[str, Any]]:
    """Measure independent viscous sequences at two angles of attack [deg].

    Run the same cases with each split. Compare all fields with one
    sequence at a time before timing a split. A change in any bit,
    including the work counters, excludes that split.
    """
    if quick or cores < 2:
        return {}, {"skipped": "quick mode" if quick else "one CPU core"}

    from ventorum.airfoil import airfoil
    from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch

    panels = 120
    data = {}
    limit = _memory_limit(3 * panels, cores, "panel2d", data, say)
    if not limit:
        return {}, data
    angles = (0.0, 2.0)
    shapes = [airfoil(name).repanel(n_panels=panels).coords for name in ("0012", "2412")]
    sequences = [[ViscousCase(shapes[i % 2], a, re) for a in angles]
                 for i, re in enumerate(np.linspace(1e6, 2e6, cores))]
    cases = [case for seq in sequences for case in seq]
    reference = [row for seq in sequences for row in solve_viscous_batch(seq, device="cpu")]
    if not all(r.converged for r in reference):
        return {}, {"skipped": "a serial angle did not converge"}

    def run():
        return solve_viscous_batch(cases, device="cpu")

    seconds, rejected = {}, []
    data.update(panels=panels, sequences=len(sequences), angles_deg=list(angles),
                seconds=seconds, rejected=rejected)
    timings = {}
    for workers in _thread_candidates(limit):
        for threads in _thread_candidates(cores // workers):
            key = f"{workers}x{threads}"
            split = {"workers": workers, "threads": threads}
            with _profile_in_process({"settings": {"panel2d_batch": split}}):
                trial = run()
                if len(trial) != len(reference) or any(
                        not _same_panel2d_values(vars(a), vars(b)) for a, b in zip(reference, trial)):
                    rejected.append(key)
                    continue
                seconds[key] = timings[workers, threads] = _time(run, _BATCH_THREADS_REPEATS)
    if not timings:
        return {}, {**data, "skipped": "no split matched the serial results"}
    limit = min(timings.values()) * (1.0 + _TIE)
    w, t = min(pair for pair, elapsed in timings.items() if elapsed <= limit)
    say(f"panel2d {w} sequences in parallel x {t} threads, {timings[w, t]:.3f} s for {len(cases)} angles")
    return {"workers": w, "threads": t}, data


def _batch_threads_keep(timings: dict[int, float], cores: int) -> int | None:
    """Return the thread count to write, or None for all cores (no entry).

    The fastest count wins (fewer threads win a tie, see :func:`_pick`), but
    only when its median time beats all cores by more than
    ``_BATCH_THREADS_MIN_GAIN``. If no measured setting can meet this, the
    tuner writes no entry and the sweeps use all cores, the default.
    """
    best = _pick(timings)
    if best == cores:
        return None
    if timings[best] * (1.0 + _BATCH_THREADS_MIN_GAIN) < timings[cores]:
        return best
    return None


def _single_threads_keep(timings: dict[int, float], cores: int) -> int | None:
    """Return the thread count to write, or None for all cores (no entry).

    The fastest count wins (fewer threads win a tie, see :func:`_pick`), but
    only when its median time beats all cores by more than
    ``_SINGLE_THREADS_MIN_GAIN``. If no measured setting can meet this, the
    tuner writes no entry and single solves use all cores, the default.
    """
    best = _pick(timings)
    if best == cores:
        return None
    if timings[best] * (1.0 + _SINGLE_THREADS_MIN_GAIN) < timings[cores]:
        return best
    return None


def _paired_times(run, candidate, baseline, repeats: int) -> dict[str, Any]:
    """Interleave trials and return medians and paired differences [s].

    Use multiple interleaved trials (Ali Abedi and Tim Brecht, ICPE 2017,
    doi:10.1145/3030207.3030229). Reverse the order on alternate pairs.
    Estimate the spread with the median absolute deviation (NIST/SEMATECH
    e-Handbook of Statistical Methods, section 1.3.5.6). The noise
    allowance is ``_NOISE_K * 1.4826 * MAD / sqrt(pairs)``: 1.4826 scales
    the MAD to the standard deviation of normal noise (Rousseeuw and Croux,
    1993), and the square root gives the uncertainty of the median gain.
    All times are in seconds.
    """
    contexts = (candidate, baseline)
    for context in contexts:
        with context():
            run()
    samples = ([], [])
    totals = [0.0, 0.0]
    pairs = 0
    while pairs < repeats or min(totals) < _MIN_CHECK_SECONDS:
        for order in ((0, 1), (1, 0)):
            for i in order:
                with contexts[i]():
                    start = time.perf_counter()
                    run()
                    elapsed = time.perf_counter() - start
                samples[i].append(elapsed)
                totals[i] += elapsed
        pairs += 2
    gains = np.subtract(samples[1], samples[0])
    gain = float(np.median(gains))
    noise = float(np.median(np.abs(gains - gain)))
    return {"pairs": pairs, "with_s": float(np.median(samples[0])), "without_s": float(np.median(samples[1])),
            "gain_s": gain, "noise_s": noise, "allowance_s": _NOISE_K * _MAD_TO_SIGMA * noise / math.sqrt(pairs)}


def _check_threads(run, threads: int, cores: int, repeats: int, min_gain: float) -> dict[str, Any]:
    """Confirm the proposed count against the CPU budget on the same workload."""
    from ventorum.utils.parallel import forced_single_threads

    check = _paired_times(run, lambda: forced_single_threads(threads), lambda: forced_single_threads(cores), repeats)
    check["kept"] = (check["with_s"] * (1.0 + min_gain) < check["without_s"]
                     and check["gain_s"] > min_gain * check["with_s"] + check["allowance_s"])
    return check


def _thread_choice(run, timings, candidate, cores, repeats, min_gain, label, say):
    """Record the initial winner and the paired check before saving a count."""
    data = {"seconds": {str(k): v for k, v in timings.items()}, "candidate": candidate}
    if candidate is None:
        reason = f"no setting beats the CPU budget by more than {100 * min_gain:g} %"
    else:
        check = data["check"] = _check_threads(run, candidate, cores, repeats, min_gain)
        reason = (f"{check['pairs']} pairs, gain {check['gain_s']:.6g} s, "
                  f"noise allowance {check['allowance_s']:.6g} s")
        if not check["kept"]:
            reason += ", gain too small after the noise allowance"
            candidate = None
    data.update(choice=candidate, reason=reason)
    choice = f"{candidate} threads" if candidate is not None else "no entry"
    say(f"{label}: {choice} ({reason})")
    return candidate, data


def _self_check_drop(times: dict[str, tuple[float, float]], kind: str = "batch") -> str | None:
    """Return why the entries must be dropped, or None to keep them.

    *times* maps each workload name to ``(with_s, without_s)``: the median
    time [s] of the workload with the new entries and without them. A
    workload that is slower by more than ``_SELF_CHECK_MAX_SLOWDOWN``
    can reject the entry that it used.
    """
    noun = "batch entries" if kind == "batch" else "single entries"
    for name, (with_s, without_s) in times.items():
        if with_s > without_s * (1.0 + _SELF_CHECK_MAX_SLOWDOWN):
            slower = 100.0 * (with_s - without_s) / without_s
            return (f"{name} is {slower:.1f} % slower with the tuned {kind} threads "
                    f"({with_s:.3f} s against {without_s:.3f} s): drop the {noun} for this workload")
    return None


def _batch_threads_solver(family: str):
    """Return a solver of the batch-threads family *family*."""
    from ventorum.solvers.horseshoe import VortexLatticeSolver
    from ventorum.solvers.linear import LinearLLTSolver
    from ventorum.solvers.nonlinear import NonlinearLLTSolver

    return {"vlm": VortexLatticeSolver, "linear": LinearLLTSolver,
            "nonlinear": NonlinearLLTSolver}[family]()


def _measure_batch_threads(family: str, cls: str, ac, st, cores: int, say) -> tuple[int | None, dict[str, Any]]:
    """Time a 33-case batch of solver family *family* at each thread count.

    The batch runs alone on the CPU with the kernel choices of step 1, on
    the same path that the sweeps use (:meth:`solve_batch` with the CPU
    path). Return the thread count to write and the measurements. The count is
    None when no setting beats all cores by more than 5 % (see
    :func:`_batch_threads_keep`), when the paired check rejects the count,
    or when the free memory or a MemoryError skips the batch. The caller
    then writes no entry and the sweeps use all cores.
    """
    import ventorum as vt
    from ventorum.utils import parallel as par

    data = {"cases": _BATCH_THREADS_CASES}
    label = f"{cls:6s} batch threads {family:9s}"
    n = 2 * st.n_panels * (st.n_chord if family == "vlm" else 1)
    if not _memory_limit(n, 1, label, data, say):
        return None, data
    solver = _batch_threads_solver(family)
    if family == "vlm":
        fam_st = vt.SolverSettings(solver_type="vlm", n_panels=st.n_panels, n_chord=st.n_chord)
    else:
        fam_st = vt.SolverSettings(solver_type=family, n_panels=st.n_panels)
    conds = [vt.FlightCondition(V_inf=30.0, alpha=float(a))
             for a in np.radians(np.linspace(-4.0, 10.0, _BATCH_THREADS_CASES))]
    lat = None

    def run():
        return solver.solve_batch(lat, conds, fam_st, ac.S_ref, ac.b_ref, ac.c_ref, _cpu_only=True)

    try:
        lat = solver.build(ac, fam_st, vt.FlightCondition(V_inf=30.0))
        run()  # warm-up (the first batch call builds the batch path)
        timings = {}
        for t in _thread_candidates(cores):
            with par.forced_single_threads(t):
                timings[t] = _time(run, _BATCH_THREADS_REPEATS)
        best, trial = _thread_choice(run, timings, _batch_threads_keep(timings, cores), cores,
                                     max(_BATCH_THREADS_REPEATS, _MIN_BATCH_PAIRS), _BATCH_THREADS_MIN_GAIN,
                                     label, say)
    except MemoryError:
        data["skipped"] = "MemoryError during the batch"
        say(f"{label}: skip ({data['skipped']})")
        return None, data
    return best, {**data, **trial}


def _ground_chunk_workload():
    """Return (sweep, heights, alphas) of the chunk timing workload.

    A serial ground-effect sweep of 220 linear cases on 100 strips: about
    70 MB of dense matrices, so the smallest candidate cap (64 MiB) solves
    it in two chunks and the larger caps in one.
    """
    import ventorum as vt
    from ventorum.ground_effect.sweep import GroundEffectSweep

    wing = vt.LiftingSurface(name="TuningWing", semi_span=5.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.6), vt.WingSection(y_frac=1.0, chord=0.9)])
    st = vt.SolverSettings(solver_type="linear", n_panels=100)
    sweep = GroundEffectSweep(wing, settings=st, backend="serial")
    return sweep, np.linspace(1.0, 5.0, 4), np.linspace(-4.0, 10.0, 55)


def _measure_chunks(quick: bool, say, grad_choice: dict[str, Any]) -> tuple[dict[str, float], dict[str, Any]]:
    """Return the tuned chunk caps per path [MiB] and the measurements.

    The ground-effect cap times a serial sweep at each candidate cap (the
    default wins a tie: larger caps only remove per-chunk overhead, and the
    default is the safe memory bound). The gradient budget times one small
    forward and backward pass at budgets around the default (same tie rule).
    A quick run keeps the defaults without timing them.
    """
    from ventorum.sensitivity import reference as ref

    meas: dict[str, Any] = {}
    if quick:
        say("chunks   quick mode keeps the default caps (the full mode measures them)")
        return {"ground_cpu": _DEFAULT_CHUNK_MIB,
                "gradient": float(ref._DEFAULT_CHUNK_VALUES * 8.0 / 1024 / 1024)}, \
            {"ground_cpu": {"choice": _DEFAULT_CHUNK_MIB, "reason": "quick mode: default, not measured"},
             "gradient": {"choice": "default", "reason": "quick mode: default, not measured"}}

    # Ground-effect CPU batch. One timing is noisy (tens of percent), so each
    # cap runs once warm and three times timed; the default wins a tie.
    sweep, heights, alphas = _ground_chunk_workload()
    ground_times: dict[str, float] = {}
    for cap in _CHUNK_CANDIDATES_MIB:
        with _profile_in_process({"settings": {"chunk_mib": {"ground_cpu": cap}}}):
            ground_times[str(cap)] = _time(lambda: sweep.run_sweep(heights, alphas, (0.0,), V_inf=30.0), 3)
    best_cap = min(ground_times, key=ground_times.get)
    close = [c for c in _CHUNK_CANDIDATES_MIB if ground_times[str(c)] <= ground_times[best_cap] * (1.0 + _TIE)]
    ground_choice = _DEFAULT_CHUNK_MIB if _DEFAULT_CHUNK_MIB in close else float(best_cap)
    say(f"chunks   ground CPU batch: {ground_choice:g} MiB (" + ", ".join(
        f"{c:g} MiB {ground_times[str(c)]:.2f} s" for c in _CHUNK_CANDIDATES_MIB) + ")")
    meas["ground_cpu"] = {"caps_mib": list(_CHUNK_CANDIDATES_MIB),
                          "seconds": ground_times, "choice_mib": ground_choice}

    # Adjoint gradient chunks.
    base_values = float(ref._DEFAULT_CHUNK_VALUES)
    grad_times: dict[str, float] = {}
    if not _grad_available():
        meas["gradient"] = {"choice_mib": base_values * 8.0 / 1024 / 1024,
                            "reason": "PyTorch is not installed: default, not measured"}
        return {"ground_cpu": float(ground_choice),
                "gradient": float(base_values * 8.0 / 1024 / 1024)}, meas
    ac, st = _wing(*_CASES["small"])
    fn = _grad_fn(ac, st, "cpu")
    backend = (grad_choice.get("small", {}).get("cpu") if isinstance(grad_choice, dict) else None)
    if backend not in ("numba", "cython", "tenuon", "warp", "numpy", "torch"):
        backend = "numba"
    old_env = os.environ.get("VENTORUM_GRAD_CHUNK")
    try:
        for factor in (0.25, 1.0, 4.0):
            os.environ["VENTORUM_GRAD_CHUNK"] = repr(base_values * factor)
            grad_times[str(factor)] = _time(lambda: fn(backend), 2)
    finally:
        if old_env is None:
            os.environ.pop("VENTORUM_GRAD_CHUNK", None)
        else:
            os.environ["VENTORUM_GRAD_CHUNK"] = old_env
    best_factor = min(grad_times, key=grad_times.get)
    close_f = [f for f in ("0.25", "1.0", "4.0") if grad_times[f] <= grad_times[best_factor] * (1.0 + _TIE)]
    grad_choice_mib = base_values * 8.0 / 1024 / 1024 if "1.0" in close_f else base_values * float(best_factor) * 8.0 / 1024 / 1024
    say(f"chunks   gradient: {grad_choice_mib:.1f} MiB (" + ", ".join(
        f"x{f} {1e3 * grad_times[f]:.0f} ms" for f in ("0.25", "1.0", "4.0")) + ")")
    meas["gradient"] = {"factors": ["0.25", "1.0", "4.0"], "seconds": grad_times, "choice_mib": grad_choice_mib}
    return {"ground_cpu": float(ground_choice), "gradient": float(grad_choice_mib)}, meas


def _self_check_workloads():
    """Return the fixed sweep workloads of the batch-threads self-check.

    The same sweeps as the fixed workloads ``sweep_vlm_n40_c4_33`` and
    ``sweep_linear_n80_33`` of ``validation/perf_history.py``: a rectangular
    wing (semi-span 5 m, chord 1.25 m), 33 angles from -4 to 12 deg.
    """
    import ventorum as vt
    from ventorum.hardware.profile import size_class

    wing = vt.LiftingSurface(
        name="SelfCheckWing",
        semi_span=5.0,
        sections=[
            vt.WingSection(y_frac=0.0, chord=1.25, airfoil=vt.LinearAirfoil()),
            vt.WingSection(y_frac=1.0, chord=1.25, airfoil=vt.LinearAirfoil()),
        ],
    )
    alphas = np.linspace(-4.0, 12.0, 33)
    out = {}
    for name, solver, panels, n_chord in (("sweep_vlm_n40_c4_33", "vlm", 40, 4),
                                          ("sweep_linear_n80_33", "linear", 80, None)):
        st = vt.SolverSettings(solver_type=solver, n_panels=panels, n_chord=n_chord)

        def run(wing=wing, alphas=alphas, st=st):
            return vt.analyze_sweep(wing, alphas, settings=st)

        out[name] = solver, size_class(2 * panels * (n_chord or 1)), run
    return out


def _self_check_single_workloads():
    """Return the fixed single workloads of the single-threads self-check.

    The same single workloads as ``single_vlm_n20_c4`` and ``single_vlm_n80_c4``
    of ``validation/perf_history.py``: a rectangular wing (semi-span 5 m, chord
    1.25 m) at 4 deg angle of attack.
    """
    import ventorum as vt
    from ventorum.hardware.profile import size_class

    wing = vt.LiftingSurface(
        name="SelfCheckWing",
        semi_span=5.0,
        sections=[
            vt.WingSection(y_frac=0.0, chord=1.25, airfoil=vt.LinearAirfoil()),
            vt.WingSection(y_frac=1.0, chord=1.25, airfoil=vt.LinearAirfoil()),
        ],
    )
    out = {}
    for name, panels, n_chord in (("single_vlm_n20_c4", 20, 4),
                                  ("single_vlm_n80_c4", 80, 4)):
        st = vt.SolverSettings(solver_type="vlm", n_panels=panels, n_chord=n_chord)

        def run(wing=wing, st=st):
            return vt.analyze(wing, alpha_deg=4.0, settings=st)

        out[name] = None, size_class(2 * panels * n_chord), run
    return out


def _self_check_threads(settings, hw, quick, say, prof, vt, kind) -> dict[str, Any]:
    """Check the entries used by the fixed workloads. Keep unrelated entries."""
    single = kind == "single"
    key = "single" if single else "batch_threads"
    entries = settings.get(key)
    if quick or not entries:
        return {"skipped": "quick mode" if quick else f"no {kind} entries measured"}
    workloads = _self_check_single_workloads() if single else _self_check_workloads()
    repeats = _SINGLE_THREADS_REPEATS if single else max(_BATCH_THREADS_REPEATS, _MIN_BATCH_PAIRS)
    before = len(entries) if single else sum(map(len, entries.values()))
    full = _make_profile(prof, settings, {}, hw, quick, 0.0, vt)
    baseline = {**full, "settings": {k: v for k, v in settings.items() if k != key}}
    rows = {}
    after = before
    for name, (family, cls, run) in workloads.items():
        group = entries if single else entries.get(family, {})
        if cls not in group:
            continue
        row = rows[name] = _paired_times(run, lambda: _profile_in_process(full),
                                         lambda: _profile_in_process(baseline), repeats)
        reason = _self_check_drop({name: (row["with_s"], row["without_s"])}, kind)
        # Require a loss in both the two medians and the paired differences.
        loss = -row["gain_s"] - row["allowance_s"]
        row["kept"] = reason is None or loss <= _SELF_CHECK_MAX_SLOWDOWN * row["without_s"]
        if not row["kept"]:
            del group[cls]
            if not single and not group:
                del entries[family]
            after -= 1
            row["reason"] = reason
            say(f"self-check {kind} threads: {reason}")
    say(f"self-check {kind} threads: kept {after} of {before} entries")
    return {"workloads": rows, "before": before, "after": after, "kept": before == after}


def _self_check_single_threads(settings, hw, quick, say, prof, vt) -> dict[str, Any]:
    """Check the tuned single solves against the CPU budget."""
    return _self_check_threads(settings, hw, quick, say, prof, vt, "single")


def _self_check_batch_threads(settings, hw, quick, say, prof, vt) -> dict[str, Any]:
    """Check the tuned batch sweeps against the CPU budget."""
    return _self_check_threads(settings, hw, quick, say, prof, vt, "batch")


@contextlib.contextmanager
def _load_limits(max_threads: int | None, no_gpu: bool):
    """Apply the tuning limits to the process and restore them even on failure."""
    from ventorum import gpu
    from ventorum.utils import parallel as par

    with contextlib.ExitStack() as stack:
        # By assignment: set_device("gpu") refuses a GPU that cannot run, and the profile would be lost.
        stack.callback(setattr, gpu, "_device", gpu._device)
        gpu.set_device("cpu")
        if no_gpu:
            # The PyTorch vortex backend has its own device selector.
            key = "VENTORUM_TORCH_DEVICE"
            if key in os.environ:
                stack.callback(os.environ.__setitem__, key, os.environ[key])
            else:
                stack.callback(os.environ.pop, key, None)
            os.environ[key] = "cpu"
        if max_threads is not None:
            import scipy.linalg  # noqa: F401 - load its BLAS before setting the limit
            from threadpoolctl import threadpool_limits

            cores = min(par.cpu_cores(), max_threads)
            stack.enter_context(par._tuner_threads(cores))
            if _grad_available():
                import torch

                previous = torch.get_num_threads()
                if previous > cores:
                    stack.callback(torch.set_num_threads, previous)
                    torch.set_num_threads(cores)
            stack.enter_context(threadpool_limits(limits=cores, user_api="blas"))
        yield


def tune_machine(quick: bool = False, save: bool = True, verbose: bool = True, *,
                 max_threads: int | None = None, no_gpu: bool = False) -> dict[str, Any]:
    """Measure this machine and return (and by default save) its profile.

    Parameters
    ----------
    quick : bool
        Skip the large cases and trim the repeats, the GPU batches and the
        gradient devices. The full mode measures everything.
    save : bool
        Write the profile to the user configuration folder (see
        :func:`ventorum.hardware.profile.profile_path`).
    verbose : bool
        Print and flush each progress line.
    max_threads : int or None
        Limit tuning to this many CPU threads. None uses the process budget.
    no_gpu : bool
        Run only CPU workloads. Keep GPU detection for the fingerprint.

    Returns
    -------
    dict
        The profile (schema, version, fingerprint, hardware, settings and
        the raw measurements). When the system refuses the profile file, a
        warning gives the reason and the dict also has the key ``"saved"``
        with the value False.

    Raises
    ------
    InputError
        If VENTORUM_DISABLE_AUTOTUNE prevents the use of candidate settings
        or the thread limit is not a positive integer.

    Notes
    -----
    The run sets the device (:func:`ventorum.gpu.set_device`), the
    precision and the active machine profile (candidate kernel and thread
    settings) for the whole process while it measures, and restores them
    at the end. A manual Tenuon selection of the CPU or GPU kernels does not
    apply during the run: the tuner uses the automatic choice, so it runs
    also while the selection is refused (Tenuon cannot run, or its last
    parity check failed). The selection is back after the run.
    A solve in another thread of the same process during the
    run uses these settings: it can run on another device and with other
    kernels and threads. Do not start a tuning run while other solves run
    in the process (for example :func:`ventorum.run_parallel_instances`).
    The agent tool ``ventorum_tune_machine`` refuses a tuning run while
    other tool calls run, and refuses other tool calls during the run.
    The command ``ventorum-tune`` runs in its own process.
    """
    import warnings

    import ventorum as vt
    from ventorum.core.errors import InputError
    from ventorum.hardware import profile as prof
    from ventorum.hardware.detector import scan_hardware
    from ventorum.utils import parallel as par

    if prof.autotune_disabled():
        raise InputError("Unset VENTORUM_DISABLE_AUTOTUNE before tuning. "
                         "The tuner must apply each candidate profile to measure it.")
    if max_threads is not None and (isinstance(max_threads, bool) or not isinstance(max_threads, int) or max_threads < 1):
        raise InputError("--max-threads must be a positive integer.")

    def say(message):
        if verbose:
            print(message, flush=True)

    reset_tenuon_gate()
    t_start = time.perf_counter()
    hw = scan_hardware(detect_gpu=True)
    classes = ["small", "medium"] if quick else ["small", "medium", "large"]
    meas: dict[str, Any] = {"single": {}, "batch": {}, "sweep": {}, "kernels": {}, "grad_vjp": {},
                             "batch_threads": {}, "crossover": {}, "chunks": {}}
    settings: dict[str, Any] = {"single": {}, "batch": {}, "sweep": {}, "kernels": {}, "grad_vjp": {},
                                "batch_threads": {}}

    with _own_kernel_settings(), _load_limits(max_threads, no_gpu), par.forced_single_threads(None):
        cores = par.cpu_cores()
        meas["limits"] = {"threads": cores, "no_gpu": no_gpu}
        say(f"Tuning with up to {cores} CPU threads" + (" (CPU only)" if no_gpu else ""))
        profile = _tune_steps(quick, say, hw, cores, classes, meas, settings, t_start, prof, par, vt, warnings, no_gpu)
    if save:
        path = prof.save_profile(profile)
        if path is None:
            # Without the new profile, the older parity records of the files still apply.
            profile["saved"] = False
            say("The profile is not saved.")
        else:
            _forget_replaced_parity_entries(profile)
            say(f"Profile saved: {path} ({profile['tuning_seconds']} s)")
    return profile


def _forget_replaced_parity_entries(profile: dict[str, Any]) -> None:
    """Remove the entries of ``tenuon_parity.json`` that this tuner run measured again.

    The saved profile holds the new CPU record (``measurements["tenuon"]`` of
    a run with Tenuon available) and the new GPU record
    (``measurements["gpu_tenuon_parity"]``). An older entry of the same
    backend in the parity file would apply again when the profile is ignored
    (``VENTORUM_DISABLE_AUTOTUNE``) or deleted, so it is removed. An entry of
    a backend that the run did not measure stays.
    """
    meas = profile.get("measurements") if isinstance(profile.get("measurements"), dict) else {}
    backends = []
    gate = meas.get("tenuon")
    if isinstance(gate, dict) and gate.get("available"):
        backends.append("cpu")
    if isinstance(meas.get("gpu_tenuon_parity"), dict):
        backends.append("gpu")
    if backends:
        from ventorum.utils import tenuon_parity_store as store

        store.remove_entries(backends)
    if "cpu" in backends:
        from ventorum.utils import tenuon_parity

        tenuon_parity.note_saved_in_profile()


def _tune_steps(quick, say, hw, cores, classes, meas, settings, t_start, prof, par, vt, warnings, no_gpu) -> dict[str, Any]:
    """Run the steps of :func:`tune_machine` and return the profile."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # 1. Kernel backend per class and kernel.
        for cls in classes:
            ac, st = _wing(*_CASES[cls])
            n_pan = par.estimate_panels(ac, st)
            choices, times = _measure_kernels(cls, ac, st, cores, quick=quick)
            settings["kernels"][cls] = choices
            meas["kernels"][cls] = times
            say(f"{cls:6s} ({n_pan} panels) kernels: " +
                ", ".join(f"{k} {v}" for k, v in choices.items()))

        # Steps 2 and 3 use the kernel choices of step 1. They are applied in
        # memory, also with save=False, and no partial profile file is written.
        step1 = _make_profile(prof, {"kernels": dict(settings["kernels"])}, {}, hw, quick, 0.0, vt)
        with _profile_in_process(step1):
            for cls in classes:
                ac, st = _wing(*_CASES[cls])
                n_pan = par.estimate_panels(ac, st)

                # 2. One case alone: kernel threads.
                def run_single(ac=ac, st=st):
                    return vt.analyze(ac, alpha_deg=4.0, settings=st)

                single = {}
                reps = _repeats(cls, quick) if quick else max(_SINGLE_THREADS_REPEATS, _repeats(cls, False))
                for t in _thread_candidates(cores):
                    cand_prof = _make_profile(prof, {
                        "kernels": dict(settings["kernels"]),
                        "single": {cls: {"threads": t}},
                    }, {}, hw, quick, 0.0, vt)
                    with _profile_in_process(cand_prof):
                        single[t] = _time(run_single, reps)
                best_t, trial = _thread_choice(run_single, single, _single_threads_keep(single, cores), cores,
                                               reps, _SINGLE_THREADS_MIN_GAIN, f"{cls} ({n_pan} panels) one case", say)
                if best_t is not None:
                    settings["single"][cls] = {"threads": best_t}
                meas["single"][cls] = {"panels": n_pan, **trial}

                # 3. Independent cases and sweeps have different worker costs.
                _measure_plans(cls, ac, st, n_pan, cores, settings, meas, say)

                # 3b. Kernel threads of a batch that runs alone on one lattice.
                for family in _BATCH_THREADS_FAMILIES:
                    best_bt, trial = _measure_batch_threads(family, cls, ac, st, cores, say)
                    meas["batch_threads"].setdefault(family, {})[cls] = {"panels": n_pan, **trial}
                    if best_bt is not None:
                        settings["batch_threads"].setdefault(family, {})[cls] = best_bt

            # 3c. The CPU viscous airfoil solver has its own worker split.
            panel2d, meas["panel2d_batch"] = _measure_panel2d(quick, cores, say)
            if panel2d:
                settings["panel2d_batch"] = panel2d

            # 3d. The CPU kernel backend of the 3D panel solver (Numba or Tenuon).
            panel3d_cpu, meas["panel3d_cpu"] = _measure_panel3d_cpu(quick, say)
            if panel3d_cpu is not None:
                settings["panel3d_cpu"] = {"backend": panel3d_cpu}

            # 4. GPU pipelines: the cost model of the CPU and GPU paths. The
            # CPU times use the settings of steps 1 to 3.
            # 4a. Kernel backend of the GPU. The later GPU steps run with it
            # (the gpu.kernels entry of the in-process profile).
            skipped = {"skipped": "--no-gpu"}
            kernels_choice, meas["gpu_kernels"] = (None, skipped) if no_gpu else _measure_kernel_backend(quick, say)
            kernels_record = meas["gpu_kernels"].get("tenuon_record") if not no_gpu else None
            if kernels_record is not None:
                meas["gpu_tenuon_parity"] = kernels_record
            step3_settings = {k: dict(settings[k]) for k in ("kernels", "single", "batch", "sweep")}
            if kernels_choice is not None:
                step3_settings["gpu"] = {"kernels": dict(kernels_choice)}
                if kernels_record is not None:
                    step3_settings["gpu"]["tenuon"] = kernels_record
            step3 = _make_profile(prof, step3_settings, {}, hw, quick, 0.0, vt)
            with _profile_in_process(step3):
                gpu_settings, gpu_meas = ({}, skipped) if no_gpu else _measure_gpu(quick, say)
                if kernels_choice is not None and gpu_settings.get("available"):
                    gpu_settings["kernels"] = dict(kernels_choice)
                if kernels_record is not None:
                    gpu_settings["tenuon"] = kernels_record
                panel_settings, panel_meas = _measure_panel3d(quick, say, no_gpu=no_gpu)
                if panel_settings:
                    gpu_settings["panel3d"] = panel_settings
                meas["panel3d"] = panel_meas

                # 6. GPU thresholds from the measured crossover: the smallest
                # work where the GPU median beats the CPU median per family,
                # at 1 case (min_work) and at 33 cases (min_cases). No extra
                # timing: the values come from the rows of step 4.
                min_work, min_cases, cross_meas = crossover_from_rows(gpu_meas.get("lattices", []))
                gpu_settings["min_work"] = min_work
                gpu_settings["min_cases"] = min_cases
                meas["crossover"] = cross_meas
                for family in sorted({r["family"] for r in gpu_meas.get("lattices", [])}):
                    work = f"{min_work[family]:.3g}" if family in min_work else "default (CPU wins in range)"
                    cases = str(min_cases[family]) if family in min_cases else "default (CPU wins in range)"
                    say(f"crossover {family:9s} min_work {work}, min_cases {cases}")

                # 5. Backend of the vector-Jacobian products of the adjoint gradients.
                if _grad_available():
                    for cls in classes:
                        ac, st = _wing(*_CASES[cls])
                        choice, times = _measure_grad_vjp(cls, ac, st, cores, say, quick, no_gpu)
                        settings["grad_vjp"][cls] = choice
                        meas["grad_vjp"][cls] = times

                # 7. Chunk caps per path (the full mode measures them; a
                # quick run keeps the defaults).
                chunk_mib, chunk_meas = _measure_chunks(quick, say, settings["grad_vjp"])
                meas["chunks"] = chunk_meas
    # 8. Self-check of a full run: the fixed workloads with the new single and batch
    # entries must keep their speed against all cores.
    meas["single_threads_self_check"] = _self_check_single_threads(settings, hw, quick, say, prof, vt)
    meas["batch_threads_self_check"] = _self_check_batch_threads(settings, hw, quick, say, prof, vt)
    meas["thread_entries"] = {}
    for key in ("single", "batch_threads"):
        if key == "single":
            rows = list(meas[key].values())
            kept = len(settings[key])
        else:
            rows = [row for family in meas[key].values() for row in family.values()]
            kept = sum(map(len, settings[key].values()))
        proposed = sum(row.get("candidate") is not None for row in rows)
        confirmed = sum(row.get("choice") is not None for row in rows)
        meas["thread_entries"][key] = {"proposed": proposed, "confirmed": confirmed, "kept": kept}
        say(f"{key}: {proposed} proposed, {confirmed} confirmed by pairs, {kept} kept")
    settings["gpu"] = {**_gpu_info(), **gpu_settings}
    meas["gpu"] = gpu_meas
    settings["chunk_mib"] = chunk_mib
    settings["cython_threads"] = _cython_threads()
    settings["torch_device"] = _torch_device()
    if _tenuon_gate_cache is not None:
        settings["tenuon"], meas["tenuon"] = _tenuon_profile_keys(_tenuon_gate_cache)
    return _make_profile(prof, settings, meas, hw, quick, time.perf_counter() - t_start, vt)
