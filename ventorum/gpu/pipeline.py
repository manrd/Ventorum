# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Dispatch of the lattice solves to the GPU pipelines.

:func:`solve_batch` is called by
:meth:`ventorum.solvers.lattice_base.LatticeSolver.solve_batch` and
``solve_lattice`` before the CPU path. It returns None when the GPU is not
selected for the solve or when the GPU pipelines do not support it; the
caller then uses the CPU path. The setup of each case (ground plane,
validity checks, notes) and the result objects are the CPU code, so a GPU
solve gives the same result objects as a CPU solve.
"""

from __future__ import annotations

import math
import sys
import time
import warnings

import numpy as np

from ventorum import gpu

# A Newton solve of a continuation pass gives the same root as the pass
# before it when the section lift coefficient of no strip changes more than
# this value (2 |dG| / (V c)). Two converged solves of one root differ by
# about the solver tolerance (in section lift, default 1e-6); two roots past
# the maximum lift differ by much more.
CONTINUATION_SAME_ROOT = 1.0e-3


def work_estimate(lattice, n_cases: int, in_ground: bool, body_work: float = 0.0) -> float:
    """Return the horseshoe evaluations of the system of a batch (the measure of the ``"auto"`` device).

    The system of one case has one evaluation per pair of control point and
    panel (twice in ground effect, with the images). A symmetric case
    evaluates half of the control points, but the loads add about as much
    work again, so the full count is used. *body_work* adds the body pair
    evaluations of a ground-effect batch (see :func:`body_work_estimate`).

    Parameters
    ----------
    lattice : VortexLattice
        The lattice of the solve.
    n_cases : int
        Number of cases of the batch.
    in_ground : bool
        True if a case of the batch is in ground effect.
    body_work : float, optional
        Body pair evaluations to add (default 0, no bodies).

    Returns
    -------
    float
        Work estimate (dimensionless count).
    """
    n_p = int(lattice.n_panels)
    return float(n_cases) * n_p * n_p * (2.0 if in_ground else 1.0) + float(body_work)


def body_work_estimate(lattice, conditions, solver_name: str, ref_point=None, grounds=None) -> int:
    """Return the body pair evaluations of a batch in ground effect.

    The targets and the station count follow the work estimate of the agent
    tools (see :func:`ventorum.agent.tools._lattice_work`): the control and
    force points of the exposed strips, the strip stations and the trailing
    legs (VLM). Each target set costs its target count times its station
    count at the real field, and again at the image field (a reflection keeps
    the distances). The image loads differentiate the image field at the
    stations ahead of the separation station against all image stations.

    Only the in-ground conditions count, so the free-air body decisions keep
    their scale. The plane of the nearest case sets the station count of the
    batch: it has the most stations (see
    :meth:`ventorum.gpu.bodies.BodyFlow._host_plane`). The body momentum
    samples are counted too.

    Parameters
    ----------
    lattice : VortexLattice
        The solver lattice with its body model (``geom_cache["body_model"]``).
    conditions : sequence of FlightCondition
        The cases of the batch.
    solver_name : str
        Canonical solver name (``"vlm"``, ``"linear"`` or ``"nonlinear"``).
    ref_point : array-like or None, optional
        Moment reference point [m] of the ground plane.
    grounds : sequence of GroundPlane or None, optional
        Explicit ground plane of each case, as in
        :func:`solve_batch`: a plane replaces ``condition.h`` and None uses
        the plane of ``condition.h``. None (default) uses ``condition.h``
        for every case.

    Returns
    -------
    int
        Number of body pair evaluations (dimensionless count), 0 without
        bodies or without a case in ground effect.
    """
    model = getattr(lattice, "geom_cache", {}).get("body_model")
    if model is None or not model.bodies or solver_name not in ("vlm", "linear", "nonlinear"):
        return 0
    from ventorum.aero.system import ground_plane_from_condition

    explicit = [None] * len(conditions) if grounds is None else list(grounds)
    planes = []
    for condition, plane in zip(conditions, explicit):
        if plane is None:
            plane = ground_plane_from_condition(lattice, condition, ref_point)
        if plane is not None:
            planes.append(plane)
    from ventorum.bodies.geometry import _body_gap

    # The solve refuses a case with a body that touches the ground, so it adds no work.
    planes = [plane for plane in planes if all(_body_gap(body, plane) > 0 for body in model.bodies)]
    if not planes:
        return 0
    from ventorum.aero.loads import leg_segments
    from ventorum.bodies.lattice import _quadrature

    # The nearest case has the most stations and the smallest clearance.
    ground = min(planes, key=lambda g: min(float(np.min(g.normal @ body.centers().T - g.offset))
                                          for body in model.bodies))
    strips = lattice.panel_strip
    mask = model.tail[strips]
    half_chord = 0.5 * lattice.chord[:, None] * lattice.chord_dir
    control = lattice.cp if solver_name == "vlm" else lattice.cp + half_chord[strips]
    targets = [control[mask], lattice.force_points[mask], lattice.qc_mid[model.tail],
               (lattice.qc_mid + half_chord)[model.tail]]
    if solver_name == "vlm":
        start, end = leg_segments(lattice)
        legs = 0.5 * (start + end)
        targets.append(legs[np.tile(mask, len(legs) // len(mask))])
    work = 0
    for body in model.bodies:
        origin, axes = body._frame()
        centres = np.zeros_like(body.x) if body.centerline_z is None else body.centerline_z
        wash = 0
        for points in targets:
            stations, _, _ = _quadrature(body, (points - origin) @ axes, centres, ground)
            wash += len(points) * len(stations)
        stations, _, _ = _quadrature(body, None, centres, ground)
        work += 2 * wash + len(stations) * len(stations) + 3 * (len(body.x) - 1)
    return len(planes) * int(work)


#: Reason of the CPU path when the condition estimate is asked for with the automatic device.
REASON_REPORT_CONDITION = ("auto: settings.report_condition asks for the condition estimate, which only the "
                           "CPU solve gives")


def _dispatch_reason(base: str) -> str:
    """Return the GPU dispatch reason *base*, with the Warp reason appended when Warp cannot run."""
    if gpu.warp_available():
        return base
    reason = gpu._check_warp()[1]
    if reason and reason not in base:
        return f"{base}; {reason}"
    return base


def _case_unknown_map(lattice, condition, ground, use_symmetry):
    """Return the unknown map of a case, with the symmetry decision of the CPU coupling.

    The body model keeps its image plane out of the surface assembly (see
    :mod:`ventorum.bodies.coupling`), so the map of a body case uses the
    lifting surfaces alone. An asymmetric body turns the symmetry off.
    """
    from ventorum.solvers.core import _unknown_map

    model = lattice.geom_cache.get("body_model")
    if model is None:
        return _unknown_map(lattice, condition, ground, use_symmetry)
    from ventorum.bodies.coupling import surface_lattice

    return _unknown_map(surface_lattice(lattice), condition, ground, bool(use_symmetry) and model.symmetric)


def _case_groups(lattice, conditions: list, setups: list, use_sym: bool) -> list:
    """Return the groups of cases that one GPU batch can hold, as ``(unknown map, case indices)``.

    The cases of a group have the same unknown map, ground presence and
    symmetry. Cases with different Mach numbers or different free-stream
    directions at a Mach number above zero form separate groups. The map
    depends only on the symmetry of a case, so it is made once per kind of
    case and not for each case.
    """
    from ventorum.aero.system import is_symmetric_condition

    maps: dict = {}
    groups: dict[tuple, tuple] = {}
    for k, (condition, setup) in enumerate(zip(conditions, setups)):
        ground = setup[0]
        symmetric = is_symmetric_condition(condition, ground)
        mach = getattr(condition, "mach", None)
        has_mach = mach is not None and mach > 0.0
        mach_key = (float(mach), float(condition.alpha), float(condition.beta)) if has_mach else None
        key = (symmetric, ground is not None, mach_key)
        group = groups.get(key)
        if group is None:
            if symmetric not in maps:
                maps[symmetric] = _case_unknown_map(lattice, condition, ground, use_sym)
            group = groups[key] = (maps[symmetric], [])
        group[1].append(k)
    return list(groups.values())


def report_condition_on_cpu(solver_name: str, settings) -> bool:
    """Return True if the automatic device must keep the solve on the CPU for the condition estimate.

    The condition estimate of ``SolverSettings.report_condition`` comes
    from the LU factorisation of the direct CPU solves of the vortex
    lattice and of the linear lifting line. The GPU pipelines do not give
    it. Thus the automatic device keeps these solves on the CPU when the
    settings ask for the estimate. The device ``"gpu"`` still uses the GPU
    (the value is then None, with a note).

    Parameters
    ----------
    solver_name : str
        Canonical solver name (``"vlm"``, ``"linear"`` or ``"nonlinear"``).
    settings : SolverSettings or None
        Solver settings.

    Returns
    -------
    bool
        True for the vortex lattice and the linear lifting line with
        ``report_condition`` True.
    """
    return bool(getattr(settings, "report_condition", False)) and solver_name in ("vlm", "linear")


def solve_batch(solver, lattice, conditions: list, settings, S_ref: float, b_ref: float, c_ref: float,
                ref_point, main_surface: int, continuation: bool, t0: float, gamma0=None, grounds=None,
                return_reason: bool = False):
    """Solve the cases on the GPU, or return None (the caller then solves them on the CPU).

    The arguments are those of
    :meth:`ventorum.solvers.lattice_base.LatticeSolver.solve_batch`;
    *gamma0* is the start circulation of every panel of a single nonlinear
    solve (see ``solve_lattice``), and *grounds* the explicit ground plane
    of each case (None: from ``condition.h``).

    Parameters
    ----------
    return_reason : bool, optional
        If False (default), return only the results (or None). If True,
        return the tuple ``(results, reason)``.

    Returns
    -------
    results : list of SolverResult or None
        One result per condition, in order, or None when the cases go to
        the CPU path. This is the only return value when *return_reason* is
        False.
    reason : str
        One plain sentence that gives the reason of the GPU decision or of
        the fallback to the CPU path, for example
        ``"called inside a CPU worker thread"``. Returned only when
        *return_reason* is True.

    Notes
    -----
    GPU memory: after a GPU solve, :func:`ventorum.gpu.memory.trim` applies
    the byte limit of the GPU data of the cached lattices. Each group of
    cases (one unknown map, ground presence and symmetry,
    :func:`_case_groups`) has its own device check with the free memory of
    that time. A memory problem is an out-of-memory error of the GPU
    (:func:`is_out_of_memory`) or a short device memory at the device check
    of a group (:class:`ventorum.gpu.memory.DeviceMemoryShort`). After the
    first problem, the GPU data of all cached lattices and of *lattice* are
    released (:func:`ventorum.gpu.memory.release`) and the group runs once
    more. A short device memory that a release cannot help
    (:func:`ventorum.gpu.memory.release_can_help`) gets no release and no
    second try, so the other lattices keep their GPU data.

    A group that still does not fit is divided. Each part has as many cases
    as the free device memory allows
    (:func:`ventorum.utils.validation.gpu_part_cases`), one case at least,
    and the results of a part go to the host before the next part starts. In
    a sweep with continuation, the first case of a part starts from the last
    case of the part before it. The first problem in a part also gives a
    release and a second try, and the next one halves the number of cases. A
    group that fits as a whole is never divided, so its results do not depend
    on this rule.

    The second memory problem of one case alone is the last one. It gives one
    RuntimeWarning, and the function returns None
    with the reason: the caller solves the cases on the CPU, gives the
    reason in the dispatch record of each result
    (``details["dispatch"]["reason"]``) and adds a note. The reasons are
    :data:`REASON_OUT_OF_MEMORY` after two out-of-memory errors (the note is
    :data:`NOTE_OUT_OF_MEMORY`, :func:`add_out_of_memory_note`), the reason
    of :func:`ventorum.gpu.memory.device_memory_reason` when the last
    problem is a short device memory, and the reason of
    :func:`ventorum.gpu.memory.warn_out_of_memory_fallback` for one
    out-of-memory error after a short device memory (the note of both is
    :func:`ventorum.gpu.memory.device_memory_note`). Other errors are not
    caught. The CPU results have the bits of a CPU solve.
    """
    if gpu.get_device() == "cpu":
        return (None, gpu._REASON_DEVICE_CPU) if return_reason else None
    if solver.name not in ("linear", "nonlinear", "vlm"):
        return (None, f"solver '{solver.name}' is not supported on GPU") if return_reason else None
    from ventorum.utils.parallel import _local as _par_local

    if gpu.get_device() == "auto" and getattr(_par_local, "worker_threads", None) is not None:
        # A worker of a CPU pool (cases in parallel): the pool was chosen for
        # the CPU, and many small GPU solves from several threads are slow.
        return (None, "called inside a CPU worker thread") if return_reason else None
    if gpu.get_device() == "auto" and report_condition_on_cpu(solver.name, settings):
        return (None, REASON_REPORT_CONDITION) if return_reason else None
    K = len(conditions)
    explicit = [None] * K if grounds is None else list(grounds)
    in_ground = any(c.h is not None for c in conditions) or any(g is not None for g in explicit)
    body_work = body_work_estimate(lattice, conditions, solver.name, ref_point, grounds=explicit)
    work = work_estimate(lattice, len(conditions), in_ground, body_work)
    use_gpu_dec, use_gpu_reason = gpu.use_gpu(work, solver.name, len(conditions),
                                              lattice.n_panels, return_reason=True, body_work=body_work)
    if not use_gpu_dec:
        if "body_model" in getattr(lattice, "geom_cache", {}):
            use_gpu_reason += ". The CPU solves the lifting surfaces and slender bodies together."
        return (None, use_gpu_reason) if return_reason else None
    from ventorum.gpu import bodies as gpu_bodies
    from ventorum.gpu import engine, linalg_tenuon, memory
    from ventorum.gpu.memory import DeviceMemoryShort
    from ventorum.solvers.core import _next_start
    from ventorum.utils.validation import _forget_free_device_memory, gpu_part_cases

    if solver.name in ("linear", "nonlinear"):
        from ventorum.solvers.linear import _section_lattice

        lattice = _section_lattice(lattice, settings)
    precision = gpu.get_precision()
    use_sym = getattr(settings, "use_symmetry", True)
    setups = [solver._case_setup(lattice, c, settings, c_ref, g, ref_point) for c, g in zip(conditions, explicit)]
    groups = _case_groups(lattice, conditions, setups, use_sym)
    if len(groups) > 1 and continuation and solver.name == "nonlinear":
        return (None, "continuation needs the cases in order: the CPU path") if return_reason else None

    # Each group is one GPU batch, or several parts when the device memory is
    # short (see the notes). The loop is in this function, so the warnings of
    # the solve keep their stack levels.
    solved: list = []
    short, message = None, ""
    gave_up = False
    for umap, group in groups:
        todo, parts, previous = group, 0, None
        problems = n_errors = 0    # memory problems since the last solved part, and the out-of-memory errors of these
        largest = None             # largest number of cases of a part, or None for the whole group
        while todo:
            size = len(todo)
            if largest is not None:
                k = todo[0]
                size = min(largest, gpu_part_cases(umap.n, solver.name, dtype=precision, lattice=lattice, cases=size,
                                                   condition=conditions[k], ground=setups[k][0]))
            idx = todo[:size]
            try:
                gpu_bodies.reset_tenuon_line_run()
                linalg_tenuon.reset_solve_run()
                with engine.solve_stream():
                    sub, group_reason = _solve_group(
                        solver, lattice, [conditions[k] for k in idx], [setups[k] for k in idx], settings, S_ref,
                        b_ref, c_ref, ref_point, continuation, gamma0, precision, umap, previous=previous,
                        first=not solved)
            except DeviceMemoryShort as exc:
                # A short device memory is not a refusal (owner decision).
                # Drop the traceback: it can hold device tensors.
                short = exc.with_traceback(None)
            except Exception as exc:  # noqa: BLE001 - only the out-of-memory errors are caught
                if not is_out_of_memory(exc):
                    raise
                short = None
                n_errors += 1
                message = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            else:
                if sub is None:
                    return (None, group_reason) if return_reason else None
                solved.append((idx, sub, gpu_bodies.consume_tenuon_line_run(), linalg_tenuon.consume_solve_run()))
                todo = todo[size:]
                parts += 1
                problems = n_errors = 0
                previous = None
                if continuation and sub[1] is not None:
                    previous = _next_start(sub[1][-1], sub[0]["gamma"][-1])
                # The device data of this part stay on the GPU: the next check
                # must read the free memory again.
                _forget_free_device_memory()
                continue
            # Outside the except block: the traceback (and the tensors of its
            # frames) is free before the GPU data are released.
            problems += 1
            again = problems == 1 and (short is None or memory.release_can_help(short))
            if not again:
                if size == 1:
                    gave_up = True
                    break
                # The free memory gives the size of the parts. A problem in spite of the check halves it.
                largest = size if short is not None and largest is None else size // 2
            if again or short is None:
                memory.drop(lattice)
                memory.release()
        if gave_up:
            break
        if parts > 1:
            solved[-parts:] = [(*entry[:4], parts) for entry in solved[-parts:]]
    else:
        share = (time.perf_counter() - t0) / K
        out: list = [None] * K
        reason = _dispatch_reason(use_gpu_reason if gpu.get_device() == "auto" else "device setting is gpu")
        for idx, (arrays, infos, umap, cpu_cases), bodies_tenuon, dense_tenuon, *divided in solved:
            why = f"{reason}; solved in {divided[0]} parts for the free device memory" if divided else reason
            res = _results(solver, lattice, [conditions[k] for k in idx], arrays, [setups[k] for k in idx], umap, b_ref,
                           c_ref, main_surface, t0, share, precision, infos=infos, ref_point=ref_point, S_ref=S_ref,
                           dispatch_reason=why, cpu_cases=cpu_cases, bodies_tenuon=bodies_tenuon,
                           dense_tenuon=dense_tenuon)
            for k, r in zip(idx, res):
                out[k] = r
        memory.trim()
        return (out, reason) if return_reason else out
    if short is not None:
        # The check comes before the allocations of a group, so only the data
        # of the groups before it are on the GPU: the cache limit applies.
        memory.trim()
        reason = memory.warn_device_memory_fallback(short, "The GPU lattice solve")
        return (None, reason) if return_reason else None
    # The failed solve left device data of its lattice, which the CPU does not
    # use. The other lattices keep their data.
    if memory.drop(lattice):
        memory._empty_pool()
    if n_errors == 1:
        reason = memory.warn_out_of_memory_fallback(MemoryError(message), "The GPU lattice solve")
        return (None, reason) if return_reason else None
    warnings.warn(f"The GPU ran out of memory twice ({message}). The cases are solved on the CPU; the "
                  "results give the reason in details['dispatch']['reason'].", RuntimeWarning, stacklevel=4)
    return (None, REASON_OUT_OF_MEMORY) if return_reason else None


#: Dispatch reason of the CPU path after two GPU out-of-memory errors.
REASON_OUT_OF_MEMORY = ("gpu: out of memory twice (the second time after the release of the GPU data of the "
                        "cached lattices); solved on the cpu")

#: Result note added when the GPU runs out of memory twice and the solve falls back to the CPU.
NOTE_OUT_OF_MEMORY = (
    "GPU out of memory: the GPU ran out of memory twice, so this case was solved on the CPU "
    "(see details['dispatch']['reason'])."
)


def add_out_of_memory_note(results: list) -> list:
    """Add :data:`NOTE_OUT_OF_MEMORY` to each result of the CPU path after two GPU out-of-memory errors.

    The note goes to ``details["notes"]`` and to the warnings of the trust
    score. The trust level, the trust score and the coefficients do not
    change. Returns *results*.
    """
    for res in results:
        notes = res.details.setdefault("notes", [])
        if NOTE_OUT_OF_MEMORY not in notes:
            notes.append(NOTE_OUT_OF_MEMORY)
        trust = getattr(getattr(res, "totals", None), "trust", None)
        if trust is not None and NOTE_OUT_OF_MEMORY not in trust.warnings:
            trust.warnings.append(NOTE_OUT_OF_MEMORY)
    return results


def is_out_of_memory(exc: BaseException) -> bool:
    """Return True if *exc* is an out-of-memory error of the GPU (PyTorch, cuBLAS or cuSOLVER).

    Parameters
    ----------
    exc : BaseException
        The error of a GPU solve.

    Returns
    -------
    bool
        True for ``torch.OutOfMemoryError``, for
        :class:`ventorum.gpu.memory.DeviceMemoryShort` (the dense work space
        does not fit in the free device memory), and for a RuntimeError or a
        MemoryError whose message says "out of memory" or "ALLOC_FAILED".
    """
    torch = sys.modules.get("torch")
    if torch is not None:
        oom = getattr(torch, "OutOfMemoryError", None) or getattr(torch.cuda, "OutOfMemoryError", None)
        if oom is not None and isinstance(exc, oom):
            return True
    from ventorum.gpu.memory import DeviceMemoryShort

    if isinstance(exc, DeviceMemoryShort):
        return True
    if isinstance(exc, (RuntimeError, MemoryError)):
        text = str(exc).lower()
        return "out of memory" in text or "alloc_failed" in text
    return False


def _solve_group(solver, lattice, conditions: list, setups: list, settings, S_ref: float, b_ref: float,
                 c_ref: float, ref_point, continuation: bool, gamma0, precision: str, umap, *,
                 previous=None, first: bool = True):
    """Solve one group of cases (one unknown map, ground presence and symmetry) on the GPU, or one part of it.

    *umap* is the unknown map of the group. *previous* is the circulation of
    every panel [m^2/s] of the converged case before the first one, for a
    part of a divided sweep with continuation, or None. *first* is False for
    the later parts and groups of a batch: they do not repeat the warning of
    the tabulated polars.

    Returns
    -------
    solved : tuple or None
        ``(arrays, infos, umap, cpu_cases)`` for :func:`_results`, or None
        when the GPU pipelines do not support the group. *cpu_cases* maps
        the index (in the group) of each case that the CPU solved again
        (nonlinear lifting line, see :func:`_nonlinear`) to its CPU
        dispatch record; it is empty for the other cases.
    reason : str or None
        The reason when *solved* is None (an unknown map or airfoils that
        the GPU pipelines do not support), else None.
    """
    from ventorum.aero.system import is_symmetric_condition
    from ventorum.gpu import engine
    K = len(conditions)
    grounds = [st[0] for st in setups]
    wds = np.array([st[3] for st in setups], dtype=float).reshape(K, 3)
    # The dense matrices live in device memory: check the device memory with
    # the element size of the selected precision, not the host memory with
    # float64 (the host check is not the right limit for a GPU solve). A
    # short device memory raises DeviceMemoryShort: solve_batch releases the
    # GPU data, tries once more, and then solves the case on the CPU with the
    # device reason. The host term still warns and continues. The device term
    # counts the cases that the GPU holds together.
    from ventorum.utils.validation import check_solve_memory

    low_memory = solver.name == "nonlinear" and bool(getattr(settings, "nonlinear_low_memory", False))
    # A body with a washed tail in ground effect builds the full tensor on the
    # CPU fallback whatever the option (see ventorum.bodies.coupling.ground_circulation).
    full_tensor = False
    if solver.name == "nonlinear":
        from ventorum.solvers.lattice_base import _full_tensor_case

        full_tensor = any(_full_tensor_case(lattice, g) for g in grounds)
    check_solve_memory(umap.n, solver.name, device="gpu", dtype=precision, batch=K > 1, raise_short=True,
                       lattice=lattice, low_memory=low_memory, full_tensor=full_tensor, cases=K,
                       condition=conditions[0], ground=grounds[0])
    has_mach = getattr(conditions[0], "mach", None) is not None and conditions[0].mach > 0.0
    if has_mach:
        mt = engine.MachTransform(conditions[0].mach, conditions[0].alpha, conditions[0].beta, ref_point=ref_point)
        dl = engine.device_lattice(lattice, precision, mach_transform=mt)
    else:
        dl = engine.device_lattice(lattice, precision)
    md = dl.unknown_map(lattice, umap)
    if md is None:
        return None, "unknown map is not supported on GPU"
    if solver.name == "linear" and grounds[0] is not None:
        md = dl.ground_map(lattice, umap)
    try:
        polar_token = engine.check_polars(dl, lattice)
    except TypeError:
        return None, "airfoils are not supported on GPU"
    bd = engine.batch_data(conditions, wds, grounds)
    Dfs, V, rho, alpha, WD = bd["D"], bd["V"], bd["rho"], bd["alpha"], bd["WD"]
    # The host flag avoids a device-to-host sync per solve in rate-free cases.
    omega = bd["omega"] if bd["has_rates"] else None
    model = lattice.geom_cache.get("body_model")
    flow = None
    if model is not None:
        from ventorum.gpu.bodies import BodyFlow

        rp = np.zeros(3) if ref_point is None else np.asarray(ref_point, dtype=float)
        ground = grounds[0] is not None
        flow = BodyFlow(model.for_lattice(lattice), Dfs, V, bd["omega"], engine._f64(rp),
                        normal=bd["GK"] if ground else None, offset=bd["GO"] if ground else None,
                        planes=grounds if ground else None)
        if model.tail.any():
            up = umap.unknown_panels
            strips = lattice.panel_strip[up]
            targets = lattice.cp[up]
            if solver.name != "vlm":
                targets = targets + 0.5 * lattice.chord[strips, None] * lattice.chord_dir[strips]
            # Keep the batch onset out of the cached device map.
            md = {**md, "body_wash": flow.wash(targets, strips)}
    if has_mach:
        # The wake of each case in the stretched axes, as on the CPU
        # (stretched_wake_direction): (1, 0, 0) for a free-stream wake.
        from ventorum.aero.loads import stretched_wake_direction

        WD_s = engine._f64(np.array([stretched_wake_direction(c, w) for c, w in zip(conditions, wds)]))
        cs = engine.CaseData(dl, WD_s, grounds)
    else:
        cs = engine.CaseData(dl, WD, grounds, GK=bd["GK"], GO=bd["GO"])
    infos = None
    alpha_eff = None
    cpu_cases: dict = {}
    symmetric = umap.symmetric
    speeds = None   # |W| of each strip of a lifting line, from the solve, for the profile drag
    q_drag = None
    if solver.name == "linear":
        g, v, W = engine.llt_linear(dl, md, cs, Dfs, V, omega=omega, ref_point=ref_point)
        G, vp = engine.to_panels(lattice, md, g, v)
        v_points = [vp]
        speeds = engine.strip_speeds(lattice, md, engine.section_speed(md, cs, lattice, W, g))
    elif solver.name == "nonlinear":
        G, vp, alpha_eff, infos, cpu_cases, speeds = _nonlinear(
            solver, engine, dl, md, cs, lattice, conditions, settings, grounds, wds, Dfs, V, umap, continuation,
            gamma0, omega=omega, ref_point=ref_point, previous=previous)
        v_points = [vp]
    else:
        from ventorum.solvers.horseshoe import _has_tabulated

        if first and _has_tabulated(lattice):
            warnings.warn(
                "The VLM uses the linear part of the tabulated polars (lift slope and zero-lift "
                "angle from a fit). Stall is not modelled; for the start of stall on an unswept wing use solver='nonlinear'.",
                RuntimeWarning, stacklevel=6)
        symmetric = all(is_symmetric_condition(c, gr) for c, gr in zip(conditions, grounds))
        if model is not None:
            symmetric = symmetric and model.symmetric
        # The check of the float32 direct solves waits until the loads are on
        # the host (one sync instead of two), so the host queues the load
        # kernels while the GPU factorises.
        pending: list = []

        def drag(G):
            # Before the load velocities, so that the device memory is not at its peak.
            phys = engine.device_lattice(lattice, precision) if has_mach else dl
            return engine.drag_pressure(phys, lattice, G, V, Dfs, rho, WD, grounds, bd["GK"], bd["GO"], omega,
                                        ref_point, flow, symmetric)

        with engine.deferred_direct_checks(pending):
            G, v_points, q_drag = _vlm_circulation(engine, dl, md, cs, lattice, Dfs, V, omega, ref_point,
                                                   symmetric, drag)
    dl_phys = engine.device_lattice(lattice, precision) if has_mach else dl

    def solve_loads(G, v_points, q_drag=None):
        return engine.loads(dl_phys, lattice, G, v_points, Dfs, V, rho, alpha, WD, grounds, S_ref, b_ref, c_ref,
                            ref_point, alpha_eff, use_leg=solver.name == "vlm", extra={"gamma": G},
                            symmetric=symmetric, GK=bd["GK"], GO=bd["GO"], omega=omega, body_flow=flow,
                            pg_beta=math.sqrt(1.0 - float(conditions[0].mach) ** 2) if has_mach else 1.0,
                            polar_token=polar_token, q_drag=q_drag)

    if speeds is not None:
        q_drag = 0.5 * rho[:, None] * speeds * speeds
    arrays = solve_loads(G, v_points, q_drag)
    if solver.name == "vlm" and engine.any_deferred_bad(pending):
        # A case with a zero pivot or a non-finite float32 solution: solve
        # again with the check (float64 LU of these cases, or the error of a
        # singular system), as without the deferral.
        G, v_points, q_drag = _vlm_circulation(engine, dl, md, cs, lattice, Dfs, V, omega, ref_point, symmetric,
                                               drag)
        arrays = solve_loads(G, v_points, q_drag)
    return (arrays, infos, umap, cpu_cases), None


def _vlm_circulation(engine, dl, md, cs, lattice, Dfs, V, omega, ref_point, symmetric: bool, drag) -> tuple:
    """Return the panel circulation [m^2/s] of the lattice, the velocities of its loads and ``drag(G)`` [Pa]."""
    g = engine.vlm_solve(dl, md, cs, lattice, Dfs, V, omega=omega, ref_point=ref_point)
    G = g[:, md["panel_column"]]
    q_drag = drag(G)
    return G, engine.vlm_load_velocities(dl, lattice, cs, G, symmetric), q_drag


# Dispatch reasons of a nonlinear case that the CPU solves again after the GPU.
_REASON_NL_NOT_CONVERGED = "gpu: the nonlinear solve did not converge; solved again on the cpu"
_REASON_NL_NOT_SETTLED = "gpu: the nonlinear continuation did not settle; solved again on the cpu"

# Continuation passes of the GPU nonlinear solves (see _nonlinear).
MAX_CONTINUATION_PASSES = 3


def _take(out: dict, other: dict, mask) -> None:
    """Copy the cases of the mask *mask* (K,) from the solve *other* into *out*."""
    import torch

    for key in ("g", "alpha", "W", "converged", "iterations", "unresolved", "strips", "given_up"):
        if out.get(key) is None:
            continue
        m = mask.view(-1, *([1] * (out[key].dim() - 1)))
        out[key] = torch.where(m, other[key], out[key])
    out["history"] = [h2 if bool(t) else h1 for h1, h2, t in zip(out["history"], other["history"], mask.tolist())]


def _nonlinear_pass(engine, lattice, umap, md, prep: dict, conditions: list, tol: float, max_it: int, handover: int,
                    start_rule, start_full, active=None) -> dict:
    """Solve the cases *active* (K,) (None: all) once as the first solves of the CPU do; return the results.

    A case with strips of the onset-speed rule solves with them from
    *start_rule* (K, n); its converged state is tested again, as
    :func:`ventorum.solvers.nonlinear._rechecked` does. A state with a strip
    without the rule past the stall of its polar solves again with the full
    relation from *start_full*. The other cases solve with the full relation
    from *start_full*. A case that does not converge, a rejected state (too far
    from the linear line) and a case whose converged state shows a strip of the
    rule that the linear solution does not show are not converged here: the CPU
    solves them. The result of :func:`ventorum.gpu.engine.llt_nonlinear` gets
    ``strips`` (K, n), the strips of the rule of each state, and ``given_up``
    (K,), True for a state of the full relation in place of the rule (both None
    when no case of the batch has strips). Such a batch allocates no more
    device memory before its solve than the solve with the full relation.
    """
    import torch

    from ventorum.solvers.core import (
        _LINEAR_LIFT_LIMIT,
        _llt_distance_from_linear,
        _llt_past_stall,
        _onset_speed_area_ok,
        _unknown_strips,
    )
    from ventorum.solvers.nonlinear import _ONSET_SPEED_RECHECKS

    rule = prep["rule"]   # None: no case of the batch has strips of the rule
    if rule is None:
        out = engine.llt_nonlinear(prep, tol, max_it, start_full, active0=active, handover=handover)
        out["strips"] = None
    else:
        with_rule = rule.any(dim=1)
        start = torch.where(with_rule[:, None], start_rule, start_full)
        out = engine.llt_nonlinear(prep, tol, max_it, start, active0=active, handover=handover, rule=rule)
        out["strips"] = rule.clone()
    solved = out["converged"] & ~out["unresolved"]
    if active is not None:
        solved = solved & active
    failed = torch.zeros_like(solved)
    given_up = None if rule is None else torch.zeros_like(solved)
    if rule is not None and bool((solved & with_rule).any()):
        # Test the converged states of the rule again (a new strip of the rule joins and the case solves again).
        open_cases = solved & with_rule
        for _ in range(_ONSET_SPEED_RECHECKS):
            open_cases = open_cases & out["converged"] & ~out["unresolved"]
            if not bool(open_cases.any()):
                break
            more = engine.llt_rule_test(md, prep["Vt"], prep["Vinf"], out["g"], prep["dl"].k) | out["strips"]
            grown = open_cases & (more != out["strips"]).any(dim=1)
            host = more.cpu().numpy()
            for k in np.flatnonzero(grown.cpu().numpy()):
                if not _onset_speed_area_ok(lattice, umap, host[k]):
                    grown[k] = False
            if not bool(grown.any()):
                break
            again = engine.llt_nonlinear(prep, tol, max_it, out["g"], active0=grown, handover=handover,
                                         rule=torch.where(grown[:, None], more, out["strips"]))
            again["strips"] = more
            take = grown & again["converged"] & ~again["unresolved"]
            _take(out, again, take)
            open_cases = take
        # The state of the rule stays unless it is too far from the linear line (the CPU solves it) or a strip
        # without the rule is past the stall of its polar (the case solves with the full relation).
        done = solved & with_rule & out["converged"] & ~out["unresolved"]
        past = torch.zeros_like(done)
        if bool(done.any()):
            g, g_lin, alpha = out["g"].cpu().numpy(), prep["g_lin"].cpu().numpy(), out["alpha"].cpu().numpy()
            strips = out["strips"].cpu().numpy()
            for k in np.flatnonzero(done.cpu().numpy()):
                marked = _unknown_strips(lattice, umap, strips[k])
                if _llt_distance_from_linear(lattice, conditions[k], umap, g[k], g_lin[k]) > _LINEAR_LIFT_LIMIT:
                    failed[k] = True
                elif _llt_past_stall(lattice, _strip_angles(lattice, umap, alpha[k]), marked):
                    past[k] = True
        if bool(past.any()):
            full = engine.llt_nonlinear(prep, tol, max_it, start_full, active0=past, handover=handover)
            full["strips"] = torch.zeros_like(rule)
            take = past & full["converged"] & ~full["unresolved"]
            out["given_up"] = None
            _take(out, full, take)
            given_up = take
            # The CPU keeps the state of the rule when the full relation does not converge.
            failed = failed | (past & ~take)
    # A state of the full relation of a case without strips of the linear solution is tested too (the CPU solves it
    # when the test shows a strip).
    plain = solved if rule is None else solved & ~with_rule
    plain = plain & torch.as_tensor(prep["tested"], device=plain.device)
    if bool(plain.any()):
        more = engine.llt_rule_test(md, prep["Vt"], prep["Vinf"], out["g"], prep["dl"].k)
        host = more.cpu().numpy()
        for k in np.flatnonzero(plain.cpu().numpy() & host.any(axis=1)):
            if _onset_speed_area_ok(lattice, umap, host[k]):
                failed[k] = True
    out["converged"] = out["converged"] & ~failed
    out["given_up"] = given_up
    return out


def _prefer_single(lattice, umap, out: dict, continued, single) -> None:
    """Compare the continued states *out* with a stall at the ends of the surfaces only with single solves.

    As on the CPU (:meth:`ventorum.solvers.nonlinear.NonlinearLLTSolver.solve_circulation`),
    a single solve that converges with no strip past its stall replaces such a
    state. *continued* (K,) marks the cases whose state started from the case
    before. *single* gives the single solves of the cases of a mask (K,), as
    :func:`_nonlinear_pass` does. A case whose single solve does not converge
    here is not converged: the CPU solves it.
    """
    import torch

    from ventorum.solvers.core import _llt_stalled_strips, _llt_tip_stall

    solved = continued & out["converged"] & ~out["unresolved"]
    retry = torch.zeros_like(solved)
    if bool(solved.any()):
        alpha = out["alpha"].cpu().numpy()
        for k in np.flatnonzero(solved.cpu().numpy()):
            retry[k] = _llt_tip_stall(lattice, _strip_angles(lattice, umap, alpha[k]))
    if not bool(retry.any()):
        return
    other = single(retry)
    ok = retry & other["converged"] & ~other["unresolved"]
    clean = ok.clone()
    alpha = other["alpha"].cpu().numpy()
    for k in np.flatnonzero(ok.cpu().numpy()):
        if _llt_stalled_strips(lattice, _strip_angles(lattice, umap, alpha[k])).any():
            clean[k] = False
    _take(out, other, clean)
    out["converged"] = out["converged"] & ~(retry & ~ok)


def _strip_angles(lattice, umap, alpha_unknown: np.ndarray) -> np.ndarray:
    """Return the section angle of every strip [rad] from that of the unknowns, with the mirror strips."""
    alpha = np.empty(lattice.n_strips)
    alpha[lattice.panel_strip[umap.unknown_panels]] = alpha_unknown
    if umap.symmetric:
        left = np.flatnonzero(~lattice.strip_is_right)
        alpha[left] = alpha[lattice.strip_mirror[left]]
    return alpha


def _nonlinear(solver, engine, dl, md, cs, lattice, conditions, settings, grounds, wds, Dfs, V, umap,
               continuation: bool, gamma0, omega=None, ref_point=None, previous=None):
    """Newton solves of the nonlinear lifting line on the GPU.

    Return the panel circulation, the velocity at the force points, the
    section angle, the infos, the CPU cases and the speed |W| (K, n_strips)
    [m/s] at the section points.

    Each solve of a case follows the CPU solver: the strips of the
    onset-speed rule act from the first solve on (:func:`_nonlinear_pass`).
    With *continuation* (a sweep out of ground effect), the CPU solver starts
    each case from the converged circulation of the case before it. The GPU
    solves all cases together, so it repeats the solves: the first pass
    starts every case from the linear lifting line; each further pass starts
    case k from the solution of case k - 1 of the pass before (when that case
    converged), until no case changes its root (at most
    ``MAX_CONTINUATION_PASSES`` passes). The cases that are not settled
    then (a different root, no convergence, or the last few slow cases that
    the GPU hands over) are solved on the CPU, in order, each from the
    solution of the case before it, with the restarts of
    :meth:`ventorum.solvers.nonlinear.NonlinearLLTSolver.solve_circulation`.
    *previous* is the circulation of the case before the first one, when
    these cases are a later part of a sweep (see :func:`_solve_group`): the
    first case then continues from it.

    The fifth return value maps the index of each case that the CPU solved
    again to its CPU dispatch record (made inside the thread policy of the
    CPU solves, with the reason ``_REASON_NL_NOT_CONVERGED`` or
    ``_REASON_NL_NOT_SETTLED``). The loads of these cases are still
    computed on the GPU, in float64.
    """
    import torch

    from ventorum.solvers.core import SolveInfo, _LastSolveStart, _next_start, _unknown_strips

    K = cs.K
    tol = float(settings.tolerance)
    max_it = int(settings.max_iterations)
    handover = max(1, K // 16)
    prep = engine.llt_nonlinear_prepare(dl, md, cs, lattice, Dfs, V, omega=omega, ref_point=ref_point, umap=umap)
    up = md["unknown_panels"]
    # The starts of the solves with the rule and with the full relation. A start of a state with the rule or of the
    # last solve goes to the solves with the rule only (as on the CPU).
    start_rule, start_full = prep["g_rule"], prep["g_lin"]
    # The starts of a single solve, and the cases whose start is the state of the case before.
    single_starts, continued = (start_rule, start_full), None
    if gamma0 is not None and K == 1:
        start_rule = engine._f64(np.asarray(gamma0, dtype=float))[up][None, :]
        if not isinstance(gamma0, _LastSolveStart):
            start_full = start_rule
        # A seeded linear start gives the solves with the rule their own linear start.
        rule_from = getattr(gamma0, "rule_start", None)
        if rule_from is not None:
            start_rule = engine._f64(np.asarray(rule_from, dtype=float))[up][None, :]
        continued = torch.tensor([getattr(gamma0, "continued", True)], device=start_full.device)
        factor = getattr(gamma0, "factor", None)
        if factor is not None:
            factor = engine._f64(np.asarray(factor, dtype=float))[up][None, :]
            single_starts = (prep["g_rule"] * factor, prep["g_lin"] * factor)
    case = (engine, lattice, umap, md, prep, conditions, tol, max_it, handover)
    out = _nonlinear_pass(*case, start_rule, start_full)
    if continued is not None:
        _prefer_single(lattice, umap, out, continued, lambda mask: _nonlinear_pass(*case, *single_starts, mask))
    # Without a start value, these are the single solves of all cases.
    singles = dict(out)
    ok = out["converged"] & ~out["unresolved"]
    unsettled = torch.zeros(K, dtype=torch.bool, device=ok.device)
    before = None
    if continuation and previous is not None:
        before = engine._f64(np.asarray(previous, dtype=float))[up][None, :]
    if continuation and (K > 1 or before is not None):
        for p in range(MAX_CONTINUATION_PASSES + 1):
            cand = torch.zeros(K, dtype=torch.bool, device=ok.device)
            cand[0] = before is not None
            cand[1:] = ok[:-1]
            if p == MAX_CONTINUATION_PASSES:
                # Not settled after the passes: the CPU solves from the first such case on.
                break
            g1 = out["g"]
            start = torch.cat([g1[:1] if before is None else before, g1[:-1]], dim=0)
            # A case after a state with the rule starts its full relation from the linear solution.
            with_strips = torch.zeros_like(ok) if out["strips"] is None else out["strips"].any(dim=1)
            after_rule = torch.cat([torch.tensor([isinstance(previous, _LastSolveStart)], device=ok.device),
                                    with_strips[:-1]])
            if p == 0:
                strips = md["strip"].cpu().numpy()
                cl_per_g = 2.0 / (V[:, None] * engine._f64(lattice.chord[strips])[None, :])
            out2 = _nonlinear_pass(*case, start, torch.where(after_rule[:, None], prep["g_lin"], start), cand)
            _prefer_single(lattice, umap, out2, cand, lambda mask: singles)
            ok2 = out2["converged"] & ~out2["unresolved"]
            same_root = ((out2["g"] - g1).abs() * cl_per_g).max(dim=1).values <= CONTINUATION_SAME_ROOT
            # Changed: converged in one pass only, or converged in both to different roots.
            changed = cand & ((ok != ok2) | (ok & ok2 & ~same_root))
            _take(out, out2, cand)
            ok = out["converged"] & ~out["unresolved"]
            if not bool(changed.any()):
                break
            if p + 1 == MAX_CONTINUATION_PASSES:
                first = int(torch.nonzero(changed).flatten()[0])
                unsettled[first:] = True
    g, alpha_u, W = out["g"], out["alpha"], out["W"]
    vinf = prep["Vinf"]
    if prep["separate_force"]:
        vp_sub = engine.llt_force_velocity(dl, md, cs, g)
    else:
        vp_sub = W - (vinf if vinf.dim() == 3 else vinf[:, None, :])
    G, vp = engine.to_panels(lattice, md, g, vp_sub)
    speeds = engine.strip_speeds(lattice, md, torch.linalg.vector_norm(W, dim=-1))
    alpha_full = torch.empty((K, lattice.n_strips), dtype=torch.float64, device=g.device)
    alpha_full[:, md["strip"]] = alpha_u
    if umap.symmetric:
        left = np.flatnonzero(~lattice.strip_is_right)
        alpha_full[:, torch.as_tensor(np.array(left), device=g.device)] = alpha_full[
            :, torch.as_tensor(np.array(lattice.strip_mirror[left]), device=g.device)]
    conv_h = out["converged"].cpu().numpy() & ~out["unresolved"].cpu().numpy()
    iters = out["iterations"].cpu().numpy()
    marked = None if out["strips"] is None else out["strips"].cpu().numpy()
    given_up = None if out["given_up"] is None else out["given_up"].cpu().numpy()
    infos = [SolveInfo(converged=bool(conv_h[k]), iterations=int(iters[k]), residual_history=out["history"][k],
                       symmetric=umap.symmetric, rule_given_up=given_up is not None and bool(given_up[k]),
                       onset_speed_strips=(None if marked is None or not marked[k].any()
                                           else _unknown_strips(lattice, umap, marked[k])))
             for k in range(K)]
    # The cases that are not settled: the CPU solver, in order, with its restarts.
    # With continuation, every case after the first such case starts from a
    # solution that the CPU can change, so the CPU solves all of them.
    redo = np.flatnonzero(~conv_h | unsettled.cpu().numpy())
    if continuation and redo.size:
        redo = np.arange(int(redo[0]), K)
    cpu_cases: dict[int, dict] = {}
    if redo.size:
        from ventorum.solvers.lattice_base import _cpu_dispatch
        from ventorum.utils.parallel import solve_threads

        # The thread policy of the CPU solves (BLAS on one thread, kernel threads).
        with solve_threads(lattice.n_panels):
            records = {why: _cpu_dispatch(lattice.n_panels, 1, why)
                       for why in {_REASON_NL_NOT_CONVERGED if not conv_h[k] else _REASON_NL_NOT_SETTLED
                                   for k in redo}}
            model = lattice.geom_cache.get("body_model")
            for k in redo:
                cpu_cases[int(k)] = records[_REASON_NL_NOT_CONVERGED if not conv_h[k] else _REASON_NL_NOT_SETTLED]
                g_prev = None
                if gamma0 is not None and K == 1:
                    g_prev = np.asanyarray(gamma0, dtype=float)
                elif continuation and k > 0:
                    g_prev = _next_start(infos[k - 1], G[k - 1].cpu().numpy())
                elif continuation and previous is not None:
                    g_prev = np.asanyarray(previous, dtype=float)
                ground = grounds[k]
                case = lattice
                if model is not None and ground is not None:
                    from ventorum.bodies.coupling import case_lattice, ground_circulation

                    # The body coupling of the CPU single-case path.
                    case = case_lattice(lattice, ground)
                    gk, ak, info = ground_circulation(
                        solver, case, conditions[k], settings, ground, wds[k], g_prev, ref_point)
                else:
                    gk, ak, info = solver.solve_circulation(lattice, conditions[k], settings, ground, wds[k],
                                                            gamma0=g_prev, ref_point=ref_point)
                v_control = info.v_control
                if v_control is None:
                    # ground_circulation clears v_control on a washed tail:
                    # find the force velocity with the image plane, as the
                    # CPU loads do from gamma.
                    from ventorum.bodies.coupling import surface_lattice
                    from ventorum.solvers.core import _llt_force_velocity, _unknown_map

                    surface = surface_lattice(case)
                    sym = (getattr(settings, "use_symmetry", True)
                           and case.geom_cache["body_model"].symmetric)
                    umap_k = _unknown_map(surface, conditions[k], ground, sym)
                    v_control = _llt_force_velocity(
                        surface, umap_k, wds[k], ground, gk[umap_k.panel_column])
                G[k] = engine._f64(gk)
                alpha_full[k] = engine._f64(ak)
                vp[k] = engine._f64(v_control)
                speeds[k, engine._tensor(np.asarray(lattice.panel_strip, dtype=np.int64))] = engine._f64(
                    info.section_speed)
                info.v_control = None
                infos[k] = info
    return G, vp, alpha_full, infos, cpu_cases, speeds


# The kernel groups of a GPU batch of each solver family and the backend that
# runs them (the "backends" of the dispatch record of a GPU result). The
# Warp kernels: "tensor" (velocity tensors of the lifting lines,
# engine.llt_tensors), "influence" (normal-wash system of the vortex
# lattice, engine.vlm_system), "induced" (velocities at the load points of
# the vortex lattice, engine.vlm_load_velocities), "newton" (Newton
# iterations of the nonlinear lifting line, engine.llt_nonlinear),
# "trefftz" (Trefftz plane, engine.trefftz) and "loads" (engine.loads). The
# dense solves use the PyTorch linear algebra (torch.linalg) on the GPU,
# except after a manual selection of Tenuon: the Newton step solves
# (engine.newton_solve) and the large float32 direct solves
# (engine._direct_tenuon) then use Tenuon DenseLU; the batched preconditioner
# (engine.batched_solve) and the float64 and small direct solves stay on
# torch. A tuned Tenuon choice keeps every dense solve on torch. The value
# "warp" is the kernel backend placeholder: the dispatch record gives the
# backend of each step as it ran (see ventorum.gpu.engine.step_backend):
# "tenuon" for the float64 lattice steps it covers, else "warp" or "torch".
# The loads and newton entries name the backend that ran. "dense_solve" is
# "torch" here; the record of a group gives "tenuon" when Tenuon DenseLU
# solved a system of the group (see _results).
GPU_BACKENDS = {
    "vlm": {"influence": "warp", "induced": "warp", "trefftz": "warp", "loads": "warp", "dense_solve": "torch"},
    "linear": {"tensor": "warp", "trefftz": "warp", "loads": "warp", "dense_solve": "torch"},
    "nonlinear": {"tensor": "warp", "newton": "warp", "trefftz": "warp", "loads": "warp", "dense_solve": "torch"},
}



def _backends(name: str, precision: str | None = None, chains: bool = False) -> dict:
    """Return the kernel backends of the solver *name* (GPU_BACKENDS, with the selected lattice kernel backend)."""
    from ventorum.gpu import engine

    selected = engine.backend()
    return {step: value if value != "warp" else selected if selected != "tenuon"
            else engine.step_backend(step, precision, chains=chains)
            for step, value in GPU_BACKENDS[name].items()}


def _results(solver, lattice, conditions, arrays: dict, setups: list, umap, b_ref: float, c_ref: float,
             main_surface: int, t0: float, share: float, precision: str, infos: list | None = None,
             ref_point=None, S_ref: float | None = None, dispatch_reason: str = "device setting is gpu",
             cpu_cases: dict | None = None, bodies_tenuon: bool = False, dense_tenuon: bool = False) -> list:
    """Return the result objects of a GPU batch (the loads objects and the CPU result builder).

    The far-field lateral diagnostics (``CY_farfield``, ``Cn_trefftz``) are
    computed on the host from the strip circulation and the Trefftz-plane
    normal wash of the GPU (:func:`ventorum.aero.loads.trefftz_lateral_batch`,
    the CPU equations). *S_ref* [m^2] is the reference area; None gives no
    far-field values. *dispatch_reason* is the reason of the GPU decision;
    it goes into the ``reason`` of the dispatch record
    (``details["dispatch"]``), which is made once for the batch.
    *cpu_cases* maps the index of each case whose circulation the CPU
    solved (see :func:`_nonlinear`) to its CPU dispatch record. Such a
    case gets that record and no ``details["device"]`` and
    ``details["precision"]`` (the convention of a CPU result: device cpu,
    float64; its loads are computed on the GPU in float64).
    *bodies_tenuon* and *dense_tenuon* are True when the Tenuon body line
    kernel and the Tenuon ``DenseLU`` ran for the group; the ``backends`` of
    the record then name ``"tenuon"`` for ``"bodies"`` and
    ``"dense_solve"``.
    """
    from ventorum.aero.loads import loads_result, strip_onset_speed, trefftz_lateral_batch
    from ventorum.aero.system import has_rates
    from ventorum.hardware.profile import active_profile
    from ventorum.solvers.core import direct_solve_info

    prof = active_profile()
    # The CPU thread plan does not apply to a GPU batch: threads, workers
    # and plan_source are None.
    dispatch = {
        "device": "gpu",
        "precision": precision,
        "backends": _backends(solver.name, precision, chains=getattr(lattice, "leg_next", None) is not None),
        "threads": None,
        "workers": None,
        "plan_source": None,
        "profile": prof is not None,
        "reason": dispatch_reason,
    }
    if dense_tenuon:
        dispatch["backends"]["dense_solve"] = "tenuon"
    totals = arrays["totals"].tolist()
    if "body_loads" in arrays:
        from ventorum.bodies.aerodynamics import BodyLoads, _pitch_loads

        dispatch["backends"]["bodies"] = "tenuon" if bodies_tenuon else "torch"
        body_rows = arrays["body_loads"].reshape(len(conditions), -1, 11)
        induced_rows = arrays["body_induced_loads"].reshape(len(conditions), -1, 2).tolist()
    span = arrays["span"]
    gammas = arrays["gamma"]
    K = len(conditions)
    if S_ref is not None:
        wds = np.array([st[3] for st in setups], dtype=float).reshape(K, 3)
        cy_ff, cn_tr = trefftz_lateral_batch(
            lattice, np.asarray(span[:, 0], dtype=float), np.asarray(arrays["w_n"], dtype=float), wds, conditions,
            [st[0] for st in setups], S_ref, b_ref, ref_point)
        cy_ff, cn_tr = cy_ff.tolist(), cn_tr.tolist()
    else:
        cy_ff = cn_tr = [None] * K
    # Statistics of the trust score from the GPU (None for a case with a
    # non-finite value: the trust score then names the array).
    stats = [{"max_local_cl": r[1], "max_alpha_eff_deg": r[2], "sign_change_run": int(r[3])} if r[0] != 0.0 else None
             for r in arrays["stats"].tolist()]
    # The free-stream section Cl 2 Gamma / (V_inf c) and the finite test of
    # the circulation of all cases in one array operation (the same values
    # as case by case).
    v_inf = np.array([float(c.V_inf) for c in conditions], dtype=float)
    cl_freestream = 2.0 * np.asarray(span[:, 0], dtype=float) / (v_inf[:, None] * lattice.chord)
    if infos is None:
        finite = np.isfinite(np.asarray(gammas, dtype=float).reshape(K, -1)).all(axis=1).tolist()
    out = []
    for k, (cond, st) in enumerate(zip(conditions, setups)):
        t = totals[k]
        hp = t[10] != 0.0
        # Local lift rho |U_qc| Gamma [N/m] with body rates (the onset of the
        # strip Cl, as the CPU loads), else rho V_inf Gamma.
        if "body_speed" in arrays:
            lift_factor = float(cond.rho) * arrays["body_speed"][k]
        else:
            lift_factor = (float(cond.rho) * strip_onset_speed(lattice, cond, ref_point) if has_rates(cond)
                           else float(cond.rho) * float(cond.V_inf))
        ld = loads_result(
            lattice, CL=t[0], CDi=t[1], CDp=t[2] if hp else None, CD_total=t[3] if hp else None, e=t[4],
            AR=t[11], Cl=t[5], Cm=t[6], Cn=t[7], CY=t[8], CDi_nearfield=t[9],
            strip_gamma=span[k, 0], Cl_strip=span[k, 1],
            Cl_freestream=cl_freestream[k],
            Cd_i=span[k, 2], Cd_profile=span[k, 3] if hp else None,
            alpha_eff=span[k, 4], alpha_i=span[k, 5], local_lift_factor=lift_factor,
            Cm_section=span[k, 7], strip_force=arrays["strip_force"][k], trefftz_normalwash=arrays["w_n"][k],
            force_total=arrays["F_total"][k], moment_total=arrays["M"][k],
            CY_farfield=cy_ff[k], Cn_trefftz=cn_tr[k],
        )
        for name in ("circulation_force", "mixed_edge_force"):
            if name in arrays:
                ld.extras[name] = arrays[name][k].copy()
        if "body_loads" in arrays:
            ld.extras["body_loads"] = [
                BodyLoads(row[:3].copy(), row[3:6].copy(), *row[6:].tolist()) for row in body_rows[k]
            ]
            ld.extras["body_induced_loads"] = [
                _pitch_loads(force, moment, cond, S_ref, c_ref) for force, moment in induced_rows[k]
            ]
        info = (infos[k] if infos is not None
                else direct_solve_info(None, converged=finite[k], symmetric=umap.symmetric))
        cpu_record = cpu_cases.get(k) if cpu_cases else None
        res = solver._case_result(lattice, cond, ld, info, gammas[k], st[0], st[1], st[2], st[3], b_ref,
                                  c_ref, main_surface, t0, execution_time=share, spanwise_stats=stats[k],
                                  ref_point=ref_point, dispatch=dispatch if cpu_record is None else cpu_record)
        if cpu_record is None:
            res.details["device"] = "gpu"
            res.details["precision"] = precision
        out.append(res)
    return out
