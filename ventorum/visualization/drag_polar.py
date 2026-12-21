# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Plot the drag polar and the CL-alpha curve of a sweep."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    SolverResult,
    SolverSettings,
)

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure


def alpha_sweep(
    aircraft: Aircraft,
    condition: FlightCondition,
    settings: SolverSettings,
    alpha_range: np.ndarray | None = None,
    n_jobs: int | str = "auto",
    backend: str = "auto",
    progress: bool = False,
    hysteresis: bool = False,
) -> list[SolverResult]:
    """Run the solver over a range of angles of attack.

    Parameters
    ----------
    aircraft : Aircraft
    condition : FlightCondition
        Base condition (speed, density, sideslip and height are kept; the
        angle of attack is replaced).
    settings : SolverSettings
    alpha_range : np.ndarray or None
        Angles of attack [rad]. Defaults to -2 deg to 12 deg in 1 deg steps.
    n_jobs : int or str
        Cases in parallel for the vortex-lattice solver (see
        :func:`ventorum.utils.parallel.plan_parallel`): ``"auto"`` uses the
        tuned plan of this machine or the default, and solves a small lattice
        (size class "small"), or a sweep that the GPU takes (see
        :mod:`ventorum.gpu`), as one batch (``solve_sweep``). The kernel
        threads of each case follow from it. The lifting-line solvers solve all angles
        as one batch (``solve_sweep``) on all kernel threads; the nonlinear
        solver starts each angle from the solution of the previous one.
    backend : {"auto", "thread", "serial"}
        Pool type (threads share the lattice).
    progress : bool
        If True, prints a progress bar to the terminal.
    hysteresis : bool
        If True, run the nonlinear lifting-line hysteresis sweep and report
        the down branch in ``details["hysteresis"]`` of each result. Only the
        nonlinear lifting line supports it; another solver raises ValueError.
        Default False.

    Returns
    -------
    list[SolverResult]
        One result per angle of attack; moments are about ``aircraft.ref_point``.

    Raises
    ------
    ValueError
        The base condition with an angle of the sweep is not valid (the
        error checks of
        :func:`ventorum.utils.validation.check_flight_condition_values`, for
        example a zero or negative ``V_inf``). The check gives no warnings:
        :func:`ventorum.analyze_sweep` gives them once.
    TypeError
        *hysteresis* is not a boolean.
    """
    from ventorum.aero.vortex import kernel_cache_scope
    from ventorum.hardware.profile import size_class
    from ventorum.solvers.factory import make_solver, resolve_solver_type
    from ventorum.solvers.lattice_base import LatticeSolver
    from ventorum.utils.parallel import case_executor, plan_parallel

    if not isinstance(hysteresis, (bool, np.bool_)):
        raise TypeError(f"hysteresis must be True or False, got {hysteresis!r}.")
    if alpha_range is None:
        alpha_range = np.radians(np.arange(-2, 13, 1.0))
    alpha_range = np.asarray(alpha_range, dtype=float)
    from ventorum.utils.validation import check_alpha_sweep_values, checked_conditions

    check_alpha_sweep_values(condition, alpha_range)
    b = (backend or "auto").lower()
    if b not in ("auto", "thread", "serial"):
        raise ValueError(f"backend={backend!r}: use 'auto', 'thread' or 'serial'.")

    from ventorum.utils.deprecation import canonical_settings

    settings = canonical_settings(settings)
    canonical = resolve_solver_type(settings.solver_type)
    solver = make_solver(canonical)
    if hysteresis and solver.name != "nonlinear":
        raise ValueError("hysteresis is available only for the nonlinear lifting line (solver='nonlinear').")

    pb = None
    if progress:
        from ventorum.utils.progress import ProgressBar
        pb = ProgressBar(total=len(alpha_range), title=f"Alpha Sweep ({solver.name})", unit="pts")

    # The lifting-line solvers solve all angles as one batch (solve_sweep):
    # faster than a pool of workers, and each angle gets the same result as
    # a single solve.
    serial = (b == "serial" or not isinstance(solver, LatticeSolver) or condition.h is not None
              or getattr(solver, "collocation", "vlm") == "llt" or bool(hysteresis))
    if not serial:
        # One lattice for all angles; the plan depends on its size.
        from ventorum.utils.validation import validate_aircraft

        validate_aircraft(aircraft)
        aircraft.compute_reference_values()
        rp = aircraft.moment_reference()
        lattice = solver.build(aircraft, settings, condition, None, rp)
        plan = plan_parallel(len(alpha_range), lattice.n_panels, n_jobs)
        # A small lattice: one batch (solve_sweep) is faster than a pool of
        # workers; larger lattices gain from cases in parallel.
        auto = n_jobs is None or (isinstance(n_jobs, str) and n_jobs.lower() == "auto")
        serial = plan.workers == 1 or (auto and size_class(lattice.n_panels) == "small")
        if not serial and auto:
            # The GPU solves all angles as one batch (see ventorum.gpu): no pool of workers.
            from ventorum import gpu
            from ventorum.gpu.pipeline import work_estimate

            serial = gpu.get_device() != "cpu" and gpu.use_gpu(work_estimate(lattice, len(alpha_range), False), "vlm",
                                                                len(alpha_range), lattice.n_panels)
    if serial:
        if hysteresis:
            results = solver.solve_sweep(aircraft, condition, settings, alpha_range, hysteresis=True)
        else:
            results = solver.solve_sweep(aircraft, condition, settings, alpha_range)
        if pb:
            pb.update(len(alpha_range))
            pb.finish("Sweep complete")
        return results

    # Parallel: one lattice, the angles shared among the workers. The fixed
    # part of the vortex system is computed once (see solve_sweep). The
    # sweep owns the kernel cache: the results keep the lattice, but not the
    # cache (see ventorum.aero.vortex.kernel_cache_scope).

    def one(a: float) -> SolverResult:
        cond = dataclasses.replace(condition, alpha=float(a))
        # check_alpha_sweep_values has checked these cases already; the context
        # does not reach the worker threads, so mark the case here.
        with checked_conditions([cond]):
            return solver.solve_lattice(lattice, cond, settings, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref,
                                        ref_point=rp, main_surface=aircraft.main_surface_index())

    with kernel_cache_scope(lattice), case_executor(plan) as ex:
        # The first angle runs alone in a worker and fills the kernel cache:
        # the fixed influence matrix and the fixed load velocity tensor.
        # Otherwise each worker that starts before the first case ends finds
        # an empty cache and computes the same fixed part again. The cached
        # part has the same value for every case, and each angle runs in a
        # worker with the kernel threads of the pool, so the results and
        # their dispatch records do not change.
        results = [ex.submit(one, alpha_range[0]).result()] if len(alpha_range) else []
        results += ex.map(one, alpha_range[1:])
    if pb:
        pb.update(len(alpha_range))
        pb.finish("Sweep complete")
    return results


def plot_drag_polar(
    results: list[SolverResult],
    ax: plt.Axes | None = None,
) -> Figure:
    """Plot CL vs CDi (drag polar).

    Parameters
    ----------
    results : list[SolverResult]
        Results from an alpha sweep.
    ax : plt.Axes or None

    Returns
    -------
    Figure
    """
    from ventorum.utils.validation import _check_type

    try:
        empty = len(results) == 0
    except TypeError as exc:
        raise ValueError("results must be a non-empty sequence of SolverResult.") from exc
    if empty:
        raise ValueError("results must contain at least one SolverResult.")
    for result in results:
        _check_type("results item", result, SolverResult)

    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure

    CLs = [r.totals.CL for r in results]
    CDis = [r.totals.CDi for r in results]

    ax.plot(CDis, CLs, "o-", markersize=4, color="#2563eb", linewidth=2,
            label="CL vs CDi")

    # Add total drag if available
    if results[0].totals.CD_total is not None:
        CDs = [r.totals.CD_total for r in results]
        ax.plot(CDs, CLs, "s--", markersize=4, color="#dc2626", linewidth=1.5,
                label="CL vs CD_total")

    ax.set_xlabel("CD")
    ax.set_ylabel("CL")
    ax.set_title("Drag Polar")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def sweep_alphas_deg(results: list[SolverResult], alpha_range: np.ndarray | None = None) -> np.ndarray:
    """Return the angles of attack of sweep results [deg].

    Parameters
    ----------
    results : list[SolverResult]
        Sweep results.
    alpha_range : np.ndarray or None
        Angles of attack of *results* [rad]. When None, the angles come
        from the flight condition of each result (``condition.alpha``
        [rad]).

    Returns
    -------
    numpy.ndarray
        Angles of attack [deg], one per result.

    Raises
    ------
    ValueError
        If ``alpha_range`` is None and a result has no flight condition.
    """
    if alpha_range is not None:
        return np.degrees(np.asarray(alpha_range, dtype=float))
    out = []
    for i, r in enumerate(results):
        cond = getattr(r, "condition", None)
        if cond is None or getattr(cond, "alpha", None) is None:
            raise ValueError(
                f"Result {i} of the sweep has no flight condition, so its angle of attack is "
                "unknown. Give alpha_range [rad]."
            )
        out.append(float(cond.alpha))
    return np.degrees(np.asarray(out, dtype=float))


def plot_cl_vs_alpha(
    results: list[SolverResult],
    alpha_range: np.ndarray | None = None,
    ax: plt.Axes | None = None,
) -> Figure:
    """Plot CL vs α.

    Parameters
    ----------
    results : list[SolverResult]
    alpha_range : np.ndarray or None
        α values [rad] corresponding to *results*. When None, the angles
        come from the flight conditions of the results (see
        :func:`sweep_alphas_deg`).
    ax : plt.Axes or None

    Returns
    -------
    Figure
    """
    import matplotlib.pyplot as plt

    CLs = [r.totals.CL for r in results]
    alphas_deg = sweep_alphas_deg(results, alpha_range)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure

    ax.plot(alphas_deg, CLs, "o-", markersize=4, color="#2563eb", linewidth=2)

    # Annotate CL_alpha (slope from linear region)
    if len(CLs) >= 3:
        # Use central region
        mid = len(CLs) // 2
        lo, hi = max(0, mid - 2), min(len(CLs), mid + 3)
        if hi - lo >= 2:
            slope = np.polyfit(np.radians(alphas_deg[lo:hi]), CLs[lo:hi], 1)[0]
            ax.annotate(
                f"CL_α ≈ {slope:.3f} /rad\n({slope * np.pi / 180:.4f} /°)",
                xy=(alphas_deg[mid], CLs[mid]),
                xytext=(alphas_deg[mid] + 2, CLs[mid] - 0.15),
                arrowprops=dict(arrowstyle="->", color="gray"),
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", alpha=0.8),
            )

    ax.set_xlabel("α [°]")
    ax.set_ylabel("CL")
    ax.set_title("Lift Curve")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_sweep_summary(
    results: list[SolverResult],
    alpha_range: np.ndarray | None = None,
) -> Figure:
    """Plot the lift curve and the drag polar side by side.

    Parameters
    ----------
    results : list[SolverResult]
        Results of an angle-of-attack sweep.
    alpha_range : np.ndarray or None, optional
        Angles of attack [rad]. By default, use the flight condition of
        each result.

    Returns
    -------
    Figure
        The sweep summary.
    """
    from ventorum.utils.validation import _check_type

    try:
        empty = len(results) == 0
    except TypeError as exc:
        raise ValueError("results must be a non-empty sequence of SolverResult.") from exc
    if empty:
        raise ValueError("results must contain at least one SolverResult.")
    for result in results:
        _check_type("results item", result, SolverResult)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    plot_cl_vs_alpha(results, alpha_range, ax=axes[0])
    plot_drag_polar(results, ax=axes[1])
    fig.suptitle("Alpha Sweep Summary", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig
