# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Measure the cost of the low-memory nonlinear lifting line on this machine.

The option ``SolverSettings.nonlinear_low_memory=True`` makes the nonlinear
lifting line evaluate the velocity-tensor influence in blocks of target rows
instead of keeping the full tensor. The results are bit-identical; the cost
is time. The default path evaluates the kernel once per case. The blockwise
path evaluates it once per pass over the blocks: one pass for the linear
start, one for the first state and Jacobian, and for each Newton iteration
one for the Jacobian (after the first iteration) and one for each batch of
up to four line-search trials. So the time grows with the Newton iterations
and the line searches.

For each case and size the script solves the same case with the default
option and with the option on, on the CPU. It prints a Markdown table with
the Newton iterations, the kernel passes of the blockwise solve, and (unless
``--no-timing``) the median wall time of each path after one warm-up call
and their ratio. With ``--memory`` it also prints the tracemalloc host peak
of each solve. The cases are an attached flow (3 deg) and a post-stall case
(17 deg with a polar that stalls at 12 deg). The header gives the date, the
Ventorum and NumPy versions and the CPU core count; it has no machine name.
Times depend on the machine and its load: run the script on a quiet machine.

Usage:
    python validation/bench_nonlinear_low_memory.py
    python validation/bench_nonlinear_low_memory.py --sizes 500 1000 2000 4000 --repeats 5
    python validation/bench_nonlinear_low_memory.py --no-timing --memory
"""

from __future__ import annotations

import argparse
import datetime
import gc
import os
import platform
import time
import tracemalloc
import warnings

import numpy as np

import ventorum as vt
from ventorum import gpu
from ventorum.solvers import core
from ventorum.solvers.factory import make_solver

#: Angle of attack of each case [deg].
CASES = {"attached": 3.0, "post-stall": 17.0}

#: Default tolerance [-] of the nonlinear solve: the limit of the difference of the two paths.
SOLVE_TOLERANCE = vt.SolverSettings().tolerance


def _polar(case: str):
    """Return the section polar of *case*: linear, or a polar that stalls at 12 deg."""
    if case == "attached":
        return vt.LinearAirfoil(a0=2.0 * np.pi, alpha_L0=0.0)
    a = np.radians(np.linspace(-12.0, 30.0, 85))
    stall = np.radians(12.0)
    cl = np.where(a <= stall, 2.0 * np.pi * a, 2.0 * np.pi * stall - 1.5 * (a - stall))
    cd = np.where(a <= stall, 0.01 + 0.005 * a**2, 0.01 + 0.005 * stall**2 + 0.4 * (a - stall))
    return vt.TabulatedAirfoil(name="Stall12", alpha=a, Cl_data=cl, Cd_data=cd, Re=1e6)


def _problem(case: str, n_panels: int, low_memory: bool):
    """Return (solver, aircraft, condition, settings) of one case."""
    polar = _polar(case)
    wing = vt.LiftingSurface(semi_span=5.0, n_panels=n_panels, sections=[
        vt.WingSection(0.0, 2.0, airfoil=polar), vt.WingSection(1.0, 1.0, twist=-0.03, airfoil=polar)])
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    condition = vt.FlightCondition(V_inf=50.0, alpha=np.radians(CASES[case]))
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=n_panels, max_iterations=30,
                                 nonlinear_low_memory=low_memory)
    return make_solver("nonlinear"), aircraft, condition, settings


def _solve(case: str, n_panels: int, low_memory: bool):
    """Solve one case; return the result."""
    solver, aircraft, condition, settings = _problem(case, n_panels, low_memory)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solver.solve(aircraft, condition, settings)


def unknowns(case: str, n_panels: int) -> int:
    """Return the unknown count of one case after the symmetry fold."""
    solver, aircraft, condition, settings = _problem(case, n_panels, False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lattice = solver.build(aircraft, settings, condition, None, aircraft.moment_reference())
    return int(core._unknown_map(lattice, condition, None, settings.use_symmetry).n)


def count_passes(case: str, n_panels: int) -> dict:
    """Return the unknown count, the Newton iterations and the blockwise kernel passes of one case.

    A pass is one call of ``_LLTInfluenceBlocks.for_each``: one evaluation
    of the velocity tensor, block by block. The default path evaluates the
    full tensor once per case.
    """
    calls = {"passes": 0, "tensors": 0}
    real_pass = core._LLTInfluenceBlocks.for_each
    real_tensor = core.llt_velocity_tensors

    def counted_pass(self, action):
        calls["passes"] += 1
        return real_pass(self, action)

    def counted_tensor(*args, **kwargs):
        calls["tensors"] += 1
        return real_tensor(*args, **kwargs)

    import ventorum.solvers.nonlinear as nonlinear

    core._LLTInfluenceBlocks.for_each = counted_pass
    core.llt_velocity_tensors = counted_tensor
    nonlinear.llt_velocity_tensors = counted_tensor
    try:
        default = _solve(case, n_panels, False)
        tensors = calls["tensors"]
        low = _solve(case, n_panels, True)
    finally:
        core._LLTInfluenceBlocks.for_each = real_pass
        core.llt_velocity_tensors = real_tensor
        nonlinear.llt_velocity_tensors = real_tensor
    return {
        "n": unknowns(case, n_panels),
        "iterations": int(default.iterations),
        "iterations_low": int(low.iterations),
        "tensors": tensors,
        "passes": calls["passes"],
        "difference": _largest_difference(default.details["gamma"], low.details["gamma"]),
    }


def _largest_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Return the largest difference of two circulations [-], relative to the largest circulation."""
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(np.max(np.abs(a)), 1e-300))


def median_time(case: str, n_panels: int, low_memory: bool, repeats: int) -> float:
    """Return the median wall time [s] of one solve, after one warm-up call."""
    _solve(case, n_panels, low_memory)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _solve(case, n_panels, low_memory)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def host_peak(case: str, n_panels: int, low_memory: bool) -> int:
    """Return the tracemalloc host peak [B] of one solve, after one warm-up call."""
    _solve(case, n_panels, low_memory)
    gc.collect()
    tracemalloc.start()
    try:
        _solve(case, n_panels, low_memory)
        return int(tracemalloc.get_traced_memory()[1])
    finally:
        tracemalloc.stop()


def main(argv: list[str] | None = None) -> int:
    """Print the table; return 0."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 2000],
                        help="panel counts of the wing (the unknowns after symmetry)")
    parser.add_argument("--repeats", type=int, default=3, help="timed calls per path")
    parser.add_argument("--no-timing", action="store_true", help="count the passes only")
    parser.add_argument("--memory", action="store_true", help="also measure the tracemalloc host peak")
    args = parser.parse_args(argv)
    device = gpu.get_device()
    gpu.set_device("cpu")
    try:
        print(f"Low-memory nonlinear lifting line: {datetime.date.today().isoformat()}, Ventorum "
              f"{vt.__version__}, NumPy {np.__version__}, {os.cpu_count()} CPU cores, {platform.system()}")
        print()
        head = ["case", "unknowns", "Newton iterations", "kernel passes (default / low-memory)",
                "largest relative difference of the circulation"]
        if not args.no_timing:
            head += ["default [s]", "low-memory [s]", "ratio"]
        if args.memory:
            head += ["default peak [MiB]", "low-memory peak [MiB]"]
        print("| " + " | ".join(head) + " |")
        print("|" + " --- |" * len(head))
        for case in CASES:
            for size in args.sizes:
                counts = count_passes(case, size)
                # The compiled kernels give the same bits. The numpy reference
                # kernels choose a formula per block, so their results agree to
                # round-off, below the tolerance of the solve.
                if not counts["difference"] <= SOLVE_TOLERANCE:
                    raise RuntimeError(f"The two paths differ for {case} at {size} panels.")
                row = [case, str(counts["n"]), str(counts["iterations"]),
                       f"{counts['tensors']} / {counts['passes']}", f"{counts['difference']:.1e}"]
                if not args.no_timing:
                    t_default = median_time(case, size, False, args.repeats)
                    t_low = median_time(case, size, True, args.repeats)
                    row += [f"{t_default:.3g}", f"{t_low:.3g}", f"{t_low / t_default:.2f}"]
                if args.memory:
                    row += [f"{host_peak(case, size, False) / 2**20:.1f}",
                            f"{host_peak(case, size, True) / 2**20:.1f}"]
                print("| " + " | ".join(row) + " |", flush=True)
    finally:
        gpu.set_device(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
