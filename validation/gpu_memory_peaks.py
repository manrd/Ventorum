# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Measure the device memory peaks of the GPU lattice solves and write their records.

Usage
-----
python validation/gpu_memory_peaks.py [--check] [--doc-only] [--solvers NAME [NAME ...]]
                                      [--sizes N [N ...]] [--kernels NAME [NAME ...]]

The measurement needs an NVIDIA GPU with CUDA (PyTorch and NVIDIA Warp).
For each lattice solver (the lifting lines ``linear`` and ``nonlinear``, and
the vortex lattice ``vlm``), precision (``float32`` and ``float64``), GPU
kernel backend (``warp`` and ``torch``), case and unknown count of the size
range, it runs one solve in a fresh Python process, with the device setting
forced to ``"gpu"`` and the precision and the kernel backend set. The optional
Tenuon kernels are not measured.

The cases of the lifting lines are a tapered wing in free air, the same wing
with 30 deg of leading-edge sweep in ground effect, this swept wing with
other section polars at the root and at the tip, and the tapered wing in
ground effect with quarter-chord points. The section polars have a curved
lift line, so the nonlinear solve takes Newton steps. The cases of the vortex
lattice are the first two of these, the tapered wing with a deflected flap in
ground effect (its legs have hinge nodes), and the swept wing in ground
effect with fixed control points.

The child process:

1. builds the lattice on the CPU and reads the PyTorch allocator:
   ``torch.cuda.memory_allocated`` before the solve is the base;
2. solves the fresh lattice once: ``torch.cuda.max_memory_allocated`` minus
   the base is the first-solve peak. The device data that stay after the
   solve (``memory_allocated`` minus the base) are the device lattice
   caches: the fixed velocity tensor ``(n, n, 3)`` and its normal part
   ``(n, n)`` in the solve precision (a second set when strips use the
   three-quarter-chord points of Weissinger, the default; only the normal
   part for the vortex lattice), the section polar tables, the small unknown
   maps, the one-time workspace of the GPU linear algebra, and the fixed
   velocities at the load points of the vortex lattice. The script states
   them (columns "caches", "fixed tensors", "polar tables" and "load
   points");
3. solves the same lattice again (the caches stay) after
   ``torch.cuda.reset_peak_memory_stats``: its peak above its own base is
   the warm peak.

The solve peak of a row is the larger of the first-solve peak and the warm
peak plus the caches: the device memory of a solve of a lattice without
device data. For each solver, precision, kernel backend and kind of solve,
the record is the largest solve peak per unknown squared over the cases and
sizes [B], without the polar tables and the load points of the row;
:func:`ventorum.utils.validation.gpu_dense_work_bytes` adds its margin to
the record of the backend that runs the solve.

A lattice whose strips all use the quarter-chord points
(``LLTSettings.section_point`` ``"quarter_chord"``, or ``"auto"`` on a
straight quarter-chord line) has one fixed set, and its nonlinear solve
evaluates no second velocity tensor for the forces. It needs much less device
memory, so it has its own records.

The vortex lattice frees its matrices before the loads. The loads keep the
fixed velocities at the load points in float64, up to a size limit
(:data:`ventorum.gpu.engine.FIXED_POINTS_BYTES`). They are most of the device
memory of one solve, but their size is known exactly
(:func:`ventorum.utils.validation.vlm_fixed_points_bytes`), so the records
leave them out, and the code counts them for the loads. The child process
stops when that count is not the size of the real tensor. A solve with fixed
control points in ground effect also solves the float64 system of all panels
(:func:`ventorum.gpu.engine.check_section_ground`). It has its own records,
and *n* is the number of all panels in its rows.

The warm peak is the memory that one case needs above the caches. A GPU batch
holds these arrays for each case that it computes together, so the code adds
the largest warm peak for each further case (see
:func:`ventorum.utils.validation.gpu_dense_work_bytes`).

The polar tables have their own column, because they do not grow with the
square of the unknown count: they have one row per distinct section polar.
A wing with one polar has one row. A wing with other polars at the root and
at the tip has a blended polar on each strip, so its tables have one row per
strip. The code counts the tables of the lattice of each solve
(:func:`ventorum.gpu.memory.polar_table_bytes`) and adds them to the record.
The child process stops when that count is not the size of the real tables.

The PyTorch kernels compute their pair sums in chunks, and the size of a
chunk follows the free device memory
(:func:`ventorum.gpu.kernels_torch.pair_budget`). With much free memory
their peak shows the chunk, not the memory that they need. The child process
of a PyTorch row therefore sets the smallest chunk (``MEMORY_FRACTION`` = 0,
which gives ``MIN_PAIRS`` pairs), so the row is the memory that these
kernels need when little memory is free. Some of these rows are larger than
the Warp row, because the kernels also copy arrays of the size of the
velocity tensor.

The size range starts at 2000 unknowns: the peak per unknown squared falls
with the size (the arrays of size n and the constant workspace), so the
record is an upper bound for the larger systems, where the check matters.

The PyTorch allocator does not count all device memory of a process: the CUDA
linear-algebra libraries put their code and their buffers on the device at
their first use. For each kernel backend the script also measures this memory
of a first solve in a new process (:func:`measure_outside`). The device term
of the code does not count it, and the user guide gives the value.

The script writes the records to ``ventorum/utils/gpu_peak_records.py`` (a
generated module that :mod:`ventorum.utils.validation` reads) and the tables
to the marked block of ``docs/user/performance_limits.md``. Never type these
numbers by hand: run the script again. ``--check`` measures again and
compares with both files without a change (exit code 1 if they differ). It
does not compare the memory outside the allocator, because other processes on
the GPU can change that value. ``--doc-only`` writes only the documentation
block from the module, without a GPU (for example after a change of the
margin). ``--solvers`` measures only these solvers and keeps the rows of the
others from the module. It needs the GPU and the software of these rows. The
module and the guide give the date of each solver.

Exit codes: 0 on success, 1 when ``--check`` finds different records or a
child process fails, 2 without a usable CUDA GPU.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import pprint
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "ventorum" / "utils" / "gpu_peak_records.py"
DOC = ROOT / "docs" / "user" / "performance_limits.md"
START = "<!-- gpu-memory-peaks:start -->"
END = "<!-- gpu-memory-peaks:end -->"

SOLVERS = ("linear", "nonlinear", "vlm")
PRECISIONS = ("float32", "float64")
_LINE_CASES = ("free_air", "swept_ground", "two_polars", "quarter_chord")
CASES = {"linear": _LINE_CASES, "nonlinear": _LINE_CASES, "vlm": ("free_air", "swept_ground", "hinge", "section_check")}
KERNELS = ("warp", "torch")
SIZES = (2000, 3000, 4000)
ITEMSIZE = {"float32": 4, "float64": 8}
# Chordwise panels of the vortex lattice [-].
VLM_CHORD = 4

# Values of the measurement that must be the same for all rows.
_SOFTWARE = ("gpu", "torch", "cuda", "warp", "python")

# Child process: time limit [s] of one solve process.
CHILD_TIMEOUT = 1800.0

# Memory outside the PyTorch allocator: unknowns [-] of the solve, and the number of new processes per kernel
# backend [-]. The script takes the median, because another process can change the free device memory meanwhile.
OUTSIDE_SIZE = 500
OUTSIDE_PROCESSES = 3

_CASE_TEXT = {
    "free_air": "tapered wing in free air",
    "swept_ground": "swept tapered wing in ground effect",
    "two_polars": "swept tapered wing in ground effect, two polars",
    "quarter_chord": "tapered wing in ground effect, quarter-chord points",
    "hinge": "tapered wing with a flap in ground effect",
    "section_check": "swept tapered wing in ground effect, fixed control points",
}
_KIND_TEXT = {"weissinger": "three-quarter-chord points", "quarter_chord": "quarter-chord points",
              "lattice": "all other cases", "section_check": "fixed control points in ground effect"}

# Device arrays of the section polar tables (see ventorum.gpu.engine.polar_struct).
_TABLES = ("x", "ccl", "cdcl", "ccd", "ccm")


def record_kind(solver: str, case: str) -> str:
    """Return the kind of a solve in the keys of the records.

    The kind of a lifting line is the one of its section points
    (``"weissinger"`` or ``"quarter_chord"``). A vortex lattice is
    ``"section_check"`` with fixed control points in ground effect, else
    ``"lattice"``.
    """
    if solver == "vlm":
        return "section_check" if case == "section_check" else "lattice"
    return "quarter_chord" if case == "quarter_chord" else "weissinger"


# --------------------------------------------------------------------------- child process
def _polar(points: int = 81, slope: float = 1.0):
    """Return a tabulated polar with a curved lift line (no stall) [rad, -].

    *points* is the number of table points [-] and *slope* the lift slope
    at zero angle of attack over 2 pi [-].
    """
    import numpy as np

    from ventorum.core.datatypes import TabulatedAirfoil

    alpha = np.radians(np.linspace(-20.0, 20.0, points))
    cl = 2.0 * np.pi * slope * alpha - 4.0 * alpha ** 3
    return TabulatedAirfoil(name="curved", alpha=alpha, Cl_data=cl, Cd_data=0.01 + 0.02 * alpha ** 2,
                            Cm_data=-0.05 + 0.0 * alpha, Re=1.0e6)


def case_model(case: str):
    """Return the aircraft and the flight condition of a case.

    Parameters
    ----------
    case : str
        A case name of :data:`CASES`.

    Returns
    -------
    tuple
        The aircraft (one wing, 8 m semi-span, root chord 1.2 m, tip chord
        0.6 m) and the flight condition (30 m/s, 6 deg; 2 m above the
        ground in the ground cases). The two polars of ``"two_polars"`` have
        200 table points each. The flap of ``"hinge"`` has its hinge at 0.75
        of the chord and a deflection of 10 deg over the full span.
    """
    import numpy as np

    import ventorum as vt

    root = tip = _polar()
    if case == "two_polars":
        root, tip = _polar(200), _polar(200, slope=0.92)
    swept = case in ("swept_ground", "two_polars", "section_check")
    controls = []
    if case == "hinge":
        controls = [vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.75,
                                      deflection=np.radians(10.0))]
    wing = vt.LiftingSurface(name="Wing", semi_span=8.0, sweep_le=np.radians(30.0) if swept else 0.0, controls=controls,
                             sections=[vt.WingSection(0.0, 1.2, airfoil=root), vt.WingSection(1.0, 0.6, airfoil=tip)])
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    return aircraft, vt.FlightCondition(V_inf=30.0, alpha=np.radians(6.0), h=None if case == "free_air" else 2.0)


def case_settings(case: str, solver: str, n: int):
    """Return the solver settings of a case with *n* unknowns (:func:`record_kind` ``"section_check"``: *n* panels).

    The lifting-line settings select the points of the section equations.
    The vortex lattice has :data:`VLM_CHORD` chordwise panels.
    """
    from ventorum.solvers.linear import LLTSettings
    from ventorum.solvers.vlm_settings import VLMSettings

    kind = record_kind(solver, case)
    if solver == "vlm":
        check = kind == "section_check"
        strips = int(n) // (VLM_CHORD * (2 if check else 1))
        return VLMSettings(solver_type=solver, n_panels=strips, n_chord=VLM_CHORD, use_symmetry=True,
                           fixed_control_points=check)
    return LLTSettings(solver_type=solver, n_panels=int(n), n_chord=1, use_symmetry=True, max_iterations=50,
                       section_point=kind)


def measure_one(solver: str, precision: str, n: int, case: str, kernels: str = "warp") -> dict:
    """Measure one solve on the GPU in this process; return its row (bytes [B], counts [-]).

    The process must be new: no other GPU data may exist before the first solve.
    """
    import torch
    import warp

    import ventorum
    from ventorum import gpu
    from ventorum.gpu import engine, memory
    from ventorum.solvers.factory import make_solver
    from ventorum.solvers.lattice_base import _memory_ground, _unknown_count
    from ventorum.utils import validation

    # The measurement must not depend on the records that it writes, and the
    # solves must run on the GPU: the device checks of this process count no
    # device term (the allocations of the solve are what the process measures).
    validation.gpu_dense_work_bytes = lambda *args, **kwargs: 0
    gpu.set_device("gpu")
    gpu.set_precision(precision)
    gpu.set_kernel_backend(kernels)
    if engine.backend() != kernels:
        raise RuntimeError(f"The {kernels} kernels did not run: the lattice backend is {engine.backend()}.")
    if kernels == "torch":
        from ventorum.gpu import kernels_torch

        # The smallest chunk of the pair sums (see the module docstring).
        kernels_torch.MEMORY_FRACTION = 0.0
        if kernels_torch.pair_budget() != kernels_torch.MIN_PAIRS:
            raise RuntimeError("The PyTorch kernels did not take their smallest chunk.")
    aircraft, condition = case_model(case)
    ref_point = aircraft.moment_reference()
    settings = case_settings(case, solver, n)
    slv = make_solver(solver)
    lattice = slv.build(aircraft, settings, condition, None, ref_point)
    unknowns = _unknown_count(lattice, condition, _memory_ground(lattice, condition, None, ref_point), settings)

    def solve():
        return slv.solve_lattice(lattice, condition, settings, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref,
                                 ref_point=ref_point)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    first = solve()
    torch.cuda.synchronize()
    peak_first = torch.cuda.max_memory_allocated() - base
    caches = torch.cuda.memory_allocated() - base
    torch.cuda.reset_peak_memory_stats()
    base_warm = torch.cuda.memory_allocated()
    second = solve()
    torch.cuda.synchronize()
    peak_warm = torch.cuda.max_memory_allocated() - base_warm
    # The fixed velocity tensors, the polar tables and the load points of the device lattice (parts of the caches).
    seen: set = set()
    fixed = tables = points = 0
    for key, value in list(lattice.geom_cache.items()):
        if isinstance(key, tuple) and key and key[0] == "gpu_lattice":
            for pair in value._fixed.values():
                for t in pair:
                    storage = t.untyped_storage()
                    # The vortex lattice has a tensor of one vector in the place of the velocities.
                    if storage.data_ptr() not in seen and t.numel() > 3:
                        seen.add(storage.data_ptr())
                        fixed += int(storage.nbytes())
            for name, entry in value._cache.items():
                if isinstance(name, tuple) and name[0] == "polars":
                    tables += sum(int(entry[3][array].untyped_storage().nbytes()) for array in _TABLES)
                elif isinstance(name, tuple) and name[0] == "fixed_points" and entry is not None:
                    points += int(entry[0].untyped_storage().nbytes())
    counted = memory.polar_table_bytes(lattice, solver, unknowns)
    if tables != counted:
        raise RuntimeError(f"The polar tables of the device hold {tables} bytes, but the code counts {counted} bytes.")
    kind, n_row = record_kind(solver, case), unknowns
    if solver == "vlm":
        # One value per pair of unknowns, and per pair of panels for the check of the section slope.
        values = unknowns ** 2
        if kind == "section_check":
            n_row = int(lattice.n_panels)
            values += n_row ** 2
        counted = validation.vlm_fixed_points_bytes(unknowns, point_sets=5 if case == "hinge" else 3)
        if points != counted:
            raise RuntimeError(f"The load points hold {points} bytes, but the code counts {counted} bytes.")
    else:
        # One fixed set is (n, n, 3) and (n, n) values: the solve must have the sets of its kind of section points.
        values = (2 if kind == "weissinger" else 1) * 4 * unknowns ** 2
    if fixed != values * ITEMSIZE[precision]:
        raise RuntimeError(f"The fixed tensors hold {fixed} bytes, not {values} values: the case {case} with "
                           f"{unknowns} unknowns did not run as expected.")
    for res in (first, second):
        dispatch = res.details["dispatch"]
        if dispatch["device"] != "gpu" or dispatch["precision"] != precision or not res.converged:
            raise RuntimeError(f"The {solver} {precision} solve with {unknowns} unknowns did not run to "
                               f"convergence on the GPU: {dispatch['device']}, {dispatch['precision']}, "
                               f"converged {res.converged}, reason {dispatch['reason']!r}.")
    if solver == "nonlinear" and first.iterations < 1:
        raise RuntimeError("The nonlinear solve took no Newton step: the Jacobian was not measured.")
    peak = max(peak_first, peak_warm + caches)
    return {
        "solver": solver, "precision": precision, "kernels": kernels, "case": case, "n": int(n_row),
        "peak_first": int(peak_first), "caches": int(caches), "fixed": int(fixed), "polar_tables": int(tables),
        "load_points": int(points), "peak_warm": int(peak_warm), "peak": int(peak), "iterations": int(first.iterations),
        "environment": {
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__.split("+")[0],
            "cuda": torch.version.cuda, "warp": warp.config.version, "python": platform.python_version(),
        },
        "ventorum": str(Path(ventorum.__file__).resolve()),
    }


def measure_outside(kernels: str) -> dict:
    """Measure the device memory of a first solve that the PyTorch allocator does not count, in this process [B].

    The value is the decrease of the free device memory over one nonlinear
    ``float32`` solve with :data:`OUTSIDE_SIZE` unknowns, less the increase of
    the memory that the allocator reserved. The process must be new. The CUDA
    context exists before the first reading, as it does for the memory check
    of a solve.
    """
    import torch

    import ventorum
    from ventorum import gpu
    from ventorum.solvers.factory import make_solver

    gpu.set_device("gpu")
    gpu.set_precision("float32")
    gpu.set_kernel_backend(kernels)
    aircraft, condition = case_model("free_air")
    ref_point = aircraft.moment_reference()
    settings = case_settings("free_air", "nonlinear", OUTSIDE_SIZE)
    solver = make_solver("nonlinear")
    lattice = solver.build(aircraft, settings, condition, None, ref_point)
    free, reserved = torch.cuda.mem_get_info()[0], torch.cuda.memory_reserved()
    result = solver.solve_lattice(lattice, condition, settings, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref,
                                  ref_point=ref_point)
    torch.cuda.synchronize()
    if result.details["dispatch"]["device"] != "gpu":
        raise RuntimeError(f"The solve did not run on the GPU: {result.details['dispatch']['reason']!r}.")
    outside = free - torch.cuda.mem_get_info()[0] - (torch.cuda.memory_reserved() - reserved)
    return {"kernels": kernels, "outside": int(outside), "ventorum": str(Path(ventorum.__file__).resolve())}


# --------------------------------------------------------------------------- records
def summarize(rows: list[dict]) -> dict:
    """Return the records of the measured rows (see :mod:`ventorum.utils.gpu_peak_records`).

    Parameters
    ----------
    rows : list of dict
        The rows of :func:`measure_one` (without the environment).

    Returns
    -------
    dict
        ``peak``, ``caches`` and ``warm``: the largest solve peak, the
        largest caches and the largest warm peak per unknown squared [B] by
        (solver, precision, kernels, kind), with the kind of
        :func:`record_kind`, all without the polar tables and the load
        points of the row; ``rows``: all rows in a fixed order.
    """
    peak: dict = {}
    caches: dict = {}
    warm: dict = {}
    for row in rows:
        key = (row["solver"], row["precision"], row["kernels"], record_kind(row["solver"], row["case"]))
        n2 = float(row["n"]) ** 2
        apart = row["polar_tables"] + row["load_points"]
        peak[key] = max(peak.get(key, 0.0), (row["peak"] - apart) / n2)
        caches[key] = max(caches.get(key, 0.0), (row["caches"] - apart) / n2)
        # The warm solve uses the tables and the load points that the lattice keeps.
        warm[key] = max(warm.get(key, 0.0), row["peak_warm"] / n2)
    kernels = {name: i for i, name in enumerate(KERNELS)}
    ordered = sorted(rows, key=lambda r: (SOLVERS.index(r["solver"]), PRECISIONS.index(r["precision"]),
                                          kernels.get(r["kernels"], len(kernels)),
                                          CASES[r["solver"]].index(r["case"]), r["n"]))
    return {"peak": dict(sorted(peak.items())), "caches": dict(sorted(caches.items())),
            "warm": dict(sorted(warm.items())), "rows": ordered}


def with_kept_rows(records: dict, environment: dict, solvers, date: str) -> tuple[dict, dict]:
    """Add the rows of the solvers that this run did not measure; return the records and the date of each solver.

    Parameters
    ----------
    records : dict
        The records of the measured rows (:func:`summarize`).
    environment : dict
        The environment of the measured rows (:func:`measure`).
    solvers : iterable of str
        The measured solvers.
    date : str
        The date of the measured rows.

    Raises
    ------
    RuntimeError
        If the rows of the present module are from another GPU or from other
        software.
    """
    if set(solvers) == set(SOLVERS):
        return records, dict.fromkeys(SOLVERS, date)
    from ventorum.utils.gpu_peak_records import MEASUREMENT

    differs = [f"{k} {MEASUREMENT[k]}" for k in _SOFTWARE if MEASUREMENT[k] != environment[k]]
    if differs:
        raise RuntimeError(f"The rows of the module are from {', '.join(differs)}: measure all solvers.")
    kept = [row for row in MEASUREMENT["rows"] if row["solver"] not in solvers]
    dates = {solver: date if solver in solvers else MEASUREMENT["date"][solver] for solver in SOLVERS}
    return summarize(kept + records["rows"]), dates


def module_text(records: dict, environment: dict, date: dict) -> str:
    """Return the text of the generated module ``ventorum/utils/gpu_peak_records.py``.

    *date* maps each solver to the date of its rows.
    """
    measurement = {"date": date, **environment, "sizes": sorted({r["n"] for r in records["rows"]}),
                   "kernels": sorted({r["kernels"] for r in records["rows"]}, key=KERNELS.index),
                   "cases": {solver: list(cases) for solver, cases in CASES.items()}, "rows": records["rows"]}
    return (
        "# Generated by validation/gpu_memory_peaks.py. Do not edit this file: run the script again.\n"
        '"""Measured device memory peaks of the GPU lattice solves.\n'
        "\n"
        "The script ``validation/gpu_memory_peaks.py`` measures them with\n"
        "``torch.cuda.max_memory_allocated``, one solve per process (see the\n"
        "script). :data:`PEAK_BYTES_PER_UNKNOWN2` gives the largest solve peak per\n"
        "unknown squared over the measured sizes and cases [B]: the device\n"
        "memory of a solve of a lattice without device data, with the device\n"
        "lattice caches (:data:`CACHE_BYTES_PER_UNKNOWN2`: the fixed velocity\n"
        "tensor and its normal part in the solve precision, and the small\n"
        "lattice data). Both values leave out the section polar tables, which do\n"
        "not grow with the square of the unknown count (the value\n"
        "``polar_tables`` of each row), and the fixed velocities at the load\n"
        "points of the vortex lattice (``load_points``), which have a size limit.\n"
        "The PyTorch rows use the smallest chunk of their pair sums.\n"
        ":func:`ventorum.utils.validation.gpu_dense_work_bytes` adds its margin to\n"
        "the record of the kernel backend that runs the solve, and the polar\n"
        "tables and the load points of the lattice of the solve.\n"
        '"""\n'
        "\n"
        "#: Largest measured device solve peak per unknown squared [B], by (solver, precision, kernels, kind),\n"
        "#: without the section polar tables and the load points. The kind of a lifting line is ``\"weissinger\"``\n"
        "#: when a strip uses the three-quarter-chord points in its section equation, or ``\"quarter_chord\"`` when\n"
        "#: no strip uses them. The kind of a vortex lattice is ``\"section_check\"`` with fixed control points in\n"
        "#: ground effect (the unknowns are then all panels), or ``\"lattice\"``.\n"
        f"PEAK_BYTES_PER_UNKNOWN2 = {pprint.pformat(records['peak'], width=100)}\n"
        "\n"
        "#: Largest measured device lattice caches per unknown squared [B], by (solver, precision, kernels, kind),\n"
        "#: without the section polar tables and the load points. They are part of the solve peak.\n"
        f"CACHE_BYTES_PER_UNKNOWN2 = {pprint.pformat(records['caches'], width=100)}\n"
        "\n"
        "#: Largest measured device peak of a second solve above the caches, per unknown squared [B], by (solver,\n"
        "#: precision, kernels, kind): the memory of each further case that a GPU batch computes together.\n"
        f"WARM_BYTES_PER_UNKNOWN2 = {pprint.pformat(records['warm'], width=100)}\n"
        "\n"
        "#: The measurement: date by solver, GPU, software, device memory of a first solve outside the PyTorch\n"
        "#: allocator by kernel backend [B], unknown counts [-], cases and rows (bytes [B]).\n"
        f"MEASUREMENT = {pprint.pformat(measurement, width=100, sort_dicts=False)}\n"
    )


def _date_text(date: dict) -> str:
    """Return the dates of the solvers as text: one date, or each date with its solvers."""
    solvers: dict = {}
    for solver, day in date.items():
        solvers.setdefault(day, []).append(solver)
    if len(solvers) == 1:
        return next(iter(solvers))
    return " and ".join(f"{day} ({', '.join(solvers[day])})" for day in sorted(solvers))


def doc_block(measurement: dict, peak: dict, caches: dict, warm: dict, term) -> str:
    """Return the documentation block (tables) of the records.

    Parameters
    ----------
    measurement : dict
        ``MEASUREMENT`` of the generated module.
    peak, caches, warm : dict
        ``PEAK_BYTES_PER_UNKNOWN2``, ``CACHE_BYTES_PER_UNKNOWN2`` and
        ``WARM_BYTES_PER_UNKNOWN2`` of the module [B].
    term : callable
        ``term(solver, itemsize, kernels, kind)``: the device term per
        unknown squared [B] of the code, for the solve and for the loads (None
        for a lifting line).
    """
    lines = [
        START,
        "<!-- Generated by validation/gpu_memory_peaks.py from ventorum/utils/gpu_peak_records.py. "
        "Do not edit: run the script again. -->",
        "",
        f"Measured on {_date_text(measurement['date'])} on the GPU {measurement['gpu']} (PyTorch {measurement['torch']}, "
        f"CUDA {measurement['cuda']}, NVIDIA Warp {measurement['warp']}, Python {measurement['python']}). "
        "Bytes per unknown squared [B]; n is the number of unknowns after the symmetry fold (the number of all "
        "panels for the fixed control points in ground effect). The solve peak "
        "is the larger of the first-solve peak and the warm peak plus the caches. The fixed tensors, the "
        "polar tables and the load points are parts of the caches. The two polars have 200 points each. The "
        f"vortex lattice has {VLM_CHORD} chordwise panels. The PyTorch rows use the smallest chunk of their pair sums.",
        "",
        "| solver | precision | kernels | case | n | first-solve peak | caches | fixed tensors | polar tables "
        "| load points | warm peak | solve peak |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in measurement["rows"]:
        n2 = float(row["n"]) ** 2
        lines.append(
            f"| {row['solver']} | {row['precision']} | {row['kernels']} | {_CASE_TEXT.get(row['case'], row['case'])} | "
            f"{row['n']} | {row['peak_first'] / n2:.2f} | {row['caches'] / n2:.2f} | {row['fixed'] / n2:.2f} | "
            f"{row['polar_tables'] / n2:.2f} | {row['load_points'] / n2:.2f} | {row['peak_warm'] / n2:.2f} | "
            f"{row['peak'] / n2:.2f} |")
    lines += [
        "",
        "The largest values over the cases and sizes, without the polar tables and the load points, and the device "
        "term of the code for one case. The code adds the polar tables of the lattice of each solve. The term of the "
        "loads of the vortex lattice is the one with three sets of load points below the size limit. The larger of "
        "the two terms counts.",
        "",
        "| solver | precision | kernels | kind of the solve | largest solve peak | largest caches | largest warm peak "
        "| device term, solve | device term, loads |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, value in peak.items():
        solver, precision, kernels, kind = key
        solve, loads = term(solver, ITEMSIZE[precision], kernels, kind)
        lines.append(f"| {solver} | {precision} | {kernels} | {_KIND_TEXT[kind]} | {value:.2f} | {caches[key]:.2f} | "
                     f"{warm[key]:.2f} | {solve} | {'-' if loads is None else loads} |")
    lines += [
        "",
        "These values leave out the device memory that the PyTorch allocator does not count. The next table gives this "
        f"memory for the first solve of a new process (nonlinear, float32, {OUTSIDE_SIZE} unknowns; the script takes "
        "the median over several processes).",
        "",
        "| kernels | device memory outside the PyTorch allocator [MiB] |",
        "| --- | --- |",
        *(f"| {name} | {value / 2 ** 20:.1f} |" for name, value in measurement["outside_allocator"].items()),
        END,
    ]
    return "\n".join(lines)


def _code_term(solver: str, itemsize: int, kernels: str, kind: str) -> tuple:
    """Return the device term per unknown squared [B] of :mod:`ventorum.utils.validation` for the solve and the loads."""
    from ventorum.utils import validation

    solve = validation.gpu_bytes_per_unknown2(solver, itemsize, kernels, section_points=kind == "weissinger",
                                              section_check=kind == "section_check")
    if solver != "vlm":
        return int(solve), None
    caches = validation._gpu_peak_records(solver, itemsize, kernels, kind)[1]
    # Three sets of points. With the section check, the unknowns of the rows are the panels of both halves.
    points = validation.VLM_FIXED_POINTS_BYTES_PER_UNKNOWN2 / (4 if kind == "section_check" else 1)
    return int(solve), validation._load_term(caches, points)


def replace_block(text: str, block: str) -> str:
    """Replace the one marked block of *text* with *block*; refuse missing or repeated markers."""
    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
        raise ValueError(f"Expected one ordered pair of {START} and {END} markers in {DOC}.")
    return text[:text.index(START)] + block + text[text.index(END) + len(END):]


def module_doc_block() -> str:
    """Return the documentation block of the present generated module and the present code."""
    from ventorum.utils import gpu_peak_records as peaks

    return doc_block(peaks.MEASUREMENT, peaks.PEAK_BYTES_PER_UNKNOWN2, peaks.CACHE_BYTES_PER_UNKNOWN2,
                     peaks.WARM_BYTES_PER_UNKNOWN2, _code_term)


# --------------------------------------------------------------------------- parent process
def _child(arguments: list[str], what: str) -> dict:
    """Run this script with *arguments* in a fresh Python process and return the data that it prints."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), *arguments],
                          capture_output=True, text=True, env=env, timeout=CHILD_TIMEOUT, cwd=str(ROOT))
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if proc.returncode != 0 or not lines:
        raise RuntimeError(f"The child process of {what} failed (exit {proc.returncode}):\n{proc.stderr[-3000:]}")
    data = json.loads(lines[-1])
    if not Path(data["ventorum"]).is_relative_to(ROOT):
        raise RuntimeError(f"The child process imported {data['ventorum']}, not the tree {ROOT}.")
    return data


def _run_child(solver: str, precision: str, n: int, case: str, kernels: str = "warp") -> dict:
    """Run :func:`measure_one` in a fresh Python process and return its row."""
    return _child(["--child", solver, precision, str(n), case, kernels], f"{solver} {precision} {kernels} n={n} {case}")


def _outside_allocator(kernels: str, say) -> int:
    """Return the median of :func:`measure_outside` over :data:`OUTSIDE_PROCESSES` new processes [B]."""
    values = [_child(["--child-outside", kernels], f"the memory outside the allocator, {kernels}")["outside"]
              for _ in range(OUTSIDE_PROCESSES)]
    say(f"outside the PyTorch allocator, {kernels:5s}: " + ", ".join(f"{v / 2 ** 20:.1f}" for v in values) + " MiB")
    return int(statistics.median(values))


def _say(text: str) -> None:
    """Print one progress line at once."""
    print(text, flush=True)


def measure(sizes, kernels=KERNELS, say=_say, solvers=SOLVERS) -> tuple[dict, dict]:
    """Measure all rows in fresh processes; return the records and the environment.

    The environment has the software and the GPU of the child processes, and
    the memory outside the PyTorch allocator by kernel backend [B].
    """
    rows, environment = [], None
    for solver in solvers:
        for precision in PRECISIONS:
            for backend in kernels:
                for case in CASES[solver]:
                    for n in sizes:
                        rows.append(_measured_row(solver, precision, int(n), case, backend, say))
                        env = rows[-1].pop("environment")
                        if environment is None:
                            environment = env
                        elif env != environment:
                            raise RuntimeError(f"The environment changed between the child processes: {env}.")
    outside = {backend: _outside_allocator(backend, say) for backend in kernels}
    return summarize(rows), {**environment, "outside_allocator": outside}


def _measured_row(solver: str, precision: str, n: int, case: str, kernels: str, say) -> dict:
    """Return one measured row (with its environment) and print it."""
    row = _run_child(solver, precision, int(n), case, kernels)
    row.pop("ventorum")
    n2 = float(row["n"]) ** 2
    say(f"{solver:9s} {precision} {kernels:5s} {case:13s} n={row['n']:5d}: first {row['peak_first'] / n2:7.2f}, "
        f"caches {row['caches'] / n2:6.2f}, warm {row['peak_warm'] / n2:7.2f}, "
        f"solve peak {row['peak'] / n2:7.2f} B/n^2 ({row['iterations']} iterations)")
    return row


def main(argv=None) -> int:
    """Run the script; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="measure and compare; change no file")
    parser.add_argument("--doc-only", action="store_true", help="write the documentation block from the module")
    parser.add_argument("--solvers", nargs="+", choices=SOLVERS, default=list(SOLVERS),
                        help="solvers to measure; the rows of the others stay")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES), help="unknown counts after symmetry")
    parser.add_argument("--kernels", nargs="+", choices=KERNELS, default=list(KERNELS), help="GPU kernel backends")
    parser.add_argument("--child", nargs=5, metavar=("SOLVER", "PRECISION", "N", "CASE", "KERNELS"),
                        help=argparse.SUPPRESS)
    parser.add_argument("--child-outside", metavar="KERNELS", choices=KERNELS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child_outside:
        print(json.dumps(measure_outside(args.child_outside)), flush=True)
        return 0
    if args.child:
        solver, precision, n, case, kernels = args.child
        print(json.dumps(measure_one(solver, precision, int(n), case, kernels)), flush=True)
        return 0
    import ventorum

    print(f"ventorum: {ventorum.__file__}", flush=True)
    if args.doc_only:
        DOC.write_text(replace_block(DOC.read_text(encoding="utf-8"), module_doc_block()), encoding="utf-8")
        print(f"Wrote the block of {DOC.relative_to(ROOT)} from {MODULE.relative_to(ROOT)}.")
        return 0
    from ventorum import gpu

    if not gpu.available():
        print(f"No usable CUDA GPU: {gpu.unavailable_reason()}", flush=True)
        return 2
    if any(int(n) < SIZES[0] for n in args.sizes):
        print(f"Unknown counts below {SIZES[0]} are outside the size range of the records.", flush=True)
        return 1
    try:
        records, environment = measure(args.sizes, args.kernels, solvers=args.solvers)
        records, date = with_kept_rows(records, environment, args.solvers, datetime.date.today().isoformat())
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        print(str(exc), flush=True)
        return 1
    text = module_text(records, environment, date)
    if args.check:
        from ventorum.utils import gpu_peak_records as peaks

        same = (peaks.PEAK_BYTES_PER_UNKNOWN2 == records["peak"]
                and peaks.CACHE_BYTES_PER_UNKNOWN2 == records["caches"]
                and peaks.WARM_BYTES_PER_UNKNOWN2 == records["warm"]
                and peaks.MEASUREMENT["rows"] == records["rows"])
        block_ok = replace_block(DOC.read_text(encoding="utf-8"), module_doc_block()) == DOC.read_text(encoding="utf-8")
        print("Records: " + ("the same" if same else "DIFFERENT") + "; documentation block: "
              + ("the same as the module" if block_ok else "DIFFERENT from the module"), flush=True)
        return 0 if same and block_ok else 1
    MODULE.write_text(text, encoding="utf-8")
    import importlib

    from ventorum.utils import gpu_peak_records as peaks

    importlib.reload(peaks)
    DOC.write_text(replace_block(DOC.read_text(encoding="utf-8"), module_doc_block()), encoding="utf-8")
    print(f"Wrote {MODULE.relative_to(ROOT)} and the block of {DOC.relative_to(ROOT)}.", flush=True)
    for (solver, precision, kernels, kind), value in records["peak"].items():
        solve, loads = _code_term(solver, ITEMSIZE[precision], kernels, kind)
        print(f"{solver:9s} {precision} {kernels:5s} {kind:13s}: largest solve peak {value:.2f} B/n^2, device term "
              f"{solve} B/n^2" + ("" if loads is None else f", {loads} B/n^2 with the load points"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
