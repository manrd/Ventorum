# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Measure the device memory peaks of the GPU lifting-line solves and write their records.

Usage
-----
python validation/gpu_memory_peaks.py [--check] [--doc-only] [--sizes N [N ...]] [--kernels NAME [NAME ...]]

The measurement needs an NVIDIA GPU with CUDA (PyTorch and NVIDIA Warp).
For each lifting-line solver (``linear`` and ``nonlinear``), precision
(``float32`` and ``float64``), GPU kernel backend (``warp`` and ``torch``),
case and unknown count of the size range, it runs one solve in a fresh Python
process, with the device setting forced to ``"gpu"`` and the precision and
the kernel backend set. The optional Tenuon kernels are not measured. The
cases are a tapered wing in free air, the same wing with 30 deg of
leading-edge sweep in ground effect, this swept wing with other section
polars at the root and at the tip, and the tapered wing in ground effect with
quarter-chord points. The section polars have a curved lift line, so the
nonlinear solve takes Newton steps. The child process:

1. builds the lattice on the CPU and reads the PyTorch allocator:
   ``torch.cuda.memory_allocated`` before the solve is the base;
2. solves the fresh lattice once: ``torch.cuda.max_memory_allocated`` minus
   the base is the first-solve peak. The device data that stay after the
   solve (``memory_allocated`` minus the base) are the device lattice
   caches: the fixed velocity tensor ``(n, n, 3)`` and its normal part
   ``(n, n)`` in the solve precision (a second set when strips use the
   three-quarter-chord points of Weissinger, the default), the section polar
   tables, the small unknown maps and the one-time workspace of the GPU
   linear algebra. The script states them (columns "caches", "fixed tensors"
   and "polar tables");
3. solves the same lattice again (the caches stay) after
   ``torch.cuda.reset_peak_memory_stats``: its peak above its own base is
   the warm peak.

The solve peak of a row is the larger of the first-solve peak and the warm
peak plus the caches: the device memory of a solve of a lattice without
device data. For each solver, precision, kernel backend and kind of section
points, the record is the largest solve peak per unknown squared over the
cases and sizes [B], without the polar tables of the row;
:func:`ventorum.utils.validation.gpu_dense_work_bytes` adds its margin to
the record of the backend that runs the solve.

A lattice whose strips all use the quarter-chord points
(``LLTSettings.section_point`` ``"quarter_chord"``, or ``"auto"`` on a
straight quarter-chord line) has one fixed set, and its nonlinear solve
evaluates no second velocity tensor for the forces. It needs much less device
memory, so it has its own records.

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
margin).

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

SOLVERS = ("linear", "nonlinear")
PRECISIONS = ("float32", "float64")
CASES = ("free_air", "swept_ground", "two_polars", "quarter_chord")
# Points of the section equations in each case: the kind of the record (see the module docstring).
POINTS = {"free_air": "weissinger", "swept_ground": "weissinger", "two_polars": "weissinger",
          "quarter_chord": "quarter_chord"}
KERNELS = ("warp", "torch")
SIZES = (2000, 3000, 4000)
ITEMSIZE = {"float32": 4, "float64": 8}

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
}
_POINTS_TEXT = {"weissinger": "three-quarter chord", "quarter_chord": "quarter chord"}

# Device arrays of the section polar tables (see ventorum.gpu.engine.polar_struct).
_TABLES = ("x", "ccl", "cdcl", "ccd", "ccm")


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
        A name of :data:`CASES`.

    Returns
    -------
    tuple
        The aircraft (one wing, 8 m semi-span, root chord 1.2 m, tip chord
        0.6 m) and the flight condition (30 m/s, 6 deg; 2 m above the
        ground in the ground cases). The two polars of ``"two_polars"`` have
        200 table points each.
    """
    import numpy as np

    import ventorum as vt

    root = tip = _polar()
    if case == "two_polars":
        root, tip = _polar(200), _polar(200, slope=0.92)
    swept = case in ("swept_ground", "two_polars")
    wing = vt.LiftingSurface(name="Wing", semi_span=8.0, sweep_le=np.radians(30.0) if swept else 0.0,
                             sections=[vt.WingSection(0.0, 1.2, airfoil=root), vt.WingSection(1.0, 0.6, airfoil=tip)])
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    return aircraft, vt.FlightCondition(V_inf=30.0, alpha=np.radians(6.0), h=None if case == "free_air" else 2.0)


def case_settings(case: str, solver: str, n: int):
    """Return the solver settings of a case with *n* strips on the half wing.

    The lifting-line settings select the points of the section equations
    (:data:`POINTS`).
    """
    from ventorum.solvers.linear import LLTSettings

    return LLTSettings(solver_type=solver, n_panels=int(n), n_chord=1, use_symmetry=True, max_iterations=50,
                       section_point=POINTS[case])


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
    # The fixed velocity tensors and the polar tables of the device lattice (parts of the caches).
    seen: set = set()
    fixed = tables = 0
    for key, value in list(lattice.geom_cache.items()):
        if isinstance(key, tuple) and key and key[0] == "gpu_lattice":
            for pair in value._fixed.values():
                for t in pair:
                    storage = t.untyped_storage()
                    if storage.data_ptr() not in seen:
                        seen.add(storage.data_ptr())
                        fixed += int(storage.nbytes())
            for name, entry in value._cache.items():
                if isinstance(name, tuple) and name[0] == "polars":
                    tables += sum(int(entry[3][array].untyped_storage().nbytes()) for array in _TABLES)
    counted = memory.polar_table_bytes(lattice, solver, unknowns)
    if tables != counted:
        raise RuntimeError(f"The polar tables of the device hold {tables} bytes, but the code counts {counted} bytes.")
    # One fixed set is (n, n, 3) and (n, n) values: the solve must have the sets of its kind of section points.
    sets = 2 if POINTS[case] == "weissinger" else 1
    if fixed != sets * 4 * ITEMSIZE[precision] * unknowns ** 2:
        raise RuntimeError(f"The fixed tensors hold {fixed} bytes, not {sets} sets of {unknowns} unknowns: the case "
                           f"{case} did not use its section points.")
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
        "solver": solver, "precision": precision, "kernels": kernels, "case": case, "n": int(unknowns),
        "peak_first": int(peak_first), "caches": int(caches), "fixed": int(fixed), "polar_tables": int(tables),
        "peak_warm": int(peak_warm), "peak": int(peak), "iterations": int(first.iterations),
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
        (solver, precision, kernels, points), with the points of
        :data:`POINTS`, all without the polar tables of the row; ``rows``:
        all rows in a fixed order.
    """
    peak: dict = {}
    caches: dict = {}
    warm: dict = {}
    for row in rows:
        key = (row["solver"], row["precision"], row["kernels"], POINTS[row["case"]])
        n2 = float(row["n"]) ** 2
        peak[key] = max(peak.get(key, 0.0), (row["peak"] - row["polar_tables"]) / n2)
        caches[key] = max(caches.get(key, 0.0), (row["caches"] - row["polar_tables"]) / n2)
        # The warm solve uses the tables that the lattice keeps.
        warm[key] = max(warm.get(key, 0.0), row["peak_warm"] / n2)
    order = {name: i for i, name in enumerate(CASES)}
    kernels = {name: i for i, name in enumerate(KERNELS)}
    ordered = sorted(rows, key=lambda r: (SOLVERS.index(r["solver"]), PRECISIONS.index(r["precision"]),
                                          kernels.get(r["kernels"], len(kernels)),
                                          order.get(r["case"], len(order)), r["n"]))
    return {"peak": dict(sorted(peak.items())), "caches": dict(sorted(caches.items())),
            "warm": dict(sorted(warm.items())), "rows": ordered}


def module_text(records: dict, environment: dict, date: str) -> str:
    """Return the text of the generated module ``ventorum/utils/gpu_peak_records.py``."""
    measurement = {"date": date, **environment, "sizes": sorted({r["n"] for r in records["rows"]}),
                   "kernels": sorted({r["kernels"] for r in records["rows"]}, key=KERNELS.index),
                   "cases": list(CASES), "rows": records["rows"]}
    return (
        "# Generated by validation/gpu_memory_peaks.py. Do not edit this file: run the script again.\n"
        '"""Measured device memory peaks of the GPU lifting-line solves.\n'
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
        "``polar_tables`` of each row). The PyTorch rows use the smallest chunk\n"
        "of their pair sums. :func:`ventorum.utils.validation.gpu_dense_work_bytes`\n"
        "adds its margin to the record of the kernel backend that runs the\n"
        "solve, and the polar tables of the lattice of the solve.\n"
        '"""\n'
        "\n"
        "#: Largest measured device solve peak per unknown squared [B], by (solver, precision, kernels, points),\n"
        "#: without the section polar tables. The points are ``\"weissinger\"`` when a strip uses the\n"
        "#: three-quarter-chord points in its section equation, or ``\"quarter_chord\"`` when no strip uses them.\n"
        f"PEAK_BYTES_PER_UNKNOWN2 = {pprint.pformat(records['peak'], width=100)}\n"
        "\n"
        "#: Largest measured device lattice caches per unknown squared [B], by (solver, precision, kernels, points),\n"
        "#: without the section polar tables. They are part of the solve peak.\n"
        f"CACHE_BYTES_PER_UNKNOWN2 = {pprint.pformat(records['caches'], width=100)}\n"
        "\n"
        "#: Largest measured device peak of a second solve above the caches, per unknown squared [B], by (solver,\n"
        "#: precision, kernels, points): the memory of each further case that a GPU batch computes together.\n"
        f"WARM_BYTES_PER_UNKNOWN2 = {pprint.pformat(records['warm'], width=100)}\n"
        "\n"
        "#: The measurement: date, GPU, software, device memory of a first solve outside the PyTorch allocator\n"
        "#: by kernel backend [B], unknown counts [-], cases and rows (bytes [B]).\n"
        f"MEASUREMENT = {pprint.pformat(measurement, width=100, sort_dicts=False)}\n"
    )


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
        ``term(solver, itemsize, kernels, points)``: the device term per
        unknown squared [B] of the code.
    """
    lines = [
        START,
        "<!-- Generated by validation/gpu_memory_peaks.py from ventorum/utils/gpu_peak_records.py. "
        "Do not edit: run the script again. -->",
        "",
        f"Measured on {measurement['date']} on the GPU {measurement['gpu']} (PyTorch {measurement['torch']}, "
        f"CUDA {measurement['cuda']}, NVIDIA Warp {measurement['warp']}, Python {measurement['python']}). "
        "Bytes per unknown squared [B]; n is the number of unknowns after the symmetry fold. The solve peak "
        "is the larger of the first-solve peak and the warm peak plus the caches. The fixed tensors and the "
        "polar tables are parts of the caches. The two polars have 200 points each. The PyTorch rows use the "
        "smallest chunk of their pair sums.",
        "",
        "| solver | precision | kernels | case | n | first-solve peak | caches | fixed tensors | polar tables "
        "| warm peak | solve peak |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in measurement["rows"]:
        n2 = float(row["n"]) ** 2
        lines.append(
            f"| {row['solver']} | {row['precision']} | {row['kernels']} | {_CASE_TEXT.get(row['case'], row['case'])} | "
            f"{row['n']} | {row['peak_first'] / n2:.2f} | {row['caches'] / n2:.2f} | {row['fixed'] / n2:.2f} | "
            f"{row['polar_tables'] / n2:.2f} | {row['peak_warm'] / n2:.2f} | {row['peak'] / n2:.2f} |")
    lines += [
        "",
        "The largest values over the cases and sizes, without the polar tables, and the device term of the code. The "
        "section points are those of the section equations of the lattice. The code adds the polar tables of the "
        "lattice of each solve.",
        "",
        "| solver | precision | kernels | section points | largest solve peak | largest caches | largest warm peak "
        "| device term of the code |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, value in peak.items():
        solver, precision, kernels, points = key
        lines.append(f"| {solver} | {precision} | {kernels} | {_POINTS_TEXT[points]} | {value:.2f} | "
                     f"{caches[key]:.2f} | {warm[key]:.2f} | {term(solver, ITEMSIZE[precision], kernels, points)} |")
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


def _code_term(solver: str, itemsize: int, kernels: str, points: str) -> int:
    """Return the device term per unknown squared [B] of :func:`ventorum.utils.validation.gpu_bytes_per_unknown2`."""
    from ventorum.utils.validation import gpu_bytes_per_unknown2

    return int(gpu_bytes_per_unknown2(solver, itemsize, kernels, section_points=points == "weissinger"))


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


def measure(sizes, kernels=KERNELS, say=_say) -> tuple[dict, dict]:
    """Measure all rows in fresh processes; return the records and the environment.

    The environment has the software and the GPU of the child processes, and
    the memory outside the PyTorch allocator by kernel backend [B].
    """
    rows, environment = [], None
    for solver in SOLVERS:
        for precision in PRECISIONS:
            for backend in kernels:
                for case in CASES:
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
    say(f"{solver:9s} {precision} {kernels:5s} {case:12s} n={row['n']:5d}: first {row['peak_first'] / n2:7.2f}, "
        f"caches {row['caches'] / n2:6.2f}, warm {row['peak_warm'] / n2:7.2f}, "
        f"solve peak {row['peak'] / n2:7.2f} B/n^2 ({row['iterations']} iterations)")
    return row


def main(argv=None) -> int:
    """Run the script; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="measure and compare; change no file")
    parser.add_argument("--doc-only", action="store_true", help="write the documentation block from the module")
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
        records, environment = measure(args.sizes, args.kernels)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        print(str(exc), flush=True)
        return 1
    date = datetime.date.today().isoformat()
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
    for (solver, precision, kernels, points), value in records["peak"].items():
        print(f"{solver:9s} {precision} {kernels:5s} {points:13s}: largest solve peak {value:.2f} B/n^2, device term "
              f"{_code_term(solver, ITEMSIZE[precision], kernels, points)} B/n^2", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
