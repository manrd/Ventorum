"""The measured device peaks of the GPU lifting line and their script.

``validation/gpu_memory_peaks.py`` measures the device peaks on a GPU and
writes ``ventorum/utils/gpu_peak_records.py`` and a block of the user guide.
The CPU tests check that the records follow their rows, that the guide shows
the records of the module, and the pure functions of the script. The GPU test
measures one row again in a new process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from validation import gpu_memory_peaks as script
from ventorum import gpu
from ventorum.utils import gpu_peak_records as records
from ventorum.utils import validation

ROOT = Path(__file__).resolve().parents[1]
KEYS = [(solver, precision, kernels) for solver in script.SOLVERS for precision in script.PRECISIONS
        for kernels in script.KERNELS]


def _rows(key):
    """Return the measured rows of one (solver, precision, kernels) record."""
    return [r for r in records.MEASUREMENT["rows"] if (r["solver"], r["precision"], r["kernels"]) == key]


def test_records_cover_every_solver_precision_backend_case_and_size():
    """Each solver, precision and kernel backend has one row for every case and size."""
    assert set(records.PEAK_BYTES_PER_UNKNOWN2) == set(KEYS) == set(records.CACHE_BYTES_PER_UNKNOWN2)
    assert records.MEASUREMENT["cases"] == list(script.CASES)
    assert records.MEASUREMENT["kernels"] == list(script.KERNELS)
    assert records.MEASUREMENT["sizes"] == list(script.SIZES)
    for key in KEYS:
        assert sorted((r["case"], r["n"]) for r in _rows(key)) == sorted(
            (case, n) for case in script.CASES for n in script.SIZES)


def test_records_follow_their_rows():
    """The records are the largest solve peak and caches per unknown squared of their rows.

    Each row has its solve peak as the larger of the first-solve peak and
    the warm peak plus the caches; the fixed velocity tensors are part of the
    caches; the nonlinear rows took Newton steps.
    """
    for key in KEYS:
        assert records.PEAK_BYTES_PER_UNKNOWN2[key] == max(r["peak"] / float(r["n"]) ** 2 for r in _rows(key))
        assert records.CACHE_BYTES_PER_UNKNOWN2[key] == max(r["caches"] / float(r["n"]) ** 2 for r in _rows(key))
        for r in _rows(key):
            assert r["peak"] == max(r["peak_first"], r["peak_warm"] + r["caches"])
            assert 0 < r["fixed"] <= r["caches"] < r["peak_first"]
            # Two fixed sets (n, n, 3) and (n, n) in the solve precision (section points).
            assert r["fixed"] == 8 * script.ITEMSIZE[r["precision"]] * r["n"] ** 2
            assert r["solver"] == "linear" or r["iterations"] >= 1
    rows = records.MEASUREMENT["rows"]
    assert script.summarize(rows) == {"peak": records.PEAK_BYTES_PER_UNKNOWN2,
                                      "caches": records.CACHE_BYTES_PER_UNKNOWN2, "rows": rows}


def test_device_term_covers_every_measured_solve_peak():
    """The device term of a kernel backend is above the solve peak of each of its rows."""
    for r in records.MEASUREMENT["rows"]:
        term = validation.gpu_dense_work_bytes(r["n"], r["solver"], itemsize=script.ITEMSIZE[r["precision"]],
                                               kernels=r["kernels"])
        assert r["peak"] < term


def test_peak_per_unknown_squared_falls_with_the_size():
    """The largest value is at the smallest size, so the record bounds the larger systems."""
    for key in KEYS:
        for case in script.CASES:
            values = [r["peak"] / r["n"] ** 2 for r in sorted(_rows(key), key=lambda r: r["n"]) if r["case"] == case]
            assert values == sorted(values, reverse=True)


def test_user_guide_shows_the_records_of_the_module():
    """The block of the user guide is the one that the script writes from the module and the code."""
    text = script.DOC.read_text(encoding="utf-8")
    assert script.replace_block(text, script.module_doc_block()) == text
    block = text[text.index(script.START):text.index(script.END)]
    for solver, precision, kernels in KEYS:
        term = validation.gpu_bytes_per_unknown2(solver, script.ITEMSIZE[precision], kernels)
        peak = records.PEAK_BYTES_PER_UNKNOWN2[(solver, precision, kernels)]
        caches = records.CACHE_BYTES_PER_UNKNOWN2[(solver, precision, kernels)]
        assert f"| {solver} | {precision} | {kernels} | {peak:.2f} | {caches:.2f} | {term} |" in block


def test_generated_module_is_the_text_of_the_script():
    """The generated module is the text that the script writes for its records."""
    environment = {k: records.MEASUREMENT[k] for k in ("gpu", "torch", "cuda", "warp", "python")}
    summary = script.summarize(records.MEASUREMENT["rows"])
    text = script.module_text(summary, environment, records.MEASUREMENT["date"])
    assert text == (ROOT / "ventorum" / "utils" / "gpu_peak_records.py").read_text(encoding="utf-8")


def _row(solver, precision, case, n, first, caches, fixed, warm, iterations=2, kernels="warp"):
    return {"solver": solver, "precision": precision, "kernels": kernels, "case": case, "n": n, "peak_first": first,
            "caches": caches, "fixed": fixed, "peak_warm": warm, "peak": max(first, warm + caches),
            "iterations": iterations}


def test_summarize_takes_the_largest_value_per_unknown_squared():
    """The record is the largest solve peak per unknown squared over sizes and cases, per kernel backend."""
    rows = [
        _row("nonlinear", "float32", "swept_ground", 2000, 300 * 10**6, 70 * 10**6, 64 * 10**6, 220 * 10**6),
        _row("linear", "float32", "swept_ground", 1000, 80 * 10**6, 33 * 10**6, 32 * 10**6, 50 * 10**6, kernels="torch"),
        _row("linear", "float32", "swept_ground", 1000, 70 * 10**6, 33 * 10**6, 32 * 10**6, 36 * 10**6),
        _row("linear", "float32", "free_air", 1000, 60 * 10**6, 16 * 10**6, 16 * 10**6, 45 * 10**6),
    ]
    summary = script.summarize(rows)
    assert summary["peak"] == {("linear", "float32", "torch"): 83.0, ("linear", "float32", "warp"): 70.0,
                               ("nonlinear", "float32", "warp"): 75.0}
    assert summary["caches"] == {("linear", "float32", "torch"): 33.0, ("linear", "float32", "warp"): 33.0,
                                 ("nonlinear", "float32", "warp"): 17.5}
    assert [(r["solver"], r["kernels"], r["case"]) for r in summary["rows"]] == [
        ("linear", "warp", "free_air"), ("linear", "warp", "swept_ground"), ("linear", "torch", "swept_ground"),
        ("nonlinear", "warp", "swept_ground")]


def test_module_text_is_valid_python_with_the_records():
    """The text of the generated module gives back the records and the measurement."""
    rows = [_row("linear", "float64", "free_air", 1000, 120 * 10**6, 33 * 10**6, 32 * 10**6, 80 * 10**6)]
    summary = script.summarize(rows)
    environment = {"gpu": "A GPU", "torch": "2.0", "cuda": "12.0", "warp": "1.0", "python": "3.12"}
    namespace: dict = {}
    exec(compile(script.module_text(summary, environment, "2026-01-01"), "gpu_peak_records", "exec"), namespace)
    assert namespace["PEAK_BYTES_PER_UNKNOWN2"] == {("linear", "float64", "warp"): 120.0}
    assert namespace["CACHE_BYTES_PER_UNKNOWN2"] == {("linear", "float64", "warp"): 33.0}
    assert namespace["MEASUREMENT"]["rows"] == summary["rows"]
    assert namespace["MEASUREMENT"]["sizes"] == [1000] and namespace["MEASUREMENT"]["gpu"] == "A GPU"
    assert namespace["MEASUREMENT"]["kernels"] == ["warp"]


def test_replace_block_needs_one_ordered_pair_of_markers():
    text = f"a\n{script.START}\nold\n{script.END}\nb\n"
    assert script.replace_block(text, f"{script.START}\nnew\n{script.END}") == f"a\n{script.START}\nnew\n{script.END}\nb\n"
    for bad in ("no markers", f"{script.END}\n{script.START}", f"{script.START}{script.START}{script.END}"):
        with pytest.raises(ValueError, match="markers"):
            script.replace_block(bad, "x")


def test_main_without_a_gpu_stops(monkeypatch, capsys):
    """Without a usable GPU the measurement stops with exit code 2 and changes no file."""
    before = script.MODULE.read_text(encoding="utf-8"), script.DOC.read_text(encoding="utf-8")
    monkeypatch.setattr(gpu, "available", lambda: False)
    monkeypatch.setattr(gpu, "unavailable_reason", lambda: "no GPU in this test")
    assert script.main([]) == 2
    assert "no GPU in this test" in capsys.readouterr().out
    assert (script.MODULE.read_text(encoding="utf-8"), script.DOC.read_text(encoding="utf-8")) == before


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("kernels", script.KERNELS)
def test_one_row_measured_again_stays_below_the_device_term(kernels):
    """A new measurement of one row (new process) stays below the device term of the code.

    With the software and the GPU of the records, the row is the same as the
    recorded row (the allocator counts are deterministic).
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    row = script._run_child("nonlinear", "float32", 2000, "swept_ground", kernels)
    environment = row.pop("environment")
    row.pop("ventorum")
    assert row["peak"] < validation.gpu_dense_work_bytes(row["n"], "nonlinear", itemsize=4, kernels=kernels)
    if all(environment[k] == records.MEASUREMENT[k] for k in environment):
        assert [r for r in _rows(("nonlinear", "float32", kernels))
                if (r["case"], r["n"]) == ("swept_ground", 2000)] == [row]


_AT_THE_LIMIT = r"""
import json
import sys

import numpy as np
import torch

import ventorum as vt
from ventorum import gpu
from ventorum.gpu import pipeline
from ventorum.panel3d import gpu as panel_gpu
from ventorum.solvers.factory import make_solver
from ventorum.utils import validation
from validation.gpu_memory_peaks import _polar

solver, kernels, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
gpu.set_device("gpu")
gpu.set_precision("float32")
gpu.set_kernel_backend(kernels)
polar = _polar()
wing = vt.LiftingSurface(semi_span=8.0, sweep_le=np.radians(30.0), sections=[
    vt.WingSection(0.0, 1.2, airfoil=polar), vt.WingSection(1.0, 0.6, airfoil=polar)])
aircraft = vt.Aircraft(surfaces=[wing])
aircraft.compute_reference_values()
ref_point = aircraft.moment_reference()
condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(6.0), h=2.0)
slv = make_solver(solver)


def solve(n_panels):
    settings = vt.SolverSettings(solver_type=solver, n_panels=n_panels, max_iterations=50)
    lattice = slv.build(aircraft, settings, condition, None, ref_point)
    return slv.solve_lattice(lattice, condition, settings, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref,
                             ref_point=ref_point)


# A small solve loads the CUDA context, the kernels and the linear algebra first.
solve(64)
gpu.release()
# This process gets the device term and 8 MiB: a hard limit of its PyTorch allocator,
# which is also the free memory that the checks and the kernels read. The test does not
# fill the GPU, because other processes can use it.
need = validation.gpu_dense_work_bytes(n, solver, itemsize=4) + 8 * 2**20
free = panel_gpu.free_device_bytes()
if free < need:
    print(json.dumps({"skip": f"{free / 2**20:.0f} MiB of free device memory, {need / 2**20:.0f} MiB needed"}))
    sys.exit(0)
total = torch.cuda.get_device_properties(0).total_memory
limit = torch.cuda.memory_reserved() + need
torch.cuda.set_per_process_memory_fraction(limit / total)
torch.cuda.mem_get_info = lambda device=None: (max(limit - torch.cuda.memory_reserved(), 0), total)
errors = []
real = pipeline._solve_group


def recorded(*args, **kwargs):
    try:
        return real(*args, **kwargs)
    except Exception as exc:
        errors.append(type(exc).__name__)
        raise


pipeline._solve_group = recorded
result = solve(n)
print(json.dumps({"device": result.details["dispatch"]["device"], "errors": errors}))
"""


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("kernels", script.KERNELS)
@pytest.mark.parametrize("solver", script.SOLVERS)
def test_a_solve_that_just_passes_the_check_fits_in_the_device_memory(solver, kernels):
    """With only the device term as free memory, a first solve runs on the GPU at the first try.

    A new process limits its own allocator to the term, so an estimate below
    the real need gives an out-of-memory error here. On Windows the driver
    alone does not: it can use system memory.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    proc = subprocess.run([sys.executable, "-c", _AT_THE_LIMIT, solver, kernels, "3000"], capture_output=True,
                          text=True, env=env, cwd=str(ROOT), timeout=900)
    assert proc.returncode == 0, proc.stderr[-3000:]
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    if "skip" in data:
        pytest.skip(data["skip"])
    assert data == {"device": "gpu", "errors": []}
