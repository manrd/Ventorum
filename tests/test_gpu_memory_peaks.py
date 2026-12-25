"""The measured device peaks of the GPU lattice solvers and their script.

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
KINDS = {"linear": ("weissinger", "quarter_chord"), "nonlinear": ("weissinger", "quarter_chord"),
         "vlm": ("lattice", "section_check")}
KEYS = [(solver, precision, kernels, kind) for solver in script.SOLVERS for precision in script.PRECISIONS
        for kernels in script.KERNELS for kind in KINDS[solver]]
# Values per unknown squared of the fixed tensors: one set (n, n, 3) and (n, n), and a second one with section points.
# The vortex lattice has only the part (n, n), and also the one of the folded unknowns with the section check.
FIXED_VALUES = {"weissinger": 8, "quarter_chord": 4, "lattice": 1, "section_check": 1.25}


def _key(row):
    """Return the (solver, precision, kernels, kind) key of the record of one row."""
    return row["solver"], row["precision"], row["kernels"], script.record_kind(row["solver"], row["case"])


def _rows(key):
    """Return the measured rows of one (solver, precision, kernels, kind) record."""
    return [r for r in records.MEASUREMENT["rows"] if _key(r) == key]


def _term(row):
    """Return the device terms of the code for one row, without its polar tables [B]: the solve and the loads."""
    solver, precision, kernels, kind = _key(row)
    n2, itemsize = row["n"] ** 2, script.ITEMSIZE[precision]
    solve = validation.gpu_bytes_per_unknown2(solver, itemsize, kernels, section_points=kind == "weissinger",
                                              section_check=kind == "section_check")
    if solver != "vlm":
        return solve * n2, 0
    caches = records.CACHE_BYTES_PER_UNKNOWN2[(solver, precision, kernels, kind)]
    return solve * n2, validation._load_term(caches, row["load_points"] / n2) * n2


def test_records_cover_every_solver_precision_backend_case_and_size():
    """Each solver, precision and kernel backend has one row for every case and size."""
    assert set(records.PEAK_BYTES_PER_UNKNOWN2) == set(KEYS) == set(records.CACHE_BYTES_PER_UNKNOWN2)
    assert set(records.WARM_BYTES_PER_UNKNOWN2) == set(KEYS)
    assert records.MEASUREMENT["cases"] == {solver: list(cases) for solver, cases in script.CASES.items()}
    assert tuple(script.CASES) == script.SOLVERS == tuple(KINDS)
    assert records.MEASUREMENT["kernels"] == list(script.KERNELS)
    assert records.MEASUREMENT["sizes"] == list(script.SIZES)
    for key in KEYS:
        assert sorted((r["case"], r["n"]) for r in _rows(key)) == sorted(
            (case, n) for case in script.CASES[key[0]] if script.record_kind(key[0], case) == key[3]
            for n in script.SIZES)


def test_records_follow_their_rows():
    """The records are the largest solve peak, caches and warm peak of their rows, without the tables and load points.

    Each row has its solve peak as the larger of the first-solve peak and
    the warm peak plus the caches; the fixed velocity tensors, the polar
    tables and the load points are parts of the caches; the nonlinear rows
    took Newton steps.
    """
    for key in KEYS:
        rows = [(r, r["polar_tables"] + r["load_points"], float(r["n"]) ** 2) for r in _rows(key)]
        assert records.PEAK_BYTES_PER_UNKNOWN2[key] == max((r["peak"] - apart) / n2 for r, apart, n2 in rows)
        assert records.CACHE_BYTES_PER_UNKNOWN2[key] == max((r["caches"] - apart) / n2 for r, apart, n2 in rows)
        assert records.WARM_BYTES_PER_UNKNOWN2[key] == max(r["peak_warm"] / n2 for r, _, n2 in rows)
        for r, apart, n2 in rows:
            assert r["peak"] == max(r["peak_first"], r["peak_warm"] + r["caches"])
            assert 0 < r["fixed"] + apart <= r["caches"] < r["peak_first"]
            assert r["fixed"] == FIXED_VALUES[key[3]] * script.ITEMSIZE[r["precision"]] * n2
            assert r["solver"] != "nonlinear" or r["iterations"] >= 1
            # The velocities at the load points: with the section check, n is the number of panels of both halves.
            unknowns = r["n"] // 2 if key[3] == "section_check" else r["n"]
            kept = validation.vlm_fixed_points_bytes(unknowns, point_sets=5 if r["case"] == "hinge" else 3)
            assert r["load_points"] == (kept if r["solver"] == "vlm" else 0)
    rows = records.MEASUREMENT["rows"]
    assert script.summarize(rows) == {
        "peak": records.PEAK_BYTES_PER_UNKNOWN2, "caches": records.CACHE_BYTES_PER_UNKNOWN2,
        "warm": records.WARM_BYTES_PER_UNKNOWN2, "rows": rows}


def test_polar_tables_of_the_rows():
    """The polar tables of a row have one row per distinct polar, twice for the nonlinear lifting line, else once.

    One polar gives one row of 81 points. Two polars (200 points each) give
    a blended polar on each strip: about one row per strip of the half wing.
    """
    def size(count, points):
        return count * (8 * points + 128 * (points - 1))

    for r in records.MEASUREMENT["rows"]:
        sets = 2 if r["solver"] == "nonlinear" else 1
        if r["case"] == "two_polars":
            assert sets * size(0.95 * r["n"], 200) < r["polar_tables"] <= sets * size(r["n"], 200)
        else:
            assert r["polar_tables"] == sets * size(1, 81)


def test_device_term_covers_every_measured_solve_peak():
    """The device term of a kernel backend, with the polar tables of the row, is above the peaks of each of its rows.

    The first solve of a vortex lattice makes the load points after its
    matrices are free, so the larger term of the two steps counts. The
    second solve needs its matrices next to the load points, but the lattice
    holds these already.
    """
    for r in records.MEASUREMENT["rows"]:
        solve, loads = _term(r)
        assert r["peak_first"] < max(solve, loads) + r["polar_tables"]
        assert r["peak"] - r["load_points"] < solve + r["polar_tables"]
        # The tables of two polars are above the margin: the term without them is too small on some rows.
        assert r["case"] == "two_polars" or r["peak"] - r["load_points"] < solve
    assert any(r["peak"] > _term(r)[0] for r in records.MEASUREMENT["rows"] if r["case"] == "two_polars")


def test_vortex_lattice_term_is_close_to_the_first_solve():
    """The term of a vortex lattice is at most 10 % above the largest first-solve peak of its rows with load points.

    Below the size limit of the load points these are most of the memory of
    a solve. Before the change the term counted only two matrices.
    """
    for precision in script.PRECISIONS:
        for kernels in script.KERNELS:
            for case in ("free_air", "swept_ground", "hinge"):
                rows = [r for r in _rows(("vlm", precision, kernels, "lattice")) if r["case"] == case and r["load_points"]]
                largest = max(r["peak_first"] / r["n"] ** 2 for r in rows)
                terms = {max(_term(r)) / r["n"] ** 2 for r in rows}
                assert len(terms) == 1 and largest < terms.pop() < 1.10 * largest
                assert largest > 4 * 2 * script.ITEMSIZE[precision]


def test_device_term_without_section_points_is_close_to_its_own_peak():
    """A lattice without section points has its own record: its term is not more than 10 % above the largest peak.

    It has one fixed set less (four values per unknown squared), and the
    nonlinear solve makes no second velocity tensor. The term with section
    points would refuse cases that fit. The PyTorch kernels need more than
    the peak of their tensors: their term is the one with section points
    less the fixed set when that is larger.
    """
    for solver, precision, kernels, kind in KEYS:
        if kind != "quarter_chord":
            continue
        itemsize = script.ITEMSIZE[precision]
        term = validation.gpu_bytes_per_unknown2(solver, itemsize, kernels, section_points=False)
        largest = max(r["peak"] / r["n"] ** 2 for r in _rows((solver, precision, kernels, kind)))
        less = validation.gpu_bytes_per_unknown2(solver, itemsize, kernels) - 4 * itemsize
        assert largest < term <= less
        assert term < 1.10 * largest or (kernels == "torch" and term == less)


def test_peak_per_unknown_squared_falls_with_the_size():
    """The largest value without the tables and load points is at the smallest size, so it bounds the larger systems."""
    for key in KEYS:
        for case in script.CASES[key[0]]:
            values = [(r["peak"] - r["polar_tables"] - r["load_points"]) / r["n"] ** 2
                      for r in sorted(_rows(key), key=lambda r: r["n"]) if r["case"] == case]
            assert len(values) == (3 if script.record_kind(key[0], case) == key[3] else 0)
            assert values == sorted(values, reverse=True)


def test_user_guide_shows_the_records_of_the_module():
    """The block of the user guide is the one that the script writes from the module and the code."""
    text = script.DOC.read_text(encoding="utf-8")
    assert script.replace_block(text, script.module_doc_block()) == text
    block = text[text.index(script.START):text.index(script.END)]
    names = {"weissinger": "three-quarter-chord points", "quarter_chord": "quarter-chord points",
             "lattice": "all other cases", "section_check": "fixed control points in ground effect"}
    for key in KEYS:
        solver, precision, kernels, kind = key
        itemsize = script.ITEMSIZE[precision]
        term = validation.gpu_bytes_per_unknown2(solver, itemsize, kernels, section_points=kind == "weissinger",
                                                 section_check=kind == "section_check")
        peak, caches = records.PEAK_BYTES_PER_UNKNOWN2[key], records.CACHE_BYTES_PER_UNKNOWN2[key]
        warm = records.WARM_BYTES_PER_UNKNOWN2[key]
        loads = "-"
        if solver == "vlm":
            loads = validation._load_term(caches, 72 if kind == "lattice" else 18)
        if kind == "lattice":
            # The term of a solve below the size limit of the load points is the one of the loads.
            assert loads > term
            assert validation.gpu_dense_work_bytes(2000, "vlm", itemsize=itemsize, kernels=kernels) == loads * 2000**2
        assert (f"| {solver} | {precision} | {kernels} | {names[kind]} | {peak:.2f} | {caches:.2f} | {warm:.2f} | "
                f"{term} | {loads} |" in block)


def test_generated_module_is_the_text_of_the_script():
    """The generated module is the text that the script writes for its records."""
    environment = {k: records.MEASUREMENT[k] for k in ("gpu", "torch", "cuda", "warp", "python", "outside_allocator")}
    summary = script.summarize(records.MEASUREMENT["rows"])
    text = script.module_text(summary, environment, records.MEASUREMENT["date"])
    assert text == (ROOT / "ventorum" / "utils" / "gpu_peak_records.py").read_text(encoding="utf-8")


def _row(solver, precision, case, n, first, caches, fixed, warm, iterations=2, kernels="warp", tables=0, points=0):
    return {"solver": solver, "precision": precision, "kernels": kernels, "case": case, "n": n, "peak_first": first,
            "caches": caches, "fixed": fixed, "polar_tables": tables, "load_points": points, "peak_warm": warm,
            "peak": max(first, warm + caches), "iterations": iterations}


def test_summarize_takes_the_largest_value_per_unknown_squared():
    """The record is the largest solve peak per unknown squared over sizes and cases, per kernel backend.

    The polar tables and the load points of a row are not in the record. A
    row without section points has its own record, and so has a vortex
    lattice with fixed control points in ground effect.
    """
    rows = [
        _row("vlm", "float32", "section_check", 1000, 40 * 10**6, 24 * 10**6, 5 * 10**6, 25 * 10**6, points=18 * 10**6),
        _row("vlm", "float32", "hinge", 1000, 126 * 10**6, 125 * 10**6, 4 * 10**6, 8 * 10**6, points=120 * 10**6),
        _row("vlm", "float32", "free_air", 1000, 80 * 10**6, 78 * 10**6, 4 * 10**6, 9 * 10**6, points=72 * 10**6),
        _row("nonlinear", "float32", "swept_ground", 2000, 300 * 10**6, 70 * 10**6, 64 * 10**6, 220 * 10**6),
        _row("linear", "float32", "swept_ground", 1000, 80 * 10**6, 33 * 10**6, 32 * 10**6, 50 * 10**6, kernels="torch"),
        _row("linear", "float32", "swept_ground", 1000, 70 * 10**6, 33 * 10**6, 32 * 10**6, 36 * 10**6),
        _row("linear", "float32", "free_air", 1000, 60 * 10**6, 16 * 10**6, 16 * 10**6, 45 * 10**6),
        _row("linear", "float32", "two_polars", 1000, 95 * 10**6, 60 * 10**6, 32 * 10**6, 36 * 10**6, tables=27 * 10**6),
        _row("linear", "float32", "quarter_chord", 1000, 44 * 10**6, 17 * 10**6, 16 * 10**6, 25 * 10**6),
    ]
    summary = script.summarize(rows)
    assert summary["peak"] == {
        ("linear", "float32", "torch", "weissinger"): 83.0, ("linear", "float32", "warp", "weissinger"): 70.0,
        ("linear", "float32", "warp", "quarter_chord"): 44.0, ("nonlinear", "float32", "warp", "weissinger"): 75.0,
        ("vlm", "float32", "warp", "lattice"): 15.0, ("vlm", "float32", "warp", "section_check"): 31.0}
    assert summary["caches"] == {
        ("linear", "float32", "torch", "weissinger"): 33.0, ("linear", "float32", "warp", "weissinger"): 33.0,
        ("linear", "float32", "warp", "quarter_chord"): 17.0, ("nonlinear", "float32", "warp", "weissinger"): 17.5,
        ("vlm", "float32", "warp", "lattice"): 6.0, ("vlm", "float32", "warp", "section_check"): 6.0}
    assert summary["warm"] == {
        ("linear", "float32", "torch", "weissinger"): 50.0, ("linear", "float32", "warp", "weissinger"): 45.0,
        ("linear", "float32", "warp", "quarter_chord"): 25.0, ("nonlinear", "float32", "warp", "weissinger"): 55.0,
        ("vlm", "float32", "warp", "lattice"): 9.0, ("vlm", "float32", "warp", "section_check"): 25.0}
    assert [(r["solver"], r["kernels"], r["case"]) for r in summary["rows"]] == [
        ("linear", "warp", "free_air"), ("linear", "warp", "swept_ground"), ("linear", "warp", "two_polars"),
        ("linear", "warp", "quarter_chord"), ("linear", "torch", "swept_ground"), ("nonlinear", "warp", "swept_ground"),
        ("vlm", "warp", "free_air"), ("vlm", "warp", "hinge"), ("vlm", "warp", "section_check")]


def test_a_run_for_one_solver_keeps_the_rows_of_the_others(monkeypatch):
    """The rows of the solvers that a run does not measure stay with their date, for the same GPU and software only."""
    kept = [_row("linear", "float32", "free_air", 1000, 60 * 10**6, 33 * 10**6, 32 * 10**6, 25 * 10**6),
            _row("vlm", "float32", "free_air", 1000, 70 * 10**6, 60 * 10**6, 4 * 10**6, 9 * 10**6)]
    environment = {"gpu": "A GPU", "torch": "2.0", "cuda": "12.0", "warp": "1.0", "python": "3.12"}
    old = {**environment, "date": {"linear": "2026-01-01", "nonlinear": "2026-01-01", "vlm": "2026-01-02"}, "rows": kept}
    monkeypatch.setattr(records, "MEASUREMENT", old)
    new = script.summarize([_row("vlm", "float32", "free_air", 1000, 80 * 10**6, 78 * 10**6, 4 * 10**6, 9 * 10**6)])
    merged, date = script.with_kept_rows(new, environment, ["vlm"], "2026-02-03")
    assert merged == script.summarize([kept[0], *new["rows"]])
    assert date == {"linear": "2026-01-01", "nonlinear": "2026-01-01", "vlm": "2026-02-03"}
    assert script._date_text(date) == "2026-01-01 (linear, nonlinear) and 2026-02-03 (vlm)"
    assert script.with_kept_rows(new, environment, script.SOLVERS, "2026-02-03") == (
        new, dict.fromkeys(script.SOLVERS, "2026-02-03"))
    assert script._date_text(dict.fromkeys(script.SOLVERS, "2026-02-03")) == "2026-02-03"
    with pytest.raises(RuntimeError, match="torch 2.0: measure all solvers"):
        script.with_kept_rows(new, {**environment, "torch": "2.1"}, ["vlm"], "2026-02-03")


def test_module_text_is_valid_python_with_the_records():
    """The text of the generated module gives back the records and the measurement."""
    rows = [_row("linear", "float64", "free_air", 1000, 120 * 10**6, 33 * 10**6, 32 * 10**6, 80 * 10**6)]
    summary = script.summarize(rows)
    environment = {"gpu": "A GPU", "torch": "2.0", "cuda": "12.0", "warp": "1.0", "python": "3.12"}
    namespace: dict = {}
    text = script.module_text(summary, environment, {"linear": "2026-01-01"})
    exec(compile(text, "gpu_peak_records", "exec"), namespace)
    assert namespace["MEASUREMENT"]["date"] == {"linear": "2026-01-01"}
    assert namespace["PEAK_BYTES_PER_UNKNOWN2"] == {("linear", "float64", "warp", "weissinger"): 120.0}
    assert namespace["CACHE_BYTES_PER_UNKNOWN2"] == {("linear", "float64", "warp", "weissinger"): 33.0}
    assert namespace["WARM_BYTES_PER_UNKNOWN2"] == {("linear", "float64", "warp", "weissinger"): 80.0}
    assert namespace["MEASUREMENT"]["rows"] == summary["rows"]
    assert namespace["MEASUREMENT"]["sizes"] == [1000] and namespace["MEASUREMENT"]["gpu"] == "A GPU"
    assert namespace["MEASUREMENT"]["kernels"] == ["warp"]


def test_memory_outside_the_allocator_is_in_the_records_and_the_guide(monkeypatch):
    """The records have the memory of a first solve that the PyTorch allocator does not count; the guide gives it.

    The script takes the median of new processes: another process that takes
    device memory at the same time changes one value.
    """
    outside = records.MEASUREMENT["outside_allocator"]
    assert list(outside) == list(script.KERNELS) and all(0 < value < 2**29 for value in outside.values())
    text = script.DOC.read_text(encoding="utf-8")
    block = text[text.index(script.START):text.index(script.END)]
    table = block[block.index("| kernels | device memory outside the PyTorch allocator [MiB] |"):]
    for kernels, value in outside.items():
        assert f"| {kernels} | {value / 2**20:.1f} |" in table
    calls = []
    values = iter([50, 900, 52])

    def child(arguments, what):
        calls.append(arguments)
        return {"outside": next(values) * 2**20}

    monkeypatch.setattr(script, "_child", child)
    lines = []
    assert script._outside_allocator("torch", lines.append) == 52 * 2**20
    assert calls == [["--child-outside", "torch"]] * 3
    assert lines == ["outside the PyTorch allocator, torch: 50.0, 900.0, 52.0 MiB"]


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
@pytest.mark.parametrize("solver, case", [("nonlinear", "swept_ground"), ("nonlinear", "two_polars"),
                                          ("nonlinear", "quarter_chord"), ("vlm", "hinge"), ("vlm", "section_check")])
def test_one_row_measured_again_stays_below_the_device_term(solver, case, kernels):
    """A new measurement of one row (new process) stays below the device term of the code.

    With the software and the GPU of the records, the row is the same as the
    recorded row (the allocator counts are deterministic). The process of the
    script stops when the polar tables or the load points on the GPU do not
    have the size that the code counts.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    row = script._run_child(solver, "float32", 2000, case, kernels)
    environment = row.pop("environment")
    row.pop("ventorum")
    solve, loads = _term(row)
    assert row["peak"] - row["load_points"] < solve + row["polar_tables"]
    assert row["peak_first"] < max(solve, loads) + row["polar_tables"]
    if all(environment[k] == records.MEASUREMENT[k] for k in environment):
        assert [r for r in _rows(_key(row)) if (r["case"], r["n"]) == (case, 2000)] == [row]


_AT_THE_LIMIT = r"""
import dataclasses
import json
import sys

import torch

from ventorum import gpu
from ventorum.gpu import pipeline
from ventorum.panel3d import gpu as panel_gpu
from ventorum.solvers.factory import make_solver
from ventorum.solvers.lattice_base import _memory_ground, _unknown_count
from ventorum.utils import validation
from validation.gpu_memory_peaks import case_model, case_settings

solver, kernels, case = sys.argv[1:4]
n, cases, slack, check = (int(value) for value in sys.argv[4:8])
gpu.set_device("gpu")
gpu.set_precision("float32")
gpu.set_kernel_backend(kernels)
aircraft, condition = case_model(case)
ref_point = aircraft.moment_reference()
slv = make_solver(solver)


def build(n_panels):
    settings = case_settings(case, solver, n_panels)
    return settings, slv.build(aircraft, settings, condition, None, ref_point)


def solve(settings, lattice):
    refs = aircraft.S_ref, aircraft.b_ref, aircraft.c_ref
    if cases == 1:
        return slv.solve_lattice(lattice, condition, settings, *refs, ref_point=ref_point)
    conditions = [dataclasses.replace(condition, alpha=0.02 + 0.004 * i) for i in range(cases)]
    return slv.solve_batch(lattice, conditions, settings, *refs, ref_point=ref_point, continuation=False)[-1]


# A small solve loads the CUDA context, the kernels and the linear algebra first.
solve(*build(64))
gpu.release()
# This process gets the device term and *slack* MiB: a hard limit of its PyTorch allocator,
# which is also the free memory that the checks and the kernels read. The test does not
# fill the GPU, because other processes can use it.
model = build(n)
ground = _memory_ground(model[1], condition, None, ref_point)
need = validation.gpu_dense_work_bytes(_unknown_count(model[1], condition, ground, model[0]), solver, itemsize=4,
                                       lattice=model[1], cases=cases, condition=condition, ground=ground)
need += slack * 2**20
if not check:
    validation.gpu_dense_work_bytes = lambda *args, **kwargs: 0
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
result = solve(*model)
print(json.dumps({"device": result.details["dispatch"]["device"], "errors": errors}))
"""


def _solve_at_the_limit(solver, kernels, case, n, cases=1, slack=8, check=True):
    """Solve in a new process with the device term and *slack* MiB as free memory; return the device and the GPU errors.

    Without *check* the solve does not compare the device term with the free memory.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    proc = subprocess.run([sys.executable, "-c", _AT_THE_LIMIT, solver, kernels, case, str(n), str(cases), str(slack),
                           str(int(check))], capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=900)
    assert proc.returncode == 0, proc.stderr[-3000:]
    # The linear algebra library of PyTorch can print its own lines.
    data = json.loads([line for line in proc.stdout.splitlines() if line.startswith("{")][-1])
    if "skip" in data:
        pytest.skip(data["skip"])
    return data


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("kernels", script.KERNELS)
@pytest.mark.parametrize("solver, n, cases", [("nonlinear", 1500, 5), ("linear", 1500, 9), ("vlm", 3600, 3)])
def test_a_batch_that_just_passes_the_check_fits_in_the_device_memory(solver, n, cases, kernels):
    """With only the device term of a batch as free memory, the batch runs on the GPU at the first try.

    The nonlinear batch holds its five cases together. The linear batch
    works in chunks (four cases each at this size). The vortex lattice of
    this size keeps no velocities at the load points, so the matrices of its
    three cases give the term. Before the change the check counted one case,
    and such a batch ran out of memory. The PyTorch
    kernels copy the matrices of several cases to float64 in one block. The
    allocator cannot always place this block in the free parts of its
    segments: the kernels then take fewer cases per block.
    """
    assert _solve_at_the_limit(solver, kernels, "swept_ground", n, cases) == {"device": "gpu", "errors": []}


@pytest.mark.gpu
@pytest.mark.slow
def test_pytorch_kernels_take_smaller_blocks_when_the_memory_is_short():
    """A batch that has 60 MiB less than its device term still runs at the first try with the PyTorch kernels.

    Their float64 copy of the matrices of several cases is the largest
    request of the solve. Before the change it failed here, also on a GPU
    with much more memory when the free parts of the allocator were small.
    The kernels now halve the number of cases of the copy.
    """
    assert _solve_at_the_limit("nonlinear", "torch", "swept_ground", 1500, 5, slack=-60, check=False) == {
        "device": "gpu", "errors": []}


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("kernels", script.KERNELS)
@pytest.mark.parametrize("solver, case", [
    *((solver, case) for solver in ("linear", "nonlinear") for case in ("swept_ground", "two_polars", "quarter_chord")),
    ("vlm", "swept_ground"), ("vlm", "section_check")])
def test_a_solve_that_just_passes_the_check_fits_in_the_device_memory(case, solver, kernels):
    """With only the device term as free memory, a first solve runs on the GPU at the first try.

    A new process limits its own allocator to the term, so an estimate below
    the real need gives an out-of-memory error here. On Windows the driver
    alone does not: it can use system memory. A wing with two section polars
    has polar tables on each strip, which the term counts besides the record.
    A lattice without section points has a smaller term. The term of the
    vortex lattice counts its velocities at the load points, or the float64
    system of all panels with fixed control points in ground effect.
    """
    # With 3000 unknowns the margin of the term is larger than the unused parts of the allocator segments. On a
    # smaller mesh these parts can be larger than the margin (see the user guide).
    assert _solve_at_the_limit(solver, kernels, case, 3000) == {"device": "gpu", "errors": []}
