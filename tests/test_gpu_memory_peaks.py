"""The measured device peaks of the GPU lifting line and their script.

``validation/gpu_memory_peaks.py`` measures the device peaks on a GPU and
writes ``ventorum/utils/gpu_peak_records.py`` and a block of the user guide.
The CPU tests check that the records follow their rows, that the guide shows
the records of the module, and the pure functions of the script. The GPU test
measures one row again in a new process.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from validation import gpu_memory_peaks as script
from ventorum import gpu
from ventorum.utils import gpu_peak_records as records
from ventorum.utils import validation

ROOT = Path(__file__).resolve().parents[1]
KEYS = {(solver, precision) for solver in script.SOLVERS for precision in script.PRECISIONS}


def test_records_cover_every_solver_precision_backend_case_and_size():
    """Each solver and precision has rows for every kernel backend and case at the sizes, from 1000 unknowns."""
    rows = records.MEASUREMENT["rows"]
    assert set(records.PEAK_BYTES_PER_UNKNOWN2) == KEYS == set(records.CACHE_BYTES_PER_UNKNOWN2)
    assert records.MEASUREMENT["cases"] == list(script.CASES)
    assert records.MEASUREMENT["kernels"] == list(script.KERNELS)
    assert records.MEASUREMENT["record_kernels"] == list(script.RECORD_KERNELS) == ["warp"]
    for key in KEYS:
        mine = [r for r in rows if (r["solver"], r["precision"]) == key]
        assert {(r["kernels"], r["case"], r["n"]) for r in mine} == {
            (k, c, n) for k in script.KERNELS for c in script.CASES for n in records.MEASUREMENT["sizes"]}
        assert len(mine) == len(script.KERNELS) * len(script.CASES) * len(records.MEASUREMENT["sizes"])
        assert min(r["n"] for r in mine) >= script.SIZES[0]


def test_records_follow_their_rows():
    """The records are the largest solve peak and caches per unknown squared of the Warp rows.

    Each row has its solve peak as the larger of the first-solve peak and
    the warm peak plus the caches; the fixed velocity tensors are part of the
    caches; the nonlinear rows took Newton steps.
    """
    rows = records.MEASUREMENT["rows"]
    for key in KEYS:
        mine = [r for r in rows if (r["solver"], r["precision"]) == key and r["kernels"] == "warp"]
        assert records.PEAK_BYTES_PER_UNKNOWN2[key] == max(r["peak"] / float(r["n"]) ** 2 for r in mine)
        assert records.CACHE_BYTES_PER_UNKNOWN2[key] == max(r["caches"] / float(r["n"]) ** 2 for r in mine)
    for r in rows:
        assert r["peak"] == max(r["peak_first"], r["peak_warm"] + r["caches"])
        assert 0 < r["fixed"] <= r["caches"] < r["peak_first"] < r["free_before"]
        itemsize = script.ITEMSIZE[r["precision"]]
        # One fixed set (n, n, 3) and (n, n) in the solve precision, two with section points.
        assert r["fixed"] in (4 * itemsize * r["n"] ** 2, 8 * itemsize * r["n"] ** 2)
        if r["solver"] == "nonlinear":
            assert r["iterations"] >= 1
    assert script.summarize(rows) == {"peak": records.PEAK_BYTES_PER_UNKNOWN2,
                                      "caches": records.CACHE_BYTES_PER_UNKNOWN2, "rows": rows}


def test_device_term_covers_every_measured_solve_peak():
    """The device term covers the solve peak of every Warp row, and of every PyTorch row with its chunk budget.

    The PyTorch kernels add chunk temporaries of at most
    ``kernels_torch.MEMORY_FRACTION`` of the free device memory; their extra
    above the Warp row of the same case stays inside that fraction.
    """
    from ventorum.gpu.kernels_torch import MEMORY_FRACTION

    extra = script.torch_extra(records.MEASUREMENT["rows"])
    assert len(extra) == len([r for r in records.MEASUREMENT["rows"] if r["kernels"] == "torch"])
    for r in records.MEASUREMENT["rows"]:
        term = validation.gpu_dense_work_bytes(r["n"], r["solver"], itemsize=script.ITEMSIZE[r["precision"]])
        if r["kernels"] == "warp":
            assert r["peak"] < term
        else:
            assert extra[(r["solver"], r["precision"], r["case"], r["n"])][1] <= MEMORY_FRACTION
            assert r["peak"] < term + MEMORY_FRACTION * r["free_before"]


def test_user_guide_shows_the_records_of_the_module():
    """The block of the user guide is the one that the script writes from the module and the code."""
    text = script.DOC.read_text(encoding="utf-8")
    assert script.replace_block(text, script.module_doc_block()) == text
    block = text[text.index(script.START):text.index(script.END)]
    for solver, precision in KEYS:
        term = validation.gpu_bytes_per_unknown2(solver, script.ITEMSIZE[precision])
        assert f"| {solver} | {precision} | " in block and f"| {term} |" in block


def test_generated_module_is_the_text_of_the_script():
    """The generated module is the text that the script writes for its records."""
    environment = {k: records.MEASUREMENT[k] for k in ("gpu", "torch", "cuda", "warp", "python")}
    summary = script.summarize(records.MEASUREMENT["rows"])
    text = script.module_text(summary, environment, records.MEASUREMENT["date"])
    assert text == (ROOT / "ventorum" / "utils" / "gpu_peak_records.py").read_text(encoding="utf-8")


def _row(solver, precision, case, n, first, caches, fixed, warm, iterations=2, kernels="warp"):
    return {"solver": solver, "precision": precision, "kernels": kernels, "case": case, "n": n, "peak_first": first,
            "caches": caches, "fixed": fixed, "peak_warm": warm, "peak": max(first, warm + caches),
            "free_before": 5 * 10**9, "iterations": iterations}


def test_summarize_takes_the_largest_warp_value_per_unknown_squared():
    """The record is the largest Warp solve peak per unknown squared over sizes and cases, in a fixed row order.

    A PyTorch row (larger, with its chunk temporaries) does not set the record.
    """
    rows = [
        _row("nonlinear", "float32", "swept", 2000, 300 * 10**6, 70 * 10**6, 64 * 10**6, 220 * 10**6),
        _row("linear", "float32", "straight", 1000, 60 * 10**6, 16 * 10**6, 16 * 10**6, 45 * 10**6),
        _row("linear", "float32", "swept", 1000, 70 * 10**6, 33 * 10**6, 32 * 10**6, 36 * 10**6),
        _row("linear", "float32", "swept", 1000, 900 * 10**6, 33 * 10**6, 32 * 10**6, 800 * 10**6, kernels="torch"),
    ]
    summary = script.summarize(rows)
    assert summary["peak"] == {("linear", "float32"): 70.0, ("nonlinear", "float32"): 300.0 / 4.0}
    assert summary["caches"] == {("linear", "float32"): 33.0, ("nonlinear", "float32"): 70.0 / 4.0}
    assert [r["solver"] + r["case"] + r["kernels"] for r in summary["rows"]] == [
        "linearstraightwarp", "linearsweptwarp", "linearswepttorch", "nonlinearsweptwarp"]
    # PyTorch solve peak max(900, 800 + 33) = 900 MB against the Warp row max(70, 36 + 33) = 70 MB.
    assert script.torch_extra(rows) == {("linear", "float32", "swept", 1000): (830 * 10**6, 830 / 5000)}


def test_module_text_is_valid_python_with_the_records():
    """The text of the generated module gives back the records and the measurement."""
    rows = [_row("linear", "float64", "straight", 1000, 120 * 10**6, 33 * 10**6, 32 * 10**6, 80 * 10**6)]
    summary = script.summarize(rows)
    environment = {"gpu": "A GPU", "torch": "2.0", "cuda": "12.0", "warp": "1.0", "python": "3.12"}
    namespace: dict = {}
    exec(compile(script.module_text(summary, environment, "2026-01-01"), "gpu_peak_records", "exec"), namespace)
    assert namespace["PEAK_BYTES_PER_UNKNOWN2"] == {("linear", "float64"): 120.0}
    assert namespace["CACHE_BYTES_PER_UNKNOWN2"] == {("linear", "float64"): 33.0}
    assert namespace["MEASUREMENT"]["rows"] == summary["rows"]
    assert namespace["MEASUREMENT"]["sizes"] == [1000] and namespace["MEASUREMENT"]["gpu"] == "A GPU"
    assert namespace["MEASUREMENT"]["kernels"] == ["warp"]
    assert namespace["MEASUREMENT"]["record_kernels"] == ["warp"]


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
def test_one_row_measured_again_stays_below_the_device_term():
    """A new measurement of one row (new process) stays below the device term of the code.

    With the software and the GPU of the records, the row is the same as the
    recorded row (the allocator counts are deterministic; the free device
    memory before the solve depends on the other processes).
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    row = script._run_child("nonlinear", "float32", 2000, "swept")
    environment = row.pop("environment")
    row.pop("ventorum")
    term = validation.gpu_dense_work_bytes(row["n"], "nonlinear", itemsize=4)
    assert row["peak"] < term
    assert math.isfinite(row["peak"] / row["n"] ** 2)
    same = all(environment[k] == records.MEASUREMENT[k] for k in environment)
    if same:
        recorded = [r for r in records.MEASUREMENT["rows"]
                    if (r["solver"], r["precision"], r["kernels"], r["case"], r["n"])
                    == ("nonlinear", "float32", "warp", "swept", 2000)]
        assert len(recorded) == 1
        assert {k: v for k, v in recorded[0].items() if k != "free_before"} == {
            k: v for k, v in row.items() if k != "free_before"}
