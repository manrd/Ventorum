"""The timing script of the low-memory nonlinear lifting line counts its kernel passes.

The documents describe the cost of ``SolverSettings.nonlinear_low_memory`` from
the code (the kernel passes) and name ``validation/bench_nonlinear_low_memory.py``
to measure the time. These tests run the script without timing.
"""

from __future__ import annotations

from validation import bench_nonlinear_low_memory as bench


def _rows(text: str) -> dict[str, list[str]]:
    """Return the table cells of each case."""
    rows = {}
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and cells[0] in bench.CASES:
            rows[cells[0]] = cells
    return rows


def test_bench_counts_the_kernel_passes_without_timing(capsys):
    """A one-step solve needs 3 passes; a post-stall solve needs many more.

    The default path evaluates the full tensor once. The blockwise path makes
    one pass for the linear start, one for the first state and Jacobian and
    one for the trial step, so an attached case that converges in one Newton
    step needs 3 passes. The post-stall case needs more Newton iterations,
    line searches and restarts, so it needs more passes: each iteration has at
    least one pass for the trial step and, after the first one, one pass for
    the Jacobian.
    """
    assert bench.main(["--sizes", "16", "--no-timing"]) == 0
    rows = _rows(capsys.readouterr().out)
    assert set(rows) == set(bench.CASES)
    attached, stall = rows["attached"], rows["post-stall"]
    assert attached[1] == "16" and stall[1] == "16"
    assert attached[2] == "1"
    assert attached[3] == "1 / 3"
    default_passes, low_passes = (int(value) for value in stall[3].split(" / "))
    assert default_passes == 1
    assert int(stall[2]) > 1 and low_passes >= 2 * int(stall[2]) + 1
    # The compiled kernels give the same bits on both paths; no timing columns without timing.
    assert float(attached[4]) <= bench.SOLVE_TOLERANCE and float(stall[4]) <= bench.SOLVE_TOLERANCE
    assert len(attached) == 5


def test_bench_memory_columns(capsys):
    """With --memory the table gives the host peak of each path."""
    assert bench.main(["--sizes", "16", "--no-timing", "--memory"]) == 0
    rows = _rows(capsys.readouterr().out)
    for cells in rows.values():
        assert len(cells) == 7
        assert float(cells[5]) >= 0.0 and float(cells[6]) >= 0.0
