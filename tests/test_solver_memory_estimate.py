"""The memory warning of each solver uses its real dense work space.

The estimate counts the dense float64 arrays that the solver holds at its
peak, on the unknown count after symmetry (see
:data:`ventorum.utils.validation.DENSE_WORK_MATRICES`). The tests patch the
memory limit (small cases only; no large array is allocated) and check that
the warning appears when the work space passes the limit and not when it
fits, for each solver and with and without symmetry.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.solvers import core
from ventorum.solvers.factory import make_solver
from ventorum.solvers.panel3d import PanelMethodSolver
from ventorum.utils import validation


def _wing(n_panels: int = 6):
    return vt.LiftingSurface(
        semi_span=3.0,
        sections=[vt.WingSection(0.0, 1.0, shape="0012"), vt.WingSection(1.0, 1.0, shape="0012")],
        n_panels=n_panels,
    )


def _memory_warnings(caught) -> list:
    """Return the warnings of the memory estimate."""
    return [w for w in caught if "needs about" in str(w.message)]


def _run_patched(monkeypatch, limit: int, call):
    """Run *call* with the memory limit *limit*; return its value and the memory warnings."""
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: limit)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = call()
    return value, _memory_warnings(caught)


def _lattice_solve(solver_name: str, symmetry: bool, condition=None, *, nonlinear_low_memory: bool = False):
    """Solve one small lattice case; return (solve callable, unknown count, lattice)."""
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02) if condition is None else condition
    settings = vt.SolverSettings(n_panels=6, use_symmetry=symmetry, max_iterations=10,
                                 nonlinear_low_memory=nonlinear_low_memory)
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    solver = make_solver(solver_name)
    rp = aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, condition, None, rp)
    n_unknowns = core._unknown_map(lattice, condition, None, symmetry).n
    S, b, c = aircraft.S_ref, aircraft.b_ref, aircraft.c_ref

    def solve():
        return solver.solve_lattice(lattice, condition, settings, S, b, c, ref_point=rp)

    return solve, n_unknowns, lattice


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
@pytest.mark.parametrize("symmetry", [True, False])
def test_lattice_warning_at_the_real_work_space(monkeypatch, solver, symmetry):
    """Warn exactly when the dense work space of the solve passes the limit."""
    solve, n_unknowns, _ = _lattice_solve(solver, symmetry)
    work = validation.dense_work_bytes(n_unknowns, solver)
    assert work == 8 * n_unknowns**2 * validation.DENSE_WORK_MATRICES[solver]
    # The work space fits: no warning.
    result, warned = _run_patched(monkeypatch, work, solve)
    assert result.converged
    assert not warned
    # One byte less: the warning gives the estimate of the real work space.
    result, warned = _run_patched(monkeypatch, work - 1, solve)
    assert result.converged
    assert warned and f"{work} bytes" in str(warned[0].message)


def test_linear_single_solve_and_batch_use_their_own_matrix_count(monkeypatch):
    """A single linear solve counts 4 matrices; the batch path counts 7.

    The single solve holds the velocity tensor (3 arrays of n by n values)
    and its system matrix (1). The batch path holds 7 matrices per case (the
    measured 56 bytes per unknown squared of core._llt_batch_case_bytes).
    The check at limits of 4 to 7 matrices must follow the path: the single
    solve warns only below 4 and the batch only below 7.
    """
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02)
    settings = vt.SolverSettings(n_panels=6, use_symmetry=True, max_iterations=10)
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    solver = make_solver("linear")
    rp = aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, condition, None, rp)
    n_unknowns = core._unknown_map(lattice, condition, None, True).n
    S, b, c = aircraft.S_ref, aircraft.b_ref, aircraft.c_ref
    matrix = 8 * n_unknowns * n_unknowns

    def single():
        return solver.solve_lattice(lattice, condition, settings, S, b, c, ref_point=rp)

    def batch():
        return solver.solve_batch(lattice, [condition], settings, S, b, c, ref_point=rp)

    for limit_matrices in range(4, 8):
        result, warned = _run_patched(monkeypatch, limit_matrices * matrix, single)
        assert result.converged
        assert not warned, f"single solve warned at {limit_matrices} matrices"
    result, warned = _run_patched(monkeypatch, 4 * matrix - 1, single)
    assert result.converged
    assert warned and f"{4 * matrix} bytes" in str(warned[0].message)
    assert validation.dense_work_bytes(n_unknowns, "linear") == 4 * matrix

    for limit_matrices in range(4, 7):
        result, warned = _run_patched(monkeypatch, limit_matrices * matrix, batch)
        assert warned and f"{7 * matrix} bytes" in str(warned[0].message), f"batch silent at {limit_matrices}"
    result, warned = _run_patched(monkeypatch, 7 * matrix, batch)
    assert not warned, "batch warned at 7 matrices"
    assert validation.dense_work_bytes(n_unknowns, "linear", batch=True) == 7 * matrix


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_lattice_estimate_uses_the_folded_unknowns(monkeypatch, solver):
    """With symmetry the estimate uses the unknowns after folding, not the panels.

    The limit fits the folded work space but not one dense matrix of the full
    panel count: the old estimate warned here.
    """
    solve, n_unknowns, lattice = _lattice_solve(solver, True)
    n_panels = n_unknowns * 2
    limit = validation.dense_work_bytes(n_unknowns, solver)
    assert limit == validation.dense_work_bytes(n_panels // 2, solver)
    assert limit < validation.dense_work_bytes(n_panels, solver)
    result, warned = _run_patched(monkeypatch, limit, solve)
    assert result.converged
    assert not warned


@pytest.mark.parametrize("solver", ["vlm", "linear"])
def test_lattice_estimate_does_not_fold_an_asymmetric_flow(monkeypatch, solver):
    """Sideslip has no symmetry plane: the estimate uses every panel."""
    condition = vt.FlightCondition(alpha=0.02, beta=0.1)
    solve, n_unknowns, lattice = _lattice_solve(solver, True, condition)
    assert n_unknowns == lattice.n_panels
    work = validation.dense_work_bytes(n_unknowns, solver)
    result, warned = _run_patched(monkeypatch, work - 1, solve)
    assert result.converged
    assert warned and f"{work} bytes" in str(warned[0].message)


@pytest.mark.parametrize("solver", ["vlm", "linear"])
def test_lattice_check_does_not_fold_a_banked_ground(monkeypatch, solver):
    """A banked ground plane (phi) does not fold the check, as the solve does not fold it.

    ``condition.h`` builds the ground plane with the bank angle, so the flow has
    no symmetry plane. The check must count every panel: a limit between the
    folded and the full work space warns with the full count. Before the fix the
    check used the plane of the caller (None), folded, and gave no warning.
    """
    from ventorum.aero.system import ground_plane_from_condition

    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02, h=3.0, phi=0.1)
    settings = vt.SolverSettings(n_panels=6, use_symmetry=True, max_iterations=10)
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    solver_obj = make_solver(solver)
    rp = aircraft.moment_reference()
    lattice = solver_obj.build(aircraft, settings, condition, None, rp)
    plane = ground_plane_from_condition(lattice, condition, rp)
    assert abs(plane.normal[1]) > 1e-12
    folded = core._unknown_map(lattice, condition, None, True).n
    full = core._unknown_map(lattice, condition, plane, True).n
    assert full == lattice.n_panels and full == 2 * folded
    S, b, c = aircraft.S_ref, aircraft.b_ref, aircraft.c_ref

    def solve():
        return solver_obj.solve_lattice(lattice, condition, settings, S, b, c, ref_point=rp)

    limit = validation.dense_work_bytes(folded, solver)
    assert limit < validation.dense_work_bytes(full, solver)
    result, warned = _run_patched(monkeypatch, limit, solve)
    assert result.converged
    assert warned and f"{full} unknowns" in str(warned[0].message)


def test_nonlinear_estimate_is_above_one_matrix():
    """The nonlinear Newton work space is more than one dense matrix.

    Regression: the old check used one dense matrix of the panel count, so a
    nonlinear case that needs several matrices passed the guard.
    """
    n = 100
    assert validation.DENSE_WORK_MATRICES["nonlinear"] > 1
    assert validation.dense_work_bytes(n, "nonlinear") > 8 * n**2
    assert validation.dense_work_bytes(n, "nonlinear") == 48 * n**2
    assert validation.NONLINEAR_LOW_MEMORY_MATRICES == 2
    assert validation.dense_work_bytes(n, "nonlinear", low_memory=True) == _low_memory_estimate(n)
    assert validation.dense_work_bytes(n, "nonlinear", low_memory=True) > 16 * n**2


def _low_memory_estimate(n: int, rows: int | None = None) -> int:
    """Return the low-memory nonlinear estimate [B], stated from the code counts.

    The Jacobian and its LU copy (2 arrays of n by n), the arrays of one
    block (4 arrays of rows by n: the block of the velocity tensor counts
    3, the Jacobian rows 1) and the O(n) arrays (320 float64 values per
    unknown), all float64. *rows* is
    the block size, at most n (None: the block size of the code).
    """
    rows = int(core._LLT_BLOCK_ROWS) if rows is None else int(rows)
    rows = min(rows, n)
    return 8 * (2 * n * n + 4 * rows * n + 320 * n)


def test_low_memory_estimate_adds_the_block_and_state_terms(monkeypatch):
    """The low-memory estimate is the n-squared term plus the block and state terms of the code.

    The terms make the estimate an upper bound of the measured peak (the
    slow test of tests/test_nonlinear_block_memory.py checks it at several
    sizes). The block term follows the block size of the code and stops
    growing with the rows when the block holds every unknown.
    """
    assert validation.NONLINEAR_LOW_MEMORY_BLOCK_ARRAYS == 4
    assert validation.NONLINEAR_LOW_MEMORY_STATE_VALUES == 320
    for n in (1, 10, 64, 100, 2000):
        assert validation.dense_work_bytes(n, "nonlinear", low_memory=True) == _low_memory_estimate(n), n
    assert validation.dense_work_bytes(0, "nonlinear", low_memory=True) == 0
    monkeypatch.setattr(core, "_LLT_BLOCK_ROWS", 7)
    assert validation.dense_work_bytes(100, "nonlinear", low_memory=True) == _low_memory_estimate(100, 7)
    assert validation.dense_work_bytes(5, "nonlinear", low_memory=True) == _low_memory_estimate(5, 5)
    # The default estimate and the other solvers do not change.
    assert validation.dense_work_bytes(100, "nonlinear") == 48 * 100**2
    assert validation.dense_work_bytes(100, "vlm", low_memory=True) == 16 * 100**2


def test_default_nonlinear_memory_warning_names_the_low_memory_option(monkeypatch):
    """The default warning of the nonlinear lifting line names the low-memory option and its cost."""
    solve, n_unknowns, _ = _lattice_solve("nonlinear", True)
    work = validation.dense_work_bytes(n_unknowns, "nonlinear")
    result, warned = _run_patched(monkeypatch, work - 1, solve)
    assert result.converged
    assert warned and f"{work} bytes" in str(warned[0].message)
    hint = ("The option nonlinear_low_memory=True needs about 16 bytes per unknown squared "
            "and is slower.")
    assert hint in str(warned[0].message)


@pytest.mark.parametrize("path", ["single", "batch"])
def test_low_memory_nonlinear_estimate_uses_two_matrices(monkeypatch, path):
    """With the option on, the check of the nonlinear solve uses 2 matrices and no suggestion."""
    solve, n_unknowns, lattice = _lattice_solve("nonlinear", True, nonlinear_low_memory=True)
    work = _low_memory_estimate(n_unknowns)
    assert validation.dense_work_bytes(n_unknowns, "nonlinear", low_memory=True) == work
    if path == "batch":
        wing = _wing()
        condition = vt.FlightCondition(alpha=0.02)
        aircraft = vt.Aircraft(surfaces=[wing])
        aircraft.compute_reference_values()
        settings = vt.SolverSettings(solver_type="nonlinear", n_panels=6, use_symmetry=True, max_iterations=10,
                                     nonlinear_low_memory=True)
        solver = make_solver("nonlinear")
        rp = aircraft.moment_reference()

        def call():
            return solver.solve_batch(lattice, [condition], settings,
                                      aircraft.S_ref, aircraft.b_ref, aircraft.c_ref, ref_point=rp)
    else:
        call = solve
    result, warned = _run_patched(monkeypatch, work, call)
    assert result.converged if path == "single" else result[0].converged
    assert not warned
    result, warned = _run_patched(monkeypatch, work - 1, call)
    assert result.converged if path == "single" else result[0].converged
    assert warned and f"{work} bytes" in str(warned[0].message)
    assert "nonlinear_low_memory=True" not in str(warned[0].message)
    assert "2 dense float64 arrays plus the block and state arrays" in str(warned[0].message)


@pytest.mark.parametrize("symmetry", [True, False])
def test_panel_warning_at_the_real_work_space(monkeypatch, symmetry):
    """Warn exactly when the dense work space of the panel solve passes the limit."""
    wing = _wing()

    def solve():
        settings = vt.SolverSettings(n_panels=6, n_chord=2, use_symmetry=symmetry, panel_backend="numpy")
        return PanelMethodSolver().solve(wing, vt.FlightCondition(alpha=0.02), settings)

    result = solve()
    n_panels = len(result.details["mesh"].panels)
    work = validation.dense_work_bytes(n_panels, "panel3d")
    result, warned = _run_patched(monkeypatch, work, solve)
    assert result.converged
    assert not warned
    result, warned = _run_patched(monkeypatch, work - 1, solve)
    assert result.converged
    assert warned and f"{work} bytes" in str(warned[0].message)


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_warning_does_not_change_the_result(monkeypatch, solver):
    """A case over the limit warns and gives the same result as one that fits."""
    solve, n_unknowns, _ = _lattice_solve(solver, True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = solve()
    work = validation.dense_work_bytes(n_unknowns, solver)
    patched, warned = _run_patched(monkeypatch, work - 1, solve)
    assert warned
    for name in ("CL", "CDi", "Cm"):
        assert getattr(patched.totals, name) == getattr(plain.totals, name)
    assert np.array_equal(patched.details["gamma"], plain.details["gamma"])


def test_docs_describe_the_nonlinear_low_memory_option():
    """The performance page, the nonlinear user page and the field docstring give the option and its cost.

    The memory numbers come from the code constants. The cost in time is
    described from the code (the kernel passes over the blocks) and the
    documents name the script that measures it; they type no measured
    slowdown or peak by hand.
    """
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    page = " ".join((root / "docs" / "user" / "performance_limits.md").read_text(encoding="utf-8").split())
    solvers = " ".join((root / "docs" / "user" / "solvers.md").read_text(encoding="utf-8").split())
    docstring = " ".join(vt.SolverSettings.__doc__.split())
    field = docstring.split("nonlinear_low_memory : bool", 1)[1]
    low = 8 * validation.NONLINEAR_LOW_MEMORY_MATRICES
    default = 8 * validation.DENSE_WORK_MATRICES["nonlinear"]
    for text in (page, solvers, field):
        assert f"{low} bytes per unknown squared" in text
        assert f"{default} bytes per unknown squared" in text
        assert "validation/bench_nonlinear_low_memory.py" in text
        assert "pass over the blocks" in text
        assert "Newton iterations" in text
        # No measured slowdown or peak typed by hand.
        assert not re.search(r"\d+(\.\d+)? (to \d+(\.\d+)? )?times (in wall time|slower|on a)", text)
        assert not re.search(r"(measured|host) (host )?peak (is )?about \d", text)
        assert not re.search(r"measured (slope|peak) (is )?\d", text)
    for text in (page, solvers):
        assert "nonlinear_low_memory" in text
    assert "default" in page and "fast" in page
    assert "bit-identical" in solvers
    assert "three passes" in solvers and "three passes" in page
    # The estimate is for one case and the compiled kernels; the page states
    # the limits for the numpy kernels and for a batch.
    assert "numpy reference kernels the loads need more memory than the solve" in page
    assert "of one case" in page and "of one case" in solvers and "of one case" in field
    assert "grows with the number of cases" in page



def test_docs_name_the_full_tensor_exception_of_the_low_memory_option():
    """The documents name the paths that keep the full tensor whatever the option.

    A slender body with a washed tail in ground effect builds the full
    velocity tensor with the option on, so its memory check uses the default
    estimate; the experimental relaxed wake keeps full tensors too and does
    not read the option. The user pages and the field docstring say so.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    texts = {
        "performance_limits.md": (root / "docs" / "user" / "performance_limits.md").read_text(encoding="utf-8"),
        "solvers.md": (root / "docs" / "user" / "solvers.md").read_text(encoding="utf-8"),
        "SolverSettings": vt.SolverSettings.__doc__,
    }
    for name, text in texts.items():
        flat = " ".join(text.split())
        assert "washed tail in ground effect" in flat, name
        assert "ground_circulation" in flat, name
        assert "relaxed wake" in flat and "relaxed_wake" in flat, name


def test_docs_work_space_table_matches_the_constants():
    """The table of docs/user/performance_limits.md comes from the code constants.

    AGENTS.md: a number in a document comes from a script of the code, never
    typed by hand. This test parses the table and compares it with
    DENSE_WORK_MATRICES and 8 * count.
    """
    from pathlib import Path

    page = Path(__file__).resolve().parents[1] / "docs" / "user" / "performance_limits.md"
    lines = page.read_text(encoding="utf-8").splitlines()
    start = lines.index("| solver | matrices | bytes per n^2 |")
    rows = {}
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        rows[cells[0]] = (int(cells[1]), int(cells[2]))
    assert rows == {name: (count, 8 * count)
                    for name, count in validation.DENSE_WORK_MATRICES.items()}


def test_work_space_constants_match_the_code_counts():
    """The work-space constants equal the array counts of the solver code.

    The default counts are stated from the code (the arrays that are alive
    together at the peak), not taken from the constants or the docs table, so
    a silent change of a count fails this test. The low-memory nonlinear count
    is the two dense n by n arrays that the blockwise solve keeps (the
    Jacobian and its LU copy); the slow slope test and the host-memory test
    check that count against measurement.
    """
    from ventorum.solvers import core

    expected = {"vlm": 2, "linear": 4, "nonlinear": 6, "panel3d": 4}
    assert validation.DENSE_WORK_MATRICES == expected
    assert validation.DENSE_WORK_MATRICES_BATCH == {**expected, "linear": 7}
    # The linear batch count is the code estimate of core._llt_batch_case_bytes:
    # 56 bytes per unknown squared is 7 float64 matrices.
    assert core._llt_batch_case_bytes(1) == 56
    assert 8 * validation.DENSE_WORK_MATRICES_BATCH["linear"] == core._llt_batch_case_bytes(1)
    # One linear solve: the velocity tensor has 3 arrays of n by n values
    # (its last dimension is 3) plus the system matrix.
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02)
    settings = vt.SolverSettings(n_panels=6, use_symmetry=True, max_iterations=10)
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    solver = make_solver("linear")
    lattice = solver.build(aircraft, settings, condition, None, aircraft.moment_reference())
    umap = core._unknown_map(lattice, condition, None, True)
    Vt = core.llt_velocity_tensors(lattice, umap, np.array([[1.0, 0.0, 0.0]]), [None])[0]
    assert Vt.shape == (umap.n, umap.n, 3)
    assert expected["linear"] == Vt.shape[2] + 1
    # The default nonlinear code count: the velocity tensor (3), the Jacobian
    # and its LU copy (2) = 5, plus the one-matrix margin that keeps the
    # estimate an upper bound (measured slope 5.01 matrices).
    assert expected["nonlinear"] == 3 + 2 + 1
    # The opt-in low-memory path keeps the Jacobian and its LU copy only.
    assert validation.NONLINEAR_LOW_MEMORY_MATRICES == 2
    assert validation.NONLINEAR_LOW_MEMORY_BLOCK_ARRAYS == 3 + 1
    n = 10
    assert validation.dense_work_bytes(n, "nonlinear", low_memory=True) == _low_memory_estimate(n)
    assert int(core._LLT_BLOCK_ROWS) > 0
    # The VLM needs its influence matrix and the LU copy; the 3D panel peak
    # is 3.65 n^2 at 8002 panels, so 4 is an upper bound.
    assert expected["vlm"] == 2
    assert expected["panel3d"] == 4


def test_dense_work_bytes_refuses_an_unknown_solver():
    with pytest.raises(ValueError, match="Unknown solver"):
        validation.dense_work_bytes(10, "no-such-solver")


def _vlm_terms(itemsize, kernels=None, points=72.0, section_check=False):
    """Return the device terms of the solve and of the loads of the vortex lattice per unknown squared [B].

    *points* is the size of the velocities that the loads keep [B], per
    unknown squared. A kernel backend without a record has the largest values.
    """
    from ventorum import gpu
    from ventorum.utils import gpu_peak_records as records

    precision = {4: "float32", 8: "float64"}[itemsize]
    kernels = gpu.kernel_backend("lattice") if kernels is None else kernels
    names = (kernels,) if kernels in ("warp", "torch") else ("warp", "torch")
    keys = [("vlm", precision, name, "section_check" if section_check else "lattice") for name in names]
    solve = max(records.PEAK_BYTES_PER_UNKNOWN2[key] for key in keys)
    caches = max(records.CACHE_BYTES_PER_UNKNOWN2[key] for key in keys)
    return math.ceil(1.05 * solve), math.ceil(1.05 * (caches + points))


def test_gpu_device_term_per_precision(monkeypatch):
    """The device term is 4 bytes per value in float32 and 8 bytes in float64.

    The device check of the 3D panel method uses the
    count of dense work arrays of the table and the element size of the
    precision; the lattice solvers use their measured device term in that
    precision (see the next tests). A free device memory of exactly the
    estimate fits; one byte less gives the device warning with the estimate,
    the precision name and the device memory.
    """
    from ventorum.panel3d import gpu as panel_gpu

    assert validation.GPU_PRECISION_ITEMSIZE == {"float32": 4, "float64": 8}
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 10**12)
    n = 120
    for precision, itemsize in validation.GPU_PRECISION_ITEMSIZE.items():
        for solver, count in validation.DENSE_WORK_MATRICES.items():
            if solver == "vlm":
                need = _vlm_terms(itemsize)[1] * n * n
            elif solver in validation.GPU_MEASURED_SOLVERS:
                need = validation.gpu_bytes_per_unknown2(solver, itemsize) * n * n
            else:
                need = itemsize * n * n * count
            assert validation.dense_work_bytes(n, solver, itemsize=itemsize) == itemsize * n * n * count
            assert validation.gpu_dense_work_bytes(n, solver, itemsize=itemsize) == need
            monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None, v=need: v)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                validation.check_solve_memory(n, solver, device="gpu", dtype=precision)
            assert _memory_warnings(caught) == [], (precision, solver)
            monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None, v=need - 1: v)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                validation.check_solve_memory(n, solver, device="gpu", dtype=precision)
            messages = [str(w.message) for w in _memory_warnings(caught)]
            assert any(f"{need} bytes" in message and precision in message and "device memory" in message
                       for message in messages), (precision, solver, messages)


def test_gpu_lifting_line_device_term_is_the_measured_peak_with_the_margin(monkeypatch):
    """The GPU lifting-line device term is the largest measured solve peak plus 5 %, per unknown squared.

    The records come from validation/gpu_memory_peaks.py (generated module).
    The term is rounded up to a whole byte, the same for one solve and per
    case of a batch. Each GPU kernel backend has its own record; without a
    name the term uses the backend that is selected now, and a backend
    without a record (Tenuon, or no GPU) uses the largest record. A lattice
    without section points has its own records; with the PyTorch kernels its
    term is not below the term with section points less one fixed set (four
    values per unknown squared). The CPU estimates do not change, and the
    3D panel method keeps the CPU counts with the GPU element size.
    """
    import math

    from ventorum import gpu
    from ventorum.utils import gpu_peak_records as records

    assert validation.GPU_MEASURED_SOLVERS == ("vlm", "linear", "nonlinear")
    assert validation.GPU_LLT_PEAK_MARGIN == 0.05
    n = 1000
    for solver in ("linear", "nonlinear"):
        for precision, itemsize in validation.GPU_PRECISION_ITEMSIZE.items():
            for points in ("weissinger", "quarter_chord"):
                section = points == "weissinger"
                terms = {}
                for kernels in ("warp", "torch"):
                    need = records.PEAK_BYTES_PER_UNKNOWN2[(solver, precision, kernels, points)] * 1.05
                    if kernels == "torch" and not section:
                        full = records.PEAK_BYTES_PER_UNKNOWN2[(solver, precision, kernels, "weissinger")] * 1.05
                        need = max(need, full - 4 * itemsize)
                    per = terms[kernels] = validation.gpu_bytes_per_unknown2(
                        solver, itemsize, kernels, section_points=section)
                    assert per == math.ceil(need)
                    assert need <= per < need + 1.0
                    for batch in (False, True):
                        # Without a lattice the term is the one with section points (the default rule).
                        assert not section or validation.gpu_dense_work_bytes(
                            n, solver, itemsize=itemsize, batch=batch, kernels=kernels) == per * n * n
                for selected in ("warp", "torch", "tenuon", None):
                    monkeypatch.setattr(gpu, "kernel_backend", lambda family, name=selected: name)
                    assert (validation.gpu_bytes_per_unknown2(solver, itemsize, section_points=section)
                            == terms.get(selected, max(terms.values())))
    for itemsize in (4, 8):
        assert (validation.gpu_dense_work_bytes(n, "panel3d", itemsize=itemsize)
                == validation.dense_work_bytes(n, "panel3d", itemsize=itemsize))
    # The CPU estimates (float64 host arrays) keep the code counts.
    assert validation.DENSE_WORK_MATRICES == {"vlm": 2, "linear": 4, "nonlinear": 6, "panel3d": 4}
    assert validation.DENSE_WORK_MATRICES_BATCH["linear"] == 7
    with pytest.raises(ValueError, match="No measured GPU device term"):
        validation.gpu_bytes_per_unknown2("panel3d", 4)
    with pytest.raises(ValueError, match="Unknown solver"):
        validation.gpu_dense_work_bytes(n, "no-such-solver", itemsize=4)


@pytest.mark.parametrize("points", ["weissinger", "quarter_chord"])
@pytest.mark.parametrize("kernels", ["warp", "torch"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_gpu_batch_device_term_counts_the_cases_from_the_records(monkeypatch, precision, kernels, points):
    """Each further case that the GPU computes together adds the measured warm peak; the margin is on the sum.

    The nonlinear batch holds all its cases. The linear batch works in
    chunks (the chunk rule of the engine), and each chunk uses the memory of
    the one before it, so the cases of one chunk count. One case keeps its
    term, and so does the 3D panel method, which has no measured peaks.
    """
    import math
    from types import SimpleNamespace

    from ventorum.gpu import engine
    from ventorum.gpu import memory as gpu_memory
    from ventorum.utils import gpu_peak_records as records

    monkeypatch.setattr(gpu_memory, "uses_section_points", lambda lattice: points == "weissinger")
    monkeypatch.setattr(gpu_memory, "polar_table_bytes", lambda lattice, solver, n: 1000)
    lattice = SimpleNamespace()
    n, itemsize = 100, validation.GPU_PRECISION_ITEMSIZE[precision]

    def term(solver, cases):
        value = validation.gpu_dense_work_bytes(n, solver, itemsize=itemsize, kernels=kernels, lattice=lattice,
                                                cases=cases)
        return (value - 1000) / n**2

    def record(solver):
        key = (solver, precision, kernels, points)
        peak = records.PEAK_BYTES_PER_UNKNOWN2[key]
        if kernels == "torch" and points == "quarter_chord":
            # The PyTorch kernels: not below the term with section points less one fixed set.
            peak = max(peak, records.PEAK_BYTES_PER_UNKNOWN2[(*key[:3], "weissinger")] - 4 * itemsize / 1.05)
        return peak, records.WARM_BYTES_PER_UNKNOWN2[key]

    for solver in ("linear", "nonlinear"):
        peak, warm = record(solver)
        assert term(solver, 1) == validation.gpu_bytes_per_unknown2(
            solver, itemsize, kernels, section_points=points == "weissinger")
        for cases in (1, 2, 5, 33):
            # All cases fit in one chunk at this size.
            assert term(solver, cases) == math.ceil(1.05 * (peak + (cases - 1) * warm)), (solver, cases)
    # Chunks of three linear cases. The chunk rule counts 12 values per unknown squared and case.
    monkeypatch.setattr(engine, "CHUNK_BYTES", 3 * 12 * n**2 * itemsize)
    peak, warm = record("linear")
    for cases, together in ((1, 1), (2, 2), (3, 3), (4, 3), (9, 3)):
        assert validation.gpu_cases_together(cases, n, "linear", itemsize) == together
        assert term("linear", cases) == math.ceil(1.05 * (peak + (together - 1) * warm)), cases
    assert validation.gpu_cases_together(9, n, "nonlinear", itemsize) == 9
    assert (validation.gpu_dense_work_bytes(n, "panel3d", itemsize=itemsize, cases=33)
            == validation.dense_work_bytes(n, "panel3d", itemsize=itemsize))


def _vlm_lattice(n_panels=6, *, hinge=False, **options):
    """Return a small vortex lattice (4 chordwise panels) and its aircraft, for the device term."""
    from ventorum.solvers.vlm_settings import VLMSettings

    controls = [vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.75, deflection=0.2)] if hinge else []
    wing = vt.LiftingSurface(semi_span=3.0, n_panels=n_panels, controls=controls,
                             sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    settings = VLMSettings(solver_type="vlm", n_panels=n_panels, n_chord=4, **options)
    return make_solver("vlm").build(aircraft, settings, vt.FlightCondition(alpha=0.02), None, aircraft.moment_reference())


@pytest.mark.parametrize("kernels", ["warp", "torch"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_gpu_vortex_lattice_term_is_the_larger_of_the_solve_and_the_loads(monkeypatch, precision, kernels):
    """The vortex lattice frees its matrices before the loads, which keep the velocities at the load points.

    Three point sets, or five with hinge nodes, of 24 bytes per unknown
    squared, up to 768 MiB. Above the limit only the solve counts. Before the
    change the term was two matrices.
    """
    from ventorum.aero.system import GroundPlane
    from ventorum.gpu import engine
    from ventorum.gpu import memory as gpu_memory

    itemsize = validation.GPU_PRECISION_ITEMSIZE[precision]
    solve, loads = _vlm_terms(itemsize, kernels)

    def term(n, **options):
        return validation.gpu_dense_work_bytes(n, "vlm", itemsize=itemsize, kernels=kernels, **options)

    assert validation.gpu_bytes_per_unknown2("vlm", itemsize, kernels) == solve < 72 < loads
    assert term(3344) == loads * 3344**2 and term(3345) == solve * 3345**2
    # Each further case of a chunk adds the matrices of one case. The chunk rule counts three values per unknown squared.
    peak, _, warm = validation._gpu_peak_records("vlm", itemsize, kernels, "lattice")
    monkeypatch.setattr(engine, "CHUNK_BYTES", 5 * 3 * 4000**2 * itemsize)
    for cases, together in ((1, 1), (2, 2), (5, 5), (40, 5)):
        assert validation.gpu_cases_together(cases, 4000, "vlm", itemsize) == together
        assert term(4000, cases=cases) == math.ceil(1.05 * (peak + (together - 1) * warm)) * 4000**2
    assert term(100, cases=2) == max(loads, math.ceil(1.05 * (peak + warm))) * 100**2

    symmetric, slip = vt.FlightCondition(alpha=0.02), vt.FlightCondition(alpha=0.02, beta=0.1)
    ground = GroundPlane(normal=np.array([0.0, 0.0, 1.0]), offset=-1.0)
    lattice = _vlm_lattice()
    n, full = 24, 48
    assert lattice.n_panels == full
    tables = gpu_memory.polar_table_bytes(lattice, "vlm", n)
    assert term(n, lattice=lattice, condition=symmetric) == loads * n**2 + tables
    assert term(full, lattice=lattice, condition=slip) == loads * full**2 + tables
    # A symmetric case without the symmetry of the unknowns still evaluates the loads of one half.
    assert gpu_memory.load_panels(lattice, full, symmetric, None) == n
    half = _vlm_terms(itemsize, kernels, points=18.0)[1]
    assert term(full, lattice=lattice, condition=symmetric) == max(solve, half) * full**2 + tables
    hinge = _vlm_lattice(hinge=True)
    assert hinge.a_kink is not None
    tables = gpu_memory.polar_table_bytes(hinge, "vlm", n)
    assert term(n, lattice=hinge, condition=symmetric) == _vlm_terms(itemsize, kernels, points=120.0)[1] * n**2 + tables
    # Fixed control points in ground effect: the check of the section slope solves the system of both halves.
    fixed = _vlm_lattice(fixed_control_points=True)
    tables = gpu_memory.polar_table_bytes(fixed, "vlm", n)
    check = validation._gpu_peak_records("vlm", itemsize, kernels, "section_check")[0]
    assert validation.gpu_bytes_per_unknown2("vlm", itemsize, kernels, section_check=True) == math.ceil(1.05 * check)
    assert term(n, lattice=fixed, condition=symmetric) == loads * n**2 + tables
    need = math.ceil(1.05 * 4 * check) * n**2 + tables
    assert need > loads * n**2 + tables
    assert term(n, lattice=fixed, condition=symmetric, ground=ground) == need
    # The check works on one case at a time: a further case adds only its own matrices.
    monkeypatch.setattr(engine, "CHUNK_BYTES", 10**9)
    assert (term(n, lattice=fixed, condition=symmetric, ground=ground, cases=3)
            == math.ceil(1.05 * (4 * check + 2 * warm)) * n**2 + tables)


def test_gpu_vortex_lattice_term_with_tenuon_keeps_no_load_points(monkeypatch):
    """The Tenuon kernels compute the velocities of the loads without a kept tensor, in float64 and without leg chains."""
    from ventorum import gpu

    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "tenuon")
    monkeypatch.setattr(gpu, "warp_available", lambda: True)
    n = 1000
    assert validation.gpu_dense_work_bytes(n, "vlm", itemsize=8) == _vlm_terms(8, "tenuon")[0] * n**2
    assert validation.gpu_dense_work_bytes(n, "vlm", itemsize=4) == _vlm_terms(4, "tenuon")[1] * n**2


@pytest.mark.parametrize("mach", [0.0, 0.2])
def test_gpu_vortex_lattice_check_leaves_out_the_data_that_the_lattice_holds(monkeypatch, mach):
    """A repeated solve needs only its matrices; a lattice without its load points still needs these (CPU test).

    A solve at a Mach number uses the stretched lattice data, and not those
    of a solve without a Mach number.
    """
    from types import SimpleNamespace

    from ventorum import gpu
    from ventorum.gpu.memory import DeviceMemoryShort, polar_table_bytes
    from ventorum.panel3d import gpu as panel_gpu

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 10**15)
    lattice, n = _vlm_lattice(), 24
    # The copies of a cached lattice share this dictionary: keep the data of the test out of it.
    monkeypatch.setattr(lattice, "geom_cache", {})
    condition = vt.FlightCondition(alpha=0.02, mach=mach)
    solve, loads = _vlm_terms(4)
    tables = polar_table_bytes(lattice, "vlm", n)
    data = SimpleNamespace(_cache={}, _fixed={
        (True, False, False): (torch.empty((1, 1, 3), dtype=torch.float32), torch.empty((n, n), dtype=torch.float32))})
    held = 4 * n * n + 12
    points = (torch.empty((3 * n * 3, n), dtype=torch.float64), None)
    keys = ("gpu_lattice", "cuda:0", "float32", "warp"), ("gpu_lattice_mach", "cuda:0", "float32", "warp")
    values = data, (("the stretched axes",), data)
    k = 1 if mach else 0

    def need():
        monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 0)
        with pytest.raises(DeviceMemoryShort) as info:
            validation.check_solve_memory(n, "vlm", device="gpu", dtype="float32", raise_short=True, lattice=lattice,
                                          condition=condition)
        assert info.value.full_bytes == loads * n * n + tables
        return info.value.need_bytes

    assert need() == loads * n * n + tables
    lattice.geom_cache[keys[1 - k]] = values[1 - k]
    assert need() == loads * n * n + tables
    lattice.geom_cache[keys[k]] = values[k]
    assert need() == loads * n * n + tables - held
    data._cache[("fixed_points", True)] = points
    assert need() == solve * n * n + tables - held
    data._cache[("fixed_points", True)] = None   # A tensor above the size limit is not kept.
    assert need() == loads * n * n + tables - held


def test_part_of_a_vortex_lattice_batch(monkeypatch):
    """The parts of a vortex-lattice batch follow the memory of its matrices; the loads need their memory once."""
    from ventorum import gpu
    from ventorum.gpu import engine
    from ventorum.panel3d import gpu as panel_gpu

    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    lattice, n = _vlm_lattice(), 24
    monkeypatch.setattr(engine, "CHUNK_BYTES", 30 * 3 * n**2 * 4)
    case = dict(lattice=lattice, condition=vt.FlightCondition(alpha=0.02))
    loads = validation.gpu_dense_work_bytes(n, "vlm", itemsize=4, **case)

    def part(free):
        monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: free)
        return validation.gpu_part_cases(n, "vlm", dtype="float32", cases=40, **case)

    need = validation.gpu_dense_work_bytes(n, "vlm", itemsize=4, cases=20, **case)
    assert need > loads
    assert part(math.ceil(need / 0.8)) == 20 and part(math.ceil(need / 0.8) - 2) == 19
    assert part(math.ceil(loads / 0.8) - 2) == 1
    assert part(math.ceil(validation.gpu_dense_work_bytes(n, "vlm", itemsize=4, cases=30, **case) / 0.8)) == 40


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_part_of_a_batch_is_the_largest_one_that_fits(monkeypatch, solver):
    """A part has the largest number of cases whose device term fits in 80 % of the free memory, one case at least.

    The device data that the lattice holds already do not count. The linear
    batch solves its cases in chunks: when one chunk fits, all cases fit.
    """
    from types import SimpleNamespace

    from ventorum import gpu
    from ventorum.gpu import engine
    from ventorum.gpu import memory as gpu_memory
    from ventorum.panel3d import gpu as panel_gpu

    n, cases, held = 100, 40, 5000
    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    monkeypatch.setattr(gpu_memory, "uses_section_points", lambda lattice: True)
    monkeypatch.setattr(gpu_memory, "polar_table_bytes", lambda lattice, solver, n: 1000)
    monkeypatch.setattr(gpu_memory, "held_bytes", lambda lattice, precision, solver, n, stretched: held)
    monkeypatch.setattr(engine, "CHUNK_BYTES", 10 * 12 * n**2 * 4)
    lattice = SimpleNamespace()
    assert validation.GPU_PART_FRACTION == 0.8

    def term(k):
        return validation.gpu_dense_work_bytes(n, solver, itemsize=4, lattice=lattice, cases=k)

    def part(free):
        monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: free)
        return validation.gpu_part_cases(n, solver, dtype="float32", lattice=lattice, cases=cases)

    for k in (1, 2, 5, 9):
        free = math.ceil((term(k) - held) / 0.8)
        assert part(free) == k and part(math.ceil((term(k + 1) - held) / 0.8) - 2) == k
    whole = 10 if solver == "linear" else cases
    assert part(math.ceil((term(whole) - held) / 0.8)) == cases
    assert part(0) == 1


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_gpu_batch_device_check_names_its_cases(monkeypatch, solver):
    """A batch that does not fit raises the error of the CPU fallback with its number of cases.

    A free device memory of exactly the batch term passes; one byte less is
    short. The host term stays the one of one CPU fallback case.
    """
    from ventorum import gpu
    from ventorum.gpu import engine
    from ventorum.gpu.memory import DeviceMemoryShort
    from ventorum.panel3d import gpu as panel_gpu

    n, cases = 100, 7
    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    monkeypatch.setattr(engine, "CHUNK_BYTES", 3 * 12 * n**2 * 4)
    need = validation.gpu_dense_work_bytes(n, solver, itemsize=4, cases=cases)
    assert need > 1.5 * validation.gpu_dense_work_bytes(n, solver, itemsize=4)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: validation.gpu_host_bytes(n, solver, batch=True))
    check = dict(device="gpu", dtype="float32", batch=True, raise_short=True, cases=cases)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: need)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validation.check_solve_memory(n, solver, **check)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: need - 1)
    with pytest.raises(DeviceMemoryShort) as info:
        validation.check_solve_memory(n, solver, **check)
    together = "in chunks of 3" if solver == "linear" else "together"
    assert str(info.value).startswith(f"The {solver} solve of 7 cases {together} with 100 unknowns (")
    assert "Use fewer cases in one batch, a smaller case or a GPU with more memory." in str(info.value)
    assert info.value.need_bytes == need == info.value.full_bytes


@pytest.mark.parametrize("kernels", ["warp", "torch"])
@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_gpu_lifting_line_device_check_uses_the_measured_term(monkeypatch, solver, precision, kernels):
    """The GPU device check of the lifting line falls back at its measured term.

    A free device memory of exactly the term passes; one byte less raises the
    error of the CPU fallback, with the term and the number of dense arrays
    that it is equal to. The term is the one of the selected kernel backend.
    The host check of a CPU solve keeps the CPU count.
    """
    from ventorum import gpu
    from ventorum.gpu.memory import DeviceMemoryShort
    from ventorum.panel3d import gpu as panel_gpu

    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 10**15)
    monkeypatch.setattr(gpu, "kernel_backend", lambda family: kernels)
    n = 300
    itemsize = validation.GPU_PRECISION_ITEMSIZE[precision]
    need = validation.gpu_bytes_per_unknown2(solver, itemsize, kernels) * n * n
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None, v=need: v)
    validation.check_solve_memory(n, solver, device="gpu", dtype=precision, raise_short=True)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None, v=need - 1: v)
    with pytest.raises(DeviceMemoryShort) as info:
        validation.check_solve_memory(n, solver, device="gpu", dtype=precision, raise_short=True)
    assert info.value.need_bytes == need and info.value.free_bytes == need - 1
    count = validation.gpu_bytes_per_unknown2(solver, itemsize, kernels) / itemsize
    assert f"({count:.3g} dense {precision} arrays in device memory, from the measured GPU peak)" in str(info.value)
    work = validation.dense_work_bytes(n, solver)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: work - 1)
    with pytest.warns(RuntimeWarning) as caught:
        validation.check_solve_memory(n, solver, device="cpu")
    count_cpu = validation.DENSE_WORK_MATRICES[solver]
    assert any(f"({count_cpu} dense float64 arrays in host memory)" in str(w.message)
               and f"{work} bytes" in str(w.message) for w in caught)


def test_gpu_precision_itemsize_table_drives_the_device_term(monkeypatch):
    """The device check maps a precision name through GPU_PRECISION_ITEMSIZE.

    A change of the table value changes the element size and the device
    estimate of a string precision, so the constant and the check cannot
    drift apart.
    """
    from ventorum.panel3d import gpu as panel_gpu

    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 10**12)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 10**12)
    monkeypatch.setattr(validation, "GPU_PRECISION_ITEMSIZE", {"float32": 2, "float64": 16})
    assert validation._solve_memory_device("gpu", "float32")[3] == 2
    assert validation._solve_memory_device("gpu", "float64")[3] == 16
    n = 120
    need = 2 * n * n * validation.DENSE_WORK_MATRICES["panel3d"]
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None, v=need - 1: v)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validation.check_solve_memory(n, "panel3d", device="gpu", dtype="float32")
    messages = [str(w.message) for w in _memory_warnings(caught)]
    assert any(f"{need} bytes" in message and "device memory" in message for message in messages), messages


def test_gpu_host_term_constants_and_fallback_count():
    """The GPU host term is the measured constant; nonlinear counts one CPU dense case."""
    assert validation.GPU_HOST_FIXED_BYTES == 281 * 1024**2
    n = 300
    fixed = validation.GPU_HOST_FIXED_BYTES
    assert validation.gpu_host_bytes(n, "vlm") == fixed
    assert validation.gpu_host_bytes(n, "linear") == fixed
    assert validation.gpu_host_bytes(n, "panel3d") == fixed
    cpu_case = validation.dense_work_bytes(n, "nonlinear")
    assert validation.gpu_host_bytes(n, "nonlinear") == fixed + cpu_case
    low_case = validation.dense_work_bytes(n, "nonlinear", low_memory=True)
    assert low_case == _low_memory_estimate(n)
    assert validation.gpu_host_bytes(n, "nonlinear", low_memory=True) == fixed + low_case
    assert validation.gpu_host_bytes(0, "nonlinear") == fixed
    with pytest.raises(ValueError, match="Unknown solver"):
        validation.gpu_host_bytes(n, "no-such-solver")


def test_gpu_host_term_warning_text(monkeypatch):
    """The host term is compared with the physical memory and warns with its parts.

    The limit fits the constant term for the linear and VLM solvers and does
    not fit the nonlinear host term with its one CPU dense case. The warning
    texts are pinned.
    """
    from ventorum.panel3d import gpu as panel_gpu

    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 10**15)
    n = 300
    fixed = validation.GPU_HOST_FIXED_BYTES
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: fixed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validation.check_solve_memory(n, "vlm", device="gpu", dtype="float32")
    assert _memory_warnings(caught) == []
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: fixed - 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validation.check_solve_memory(n, "vlm", device="gpu", dtype="float32")
    messages = [str(w.message) for w in _memory_warnings(caught)]
    expected = (
        f"The GPU vlm solve with {n} unknowns (host memory: {fixed} bytes of one-time GPU runtime buffers) "
        f"needs about {fixed} bytes of memory; the limit is {fixed - 1} bytes "
        "(the physical memory of this machine). The solve continues and it may be slow because memory is short."
    )
    assert messages == [expected]
    cpu_case = validation.dense_work_bytes(n, "nonlinear")
    host = fixed + cpu_case
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: host - 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validation.check_solve_memory(n, "linear", device="gpu", dtype="float32")
        validation.check_solve_memory(n, "nonlinear", device="gpu", dtype="float32")
    messages = [str(w.message) for w in _memory_warnings(caught)]
    # The low-memory option lowers the CPU fallback case of the host term,
    # so the default nonlinear host warning names it.
    expected = (
        f"The GPU nonlinear solve with {n} unknowns (host memory: {fixed} bytes of one-time GPU runtime buffers, "
        f"plus {cpu_case} bytes of one CPU dense case if the nonlinear solve hands a case to the CPU) "
        f"needs about {host} bytes of memory; the limit is {host - 1} bytes "
        "(the physical memory of this machine). The solve continues and it may be slow because memory is short. "
        "The option nonlinear_low_memory=True needs about 16 bytes per unknown squared and is slower."
    )
    assert messages == [expected]


def test_gpu_check_low_memory_changes_only_the_host_fallback_term(monkeypatch):
    """The option does not change the measured GPU device term; the host fallback case uses 2 matrices."""
    from ventorum.panel3d import gpu as panel_gpu

    n = 240  # The option lowers the estimate above about 150 unknowns.
    default_cpu = validation.dense_work_bytes(n, "nonlinear")
    low_cpu = validation.dense_work_bytes(n, "nonlinear", low_memory=True)
    assert default_cpu > low_cpu
    need = validation.gpu_dense_work_bytes(n, "nonlinear", itemsize=4)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 10**12)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None, v=need - 1: v)
    with pytest.warns(RuntimeWarning) as caught:
        validation.check_solve_memory(n, "nonlinear", device="gpu", dtype="float32",
                                      low_memory=True)
    message = str(caught[0].message)
    assert f"{need} bytes" in message and "device memory" in message
    assert "nonlinear_low_memory=True" not in message
    fixed = validation.GPU_HOST_FIXED_BYTES
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 10**15)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: fixed + low_cpu - 1)
    with pytest.warns(RuntimeWarning, match="host memory") as caught:
        validation.check_solve_memory(n, "nonlinear", device="gpu", dtype="float32",
                                      low_memory=True)
    assert f"{low_cpu} bytes of one CPU dense case" in str(caught[0].message)


#: The sentence of the memory warning that names the low-memory option.
_LOW_MEMORY_HINT = ("The option nonlinear_low_memory=True needs about 16 bytes per unknown squared "
                    "and is slower.")


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("low_memory", [False, True])
def test_gpu_device_warning_does_not_name_the_low_memory_option(monkeypatch, precision, low_memory):
    """The option does not change the GPU device term, so the device warning does not name it.

    The GPU nonlinear pipeline keeps its full tensors in device memory with
    or without the option. A hint there would point to an option that does
    not help.
    """
    from ventorum.panel3d import gpu as panel_gpu

    n = 120
    need = validation.gpu_dense_work_bytes(n, "nonlinear", itemsize=validation.GPU_PRECISION_ITEMSIZE[precision])
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 10**15)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None, v=need - 1: v)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validation.check_solve_memory(n, "nonlinear", device="gpu", dtype=precision, low_memory=low_memory)
    messages = [str(w.message) for w in _memory_warnings(caught)]
    assert len(messages) == 1, messages
    assert "device memory" in messages[0] and f"{need} bytes" in messages[0]
    assert "nonlinear_low_memory" not in messages[0]


@pytest.mark.parametrize("batch", [False, True])
def test_gpu_host_warning_names_the_low_memory_option_for_the_default_nonlinear_case(monkeypatch, batch):
    """The GPU host term names the option for the default nonlinear case only.

    The host term holds one CPU dense case for a case that the GPU hands to
    the CPU. The option lowers that case from the default count to the
    low-memory count, so the default warning names the option; with the
    option on, the warning does not name it again.
    """
    from ventorum.panel3d import gpu as panel_gpu

    n = 240
    fixed = validation.GPU_HOST_FIXED_BYTES
    default_cpu = validation.dense_work_bytes(n, "nonlinear", batch=batch)
    low_cpu = validation.dense_work_bytes(n, "nonlinear", batch=batch, low_memory=True)
    assert default_cpu > low_cpu
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 10**15)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: fixed + low_cpu - 1)
    messages = {}
    for low_memory in (False, True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            validation.check_solve_memory(n, "nonlinear", device="gpu", dtype="float32", batch=batch,
                                          low_memory=low_memory)
        messages[low_memory] = [str(w.message) for w in _memory_warnings(caught)]
    assert len(messages[False]) == 1 and len(messages[True]) == 1, messages
    assert f"{default_cpu} bytes of one CPU dense case" in messages[False][0]
    assert messages[False][0].endswith(_LOW_MEMORY_HINT)
    assert f"{low_cpu} bytes of one CPU dense case" in messages[True][0]
    assert "nonlinear_low_memory" not in messages[True][0]


@pytest.mark.parametrize("low_memory", [False, True])
def test_full_tensor_path_counts_the_default_estimate_without_the_hint(monkeypatch, low_memory):
    """A nonlinear path that builds the full velocity tensor counts the default estimate.

    A body with a washed tail in ground effect builds the full tensor
    whatever the option. With ``full_tensor=True`` the CPU check and the
    GPU host term use the default count, also with the option on, and the
    warnings do not name the option (it does not lower this solve).
    """
    from ventorum.panel3d import gpu as panel_gpu

    n = 240
    default = validation.dense_work_bytes(n, "nonlinear")
    assert default > validation.dense_work_bytes(n, "nonlinear", low_memory=True)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: default)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validation.check_solve_memory(n, "nonlinear", device="cpu", low_memory=low_memory, full_tensor=True)
    assert _memory_warnings(caught) == []
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: default - 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validation.check_solve_memory(n, "nonlinear", device="cpu", low_memory=low_memory, full_tensor=True)
    messages = [str(w.message) for w in _memory_warnings(caught)]
    assert len(messages) == 1, messages
    assert f"needs about {default} bytes" in messages[0]
    assert "(6 dense float64 arrays in host memory)" in messages[0]
    assert "nonlinear_low_memory" not in messages[0]
    fixed = validation.GPU_HOST_FIXED_BYTES
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 10**15)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: fixed + default - 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validation.check_solve_memory(n, "nonlinear", device="gpu", dtype="float32", low_memory=low_memory,
                                      full_tensor=True)
    messages = [str(w.message) for w in _memory_warnings(caught)]
    assert len(messages) == 1, messages
    assert f"plus {default} bytes of one CPU dense case" in messages[0]
    assert "nonlinear_low_memory" not in messages[0]


@pytest.mark.parametrize("solver", ["vlm", "linear", "panel3d"])
@pytest.mark.parametrize("low_memory", [False, True])
@pytest.mark.parametrize("batch", [False, True])
def test_warning_of_the_other_solvers_does_not_name_the_low_memory_option(monkeypatch, solver, low_memory,
                                                                          batch):
    """Only the nonlinear lifting line reads the option, so only its warning can name it.

    The CPU dense warning and the GPU host warning of the other solvers do
    not name the option, also when a caller passes ``low_memory=True``.
    """
    from ventorum.panel3d import gpu as panel_gpu

    n = 120
    work = validation.dense_work_bytes(n, solver, batch=batch)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: work - 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validation.check_solve_memory(n, solver, device="cpu", batch=batch, low_memory=low_memory)
    cpu_messages = [str(w.message) for w in _memory_warnings(caught)]
    assert len(cpu_messages) == 1 and f"{work} bytes" in cpu_messages[0]
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 10**15)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: validation.GPU_HOST_FIXED_BYTES - 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validation.check_solve_memory(n, solver, device="gpu", dtype="float32", batch=batch,
                                      low_memory=low_memory)
    host_messages = [str(w.message) for w in _memory_warnings(caught)]
    assert len(host_messages) == 1 and "GPU runtime buffers" in host_messages[0]
    for message in cpu_messages + host_messages:
        assert "nonlinear_low_memory" not in message, message


@pytest.mark.parametrize("solver", ["vlm", "linear"])
def test_lattice_solve_warning_of_the_other_solvers_does_not_name_the_option(monkeypatch, solver):
    """A real vlm or linear solve above the limit warns without the low-memory sentence."""
    solve, n_unknowns, _ = _lattice_solve(solver, True, nonlinear_low_memory=True)
    work = validation.dense_work_bytes(n_unknowns, solver)
    result, warned = _run_patched(monkeypatch, work - 1, solve)
    assert result.converged
    assert warned and f"{work} bytes" in str(warned[0].message)
    assert all("nonlinear_low_memory" not in str(w.message) for w in warned)


def _auto_device_nonlinear_warnings(monkeypatch, low_memory: bool, device_free: int, host_limit: int) -> list:
    """Solve the 24-unknown nonlinear case of the review under the auto device; return the memory warnings."""
    wing = vt.LiftingSurface(name="Wing", semi_span=4.0, n_panels=24,
                             sections=[vt.WingSection(0.0, 1.5), vt.WingSection(1.0, 0.8)])
    condition = vt.FlightCondition(V_inf=40.0, alpha=np.radians(4.0))
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=24, nonlinear_low_memory=low_memory)
    monkeypatch.setattr(validation, "_free_device_memory", lambda: device_free)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: host_limit)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = vt.analyze(wing, condition=condition, settings=settings)
    assert result.converged
    return [str(w.message) for w in _memory_warnings(caught)]


def _check_auto_device_hints(monkeypatch) -> None:
    """Check the memory warnings of the 24-unknown case for both options and both short memories.

    A short device memory gives no warning: the automatic early checks use
    the host memory, and this small case runs on the CPU.
    """
    big = 10**15
    for low_memory in (False, True):
        assert _auto_device_nonlinear_warnings(monkeypatch, low_memory, 1, big) == [], low_memory
        host_short = _auto_device_nonlinear_warnings(monkeypatch, low_memory, big, 1)
        assert host_short, low_memory
        for message in host_short:
            assert "host memory" in message and "GPU runtime buffers" not in message, message
            if low_memory:
                assert "nonlinear_low_memory" not in message, message
            else:
                assert message.endswith(_LOW_MEMORY_HINT), message


def test_auto_device_nonlinear_case_names_the_option_only_on_the_host_warning(monkeypatch):
    """Under the auto device with a GPU, a small case checks the host memory, and the default warning has the hint.

    This is the 24-unknown case of the review: the device setting is
    ``auto``, a GPU is present and the dispatch solves the small case on the
    CPU. The early checks count the float64 arrays of the CPU solve against
    the host memory and do not read the device memory. The option lowers
    that estimate, so the warning of the default option names it. The GPU is
    replaced here by the CPU path (the GPU batch returns no result), so the
    test runs without a GPU; the gpu-marked test below runs the same case on
    a real device.
    """
    from ventorum import gpu
    from ventorum.solvers.lattice_base import LatticeSolver

    monkeypatch.setattr(gpu, "_device", "auto")
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(LatticeSolver, "_gpu_batch",
                        lambda self, *args, **kwargs: (None, "the test solves the case on the cpu"))
    _check_auto_device_hints(monkeypatch)


@pytest.mark.gpu
def test_auto_device_nonlinear_case_on_a_gpu_names_the_option_only_on_the_host_warning(monkeypatch):
    """The 24-unknown case of the review on a real GPU under the auto device setting."""
    from ventorum import gpu

    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    old = gpu.get_device()
    gpu.set_device("auto")
    try:
        _check_auto_device_hints(monkeypatch)
    finally:
        gpu.set_device(old)


def test_gpu_host_term_is_not_in_the_cpu_check(monkeypatch):
    """The CPU check counts only the dense CPU work space."""
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: validation.GPU_HOST_FIXED_BYTES)
    with pytest.warns(RuntimeWarning) as caught:
        validation.check_solve_memory(6000, "vlm", device="cpu")
    work = validation.dense_work_bytes(6000, "vlm")
    assert any(f"{work} bytes" in str(w.message) for w in caught)


def test_vlm_fixed_points_cache_terms():
    """The VLM fixed-points float64 device cache has 3 or 5 point sets up to 768 MiB.

    A lattice without hinge nodes has three point sets (the force points and
    the two leg midpoints), 72 bytes per unknown squared; a lattice with hinge
    nodes has five point sets, 120 bytes per unknown squared. The largest
    unknown count with the cache is 3344 and 2590.
    """
    assert validation.VLM_FIXED_POINTS_BYTES_PER_POINT_SET == 24
    assert validation.VLM_FIXED_POINTS_BYTES_PER_UNKNOWN2 == 3 * 24 == 72
    assert validation.VLM_FIXED_POINTS_CACHE_LIMIT_BYTES == 768 * 1024**2
    limit = validation.VLM_FIXED_POINTS_CACHE_LIMIT_BYTES
    for point_sets, per_unknown2, n_max in ((3, 72, 3344), (5, 120, 2590)):
        assert point_sets * validation.VLM_FIXED_POINTS_BYTES_PER_POINT_SET == per_unknown2
        assert per_unknown2 * n_max**2 <= limit
        assert per_unknown2 * (n_max + 1)**2 > limit
        assert validation.vlm_fixed_points_bytes(n_max, point_sets=point_sets) == per_unknown2 * n_max**2
        assert validation.vlm_fixed_points_bytes(n_max + 1, point_sets=point_sets) == 0
    assert validation.vlm_fixed_points_bytes(2000) == 72 * 2000**2
    assert validation.vlm_fixed_points_bytes(2000, point_sets=5) == 120 * 2000**2


def test_docs_gpu_device_table_matches_the_constants():
    """The GPU device table of docs/user/performance_limits.md comes from the code constants.

    The table gives the solvers with the CPU counts on the GPU. The lifting
    line has its measured device term in the generated block of the page
    (checked in tests/test_gpu_memory_peaks.py).
    """
    from pathlib import Path

    page = Path(__file__).resolve().parents[1] / "docs" / "user" / "performance_limits.md"
    lines = page.read_text(encoding="utf-8").splitlines()
    start = lines.index("| solver | GPU float32 bytes per n^2 | GPU float64 bytes per n^2 |")
    rows = {}
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        rows[cells[0]] = (int(cells[1]), int(cells[2]))
    itemsize = validation.GPU_PRECISION_ITEMSIZE
    assert rows == {name: (itemsize["float32"] * count, itemsize["float64"] * count)
                    for name, count in validation.DENSE_WORK_MATRICES.items()
                    if name not in validation.GPU_MEASURED_SOLVERS}
    assert set(rows) | set(validation.GPU_MEASURED_SOLVERS) == set(validation.DENSE_WORK_MATRICES)


def test_docs_name_the_gpu_host_term_and_the_vlm_cache():
    """The GPU host term and the VLM fixed-points cache numbers come from the constants."""
    from pathlib import Path

    page = Path(__file__).resolve().parents[1] / "docs" / "user" / "performance_limits.md"
    text = page.read_text(encoding="utf-8")
    assert f"{validation.GPU_HOST_FIXED_BYTES // 2**20} MiB" in text
    assert f"{validation.VLM_FIXED_POINTS_BYTES_PER_UNKNOWN2} bytes per unknown squared" in text
    hinge = 5 * validation.VLM_FIXED_POINTS_BYTES_PER_POINT_SET
    words = " ".join(text.split())
    assert f"{hinge} bytes per unknown squared" in words
    limit = validation.VLM_FIXED_POINTS_CACHE_LIMIT_BYTES
    assert f"a limit of {limit // 2**20} MiB" in words
    plain, kinked = (math.isqrt(limit // per) for per in (validation.VLM_FIXED_POINTS_BYTES_PER_UNKNOWN2, hinge))
    assert (f"The limit is at {plain:,} unknowns without hinge nodes and at {kinked:,} unknowns with them") in words


def test_docs_gpu_host_term_notes_the_matplotlib_import():
    """The GPU host constant notes that the largest measured peak included the matplotlib import.

    A sweep that does not plot no longer imports matplotlib, so the constant
    stays an upper bound for every process and covers a process that plots.
    """
    from pathlib import Path

    page = Path(__file__).resolve().parents[1] / "docs" / "user" / "performance_limits.md"
    text = " ".join(page.read_text(encoding="utf-8").split())
    assert f"{validation.GPU_HOST_FIXED_BYTES // 2**20} MiB" in text
    assert "imported matplotlib" in text
    assert "A sweep that does not plot no longer imports matplotlib" in text
    assert "upper bound for every process" in text


@pytest.mark.slow
@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear", "nonlinear_low_memory", "panel3d"])
def test_estimate_is_at_least_the_measured_slope(solver):
    """The estimate of each solver is at least the measured slope of its peak.

    Each solve runs in a fresh process (tracemalloc peak), at two sizes. The
    slope between the sizes cancels the constant of the process (imports,
    first compilation, mesh), so it is the work space in bytes per n^2. The
    estimate must be at least that slope: a smaller count fails.

    The peak also has terms linear in n (right-hand sides, per-panel arrays),
    so the pair slope of two sizes is up to about 1 % above the quadratic
    count; the tolerance covers that. The compiled kernels allocate their
    outputs inside compiled code, which tracemalloc does not see, so for the
    3D panel method (Numba backend) the measured slope is a lower bound.

    The case ``nonlinear_low_memory`` is the nonlinear lifting line with
    ``SolverSettings.nonlinear_low_memory=True``. Its slope is checked
    against the n-squared count of its estimate
    (:data:`ventorum.utils.validation.NONLINEAR_LOW_MEMORY_MATRICES`: the
    Jacobian and its LU copy); the block and state terms of its estimate are
    linear in n, and their part of the pair slope is inside the tolerance.
    """
    import os
    import subprocess
    import sys

    def measure(target: int) -> tuple[int, int]:
        code = _PEAK_CHILD.format(solver=solver, target=target)
        env = dict(os.environ, VENTORUM_DEVICE="cpu")
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                              env=env, timeout=1800)
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")), None)
        assert line is not None, proc.stderr[-2000:]
        _, n, peak = line.split()
        return int(n), int(peak)

    small, large = (500, 1000) if solver == "panel3d" else (2000, 4000)
    n_small, peak_small = measure(small)
    n_large, peak_large = measure(large)
    assert n_large > n_small
    slope = (peak_large - peak_small) / (n_large**2 - n_small**2)
    if solver == "nonlinear_low_memory":
        estimate = 8 * validation.NONLINEAR_LOW_MEMORY_MATRICES
    else:
        estimate = 8 * validation.DENSE_WORK_MATRICES[solver]
    assert slope <= 1.01 * estimate, f"{slope:.2f} B/n^2 above the estimate {estimate} B/n^2"


#: Child of :func:`test_estimate_is_at_least_the_measured_slope`: one solve in
#: a fresh process, then the unknown count and the tracemalloc peak.
_PEAK_CHILD = """
import tracemalloc

import ventorum as vt
from ventorum.solvers.core import _unknown_map
from ventorum.solvers.factory import make_solver

solver_name = {solver!r}
target = {target!r}
condition = vt.FlightCondition(V_inf=30.0, alpha=0.02)
low_memory = solver_name == "nonlinear_low_memory"
if low_memory:
    solver_name = "nonlinear"


def wing(count):
    return vt.LiftingSurface(
        semi_span=5.0,
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
        n_panels=count,
    )


if solver_name == "panel3d":
    from ventorum.solvers.panel3d import PanelMethodSolver

    settings = vt.SolverSettings(n_panels=target, n_chord=2, use_symmetry=True,
                                 panel_backend="numba", max_iterations=5)
    solver = PanelMethodSolver()
    surface = wing(target)

    def run():
        return solver.solve(surface, condition, settings)
    n = None
else:
    settings = vt.SolverSettings(n_panels=target, n_chord=1, use_symmetry=True, max_iterations=5,
                                 nonlinear_low_memory=low_memory)
    aircraft = vt.Aircraft(surfaces=[wing(target)])
    aircraft.compute_reference_values()
    solver = make_solver(solver_name)
    ref_point = aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, condition, None, ref_point)
    n = _unknown_map(lattice, condition, None, True).n
    S_ref, b_ref, c_ref = aircraft.S_ref, aircraft.b_ref, aircraft.c_ref

    def run():
        return solver.solve_lattice(lattice, condition, settings, S_ref, b_ref, c_ref,
                                    ref_point=ref_point)

tracemalloc.start()
result = run()
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
if n is None:
    n = len(result.details["mesh"].panels)
print("RESULT", n, peak)
"""


@pytest.mark.parametrize("yawed", [False, True])
def test_unknown_count_uses_the_body_branch_in_ground_effect(yawed):
    """A body in ground effect: the count is the one of the solve.

    The solve binds the body image per case and maps the lifting surfaces
    alone, with the symmetry of the body. A yawed body has no symmetry plane,
    so the count is the full panel count.
    """
    from ventorum.aero.system import ground_plane_from_condition
    from ventorum.bodies import SlenderBody
    from ventorum.bodies.coupling import surface_lattice
    from ventorum.solvers.lattice_base import _unknown_count

    body = SlenderBody(x=[-2.0, 0.0, 2.0], width=[0.0, 0.4, 0.0], height=[0.0, 0.4, 0.0],
                       yaw=0.1 if yawed else 0.0, name="Hull")
    tail = vt.LiftingSurface("Tail", semi_span=1.5, position=np.array([4.0, 0.0, 0.005]),
                             sections=[vt.WingSection(0.0, 0.6), vt.WingSection(1.0, 0.6)])
    condition = vt.FlightCondition(alpha=0.02, h=0.8)
    settings = vt.SolverSettings(n_panels=6, n_chord=3)
    aircraft = vt.Aircraft(surfaces=[_wing(), tail], bodies=[body])
    aircraft.compute_reference_values()
    solver = make_solver("vlm")
    rp = aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, condition, None, rp)
    ground = ground_plane_from_condition(lattice, condition, rp)
    model = lattice.geom_cache["body_model"]
    assert model.symmetric is (not yawed)
    expected = core._unknown_map(surface_lattice(lattice), condition, ground,
                                 settings.use_symmetry and model.symmetric).n
    assert _unknown_count(lattice, condition, ground, settings) == expected
    assert expected == (lattice.n_panels if yawed else lattice.n_panels // 2)
