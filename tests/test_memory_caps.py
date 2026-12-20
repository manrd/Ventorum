# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Memory caps of the batched solvers.

The cap of one chunk is the smallest of the tuned default and a share of the
available memory (:mod:`ventorum.utils.memory`). A machine with enough memory
keeps the default, so the chunks and the bits of the results do not change.
On a small machine the chunks are smaller and the bits stay the same. One
case above the memory budget gives a warning with its numbers and is solved
(owner decision: warn and solve when memory is short).
"""

from __future__ import annotations

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.system import wake_direction
from ventorum.hardware import detector, profile
from ventorum.solvers import core
from ventorum.solvers.factory import make_solver
from ventorum.utils import memory

MIB = 2**20


def _wing() -> vt.LiftingSurface:
    return vt.LiftingSurface(name="w", semi_span=4.0,
                             sections=[vt.WingSection(y_frac=0.0, chord=1.2),
                                       vt.WingSection(y_frac=1.0, chord=0.6)])


@pytest.fixture
def vlm_batch():
    """One VLM lattice and five free-air conditions with different wake directions."""
    ac = vt.Aircraft(surfaces=[_wing()])
    ac.compute_reference_values()
    rp = ac.moment_reference()
    settings = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=2)
    conds = [vt.FlightCondition(V_inf=30.0, alpha=float(a)) for a in np.radians([0.0, 2.0, 4.0, 6.0, 8.0])]
    lattice = make_solver("vlm").build(ac, settings, conds[0], None, rp)
    grounds = [None] * len(conds)
    wds = np.array([wake_direction(c, None, "freestream") for c in conds])
    n = core._unknown_map(lattice, conds[0], None, True).n
    return lattice, conds, grounds, wds, rp, n


@pytest.fixture
def llt_batch():
    """One lifting-line lattice and five free-air conditions."""
    ac = vt.Aircraft(surfaces=[_wing()])
    ac.compute_reference_values()
    rp = ac.moment_reference()
    settings = vt.SolverSettings(solver_type="linear", n_panels=12)
    conds = [vt.FlightCondition(V_inf=30.0, alpha=float(a)) for a in np.radians([0.0, 2.0, 4.0, 6.0, 8.0])]
    lattice = make_solver("linear").build(ac, settings, conds[0], None, rp)
    grounds = [None] * len(conds)
    wds = np.array([wake_direction(c, None, "freestream") for c in conds])
    n = core._unknown_map(lattice, conds[0], None, True).n
    return lattice, conds, grounds, wds, rp, n


def _same_bits(a, b) -> bool:
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.shape == b.shape and np.array_equal(a.view(np.uint64), b.view(np.uint64))


def test_batch_cap_follows_the_available_memory(monkeypatch):
    """Enough memory keeps 256 MiB; less memory lowers the cap; unknown memory keeps the default."""
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 48 * 2**30)
    assert memory.batch_cap_bytes() == memory.DEFAULT_BATCH_BYTES
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: None)
    assert memory.batch_cap_bytes() == memory.DEFAULT_BATCH_BYTES
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 2**30)
    assert memory.batch_cap_bytes() == 2**30 // memory.MEMORY_DIVISOR
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 16 * MIB)
    assert memory.batch_cap_bytes() == 2 * MIB
    # A tuned default below the memory share stays as it is.
    assert memory.batch_cap_bytes(1 * MIB) == 1 * MIB


def test_chunk_size_keeps_one_case(monkeypatch):
    """The chunk has at least one case, and no case when the batch is empty."""
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 48 * 2**30)
    assert memory.chunk_size(4 * MIB, 1000) == 64
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 2**30)   # cap 128 MiB
    assert memory.chunk_size(4 * MIB, 1000) == 32
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 16 * MIB)  # cap 2 MiB
    assert memory.chunk_size(4 * MIB, 1000) == 1
    assert memory.chunk_size(4 * MIB, 0) == 0


def test_llt_case_estimate_is_the_measured_peak():
    """The one-case estimate follows the measured peak: about 56 bytes per unknown squared.

    The peak holds the velocity tensor (24), the matrix (8), the solve
    workspace (8) and the temporaries of the influence and the solve.
    """
    for n in (10, 100, 250):
        assert core._llt_batch_case_bytes(n) == 56 * n * n


def test_batch_default_cap_is_shared():
    """The batch defaults are the one constant of memory.DEFAULT_BATCH_BYTES."""
    from ventorum.ground_effect import sweep as ge_sweep

    assert memory.DEFAULT_BATCH_BYTES == 256 * MIB
    assert core._VLM_BATCH_BYTES == memory.DEFAULT_BATCH_BYTES
    assert core._LLT_BATCH_BYTES == memory.DEFAULT_BATCH_BYTES
    assert ge_sweep._MAX_BATCH_BYTES == memory.DEFAULT_BATCH_BYTES


def test_ground_sweep_cap_follows_the_available_memory(monkeypatch):
    """The ground sweep cap is the tuned default, or a share of the memory when that is smaller."""
    from ventorum.ground_effect import sweep as ge_sweep

    monkeypatch.setattr(profile, "tuned_setting", lambda *a, **k: None)
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 48 * 2**30)
    assert ge_sweep._chunk_cap_bytes() == ge_sweep._MAX_BATCH_BYTES
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 2**30)
    assert ge_sweep._chunk_cap_bytes() == 2**30 // memory.MEMORY_DIVISOR


def test_vlm_chunks_follow_the_available_memory(vlm_batch, monkeypatch):
    """A small available memory gives smaller VLM chunks, with the same bits."""
    lattice, conds, grounds, wds, rp, n = vlm_batch
    full = core.solve_vlm_batch(lattice, conds, grounds, True, wds, rp)
    stacks = []
    real_solve = np.linalg.solve

    def recording_solve(a, b):
        stacks.append(np.shape(a))
        return real_solve(a, b)

    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 64 * n * n)  # cap: one case
    monkeypatch.setattr(np.linalg, "solve", recording_solve)
    chunked = core.solve_vlm_batch(lattice, conds, grounds, True, wds, rp)
    monkeypatch.undo()
    assert stacks == [(1, n, n)] * len(conds)
    for (g1, i1), (g2, i2) in zip(chunked, full):
        assert _same_bits(g1, g2)
        assert i1.converged == i2.converged


def test_llt_chunks_follow_the_available_memory(llt_batch, monkeypatch):
    """A small available memory gives smaller lifting-line chunks, with the same bits."""
    lattice, conds, grounds, wds, rp, n = llt_batch
    full = core.solve_llt_linear_batch(lattice, conds, grounds, True, wds, rp)
    per_case = core._llt_batch_case_bytes(n)
    stacks = []
    real_solve = np.linalg.solve

    def recording_solve(a, b):
        stacks.append(np.shape(a))
        return real_solve(a, b)

    # Cap of two cases: 2 * per_case * MEMORY_DIVISOR bytes of available memory.
    monkeypatch.setattr(detector, "_available_memory_bytes",
                        lambda: 2 * per_case * memory.MEMORY_DIVISOR)
    monkeypatch.setattr(np.linalg, "solve", recording_solve)
    chunked = core.solve_llt_linear_batch(lattice, conds, grounds, True, wds, rp)
    monkeypatch.undo()
    assert stacks and all(s == (2, n, n) for s in stacks[:-1]) and stacks[-1] == (1, n, n)
    for (g1, i1), (g2, i2) in zip(chunked, full):
        assert _same_bits(g1, g2)
        assert (i1.v_control is None and i2.v_control is None) or _same_bits(i1.v_control, i2.v_control)


def test_one_vlm_case_above_the_budget_warns_and_solves(vlm_batch, monkeypatch):
    """One VLM case above the memory budget warns with both numbers and is solved.

    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): the case is not refused.
    """
    lattice, conds, grounds, wds, rp, n = vlm_batch
    full = core.solve_vlm_batch(lattice, conds, grounds, True, wds, rp)
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 8 * n * n)
    with pytest.warns(RuntimeWarning, match="vortex-lattice batch") as record:
        short = core.solve_vlm_batch(lattice, conds, grounds, True, wds, rp)
    text = str(record[0].message)
    assert str(16 * n * n) in text and str(4 * n * n) in text
    for (g1, i1), (g2, i2) in zip(short, full):
        assert _same_bits(g1, g2)
        assert i1.converged == i2.converged


def test_one_llt_case_above_the_budget_warns_and_solves(llt_batch, monkeypatch):
    """One lifting-line case above the memory budget warns with both numbers and is solved.

    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): the case is not refused.
    """
    lattice, conds, grounds, wds, rp, n = llt_batch
    full = core.solve_llt_linear_batch(lattice, conds, grounds, True, wds, rp)
    per_case = core._llt_batch_case_bytes(n)
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 8 * n * n)
    with pytest.warns(RuntimeWarning, match="lifting-line batch") as record:
        short = core.solve_llt_linear_batch(lattice, conds, grounds, True, wds, rp)
    text = str(record[0].message)
    assert str(per_case) in text and str(4 * n * n) in text
    for (g1, i1), (g2, i2) in zip(short, full):
        assert _same_bits(g1, g2)
        assert (i1.v_control is None and i2.v_control is None) or _same_bits(i1.v_control, i2.v_control)


def test_failed_allocation_gives_the_estimate(monkeypatch):
    """A MemoryError of the allocation names the estimate and the memory, without a fallback."""
    with pytest.raises(MemoryError, match="estimate is about 1000 bytes.*2048 bytes"):
        with memory.allocation_guard("test solve", 1000, 2048):
            raise MemoryError("Unable to allocate array")
