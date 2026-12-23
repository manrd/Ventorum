"""The nonlinear sweep keeps the velocity tensors of one chunk only on the default path.

The tensors of the cases grow with the number of angles (one (n, n, 3) array
per case). The default sweep computes them one chunk at a time, under the cap
of the lifting-line batch, and each case gets the same bits as in one call.
With ``SolverSettings.nonlinear_low_memory=True`` it builds one blockwise
influence per case instead.
"""

from __future__ import annotations

import numpy as np

import ventorum as vt
from ventorum.solvers import core, nonlinear


def _wing(n_panels: int = 12):
    return vt.LiftingSurface(
        semi_span=3.0,
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
        n_panels=n_panels,
    )


def test_nonlinear_sweep_chunks_under_the_batch_cap(monkeypatch):
    """Force one case per chunk; the default path uses the full tensor and stays bit-identical."""
    wing = _wing()
    alphas = np.linspace(-2.0, 4.0, 5)
    full = vt.analyze_sweep(wing, alphas, solver="nonlinear", n_panels=12, n_jobs=1)

    calls = []
    real = nonlinear.llt_velocity_tensors

    def recording(lattice, umap, wake_dirs, grounds):
        calls.append(len(grounds))
        return real(lattice, umap, wake_dirs, grounds)

    def forbidden(*args, **kwargs):
        raise AssertionError("the blockwise influence must not be built on the default path")

    monkeypatch.setattr(nonlinear, "llt_velocity_tensors", recording)
    monkeypatch.setattr(nonlinear, "_llt_velocity_blocks", forbidden)
    # The cap allows one case only.
    monkeypatch.setattr(core, "_LLT_BATCH_BYTES", 1)
    chunked = vt.analyze_sweep(wing, alphas, solver="nonlinear", n_panels=12, n_jobs=1)

    assert calls == [1] * len(alphas)
    assert len(full) == len(chunked) == len(alphas)
    for one, other in zip(full, chunked):
        assert np.array_equal(one.details["gamma"], other.details["gamma"])
        assert one.totals.CL == other.totals.CL
        assert one.converged == other.converged


def test_low_memory_nonlinear_sweep_builds_one_blockwise_influence_per_case(monkeypatch):
    """With the option on, force one case per chunk; the sweep uses the blockwise influence."""
    wing = _wing()
    alphas = np.linspace(-2.0, 4.0, 5)
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=12)
    low = settings.clone()
    low.nonlinear_low_memory = True
    full = vt.analyze_sweep(wing, alphas, settings=settings, n_jobs=1)

    calls = []
    real = nonlinear._llt_velocity_blocks

    def recording(lattice, umap, wake_dir, ground):
        calls.append(ground)
        return real(lattice, umap, wake_dir, ground)

    def forbidden(*args, **kwargs):
        raise AssertionError("llt_velocity_tensors must not be called with nonlinear_low_memory=True")

    monkeypatch.setattr(nonlinear, "_llt_velocity_blocks", recording)
    monkeypatch.setattr(nonlinear, "llt_velocity_tensors", forbidden)
    monkeypatch.setattr(core, "llt_velocity_tensors", forbidden)
    # The cap allows one case only.
    monkeypatch.setattr(core, "_LLT_BATCH_BYTES", 1)
    chunked = vt.analyze_sweep(wing, alphas, settings=low, n_jobs=1)

    assert calls and len(calls) == len(alphas)
    assert len(full) == len(chunked) == len(alphas)
    for one, other in zip(full, chunked):
        assert np.array_equal(one.details["gamma"], other.details["gamma"])
        assert one.totals.CL == other.totals.CL
        assert one.converged == other.converged


def test_empty_nonlinear_batch_returns_no_results():
    """An empty case list returns [] as before (the chunk loop needs no step)."""
    from ventorum.solvers.factory import make_solver

    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=12)
    solver = make_solver("nonlinear")
    condition = vt.FlightCondition()
    lattice = solver.build(vt.Aircraft(surfaces=[_wing()]), settings, condition)
    assert solver.solve_circulation_batch(lattice, [], settings, [], np.zeros((0, 3))) == []


def test_chunk_size_grows_with_the_available_memory(monkeypatch):
    """The chunk holds as many cases as the cap allows, at least one."""
    n = 50
    per_case = core._llt_batch_case_bytes(n)
    monkeypatch.setattr(core, "_LLT_BATCH_BYTES", 10 * per_case)
    assert core.llt_batch_chunk_size(n, 100) == 10
    assert core.llt_batch_chunk_size(n, 4) == 4
    monkeypatch.setattr(core, "_LLT_BATCH_BYTES", 1)
    assert core.llt_batch_chunk_size(n, 100) == 1
    assert core.llt_batch_chunk_size(n, 0) == 0
