"""Check the CPU plan of independent viscous airfoil sequences."""

import threading
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ventorum.airfoil import airfoil
from ventorum.hardware import profile, tuner
from ventorum.panel2d import viscous_batch as batch
from ventorum.panel2d.viscous import solve_viscous
from ventorum.utils import parallel as par


@pytest.fixture
def cpu_plan(monkeypatch):
    """Use a two-core budget with no settings from the host profile."""
    settings = {}
    monkeypatch.setattr(par, "cpu_cores", lambda: 2)
    monkeypatch.setattr(par, "_warned", set())
    monkeypatch.setattr(profile, "active_profile", lambda: {"settings": settings})
    return settings


def test_panel2d_plan_is_independent_of_lattice_settings(cpu_plan):
    cpu_plan["batch"] = {"small": {"workers": 2, "threads": 1}}
    assert par._panel2d_plan(8) == par.ParallelPlan(1, 2, "default")
    cpu_plan["panel2d_batch"] = {"workers": 8, "threads": 4}
    assert par._panel2d_plan(8) == par.ParallelPlan(2, 1, "profile")
    assert par._panel2d_plan(1).workers == 1
    assert par._panel2d_plan(8, 1).workers == 1
    cpu_plan["panel2d_batch"] = {"workers": 1, "threads": 1}
    assert par._panel2d_plan(8) == par.ParallelPlan(1, 1, "profile")
    assert par._panel2d_plan(8, 2) == par.ParallelPlan(2, 1, "user")


@pytest.mark.parametrize("bad", [{"workers": False, "threads": 2}, {"workers": 2, "threads": "bad"},
                                 {"workers": 0, "threads": 1}, {"workers": 2, "threads": -1}])
def test_panel2d_invalid_profile_retains_serial_path(cpu_plan, bad):
    cpu_plan["panel2d_batch"] = bad
    with pytest.warns(RuntimeWarning, match="panel2d_batch"):
        assert par._panel2d_plan(2).source == "default"


@pytest.mark.parametrize("tuned,dtype", [(False, torch.float64), (True, torch.float32)])
def test_untuned_and_float32_batches_keep_the_pass_order(cpu_plan, monkeypatch, tuned, dtype):
    if tuned:
        cpu_plan["panel2d_batch"] = {"workers": 2, "threads": 1}
    coords = airfoil("0012", n_points=81).coords
    # A ground contact needs no Newton solves.
    cases = [batch.ViscousCase(coords, 0.0, re, height=0.01) for re in (1e6, 2e6)]
    calls = []
    attempt = batch._pass

    def record(items, backend, upward):
        calls.append((len(items), upward))
        attempt(items, backend, upward)

    monkeypatch.setattr(batch, "_pass", record)
    with pytest.warns(UserWarning, match="touches the ground"):
        result = batch.solve_viscous_batch(cases, device="cpu", dtype=dtype)
    assert calls == [(2, True)]
    assert not result.converged.any()


def test_workers_apply_the_torch_limit_and_do_not_nest(cpu_plan):
    cpu_plan["panel2d_batch"] = {"workers": 2, "threads": 1}
    before = torch.get_num_threads(), par.kernel_threads()
    ready = threading.Barrier(2, timeout=15)

    def run(i):
        ready.wait()
        nested = par._panel2d_plan(2)
        assert nested == par.ParallelPlan(1, 1, "nested")
        assert par._run_panel2d_cases(abs, [-i], nested) == [i]
        assert (torch.get_num_threads(), par.kernel_threads()) == (1, 1)
        return i, threading.get_ident()

    rows = par._run_panel2d_cases(run, [0, 1], par._panel2d_plan(2))
    assert [row[0] for row in rows] == [0, 1]
    assert rows[0][1] != rows[1][1]
    assert (torch.get_num_threads(), par.kernel_threads()) == before


@pytest.mark.parametrize("workers", [1, 2])
def test_failed_worker_restores_thread_counts(cpu_plan, workers):
    cpu_plan["panel2d_batch"] = {"workers": workers, "threads": 1}
    before = torch.get_num_threads(), par.kernel_threads()

    def fail(_):
        assert (torch.get_num_threads(), par.kernel_threads()) == (1, 1)
        raise ValueError("case failed")

    with pytest.raises(ValueError, match="case failed"):
        par._run_panel2d_cases(fail, [0, 1], par._panel2d_plan(2))
    assert (torch.get_num_threads(), par.kernel_threads()) == before
    assert par._panel2d_plan(2).source == "profile"


def test_two_kernel_threads_keep_the_serial_lu(cpu_plan, monkeypatch):
    """Keep LU arithmetic fixed when the profile changes the row split."""
    from ventorum.panel2d import _elimination

    seen = []
    check = _elimination.check_parallel

    def record(*args):
        seen.append((torch.get_num_threads(), par.kernel_threads()))
        return check(*args)

    monkeypatch.setattr(_elimination, "check_parallel", record)
    shape = airfoil("0012", n_points=121)
    cases = [batch.ViscousCase(shape, 0., re) for re in (1e6, 2e6)]
    before = torch.get_num_threads(), par.kernel_threads()
    serial = [solve_viscous(shape, 0., c.Re) for c in cases]
    cpu_plan["panel2d_batch"] = {"workers": 1, "threads": 2}
    results = batch.solve_viscous_batch(cases, device="cpu")
    assert seen and set(seen) == {(1, 2)}
    assert (torch.get_num_threads(), par.kernel_threads()) == before
    for row, ref in zip(results, serial):
        _check_bits(vars(row), vars(ref))


def _check_bits(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _check_bits(actual[key], expected[key])
        return
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.tobytes() == b.tobytes()


def test_parallel_sequences_match_the_sequential_sweeps(cpu_plan, monkeypatch):
    """Interleave two airfoils with warm starts. Repeat one angle and include one failure."""
    shapes = [airfoil(name).repanel(n_panels=80).coords for name in ("0012", "2412")]
    angles = [1.0, 0.0, -1.0]
    cases = [batch.ViscousCase(shapes[i], a, re) for a in angles for i, re in enumerate((1e6, 2e6))]
    cases += [cases[0], batch.ViscousCase(shapes[0], 3.0, 1e6, work_budget=1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        serial = [solve_viscous(c, angles, re) for c, re in zip(shapes, (1e6, 2e6))]
    cpu_plan["panel2d_batch"] = {"workers": 2, "threads": 1}
    counts = []
    original = par._run_panel2d_cases

    def record(fn, items, plan):
        counts.append((len(items), plan.workers))
        return original(fn, items, plan)

    monkeypatch.setattr(par, "_run_panel2d_cases", record)
    with pytest.warns(UserWarning, match="did not converge"):
        result = batch.solve_viscous_batch(cases, device="cpu")
    assert counts == [(3, 2)]
    assert result.converged.tolist() == [True] * 7 + [False]
    for i, row in enumerate(result[:6]):
        expected = serial[i % 2]
        for field in batch.vs._FIELDS:
            _check_bits(getattr(row, field), getattr(expected, field)[i // 2])
    _check_bits(vars(result[6]), vars(result[0]))
    assert not np.shares_memory(result[6].Cp, result[0].Cp)
    assert result[-1].newton_iterations <= 1


def test_panel2d_tuner_skips_quick_and_single_core():
    assert tuner._measure_panel2d(True, 2, print)[0] == {}
    assert tuner._measure_panel2d(False, 1, print)[0] == {}


@pytest.mark.parametrize("failed", [True, False])
def test_panel2d_tuner_keeps_no_entry_without_serial_parity(monkeypatch, failed):
    monkeypatch.setattr("ventorum.hardware.detector._available_memory_bytes", lambda: 2**32)
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    monkeypatch.setattr(tuner, "_time", lambda *args: pytest.fail("A rejected plan must not run."))

    def solve(cases, *, device):
        serial = len(cases) == 2
        return [SimpleNamespace(converged=not failed, iterations=int(serial)) for _ in cases]

    monkeypatch.setattr(batch, "solve_viscous_batch", solve)
    entry, data = tuner._measure_panel2d(False, 2, print)
    assert not entry
    assert "skipped" in data
    if not failed:
        assert data["rejected"]


@pytest.mark.parametrize("different", [False, True])
def test_panel2d_tuner_checks_results_before_choosing_workers(monkeypatch, different):
    """Mock the clock. Reject the fastest plan if it changes even one wake value."""
    monkeypatch.setattr("ventorum.hardware.detector._available_memory_bytes", lambda: 2**32)
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    measured = []

    def solve(cases, *, device):
        assert device == "cpu"
        entry = profile.tuned_setting("panel2d_batch", default={})
        change = different and entry.get("workers") == 2
        return [SimpleNamespace(converged=True, Cl=c.alpha, wake={"x": np.array([float(change)])})
                for c in cases]

    def synthetic_time(fn, repeats):
        assert repeats > 1
        assert len(fn()) >= 4
        entry = profile.tuned_setting("panel2d_batch")
        pair = entry["workers"], entry["threads"]
        measured.append(pair)
        return {(1, 1): 2.0, (1, 2): 3.0, (2, 1): 1.0}[pair]

    monkeypatch.setattr(batch, "solve_viscous_batch", solve)
    monkeypatch.setattr(tuner, "_time", synthetic_time)
    old = profile._cached
    setting, data = tuner._measure_panel2d(False, 2, print)
    assert profile._cached is old
    assert (1, 1) in measured and (1, 2) in measured
    assert ((2, 1) in measured) is not different
    assert setting == {"workers": 1 if different else 2, "threads": 1}
    assert len(data["seconds"]) == len(measured)
    assert bool(data["rejected"]) is different


def test_overlapping_lu_contexts_restore_each_caller():
    """Both callers already have a torch runtime when the first limit starts."""
    ready = threading.Barrier(2, timeout=15)
    first_in, second_in, first_out = (threading.Event() for _ in range(3))
    seen = {}

    def call(first):
        before = torch.get_num_threads()
        ready.wait()
        if not first:
            assert first_in.wait(15)
        with par._panel2d_lu():
            if first:
                first_in.set()
                assert second_in.wait(15)
            else:
                second_in.set()
                assert first_out.wait(15)
            inside = torch.get_num_threads()
        seen[first] = (before, inside, torch.get_num_threads())
        if first:
            first_out.set()

    workers = [threading.Thread(target=call, args=(first,)) for first in (True, False)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert len(seen) == 2
    for before, inside, after in seen.values():
        assert inside == 1
        assert before == after


def test_nested_lu_context_sets_one_thread_once_and_restores_at_the_outer_exit():
    """Nested entries keep one torch thread inside and restore the saved count after the outer exit."""
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(max(2, old))
        saved = torch.get_num_threads()
        assert saved >= 2
        seen = []
        with par._panel2d_lu():
            seen.append(torch.get_num_threads())
            with par._panel2d_lu():
                seen.append(torch.get_num_threads())
                with par._panel2d_lu():
                    seen.append(torch.get_num_threads())
            seen.append(torch.get_num_threads())
            assert par._local_lu.depth == 1
        assert seen == [1, 1, 1, 1]
        assert par._local_lu.depth == 0
        assert torch.get_num_threads() == saved
    finally:
        torch.set_num_threads(old)


def test_unmeasured_worker_count_does_not_enable_parallel_rows(cpu_plan):
    plan = par.ParallelPlan(2, 1, "user")
    assert par._run_panel2d_cases(lambda _: par._panel2d_parallel_rows(), [0, 1], plan) == [False, False]
    # Exercise the policy with a larger virtual budget without starting a larger pool.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(par, "cpu_cores", lambda: 8)
        assert par._panel2d_plan(2, workers=2).threads_per_worker == 1
