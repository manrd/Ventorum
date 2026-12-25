"""A short GPU device memory falls back to the CPU with a warning.

The owner decided that a case that needs more memory than is available is not
refused: Ventorum warns and solves it. These tests patch the device memory
estimate, so the fallback runs without a large allocation. The tests marked
gpu need CUDA for the real GPU path; the others patch the estimate only.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.gpu import memory
from ventorum.panel3d import gpu as panel_gpu
from ventorum.solvers.panel3d import PanelMethodSolver
from ventorum.utils import validation


def _wing(n_panels: int = 6):
    return vt.LiftingSurface(
        semi_span=3.0,
        sections=[vt.WingSection(0.0, 1.0, shape="0012"), vt.WingSection(1.0, 1.0, shape="0012")],
        n_panels=n_panels,
    )


def _memory_warnings(caught) -> list:
    return [w for w in caught if "memory" in str(w.message).lower()]


# ------------------------------------------------------------------ CPU tests
@pytest.mark.parametrize("solver", ["vlm", "panel3d"])
def test_check_solve_memory_on_the_gpu_uses_device_memory_and_precision(monkeypatch, solver):
    """A GPU check compares the device term of float32 or float64 with the free device memory."""
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 10**12)
    n = 500
    small, large = (validation.gpu_dense_work_bytes(n, solver, itemsize=itemsize) for itemsize in (4, 8))
    if solver == "panel3d":
        count = validation.DENSE_WORK_MATRICES[solver]
        assert (small, large) == (4 * n**2 * count, 8 * n**2 * count)
    # float32 just fits, float64 does not.
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: small)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validation.check_solve_memory(n, solver, device="gpu", dtype="float32")
        validation.check_solve_memory(n, solver, device="gpu", dtype="float64")
    messages = [str(w.message) for w in _memory_warnings(caught)]
    assert large > small and len(messages) == 1
    assert f"{large} bytes" in messages[0]
    assert "device memory" in messages[0] and "float64" in messages[0]


def test_check_solve_memory_on_the_cpu_is_unchanged(monkeypatch):
    """Without a GPU device the check keeps the physical memory and float64."""
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 10**6)
    called = []
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: called.append(True) or 10**12)
    with pytest.warns(RuntimeWarning, match="float64"):
        validation.check_solve_memory(300, "vlm", device="cpu")
    assert not called


def test_auto_device_early_check_uses_host_memory_and_does_not_ask_the_gpu(monkeypatch):
    """Under auto the early check uses the host memory and float64 arrays, without asking the GPU.

    It does not call gpu.available() or query the free device memory: the
    GPU path checks the device memory after its dispatch decision. With the
    host limit at the float64 dense work space the check gives no warning;
    one byte less warns about the host memory.
    """
    monkeypatch.setattr(gpu, "_device", "auto")

    def refused(*args, **kwargs):
        raise AssertionError("the auto early memory check asked the GPU")

    monkeypatch.setattr(gpu, "available", refused)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", refused)
    n = 6000
    work = validation.dense_work_bytes(n, "vlm")
    assert work == 8 * n**2 * validation.DENSE_WORK_MATRICES["vlm"]
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: work)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validation.check_solve_memory(n, "vlm")
    assert _memory_warnings(caught) == []
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: work - 1)
    with pytest.warns(RuntimeWarning, match="float64") as caught:
        validation.check_solve_memory(n, "vlm")
    message = str(caught[0].message)
    assert f"{work} bytes" in message and "host memory" in message


def test_check_solve_memory_accepts_a_numpy_scalar_type(monkeypatch):
    """A numpy scalar type as dtype gives its element size, as a numpy dtype does."""
    monkeypatch.setattr(gpu, "_device", "gpu")
    n = 300
    small, large = (validation.gpu_dense_work_bytes(n, "vlm", itemsize=itemsize) for itemsize in (4, 8))
    # float32 just fits, float64 does not.
    assert large > small
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: small)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validation.check_solve_memory(n, "vlm", dtype=np.float32)
    assert _memory_warnings(caught) == []
    with pytest.warns(RuntimeWarning, match="float64"):
        validation.check_solve_memory(n, "vlm", dtype=np.float64)


def test_forced_gpu_setting_checks_the_device(monkeypatch):
    """VENTORUM_DEVICE=gpu makes the check use the device memory without a hint."""
    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float32")
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 1)
    with pytest.warns(RuntimeWarning, match="device memory"):
        validation.check_solve_memory(10, "vlm")


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear", "panel3d"])
def test_host_only_check_leaves_the_device_memory_to_the_gpu_path(monkeypatch, solver):
    """With ``host_only`` the check of a GPU solve compares only its host term and does not read the device (CPU test).

    The solvers check before the GPU path runs. The GPU path checks the
    device memory itself and falls back with one warning, so an early
    warning that the solve continues would be false. A forced GPU that is
    not usable solves on the CPU: the check then counts the CPU work space.
    """

    def refused(device=None):
        raise AssertionError("the early check read the device memory")

    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", refused)
    n = 300
    host = validation.gpu_host_bytes(n, solver)
    work = validation.dense_work_bytes(n, solver)
    assert host > work
    for device in (None, "gpu"):
        monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: host)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            validation.check_solve_memory(n, solver, device=device, host_only=True)
        assert _memory_warnings(caught) == []
        monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: host - 1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            validation.check_solve_memory(n, solver, device=device, host_only=True)
        messages = [str(w.message) for w in _memory_warnings(caught)]
        assert len(messages) == 1 and f"{host} bytes" in messages[0] and "GPU runtime buffers" in messages[0]
    # The GPU cannot run: the CPU work space decides.
    monkeypatch.setattr(gpu, "available", lambda: False)
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: work - 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validation.check_solve_memory(n, solver, host_only=True)
    messages = [str(w.message) for w in _memory_warnings(caught)]
    assert len(messages) == 1 and f"{work} bytes" in messages[0] and "in host memory" in messages[0]


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("solver_name", ["vlm", "linear", "nonlinear"])
def test_forced_gpu_lattice_gives_one_warning_for_a_short_device_memory(monkeypatch, solver_name, batch):
    """The build and the solve with a forced GPU give one warning in total: the CPU fallback (CPU test).

    The free device memory is one byte, and the group solve raises as its
    device check does. Before the change, the check of the build and the
    check of the solve each said that the solve continues, and then the case
    went to the CPU.
    """
    from ventorum.gpu import pipeline
    from ventorum.solvers.factory import make_solver

    def short(*args, **kwargs):
        raise memory.DeviceMemoryShort("The test system", 2**20, 1, "cuda:0")

    monkeypatch.setattr(pipeline, "_solve_group", short)
    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "use_gpu", lambda *a, return_reason=False, **k: (True, "test") if return_reason else True)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 1)
    condition = vt.FlightCondition(alpha=0.02)
    settings = vt.SolverSettings(solver_type=solver_name, n_panels=6, max_iterations=10)
    aircraft = vt.Aircraft(surfaces=[_wing()])
    aircraft.compute_reference_values()
    solver, ref_point = make_solver(solver_name), aircraft.moment_reference()
    refs = (aircraft.S_ref, aircraft.b_ref, aircraft.c_ref)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lattice = solver.build(aircraft, settings, condition, None, ref_point)
        result = (solver.solve_batch(lattice, [condition, condition], settings, *refs, ref_point=ref_point)[1] if batch
                  else solver.solve_lattice(lattice, condition, settings, *refs, ref_point=ref_point))
    assert result.details["dispatch"]["device"] == "cpu"
    messages = [str(w.message) for w in _memory_warnings(caught)]
    assert len(messages) == 1 and "falls back to the CPU" in messages[0], messages


def test_device_memory_short_text_and_reason():
    """The error text and the dispatch reason give the estimate, the free memory and the device."""
    exc = memory.DeviceMemoryShort("The test system", 2 * 2**20, 2**20, "cuda:0", hint="A hint.")
    assert isinstance(exc, MemoryError)
    assert "2.0 MiB" in exc.message() and "1.0 MiB" in exc.message() and "cuda:0" in exc.message()
    assert exc.message().endswith("A hint.")
    reason = memory.device_memory_reason(exc)
    assert "device memory short" in reason and "solved on the cpu" in reason
    assert "2.0 MiB" in reason and "1.0 MiB" in reason
    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        assert memory.warn_device_memory_fallback(exc, "The test solve") == reason


def test_is_out_of_memory_sees_a_device_memory_short():
    from ventorum.gpu.pipeline import is_out_of_memory

    assert is_out_of_memory(memory.DeviceMemoryShort("x", 2, 1, "cuda:0"))
    assert not is_out_of_memory(ValueError("not a memory error"))


# ------------------------------------------------------------------ result notes of the fallbacks
def _short_reason() -> str:
    """Return the dispatch reason of a device memory check of 1 MiB against 0.5 MiB free."""
    return memory.device_memory_reason(memory.DeviceMemoryShort("The test system", 2**20, 2**19, "cuda:0"))


def test_device_memory_note_gives_the_device_reason():
    """The note of a device-memory fallback names the CPU fallback and contains the device reason."""
    reason = _short_reason()
    note = memory.device_memory_note(reason)
    assert note.startswith(memory.NOTE_DEVICE_MEMORY)
    assert "solved on the CPU" in note and reason in note
    assert "1.0 MiB" in note and "0.5 MiB" in note and "cuda:0" in note
    assert memory.is_memory_fallback_reason(reason)
    # The reason of one GPU out-of-memory error (3D panel and relaxed wake) is a memory fallback too.
    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        oom = memory.warn_out_of_memory_fallback(MemoryError("CUDA out of memory. Tried to allocate 2.00 MiB."))
    assert memory.is_memory_fallback_reason(oom)
    assert oom in memory.device_memory_note(oom)
    # Two out-of-memory errors of the lattice path have their own note.
    from ventorum.gpu.pipeline import REASON_OUT_OF_MEMORY

    assert not memory.is_memory_fallback_reason(REASON_OUT_OF_MEMORY)
    for other in (None, "", "device setting is gpu", "auto: GPU cost model 1.0 ms >= CPU 0.5 ms"):
        assert not memory.is_memory_fallback_reason(other)


def test_add_device_memory_note_keeps_the_trust_score_and_the_coefficients():
    """The note goes to the notes and the trust warnings once; the score, rating and totals do not change."""
    wing = _wing()
    result = vt.analyze(wing, vt.FlightCondition(alpha=0.02), vt.SolverSettings(n_panels=6, n_chord=1))
    trust = result.totals.trust
    score, level, cl = trust.score, trust.rating, result.totals.CL
    warnings_before = list(trust.warnings)
    notes_before = list(result.details.get("notes", []))
    reason = _short_reason()
    note = memory.device_memory_note(reason)
    assert memory.add_device_memory_note([result], reason) == [result]
    memory.add_device_memory_note([result], reason)
    assert result.details["notes"] == [*notes_before, note]
    assert trust.warnings == [*warnings_before, note]
    assert (trust.score, trust.rating, result.totals.CL) == (score, level, cl)


def _memory_note(result) -> str:
    """Return the one note of a device-memory fallback; check that it gives the device reason.

    The note is in ``details["notes"]`` and in the trust warnings, and it ends
    with the fallback reason of the dispatch record (the estimate, the free
    memory and the device, or the GPU out-of-memory error).
    """
    notes = [n for n in result.details["notes"] if n.startswith(memory.NOTE_DEVICE_MEMORY)]
    assert len(notes) == 1, result.details["notes"]
    assert [w for w in result.totals.trust.warnings if w.startswith(memory.NOTE_DEVICE_MEMORY)] == notes
    reason = result.details["dispatch"]["reason"]
    start = max(reason.rfind("gpu: device memory short ("), reason.rfind("gpu: out of memory ("))
    assert start >= 0, reason
    assert notes[0] == memory.device_memory_note(reason[start:])
    return notes[0]


def _gpu_dispatch(monkeypatch):
    """Send every lattice solve to the GPU path without a GPU (the device setting stays "auto")."""
    monkeypatch.setattr(gpu, "_device", "auto")

    def use(*args, return_reason=False, **kwargs):
        return (True, "the test sends the case to the GPU") if return_reason else True

    monkeypatch.setattr(gpu, "use_gpu", use)


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("solver_name", ["vlm", "linear", "nonlinear"])
def test_lattice_device_memory_fallback_adds_the_note(monkeypatch, solver_name, batch):
    """A device-memory fallback of the lattice and lifting-line paths adds the result note (CPU test).

    The GPU group solve finds the device memory short (it raises, as the
    device check of ``_solve_group`` does), so the test runs without a GPU.
    The note with the device reason goes to ``details["notes"]`` and to the
    trust warnings. The coefficients, the trust score and the rating are
    those of the CPU solve, which has no such note.
    """
    from ventorum.gpu import pipeline
    from ventorum.solvers.factory import make_solver

    # No allocator counters: the path cannot know that a release does not help.
    monkeypatch.setattr(memory, "_allocated_bytes", lambda: None)
    calls = []

    def short(*args, **kwargs):
        calls.append(True)
        raise memory.DeviceMemoryShort("The test system", 2**20, 2**19, "cuda:0")

    monkeypatch.setattr(pipeline, "_solve_group", short)
    _gpu_dispatch(monkeypatch)
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02)
    settings = vt.SolverSettings(solver_type=solver_name, n_panels=6, use_symmetry=True, max_iterations=10)
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    solver = make_solver(solver_name)
    ref_point = aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, condition, None, ref_point)

    def solve():
        if batch:
            return solver.solve_batch(lattice, [condition], settings, aircraft.S_ref, aircraft.b_ref,
                                      aircraft.c_ref, ref_point=ref_point)[0]
        return solver.solve_lattice(lattice, condition, settings, aircraft.S_ref, aircraft.b_ref,
                                    aircraft.c_ref, ref_point=ref_point)

    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        result = solve()
    assert len(calls) == 2
    reason = result.details["dispatch"]["reason"]
    assert result.details["dispatch"]["device"] == "cpu" and reason == _short_reason()
    note = memory.device_memory_note(reason)
    assert result.details["notes"].count(note) == 1
    assert result.totals.trust.warnings.count(note) == 1
    monkeypatch.setattr(gpu, "_device", "cpu")
    cpu = solve()
    assert not any(n.startswith(memory.NOTE_DEVICE_MEMORY) for n in cpu.details["notes"])
    assert result.totals.CL == cpu.totals.CL
    assert (result.totals.trust.score, result.totals.trust.rating) == (cpu.totals.trust.score, cpu.totals.trust.rating)
    np.testing.assert_array_equal(result.details["gamma"], cpu.details["gamma"])


class _Tries:
    """A group solve of the GPU path that raises the errors of *errors*, one per try, and the count of the releases.

    The lattice has device data from an earlier solve at the first try. An
    out-of-memory error leaves device data again: the solve failed after its
    first allocations. The device check comes before them.
    """

    KEY = ("gpu_lattice", "cuda:0", "float32", "warp")

    def __init__(self, monkeypatch, errors):
        from ventorum.gpu import pipeline

        self.errors, self.tries, self.releases, self.lattice = iter(errors), 0, 0, None
        monkeypatch.setattr(pipeline, "_solve_group", self._group)
        real = memory.release

        def release():
            self.releases += 1
            return real()

        monkeypatch.setattr(memory, "release", release)
        _gpu_dispatch(monkeypatch)

    def _group(self, solver, lattice, *args, **kwargs):
        self.tries += 1
        self.lattice = lattice
        error = next(self.errors)
        if self.tries == 1 or not isinstance(error, memory.DeviceMemoryShort):
            lattice.geom_cache.setdefault(self.KEY, object())
        raise error

    def analyze(self):
        """Solve a small linear lifting line; return the result and the texts of its memory warnings."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = vt.analyze(_wing(), vt.FlightCondition(alpha=0.02), vt.SolverSettings(solver_type="linear", n_panels=6))
        assert result.details["dispatch"]["device"] == "cpu"
        return result, [str(w.message) for w in _memory_warnings(caught)]


@pytest.mark.parametrize("allocated, tenuon, full_mib, tries", [
    (None, 0, 1.0, 2),         # no counters: a release can help
    (2**19, 0, 1.0, 2),        # the live tensors are just enough
    (2**19 - 1, 0, 1.0, 1),    # one byte too few: the case can never fit
    (2**20, 0, 2.0, 1),        # it fits only next to the device data that a release drops
    (0, 8, 1.0, 2),            # Tenuon geometry is outside the counters: a release can help
])
def test_lattice_path_releases_the_cached_data_only_when_that_can_help(monkeypatch, allocated, tenuon, full_mib, tries):
    """A case that can never fit goes to the CPU at once and keeps the cached GPU data (CPU test).

    The check needs 1 MiB and finds 0.5 MiB free. A release frees at most
    the live tensors of the process. After the last try the path does not
    release: the CPU solves the case. Before the change, each such solve
    released the data of all cached lattices twice.
    """
    monkeypatch.setattr(memory, "_allocated_bytes", lambda: allocated)
    monkeypatch.setattr(memory, "tenuon_geometry_bytes", lambda: tenuon)
    error = memory.DeviceMemoryShort("The test system", 2**20, 2**19, "cuda:0", full_bytes=int(full_mib * 2**20))
    run = _Tries(monkeypatch, [error, error])
    result, texts = run.analyze()
    assert (run.tries, run.releases) == (tries, tries - 1)
    assert len(texts) == 1 and "falls back to the CPU" in texts[0]
    assert result.details["dispatch"]["reason"] == memory.device_memory_reason(error)
    _memory_note(result)
    # The data of the lattice stay when no release was made.
    assert (_Tries.KEY in run.lattice.geom_cache) == (tries == 1)
    run.lattice.geom_cache.pop(_Tries.KEY, None)


@pytest.mark.parametrize("first, second", [("short", "oom"), ("oom", "short"), ("short", "short"), ("oom", "oom")])
def test_lattice_path_names_the_memory_problem_of_its_last_try(monkeypatch, first, second):
    """Two tries give one warning, one note and one release, with the right problem (CPU test).

    One out-of-memory error after a short device memory is not an
    out-of-memory error twice.
    """
    from ventorum.gpu import pipeline

    monkeypatch.setattr(memory, "_allocated_bytes", lambda: None)
    errors = {"short": memory.DeviceMemoryShort("The test system", 2**20, 2**19, "cuda:0"),
              "oom": MemoryError("CUDA out of memory. Tried to allocate 2.00 MiB.\nMore text.")}
    run = _Tries(monkeypatch, [errors[first], errors[second]])
    result, texts = run.analyze()
    assert (run.tries, run.releases) == (2, 1)
    assert len(texts) == 1, texts
    reason = result.details["dispatch"]["reason"]
    if (first, second) == ("oom", "oom"):
        assert "ran out of memory twice" in texts[0] and reason == pipeline.REASON_OUT_OF_MEMORY
        assert result.details["notes"].count(pipeline.NOTE_OUT_OF_MEMORY) == 1
        assert result.totals.trust.warnings.count(pipeline.NOTE_OUT_OF_MEMORY) == 1
    else:
        assert "falls back to the CPU" in texts[0] and "twice" not in texts[0] + reason
        note = _memory_note(result)
        problem = errors["short"].what if second == "short" else "CUDA out of memory. Tried to allocate 2.00 MiB."
        assert problem in texts[0] and problem in reason and problem in note
        assert pipeline.NOTE_OUT_OF_MEMORY not in result.details["notes"]
    # The release after the first try drops the device data of the lattice. A second out-of-memory
    # error leaves data that the CPU solve does not use: they are dropped too.
    assert _Tries.KEY not in run.lattice.geom_cache


def test_each_group_of_a_batch_checks_the_present_free_memory(monkeypatch):
    """The device check of a second group of cases reads the free memory after the first group (CPU test).

    A symmetric case and a case with sideslip form two groups. The first
    group keeps its device data, so less memory is free for the second one.
    Before the change the second check used the value from before the first
    group. A batch with one group makes one query.
    """
    import time

    from ventorum.gpu import pipeline
    from ventorum.solvers.factory import make_solver

    _gpu_dispatch(monkeypatch)
    free = iter([400, 349])
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: next(free))
    seen = []

    def group(solver, lattice, conditions, *args, **kwargs):
        seen.append((len(conditions), validation._free_device_memory(), validation._free_device_memory()))
        return (None, None, None, {}), None

    monkeypatch.setattr(pipeline, "_solve_group", group)
    monkeypatch.setattr(pipeline, "_results", lambda solver, lattice, conditions, *a, **k: [object()] * len(conditions))
    aircraft = vt.Aircraft(surfaces=[_wing()])
    aircraft.compute_reference_values()
    settings = vt.SolverSettings(solver_type="linear", n_panels=6)
    conditions = [vt.FlightCondition(alpha=a, beta=b) for a, b in ((0.02, 0.0), (0.04, 0.0), (0.04, 0.1))]
    solver, ref_point = make_solver("linear"), aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, conditions[0], None, ref_point)
    refs = (aircraft.S_ref, aircraft.b_ref, aircraft.c_ref)
    with validation._memory_query_scope():
        results, _ = pipeline.solve_batch(solver, lattice, conditions, settings, *refs, ref_point, 0, False,
                                          time.perf_counter(), return_reason=True)
    assert len(results) == 3
    assert seen == [(2, 400, 400), (1, 349, 349)]


@pytest.mark.parametrize("bodies", [False, True])
@pytest.mark.parametrize("solver_name", ["vlm", "linear", "nonlinear"])
def test_ground_sweep_device_memory_fallback_adds_the_note_to_each_case(monkeypatch, solver_name, bodies):
    """Each case of a ground sweep that falls back has the note once, also with a slender body (CPU test).

    A sweep with a body in ground effect solves its cases one by one on the
    CPU, on another branch than the batch of the lifting surfaces alone.
    """
    from ventorum.bodies import SlenderBody
    from ventorum.gpu import pipeline
    from ventorum.ground_effect import GroundEffectSweep

    def short(*args, **kwargs):
        raise memory.DeviceMemoryShort("The test system", 2**20, 2**19, "cuda:0")

    monkeypatch.setattr(pipeline, "_solve_group", short)
    _gpu_dispatch(monkeypatch)
    body = SlenderBody(x=[-2.0, 0.0, 2.0], width=[0.0, 0.3, 0.0], height=[0.0, 0.3, 0.0], name="Hull")
    aircraft = vt.Aircraft(surfaces=[vt.LiftingSurface(n_panels=6)], bodies=[body] if bodies else [])
    settings = vt.SolverSettings(solver_type=solver_name, n_panels=6, n_chord=1, max_iterations=30)

    def run():
        sweep = GroundEffectSweep(aircraft, settings=settings, backend="serial")
        return sweep.run_sweep([4.0, 6.0], [2.0, 4.0], compute_strike_limit=False).results

    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        results = run()
    assert len(results) == 4
    note = memory.device_memory_note(_short_reason())
    for case in results:
        assert case.solver_result.details["dispatch"]["reason"] == _short_reason()
        assert _memory_note(case.solver_result) == note
    monkeypatch.setattr(gpu, "_device", "cpu")
    for case, cpu in zip(results, run(), strict=True):
        assert case.CL == cpu.CL
        assert not any(n.startswith(memory.NOTE_DEVICE_MEMORY) for n in cpu.solver_result.details["notes"])


def test_combined_memory_notes_give_one_note_per_kind():
    """A result of several solves gets the first memory note of each kind; it says when only a part of them have it."""
    from ventorum.gpu.pipeline import NOTE_OUT_OF_MEMORY

    first, second = (memory.device_memory_note(memory.device_memory_reason(
        memory.DeviceMemoryShort("The test system", 2**20, free, "cuda:0"))) for free in (2**18, 2**19))
    assert first != second
    other = ["a method note"]
    combine = memory.combined_memory_notes
    assert combine([]) == combine([other, other]) == []
    assert combine([[*other, first], [first]]) == [first]
    # Another free memory in a later solve: the first note stands for both.
    assert combine([[first], [second, *other]]) == [first]
    part = " This is the case for a part of the solves of this result."
    assert combine([other, [second], [first]]) == [second + part]
    # Two notes of one solve do not count as the notes of two solves.
    assert combine([[first, second], other]) == [first + part]
    assert combine(iter([[NOTE_OUT_OF_MEMORY], [first]])) == [NOTE_OUT_OF_MEMORY + part, first + part]
    # A result that joins combined results (the derivative matrix) has the sentence once.
    assert combine([[first], [second + part]]) == combine([[first + part], [second]]) == [first + part]
    assert all(memory.is_memory_note(n + end) for n in (first, NOTE_OUT_OF_MEMORY) for end in ("", part))
    assert not memory.is_memory_note(other[0])


def _combined_results():
    """Return the functions whose result combines several solves, by name, each as a call without arguments."""
    from ventorum.core.error_bars import numerical_error_bars

    def aircraft(control=False, n_panels=8):
        controls = [vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.75)] if control else []
        wing = vt.LiftingSurface(semi_span=4.0, n_panels=n_panels, controls=controls, sections=[
            vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.7)])
        return vt.Aircraft(surfaces=[wing])

    free, ground = vt.FlightCondition(alpha=0.05), vt.FlightCondition(alpha=0.05, h=2.0)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4)
    return {
        "static": lambda: vt.static_derivatives(aircraft(), free, settings),
        "rate": lambda: vt.rate_derivatives(aircraft(), free, settings),
        "height": lambda: vt.height_derivatives(aircraft(), ground, settings),
        "control": lambda: vt.control_derivatives(aircraft(control=True), free, settings),
        "matrix": lambda: vt.derivative_matrix(aircraft(control=True), ground, settings),
        "trim": lambda: vt.trim(aircraft(control=True), free, settings, CL_target=0.3, pitch_control="flap"),
        # The automatic chordwise count in ground effect: the trim joins one or more passes.
        "trim passes": lambda: vt.trim(aircraft(control=True), ground, vt.SolverSettings(solver_type="vlm", n_panels=8),
                                       CL_target=0.3, pitch_control="flap"),
        "mesh study": lambda: vt.run_mesh_convergence_study(
            aircraft(), free, solver_type="vlm", panel_counts=[8, 12], ref_n_panels=16, spacing_schemes=("cosine",),
            alpha_sweep_deg=[0.0, 4.0]),
        "error bars": lambda: numerical_error_bars(aircraft(n_panels=16), free, settings),
        "gradients": lambda: vt.gradients(aircraft(), free, settings, wrt=("alpha",)),
    }


def _short_groups(monkeypatch):
    """Let every GPU group find the device memory short, each with another free memory (0.5 MiB, 1.0 MiB, 1.5 MiB ...).

    The tries of one group (all its cases, then its first case alone) find the same free memory.
    """
    from itertools import count

    from ventorum.gpu import pipeline

    free = count(2**19, 2**19)
    last = [None, 0]

    def short(solver, lattice, conditions, *args, **kwargs):
        if conditions[0] is not last[0]:
            last[:] = conditions[0], next(free)
        raise memory.DeviceMemoryShort("The test system", 2**40, last[1], "cuda:0")

    monkeypatch.setattr(pipeline, "_solve_group", short)
    monkeypatch.setattr(memory, "_allocated_bytes", lambda: 0)


@pytest.mark.parametrize("name", ["static", "rate", "height", "control", "matrix", "trim", "trim passes", "mesh study",
                                  "error bars", "gradients"])
def test_results_of_several_solves_carry_the_memory_note_once(monkeypatch, name):
    """A derivative, a trim and a mesh study whose solves fell back to the CPU have the memory note once (CPU test).

    Before the change these results gave only the device ``"cpu"``. The text
    is the one of the first solve. A run with the CPU device has the same
    notes without this one.
    """
    if name == "gradients":
        pytest.importorskip("torch")
    _short_groups(monkeypatch)
    _gpu_dispatch(monkeypatch)
    run = _combined_results()[name]
    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        result = run()
    notes = [n for n in result.notes if memory.is_memory_note(n)]
    assert len(notes) == 1, result.notes
    assert notes[0].startswith(memory.NOTE_DEVICE_MEMORY) and "0.5 MiB free on cuda:0" in notes[0]
    assert notes[0].endswith("solved on the cpu).")
    monkeypatch.setattr(gpu, "_device", "cpu")
    assert run().notes == [n for n in result.notes if n not in notes]


def test_memory_note_says_when_only_a_part_of_the_solves_fell_back(monkeypatch):
    """The first mesh of an error bar stays on the CPU by the device rule, and the finer meshes fall back (CPU test)."""
    _short_groups(monkeypatch)
    calls = []

    def use(*args, return_reason=False, **kwargs):
        calls.append(args)
        decision = len(calls) > 1
        return (decision, "the test sends the finer meshes to the GPU") if return_reason else decision

    monkeypatch.setattr(gpu, "_device", "auto")
    monkeypatch.setattr(gpu, "use_gpu", use)
    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        result = _combined_results()["error bars"]()
    assert len(calls) == len(result.results) > 2
    note = next(n for n in result.notes if memory.is_memory_note(n))
    assert note.endswith("solved on the cpu). This is the case for a part of the solves of this result.")
    assert not any(memory.is_memory_note(n) for n in result.results[0].details["notes"])
    assert all(any(memory.is_memory_note(n) for n in res.details["notes"]) for res in result.results[1:])


def test_mesh_study_counts_the_sideslip_solves_of_its_target(monkeypatch):
    """Only the solves at plus and minus beta of a sideslip derivative fell back: the mesh study says so (CPU test)."""
    from ventorum.gpu import pipeline

    _short_groups(monkeypatch)
    real, sideslip = pipeline.solve_batch, []

    def solve_batch(solver, lattice, conditions, *args, **kwargs):
        sideslip.append(any(c.beta != 0.0 for c in conditions))
        return real(solver, lattice, conditions, *args, **kwargs)

    def use(*args, return_reason=False, **kwargs):
        return (sideslip[-1], "the test sends the sideslip cases to the GPU") if return_reason else sideslip[-1]

    monkeypatch.setattr(pipeline, "solve_batch", solve_batch)
    monkeypatch.setattr(gpu, "_device", "auto")
    monkeypatch.setattr(gpu, "use_gpu", use)
    wing = vt.LiftingSurface(semi_span=4.0, n_panels=8, dihedral=0.05, sections=[
        vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.7)])
    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        study = vt.run_mesh_convergence_study(
            wing, vt.FlightCondition(alpha=0.05), solver_type="vlm", target_metric="Cl_beta", panel_counts=[8, 12],
            ref_n_panels=16, spacing_schemes=("cosine",), evaluate_sweep=False)
    assert True in sideslip and False in sideslip
    notes = [n for n in study.notes if memory.is_memory_note(n)]
    assert len(notes) == 1 and notes[0].endswith("This is the case for a part of the solves of this result.")


def test_dynamic_derivatives_carry_the_memory_note_of_their_mean_state(monkeypatch):
    """The steady mean state of the dynamic derivatives fell back to the CPU: their notes say so once (CPU test).

    The harmonic solves are on the CPU by the device rule, so the note is for
    a part of the solves. Before the change only the trust warnings had it.
    """
    _short_groups(monkeypatch)

    def use(work, family="vlm", n_cases=1, n_panels=None, return_reason=False, **kwargs):
        # The lattice path gives its panel count; the harmonic path does not.
        decision = n_panels is not None
        return (decision, "the test sends the steady solves to the GPU") if return_reason else decision

    monkeypatch.setattr(gpu, "_device", "auto")
    monkeypatch.setattr(gpu, "use_gpu", use)
    wing = vt.LiftingSurface(semi_span=4.0, n_panels=8, sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.7)])
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4)

    def run():
        return vt.dynamic_derivatives(wing, vt.FlightCondition(alpha=0.05), settings, k=(0.0, 0.1))

    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        result = run()
    own = _memory_note(result.base)
    assert result.device == "cpu" and "0.5 MiB free" in own
    assert [n for n in result.notes if memory.is_memory_note(n)] == [
        f"{own} This is the case for a part of the solves of this result."]
    assert [n for n in result.trust.warnings if memory.is_memory_note(n)] == [own]
    monkeypatch.setattr(gpu, "_device", "cpu")
    cpu = run()
    assert cpu.notes == [n for n in result.notes if not memory.is_memory_note(n)]
    assert cpu.k0 == result.k0 and cpu.mean_state == result.mean_state


def test_panel_device_memory_fallback_adds_the_note(monkeypatch):
    """A device-memory fallback of the 3D panel solve adds the result note with the device reason (CPU test).

    The first panel solve finds the device memory short (it raises, as the
    GPU device checks do), so the solve runs the CPU pass. That pass gives the
    note; the coefficients, the trust score and the rating are those of a CPU
    run, which has no such note.
    """
    from ventorum.panel3d.solver import PanelSolver

    real = PanelSolver.solve_conditions
    calls = []

    def short_once(self, *args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise memory.DeviceMemoryShort("The test system", 2**20, 2**19, "cuda:0")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(PanelSolver, "solve_conditions", short_once)
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02)
    settings = vt.SolverSettings(n_panels=6, n_chord=2, panel_cache=False)
    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        result = PanelMethodSolver().solve(wing, condition, settings)
    assert len(calls) == 2
    reason = _short_reason()
    assert result.details["dispatch"]["device"] == "cpu" and reason in result.details["dispatch"]["reason"]
    note = memory.device_memory_note(reason)
    assert result.details["notes"].count(note) == 1
    assert result.totals.trust.warnings.count(note) == 1
    monkeypatch.setattr(PanelSolver, "solve_conditions", real)
    cpu = PanelMethodSolver().solve(wing, condition, settings)
    assert not any(n.startswith(memory.NOTE_DEVICE_MEMORY) for n in cpu.details["notes"])
    np.testing.assert_array_equal(result.details["cp"], cpu.details["cp"])
    assert result.totals.CL == cpu.totals.CL
    assert (result.totals.trust.score, result.totals.trust.rating) == (cpu.totals.trust.score, cpu.totals.trust.rating)


def test_panel_mesh_study_carries_the_memory_note_once(monkeypatch):
    """The panel mesh study has one memory note when its meshes fell back, and so has a result with a mesh estimate (CPU test).

    The first panel solve of each mesh finds the device memory short, each
    time with another free memory. The study gives the note of the first
    mesh. A result with ``panel_estimate_mesh_error`` keeps the note of its
    own solve, and the note of the study stays in the study.
    """
    from itertools import count

    from ventorum.panel3d.convergence import panel_mesh_convergence
    from ventorum.panel3d.solver import PanelSolver

    real = PanelSolver.solve_conditions
    calls, free = [], count(2**19, 2**19)

    def short_first(self, *args, **kwargs):
        calls.append(True)
        if len(calls) % 2:
            raise memory.DeviceMemoryShort("The test system", 2**40, next(free), "cuda:0")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(PanelSolver, "solve_conditions", short_first)
    wing, condition = _wing(), vt.FlightCondition(alpha=0.05)
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=4, panel_cache=False)

    def one_note(notes):
        found = [n for n in notes if memory.is_memory_note(n)]
        assert len(found) == 1 and found[0].endswith("solved on the cpu)."), notes
        return found[0]

    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        report = panel_mesh_convergence(wing, condition, settings, levels=3)
    assert len(calls) == 2 * len(report.results) == 10
    assert "0.5 MiB free" in one_note(report.notes)
    settings.panel_estimate_mesh_error = True
    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        result = vt.analyze(wing, condition, settings)
    own, study = one_note(result.details["notes"]), one_note(result.details["mesh_convergence"]["notes"])
    assert own == one_note(result.totals.trust.warnings) == study and "3.0 MiB free" in own
    monkeypatch.setattr(PanelSolver, "solve_conditions", real)
    assert not any(memory.is_memory_note(n) for n in panel_mesh_convergence(wing, condition, settings, levels=3).notes)


# ------------------------------------------------------------------ GPU tests
@pytest.mark.gpu
def test_lattice_pipeline_falls_back_on_short_device_memory(monkeypatch):
    """The lattice GPU path tries once more after a release, then solves on the CPU with the reason."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.gpu import pipeline
    from ventorum.solvers.factory import make_solver

    monkeypatch.setattr(memory, "_allocated_bytes", lambda: None)
    calls = []

    def short(*args, **kwargs):
        calls.append(True)
        raise memory.DeviceMemoryShort("The test system", 2**20, 2**19, "cuda:0")

    monkeypatch.setattr(pipeline, "_solve_group", short)
    monkeypatch.setattr(gpu, "_device", "gpu")
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02)
    settings = vt.SolverSettings(n_panels=6, n_chord=1, max_iterations=8)
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    solver = make_solver("vlm")
    ref_point = aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, condition, None, ref_point)
    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        result = solver.solve_lattice(lattice, condition, settings, aircraft.S_ref, aircraft.b_ref,
                                      aircraft.c_ref, ref_point=ref_point)
    dispatch = result.details["dispatch"]
    assert dispatch["device"] == "cpu"
    assert "device memory short" in dispatch["reason"] and "solved on the cpu" in dispatch["reason"]
    assert len(calls) == 2
    _memory_note(result)
    monkeypatch.setattr(gpu, "_device", "cpu")
    cpu = solver.solve_lattice(lattice, condition, settings, aircraft.S_ref, aircraft.b_ref,
                               aircraft.c_ref, ref_point=ref_point)
    assert result.totals.CL == cpu.totals.CL
    np.testing.assert_array_equal(result.details["gamma"], cpu.details["gamma"])


@pytest.mark.gpu
@pytest.mark.parametrize("tries", [1, 2])
@pytest.mark.parametrize("solver_name", ["vlm", "linear", "nonlinear"])
def test_gpu_lattice_falls_back_on_short_device_memory(monkeypatch, solver_name, tries):
    """A short device memory (patched, real _solve_group) solves the lattice case on the CPU.

    The free device memory is patched to one byte. The GPU pipeline check
    of _solve_group raises DeviceMemoryShort before it allocates device
    data; the pipeline releases, tries once more and falls back. Without live
    tensors a release cannot help, and the pipeline falls back at once. The
    solve warns once about the fallback and gives the device reason in the
    dispatch record. The result equals the CPU solve bit for bit.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.gpu import pipeline
    from ventorum.solvers.factory import make_solver

    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float32")
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 1)
    monkeypatch.setattr(memory, "_allocated_bytes", lambda: 0 if tries == 1 else None)
    calls = []
    real_group = pipeline._solve_group

    def counting(*args, **kwargs):
        calls.append(True)
        return real_group(*args, **kwargs)

    monkeypatch.setattr(pipeline, "_solve_group", counting)
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02)
    settings = vt.SolverSettings(solver_type=solver_name, n_panels=6, use_symmetry=True, max_iterations=10)
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    solver = make_solver(solver_name)
    ref_point = aircraft.moment_reference()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lattice = solver.build(aircraft, settings, condition, None, ref_point)
        result = solver.solve_lattice(lattice, condition, settings, aircraft.S_ref, aircraft.b_ref,
                                      aircraft.c_ref, ref_point=ref_point)
    dispatch = result.details["dispatch"]
    assert dispatch["device"] == "cpu"
    assert "device memory short" in dispatch["reason"] and "solved on the cpu" in dispatch["reason"]
    assert "MiB free on cuda:0" in dispatch["reason"]
    fallbacks = [str(w.message) for w in caught if "falls back to the CPU" in str(w.message)]
    assert len(fallbacks) == 1
    assert "dense float32 arrays in device memory" in fallbacks[0]
    assert "MiB of device memory" in fallbacks[0] and "MiB is free on cuda:0" in fallbacks[0]
    # The early checks of the build and of the solve do not warn about the device.
    assert [str(w.message) for w in _memory_warnings(caught)] == fallbacks
    assert len(calls) == tries
    _memory_note(result)
    monkeypatch.setattr(gpu, "_device", "cpu")
    cpu = solver.solve_lattice(lattice, condition, settings, aircraft.S_ref, aircraft.b_ref,
                               aircraft.c_ref, ref_point=ref_point)
    assert result.totals.CL == cpu.totals.CL
    np.testing.assert_array_equal(result.details["gamma"], cpu.details["gamma"])


def _gpu_winning_model() -> dict:
    """Return a cost model that sends a small solve to the GPU."""
    return {
        "n": [1, 10000],
        "cpu": {"k": [1, 33], "t": [[1.0, 33.0], [1.0, 33.0]]},
        "gpu": {"k": [1, 33], "t": [[1e-3, 1.1e-2], [1e-3, 1.1e-2]]},
    }


@pytest.mark.gpu
@pytest.mark.parametrize("solver_name", ["vlm", "linear"])
def test_auto_lattice_solve_falls_back_on_short_device_memory(monkeypatch, solver_name):
    """Under auto the GPU path falls back to the CPU when the device memory is short.

    The early checks use the host memory and give no device warning. The
    cost model sends the solve to the GPU; _solve_group then finds the
    short device memory and raises. The solve warns once, gives the device
    reason in the dispatch record, and equals the CPU solve bit for bit.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.solvers.factory import make_solver

    monkeypatch.setattr(gpu, "cost_model", lambda family, **kwargs: _gpu_winning_model())
    monkeypatch.setattr(gpu, "_device", "auto")
    monkeypatch.setattr(gpu, "_precision", "float32")
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 1)
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02)
    settings = vt.SolverSettings(solver_type=solver_name, n_panels=6, use_symmetry=True, max_iterations=10)
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    solver = make_solver(solver_name)
    ref_point = aircraft.moment_reference()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lattice = solver.build(aircraft, settings, condition, None, ref_point)
        result = solver.solve_lattice(lattice, condition, settings, aircraft.S_ref, aircraft.b_ref,
                                      aircraft.c_ref, ref_point=ref_point)
    dispatch = result.details["dispatch"]
    assert dispatch["device"] == "cpu"
    assert "device memory short" in dispatch["reason"] and "solved on the cpu" in dispatch["reason"]
    device_texts = [str(w.message) for w in caught if "device memory" in str(w.message)]
    assert len(device_texts) == 1
    assert "falls back to the CPU" in device_texts[0]
    assert "dense float32 arrays in device memory" in device_texts[0]
    _memory_note(result)
    monkeypatch.setattr(gpu, "_device", "cpu")
    cpu = solver.solve_lattice(lattice, condition, settings, aircraft.S_ref, aircraft.b_ref,
                               aircraft.c_ref, ref_point=ref_point)
    assert result.totals.CL == cpu.totals.CL
    np.testing.assert_array_equal(result.details["gamma"], cpu.details["gamma"])


@pytest.mark.gpu
def test_auto_lattice_batch_falls_back_on_short_device_memory(monkeypatch):
    """The lattice batch path also falls back to the CPU when the device memory is short."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.solvers.factory import make_solver

    monkeypatch.setattr(gpu, "cost_model", lambda family, **kwargs: _gpu_winning_model())
    monkeypatch.setattr(gpu, "_device", "auto")
    monkeypatch.setattr(gpu, "_precision", "float32")
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 1)
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=6, use_symmetry=True, max_iterations=10)
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    solver = make_solver("vlm")
    ref_point = aircraft.moment_reference()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lattice = solver.build(aircraft, settings, condition, None, ref_point)
        result = solver.solve_batch(lattice, [condition], settings, aircraft.S_ref, aircraft.b_ref,
                                    aircraft.c_ref, ref_point=ref_point)[0]
    dispatch = result.details["dispatch"]
    assert dispatch["device"] == "cpu"
    assert "device memory short" in dispatch["reason"] and "solved on the cpu" in dispatch["reason"]
    device_texts = [str(w.message) for w in caught if "device memory" in str(w.message)]
    assert len(device_texts) == 1
    assert "falls back to the CPU" in device_texts[0]
    _memory_note(result)
    monkeypatch.setattr(gpu, "_device", "cpu")
    cpu = solver.solve_batch(lattice, [condition], settings, aircraft.S_ref, aircraft.b_ref,
                             aircraft.c_ref, ref_point=ref_point)[0]
    assert result.totals.CL == cpu.totals.CL
    np.testing.assert_array_equal(result.details["gamma"], cpu.details["gamma"])


@pytest.mark.gpu
def test_panel_solve_falls_back_to_the_cpu(monkeypatch):
    """A 3D panel GPU solve with short device memory runs on the CPU with one warning.

    The CPU result is the result of a CPU run of the same case (same backend)
    bit for bit.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02)
    settings = vt.SolverSettings(n_panels=6, n_chord=2, panel_backend="gpu")
    real_free = panel_gpu.free_device_bytes
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = PanelMethodSolver().solve(wing, condition, settings)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", real_free)
    dispatch = result.details["dispatch"]
    assert dispatch["device"] == "cpu"
    assert "device memory short" in dispatch["reason"] and "solved on the cpu" in dispatch["reason"]
    warnings_text = [str(w.message) for w in caught if "falls back to the CPU" in str(w.message)]
    assert warnings_text and "device memory" in warnings_text[0].lower()
    _memory_note(result)
    cpu_settings = vt.SolverSettings(n_panels=6, n_chord=2, panel_backend=dispatch["backend"])
    cpu = PanelMethodSolver().solve(wing, condition, cpu_settings)
    np.testing.assert_array_equal(result.details["cp"], cpu.details["cp"])
    assert result.totals.CL == cpu.totals.CL


@pytest.mark.gpu
def test_auto_panel_solve_checks_the_device_after_dispatch(monkeypatch):
    """Under auto the GPU path checks the device memory and the GPU host term after its dispatch.

    With the host limit at the constant GPU host term and a large device,
    the GPU case gives no host warning. A host limit below the constant
    warns. With the device memory short, the solve falls back to the CPU
    with one warning.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02)
    settings = vt.SolverSettings(n_panels=6, n_chord=2, panel_backend="auto", panel_cache=False)
    monkeypatch.setattr(gpu, "_device", "auto")
    monkeypatch.setattr(gpu, "use_gpu", lambda *args, **kwargs: (True, "the test sends the case to the GPU"))
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: validation.GPU_HOST_FIXED_BYTES)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 10**9)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fits = PanelMethodSolver().solve(wing, condition, settings)
    assert fits.details["dispatch"]["device"] == "gpu"
    host_texts = [str(w.message) for w in caught if "host memory" in str(w.message)]
    assert host_texts == []
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: validation.GPU_HOST_FIXED_BYTES - 1)
    with pytest.warns(RuntimeWarning, match="host memory"):
        validation.check_solve_memory(100, "panel3d", device="gpu", dtype="float32")
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: validation.GPU_HOST_FIXED_BYTES)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        short = PanelMethodSolver().solve(wing, condition, settings)
    assert short.details["dispatch"]["device"] == "cpu"
    _memory_note(short)
    texts = [str(w.message) for w in _memory_warnings(caught)]
    assert len(texts) == 1 and "device memory" in texts[0] and "falls back to the CPU" in texts[0], texts


@pytest.mark.gpu
def test_forced_gpu_retry_warns_once_per_cause(monkeypatch):
    """A forced GPU panel solve with short device memory gives one warning: the CPU fallback.

    The check at the mesh build and the check after the dispatch leave the
    device memory to the GPU path, and the CPU retry does not warn about the
    device again.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 1)
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02)
    settings = vt.SolverSettings(n_panels=6, n_chord=2, panel_backend="gpu", panel_cache=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = PanelMethodSolver().solve(wing, condition, settings)
    assert result.details["dispatch"]["device"] == "cpu"
    texts = [str(w.message) for w in _memory_warnings(caught)]
    assert len(texts) == 1 and "falls back to the CPU" in texts[0], texts
    _memory_note(result)


@pytest.mark.gpu
def test_forced_gpu_entry_points_give_one_warning_for_a_short_device_memory(monkeypatch):
    """Each public entry point gives one memory warning per solve when a forced GPU has too little memory.

    A sweep or a batch is one solve. The user guide states this number.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.viscous.alpha_correction import solve_viscous

    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float32")
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 1)
    wing, condition = _wing(), vt.FlightCondition(V_inf=30.0, alpha=0.05)
    polar = _tabulated(21)
    viscous_wing = vt.LiftingSurface(semi_span=3.0, n_panels=6, sections=[
        vt.WingSection(0.0, 1.0, airfoil=polar), vt.WingSection(1.0, 1.0, airfoil=polar)])
    alphas = np.array([0.0, 2.0, 4.0])
    calls = {}
    for solver_name in ("vlm", "linear", "nonlinear", "panel3d"):
        settings = vt.SolverSettings(solver_type=solver_name, n_panels=6, n_chord=1 if "linear" in solver_name else 2)
        calls[f"analyze {solver_name}"] = lambda s=settings: vt.analyze(wing, condition, s)
        calls[f"sweep {solver_name}"] = lambda s=settings: vt.analyze_sweep(
            wing, alphas, V_inf=30.0, settings=s, backend="serial")
        if solver_name != "panel3d":
            calls[f"heights {solver_name}"] = lambda s=settings: vt.sweep_height(
                wing, [2.0, 3.0], alpha_deg=3.0, settings=s)
    for model in ("vlm", "llt"):
        settings = vt.SolverSettings(n_panels=6, n_chord=2 if model == "vlm" else 1)
        calls[f"viscous {model}"] = lambda m=model, s=settings: solve_viscous(viscous_wing, condition, s, polar, model=m)
    for name, call in calls.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        texts = [str(w.message) for w in caught if "device memory" in str(w.message)]
        assert len(texts) == 1 and "falls back to the CPU" in texts[0], (name, texts)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["device", "torch"])
def test_coupling_prepare_memory_short_falls_back_to_the_cpu(monkeypatch, kind):
    """A memory error while the coupling prepares retries the same case on the CPU.

    The preparation runs in the solver build, before the solve body. A short
    device memory or a real GPU out-of-memory error must fall back like the
    solve does.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.viscous import strip_ibl
    from ventorum.viscous.alpha_correction import solve_viscous

    monkeypatch.setattr(gpu, "_device", "gpu")
    real_prepare = strip_ibl._StripCoupling.prepare

    def prepare(self, solver, *args, **kwargs):
        if solver.backend == "gpu":
            if kind == "device":
                raise memory.DeviceMemoryShort("The test coupling system", 2**20, 2**19, "cuda:0")
            import torch

            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB.")
        return real_prepare(self, solver, *args, **kwargs)

    monkeypatch.setattr(strip_ibl._StripCoupling, "prepare", prepare)
    wing = _wing(n_panels=4)
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(2.0))
    settings = vt.SolverSettings(n_panels=4, n_chord=6, spacing="uniform", panel_backend="gpu")
    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        result = solve_viscous(wing, condition, settings, None, model="panel3d", coupling="v2_strip_ibl")
    dispatch = result.details["dispatch"]
    assert dispatch["device"] == "cpu"
    assert "solved on the cpu" in dispatch["reason"]
    _memory_note(result)
    cpu_settings = vt.SolverSettings(n_panels=4, n_chord=6, spacing="uniform",
                                     panel_backend=dispatch["backend"])
    cpu = solve_viscous(wing, condition, cpu_settings, None, model="panel3d", coupling="v2_strip_ibl")
    np.testing.assert_array_equal(result.details["cp"], cpu.details["cp"])
    assert result.totals.CL == cpu.totals.CL


@pytest.mark.gpu
def test_panel_solve_that_fits_is_unchanged(monkeypatch):
    """Enough device memory gives the same GPU result as before the check."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02)
    # No solver cache: the second solve runs the device check again.
    settings = vt.SolverSettings(n_panels=6, n_chord=2, panel_backend="gpu", panel_cache=False)
    try:
        plain = PanelMethodSolver().solve(wing, condition, settings)
        assert plain.details["dispatch"]["device"] == "gpu"
        assert plain.details["dispatch"]["reason"] == "panel_backend setting is gpu"
        assert plain.details["dispatch"]["cached_solver"] is False
        monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: 10**12)
        checked = PanelMethodSolver().solve(wing, condition, settings)
        assert checked.details["dispatch"]["device"] == "gpu"
        assert checked.details["dispatch"]["cached_solver"] is False
        np.testing.assert_array_equal(plain.details["cp"], checked.details["cp"])
    finally:
        # Leave no solver in the panel cache for the next test file.
        gpu.release()


@pytest.mark.gpu
def test_v2_strip_source_response_falls_back_to_the_cpu(monkeypatch):
    """A short device memory while the V2 source response is built retries on the CPU.

    The free memory is short only while ``StripPanel`` is built, so the main
    GPU solve fits and only the source response of the strip coupling is
    short. The retry must rebuild the operator on the CPU, and its result is
    the result of a CPU run of the same case, bit for bit.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.viscous import strip_panel as sp
    from ventorum.viscous.alpha_correction import solve_viscous

    monkeypatch.setattr(gpu, "_device", "gpu")
    real_free = panel_gpu.free_device_bytes
    flag = {"on": False}

    def short_while_built(device=None):
        return 1 if flag["on"] else real_free(device)

    monkeypatch.setattr(panel_gpu, "free_device_bytes", short_while_built)
    orig_init = sp.StripPanel.__init__

    def init(self, *args, **kwargs):
        flag["on"] = True
        try:
            return orig_init(self, *args, **kwargs)
        finally:
            flag["on"] = False

    monkeypatch.setattr(sp.StripPanel, "__init__", init)
    wing = _wing(n_panels=4)
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(2.0))
    settings = vt.SolverSettings(n_panels=4, n_chord=6, spacing="uniform", panel_backend="gpu")
    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        result = solve_viscous(wing, condition, settings, None, model="panel3d", coupling="v2_strip_ibl")
    dispatch = result.details["dispatch"]
    assert dispatch["device"] == "cpu"
    assert "device memory short" in dispatch["reason"] and "solved on the cpu" in dispatch["reason"]
    _memory_note(result)
    cpu_settings = vt.SolverSettings(n_panels=4, n_chord=6, spacing="uniform",
                                     panel_backend=dispatch["backend"])
    cpu = solve_viscous(wing, condition, cpu_settings, None, model="panel3d", coupling="v2_strip_ibl")
    np.testing.assert_array_equal(result.details["cp"], cpu.details["cp"])
    assert result.totals.CL == cpu.totals.CL
    assert result.totals.CDi == cpu.totals.CDi


@pytest.mark.gpu
def test_v2_device_check_falls_back_to_the_cpu(monkeypatch):
    """A short device memory at the V2 panel check retries on the CPU.

    The V2 check counts the dense source response besides the panel solve.
    The free memory is short only inside that check, so the earlier checks
    pass and only the V2 estimate is short. The solve must warn and give the
    result of a CPU run of the same case, bit for bit (it must not refuse).
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.gpu import viscous_panel
    from ventorum.viscous.alpha_correction import solve_viscous

    monkeypatch.setattr(gpu, "_device", "gpu")
    real_free = panel_gpu.free_device_bytes
    flag = {"on": False}

    def short_in_check(device=None):
        return 1 if flag["on"] else real_free(device)

    monkeypatch.setattr(panel_gpu, "free_device_bytes", short_in_check)
    orig_check = viscous_panel.ViscousPanelSolver._check_gpu_memory

    def check(self, *args, **kwargs):
        flag["on"] = getattr(self, "_strip_owner", None) is None
        try:
            return orig_check(self, *args, **kwargs)
        finally:
            flag["on"] = False

    monkeypatch.setattr(viscous_panel.ViscousPanelSolver, "_check_gpu_memory", check)
    wing = _wing(n_panels=4)
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(2.0))
    settings = vt.SolverSettings(n_panels=4, n_chord=6, spacing="uniform", panel_backend="gpu")
    try:
        with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
            result = solve_viscous(wing, condition, settings, None, model="panel3d", coupling="v2_strip_ibl")
        dispatch = result.details["dispatch"]
        assert dispatch["device"] == "cpu"
        assert "device memory short" in dispatch["reason"] and "V2 panel solve" in dispatch["reason"]
        _memory_note(result)
        cpu_settings = vt.SolverSettings(n_panels=4, n_chord=6, spacing="uniform",
                                         panel_backend=dispatch["backend"])
        cpu = solve_viscous(wing, condition, cpu_settings, None, model="panel3d", coupling="v2_strip_ibl")
        np.testing.assert_array_equal(result.details["cp"], cpu.details["cp"])
        assert result.totals.CL == cpu.totals.CL
        assert result.totals.CDi == cpu.totals.CDi
    finally:
        gpu.release()


@pytest.mark.gpu
def test_panel_device_memory_message_names_the_largest_fit(monkeypatch):
    """The message of the panel device check names the largest system that fits."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    import re

    n = 400
    options = dict(n_systems=1, half=True, assembly="fused")
    need = panel_gpu.required_bytes(n, "float32", **options)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: need // 2)
    # Keep the free memory at need // 2: no kept matrices are released.
    monkeypatch.setattr(panel_gpu, "_release_kept", lambda: False)
    with pytest.raises(MemoryError, match="largest system that fits is about") as info:
        panel_gpu.check_device_memory(n, "float32", **options)
    largest = int(re.search(r"about (\d+) x", str(info.value)).group(1))
    free = info.value.free_bytes
    # The hint is exact: the named size fits and one more panel does not.
    assert panel_gpu.required_bytes(largest, "float32", **options) <= free
    assert panel_gpu.required_bytes(largest + 1, "float32", **options) > free


# ------------------------------------------------------------------ query cost and count
@pytest.mark.gpu
def test_free_device_bytes_uses_one_driver_query_and_one_stats_read(monkeypatch):
    """The free device memory query reads the driver once and the allocator counters once."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    import torch

    dev = panel_gpu.resolve_device(None)
    # Initialize CUDA and the caching allocator, and keep a cached block.
    holding = torch.zeros(1024 * 1024, device=dev)
    del holding
    free, _ = torch.cuda.mem_get_info(dev)
    expected = int(free) + max(
        int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)), 0
    )
    counts = {"mem_get_info": 0, "stats": 0, "nested": 0, "reserved": 0, "allocated": 0}
    real_info = torch.cuda.mem_get_info
    real_stats = torch.cuda.memory_stats
    real_nested = torch.cuda.memory_stats_as_nested_dict
    real_reserved = torch.cuda.memory_reserved
    real_allocated = torch.cuda.memory_allocated

    def info(*args, **kwargs):
        counts["mem_get_info"] += 1
        return real_info(*args, **kwargs)

    def stats(*args, **kwargs):
        counts["stats"] += 1
        return real_stats(*args, **kwargs)

    def nested(*args, **kwargs):
        counts["nested"] += 1
        return real_nested(*args, **kwargs)

    def reserved(*args, **kwargs):
        counts["reserved"] += 1
        return real_reserved(*args, **kwargs)

    def allocated(*args, **kwargs):
        counts["allocated"] += 1
        return real_allocated(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "mem_get_info", info)
    monkeypatch.setattr(torch.cuda, "memory_stats", stats)
    monkeypatch.setattr(torch.cuda, "memory_stats_as_nested_dict", nested)
    monkeypatch.setattr(torch.cuda, "memory_reserved", reserved)
    monkeypatch.setattr(torch.cuda, "memory_allocated", allocated)

    value = panel_gpu.free_device_bytes()
    assert value == expected
    assert counts["mem_get_info"] == 1
    assert counts["reserved"] == 0 and counts["allocated"] == 0
    assert counts["stats"] + counts["nested"] == 1


def test_release_reads_the_free_device_memory_again_in_a_scope(monkeypatch):
    """A release inside a memory query scope makes the next device check read the free memory again.

    The GPU path tries once more after it releases the cached GPU data. The
    second check must see the memory that the release freed: a stale value
    would send a case that now fits to the CPU.
    """
    monkeypatch.setattr(gpu, "_device", "gpu")
    values = iter([1, 10**12])
    called = []

    def free(device=None):
        called.append(True)
        return next(values)

    monkeypatch.setattr(panel_gpu, "free_device_bytes", free)
    with validation._memory_query_scope():
        with pytest.raises(memory.DeviceMemoryShort):
            validation.check_solve_memory(100, "vlm", device="gpu", dtype="float32", raise_short=True)
        validation.check_solve_memory(100, "vlm", device="gpu", dtype="float32")
        assert len(called) == 1
        memory.release()
        validation.check_solve_memory(100, "vlm", device="gpu", dtype="float32", raise_short=True)
    assert len(called) == 2


@pytest.mark.gpu
@pytest.mark.parametrize("solver_name", ["linear", "nonlinear"])
def test_gpu_lattice_retry_after_the_release_runs_on_the_gpu(monkeypatch, solver_name):
    """A device check that fails next to cached GPU data passes after the release and solves on the GPU.

    The free device memory is 1 byte until the GPU path releases the cached
    GPU data, then the real value. The second try of the GPU path reads the
    memory again and solves the case on the GPU, with no fallback note.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.solvers.factory import make_solver

    real_free = panel_gpu.free_device_bytes
    real_release = memory.release
    released = []

    def release():
        released.append(True)
        return real_release()

    monkeypatch.setattr(memory, "release", release)
    monkeypatch.setattr(memory, "_allocated_bytes", lambda: None)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: real_free(device) if released else 1)
    monkeypatch.setattr(gpu, "_device", "gpu")
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02)
    settings = vt.SolverSettings(solver_type=solver_name, n_panels=6, use_symmetry=True, max_iterations=10)
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    solver = make_solver(solver_name)
    ref_point = aircraft.moment_reference()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lattice = solver.build(aircraft, settings, condition, None, ref_point)
        result = solver.solve_lattice(lattice, condition, settings, aircraft.S_ref, aircraft.b_ref,
                                      aircraft.c_ref, ref_point=ref_point)
    assert released
    assert result.details["dispatch"]["device"] == "gpu"
    assert not any("falls back to the CPU" in str(w.message) for w in caught)
    assert not any(n.startswith(memory.NOTE_DEVICE_MEMORY) for n in result.details["notes"])


def test_device_check_leaves_out_the_fixed_tensors_that_the_lattice_holds(monkeypatch):
    """The lifting-line check counts only the memory that the solve still allocates (CPU test).

    The device term counts the fixed velocity tensors. A lattice that holds
    them for the same precision, kernel backend and unknown count needs only
    the rest of the term. The vortex lattice term does not count them.
    """
    from types import SimpleNamespace

    import torch

    def pair(m):
        return torch.empty((m, m, 3), dtype=torch.float32), torch.empty((m, m), dtype=torch.float32)

    n = 40
    lattice = SimpleNamespace(airfoils=[vt.LinearAirfoil()] * n, n_panels=n, n_strips=n, panel_strip=np.arange(n),
                              geom_cache={
        "panels": object(),
        ("gpu_lattice", "cuda:0", "float32", "warp"): SimpleNamespace(_cache={}, _fixed={
            (True, True, False): pair(n), (True, True, True): pair(n), (False, True, False): pair(2 * n)}),
        ("gpu_lattice", "cuda:0", "float32", "torch"): SimpleNamespace(
            _cache={}, _fixed={(True, True, False): pair(n)}),
    })
    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    held = 2 * 16 * n * n
    assert memory.fixed_tensor_bytes(lattice, "float32", n) == held
    assert memory.fixed_tensor_bytes(lattice, "float32", 2 * n) == 16 * (2 * n) ** 2
    assert memory.fixed_tensor_bytes(lattice, "float32", n + 1) == 0
    assert memory.fixed_tensor_bytes(lattice, "float64", n) == 0
    assert memory.fixed_tensor_bytes(None, "float32", n) == 0

    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 10**15)
    for solver in ("linear", "nonlinear"):
        term = validation.gpu_dense_work_bytes(n, solver, itemsize=4, lattice=lattice)
        check = dict(device="gpu", dtype="float32", raise_short=True)
        monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None, v=term - held: v)
        validation.check_solve_memory(n, solver, lattice=lattice, **check)
        with pytest.raises(memory.DeviceMemoryShort) as info:
            validation.check_solve_memory(n, solver, **check)
        assert info.value.need_bytes == validation.gpu_dense_work_bytes(n, solver, itemsize=4)
        monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None, v=term - held - 1: v)
        with pytest.raises(memory.DeviceMemoryShort) as info:
            validation.check_solve_memory(n, solver, lattice=lattice, **check)
        # The full term is the need after a release of the device data.
        assert info.value.need_bytes == term - held and info.value.full_bytes == term
    # The 3D panel solver does not use the data of a lattice.
    term = validation.gpu_dense_work_bytes(n, "panel3d", itemsize=4)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: term - 1)
    with pytest.raises(memory.DeviceMemoryShort):
        validation.check_solve_memory(n, "panel3d", device="gpu", dtype="float32", raise_short=True, lattice=lattice)


def _tabulated(points: int, slope: float = 1.0, circulation: bool = False):
    """Return a tabulated section polar with *points* table points."""
    alpha = np.radians(np.linspace(-20.0, 20.0, points))
    cl = 2.0 * np.pi * slope * alpha
    return vt.TabulatedAirfoil(name=f"p{points}", alpha=alpha, Cl_data=cl, Cd_data=0.01 + 0.02 * alpha**2,
                               Cm_data=0.0 * alpha, Re=1e6, Cl_circulation_data=1.1 * cl if circulation else None)


def _polar_lattice(solver_name: str, root, tip, n_panels: int = 8, beta: float = 0.0):
    """Return a lifting-line lattice of a wing with the polars *root* and *tip*, and its unknown count."""
    from ventorum.solvers.factory import make_solver
    from ventorum.solvers.lattice_base import _unknown_count

    wing = vt.LiftingSurface(semi_span=3.0, n_panels=n_panels, sections=[
        vt.WingSection(0.0, 1.0, airfoil=root), vt.WingSection(1.0, 0.7, airfoil=tip)])
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    condition = vt.FlightCondition(alpha=0.02, beta=beta)
    settings = vt.SolverSettings(solver_type=solver_name, n_panels=n_panels)
    lattice = make_solver(solver_name).build(aircraft, settings, condition, None, aircraft.moment_reference())
    return lattice, _unknown_count(lattice, condition, None, settings)


def _rows(count: int, points: int) -> int:
    """Return the bytes of *count* rows of polar tables with *points* points, from the array shapes.

    One float64 angle per point, and per interval four curves (lift, lift
    slope, drag, moment) with four float64 coefficients each.
    """
    return count * (8 * points + 4 * 4 * 8 * (points - 1))


def test_polar_table_bytes_are_the_size_of_the_device_tables(monkeypatch):
    """The count of the polar tables is the size of the arrays that the GPU path makes (CPU test).

    ``engine.polar_struct`` makes one row per distinct tabulated airfoil,
    and each row has the size of the largest table. The test makes the
    tables with the PyTorch kernels on the CPU.
    """
    from types import SimpleNamespace

    from ventorum.gpu import engine, kernels_torch

    monkeypatch.setattr(engine, "DEVICE", "cpu")
    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "torch")
    data = SimpleNamespace(k=kernels_torch.kernels("float32"), _cache={})
    line, small, large = vt.LinearAirfoil(), _tabulated(5), _tabulated(9, circulation=True)
    # The largest table is not the first one in the third list.
    for airfoils, rows in (([line] * 4, _rows(1, 2)), ([small] * 4, _rows(1, 5)), ([small, large] * 3, _rows(2, 9)),
                           ([line, small, _tabulated(5), small], _rows(2, 5))):
        for circulation in (False, True):
            _, tensors = engine.polar_struct(data, airfoils, circulation=circulation)
            size = sum(tensors[name].untyped_storage().nbytes() for name in ("x", "ccl", "cdcl", "ccd", "ccm"))
            assert memory._table_bytes(airfoils) == size == rows


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("solver_name", ["linear", "nonlinear"])
def test_device_term_counts_the_section_polar_tables(monkeypatch, solver_name, precision):
    """The lifting-line device term counts the polar tables of the lattice (CPU test).

    A wing with other polars at the root and at the tip has a blended polar
    on each strip, so its tables have one row per strip: as large as the
    dense arrays on a small mesh. The loads keep one set of tables and the
    nonlinear solve a second set for the strips of the unknowns. A free
    device memory of exactly the term passes; one byte less is short.
    """
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 10**15)
    itemsize = validation.GPU_PRECISION_ITEMSIZE[precision]
    sets = 2 if solver_name == "nonlinear" else 1
    one = _tabulated(31)
    for tip, beta, polars in ((one, 0.0, 1), (_tabulated(31, slope=0.9), 0.0, 8), (_tabulated(31, slope=0.9), 0.1, 8)):
        lattice, n = _polar_lattice(solver_name, one, tip, beta=beta)
        assert n == (8 if beta == 0.0 else 16)
        # The mirror strips share their blended polar: one row per strip of one half.
        assert len({id(af) for af in lattice.airfoils}) == polars
        tables = sets * _rows(polars, 31)
        assert memory.polar_table_bytes(lattice, solver_name, n) == tables
        need = validation.gpu_bytes_per_unknown2(solver_name, itemsize) * n * n + tables
        assert validation.gpu_dense_work_bytes(n, solver_name, itemsize=itemsize, lattice=lattice) == need
        monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None, v=need: v)
        check = dict(device="gpu", dtype=precision, raise_short=True, lattice=lattice)
        validation.check_solve_memory(n, solver_name, **check)
        monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None, v=need - 1: v)
        with pytest.raises(memory.DeviceMemoryShort) as info:
            validation.check_solve_memory(n, solver_name, **check)
        assert info.value.need_bytes == need


@pytest.mark.parametrize("solver_name", ["linear", "nonlinear"])
def test_device_term_follows_the_section_points_of_the_lattice(monkeypatch, solver_name):
    """A lattice without section points gets its own, smaller device term (CPU test).

    The rules are those of ``LLTSettings.section_point``: Weissinger points
    on all strips (the default), quarter-chord points on all strips, or
    ``"auto"``, which selects by the sweep of the quarter-chord line. Before
    the change, the term with section points refused cases that fit.
    """
    from ventorum.solvers.factory import make_solver
    from ventorum.solvers.linear import LLTSettings

    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 10**15)
    n = 8
    terms = {points: validation.gpu_bytes_per_unknown2(solver_name, 4, section_points=points) * n * n
             for points in (True, False)}
    assert terms[False] < terms[True]
    for rule, sweep_deg, points in (("weissinger", 0.0, True), ("quarter_chord", 0.0, False),
                                    ("quarter_chord", 30.0, False), ("auto", 0.0, False), ("auto", 30.0, True)):
        wing = vt.LiftingSurface(semi_span=3.0, n_panels=n, sweep_le=np.radians(sweep_deg),
                                 sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])
        aircraft = vt.Aircraft(surfaces=[wing])
        aircraft.compute_reference_values()
        settings = LLTSettings(solver_type=solver_name, n_panels=n, section_point=rule)
        lattice = make_solver(solver_name).build(aircraft, settings, vt.FlightCondition(alpha=0.02), None,
                                                 aircraft.moment_reference())
        assert memory.uses_section_points(lattice) is points, (rule, sweep_deg)
        need = terms[points] + memory.polar_table_bytes(lattice, solver_name, n)
        assert validation.gpu_dense_work_bytes(n, solver_name, itemsize=4, lattice=lattice) == need
        check = dict(device="gpu", dtype="float32", raise_short=True, lattice=lattice)
        monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None, v=need: v)
        validation.check_solve_memory(n, solver_name, **check)
        monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None, v=need - 1: v)
        with pytest.raises(memory.DeviceMemoryShort) as info:
            validation.check_solve_memory(n, solver_name, **check)
        assert info.value.need_bytes == need


def test_device_term_of_the_unknown_strips_uses_the_solved_half(monkeypatch):
    """The nonlinear tables of the unknowns have one row per distinct polar of the solved strips only (CPU test).

    Here each strip of the lattice has its own polar object, also the
    mirror strips. The loads read all of them; a folded solve reads the
    right half for its unknowns.
    """
    lattice, n = _polar_lattice("nonlinear", _tabulated(5), _tabulated(5, slope=0.9))
    lattice.airfoils[:] = [_tabulated(5) for _ in lattice.airfoils]
    assert (lattice.n_strips, n) == (16, 8)
    assert memory.polar_table_bytes(lattice, "linear", n) == _rows(16, 5)
    assert memory.polar_table_bytes(lattice, "nonlinear", n) == _rows(16 + 8, 5)
    assert memory.polar_table_bytes(lattice, "nonlinear", 16) == _rows(16 + 16, 5)


def test_device_check_leaves_out_the_polar_tables_that_the_lattice_holds(monkeypatch):
    """The check does not count the polar tables that the next solve uses again (CPU test).

    The device data of a lattice keep the tables with the token of their
    airfoils. The next solve uses them again when the airfoils did not
    change; after a change it makes new tables. The message of the error
    names the tables when they are large.
    """
    from types import SimpleNamespace

    from ventorum.gpu import engine

    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 10**15)
    root = _tabulated(4000)
    lattice, n = _polar_lattice("nonlinear", root, _tabulated(4000, slope=0.9))
    rows = _rows(8, 4000)
    data = SimpleNamespace(_fixed={}, _cache={"loads_geo": {}})
    lattice.geom_cache[("gpu_lattice", "cuda:0", "float32", "warp")] = data

    def solved():
        # The entries of engine.polar_struct: the token, the objects that it names, the struct and its tensors.
        right = [af for af, side in zip(lattice.airfoils, lattice.strip_is_right) if side]
        data._cache[("polars", "all", False)] = (*engine._airfoil_token(lattice.airfoils), None, None)
        data._cache[("polars", ("unknowns", True), True)] = (*engine._airfoil_token(right), None, None)

    assert memory.held_polar_bytes(lattice, "float32", "nonlinear", n) == 0
    solved()
    assert memory.held_polar_bytes(lattice, "float32", "linear", n) == rows
    assert memory.held_polar_bytes(lattice, "float32", "nonlinear", n) == 2 * rows
    # Another precision, or an unfolded solve, has its own tables.
    assert memory.held_polar_bytes(lattice, "float64", "nonlinear", n) == 0
    assert memory.held_polar_bytes(lattice, "float32", "nonlinear", 2 * n) == rows
    term = validation.gpu_dense_work_bytes(n, "nonlinear", itemsize=4, lattice=lattice)
    dense = validation.gpu_bytes_per_unknown2("nonlinear", 4) * n * n
    assert term == dense + 2 * rows
    check = dict(device="gpu", dtype="float32", raise_short=True, lattice=lattice)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: dense)
    validation.check_solve_memory(n, "nonlinear", **check)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: dense - 1)
    with pytest.raises(memory.DeviceMemoryShort) as info:
        validation.check_solve_memory(n, "nonlinear", **check)
    assert info.value.need_bytes == dense and "polar tables" not in str(info.value)
    # A strip with another polar, or a polar with new values: the solve makes new tables.
    lattice.airfoils[7] = lattice.airfoils[8] = root
    assert lattice.strip_is_right[8] and lattice.strip_mirror[8] == 7
    assert memory.held_polar_bytes(lattice, "float32", "nonlinear", n) == 0
    solved()
    assert memory.held_polar_bytes(lattice, "float32", "nonlinear", n) == 2 * rows
    root.Cd_data = root.Cd_data + 0.001
    assert memory.held_polar_bytes(lattice, "float32", "nonlinear", n) == 0
    with pytest.raises(memory.DeviceMemoryShort) as info:
        validation.check_solve_memory(n, "nonlinear", **check)
    tables = memory.polar_table_bytes(lattice, "nonlinear", n)
    assert info.value.need_bytes == dense + tables
    count = validation.gpu_bytes_per_unknown2("nonlinear", 4) / 4
    assert (f"({count:.3g} dense float32 arrays in device memory, from the measured GPU peak, and "
            f"{tables / 2**20:.1f} MiB of section polar tables)") in str(info.value)


@pytest.mark.gpu
@pytest.mark.parametrize("solver_name", ["vlm", "linear", "nonlinear"])
def test_repeated_gpu_solve_does_not_count_the_tensors_it_holds(monkeypatch, solver_name):
    """A repeated solve whose rest of the term fits runs on the GPU at once, without a release or a warning.

    One byte less of free device memory makes the check short: the GPU path
    then releases the cached data and falls back, because the free memory of
    this test does not grow.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.solvers.factory import make_solver

    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float32")
    aircraft = vt.Aircraft(surfaces=[_wing()])
    aircraft.compute_reference_values()
    settings = vt.SolverSettings(solver_type=solver_name, n_panels=6, n_chord=1, use_symmetry=True, max_iterations=10)
    solver, ref_point = make_solver(solver_name), aircraft.moment_reference()

    def solve():
        condition = vt.FlightCondition(alpha=0.02)
        lattice = solver.build(aircraft, settings, condition, None, ref_point)
        return lattice, solver.solve_lattice(lattice, condition, settings, aircraft.S_ref, aircraft.b_ref,
                                             aircraft.c_ref, ref_point=ref_point)

    lattice, first = solve()
    assert first.details["dispatch"]["device"] == "gpu"
    n = 6
    held = memory.fixed_tensor_bytes(lattice, "float32", n)
    # The vortex lattice keeps the normal part (and an empty vector), and the velocities at the load points.
    assert held == 4 * n * n + 12 if solver_name == "vlm" else held in (16 * n * n, 32 * n * n)
    points = memory.held_point_bytes(lattice, "float32", n)
    assert points == (72 * n * n if solver_name == "vlm" else 0)
    # The polar tables stay on the GPU too, with one small row for the linear airfoil of this wing.
    tables = memory.polar_table_bytes(lattice, solver_name, n)
    assert memory.held_polar_bytes(lattice, "float32", solver_name, n) == tables
    held += tables
    if solver_name == "vlm":
        free = validation.gpu_bytes_per_unknown2("vlm", 4) * n * n + tables - held
        assert free < validation.gpu_dense_work_bytes(n, "vlm", itemsize=4, lattice=lattice) - held
    else:
        free = validation.gpu_dense_work_bytes(n, solver_name, itemsize=4, lattice=lattice) - held
    limit = [free]
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: limit[0])
    released = []
    real_release = memory.release
    monkeypatch.setattr(memory, "release", lambda: released.append(True) or real_release())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, again = solve()
    assert again.details["dispatch"]["device"] == "gpu"
    assert not released and _memory_warnings(caught) == []
    assert again.totals.CL == first.totals.CL
    np.testing.assert_array_equal(again.details["gamma"], first.details["gamma"])
    limit[0] = free - 1
    with pytest.warns(RuntimeWarning, match="falls back to the CPU"):
        _, short = solve()
    assert short.details["dispatch"]["device"] == "cpu" and released
    _memory_note(short)


def _plain_sweep(solver_name, n=6, angles=5, last=4.0, **options):
    """Return a function that solves a sweep of a rectangular wing with *n* strips per half."""
    wing = vt.LiftingSurface(semi_span=3.0, n_panels=n, sections=[vt.WingSection(0.0, 1.0, **options),
                                                                  vt.WingSection(1.0, 1.0, **options)])
    settings = vt.SolverSettings(solver_type=solver_name, n_panels=n, max_iterations=30)
    return lambda: vt.analyze_sweep(wing, np.linspace(0.0, last, angles), V_inf=30.0, settings=settings, backend="serial")


@pytest.mark.parametrize("solver_name", ["linear", "nonlinear"])
def test_sweep_without_the_memory_of_one_case_solves_on_the_cpu_and_says_so(monkeypatch, solver_name):
    """A sweep goes to the CPU only when not even one case fits: one warning, and a note on each result (CPU test).

    The device check comes before the first use of the GPU, so the test
    needs no GPU. The warning gives the need of one case.
    """
    pytest.importorskip("torch")
    _gpu_dispatch(monkeypatch)
    monkeypatch.setattr(gpu, "_precision", "float32")
    n = 6
    one = validation.gpu_dense_work_bytes(n, solver_name, itemsize=4)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: one - 1)
    monkeypatch.setattr(memory, "_allocated_bytes", lambda: 0)
    sweep = _plain_sweep(solver_name, n)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = sweep()
    texts = [str(w.message) for w in _memory_warnings(caught)]
    assert len(texts) == 1 and "falls back to the CPU" in texts[0]
    assert f"The {solver_name} solve with {n} unknowns" in texts[0]
    for result in results:
        assert result.details["dispatch"]["device"] == "cpu"
        assert f"The {solver_name} solve with {n} unknowns" in _memory_note(result)
    monkeypatch.setattr(gpu, "_device", "cpu")
    for result, cpu in zip(results, sweep(), strict=True):
        assert result.totals.CL == cpu.totals.CL
        np.testing.assert_array_equal(result.details["gamma"], cpu.details["gamma"])


class _Parts:
    """A group solve of the GPU path that accepts at most *fits* cases, and a record of its calls (no GPU needed).

    *fits* maps the number of the try to the largest number of cases that the
    GPU can solve in it. A larger part raises an out-of-memory error.
    """

    def __init__(self, monkeypatch, fits, *, short=False, part=None):
        from types import SimpleNamespace

        from ventorum.gpu import pipeline

        self.calls, self.releases = [], 0
        _gpu_dispatch(monkeypatch)
        monkeypatch.setattr(memory, "_allocated_bytes", lambda: None)

        def group(solver, lattice, conditions, *args, previous=None, first=True, **kwargs):
            k = len(conditions)
            self.calls.append((k, None if previous is None else previous[0], first))
            if k > fits(len(self.calls)):
                if short:
                    raise memory.DeviceMemoryShort(f"The test system of {k} cases", 2**20, 2**19, "cuda:0")
                raise MemoryError(f"CUDA out of memory. Tried to allocate {k}.00 MiB.")
            alphas = [c.alpha for c in conditions]
            infos = [SimpleNamespace(converged=a < 0.0599) for a in alphas]
            return ({"gamma": np.array([[a, 0.0] for a in alphas])}, infos, None, {}), None

        def results(solver, lattice, conditions, arrays, setups, umap, *args, dispatch_reason, **kwargs):
            return [(c.alpha, row[0], dispatch_reason) for c, row in zip(conditions, arrays["gamma"])]

        def release():
            self.releases += 1
            return 0

        monkeypatch.setattr(pipeline, "_solve_group", group)
        monkeypatch.setattr(pipeline, "_results", results)
        monkeypatch.setattr(memory, "release", release)
        monkeypatch.setattr(validation, "gpu_part_cases", part or (lambda n, solver, *, cases, **kwargs: cases))

    def solve(self, cases=8, solver_name="nonlinear"):
        """Run a sweep of *cases* angles (0.01 rad apart); return the results, the reason and the warnings."""
        import time

        from ventorum.gpu import pipeline
        from ventorum.solvers.factory import make_solver

        aircraft = vt.Aircraft(surfaces=[_wing()])
        aircraft.compute_reference_values()
        settings = vt.SolverSettings(solver_type=solver_name, n_panels=6)
        conditions = [vt.FlightCondition(alpha=0.01 * i) for i in range(cases)]
        solver, ref_point = make_solver(solver_name), aircraft.moment_reference()
        lattice = solver.build(aircraft, settings, conditions[0], None, ref_point)
        refs = (aircraft.S_ref, aircraft.b_ref, aircraft.c_ref)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            results, reason = pipeline.solve_batch(solver, lattice, conditions, settings, *refs, ref_point, 0, True,
                                                   time.perf_counter(), return_reason=True)
        return results, reason, [str(w.message) for w in _memory_warnings(caught)]


def test_a_sweep_makes_the_data_of_its_memory_check_once(monkeypatch):
    """The unknown map and the unknown count depend on the symmetry of a case only: one of each per kind, not per case."""
    from ventorum.gpu import pipeline
    from ventorum.solvers import lattice_base
    from ventorum.solvers.factory import make_solver

    maps, counts = [], []
    make_map, count = pipeline._case_unknown_map, lattice_base._unknown_count
    monkeypatch.setattr(pipeline, "_case_unknown_map", lambda *args: maps.append(1) or make_map(*args))
    monkeypatch.setattr(lattice_base, "_unknown_count", lambda *args: counts.append(1) or count(*args))
    run = _Parts(monkeypatch, lambda k: 12)
    run.solve(cases=12)
    assert run.calls == [(12, None, True)] and len(maps) == 1

    aircraft = vt.Aircraft(surfaces=[_wing()])
    aircraft.compute_reference_values()
    settings, ref_point = vt.SolverSettings(solver_type="linear", n_panels=6), aircraft.moment_reference()
    conditions = [vt.FlightCondition(alpha=0.01 * i, beta=0.1 * (i > 8)) for i in range(12)]
    lattice = make_solver("linear").build(aircraft, settings, conditions[0], None, ref_point)
    for cases, unknowns, kinds in ((conditions[:9], 6, 1), (conditions, 12, 2)):
        counts.clear()
        assert lattice_base._batch_unknown_count(lattice, cases, [None] * len(cases), settings, ref_point) == unknowns
        assert len(counts) == kinds


def test_batch_that_fits_is_not_divided(monkeypatch):
    run = _Parts(monkeypatch, lambda k: 8)
    results, reason, texts = run.solve()
    assert run.calls == [(8, None, True)] and run.releases == 0 and texts == []
    assert [r[2] for r in results] == [reason] * 8


def test_batch_with_a_short_device_memory_runs_in_the_parts_that_fit(monkeypatch):
    """After the second short memory, the free memory gives the size of each part; a part continues the one before it.

    The part of three cases fits once more than the first part, because the
    lattice holds its device data then. The cases of 0.06 rad and more do not
    converge in this test, so the last part does not start from them.
    """
    sizes = iter([2, 5, 1])
    run = _Parts(monkeypatch, lambda k: 5 if k > 2 else 0, short=True,
                 part=lambda n, solver, *, cases, **kwargs: min(next(sizes), cases))
    results, reason, texts = run.solve()
    assert run.calls == [(8, None, True), (8, None, True), (2, None, True), (5, 0.01, False), (1, None, False)]
    assert run.releases == 1 and texts == []
    assert [r[0] for r in results] == [r[1] for r in results] == [0.01 * i for i in range(8)]
    assert {r[2] for r in results} == {f"{reason}; solved in 3 parts for the free device memory"}


def test_out_of_memory_halves_the_cases_of_a_batch(monkeypatch):
    """An out-of-memory error in spite of the check halves the parts; the parts that are solved stay solved."""
    run = _Parts(monkeypatch, lambda k: 2)
    results, reason, texts = run.solve()
    assert [c[0] for c in run.calls] == [8, 8, 4, 2, 2, 2, 2]
    assert run.releases == 3 and texts == []
    assert all(r is not None for r in results)
    assert {r[2] for r in results} == {f"{reason}; solved in 4 parts for the free device memory"}


def test_a_part_gets_a_second_try_after_a_release(monkeypatch):
    """One out-of-memory error after a solved part releases the GPU data; the same cases then run again."""
    run = _Parts(monkeypatch, lambda k: 0 if k in (1, 2, 5, 8) else 1)
    results, reason, texts = run.solve(cases=2)
    assert [c[0] for c in run.calls] == [2, 2, 1, 1]
    run = _Parts(monkeypatch, lambda k: 0 if k == 5 else 2)
    results, reason, texts = run.solve()
    assert [c[0] for c in run.calls] == [8, 8, 4, 2, 2, 2, 2, 2] and run.releases == 4 and texts == []
    assert {r[2] for r in results} == {f"{reason}; solved in 4 parts for the free device memory"}


def test_batch_without_the_memory_of_one_case_goes_to_the_cpu(monkeypatch):
    """One case alone without memory ends the GPU path with one warning, also after a solved part."""
    from ventorum.gpu import pipeline

    run = _Parts(monkeypatch, lambda k: 0)
    results, reason, texts = run.solve()
    assert results is None and reason == pipeline.REASON_OUT_OF_MEMORY and len(texts) == 1
    assert [c[0] for c in run.calls] == [8, 8, 4, 2, 1]
    run = _Parts(monkeypatch, lambda k: 4 if k == 3 else 0)
    results, reason, texts = run.solve()
    assert results is None and reason == pipeline.REASON_OUT_OF_MEMORY and len(texts) == 1
    assert [c[0] for c in run.calls] == [8, 8, 4, 4, 4, 2, 1]
    run = _Parts(monkeypatch, lambda k: 0, short=True, part=lambda n, solver, *, cases, **kwargs: 1)
    results, reason, texts = run.solve()
    assert results is None and "The test system of 1 cases" in reason and len(texts) == 1
    assert [c[0] for c in run.calls] == [8, 8, 1]


@pytest.mark.gpu
@pytest.mark.parametrize("kernels", ["warp", "torch"])
@pytest.mark.parametrize("solver_name", ["vlm", "linear", "nonlinear"])
def test_gpu_sweep_in_parts_gives_the_results_of_one_batch(monkeypatch, solver_name, kernels):
    """A sweep with the memory of a few cases runs on the GPU in parts, with the results of the whole batch.

    The nonlinear sweep starts each part from the last case of the part
    before it. Another start gives the same root, but only within the
    tolerance of the solver (about 1e-7 m^2/s here).
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.geometry import lattice_cache

    if kernels == "warp" and not gpu.warp_available():
        pytest.skip("NVIDIA Warp cannot run on this machine.")
    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float64")
    monkeypatch.setattr(gpu, "_kernels", kernels)
    alpha = np.radians(np.linspace(-20.0, 20.0, 81))
    polar = vt.TabulatedAirfoil(name="stall", alpha=alpha, Cl_data=1.2 * np.sin(np.pi * alpha / np.radians(24.0)),
                                Cd_data=0.01 + 0.0 * alpha, Cm_data=0.0 * alpha, Re=1.0e6)
    sweep = _plain_sweep(solver_name, n=8, angles=14, last=13.0, airfoil=polar)
    whole = sweep()
    lattice = whole[0].details["lattice"]
    # Six cases of the vortex lattice need more memory than its loads.
    n, cases = (lattice.n_panels // 2, 6) if solver_name == "vlm" else (8, 4)
    room = math.ceil(validation.gpu_dense_work_bytes(n, solver_name, itemsize=8, lattice=lattice, cases=cases)
                     / validation.GPU_PART_FRACTION)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: room)
    monkeypatch.setattr(memory, "_allocated_bytes", lambda: 0)
    lattice_cache.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parts = sweep()
    assert _memory_warnings(caught) == []
    reasons = {r.details["dispatch"]["reason"] for r in parts}
    assert len(reasons) == 1 and " parts for the free device memory" in reasons.pop()
    for a, b in zip(parts, whole, strict=True):
        assert a.details["dispatch"]["device"] == b.details["dispatch"]["device"]
        assert a.converged == b.converged
        np.testing.assert_allclose(a.details["gamma"], b.details["gamma"], rtol=0, atol=1e-11)
        assert not any(n.startswith(memory.NOTE_DEVICE_MEMORY) for n in a.details["notes"])


@pytest.mark.gpu
@pytest.mark.parametrize("solver_name", ["linear", "nonlinear"])
def test_gpu_batch_that_fits_has_the_bits_of_an_unlimited_batch(monkeypatch, solver_name):
    """A batch with exactly its device term as free memory runs on the GPU, with the same bits as without a limit."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.geometry import lattice_cache

    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float32")
    wing = vt.LiftingSurface(semi_span=3.0, n_panels=6, sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])
    settings = vt.SolverSettings(solver_type=solver_name, n_panels=6, max_iterations=30)

    def sweep():
        lattice_cache.clear()
        return vt.analyze_sweep(wing, np.linspace(0.0, 4.0, 5), V_inf=30.0, settings=settings, backend="serial")

    free = sweep()
    lattice = free[0].details["lattice"]
    need = validation.gpu_dense_work_bytes(6, solver_name, itemsize=4, lattice=lattice, cases=5)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda device=None: need)
    for result, reference in zip(sweep(), free, strict=True):
        assert result.details["dispatch"]["device"] == "gpu"
        assert result.totals.CL == reference.totals.CL
        np.testing.assert_array_equal(result.details["gamma"], reference.details["gamma"])


def test_memory_query_scope_reuses_one_query_and_requeries_after(monkeypatch):
    """One query serves the checks of a scope, and the next scope reads the memory again."""
    monkeypatch.setattr(gpu, "_device", "gpu")
    n = 300
    # float32 just fits, float64 does not.
    small, large = (validation.gpu_dense_work_bytes(n, "vlm", itemsize=itemsize) for itemsize in (4, 8))
    assert large > small
    called = []
    values = iter([small, 1])

    def free(device=None):
        called.append(True)
        return next(values)

    monkeypatch.setattr(panel_gpu, "free_device_bytes", free)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with validation._memory_query_scope():
            validation.check_solve_memory(n, "vlm", dtype="float32")
            validation.check_solve_memory(n, "vlm", dtype="float64")
    messages = [str(w.message) for w in _memory_warnings(caught)]
    assert len(messages) == 1 and f"{large} bytes" in messages[0]
    assert len(called) == 1
    # The next scope queries the new memory state (1 B) and warns for float32 too.
    with pytest.warns(RuntimeWarning, match="device memory"):
        with validation._memory_query_scope():
            validation.check_solve_memory(n, "vlm", dtype="float32")
    assert len(called) == 2


@pytest.mark.gpu
def test_one_device_memory_query_per_llt_sweep(monkeypatch):
    """A linear lifting-line sweep on the GPU reads the free device memory at most once."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.gpu import memory as gpu_memory

    monkeypatch.setattr(gpu, "_device", "auto")
    called = []
    real = gpu_memory.free_device_bytes

    def count(device=None):
        called.append(True)
        return real(device)

    monkeypatch.setattr(gpu_memory, "free_device_bytes", count)
    wing = vt.LiftingSurface(
        name="W", semi_span=5.0, sweep_le=np.radians(30.0),
        sections=[vt.WingSection(y_frac=0.0, chord=1.5), vt.WingSection(y_frac=1.0, chord=0.6)],
    )
    settings = vt.SolverSettings(solver_type="linear", n_panels=80)
    results = vt.analyze_sweep(wing, np.linspace(-4.0, 12.0, 33), V_inf=30.0, settings=settings)
    assert results[0].details["dispatch"]["device"] == "gpu"
    assert len(called) <= 1


@pytest.mark.gpu
def test_one_device_memory_query_per_solve(monkeypatch):
    """A single lifting-line solve on the GPU reads the free device memory once."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.gpu import memory as gpu_memory
    from ventorum.solvers.factory import make_solver

    monkeypatch.setattr(gpu, "_device", "gpu")
    called = []
    real = gpu_memory.free_device_bytes

    def count(device=None):
        called.append(True)
        return real(device)

    monkeypatch.setattr(gpu_memory, "free_device_bytes", count)
    wing = vt.LiftingSurface(
        name="W", semi_span=5.0, sweep_le=np.radians(30.0),
        sections=[vt.WingSection(y_frac=0.0, chord=1.5), vt.WingSection(y_frac=1.0, chord=0.6)],
    )
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    settings = vt.SolverSettings(solver_type="linear", n_panels=40)
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    result = make_solver("linear").solve(aircraft, condition, settings)
    assert result.details["dispatch"]["device"] == "gpu"
    assert len(called) == 1


@pytest.mark.gpu
def test_early_checks_of_a_panel_solve_do_not_read_the_device_memory(monkeypatch):
    """The early checks of a 3D panel solve on the GPU leave the device memory to the GPU path of the solver.

    That path reads it with its own function (``panel_gpu.free_device_bytes``).
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.gpu import memory as gpu_memory

    monkeypatch.setattr(gpu, "_device", "gpu")
    called = []
    real = gpu_memory.free_device_bytes

    def count(device=None):
        called.append(True)
        return real(device)

    monkeypatch.setattr(gpu_memory, "free_device_bytes", count)
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02)
    settings = vt.SolverSettings(n_panels=6, n_chord=2, panel_backend="gpu", panel_cache=False)
    result = PanelMethodSolver().solve(wing, condition, settings)
    assert result.details["dispatch"]["device"] == "gpu"
    assert called == []
