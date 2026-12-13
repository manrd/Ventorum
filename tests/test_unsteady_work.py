"""Check the work estimates, progress and wake-step warnings of the unsteady solvers."""

from __future__ import annotations

import io
from unittest.mock import Mock

import numpy as np
import pytest

import ventorum as vt
from ventorum.agent.tools import _harmonic_work, _time_march_work
from ventorum.core.errors import InputError
from ventorum.solvers.horseshoe import VortexLatticeSolver
from ventorum.unsteady import response
from ventorum.unsteady.derivatives import K_ZERO_PROBE, _build_unsteady_trust
from ventorum.unsteady.harmonic import _HarmonicRingSystem
from ventorum.unsteady.timedomain import _TimeDomainStepper


def _inputs(alpha=0.0, taper=1.0):
    """Return a wing with root chord 1 m at incidence alpha [rad]."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=3.0,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=taper)],
    )
    return wing, vt.FlightCondition(V_inf=20.0, alpha=alpha), vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=8)


def test_estimates_match_agent_without_solving(monkeypatch):
    """Include the real mesh, controls, ground, wake lengths and both indicial marches."""
    def unexpected(*args, **kwargs):
        pytest.fail("An estimate started a solve or called a history or progress function.")

    monkeypatch.setattr(VortexLatticeSolver, "solve_batch", unexpected)
    monkeypatch.setattr(_HarmonicRingSystem, "__init__", unexpected)
    monkeypatch.setattr(response, "_solve_time_rings", unexpected)
    wing, fc, st = _inputs(alpha=0.03, taper=0.3)
    wing.controls = [vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.5, deflection=0.0)]
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    fc.h = 1.0
    st.chord_spacing = "cosine"
    st.n_chord = None
    opts = dict(estimate_only=True, progress=unexpected)
    work = vt.dynamic_derivatives(wing, fc, st, k=[0.0, 0.2], wake_chords=2.5, controls=["flap"], **opts)
    assert work == _harmonic_work(ac, st, fc, n_k=2, wake_chords=2.5, n_controls=1)
    assert work > vt.dynamic_derivatives(wing, fc, st, wake_chords=1.0, **opts) > 0
    work = vt.time_response(ac, fc, st, n_steps=3, dt=0.01, initial_wake="steady",
                            initial_wake_length=2.2, gust=unexpected, **opts)
    assert work == _time_march_work(ac, st, fc, n_steps=3, t_end_s=None, dt_s=0.01,
                                    initial_wake="steady", initial_wake_length_m=2.2)
    t_end = 2.0 * ac.c_ref / (2.0 * fc.V_inf)
    assert vt.time_response(wing, fc, st, t_end=t_end, **opts) == _time_march_work(
        ac, st, fc, n_steps=None, t_end_s=t_end, dt_s=None,
    )
    assert vt.indicial_response(ac, fc, st, kind="control", control="flap", s_end=2.0, **opts) == _time_march_work(
        ac, st, fc, n_steps=None, t_end_s=t_end, dt_s=None, n_marches=2,
    )
    assert st.n_chord is None
    with pytest.raises(InputError, match="Unknown control"):
        vt.indicial_response(ac, fc, st, kind="control", control="missing", **opts)


@pytest.mark.parametrize("solve, kwargs, alpha, unit, count", [
    (vt.dynamic_derivatives, dict(k=[0.0, 0.1, 0.1]), 0.0, "frequency", 3),
    (vt.dynamic_derivatives, dict(k=[K_ZERO_PROBE]), 0.0, "frequency", 1),
    (vt.time_response, dict(t_end=0.03, dt=0.01, store="strengths"), 0.02, "step", 3),
    (vt.indicial_response, dict(kind="gust", s_end=0.5), 0.0, "step", 2),
    (vt.indicial_response, dict(kind="gust", s_end=0.5), 0.02, "step", 4),
])
def test_progress_and_result_parity(monkeypatch, solve, kwargs, alpha, unit, count):
    """Report requested frequencies or completed steps once and keep the results identical."""
    args = _inputs(alpha)
    stream = io.StringIO()
    flush = Mock(wraps=stream.flush)
    monkeypatch.setattr(stream, "flush", flush)
    monkeypatch.setattr("sys.stderr", stream)
    ref = solve(*args, **kwargs).to_dict()
    events = []
    got = solve(*args, **kwargs, progress=lambda done, total: events.append((done, total)))
    assert events == [(i, count) for i in range(1, count + 1)]
    assert got.to_dict() == ref
    assert stream.getvalue() == ""
    assert solve(*args, **kwargs, progress=True).to_dict() == ref
    assert stream.getvalue().splitlines() == [f"{unit} {i}/{count}" for i in range(1, count + 1)]
    assert flush.call_count == count


def test_progress_during_solve(monkeypatch):
    """A callback exception must stop the next step or frequency."""
    for cls, method, solve, kwargs, expected in [
        (_TimeDomainStepper, "advance_prescribed", vt.time_response, dict(n_steps=3), [0, 1]),
        (_HarmonicRingSystem, "solve_circulations", vt.dynamic_derivatives, dict(k=[0.1, 0.2]), [0.1]),
    ]:
        original = getattr(cls, method)
        calls = []

        def record(self, index, *args, _original=original, _calls=calls, **kw):
            _calls.append(index)
            return _original(self, index, *args, **kw)

        monkeypatch.setattr(cls, method, record)
        with pytest.raises(RuntimeError, match="stop"):
            solve(*_inputs(), **kwargs, progress=Mock(side_effect=RuntimeError("stop")))
        assert calls == expected


def _never_called(t):
    pytest.fail("An estimate called a motion or control callable.")


@pytest.mark.parametrize("kwargs, match", [
    (dict(motion={"pitch": "x"}), "Motion pitch must be a 1-D array"),
    (dict(motion={"bogus": _never_called}), "Unknown motion axis"),
    (dict(motion={"pitch": [0.0, 0.1]}), "must have length n_steps \\+ 1 = 3"),
    (dict(controls={"nope": _never_called}), "Unknown control surface"),
    (dict(gust=5), "gust must be a callable"),
    (dict(initial_wake="steady", initial_wake_length=1.0e9), "memory limit"),
])
def test_estimate_refuses_the_inputs_of_a_march(kwargs, match):
    """Regression: the time-response estimate accepted inputs that the march refuses."""
    for estimate_only in (True, False):
        with pytest.raises(InputError, match=match):
            vt.time_response(*_inputs(), n_steps=2, estimate_only=estimate_only, **kwargs)


def test_estimate_accepts_callables_without_calling_them():
    wing, fc, st = _inputs()
    wing.controls = [vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.75, deflection=0.0)]
    work = vt.time_response(wing, fc, st, n_steps=2, estimate_only=True,
                            motion={"pitch": _never_called, "z": np.zeros(3)},
                            controls={"flap": _never_called}, gust=lambda points, t: pytest.fail("gust called"))
    assert work > 0


@pytest.mark.parametrize("solve, kwargs", [
    (vt.dynamic_derivatives, {}), (vt.time_response, dict(n_steps=1)), (vt.indicial_response, dict(kind="gust")),
])
def test_run_options(solve, kwargs):
    with pytest.raises(InputError, match="progress"):
        solve(*_inputs(), **kwargs, progress="yes")
    with pytest.raises(InputError, match="estimate_only"):
        solve(*_inputs(), **kwargs, estimate_only=1)


@pytest.mark.parametrize("solve, kwargs", [
    (vt.dynamic_derivatives, {}), (vt.time_response, dict(n_steps=2)), (vt.indicial_response, dict(kind="gust", s_end=0.5)),
])
def test_taper_warning_preserves_steady_trust(solve, kwargs):
    res = solve(*_inputs(taper=0.3), **kwargs)
    base = res.base.totals.trust
    assert (res.trust.rating, res.trust.score) == (base.rating, base.score)
    assert not any("dx_TE/dx_w" in msg for msg in base.warnings)
    (note,) = [msg for msg in res.trust_notes if "dx_TE/dx_w" in msg]
    assert res.notes.count(note) == 1
    assert res.to_dict()["trust"]["warnings"].count(note) == 1


@pytest.mark.parametrize("ratios, warn", [([0.8, 1.25], False), ([0.79, 1.0], True), ([1.0, 1.26], True)])
def test_ratio_warning_has_closed_limits(ratios, warn):
    args = dict(n_chord=8, dx_te_ratio=np.array(ratios), k_values=np.zeros(1), wake_chords=5.0)
    trust, notes = _build_unsteady_trust(vt.TrustScore(), **args)
    assert bool(notes) == warn
    assert trust.warnings == notes
    assert _build_unsteady_trust(None, **args) == (None, notes)


@pytest.mark.gpu
def test_gpu_progress_with_march_retry(monkeypatch):
    """Keep the batched harmonic solve and do not count a repeated step twice."""
    from ventorum import gpu

    if not gpu.available() or not gpu.has_kernels("ring"):
        pytest.skip("The GPU ring kernels are unavailable.")
    import torch

    previous = gpu.get_device()
    events = []

    def report(done, total):
        events.append((done, total))

    advance = _TimeDomainStepper.advance_prescribed
    failed = False

    def retry(self, step):
        nonlocal failed
        if step == 2 and not failed:
            failed = True
            raise torch.OutOfMemoryError("Injected CUDA out of memory during march")
        return advance(self, step)

    try:
        gpu.set_device("gpu")
        assert vt.dynamic_derivatives(*_inputs(), k=[0.1, 0.2], progress=report).device == "gpu"
        assert events == [(1, 2), (2, 2)]
        events.clear()
        monkeypatch.setattr(_TimeDomainStepper, "advance_prescribed", retry)
        assert vt.time_response(*_inputs(), n_steps=3, progress=report).device == "gpu"
        assert failed
        assert events == [(1, 3), (2, 3), (3, 3)]
    finally:
        gpu.release()
        gpu.set_device(previous)
