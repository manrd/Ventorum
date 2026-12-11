# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Regression checks for time-march input bounds and memory accounting."""

from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum.core.errors import GroundStrikeError, InputError
from ventorum.unsteady import timedomain
from ventorum.unsteady.timedomain import _TimeDomainStepper, _prepared_core_bytes, _sample_motion

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def _wing():
    return vt.LiftingSurface(
        semi_span=3.0,
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
    )


def test_callable_rate_stays_inside_sample_interval():
    time = np.linspace(0.0, 0.04, 5)
    values = 0.5 * time

    def bounded(t):
        if not time[0] <= t <= time[-1]:
            raise ValueError("outside the input interval")
        return np.interp(t, time, values)

    sampled, rates = _sample_motion(bounded, time, 0.01, "z")
    np.testing.assert_array_equal(sampled, values)
    np.testing.assert_allclose(rates, 0.5, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("bad_time", [0.0, 1e-9, 0.02, 0.04 - 1e-9])
def test_callable_errors_are_input_errors(bad_time):
    def broken(t):
        if abs(t - bad_time) < 1e-12:
            raise RuntimeError("invalid input sample")
        return t

    with pytest.raises(InputError, match="pitch") as caught:
        _sample_motion(broken, np.linspace(0.0, 0.04, 5), 0.01, "pitch")
    assert isinstance(caught.value.__cause__, RuntimeError)


@pytest.mark.parametrize("dt", [1e-12, 1e-320])
def test_initial_wake_memory_is_refused_before_allocation(monkeypatch, dt):
    def forbidden(_self):
        raise AssertionError("wake buffer allocation must not start")

    monkeypatch.setattr(_TimeDomainStepper, "_init_cpu_matrices", forbidden)
    with pytest.raises(InputError, match=r"dt.*rows"):
        vt.time_response(
            _wing(), vt.FlightCondition(V_inf=25.0),
            vt.SolverSettings(n_panels=4, n_chord=4),
            n_steps=1, dt=dt, initial_wake="steady",
        )


def test_wake_memory_limit_counts_optional_gust_nodes(monkeypatch):
    monkeypatch.setattr(timedomain, "_MAX_WAKE_BYTES", 4000)
    timedomain._check_wake_memory(10, 2, 0.01, False)
    with pytest.raises(InputError, match="wake rows"):
        timedomain._check_wake_memory(10, 2, 0.01, True)


@pytest.mark.parametrize("packed", [False, True])
def test_prepared_core_bytes_counts_packed_squares(packed):
    rc = np.ones((3, 7))
    squares = np.square(rc)
    block = SimpleNamespace(rc=rc, packed=(squares, True) if packed else None)
    assert _prepared_core_bytes(block) == rc.nbytes + (squares.nbytes if packed else 0)


@pytest.mark.parametrize("batch", [False, True])
def test_mean_ground_strike_has_one_public_error_type(batch):
    args = (_wing(), vt.FlightCondition(V_inf=25.0, alpha=np.radians(10.0), h=0.05),
            vt.SolverSettings(n_panels=4, n_chord=4, chord_spacing="uniform"))
    with pytest.raises(GroundStrikeError):
        if batch:
            vt.time_response_batch(*args, cases=[{}], n_steps=1, n_jobs=1)
        else:
            vt.time_response(*args, n_steps=1)


@pytest.mark.parametrize("caller", ["time_response", "free_flight", "dynamic_derivatives", "indicial_response"])
def test_stated_mach_note_describes_incompressible_loads(caller):
    condition = vt.FlightCondition(V_inf=25.0, mach=0.25)
    kwargs = {
        "time_response": {"n_steps": 1},
        "free_flight": {"n_steps": 1, "mass": 80.0, "inertia": np.eye(3), "dofs": ()},
        "dynamic_derivatives": {"k": [0.0], "wake_chords": 1.0},
        "indicial_response": {"kind": "alpha", "s_end": 0.5},
    }[caller]
    result = getattr(vt, caller)(_wing(), condition, vt.SolverSettings(n_panels=4, n_chord=2), **kwargs)
    notes = result.trust.warnings
    assert any("does not agree with V_inf/a" in note for note in notes)
    assert any("no compressibility correction" in note for note in notes)
    assert not any("correction uses the stated Mach" in note for note in notes)
