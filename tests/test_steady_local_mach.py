# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Steady solves with body rates rate the local onset Mach number.

Regression: the steady trust used only ``V_inf`` for the compressibility
rule. A yaw rate raises the onset speed at one wing tip, so a case with a
free-stream Mach number below 0.3 can have a local Mach number above it.
Such a case got a HIGH rating and no warning.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.loads import max_onset_speed, strip_onset_speed
from ventorum.core.constants import MACH_LIMIT_INCOMPRESSIBLE
from ventorum.core.trust import _compressibility_outcome, _compressibility_penalty, isa_speed_of_sound
from ventorum.geometry.lattice import build_lattice

V_INF = 100.0  # m/s; Mach about 0.294 at sea level
REF = np.array([0.25, 0.0, 0.0])


def _aircraft(shape=None):
    sections = [vt.WingSection(y_frac=0.0, chord=1.0, shape=shape),
                vt.WingSection(y_frac=1.0, chord=1.0, shape=shape)]
    return vt.Aircraft(surfaces=[vt.LiftingSurface(semi_span=4.0, sections=sections)], ref_point=REF.copy())


def _trust(solver, r, **settings):
    condition = vt.FlightCondition(V_inf=V_INF, alpha=np.radians(4.0), r=r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shape = "0012" if solver == "panel3d" else None
        result = vt.analyze(_aircraft(shape), condition, vt.SolverSettings(solver_type=solver, **settings))
    return result.totals.trust


def _local_warnings(trust):
    return [w for w in trust.warnings if "local onset speed" in w]


def test_free_stream_below_the_limit():
    assert V_INF / isa_speed_of_sound(1.225) < MACH_LIMIT_INCOMPRESSIBLE


@pytest.mark.parametrize("solver, settings", [
    ("vlm", {"n_panels": 24, "n_chord": 4}),
    ("linear", {"n_panels": 24}),
    ("nonlinear", {"n_panels": 24}),
    ("panel3d", {"n_panels": 12, "n_chord": 8}),
])
def test_yaw_rate_above_the_local_limit_gets_the_mach_rule(solver, settings):
    plain = _trust(solver, 0.0, **settings)
    assert plain.factors["compressibility"] == 0.0 and not _local_warnings(plain)
    rated = _trust(solver, 2.0, **settings)
    assert rated.factors["compressibility"] > 0.0
    assert len(_local_warnings(rated)) == 1
    assert rated.score < plain.score


def test_small_rate_below_the_local_limit_changes_nothing():
    plain = _trust("vlm", 0.0, n_panels=24, n_chord=4)
    rated = _trust("vlm", 0.2, n_panels=24, n_chord=4)
    assert rated.factors["compressibility"] == 0.0 and not _local_warnings(rated)
    assert rated.rating == plain.rating


def test_penalty_uses_the_largest_onset_speed_on_the_surface():
    """The penalty is the steady penalty at the Mach number of the fastest surface point."""
    aircraft = _aircraft()
    condition = vt.FlightCondition(V_inf=V_INF, alpha=np.radians(4.0), r=2.0)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=24, n_chord=4)
    lattice = build_lattice(aircraft, settings, n_chord=4)
    speed = max_onset_speed(lattice, condition, REF)
    # The edge points include the quarter-chord points, so the speed is not smaller.
    assert speed >= float(np.max(strip_onset_speed(lattice, condition, REF)))
    mach_local = V_INF / isa_speed_of_sound(1.225) * speed / V_INF
    assert mach_local > MACH_LIMIT_INCOMPRESSIBLE
    penalty, _, _ = _compressibility_outcome(condition, speed)
    assert penalty == pytest.approx(_compressibility_penalty(mach_local), abs=1e-15)
    assert _trust("vlm", 2.0, n_panels=24, n_chord=4).factors["compressibility"] == pytest.approx(
        penalty, abs=1e-15)


def test_no_local_speed_keeps_the_free_stream_rule():
    condition = vt.FlightCondition(V_inf=V_INF, alpha=0.0)
    assert _compressibility_outcome(condition) == _compressibility_outcome(condition, None)
    assert _compressibility_outcome(condition, V_INF) == _compressibility_outcome(condition)


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_pitch_rate_uses_the_edges_not_only_the_quarter_chord(solver):
    """A pitch rate about the quarter-chord line raises the speed at the edges only.

    Regression: the local speed was sampled at the strip quarter chords, where
    such a pitch rate adds nothing, so the case got no Mach rule although the
    trailing edge was above the limit.
    """
    aircraft = vt.Aircraft(surfaces=[vt.LiftingSurface(semi_span=4.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)])],
        ref_point=REF.copy())
    a_sound = isa_speed_of_sound(1.225)
    v_inf = 102.0  # m/s; free-stream Mach 0.2997
    assert v_inf / a_sound < MACH_LIMIT_INCOMPRESSIBLE
    # q [rad/s] moves the trailing edge (0.75 m behind the reference) at 7.5 m/s
    condition = vt.FlightCondition(V_inf=v_inf, alpha=0.0, q=10.0)
    settings = vt.SolverSettings(solver_type=solver, n_panels=16, n_chord=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trust = vt.analyze(aircraft, condition, settings).totals.trust
    assert trust.factors["compressibility"] > 0.0
    assert len(_local_warnings(trust)) == 1
    lattice = build_lattice(aircraft, vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=4), n_chord=4)
    assert float(np.max(strip_onset_speed(lattice, condition, REF))) / a_sound < MACH_LIMIT_INCOMPRESSIBLE
    assert max_onset_speed(lattice, condition, REF) / a_sound > MACH_LIMIT_INCOMPRESSIBLE
