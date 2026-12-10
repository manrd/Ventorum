# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""A stated subcritical Mach number in the incompressible unsteady tools.

The unsteady tools accept a stated Mach number up to the incompressible
limit and march without a compressibility correction. Their steady metadata
solves (base state, free-flight trim, indicial steady limits) must use the
same incompressible model. The trust checks keep the stated Mach number.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum.core.trust import isa_speed_of_sound

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

_SETTINGS = vt.SolverSettings(n_panels=4, n_chord=4, chord_spacing="uniform")
_V = 0.25 * isa_speed_of_sound(1.225)


def _wing(control: bool = False) -> vt.LiftingSurface:
    controls = [vt.ControlSurface("flap", 0.0, 1.0, 0.75, 0.0)] if control else []
    return vt.LiftingSurface(semi_span=3.0, controls=controls,
                             sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])


def _pair(h: float | None) -> tuple[vt.FlightCondition, vt.FlightCondition]:
    base = vt.FlightCondition(V_inf=_V, alpha=math.radians(4.0), h=h)
    return base, replace(base, mach=0.25)


@pytest.mark.parametrize("h", [None, 0.5])
def test_dynamic_derivatives_base_is_incompressible(h):
    """The steady base of dynamic_derivatives does not use a Mach correction.

    Regression: the base solve passed the stated Mach number to the steady
    solver. In free air the base CL changed by 2 % without a change of the
    harmonic loads, and in ground effect the call raised ValidityError.
    """
    plain, stated = _pair(h)
    ref = vt.dynamic_derivatives(_wing(), plain, _SETTINGS, k=(0.0,), wake_chords=1.0)
    out = vt.dynamic_derivatives(_wing(), stated, _SETTINGS, k=(0.0,), wake_chords=1.0)
    assert out.base.totals.CL == ref.base.totals.CL
    assert out.base.totals.Cm == ref.base.totals.Cm
    assert out.CL0 == ref.CL0
    assert out.base.condition.mach == 0.25


@pytest.mark.parametrize("h", [None, 0.5])
def test_time_response_and_free_flight_steady_metadata_are_incompressible(h):
    """The steady base of time_response and the free-flight trim use no Mach correction."""
    plain, stated = _pair(h)
    r_ref = vt.time_response(_wing(), plain, _SETTINGS, n_steps=1)
    r_out = vt.time_response(_wing(), stated, _SETTINGS, n_steps=1)
    assert r_out.base.totals.CL == r_ref.base.totals.CL
    np.testing.assert_array_equal(r_out.CL, r_ref.CL)
    # A control command that differs from the built deflection makes the
    # free-flight trim solve the steady loads again.
    f_ref, f_out = (
        vt.free_flight(_wing(True), cond, _SETTINGS, mass=100.0, inertia=np.eye(3) * 20.0,
                       gravity=0.0, dofs=(), n_steps=1, controls={"flap": np.full(2, 0.05)})
        for cond in (plain, stated)
    )
    np.testing.assert_array_equal(f_out.steady_force_imbalance_body, f_ref.steady_force_imbalance_body)
    np.testing.assert_array_equal(f_out.steady_moment_imbalance_body, f_ref.steady_moment_imbalance_body)


@pytest.mark.parametrize("h", [None, 0.5])
@pytest.mark.parametrize("kind", ["alpha", "control"])
def test_indicial_response_steady_limit_is_incompressible(h, kind):
    """The steady base and the steady limits of indicial_response use no Mach correction."""
    plain, stated = _pair(h)
    kwargs = {"kind": kind, "s_end": 0.5}
    if kind == "control":
        kwargs["control"] = "flap"
    ref = vt.indicial_response(_wing(True), plain, _SETTINGS, **kwargs)
    out = vt.indicial_response(_wing(True), stated, _SETTINGS, **kwargs)
    assert out.steady == ref.steady
    np.testing.assert_array_equal(out.CL, ref.CL)


def test_trust_keeps_the_stated_mach_number():
    """The trust of the base state keeps the notes of the stated Mach number.

    A stated Mach number that does not agree with V_inf / a gives the
    mismatch note of the steady trust, also when the steady metadata solve
    is incompressible.
    """
    cond = vt.FlightCondition(V_inf=_V, alpha=math.radians(4.0), mach=0.15)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = vt.time_response(_wing(), cond, _SETTINGS, n_steps=1)
    assert any("does not agree with V_inf/a" in w for w in out.base.totals.trust.warnings)
    assert out.base.condition.mach == 0.15
