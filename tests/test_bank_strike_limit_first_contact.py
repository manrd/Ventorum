# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The bank strike limit is the first contact, also when the clearance is not monotonic.

A wing 10 m below the pivot at a pivot height of 10.1 m touches the
ground at a small bank and rises above it again at a large bank. The
search checked the end of the range first and reported no contact up to
60 deg. The first contact is at atan2(4, 10) - acos(10.1 / hypot(4, 10)).
"""

from __future__ import annotations

import numpy as np

import ventorum as vt
from ventorum.ground_effect.solver import find_bank_strike_limit


def _case():
    wing = vt.LiftingSurface(
        name="wing", semi_span=4.0, position=np.array([0.0, 0.0, -10.0]),
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
    )
    return vt.Aircraft(surfaces=[wing], ref_point=np.zeros(3)), vt.SolverSettings(n_panels=8, n_chord=4)


def test_first_contact_below_a_later_clear_bank():
    ac, settings = _case()
    h = 10.1
    limit = find_bank_strike_limit(ac, settings, h, 0.0, 0.0, np.zeros(3), "ref", tol_deg=0.02)
    expected = np.degrees(np.arctan2(4.0, 10.0) - np.arccos(h / np.hypot(4.0, 10.0)))
    assert abs(limit - expected) <= 0.02


def test_monotonic_case_keeps_its_value():
    # A normal wing at the pivot height: the clearance falls with the bank.
    wing = vt.LiftingSurface(name="wing", semi_span=4.0,
                             sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.zeros(3))
    settings = vt.SolverSettings(n_panels=8, n_chord=4)
    limit = find_bank_strike_limit(ac, settings, 1.0, 0.0, 0.0, np.zeros(3), "ref", tol_deg=0.02)
    expected = np.degrees(np.arcsin(1.0 / 4.0))
    assert abs(limit - expected) <= 0.02
