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


def test_narrow_contact_between_grid_angles_is_found():
    # The tip dips below the ground only between about 21.75 and 21.85 deg; both
    # whole degrees around it are clear, and so is the end of the range.
    ac, settings = _case()
    h = 10.770325513232
    r, theta = np.hypot(10.0, 4.0), np.arctan2(4.0, 10.0)
    expected = np.degrees(theta + np.arccos(h / r))  # first zero of h - 10 cos(phi) - 4 sin(phi) here
    expected = min(v for v in (expected, np.degrees(theta - np.arccos(h / r))) if v > 0.0)
    limit = find_bank_strike_limit(ac, settings, h, 0.0, 0.0, np.zeros(3), "ref", tol_deg=0.02)
    assert abs(limit - expected) <= 0.02


def test_camber_chain_nodes_count_in_the_bank_limit():
    from scipy.optimize import brentq

    from ventorum.aero.system import make_ground_plane
    from ventorum.airfoil import airfoil
    from ventorum.airfoil.geometry import AirfoilShape
    from ventorum.ground_effect.solver import place_ground

    coords = airfoil("4412").coords[::-1].copy()
    coords[:, 1] *= -1.0
    shape = AirfoilShape("inverted cambered section", coords)
    polar = vt.LinearAirfoil(a0=np.pi)
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(
        name="wing", semi_span=4.0,
        sections=[vt.WingSection(0.0, 1.0, shape=shape, airfoil=polar),
                  vt.WingSection(1.0, 1.0, shape=shape, airfoil=polar)])], ref_point=np.zeros(3))
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=2, chord_spacing="uniform")
    _, probe = place_ground(ac, st, 1.0, 0.0, 0.0, 0.0, np.zeros(3), "ref")
    points = np.vstack([probe.all_points(), probe.a_kink.reshape(-1, 3), probe.b_kink.reshape(-1, 3)])
    h = -np.min(points[:, 2]) + 0.005

    def clearance(phi):
        return min(float(np.min(make_ground_plane(probe, h, 0.0, 0.0, s * np.radians(phi), ref_point=np.zeros(3),
                                                  height_ref="ref").height(points))) for s in (1.0, -1.0))

    expected = brentq(clearance, 0.0, 5.0, xtol=1e-12)
    limit = find_bank_strike_limit(ac, st, h, 0.0, 0.0, np.zeros(3), "ref", tol_deg=0.02)
    assert abs(limit - expected) <= 0.02


def test_reference_point_below_the_ground_is_accepted():
    # A high wing 1 m above a reference point that lies 0.5 m below the ground.
    wing = vt.LiftingSurface(name="wing", semi_span=4.0, position=[0.0, 0.0, 1.0],
                             sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])
    ac = vt.Aircraft(surfaces=[wing], ref_point=[0.0, 0.0, 0.0])
    st = vt.SolverSettings(n_panels=8, n_chord=4)
    limit = find_bank_strike_limit(ac, st, 0.5, 0.0, 0.0, np.zeros(3), "min")
    # Before, a reference point below the ground raised ValueError.
    assert 0.0 < limit < 60.0


def test_contact_within_the_tolerance_of_the_range_end_is_found():
    phi_min_deg = 59.985
    z0 = 4.0 / np.tan(np.radians(phi_min_deg))
    r = float(np.hypot(z0, 4.0))
    h = r - 1e-8
    wing = vt.LiftingSurface(name="wing", semi_span=4.0, position=[0.0, 0.0, -z0],
                             sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])
    ac = vt.Aircraft(surfaces=[wing], ref_point=[0.0, 0.0, 0.0])
    st = vt.SolverSettings(n_panels=8, n_chord=4)
    limit = find_bank_strike_limit(ac, st, h, 0.0, 0.0, np.zeros(3), "ref", max_bank_deg=60.0, tol_deg=0.02)
    expected = float(np.degrees(np.radians(phi_min_deg) - np.arccos(h / r)))
    assert limit < 60.0  # a contact is found: the end of the range is not the answer
    assert abs(limit - expected) <= 0.02
