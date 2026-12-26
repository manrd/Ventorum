"""The stall of a tabulated section polar is the first real lift peak from zero lift."""

from __future__ import annotations

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.polars import complete_post_stall
from ventorum.core import trust as tr
from ventorum.geometry.controls import deflected_airfoil
from ventorum.viscous.alpha_correction import _past_lift_peak, solve_viscous


def _table(angle_deg, cl) -> vt.TabulatedAirfoil:
    """Return a polar with the lift *cl* [-] at the angles *angle_deg* [deg]."""
    cl = np.asarray(cl, dtype=float)
    return vt.TabulatedAirfoil(alpha=np.radians(angle_deg), Cl_data=cl, Cd_data=0.012 + 0.02 * cl**2)


def _stalls(polar) -> tuple[float, float, float, float]:
    """Return the angle [deg] and the lift [-] of the positive and of the negative stall of *polar*."""
    limits = tr.polar_limits([polar])
    return tuple(float(np.degrees(limits[k][0])) if k.startswith("alpha") else float(limits[k][0])
                 for k in ("alpha_cl_max", "cl_max", "alpha_cl_min", "cl_min"))


def _wide() -> vt.TabulatedAirfoil:
    """A thin section at low Reynolds number: the attached lift stays below the lift of the deep stall.

    The attached lift has its peak of 0.98 at 11 deg and falls to 0.70 at
    16 deg. Past it, the lift of the deep stall rises to 1.10 at 45 deg.
    """
    angle = [-90, -70, -45, -30, -20, -15, -12, -10, -8, -4, 0, 4, 8, 10, 11, 12, 14, 16, 20, 25, 30, 35, 45, 55,
             70, 90]
    cl = [0.0, -0.7, -1.1, -0.95, -0.75, -0.70, -0.78, -0.90, -0.75, -0.35, 0.05, 0.48, 0.83, 0.95, 0.98, 0.96,
          0.80, 0.70, 0.72, 0.85, 0.95, 1.03, 1.10, 1.02, 0.72, 0.05]
    return _table(angle, cl)


def _attached(dip_angle=None, depth=0.0, width=0.0, end=16.0):
    """A polar with the stall at 12 deg and a dip of *depth* [-] and *width* [deg] at *dip_angle* [deg]."""
    angle = np.arange(-12.0, end + 0.25, 0.5)
    cl = np.where(angle <= 12.0, 0.1 * angle, 1.2 - 0.04 * (angle - 12.0))
    cl = np.where(angle <= -10.0, -1.0 - 0.02 * (angle + 10.0), cl)
    if dip_angle is not None:
        cl = cl - depth * np.clip(1.0 - np.abs(angle - dip_angle) / width, 0.0, 1.0)
    return angle, cl


def test_wide_table_stalls_at_the_first_peak():
    """The deep-stall lift near 45 deg is larger than the attached peak, but the section stalls before it."""
    assert _stalls(_wide()) == pytest.approx((11.0, 0.98, -10.0, -0.90))


def _solve(solver, alpha_deg):
    """Solve a rectangular wing of aspect ratio 8 with the wide table at *alpha_deg* [deg]."""
    polar = _wide()
    wing = vt.LiftingSurface(name="wing", semi_span=4.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.0, airfoil=polar), vt.WingSection(y_frac=1.0, chord=1.0, airfoil=polar)])
    if solver == "viscous":
        return solve_viscous(wing, vt.FlightCondition(V_inf=30.0, alpha=np.radians(alpha_deg)),
                             vt.SolverSettings(n_panels=10, n_chord=4), polar)
    return vt.analyze(wing, alpha_deg=alpha_deg, V_inf=30.0, solver=solver, n_panels=20)


@pytest.mark.parametrize("solver", ["nonlinear", "viscous"])
@pytest.mark.parametrize("alpha", [14.0, 18.0])
def test_strips_past_the_first_peak_are_not_rated_high_or_moderate(solver, alpha):
    """Strips past the stall of a wide table count as stalled.

    Before, the stall was at the largest lift of the table, at 45 deg. The
    coupled vortex lattice then rated this wing HIGH at 14 and 18 deg, and the
    stall rule of the lifting line gave no penalty.
    """
    result = _solve(solver, alpha)
    assert np.degrees(np.concatenate([sw.alpha_eff for sw in result.spanwise]).max()) > 13.0
    trust = result.totals.trust
    assert trust.factors["stall_proximity"] >= 0.5
    assert trust.rating in ("LOW", "UNRELIABLE")


@pytest.mark.parametrize("solver", ["vlm", "fourier"])
def test_the_linear_solvers_compare_with_the_lift_of_the_first_peak(solver):
    """The maximum lift of the stall rule is 0.98, not the 1.10 of the deep stall."""
    trust = _solve(solver, 13.0).totals.trust
    assert trust.factors["stall_proximity"] >= 0.5
    assert any("Cl_max=0.98" in message for message in trust.warnings)


def _step():
    """A lift step of 0.08 down at 7 deg, as between the tables of two Reynolds numbers."""
    angle, cl = _attached()
    return angle, cl - np.where(angle > 7.0, 0.08, 0.0)


def _small_fall():
    """A lift that falls by 0.3 % after 8 deg, stays low to 12 deg and then rises to its stall."""
    angle = np.arange(-4.0, 20.5, 0.5)
    cl = np.interp(angle, [-4.0, 8.0, 9.0, 12.0, 13.0, 16.0, 20.0], [-0.4, 0.900, 0.897, 0.897, 0.95, 1.2, 1.05])
    return angle, cl


@pytest.mark.parametrize(("table", "stall"), [
    (_attached(7.0, 0.12, 1.0), (12.0, 1.2)),     # a short dip, as of a laminar separation bubble
    (_attached(9.0, 0.30, 0.75), (12.0, 1.2)),    # a deep but narrow dip
    (_step(), (12.0, 1.12)),
    (_small_fall(), (16.0, 1.2)),
], ids=["short dip", "deep narrow dip", "step", "small fall"])
def test_a_short_or_shallow_dip_below_the_stall_is_not_a_stall(table, stall):
    """A dip that the lift passes within 2 deg, or a fall below 0.5 %, is not a stall."""
    angle, cl = table
    assert np.any(np.diff(cl[(angle > 0.0) & (angle < stall[0])]) < 0.0)    # the table has a dip below the stall
    assert _stalls(_table(angle, cl))[:2] == pytest.approx(stall)


def test_a_long_dip_after_a_small_fall_is_a_stall():
    """A thin section at low Reynolds number: the lift falls a little and stays low for several degrees."""
    angle = np.arange(-4.0, 22.5, 0.5)
    cl = np.interp(angle, [-4.0, 8.5, 10.5, 13.0, 17.0, 22.0], [-0.4, 0.76, 0.75, 0.765, 0.79, 0.80])
    assert _stalls(_table(angle, cl))[:2] == pytest.approx((8.5, 0.76))


def test_noise_of_a_table_does_not_make_an_early_stall():
    """Noise of 0.005 in the lift of a digitised table keeps the stall of the clean curve within 1 deg."""
    angle, cl = _attached()
    for seed in range(100):
        noisy = cl + np.random.default_rng(seed).normal(0.0, 0.005, cl.size)
        assert abs(_stalls(_table(angle, noisy))[0] - 12.0) <= 1.0


def test_a_dip_near_zero_lift_is_not_a_stall():
    """A lift reversal near zero lift at very low Reynolds number is far below the lift of the stall."""
    angle = [-8, -4, -2, 0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16]
    cl = [-0.70, -0.35, -0.10, 0.0, 0.08, 0.10, 0.06, 0.04, 0.12, 0.30, 0.60, 0.85, 1.0, 0.92, 0.80]
    assert _stalls(_table(angle, cl))[:2] == pytest.approx((12.0, 1.0))


def test_the_first_point_of_a_table_is_not_a_stall():
    """A table that starts above the zero-lift angle: the lift does not rise to its first point."""
    angle = [4, 6, 8, 10, 12, 16, 20, 45]
    cl = [0.55, 0.50, 0.60, 0.80, 0.90, 0.70, 0.75, 1.1]
    assert _stalls(_table(angle, cl))[:2] == pytest.approx((12.0, 0.90))


def test_the_negative_stall_is_the_first_peak_towards_negative_angles():
    """The two sides of a wide table have their own first peaks. Reverse flow does not count."""
    angle = np.arange(-180.0, 181.0, 5.0)
    cl = 1.15 * np.sin(2.0 * np.radians(angle))                  # deep stall and reverse flow
    attached = np.abs(angle) <= 25.0
    cl[attached] = np.interp(angle[attached], [-25, -20, -10, 0, 10, 15, 25], [-0.6, -0.5, -0.8, 0.0, 0.8, 0.95, 0.6])
    assert np.argmax(cl) < np.argmin(np.abs(angle))              # the largest lift is at a negative angle
    assert _stalls(_table(angle, cl)) == pytest.approx((15.0, 0.95, -10.0, -0.80))


@pytest.mark.parametrize("polar", [
    _table([-10, -4, 0, 4, 8, 12, 14, 18], [-0.6, -0.4, 0.1, 0.55, 1.0, 1.3, 1.2, 0.9]),    # ends after the stall
    _table([-10, -4, 0, 4, 8, 12], [-0.6, -0.4, 0.1, 0.55, 1.0, 1.3]),                      # ends at the stall
    _table([-10, -4, 0, 4, 8], [-0.9, -0.4, 0.1, 0.55, 1.0]),                               # no stall
    _table(np.arange(-20.0, 21.0, 2.0), np.clip(0.1 * np.arange(-20.0, 21.0, 2.0), -0.9, 0.9)),   # flat past it
], ids=["ends after", "ends at", "no stall", "flat"])
def test_tables_whose_largest_lift_is_the_first_peak_keep_their_limits(polar):
    """Without an earlier real peak the stall is at the largest and the smallest lift of the table."""
    alpha, cl = polar.tables()[:2]
    for side, names in ((1, ("alpha_cl_max", "cl_max")), (-1, ("alpha_cl_min", "cl_min"))):
        k = int(np.argmax(side * cl))
        limits = tr.polar_limits([polar])
        got = [limits[name][0] for name in names]
        np.testing.assert_array_equal(got, [alpha[k], cl[k]] if 0 < k < cl.size - 1 else [np.nan, np.nan])


def test_a_flap_keeps_the_stall_at_the_first_peak():
    """A flap moves the angles of a table and changes its lift. The stall stays at the attached peak."""
    shifted = deflected_airfoil(_wide(), np.radians(20.0), 0.75)
    assert type(shifted) is vt.TabulatedAirfoil
    limits = tr.polar_limits([_wide(), shifted])
    assert limits["alpha_cl_max"][1] - limits["alpha_cl_max"][0] == pytest.approx(
        shifted.tables()[0][0] - _wide().tables()[0][0])
    assert np.degrees(limits["alpha_cl_max"][1]) < 11.0


def test_completion_counts_the_first_peak_of_the_input_points():
    """A completed table takes its stall from the first real peak of its input points."""
    angle = [-12, -8, -4, 0, 4, 8, 10, 12, 14, 18]
    cl = [-0.9, -0.7, -0.3, 0.1, 0.5, 0.9, 1.05, 0.95, 0.9, 1.1]
    base = _table(angle, cl)
    completed = complete_post_stall(base, aspect_ratio=8.0, blend_deg=6.0)
    assert _stalls(completed)[:2] == pytest.approx((10.0, 1.05))
    assert _stalls(base)[:2] == pytest.approx((10.0, 1.05))


def test_a_restarted_state_still_counts_a_small_dip():
    """A restarted coupling state counts a strip past any dip, also one that is not a stall.

    The trust rating of a restarted state does not get better than before.
    """
    polar = _table(*_attached(7.0, 0.12, 1.0))
    assert _stalls(polar)[0] == pytest.approx(12.0)
    for angle, past in ((5.0, False), (9.0, True)):
        np.testing.assert_array_equal(
            _past_lift_peak([polar], np.radians([angle]), np.ones(1), np.zeros(1)), [past])
