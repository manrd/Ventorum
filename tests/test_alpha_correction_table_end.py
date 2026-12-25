"""Strip flags of the alpha-correction coupling at the end of a polar table.

A polar table can stop before the stall (for example a ground polar that
stops where the section touches the ground). The table gives its end values
outside its range, so the section slope there is zero. Such strips are
outside the table, not post-stall.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from test_alpha_correction import make_rectangular_wing, make_stalling_polar
from ventorum.core.datatypes import FlightCondition, SolverSettings, TabulatedAirfoil
from ventorum.viscous._strip_reads import _pack, read_strips
from ventorum.viscous.alpha_correction import _alpha_cl_max, _strip_stall_state, solve_viscous


def _linear_table(hi_deg: float) -> TabulatedAirfoil:
    """Return a 2 pi polar from -15 deg to *hi_deg* [deg] (no stall in the table)."""
    a = np.radians(np.arange(-15.0, hi_deg + 1e-9, 0.5))
    return TabulatedAirfoil(name=f"lin_to_{hi_deg:g}", alpha=a, Cl_data=2.0 * np.pi * a,
                            Cd_data=0.01 + 0.005 * a**2, Re=1e6)


def test_strips_past_the_end_of_a_cut_table_are_outside_the_table_not_post_stall():
    """Regression: strips past the end of a table that stops before stall were labelled post-stall.

    The strips had m <= 0 and the flag "post-stall, non-unique", and the branch
    search took the table end as the Cl maximum. Now they get the flag
    "outside polar table", no strip is post-stall, and the trust score keeps its
    out-of-table warning.
    """
    wing = make_rectangular_wing()
    cond = FlightCondition(V_inf=40.0, alpha=np.radians(10.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cut = solve_viscous(wing, cond, SolverSettings(), _linear_table(6.0))
    d = cut.details
    assert cut.converged
    outside = np.asarray(d["outside_table_strips"])
    assert outside.any()
    assert not d["post_stall"] and not np.any(d["post_stall_strips"])
    assert not d["non_unique"]
    assert set(d["strip_flags"]) == {"attached", "outside polar table"}
    assert [f == "outside polar table" for f in d["strip_flags"]] == list(outside)
    np.testing.assert_array_equal(outside, np.degrees(d["alpha_eff"]) > 6.0)
    assert any("outside their polar table" in w for w in cut.totals.trust.warnings)


def test_end_maximum_of_a_table_is_not_a_stall():
    """The branch starts use an interior Cl maximum only."""
    assert _alpha_cl_max(_linear_table(6.0)) is None
    stall = make_stalling_polar(alpha_stall_deg=10.0)
    alpha, cl, _, _ = stall.tables()
    assert _alpha_cl_max(stall) == pytest.approx(float(alpha[int(np.argmax(cl))]), abs=0.0)
    assert 0.0 < _alpha_cl_max(stall) < float(alpha[-1])


def test_strip_past_an_interior_stall_and_outside_the_table_stays_post_stall():
    """A strip past the Cl maximum of its table is post-stall, also outside the table."""
    stall = make_stalling_polar(alpha_stall_deg=10.0)
    lin = _linear_table(6.0)
    hi = float(np.max(stall.tables()[0]))
    alpha_v = np.array([hi + 0.1, np.radians(8.0), np.radians(3.0), np.radians(-20.0), np.radians(15.0)])
    polars = [stall, lin, lin, lin, stall]
    m = np.array([0.0, 0.0, 2.0 * np.pi, 0.0, -1.5])
    post, out = _strip_stall_state(polars, alpha_v, m)
    np.testing.assert_array_equal(post, [True, False, False, False, True])
    np.testing.assert_array_equal(out, [True, True, False, True, False])


def _one_sided_table(first_deg: float, sign: float = 1.0, stall_deg: float = 11.0) -> TabulatedAirfoil:
    """Return a table that starts above the zero-lift angle and loses 65 % of its lift past the stall.

    The lowest lift is at 18 deg. It is smaller than the lift at the first point. *sign* = -1 gives the mirror image.
    """
    deg = np.arange(first_deg, 22.5)
    cl = np.where(deg <= stall_deg, 5.9 * np.radians(deg), 5.9 * np.radians(0.35 * stall_deg) + 3.0e-4 * (deg - 18.0) ** 2)
    order = np.argsort(sign * deg)
    return TabulatedAirfoil(name="one side", alpha=np.radians(sign * deg)[order], Cl_data=(sign * cl)[order],
                            Cd_data=np.full(deg.size, 0.01), Cm_data=np.zeros(deg.size))


def _flags(polar: TabulatedAirfoil, alpha_deg: list[float]) -> tuple[list[bool], list[bool]]:
    """Return the two flags of the steady coupling and check that a time history gives the same ones."""
    alpha = np.radians(np.asarray(alpha_deg, dtype=float))
    polars = [polar] * len(alpha_deg)
    _, m, _, _, _, stalled, outside = read_strips(_pack(polars, [[p] for p in polars]), alpha)
    post, out = _strip_stall_state(polars, alpha, m)
    np.testing.assert_array_equal(stalled, post)
    np.testing.assert_array_equal(outside, out)
    return post.tolist(), out.tolist()


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_lowest_lift_past_a_stall_is_not_the_other_stall(sign):
    """A strip below a table that starts above its zero-lift angle is outside the table, not stalled.

    Regression: the lowest lift of the table past the positive stall counted as a negative stall, so each strip below
    the table had the post-stall flag. The mirror image has the same error at the largest lift.
    """
    table = _one_sided_table(5.0, sign)
    lift = np.abs(table.Cl_data)
    assert 0 < int(np.argmin(lift)) < lift.size - 1 and np.min(lift) < lift[0 if sign > 0.0 else -1]
    post, out = _flags(table, [sign * a for a in (-3.0, 2.0, 8.0, 14.0, 25.0)])
    # Below the table (two strips), attached, past the stall in the table, and past the stall and the table.
    assert post == [False, False, False, True, True]
    assert out == [True, True, False, False, True]


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_negative_stall_can_have_a_positive_lift(sign):
    """A section with a large flap has a positive lift at its negative stall. The stall is below the positive one."""
    deg = np.arange(-24.0, 20.5)
    cl = np.interp(deg, [-24.0, -16.0, 8.0, 14.0, 20.0], [0.30, 0.15, 2.4, 1.6, 1.8])
    order = np.argsort(sign * deg)
    table = TabulatedAirfoil(name="flap", alpha=np.radians(sign * deg)[order], Cl_data=(sign * cl)[order],
                             Cd_data=np.full(deg.size, 0.01), Cm_data=np.zeros(deg.size))
    post, out = _flags(table, [sign * a for a in (-30.0, -20.0, 0.0, 12.0, 26.0)])
    assert post == [True, True, False, True, True]
    assert out == [True, False, False, False, True]


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_strips_below_a_one_sided_table_start_no_branch_search(model, sign):
    """The lift of the wing is right within 2 %. The solution has no branch, and its rating does not fall.

    Regression: the false flag started a branch search. It found a second solution past the stall, and the rating fell
    from MODERATE (lattice) or LOW (line) to UNRELIABLE.
    """
    wing = make_rectangular_wing(aspect_ratio=5.0)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(10.0 * sign))
    settings = SolverSettings(n_panels=10, n_chord=4 if model == "vlm" else None, spacing="uniform")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, complete = (solve_viscous(wing, condition, settings, _one_sided_table(first, sign), model=model)
                            for first in (4.0, -10.0))
    details = result.details
    assert result.converged and details["outside_table_strips"].any()
    assert result.totals.CL == pytest.approx(complete.totals.CL, rel=0.02)
    assert not details["post_stall_strips"].any() and not details["non_unique"] and not details.get("branches")
    assert result.totals.trust.rating == ("MODERATE" if model == "vlm" else "LOW")
    assert "post_stall_branch" not in {name for name, value in result.totals.trust.factors.items() if value}
