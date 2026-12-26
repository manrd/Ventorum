"""Check the optional section mesh refinement for missing section data."""

from types import SimpleNamespace

import numpy as np
import pytest

from test_alpha_correction import make_rectangular_wing
from ventorum.aero import polar_source_v2d as v2d
from ventorum.aero.drag_speed import drag_speed
from ventorum.airfoil import airfoil
from ventorum.core.datatypes import FlightCondition, SolverSettings, TabulatedAirfoil
from ventorum.viscous.alpha_correction import solve_viscous
from ventorum.viscous.polar_refinement import refine_polar_coverage


@pytest.fixture
def sweep(monkeypatch):
    """Record the section inputs and control which angles converge."""
    runs = []
    state = SimpleNamespace(runs=runs, shapes=[], missing=[-4., -2.], rejected=[], sign=1., shift=0., cd0=0.01)

    def solve(shape, alpha_deg, Re, **options):
        a = np.asarray(alpha_deg)
        n = len(shape.coords) - 1
        runs.append((n, a.copy(), Re, options))
        state.shapes.append(shape.coords.copy())
        cl = 0.1 * (a + state.sign)
        return SimpleNamespace(
            alpha=a, converged=~np.isin(a, state.missing), Cl=cl, Cl_circulation=cl * 1.01 + state.shift,
            Cd=state.cd0 + cl**2 / n, Cm=cl / n,
            reason=["near-wake sawtooth" if t in state.rejected else "" for t in a],
        )

    monkeypatch.setattr(v2d, "solve_viscous", solve)
    return state


def _polar(section="0012", n_panels=60):
    source = v2d.Ventorum2DPolarSource(cache=False, n_panels=n_panels, ncrit=7.)
    return source.polar(section, 4e5, [-4., -2., 0., 2., 4.], height=1.5, xtr=(0.6, 0.8))


@pytest.mark.parametrize("sign", [1., -1.])
def test_refine_whole_section_on_one_mesh(sweep, sign):
    sweep.sign = sign
    sweep.missing = [-4 * sign, -2 * sign]
    original = _polar()
    before = original.Cd_data.copy()
    sweep.missing = []
    fine = refine_polar_coverage(original, n_panels=100)
    assert [r[0] for r in sweep.runs] == [60, 100]
    np.testing.assert_array_equal(sweep.runs[0][1], sweep.runs[1][1])
    assert sweep.runs[0][2:] == sweep.runs[1][2:]
    assert min(fine.Cl_data) < 0 < max(fine.Cl_data)
    np.testing.assert_allclose(fine.Cd_data, 0.01 + fine.Cl_data**2 / 100)
    np.testing.assert_allclose(fine.Cm_data, fine.Cl_data / 100)
    np.testing.assert_allclose(fine.Cl_circulation_data, fine.Cl_data * 1.01)
    np.testing.assert_array_equal(original.Cd_data, before)
    assert fine.provider is not original.provider
    assert fine.can_extend() and fine.provider.describe()["options"]["n_panels"] == 100
    assert fine.provider.describe()["options"]["ncrit"] == 7.
    assert refine_polar_coverage(fine, n_panels=140) is fine
    assert len(sweep.runs) == 2


@pytest.mark.parametrize("missing,rejected", [
    ([-4., -2.], []), ([], [2.]), ([-4., -2., 0., 2., 4.], []),
])
def test_keep_input_without_a_gain_or_with_a_lost_knot(sweep, missing, rejected):
    original = _polar()
    sweep.missing, sweep.rejected = missing, rejected
    assert refine_polar_coverage(original, n_panels=100) is original
    assert len(sweep.runs) == 2


def test_failed_interval_stays_visible(sweep):
    original = _polar()
    sweep.missing = [-2.]
    fine = refine_polar_coverage(original, n_panels=100)
    assert fine is not original
    np.testing.assert_array_equal(fine.gap_mask, [True, False, False])


def test_reject_new_angles_with_worse_circulation_coverage(sweep):
    original = _polar()
    sweep.missing = []
    sweep.shift = 1.
    assert refine_polar_coverage(original, n_panels=100) is original


def test_circulation_alone_can_need_coverage(sweep):
    sweep.missing = [-4.]
    sweep.shift = 0.2
    original = _polar()
    sweep.missing = []
    assert refine_polar_coverage(original, n_panels=100) is not original


def test_gap_fill_alone_does_not_change_the_mesh(sweep):
    sweep.missing = [-4., -2., 2.]
    original = _polar()
    sweep.missing = [-4., -2.]
    assert refine_polar_coverage(original, n_panels=100) is original


def test_recover_an_interior_knot_when_lift_brackets_zero(sweep):
    sweep.missing = [0.]
    original = _polar()
    assert original.has_gaps
    sweep.missing = []
    fine = refine_polar_coverage(original, n_panels=100)
    assert fine is not original and not fine.has_gaps
    np.testing.assert_array_equal(fine.alpha, np.radians([-4., -2., 0., 2., 4.]))
    assert original.has_gaps and len(sweep.runs) == 2


def test_extra_end_knot_does_not_repair_an_interior_gap(sweep):
    sweep.missing = [0., 4.]
    original = _polar()
    sweep.missing = [0.]
    assert refine_polar_coverage(original, n_panels=100) is original


def test_gap_recovery_must_keep_both_lift_ranges(sweep):
    sweep.missing = [0.]
    original = _polar()
    sweep.missing = []
    sweep.shift = 1.
    assert refine_polar_coverage(original, n_panels=100) is original


def test_no_extension_on_the_side_that_needs_it(sweep):
    sweep.missing = [-4., -2., 4.]
    original = _polar()
    sweep.sign = 0.5
    sweep.missing = [-4., -2.]
    assert refine_polar_coverage(original, n_panels=100) is original


@pytest.mark.parametrize("cd0", [-1., np.nan])
def test_reject_invalid_section_drag(sweep, cd0):
    original = _polar()
    sweep.missing = []
    sweep.cd0 = cd0
    with pytest.raises(ValueError, match="Cd_data"):
        refine_polar_coverage(original, n_panels=100)


def test_refined_strip_drag_uses_the_solved_angles(sweep):
    original = _polar()
    sweep.missing = []
    fine = refine_polar_coverage(original, n_panels=100)
    wing = make_rectangular_wing(shape="0012")
    result = solve_viscous(wing, FlightCondition(V_inf=30., alpha=0.),
                           SolverSettings(n_panels=8, n_chord=4, spacing="uniform"), fine, model="vlm")
    assert result.converged and len(sweep.runs) == 2
    a = result.details["alpha_eff"]
    assert min(fine.alpha) < min(a) < min(original.alpha)
    assert not result.details["outside_table_strips"].any()
    np.testing.assert_allclose(result.spanwise[0].Cd_profile, fine.Cd(a), rtol=1e-12)
    # A strip has the dynamic pressure of the local speed |W| of its section.
    lat, direction = result.details["lattice"], np.asarray(result.details["wake_dir"], dtype=float)
    gamma = result.details["gamma"].reshape(lat.n_strips, lat.n_chord).sum(1)
    speed = drag_speed(lat, gamma[None], [result.condition], [None], direction[None], result.details["ref_point"],
                       (result.condition.V_inf * direction)[None])[0] / result.condition.V_inf
    assert result.totals.CDp == pytest.approx(np.mean(speed**2 * fine.Cd(a)), rel=1e-12, abs=1e-14)
    assert result.totals.CD_total == result.totals.CDi + result.totals.CDp


def test_require_live_source_and_finer_mesh(sweep):
    original = _polar()
    fixed = TabulatedAirfoil(alpha=original.alpha, Cl_data=original.Cl_data, Cd_data=original.Cd_data)
    with pytest.raises(ValueError, match="live"):
        refine_polar_coverage(fixed, n_panels=100)
    for n in (60, 50, 60.5, True):
        with pytest.raises(ValueError, match="n_panels"):
            refine_polar_coverage(original, n_panels=n)
    sweep.missing = [-4., -2., 0., 2.]
    with pytest.raises(ValueError, match="two"):
        refine_polar_coverage(_polar(), n_panels=100)
    assert len(sweep.runs) == 2


def test_designation_retry_uses_the_analytic_shape(sweep):
    original = _polar()
    sweep.missing = []
    refine_polar_coverage(original, n_panels=100)
    _polar(n_panels=100)
    np.testing.assert_array_equal(sweep.shapes[1], sweep.shapes[2])
    coarse = original.inputs["section"].to_unit_chord().repanel(n_panels=100)
    assert not np.allclose(sweep.shapes[1], coarse.coords, rtol=0., atol=1e-6)


def test_coordinate_retry_repanels_the_same_points(sweep):
    points = airfoil("0012", n_points=61).coords * 2.
    original = _polar(points)
    sweep.missing = []
    refine_polar_coverage(original, n_panels=100)
    _polar(points, n_panels=100)
    np.testing.assert_array_equal(sweep.shapes[1], sweep.shapes[2])
    assert len(sweep.shapes[1]) == 101
