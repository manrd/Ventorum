# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the layer-1 numerical error bars (GCI from three mesh levels)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import ventorum as vt
from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    LiftingSurface,
    SolverSettings,
    TabulatedAirfoil,
    WingSection,
)
from ventorum.core.error_bars import (
    DIVERGENT_NOTE,
    DRAG_BASIS_NOTE,
    LAYER_NOTE,
    NON_FINITE_NOTE,
    NOT_CONVERGED_ORDER_NOTE,
    ErrorBar,
    ErrorBarResult,
    LayerContribution,
    coefficient_error_bar,
    mesh_levels,
    monotonic_ratio_limit,
    numerical_error_bars,
    observed_order,
    refinement_ratios,
)


def _power_values(a, c, p, levels):
    # f(h) = a + c * h**p with h = 1 / N.
    return [a + c * (1.0 / n) ** p for n in levels]


def test_observed_order_recovers_p_with_unequal_ratios():
    # f(h) = 1.7 + 0.3 * h**p on N = (40, 28, 20), unequal ratios.
    levels = [40, 28, 20]
    r21, r32 = refinement_ratios(levels)
    assert r21 != pytest.approx(r32)
    for p in (1.0, 2.0, 2.7):
        f1, f2, f3 = _power_values(1.7, 0.3, p, levels)
        order = observed_order(f1, f2, f3, r21, r32)
        assert order is not None
        assert order == pytest.approx(p, abs=1e-8)
        bar = coefficient_error_bar("CL", [f1, f2, f3], levels)
        layer = bar.layers["numerical"]
        assert layer.state == "monotonic"
        assert layer.safety_factor == pytest.approx(3.0 if p > 2.0 else 1.25)
        assert layer.f_extrapolated == pytest.approx(1.7, abs=1e-10)


@pytest.mark.parametrize("levels", [[48, 24, 12], [48, 32, 24]], ids=["constant_ratio", "ratios_1.5_1.33"])
@pytest.mark.parametrize("p", [1.0, 2.0])
def test_order_and_state_with_constant_and_unequal_ratios(levels, p):
    # f(h) = 0.43 - 0.2 * h**p, h = 1 / N: a known first- or second-order error.
    # Regression: with the levels 48, 32, 24 a first-order sequence has
    # R = eps21 / eps32 = 1 exactly, and the old rule R >= 1 marked it
    # divergent. The order comes from the Celik et al. (2008) equation
    # with the actual ratios.
    f1, f2, f3 = _power_values(0.43, -0.2, p, levels)
    r21, r32 = refinement_ratios(levels)
    assert observed_order(f1, f2, f3, r21, r32) == pytest.approx(p, abs=1e-8)
    layer = coefficient_error_bar("CL", [f1, f2, f3], levels).layers["numerical"]
    assert layer.state == "monotonic"
    assert layer.observed_order == pytest.approx(p, abs=1e-8)
    assert layer.f_extrapolated == pytest.approx(0.43, abs=1e-10)
    assert layer.safety_factor == pytest.approx(1.25)
    assert layer.half_width == pytest.approx(1.25 * abs(f2 - f1) / (r21**p - 1.0), rel=1e-9)


def test_order_below_one_with_unequal_ratios_is_monotonic():
    # Levels 48, 32, 24 and an order of 0.884: R = eps21 / eps32 > 1, but
    # below the limit ln(r21) / ln(r32), so the order is positive.
    levels = [48, 32, 24]
    r21, r32 = refinement_ratios(levels)
    f1, f2, f3 = _power_values(0.43, -0.2, 0.884, levels)
    big_r = (f2 - f1) / (f3 - f2)
    assert 1.0 < big_r < monotonic_ratio_limit(r21, r32)
    layer = coefficient_error_bar("CL", [f1, f2, f3], levels).layers["numerical"]
    assert layer.state == "monotonic"
    assert layer.observed_order == pytest.approx(0.884, abs=1e-8)
    assert layer.safety_factor == pytest.approx(1.25)


@pytest.mark.parametrize("levels", [[48, 24, 12], [48, 32, 24], [36, 24, 12]])
def test_growing_change_stays_divergent_with_actual_ratios(levels):
    # f(h) = 1 + 0.3 * h**(-0.2): the change grows with refinement. With
    # the levels 36, 24, 12 (r21 = 1.5, r32 = 2) the old iteration found a
    # false order of 0.43 (a root where the absolute value changes sign).
    f1, f2, f3 = _power_values(1.0, 0.3, -0.2, levels)
    r21, r32 = refinement_ratios(levels)
    assert observed_order(f1, f2, f3, r21, r32) is None
    bar = coefficient_error_bar("CL", [f1, f2, f3], levels)
    assert bar.layers["numerical"].state == "divergent"
    assert bar.interval_low is None
    assert DIVERGENT_NOTE in bar.notes


def test_order_found_when_the_fixed_point_map_is_not_a_contraction():
    # Levels 30, 24, 12 (r21 = 1.25, r32 = 2): the fixed-point iteration of
    # Celik et al. (2008) does not converge, so the bisection of the same
    # equation gives the order. The old code gave "not_converged_order".
    levels = [30, 24, 12]
    r21, r32 = refinement_ratios(levels)
    for p in (0.5, 1.0, 2.0, 3.0):
        f1, f2, f3 = _power_values(1.7, 0.3, p, levels)
        assert observed_order(f1, f2, f3, r21, r32) == pytest.approx(p, abs=1e-8)
        assert coefficient_error_bar("CL", [f1, f2, f3], levels).layers["numerical"].state == "monotonic"


def test_oscillatory_state_with_unequal_ratios():
    bar = coefficient_error_bar("CL", [0.4298, 0.4273, 0.4291], [48, 32, 24])
    assert bar.layers["numerical"].state == "oscillatory"


def test_gci_formula():
    # Hand-computed case: f1 = 1.0, f2 = 1.02, f3 = 1.06, N = (40, 28, 20).
    # eps21 = 0.02, eps32 = 0.04, R = 0.5 (monotonic).
    # r21 = 40/28, r32 = 28/20 = 1.4, s = +1.
    # Hand steps: ln|eps32/eps21| = ln 2 = 0.69314718; ln(r21) = 0.35667494.
    # p0 = 0.69314718 / 0.35667494 = 1.94335821 (q = 0).
    # q(p0) = ln((2 - 1) / (1.4^1.94335821 - 1)) = ln(1 / 0.922892) = 0.08012684
    #   (r21^p0 = 2 by construction of p0).
    # p1 = (0.69314718 + 0.08012684) / 0.35667494 = 2.16800770.
    # The fixed point is p = 2.17614283 (change below 1e-10 after 8 steps).
    # This order exceeds the formal order. Use both differences.
    f1, f2, f3 = 1.0, 1.02, 1.06
    levels = [40, 28, 20]
    r21, r32 = refinement_ratios(levels)
    assert r21 == pytest.approx(40.0 / 28.0)
    assert r32 == pytest.approx(28.0 / 20.0)
    order = observed_order(f1, f2, f3, r21, r32)
    assert order is not None
    assert order == pytest.approx(2.17614283, abs=1e-8)
    expected_u = 3.0 * max(abs(f2 - f1), abs(f3 - f2))
    bar = coefficient_error_bar("CL", [f1, f2, f3], levels)
    layer = bar.layers["numerical"]
    assert layer.state == "monotonic"
    assert layer.half_width == pytest.approx(expected_u)
    assert layer.half_width == pytest.approx(0.12, abs=5e-6)
    assert "largest adjacent difference" in layer.method
    assert any("formal order" in note for note in bar.notes)
    assert bar.interval_low == pytest.approx(f1 - expected_u)
    assert bar.interval_high == pytest.approx(f1 + expected_u)


def test_oscillatory_state():
    bar = coefficient_error_bar("CL", [1.0, 1.1, 0.95], [40, 28, 20])
    layer = bar.layers["numerical"]
    assert layer.state == "oscillatory"
    assert layer.half_width is None
    assert layer.observed_order is None
    assert layer.f_extrapolated is None
    assert bar.interval_low is None
    assert bar.interval_high is None
    assert any("oscillat" in note for note in bar.notes)


def test_divergent_state():
    # The change grows towards the fine mesh: |eps21| > |eps32|.
    bar = coefficient_error_bar("CL", [1.0, 0.9, 0.85], [40, 28, 20])
    layer = bar.layers["numerical"]
    assert layer.state == "divergent"
    assert layer.half_width is None
    assert bar.interval_low is None
    assert bar.interval_high is None
    assert bar.status == "numerical_only"
    assert any("no positive order" in n and "three levels" in n for n in bar.notes)


def test_method_describes_the_state():
    samples = {
        "monotonic": ([1.0, 1.02, 1.05], "GCI"),
        "oscillatory": ([1.0, 1.1, 0.95], "no interval"),
        "roundoff": ([0.0, 1e-17, 0.0], "round-off"),
        "divergent": ([1.0, 0.9, 0.85], "no interval"),
        "not_converged_order": ([1.0, 1.0, 1.05], "difference"),
    }
    for state, (values, text) in samples.items():
        layer = coefficient_error_bar("CL", values, [40, 28, 20]).layers["numerical"]
        assert layer.state == state
        assert text in layer.method


def test_nonfinite_input_shares_are_json_null():
    bar = ErrorBar(input_shares={"alpha": math.nan, "beta": math.inf, "h": 0.75})
    data = json.loads(json.dumps(bar.to_dict(), allow_nan=False))
    assert data["input_shares"] == {"alpha": None, "beta": None, "h": 0.75}


@pytest.mark.parametrize("centre", [0.4, 0.0])
def test_summary_resolves_a_narrow_interval(centre):
    bar = coefficient_error_bar("CL", [centre, centre + 1e-9, centre + 4e-9], [40, 28, 20])
    row = ErrorBarResult(bars={"CL": bar}).summary().splitlines()[-1].split("|")
    value, low, high = map(float, row[2:5])
    assert low < value < high


def test_panel_bar_documentation():
    assert all(state in LayerContribution.__doc__ for state in ('"estimate"', '"no_estimate"'))
    assert "coarse" in ErrorBarResult.__doc__ and "panel" in ErrorBarResult.__doc__
    assert "coarse" in ErrorBar.__doc__
    assert all(name in numerical_error_bars.__doc__ for name in ('"auto"', '"panel3d"', "spanwise"))


@pytest.mark.parametrize("nv,nl", [(2, 3), (4, 3), (3, 2), (3, 4)])
def test_bar_requires_three_values_and_counts(nv, nl):
    with pytest.raises(ValueError, match="three"):
        coefficient_error_bar("CL", [1.0] * nv, [40, 28, 20, 14][:nl])


def test_roundoff_state():
    bar = coefficient_error_bar("CY", [0.0, 1e-17, -1e-17], [40, 28, 20])
    layer = bar.layers["numerical"]
    assert layer.state == "roundoff"
    assert layer.half_width == pytest.approx(3.0 * 2e-17)


def test_low_order_flag_and_raw_spread_keep_the_interval():
    """An order below 0.5 uses the same half-width and reports the full range."""
    values = [0.5, 0.375, 0.234375]
    bar = coefficient_error_bar("CL", values, [48, 24, 12])
    layer = bar.layers["numerical"]
    assert layer.state == "monotonic"
    assert layer.observed_order == pytest.approx(math.log2(1.125), abs=1e-12)
    assert layer.safety_factor == 3.0
    half = 3.0 * abs(values[1] - values[0]) / (2.0**0.5 - 1.0)
    assert bar.half_width == half
    assert (bar.interval_low, bar.interval_high) == (values[0] - half, values[0] + half)
    assert layer.order_clamped_low is True
    assert any("spread" in note and "0.265625" in note and "0.5" in note and "factor 3" in note
               for note in bar.notes)
    data = ErrorBarResult(bars={"CL": bar}).to_dict()["bars"]["CL"]
    assert data["layers"]["numerical"]["order_clamped_low"] is True
    assert data["notes"] == bar.notes


@pytest.mark.parametrize("values", [[0.0, 1.0, 3.0], [0.0, 1.0, 65.0], [0.0, 0.0, 0.0]])
def test_no_low_order_flag_at_limit_above_limit_or_without_order(values):
    """With ratios of four, the first sequence has order 0.5 exactly."""
    bar = coefficient_error_bar("CL", values, [64, 16, 4])
    assert bar.layers["numerical"].order_clamped_low is False
    assert not any("spread" in note for note in bar.notes)


def test_order_outside_limits_uses_safety_factor_3():
    # f(h) = 1.7 + 0.3 * h**6 gives an observed order near 6.
    levels = [40, 28, 20]
    r21, r32 = refinement_ratios(levels)
    f1, f2, f3 = _power_values(1.7, 0.3, 6.0, levels)
    order = observed_order(f1, f2, f3, r21, r32)
    assert order is not None
    assert order == pytest.approx(6.0, abs=1e-6)
    bar = coefficient_error_bar("CL", [f1, f2, f3], levels)
    layer = bar.layers["numerical"]
    assert layer.state == "monotonic"
    assert layer.safety_factor == pytest.approx(3.0)
    assert layer.observed_order == pytest.approx(6.0, abs=1e-6)
    expected_u = 3.0 * max(abs(f2 - f1), abs(f3 - f2))
    assert layer.half_width == pytest.approx(expected_u)
    assert "largest" in layer.method


def test_default_spacing_high_order_covers_refined_lift_and_pitch():
    """A small fine step can hide the error on a rectangular wing."""
    wing = _rectangular_wing_ar8()
    condition = FlightCondition(alpha=np.radians(5.0))
    result = numerical_error_bars(wing, condition, SolverSettings(n_panels=20))
    ref = vt.analyze(wing, condition, SolverSettings(n_panels=80)).totals
    for name in ("CL", "Cm"):
        bar = result.bars[name]
        layer = bar.layers["numerical"]
        assert layer.observed_order > 2.0
        assert bar.value == getattr(result.results[0].totals, name)
        assert bar.interval_low <= getattr(ref, name) <= bar.interval_high
        assert any("formal order" in note for note in bar.notes)


def test_status_values_are_checked():
    with pytest.raises(ValueError):
        ErrorBar(name="CL", value=1.0, status="calibrated")


def test_to_dict_is_json():
    bar = coefficient_error_bar("CL", [1.0, 1.02, 1.06], [40, 28, 20])
    d = bar.to_dict()
    text = json.dumps(d)
    assert json.loads(text)["layers"]["numerical"]["state"] == "monotonic"
    assert math.isfinite(json.loads(text)["value"])


def _rectangular_wing_ar8():
    # Rectangular wing of aspect ratio 8: span 10 m, chord 1.25 m.
    return LiftingSurface(
        name="rect",
        semi_span=5.0,
        sections=[
            WingSection(y_frac=0.0, chord=1.25),
            WingSection(y_frac=1.0, chord=1.25),
        ],
    )


@pytest.mark.parametrize("count", [40.7, "40", None, True])
def test_validate_panel_count_before_conversion(count):
    settings = SolverSettings(n_panels=count, n_chord=2)
    with pytest.raises(vt.InputError, match="n_panels"):
        numerical_error_bars(_rectangular_wing_ar8(), settings=settings)


@pytest.mark.parametrize("bad", [{"geometry": None}, {"settings": {}}, {"condition": "bad"},
                                 {"use_symmetry": "no"}])
def test_validate_bar_arguments(bad):
    with pytest.raises(vt.InputError):
        numerical_error_bars(**{"geometry": _rectangular_wing_ar8(), **bad})


@pytest.mark.parametrize("override", [None, 16])
def test_ground_bar_checks_size_before_automatic_chord_count(monkeypatch, override):
    """The size check warns before the ground probe resolves the automatic chord count.

    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): the case is not refused. The probe stops the solve, so the test
    proves the order of the warning and the probe without a large mesh.

    The early check counts the smallest work space of the geometry: the
    smallest solver count (2 dense matrices) on the unknown count folded by
    the symmetry plane (owner rule: no false memory warning). The wing of
    16 symmetric strips with 4 chordwise panels has 128 panels, folded to 64
    unknowns, so its smallest work space is 65536 bytes. The patched limit of
    50000 bytes is below it.
    """
    from ventorum.solvers import lattice_base
    from ventorum.utils import validation

    class _Probe(Exception):
        """The ground probe ran."""

    def probe(*args, **kwargs):
        raise _Probe

    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: 50_000)
    # The count resolver now checks all surfaces before it probes the gap.
    monkeypatch.setattr(lattice_base, "ground_probe_lattice", probe)
    wing = _rectangular_wing_ar8()
    wing.n_panels = override
    with pytest.warns(RuntimeWarning, match="dense"):
        with pytest.raises(_Probe):
            numerical_error_bars(wing, FlightCondition(h=1.0), SolverSettings(n_panels=16 if override is None else 4))


@pytest.mark.parametrize("mixed", [False, True])
def test_bar_uses_dispatch_precision_on_every_level(monkeypatch, mixed):
    solve = vt.analyze

    def solve_with_roundoff(*args, **kwargs):
        result = solve(*args, **kwargs)
        n = kwargs["settings"].n_panels
        result.details["dispatch"]["precision"] = "float32" if n == 11 or not mixed else "float64"
        result.totals.CY = {16: 2e-8, 11: -1e-8, 8: 1e-8}[n]
        result.totals.Cn = {16: 0.0, 11: 1e-8, 8: 3e-6}[n]
        return result

    monkeypatch.setattr(vt, "analyze", solve_with_roundoff)
    res = numerical_error_bars(_rectangular_wing_ar8(), settings=SolverSettings(n_panels=16, n_chord=2))
    assert res.bars["CY"].state == "roundoff"
    for name in ("CY", "Cn"):
        bar = res.bars[name]
        assert bar.half_width >= 1e-6
        assert bar.interval_high == bar.value + bar.half_width
        assert bar.interval_low == bar.value - bar.half_width
        assert any("float32" in note and ("float64" in note) == mixed for note in bar.notes)
    assert any("float32" in note for note in res.notes)


def test_default_spacing_covers_refined_monotonic_values():
    wing = _rectangular_wing_ar8()
    wing.n_panels = 57
    cond = FlightCondition(alpha=np.radians(5.0))
    result = numerical_error_bars(wing, cond, SolverSettings(n_panels=80))
    assert result.levels == [57, 41, 28]
    wing.n_panels = 160
    ref = vt.analyze(wing, cond).totals
    for name, target in (("CL", ref.CL), ("CD", ref.CDi), ("Cm", ref.Cm)):
        bar = result.bars[name]
        assert bar.state == "monotonic"
        assert bar.interval_low <= target <= bar.interval_high


def test_rectangular_wing_bars_contain_the_fine_reference():
    wing = _rectangular_wing_ar8()
    condition = FlightCondition(alpha=np.radians(5.0))
    settings = SolverSettings(solver_type="vlm", n_panels=40, spacing="uniform")
    result = numerical_error_bars(wing, condition=condition, settings=settings)
    assert result.levels == [40, 28, 20]
    assert LAYER_NOTE in result.notes
    assert result.bars["CL"].state == "monotonic"
    assert result.bars["CD"].state == "monotonic"
    for name in ("CY", "Cl", "Cn"):
        assert result.bars[name].state == "roundoff"
    for bar in result.bars.values():
        assert bar.status == "numerical_only"
        assert bar.coverage is None
    ref = vt.analyze(
        wing,
        condition=condition,
        settings=SolverSettings(solver_type="vlm", n_panels=320, spacing="uniform"),
    )
    for name, ref_value in (("CL", ref.totals.CL), ("CD", ref.totals.CDi)):
        bar = result.bars[name]
        assert bar.interval_low is not None and bar.interval_high is not None
        assert bar.interval_low <= ref_value <= bar.interval_high


def test_axes_change_only_moments():
    wing = _rectangular_wing_ar8()
    condition = FlightCondition(alpha=np.radians(5.0), beta=np.radians(3.0))
    settings = SolverSettings(solver_type="vlm", n_panels=24)
    body = numerical_error_bars(wing, condition=condition, settings=settings, axes="body")
    stab = numerical_error_bars(wing, condition=condition, settings=settings, axes="stability")
    assert stab.axes == "stability"
    for name in ("CL", "CD", "CY", "Cm"):
        first, second = body.bars[name], stab.bars[name]
        assert (first.value, first.interval_low, first.interval_high) == (
            second.value,
            second.interval_low,
            second.interval_high,
        )
        assert first.state == second.state
    assert body.bars["Cl"].value != stab.bars["Cl"].value
    assert body.bars["Cn"].value != stab.bars["Cn"].value
    fine_moments = stab.results[0].moments("stability")
    assert stab.bars["Cl"].value == pytest.approx(fine_moments["Cl"])
    assert stab.bars["Cm"].value == pytest.approx(fine_moments["Cm"])
    assert stab.bars["Cn"].value == pytest.approx(fine_moments["Cn"])


def _tabulated_wing():
    # Rectangular wing AR 8 with a tabulated airfoil that has profile drag.
    deg = np.array([-5.0, 0.0, 5.0, 10.0])
    tabulated = TabulatedAirfoil(
        name="tab",
        alpha=np.radians(deg),
        Cl_data=np.array([-0.5, 0.0, 0.5, 1.0]),
        Cd_data=np.array([0.010, 0.008, 0.010, 0.015]),
    )
    return LiftingSurface(
        name="tab",
        semi_span=5.0,
        sections=[
            WingSection(y_frac=0.0, chord=1.25, airfoil=tabulated),
            WingSection(y_frac=1.0, chord=1.25, airfoil=tabulated),
        ],
    )


def test_profile_drag_basis():
    wing_tab = _tabulated_wing()
    condition = FlightCondition(alpha=np.radians(5.0))
    with_tab = numerical_error_bars(
        wing_tab, condition=condition, settings=SolverSettings(solver_type="vlm", n_panels=20)
    )
    assert with_tab.drag_basis.startswith("CD_total")
    without_tab = numerical_error_bars(
        _rectangular_wing_ar8(),
        condition=condition,
        settings=SolverSettings(solver_type="vlm", n_panels=20),
    )
    assert without_tab.drag_basis.startswith("CDi only")


def test_small_mesh_is_refused():
    with pytest.raises(ValueError):
        numerical_error_bars(
            _rectangular_wing_ar8(), settings=SolverSettings(n_panels=12)
        )


def test_levels_use_real_integers():
    assert mesh_levels(41) == [41, 29, 21]
    assert refinement_ratios([41, 29, 21])[0] == pytest.approx(41.0 / 29.0)
    result = numerical_error_bars(
        _rectangular_wing_ar8(),
        condition=FlightCondition(alpha=np.radians(5.0)),
        settings=SolverSettings(solver_type="vlm", n_panels=41),
    )
    assert result.levels == [41, 29, 21]
    for bar in result.bars.values():
        assert bar.layers["numerical"].levels == [41, 29, 21]


def test_lifting_line_and_ground_effect_run():
    wing = _rectangular_wing_ar8()
    linear = numerical_error_bars(
        wing,
        condition=FlightCondition(alpha=np.radians(5.0)),
        settings=SolverSettings(solver_type="linear", n_panels=24),
    )
    assert linear.solver == "linear"
    ground = numerical_error_bars(
        wing,
        condition=FlightCondition(alpha=np.radians(5.0), h=1.25),
        settings=SolverSettings(solver_type="vlm", n_panels=24),
    )
    for result in (linear, ground):
        for bar in result.bars.values():
            assert math.isfinite(bar.value)
            if bar.interval_low is not None:
                assert math.isfinite(bar.interval_low)
                assert math.isfinite(bar.interval_high)


def _wing_and_tail():
    # Wing (semi-span 5 m) and a small tail (semi-span 1 m) at x = 6 m.
    wing = _rectangular_wing_ar8()
    tail = LiftingSurface(
        name="tail",
        semi_span=1.0,
        position=np.array([6.0, 0.0, 0.0]),
        sections=[
            WingSection(y_frac=0.0, chord=0.5),
            WingSection(y_frac=1.0, chord=0.5),
        ],
    )
    return Aircraft(name="wing_tail", surfaces=[wing, tail])


def test_min_panels_note_names_the_small_surface():
    # Regression: the strip count of a surface is a slice, and len() of a
    # slice raised a TypeError that hid the note.
    condition = FlightCondition(alpha=np.radians(5.0))
    settings = SolverSettings(
        solver_type="vlm", n_panels=24, proportional_panels=True, min_panels=8
    )
    result = numerical_error_bars(_wing_and_tail(), condition=condition, settings=settings)
    clip_notes = [n for n in result.notes if "min_panels=8" in n]
    assert len(clip_notes) == 1
    assert "'tail'" in clip_notes[0]
    assert "not refined with the others" in clip_notes[0]
    single = numerical_error_bars(
        _rectangular_wing_ar8(), condition=condition, settings=settings
    )
    assert not any("min_panels" in n for n in single.notes)


@pytest.mark.parametrize(
    "values",
    [(1.0, 1.1, 1.1), (1.0, 0.9, 0.9), (-1.0, -1.1, -1.1), (-1.0, -0.9, -0.9)],
)
def test_zero_coarse_change_is_divergent_for_both_signs(values):
    # Regression: with eps32 = 0 and eps21 != 0 the state depended on the
    # sign of eps21 (divergent or oscillatory). Index 1 is the fine mesh.
    bar = coefficient_error_bar("CL", list(values), [40, 28, 20])
    layer = bar.layers["numerical"]
    assert layer.state == "divergent"
    assert layer.half_width is None
    assert bar.interval_low is None
    assert bar.interval_high is None
    assert DIVERGENT_NOTE in bar.notes


def test_zero_fine_change_gives_nonzero_half_width():
    # Regression: R = 0 (f1 = f2, f3 different) gave a zero half-width.
    # eps21 = 0, eps32 = 0.05: U = 3 * max(0, 0.05) = 0.15.
    bar = coefficient_error_bar("CL", [1.0, 1.0, 1.05], [40, 28, 20])
    layer = bar.layers["numerical"]
    assert layer.state == "not_converged_order"
    assert layer.half_width == pytest.approx(0.15)
    assert bar.interval_low == pytest.approx(0.85)
    assert bar.interval_high == pytest.approx(1.15)
    assert NOT_CONVERGED_ORDER_NOTE in bar.notes


def test_not_converged_order_keeps_eps21_rule_for_positive_r():
    # For 0 < R < 1 the rule stays U = 3 * |eps21|. f2 - f1 = 1e-3 and
    # f3 - f2 = 1e300 give an order that overflows, so the iteration fails.
    bar = coefficient_error_bar("CL", [1.0, 1.001, 1e300], [40, 28, 20])
    layer = bar.layers["numerical"]
    assert layer.state == "not_converged_order"
    assert layer.half_width == pytest.approx(3.0 * 1e-3, rel=1e-9)


def test_levels_must_be_strictly_decreasing():
    with pytest.raises(ValueError):
        coefficient_error_bar("CL", [1.0, 1.02, 1.06], [40, 40, 28])
    with pytest.raises(ValueError):
        coefficient_error_bar("CL", [1.0, 1.02, 1.06], [20, 28, 40])


def test_non_finite_value_note_and_strict_json():
    # Regression: a non-finite value got the divergent note, and to_dict()
    # gave NaN, which is not strict JSON.
    bar = coefficient_error_bar("CL", [math.nan, 1.0, 1.1], [40, 28, 20])
    assert bar.notes == [NON_FINITE_NOTE]
    assert DIVERGENT_NOTE not in bar.notes
    assert bar.interval_low is None and bar.interval_high is None
    text = json.dumps(bar.to_dict(), allow_nan=False)
    data = json.loads(text)
    assert data["value"] is None
    assert data["layers"]["numerical"]["values"] == [None, 1.0, 1.1]


def test_drag_basis_mixing_gives_no_cd_bar(monkeypatch):
    # Regression: when a coarser level had no CD_total, its CD fell back to
    # CDi, so the CD bar mixed two drag bases.
    original = vt.analyze

    def analyze_without_total_on_coarse(*args, **kwargs):
        res = original(*args, **kwargs)
        if kwargs["settings"].n_panels == 14:
            res.totals.CD_total = None
        return res

    monkeypatch.setattr(vt, "analyze", analyze_without_total_on_coarse)
    result = numerical_error_bars(
        _tabulated_wing(),
        condition=FlightCondition(alpha=np.radians(5.0)),
        settings=SolverSettings(solver_type="vlm", n_panels=20),
    )
    assert result.levels == [20, 14, 10]
    assert result.drag_basis.startswith("CD_total")
    assert "CD" not in result.bars
    assert DRAG_BASIS_NOTE in result.notes
    assert "CL" in result.bars
    json.dumps(result.to_dict(), allow_nan=False)
    assert "| CD |" not in result.summary()


def test_own_surface_panels_note_global_ratios():
    # Regression: a surface with its own n_panels has rounded panel counts on
    # the coarse levels, but the bar uses the global ratios r21 and r32. The
    # result says so and gives the panel counts of that surface.
    aircraft = _wing_and_tail()
    aircraft.surfaces[1].n_panels = 18
    condition = FlightCondition(alpha=np.radians(5.0))
    settings = SolverSettings(solver_type="vlm", n_panels=24)
    result = numerical_error_bars(aircraft, condition=condition, settings=settings)
    assert result.levels == [24, 17, 12]
    ratio_notes = [n for n in result.notes if "global panel counts" in n]
    assert len(ratio_notes) == 1
    assert "'tail'" in ratio_notes[0]
    assert "[18, 13, 9]" in ratio_notes[0]
    plain = numerical_error_bars(_wing_and_tail(), condition=condition, settings=settings)
    assert not any("global panel counts" in n for n in plain.notes)


@pytest.mark.parametrize("tail", [False, True])
def test_surface_fine_count_must_reach_floor(tail):
    ac = _wing_and_tail() if tail else Aircraft(surfaces=[_rectangular_wing_ar8()])
    ac.surfaces[-1].n_panels = 5 if tail else 15
    with pytest.raises(ValueError, match="16"):
        numerical_error_bars(ac, settings=SolverSettings(n_panels=32, n_chord=2))


def test_all_overrides_use_solved_ratios_of_main_surface():
    ac = _wing_and_tail()
    ac.surfaces.reverse()
    ac.surfaces[0].n_panels = 16
    ac.surfaces[1].n_panels = 21
    result = numerical_error_bars(ac, settings=SolverSettings(n_panels=40, n_chord=2))
    actual = [r.details["lattice"].surfaces[1].strips for r in result.results]
    counts = [(s.stop - s.start) // 2 for s in actual]
    assert result.levels == counts == [21, 15, 10]
    for name, bar in result.bars.items():
        layer = bar.layers["numerical"]
        assert layer.to_dict() == coefficient_error_bar(name, layer.values, counts).layers["numerical"].to_dict()
    assert not any("global panel counts" in n for n in result.notes)


def test_unused_setting_does_not_set_the_panel_floor():
    wing = _rectangular_wing_ar8()
    wing.n_panels = 24
    result = numerical_error_bars(wing, settings=SolverSettings(n_panels=8, n_chord=2))
    assert result.levels[0] == 24
