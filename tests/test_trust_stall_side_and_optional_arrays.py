"""Stall limits follow the lift sign; optional arrays retain finite checks."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum.core import trust as tr
from ventorum.core.datatypes import SpanwiseResult
from ventorum.solvers import lattice_base


def _polar(both_sides=False):
    angles = np.radians(np.arange(-30.0, 26.0, 1.0))
    stall = np.radians(10.0)
    cl = np.where(angles <= stall, 2 * np.pi * angles,
                  2 * np.pi * stall - 1.5 * (angles - stall))
    if both_sides:
        cl = np.where(angles < -stall, -2 * np.pi * stall - 1.5 * (angles + stall), cl)
    return vt.TabulatedAirfoil(alpha=angles, Cl_data=cl, Cd_data=np.full_like(angles, 0.01))


def _solve(airfoil, alpha_deg):
    wing = vt.LiftingSurface(name="wing", semi_span=4.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.0, airfoil=airfoil),
        vt.WingSection(y_frac=1.0, chord=1.0, airfoil=airfoil),
    ])
    with pytest.warns(RuntimeWarning, match="linear part of the tabulated polars"):
        return vt.analyze(wing, alpha_deg=alpha_deg, V_inf=30.0,
                          settings=vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=8))


def _same_bits(actual, expected):
    if dataclasses.is_dataclass(expected):
        for field in dataclasses.fields(expected):
            _same_bits(getattr(actual, field.name), getattr(expected, field.name))
    elif isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key in expected:
            _same_bits(actual[key], expected[key])
    elif isinstance(expected, np.ndarray):
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert actual.tobytes() == expected.tobytes()
    elif isinstance(expected, (float, np.floating)):
        assert float(actual).hex() == float(expected).hex()
    else:
        assert actual == expected


@pytest.mark.parametrize("ratio", [0.95, 1.05])
@pytest.mark.parametrize("sign, label", [(-1, "Cl_min"), (1, "Cl_max")])
def test_stall_warning_names_the_polar_limit(ratio, sign, label):
    limits = tr.polar_limits([_polar(both_sides=True)])
    limit = limits["cl_min" if sign < 0 else "cl_max"][0]
    stats = tr.polar_stats(limits, np.array([ratio * limit]), np.radians([sign * ratio * 10.0]))
    trust = tr.evaluate_aerodynamic_trust(AR=8.0, solver_type="vlm", polar=stats)
    expected = f"{label}={limit:.2f}" if ratio > 1 else f"{label} ({limit:.2f})"
    assert any(expected in warning for warning in trust.warnings)


def test_public_vlm_negative_lift_keeps_missing_stall_fallback():
    airfoil = _polar()
    result = _solve(airfoil, -22.0)
    sw = result.spanwise[0]
    limits = tr.polar_limits([airfoil] * len(sw.Cl))
    assert np.isnan(limits["cl_min"]).all()
    assert np.all(sw.Cl < 0.0)
    fallback = tr.evaluate_aerodynamic_trust(
        AR=result.totals.AR, CL=result.totals.CL, CDi=result.totals.CDi,
        solver_type="vlm", n_chord=8, n_panels=16, spanwise_list=result.spanwise)
    actual = result.totals.trust
    assert fallback.factors["stall_proximity"] >= 0.5
    _same_bits(actual.factors["stall_proximity"], fallback.factors["stall_proximity"])
    assert actual.rating == fallback.rating == "UNRELIABLE"
    assert any("Severe stall risk: peak section Cl=" in warning for warning in actual.warnings)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("missing_cl, missing_angle", [(1.4, 10.0), (0.2, 18.0)])
def test_fixed_limits_use_only_strips_without_loaded_side_stall(sign, missing_cl, missing_angle):
    limits = {
        "alpha_lo": np.radians([-40.0, -40.0]), "alpha_hi": np.radians([40.0, 40.0]),
        "cl_max": np.array([3.0, 3.0 if sign < 0 else np.nan]),
        "cl_min": np.array([-3.0, np.nan if sign < 0 else -3.0]),
        "alpha_cl_max": np.radians([30.0, 30.0 if sign < 0 else np.nan]),
        "alpha_cl_min": np.radians([-30.0, np.nan if sign < 0 else -30.0]),
    }
    cl = np.array([2.4, sign * missing_cl])
    angles = np.radians([20.0, sign * missing_angle])
    polar = tr.polar_stats(limits, cl, angles)
    case = dict(AR=8.0, CL=0.4, CDi=0.01, solver_type="vlm", n_chord=8, n_panels=8)
    expected = tr.evaluate_aerodynamic_trust(**case, spanwise_stats={
        "max_local_cl": missing_cl, "max_alpha_eff_deg": float(np.degrees(abs(angles[1]))),
        "sign_change_run": 0,
    })
    inputs = dict(**case, polar=polar, spanwise_stats={
        "max_local_cl": float(np.abs(cl).max()),
        "max_alpha_eff_deg": float(np.degrees(np.abs(angles).max())), "sign_change_run": 0,
    })
    actual = tr.evaluate_aerodynamic_trust(**inputs)
    _same_bits(actual, expected)
    _same_bits(tr._evaluate_aerodynamic_trust_batch([inputs])[0], expected)


@pytest.mark.parametrize("both_sides, alpha_deg", [(True, -22.0), (True, 8.0), (False, 8.0), (False, 22.0)])
def test_covered_polar_solve_keeps_original_bits(monkeypatch, both_sides, alpha_deg):
    airfoil = _polar(both_sides)
    actual = _solve(airfoil, alpha_deg)
    current = tr.polar_stats
    original_keys = ("n_strips", "n_tabulated", "n_out_of_table", "max_excess_deg", "n_past_stall",
                     "stall_ratio", "peak_cl", "cl_max_at_peak", "all_with_stall")

    def original_stats(limits, cl, alpha_eff):
        stats = current(limits, cl, alpha_eff)
        stats = {key: stats[key] for key in original_keys}
        stats["all_with_stall"] = bool(np.isfinite(limits["alpha_lo"]).all()
                                       and (np.isfinite(limits["cl_max"]) & (limits["cl_max"] > 0.0)).all())
        return stats

    monkeypatch.setattr(lattice_base, "polar_stats", original_stats)
    original = _solve(airfoil, alpha_deg)
    _same_bits(actual.totals, original.totals)
    for actual_sw, original_sw in zip(actual.spanwise, original.spanwise):
        _same_bits(actual_sw, original_sw)


def _sections():
    return [SpanwiseResult(
        y=np.arange(8.0), gamma=np.ones(8), Cl=np.full(8, 0.4), Cd_i=np.full(8, 0.01),
        alpha_eff=np.full(8, 0.05), alpha_i=np.full(8, 0.01), local_lift=np.ones(8),
        surface_name=f"surface{i}", Cd_profile=np.full(8, 0.01), Cm_section=np.full(8, -0.02),
    ) for i in range(2)]


def _lattice():
    return SimpleNamespace(n_strips=16, control_edge_step=np.zeros(16, dtype=bool),
                           surfaces=[SimpleNamespace(strips=slice(0, 8)), SimpleNamespace(strips=slice(8, 16))])


def _case(sections):
    return dict(AR=8.0, CL=0.4, CDi=0.01, solver_type="vlm", n_chord=8, n_panels=8, spanwise_list=sections)


@pytest.mark.parametrize("field", ["Cd_profile", "Cm_section"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("adapter", ["lattice", "batch"])
@pytest.mark.parametrize("bad_surface", [0, 1])
def test_mixed_optional_arrays_keep_labelled_nonfinite_guard(field, value, adapter, bad_surface):
    sections = _sections()
    getattr(sections[bad_surface], field)[3] = value
    setattr(sections[1 - bad_surface], field, None)
    case = _case(sections)
    if adapter == "lattice":
        stats = tr.lattice_spanwise_stats(_lattice(), sections)
        actual = tr.evaluate_aerodynamic_trust(**case, spanwise_stats=stats)
    else:
        stats = lattice_base._batch_spanwise_stats(_lattice(), [SimpleNamespace(spanwise=sections)])[0]
        actual = tr._evaluate_aerodynamic_trust_batch([dict(**case, spanwise_stats=stats)])[0]
    assert actual.rating == "UNRELIABLE"
    assert actual.score == 0.0
    assert any(f"surface{bad_surface}.{field}" in warning and "Non-finite result" in warning
               for warning in actual.warnings)
    assert stats is None
    _same_bits(actual, tr.evaluate_aerodynamic_trust(**case))


@pytest.mark.parametrize("field", ["Cd_profile", "Cm_section"])
@pytest.mark.parametrize("bad_case", [0, 1])
def test_batch_optional_absence_in_other_case_does_not_hide_nonfinite(field, bad_case):
    sections = [_sections(), _sections(), _sections()]
    getattr(sections[bad_case][0], field)[3] = np.nan
    setattr(sections[1 - bad_case][0], field, None)
    stats = lattice_base._batch_spanwise_stats(_lattice(), [SimpleNamespace(spanwise=s) for s in sections])
    actual = tr._evaluate_aerodynamic_trust_batch([
        dict(**_case(s), spanwise_stats=st) for s, st in zip(sections, stats)])
    for index, s in enumerate(sections):
        _same_bits(actual[index], tr.evaluate_aerodynamic_trust(**_case(s)))
        assert (stats[index] is None) == (index == bad_case)


@pytest.mark.parametrize("adapter", ["lattice", "batch"])
def test_finite_optional_arrays_keep_original_bits(adapter):
    sections = _sections()
    if adapter == "lattice":
        stats = tr.lattice_spanwise_stats(_lattice(), sections)
    else:
        stats = lattice_base._batch_spanwise_stats(_lattice(), [SimpleNamespace(spanwise=sections)])[0]
    expected_stats = {"max_local_cl": 0.4, "max_alpha_eff_deg": float(np.degrees(0.05)), "sign_change_run": 0}
    _same_bits(stats, expected_stats)
    expected = tr.evaluate_aerodynamic_trust(**_case(sections))
    _same_bits(tr.evaluate_aerodynamic_trust(**_case(sections), spanwise_stats=stats), expected)
    _same_bits(tr._evaluate_aerodynamic_trust_batch([dict(**_case(sections), spanwise_stats=stats)])[0], expected)
