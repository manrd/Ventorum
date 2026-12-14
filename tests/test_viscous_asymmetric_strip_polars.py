# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Asymmetric strip polars are not lost to the automatic symmetry of the viscous coupling.

A polar dict can give the left strips other polars than their mirror
strips. The symmetric half system resolves the right strips only, so the
left polars were replaced by the right ones with no warning (CL 0.399
instead of 0.308 in the review case). The coupling now solves the full
system when a strip and its mirror strip get different polars.
"""

from __future__ import annotations

import numpy as np
import pytest

from ventorum.core.datatypes import FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings, WingSection
from ventorum.viscous.alpha_correction import solve_viscous


@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_asymmetric_polars_give_the_full_system_result(model):
    wing = LiftingSurface(name="Wing", semi_span=4.0,
                          sections=[WingSection(y_frac=0.0, chord=1.0), WingSection(y_frac=1.0, chord=1.0)])
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    normal = LinearAirfoil(name="normal", a0=2 * np.pi, Cd0=0.01)
    reduced = LinearAirfoil(name="reduced", a0=np.pi, Cd0=0.03)
    base = solve_viscous(wing, condition, SolverSettings(n_panels=8, n_chord=2, use_symmetry=False), normal,
                         model=model)
    left = np.flatnonzero(~base.details["lattice"].strip_is_right)
    polars = {"default": normal, **{int(i): reduced for i in left}}
    auto = solve_viscous(wing, condition, SolverSettings(n_panels=8, n_chord=2, use_symmetry=True), polars,
                         model=model)
    full = solve_viscous(wing, condition, SolverSettings(n_panels=8, n_chord=2, use_symmetry=False), polars,
                         model=model)
    assert not auto.symmetry_used
    assert auto.totals.CL == pytest.approx(full.totals.CL, rel=1e-12)
    assert auto.totals.Cl == pytest.approx(full.totals.Cl, rel=1e-9)
    assert abs(auto.totals.Cl) > 0.01  # unequal halves roll the wing
    assert sorted({auto.details["lattice"].airfoils[i].name for i in left}) == ["reduced"]


def test_symmetric_polar_dict_keeps_the_half_system():
    wing = LiftingSurface(name="Wing", semi_span=4.0,
                          sections=[WingSection(y_frac=0.0, chord=1.0), WingSection(y_frac=1.0, chord=1.0)])
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    normal = LinearAirfoil(name="normal", a0=2 * np.pi, Cd0=0.01)
    res = solve_viscous(wing, condition, SolverSettings(n_panels=8, n_chord=2, use_symmetry=True),
                        {"Wing": normal}, model="vlm")
    assert res.symmetry_used


def _panel_wing():
    return LiftingSurface(name="Wing", semi_span=4.0,
                          sections=[WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                                    WingSection(y_frac=1.0, chord=1.0, shape="0012")])


def _panel_settings(use_symmetry):
    return SolverSettings(n_panels=3, n_chord=6, spacing="uniform", panel_backend="numpy", panel_cache=False,
                          use_symmetry=use_symmetry)


def test_panel_asymmetric_polars_give_the_full_system_result():
    """The 3D panel coupling also solves the full mesh when the two halves have different polars.

    Before the fix the panel solver chose the half mesh from the geometry
    and the flight condition only. The coupling then read the right polars
    and mirrored them to the left strips, with no warning.
    """
    condition = FlightCondition(V_inf=25.0, alpha=np.radians(5.0))
    normal = LinearAirfoil(name="normal", a0=2 * np.pi, Cd0=0.01)
    reduced = LinearAirfoil(name="reduced", a0=np.pi, Cd0=0.03)
    # The public strips run from the left tip to the right tip: 0, 1 and 2 are the left strips.
    polars = {"default": normal, **{i: reduced for i in range(3)}}
    auto = solve_viscous(_panel_wing(), condition, _panel_settings(True), polars, model="panel3d", tol=1e-10)
    full = solve_viscous(_panel_wing(), condition, _panel_settings(False), polars, model="panel3d", tol=1e-10)
    assert auto.converged and full.converged
    assert not auto.symmetry_used
    for key in ("CL", "CDi", "CDp", "Cm", "Cl", "Cn"):
        assert getattr(auto.totals, key) == pytest.approx(getattr(full.totals, key), rel=1e-12, abs=1e-15)
    assert abs(auto.totals.Cl) > 0.01  # unequal halves roll the wing
    np.testing.assert_allclose(auto.spanwise[0].Cd_profile, [0.03, 0.03, 0.03, 0.01, 0.01, 0.01])


def test_panel_symmetric_polar_dict_keeps_the_half_mesh():
    condition = FlightCondition(V_inf=25.0, alpha=np.radians(5.0))
    normal = LinearAirfoil(name="normal", a0=2 * np.pi, Cd0=0.01)
    res = solve_viscous(_panel_wing(), condition, _panel_settings(True), {"Wing": normal}, model="panel3d",
                        tol=1e-10)
    assert res.symmetry_used
