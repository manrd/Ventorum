"""The viscous lattice coupling uses the local onset speed of each strip with body rates.

The reported strip lift coefficient is 2 Gamma / (|U_qc| c), with U_qc the
onset (free stream and body rates) at the strip quarter chord
(docs/theory/rotation_rates.md). The lifting line reads its polar on the part
of U_qc in the section plane of the strip. Before the fix the coupling closed the
residual with 2 Gamma / (V_inf c). With a yaw rate the reported Cl then
differed from the polar Cl at the reported effective angle by about 9 %,
although the coupling had converged. The polar Reynolds number used V_inf
too.
"""

from __future__ import annotations

import numpy as np
import pytest

from ventorum.aero.loads import strip_onset_speed
from ventorum.aero.polar_table import PolarTable
from ventorum.aero.system import freestream_direction, rotation_velocity
from ventorum.core.constants import MU_SL
from ventorum.core.datatypes import FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings, WingSection
from ventorum.viscous.alpha_correction import solve_viscous


def _wing():
    return LiftingSurface(name="Wing", semi_span=4.0,
                          sections=[WingSection(y_frac=0.0, chord=1.0), WingSection(y_frac=1.0, chord=1.0)])


def _strip_values(result, key):
    return np.concatenate([getattr(sw, key) for sw in result.spanwise])


@pytest.mark.parametrize("model", ["vlm", "llt"])
@pytest.mark.parametrize("rates", [dict(r=0.5), dict(p=0.4), dict(q=0.6)])
def test_reported_strip_lift_closes_on_the_polar_with_body_rates(model, rates):
    polar = LinearAirfoil(a0=1.5 * np.pi, Cd0=0.01)
    condition = FlightCondition(V_inf=25.0, alpha=0.06, **rates)
    result = solve_viscous(_wing(), condition, SolverSettings(n_panels=8, n_chord=4), polar, model=model,
                           tol=1e-10)
    assert result.converged
    cl = _strip_values(result, "Cl")
    alpha_eff = _strip_values(result, "alpha_eff")
    lattice, center = result.details["lattice"], result.details["ref_point"]
    speed = strip_onset_speed(lattice, condition, center)
    # The local onset speed differs from V_inf, so the check is not trivial.
    assert np.max(np.abs(speed / 25.0 - 1.0)) > 1e-4
    if model == "llt":
        # The section plane of this wing is the x-z plane. The yaw rate also gives a flow along y.
        onset = 25.0 * freestream_direction(condition.alpha, condition.beta) + rotation_velocity(
            condition, lattice.qc_mid, center)
        cl = cl * speed / np.hypot(onset[:, 0], onset[:, 2])
    np.testing.assert_allclose(cl, polar.Cl(alpha_eff), rtol=0, atol=1e-9)


@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_polar_reynolds_number_uses_the_local_onset_speed(model):
    alpha_deg = np.linspace(-10.0, 10.0, 21)
    cl = np.broadcast_to(2.0 * np.pi * np.radians(alpha_deg), (2, 1, 21)).copy()
    cd = np.empty((2, 1, 21))
    cd[0], cd[1] = 0.01, 0.04
    table = PolarTable(Re=np.array([1e5, 1e8]), flap_deg=np.array([0.0]), alpha_deg=alpha_deg,
                       Cl=cl, Cd=cd, Cm=np.zeros_like(cl))
    condition = FlightCondition(V_inf=25.0, alpha=0.06, r=0.5)
    result = solve_viscous(_wing(), condition, SolverSettings(n_panels=8, n_chord=4), table, model=model,
                           tol=1e-10)
    assert result.converged
    lattice = result.details["lattice"]
    speed = strip_onset_speed(lattice, condition, result.details["ref_point"])
    reynolds = condition.rho * speed * lattice.chord / MU_SL
    alpha_eff = _strip_values(result, "alpha_eff")
    expected = np.array([float(table.at(re, 0.0).Cd(a)) for re, a in zip(reynolds, alpha_eff)])
    np.testing.assert_allclose(_strip_values(result, "Cd_profile"), expected, rtol=1e-12, atol=0)
    free_stream = float(table.at(condition.rho * 25.0 * 1.0 / MU_SL, 0.0).Cd(0.0))
    assert np.max(np.abs(expected - free_stream)) > 1e-4
