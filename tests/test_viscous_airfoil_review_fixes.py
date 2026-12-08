"""Regression tests for stall branches and section geometry."""

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.airfoil.geometry import AirfoilShape
from ventorum.core.datatypes import (
    FlightCondition,
    LiftingSurface,
    SolverSettings,
    TabulatedAirfoil,
    WingSection,
)
from ventorum.panel2d.solver import SHARP_TE_GAP, panel_layout, solve_inviscid
from ventorum.viscous.alpha_correction import solve_viscous


def test_negative_plateau_has_the_mirrored_branches_and_trust():
    """Mirror the known double solution, including its branch trust factor."""
    deg = np.linspace(-10.0, 60.0, 701)
    alpha = np.radians(deg)
    cl_stall = 2.0 * np.pi * np.radians(12.0)
    drop = cl_stall + (0.5 - cl_stall) * (deg - 12.0)
    cl = np.where(deg <= 12.0, 2.0 * np.pi * alpha,
                  np.where(deg <= 13.0, drop, 0.5))
    positive = TabulatedAirfoil(
        name="positive plateau", alpha=alpha, Cl_data=cl,
        Cd_data=np.full(alpha.shape, 0.01), Cm_data=np.zeros(alpha.shape), Re=1e6,
    )
    negative = TabulatedAirfoil(
        name="negative plateau", alpha=-alpha[::-1], Cl_data=-cl[::-1],
        Cd_data=np.full(alpha.shape, 0.01), Cm_data=np.zeros(alpha.shape), Re=1e6,
    )
    wing = LiftingSurface(
        name="wing", semi_span=4.0,
        sections=[WingSection(y_frac=0.0, chord=1.0), WingSection(y_frac=1.0, chord=1.0)],
    )
    settings = SolverSettings(n_panels=4, min_panels=1, spacing="uniform")
    pos = solve_viscous(wing, FlightCondition(V_inf=40.0, alpha=np.radians(16.75)), settings, positive)
    neg = solve_viscous(wing, FlightCondition(V_inf=40.0, alpha=np.radians(-16.75)), settings, negative)
    assert pos.converged and neg.converged
    assert pos.details["non_unique"]
    assert neg.details["non_unique"]
    pos_branches = pos.details["branches"]
    neg_branches = neg.details["branches"]
    assert len(pos_branches) == len(neg_branches) >= 2
    for p, n in zip(pos_branches, neg_branches):
        assert p.converged and n.converged
        assert n.totals.CL == pytest.approx(-p.totals.CL, abs=1e-10)
        np.testing.assert_allclose(n.details["alpha_eff"], -p.details["alpha_eff"], rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(n.details["delta"], -p.details["delta"], rtol=0.0, atol=1e-10)
        factor = p.totals.trust.factors["post_stall_branch"]
        assert factor > 0.0
        assert n.totals.trust.factors["post_stall_branch"] == factor
        lattice = n.details["lattice"]
        gamma = n.details["gamma"]
        strip_gamma = np.array([gamma[lattice.panel_strip == s].sum() for s in range(lattice.n_strips)])
        strip_cl = 2.0 * strip_gamma / (n.condition.V_inf * lattice.chord)
        np.testing.assert_allclose(strip_cl, negative.Cl(n.details["alpha_eff"]), rtol=0.0, atol=1e-5)


def test_unequal_sampling_keeps_the_selig_surface_identity():
    """Node density must not change the sign of section thickness."""
    xu = np.array([0.0, 0.02, 0.04, 0.4, 0.96, 0.98, 1.0])
    xl = np.r_[0.0, np.linspace(0.3, 0.5, 31), 1.0]
    upper = np.column_stack([xu, 0.22 * xu * (1.0 - xu)])
    lower = np.column_stack([xl, 0.16 * xl * (1.0 - xl)])
    shape = AirfoilShape(name="unequal sampling", coords=np.vstack([upper[::-1], lower[1:]]))
    shape.validate()
    expected = np.interp(0.4, xu, upper[:, 1]) - np.interp(0.4, xl, lower[:, 1])
    assert expected > 0.0
    assert shape.thickness(0.4) > 0.0
    assert shape.thickness(0.4) == pytest.approx(expected, rel=0.0, abs=1e-15)
    np.testing.assert_array_equal(shape.upper(), upper)
    np.testing.assert_array_equal(shape.lower(), lower)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_near_threshold_trailing_edge_is_invariant_under_rotation(backend):
    """The gap classification and coefficients use the geometric chord."""
    body = airfoil("0012", n_points=61, closed_te=True).coords.copy()
    body[0, 1] = 0.45 * SHARP_TE_GAP
    body[-1, 1] = -0.45 * SHARP_TE_GAP
    base = solve_inviscid(body, 4.0, backend=backend, device="cpu")
    classifications = []
    coefficients = []
    for deg in (0.0, 30.0, 60.0, 90.0):
        angle = np.radians(deg)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        rotated = body @ rotation.T
        classifications.append(panel_layout([rotated]).sharp[0])
        result = solve_inviscid(rotated, 4.0 + deg, backend=backend, device="cpu")
        coefficients.append([float(result.Cl), float(result.Cm)])
    assert classifications == [True] * 4
    np.testing.assert_allclose(coefficients, np.tile([float(base.Cl), float(base.Cm)], (4, 1)),
                               rtol=0.0, atol=1e-12)
