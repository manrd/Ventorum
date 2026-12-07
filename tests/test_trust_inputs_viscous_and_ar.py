# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Trust inputs of the viscous coupling and the aspect-ratio guard.

1. The viscous coupling rated a swept main wing with the sweep of all
   surfaces (an unswept tail lowered it); the inviscid lattice uses the
   sweep of the main surface.
2. The viscous coupling did not pass the trailing-edge clearance, so a
   small clearance gave no CDi warning (the inviscid lattice gives one).
3. An aspect ratio of NaN or +inf gave a perfect score.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import ventorum as vt
from ventorum.core import trust as tr
from ventorum.solvers.lattice_base import quarter_chord_sweep_deg
from ventorum.viscous.alpha_correction import solve_viscous


def _wing(sweep_deg: float, name: str, span: float, x: float = 0.0) -> vt.LiftingSurface:
    af = vt.LinearAirfoil()
    return vt.LiftingSurface(name=name, semi_span=span, sweep_le=np.radians(sweep_deg),
                             position=np.array([x, 0.0, 0.0]),
                             sections=[vt.WingSection(0, 1.0, airfoil=af), vt.WingSection(1, 1.0, airfoil=af)])


def test_viscous_trust_uses_the_sweep_of_the_main_surface():
    ac = vt.Aircraft(surfaces=[_wing(45.0, "wing", 5.0), _wing(0.0, "tail", 3.0, 15.0)])
    res = solve_viscous(ac, vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0)),
                        vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4), vt.LinearAirfoil(), model="vlm")
    lat = res.details["lattice"]
    main = ac.main_surface_index()
    e, k, _ = tr.predicted_error("vlm", res.totals.AR, sweep_qc_deg=quarter_chord_sweep_deg(lat, main),
                                 n_chord=lat.n_chord, **tr.lattice_error_inputs(lat, main))
    assert res.totals.trust.rating == tr.error_band(e * k)


def test_viscous_trust_warns_on_a_small_trailing_edge_clearance():
    wing = vt.LiftingSurface(name="W", semi_span=5.0,
                             sections=[vt.WingSection(0, 1.0, airfoil=vt.LinearAirfoil()),
                                       vt.WingSection(1, 1.0, airfoil=vt.LinearAirfoil())])
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(5.0), h=0.2)
    res = solve_viscous(wing, cond, vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4),
                        vt.LinearAirfoil(), model="vlm")
    assert any("Small trailing-edge clearance" in w for w in res.totals.trust.warnings)


@pytest.mark.parametrize("ar", [math.nan, math.inf])
def test_undefined_aspect_ratio_is_not_trusted(ar):
    t = tr.evaluate_aerodynamic_trust(AR=ar, surfaces=None, condition=vt.FlightCondition(V_inf=30.0, alpha=0.05),
                                      spanwise_list=[], CL=0.4, CDi=0.006, CD_total=None, converged=True,
                                      n_panels=16, solver_type="vlm")
    assert t.factors["aspect_ratio"] == 1.0
    assert t.rating != "HIGH"
