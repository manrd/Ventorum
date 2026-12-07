# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""A node of a camber-line vortex leg below the ground is a ground strike.

The chordwise legs of a strip with geometric camber run through the
nodes ``a_kink`` and ``b_kink``, which are not in ``all_points()``.
Before the fix, a case with such a node below the ground plane was
solved (CL about -9661) instead of refused.
"""

from __future__ import annotations

import numpy as np
import pytest

import ventorum as vt
from ventorum.airfoil import airfoil
from ventorum.airfoil.geometry import AirfoilShape
from ventorum.core.errors import GroundStrikeError
from ventorum.geometry.lattice import build_lattice


def _case():
    # An inverted cambered section: its mean line bulges downwards.
    coords = airfoil("4412").coords[::-1].copy()
    coords[:, 1] *= -1.0
    shape = AirfoilShape("inverted cambered section", coords)
    polar = vt.LinearAirfoil(a0=np.pi)
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(
        name="wing", semi_span=4.0,
        sections=[vt.WingSection(0.0, 1.0, shape=shape, airfoil=polar),
                  vt.WingSection(1.0, 1.0, shape=shape, airfoil=polar)],
    )])
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=2, chord_spacing="uniform")
    lat = build_lattice(ac, st, n_chord=2)
    z_points = float(np.min(lat.all_points()[:, 2]))
    z_chain = float(min(np.min(lat.a_kink[:, 2]), np.min(lat.b_kink[:, 2])))
    return ac, st, z_points, z_chain


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_chain_node_below_the_ground_is_refused():
    ac, st, z_points, z_chain = _case()
    assert z_chain < z_points  # the case of the defect: the chain goes lower than the checked points
    h = -0.5 * (z_points + z_chain)  # ground between the two
    with pytest.raises(GroundStrikeError, match="chordwise vortex leg"):
        vt.analyze(ac, vt.FlightCondition(V_inf=30.0, alpha=0.0, h=h), st)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_clear_case_still_runs_and_reports_the_same_clearance():
    ac, st, z_points, z_chain = _case()
    h = -z_chain + 0.05  # every node above the ground
    res = vt.analyze(ac, vt.FlightCondition(V_inf=30.0, alpha=0.0, h=h), st)
    assert np.isfinite(res.totals.CL)
    assert res.details["h_min"] == pytest.approx(0.05 + (z_points - z_chain), rel=1e-9)
