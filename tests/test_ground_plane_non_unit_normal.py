# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""A ground plane with a normal that is not a unit vector is the same plane.

``GroundPlane(normal=[0, 0, 2], offset=-4)`` is the plane z = -2 m, as
``GroundPlane(normal=[0, 0, 1], offset=-2)``. Before the fix, the normal
was not scaled (lattice: heights and image points scaled by 2) or was
scaled without the offset (3D panels: the plane moved to z = -4 m).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.system import GroundPlane
from ventorum.solvers.factory import make_solver


def test_ground_plane_scales_a_non_unit_normal_and_its_offset():
    g = GroundPlane(normal=np.array([0.0, 0.0, 2.0]), offset=-4.0)
    np.testing.assert_array_equal(g.normal, [0.0, 0.0, 1.0])
    assert g.offset == -2.0
    np.testing.assert_allclose(g.height(np.array([[0.0, 0.0, 0.0]])), [2.0])


def test_a_unit_normal_is_kept_bit_for_bit():
    n = np.array([0.0, np.sin(0.3), np.cos(0.3)])
    g = GroundPlane(normal=n, offset=-1.7)
    assert g.normal.tobytes() == n.tobytes()
    assert g.offset == -1.7


def test_zero_normal_is_refused():
    with pytest.raises(ValueError, match="non-zero"):
        GroundPlane(normal=np.zeros(3), offset=0.0)


def _wing() -> vt.Aircraft:
    wing = vt.LiftingSurface(
        name="wing", semi_span=4.0, n_panels=6,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  vt.WingSection(y_frac=1.0, chord=1.0, shape="0012")],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=[0.25, 0.0, 0.0])
    ac.compute_reference_values()
    return ac


@pytest.mark.parametrize("solver_type", ["vlm", "panel3d"])
def test_same_plane_gives_the_same_result(solver_type):
    cond = vt.FlightCondition(V_inf=30.0, alpha=math.radians(4.0))
    sett = vt.SolverSettings(solver_type=solver_type, n_panels=6, n_chord=8, panel_cache=False)
    res = [
        make_solver(solver_type).solve(_wing(), cond, sett, ground=GroundPlane(normal=np.array(n), offset=off))
        for n, off in (([0.0, 0.0, 2.0], -4.0), ([0.0, 0.0, 1.0], -2.0))
    ]
    assert res[0].totals.CL == pytest.approx(res[1].totals.CL, rel=1e-12, abs=1e-14)
