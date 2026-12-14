# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Strip results of a mirror_y surface in the 3D panel solver.

A ``mirror_y`` surface is the mirror image (y -> -y) of its geometry,
position included. Its strips must lie at y < 0, run from the left tip
to the root (y increasing, as in the lattice), and use the local onset
at their own quarter-chord points. Before the fix, the strips kept the
+y stations of the unmirrored geometry: wrong y, wrong strip moment arms
and, with a yaw rate, the dynamic pressure of the opposite station.

Check: the left mirror surface with yaw rate -r is the mirror image of
the right surface with yaw rate +r, so its strip results are the same
values in the opposite order, at the opposite y.
"""

from __future__ import annotations

import math

import numpy as np

import ventorum as vt
from ventorum.solvers.factory import make_solver


def _surface(mirror: bool) -> vt.Aircraft:
    surf = vt.LiftingSurface(
        name="S", semi_span=4.0, is_symmetric=False, mirror_y=mirror, n_panels=4, position=[0.0, 0.5, 0.0],
        sections=[vt.WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  vt.WingSection(y_frac=1.0, chord=0.6, shape="0012")],
    )
    return vt.Aircraft(surfaces=[surf], ref_point=[0.25, 0.0, 0.0], S_ref=6.4, b_ref=8.0, c_ref=0.8)


def _strips(mirror: bool, r: float):
    cond = vt.FlightCondition(V_inf=30.0, alpha=math.radians(5.0), r=r)
    sett = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=12, panel_cache=False)
    return make_solver("panel3d").solve(_surface(mirror), cond, sett).spanwise[0]


def test_mirrored_surface_strips_are_the_mirror_image():
    right = _strips(False, 0.5)
    left = _strips(True, -0.5)
    assert np.all(left.y < 0.0)
    assert np.all(np.diff(left.y) > 0.0)
    np.testing.assert_allclose(left.y, -right.y[::-1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(left.chord, right.chord[::-1], rtol=0, atol=1e-12)
    for name in ("Cl", "Cm_section", "local_lift"):
        np.testing.assert_allclose(getattr(left, name), getattr(right, name)[::-1], rtol=1e-8, atol=1e-10,
                                   err_msg=name)
