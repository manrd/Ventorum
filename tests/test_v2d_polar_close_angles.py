# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The Ventorum-2D polar source keeps two close requested angles apart.

The source matched each requested angle with np.isclose (with its
default relative tolerance) and took the first match, so the angles 4
and 4.00001 deg both got the first solver row: a duplicate angle, a lost
solution and a failing lookup.
"""

from __future__ import annotations

import numpy as np

from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource
from ventorum.airfoil import airfoil
from ventorum.panel2d.viscous import solve_viscous


def test_close_angles_keep_their_own_rows():
    requested = np.array([4.0, 4.00001])
    shape = airfoil("0012", n_points=121).to_unit_chord()
    direct = solve_viscous(shape, requested, 1e6)
    assert np.all(direct.converged)
    polar = Ventorum2DPolarSource(cache=False, n_panels=120).polar("0012", 1e6, requested)
    np.testing.assert_allclose(np.degrees(polar.alpha), requested, rtol=0, atol=1e-9)
    assert np.unique(polar.alpha).size == requested.size
    np.testing.assert_allclose(polar.Cl_data, direct.Cl, rtol=1e-9)
