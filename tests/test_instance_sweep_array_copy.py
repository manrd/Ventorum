# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Ventorum instances keep their own copy of the sweep angles.

Two instances made from one numpy array of angles shared it, so a change
of the angles of one instance changed the next solve of the other.
"""

from __future__ import annotations

import numpy as np

import ventorum as vt
from ventorum.instance import Ventorum


def _wing() -> vt.LiftingSurface:
    return vt.LiftingSurface(name="W", semi_span=3.0, n_panels=4,
                             sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=0.6)])


def test_instances_do_not_share_the_angle_array():
    angles = np.array([2.0, 4.0])
    sett = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=2)
    a = Ventorum("a", geometry=_wing(), settings=sett.clone(), alpha_sweep_deg=angles)
    b = Ventorum("b", geometry=_wing(), settings=sett.clone(), alpha_sweep_deg=angles)
    assert not np.shares_memory(a.alpha_sweep_deg, b.alpha_sweep_deg)
    assert not np.shares_memory(a.alpha_sweep_deg, angles)
    before = [r.totals.CL for r in b.analyze_sweep()]
    a.alpha_sweep_deg[0] = 8.0
    angles[1] = 9.0
    after = [r.totals.CL for r in b.analyze_sweep()]
    assert after == before
    np.testing.assert_array_equal(b.alpha_sweep_deg, [2.0, 4.0])
