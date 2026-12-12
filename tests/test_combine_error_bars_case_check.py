# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""combine_error_bars refuses a layer 1 and a layer 2 of different solvers.

The docstring requires that the two results come from the same case.
Before, a vortex-lattice layer 1 and a lifting-line layer 2 were combined
with no error.
"""

from __future__ import annotations

import numpy as np
import pytest

import ventorum as vt
from ventorum.core.error_bars import combine_error_bars, numerical_error_bars
from ventorum.core.input_uncertainty import input_error_bars


def test_layers_of_different_solvers_are_refused():
    w = vt.LiftingSurface(name="W", semi_span=4.0,
                          sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)])
    ac = vt.Aircraft(surfaces=[w])
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(2.0))
    num = numerical_error_bars(ac, cond, vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=2))
    inp = input_error_bars(ac, cond, vt.SolverSettings(solver_type="linear", n_panels=16),
                           uncertainties={"alpha": np.radians(0.2)})
    with pytest.raises(ValueError, match="different solvers"):
        combine_error_bars(num, inp)


@pytest.mark.parametrize("count,spacing", [(24, None), (16, "uniform")])
def test_layer_geometry_excludes_surface_mesh_overrides(count, spacing):
    wing = vt.LiftingSurface(semi_span=3.0, sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.8)])
    cond = vt.FlightCondition(alpha=0.05)
    settings = vt.SolverSettings(n_panels=24, n_chord=2)
    num = numerical_error_bars(wing, cond, settings)
    wing.n_panels, wing.spacing = count, spacing
    inp = input_error_bars(wing, cond, settings, uncertainties={"alpha": 0.001})
    combined = combine_error_bars(num, inp)
    assert combined.bars["CL"].value == num.bars["CL"].value
    assert wing.n_panels == count and wing.spacing == spacing
    wing.sections[1].twist = 0.01
    changed = input_error_bars(wing, cond, settings, uncertainties={"alpha": 0.001})
    with pytest.raises(ValueError, match="geometry"):
        combine_error_bars(num, changed)
