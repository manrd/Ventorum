# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The finite-difference derivative tools refuse the 3D panel solver with a clear message.

Before, ``static_derivatives``, ``height_derivatives`` and
``derivative_matrix`` stopped with an internal ``AttributeError`` for
``solver_type="panel3d"``, and ``control_derivatives`` said that the
Fourier solver has no control surfaces.
"""

from __future__ import annotations

import math

import pytest

import ventorum as vt


def _aircraft() -> vt.Aircraft:
    flap = vt.ControlSurface(name="flap", eta_start=0.5, eta_end=1.0, hinge_x_c=0.75, deflection=0.0)
    wing = vt.LiftingSurface(
        name="wing", semi_span=3.0, n_panels=6, controls=[flap],
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=[0.25, 0.0, 0.0])
    ac.compute_reference_values()
    return ac


_PANEL = vt.SolverSettings(solver_type="panel3d")


@pytest.mark.parametrize("h", [None, 2.0])
@pytest.mark.parametrize("tool", ["static_derivatives", "derivative_matrix", "control_derivatives"])
def test_panel_solver_is_refused_with_a_clear_message(tool, h):
    cond = vt.FlightCondition(V_inf=30.0, alpha=math.radians(4.0), h=h)
    kwargs = {"controls": ["flap"]} if tool == "control_derivatives" else {}
    with pytest.raises(ValueError, match=f"{tool} supports solver_type 'vlm', 'linear' or 'nonlinear'"):
        getattr(vt, tool)(_aircraft(), cond, _PANEL, **kwargs)


def test_height_derivatives_refuses_the_panel_solver():
    cond = vt.FlightCondition(V_inf=30.0, alpha=math.radians(4.0), h=2.0)
    with pytest.raises(ValueError, match="height_derivatives supports solver_type 'vlm', 'linear' or 'nonlinear'"):
        vt.height_derivatives(_aircraft(), cond, _PANEL)


def test_lattice_solvers_still_run():
    cond = vt.FlightCondition(V_inf=30.0, alpha=math.radians(4.0))
    res = vt.static_derivatives(_aircraft(), cond, vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=4))
    assert res.matrix.shape == (6, 2)
    assert math.isfinite(res.matrix[0, 0]) and res.matrix[0, 0] > 0.0
