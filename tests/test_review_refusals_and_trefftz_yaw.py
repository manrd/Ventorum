# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Regression tests of four defects found by a whole-package review.

1. Cn_trefftz of a symmetric flow was set to 0 also about a reference
   point off the plane y = 0 (the drag then has the arm y_ref).
2. The ground-effect helper solved a 3D panel case and then stopped with
   KeyError('lattice').
3. The Fourier and 3D panel solvers accepted a symmetric surface whose
   root is off the plane y = 0 (the lattice refuses it).
4. analyze_sweep ignored an explicit n_panels when settings were given.
"""

from __future__ import annotations

import math

import pytest

import ventorum as vt
from ventorum.core.errors import InputError, ValidityError
from ventorum.solvers.factory import make_solver


def _aircraft(y_ref: float = 0.0, y_root: float = 0.0) -> vt.Aircraft:
    wing = vt.LiftingSurface(
        name="W", semi_span=5.0, n_panels=8, position=[0.0, y_root, 0.0],
        sections=[vt.WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  vt.WingSection(y_frac=1.0, chord=1.0, shape="0012")],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=[0.25, y_ref, 0.0])
    ac.compute_reference_values()
    return ac


@pytest.mark.parametrize("solver_type", ["vlm", "linear", "panel3d"])
@pytest.mark.parametrize("use_symmetry", [True, False])
def test_trefftz_yaw_of_a_symmetric_flow_about_an_offset_reference(solver_type, use_symmetry):
    ac = _aircraft(y_ref=1.0)
    cond = vt.FlightCondition(V_inf=30.0, alpha=math.radians(5.0))
    sett = vt.SolverSettings(solver_type=solver_type, n_panels=8, n_chord=8, use_symmetry=use_symmetry,
                             panel_cache=False)
    tot = make_solver(solver_type).solve(ac, cond, sett).totals
    # The symmetric induced drag acts at y = 0: arm -y_ref about the reference.
    assert tot.Cn_trefftz == pytest.approx(-1.0 * tot.CDi / float(ac.b_ref), rel=1e-9)


@pytest.mark.parametrize("use_symmetry", [True, False])
def test_trefftz_yaw_of_the_panel_pressure_kutta_about_an_offset_reference(use_symmetry):
    ac = _aircraft(y_ref=1.0)
    cond = vt.FlightCondition(V_inf=30.0, alpha=math.radians(5.0))
    sett = vt.SolverSettings(solver_type="panel3d", n_panels=8, n_chord=8, use_symmetry=use_symmetry,
                             panel_kutta="pressure", panel_cache=False)
    tot = make_solver("panel3d").solve(ac, cond, sett).totals
    assert tot.Cn_trefftz == pytest.approx(-1.0 * tot.CDi / float(ac.b_ref), rel=1e-6)


def test_ground_helper_refuses_the_panel_solver_before_the_solve():
    with pytest.raises(ValidityError, match="3D panel method in ground effect"):
        vt.analyze_ground_effect(_aircraft(), h=2.0, alpha_deg=4.0, V_inf=30.0, compute_strike_limit=False,
                                 settings=vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=4))


@pytest.mark.parametrize("solver_type", ["fourier", "panel3d"])
def test_symmetric_root_off_the_plane_is_refused(solver_type):
    cond = vt.FlightCondition(V_inf=30.0, alpha=math.radians(4.0))
    with pytest.raises(ValueError, match="is symmetric, but its root is at y = 1 m"):
        make_solver(solver_type).solve(_aircraft(y_root=1.0), cond,
                                       vt.SolverSettings(solver_type=solver_type, n_panels=8, n_chord=4))


def test_sweep_refuses_a_conflicting_panel_count():
    with pytest.raises(InputError, match="n_panels=32 differs from settings.n_panels=4"):
        vt.analyze_sweep(_aircraft(), [0.0, 2.0], V_inf=30.0,
                         settings=vt.SolverSettings(solver_type="vlm", n_panels=4), n_panels=32)
