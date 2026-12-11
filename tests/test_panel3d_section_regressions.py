"""Regression checks for panel section geometry and reporting."""

from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.system import freestream_direction, rotation_velocity
from ventorum.airfoil import airfoil
from ventorum.core.errors import InputError
from ventorum.panel3d.mesh import mesh_aircraft, mesh_lifting_surface
from ventorum.solvers import panel3d as factory
from ventorum.viscous.alpha_correction import _PanelCoupling


def _wing():
    return vt.LiftingSurface(
        semi_span=3.0, incidence=np.radians(3.0),
        sections=[vt.WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  vt.WingSection(y_frac=1.0, chord=1.0, shape="0012", twist=np.radians(-2.0))],
    )


@pytest.mark.parametrize("half", [True, False])
@pytest.mark.parametrize("rates", [{}, dict(p=0.2, q=0.3, r=0.1)])
def test_panel_induced_angle_uses_the_strip_frame(half, rates, monkeypatch):
    ac = vt.Aircraft(surfaces=[_wing()])
    ac.compute_reference_values()
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=8, panel_backend="numpy",
                                  panel_cache=False, use_symmetry=half)
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), **rates)
    result = vt.analyze(ac, condition, settings)
    lattice = _PanelCoupling._metadata_lattice(ac, settings)
    points = lattice.qc_mid + 0.5 * lattice.chord[:, None] * lattice.chord_dir
    onset = np.broadcast_to(30.0 * freestream_direction(condition.alpha, condition.beta), points.shape).copy()
    if rates:
        onset += rotation_velocity(condition, points, ac.ref_point)
    geometric = np.arctan2(np.sum(lattice.normal * onset, axis=1),
                            np.sum(lattice.chord_dir * onset, axis=1))
    sw = result.spanwise[0]
    np.testing.assert_allclose(sw.alpha_i + sw.alpha_eff, geometric, atol=1e-12, rtol=0)
    def scalar_strips(solver, results, conditions, maps, meta):
        return [factory._spanwise_reference(solver, r, c, maps, meta)
                for r, c in zip(results, conditions)]

    monkeypatch.setattr(factory, "_spanwise_results_batch", scalar_strips)
    scalar = vt.analyze(ac, condition, settings).spanwise[0]
    np.testing.assert_allclose(scalar.alpha_i, sw.alpha_i, atol=1e-12, rtol=0)


@pytest.mark.parametrize("control", [False, True])
@pytest.mark.parametrize("bad", ["clockwise", "scaled", "shifted", "short_chord"])
def test_panel_mesh_refuses_invalid_section_coordinates(control, bad):
    wing = _wing()
    if control:
        wing.controls = [vt.ControlSurface(name="flap", deflection=0.1)]
    coords = airfoil("2412").coords.copy()
    coords = {"clockwise": coords[::-1], "scaled": 2 * coords, "shifted": coords + [0.2, 0.1],
              "short_chord": 0.5 * coords + [0.5, 0.0]}[bad]
    with pytest.raises(InputError, match="clockwise|unit.chord"):
        mesh_lifting_surface(wing, coords, n_chord=6, n_span=3)
    for section in wing.sections:
        section.shape = coords
    with pytest.raises(InputError, match="clockwise|unit.chord"):
        vt.analyze(wing, alpha_deg=4.0, settings=vt.SolverSettings(
            solver_type="panel3d", n_panels=4, n_chord=6, panel_backend="numpy", panel_cache=False,
        ))


def test_half_mesh_refuses_a_one_sided_surface():
    wing = _wing()
    fin = replace(_wing(), is_symmetric=False, dihedral=np.pi / 2, position=np.array([4.0, 0.0, 0.0]))
    with pytest.raises(InputError, match="half.*symmetric|symmetric.*half"):
        mesh_aircraft(vt.Aircraft(surfaces=[wing, fin]), [airfoil("0012").coords] * 2,
                      n_chord=6, n_span=3, half=True)


def test_trust_span_count_uses_the_actual_proportional_mesh():
    wing = replace(_wing(), semi_span=4.0)
    tail = replace(_wing(), name="Tail", semi_span=1.0, position=np.array([4.0, 0.0, 0.6]))
    ac = vt.Aircraft(surfaces=[wing, tail])
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=8, n_chord=8, min_panels=2,
                                  panel_backend="numpy", panel_cache=False, proportional_panels=True)
    proportional = vt.analyze(ac, alpha_deg=4.0, settings=settings)
    tail.n_panels = len(proportional.spanwise[1].y) // 2
    explicit = vt.analyze(ac, alpha_deg=4.0, settings=replace(settings, proportional_panels=False))
    assert proportional.totals.CL == pytest.approx(explicit.totals.CL, abs=1e-12)
    assert proportional.totals.trust.factors["error_model"] == explicit.totals.trust.factors["error_model"]


def test_pressure_kutta_warning_uses_the_actual_iteration_count(monkeypatch):
    from ventorum.panel3d import solver as module

    original = module.solve_pressure_kutta

    def failed(*args, **kwargs):
        state = original(*args, **kwargs)
        return replace(state, n_iters=2, converged=False)

    monkeypatch.setattr(module, "solve_pressure_kutta", failed)
    with pytest.warns(RuntimeWarning, match="Pressure Kutta did not converge in 2 iterations"):
        vt.analyze(_wing(), alpha_deg=4.0, settings=vt.SolverSettings(
            solver_type="panel3d", n_panels=4, n_chord=6, panel_backend="numpy", panel_cache=False,
            panel_kutta="pressure",
        ))
