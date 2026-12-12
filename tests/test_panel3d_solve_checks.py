"""Check the inputs and results of the 3D panel solver."""

from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum.airfoil import airfoil
from ventorum.panel3d import post
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.solver import PanelSolver
from ventorum.solvers.panel3d import PanelMethodSolver


@pytest.fixture
def wing():
    """Return a rectangular wing with a span of 6 m."""
    return vt.LiftingSurface(
        semi_span=3.0,
        sections=[vt.WingSection(0.0, 1.0, shape="0012"), vt.WingSection(1.0, 1.0, shape="0012")],
    )


@pytest.mark.parametrize("cache", [True, False])
def test_ground_normal_at_rounding_boundary(wing, cache):
    """The result must use the configuration of the solve at a bank angle near a rounding tie."""
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.zeros(3))
    fc = vt.FlightCondition(V_inf=30.0, alpha=0.031834658248430674, phi=0.06231134923784425, h=2.0)
    st = vt.SolverSettings(n_panels=5, n_chord=10, panel_cache=cache, panel_backend="numpy")
    solver = PanelMethodSolver()
    result = solver.solve(ac, fc, st)
    neighbour = solver.solve(ac, replace(fc, phi=np.nextafter(fc.phi, 0.0)), st)
    assert result.converged
    assert result.totals.CL == pytest.approx(neighbour.totals.CL, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("field,value", [
    ("n_chord", 2.7), ("n_panels", 4.5), ("use_symmetry", "False"), ("panel_cache", "off"),
    ("panel_scale_root_thickness", 0), ("panel_estimate_mesh_error", "no"), ("panel_wake_length", True),
    ("spacing", None), ("min_panels", 1.5),
])
def test_direct_panel_settings(wing, field, value):
    """The direct solver must refuse invalid settings before it converts them."""
    st = vt.SolverSettings(n_panels=4, n_chord=4, panel_backend="numpy")
    setattr(st, field, value)
    with pytest.raises(vt.InputError, match=field):
        PanelMethodSolver().solve(wing, vt.FlightCondition(), st)


@pytest.mark.parametrize("point", [[np.nan, 0, 0], [0, 0, np.inf], [0, 0], [1e12, 0, 0], [True, 0, 0]])
def test_direct_panel_reference_point(wing, point):
    """Apply the aircraft reference point checks to the explicit point [m]."""
    st = vt.SolverSettings(n_panels=4, n_chord=4, panel_backend="numpy")
    with pytest.raises(vt.InputError, match="ref_point"):
        PanelMethodSolver().solve(wing, vt.FlightCondition(), st, ref_point=point)


@pytest.mark.parametrize("path", ["analyze", "direct", "scipy", "torch"])
def test_one_panel_per_chord_is_singular(wing, path):
    """One chordwise panel makes the two sides of the section coincide."""
    st = vt.SolverSettings(n_panels=4, n_chord=1, panel_backend="numpy")
    if path in ("scipy", "torch"):
        mesh = mesh_lifting_surface(wing, airfoil("0012").coords, n_span=4, n_chord=1)
    with pytest.raises(vt.InputError, match="n_chord"):
        if path == "analyze":
            vt.analyze(wing, vt.FlightCondition(), st, solver="panel3d")
        elif path == "direct":
            PanelMethodSolver().solve(wing, vt.FlightCondition(), st)
        else:
            PanelSolver(mesh, backend="numpy", cpu_lu=path).solve(vt.FlightCondition())


@pytest.mark.parametrize("batch", [False, True])
def test_pressure_coefficients_at_small_reference_force(batch):
    """All six coefficients are independent of a positive density [kg/m^3]."""
    def coefficients(rho):
        cond = vt.FlightCondition(V_inf=30.0, alpha=0.1, beta=0.2, rho=rho)
        normal = np.array([[1.0, 2.0, 2.0]]) / 3.0
        point = np.array([[1.0, 1.0, 0.0]])
        if batch:
            _, speed, density, lift, drag = post._condition_arrays([cond])
            force = -normal * (0.5 * rho * cond.V_inf**2)
            return post._force_coefficients_batch(
                force, np.cross(point, force), speed, density, lift, drag, 1.0, 2.0, 1.0,
            )
        return post.integrate_forces_and_moments(
            np.ones(1), np.ones(1), normal, point, cond, 1.0, 2.0, 1.0,
        )

    normal = coefficients(1.225)
    tiny = coefficients(1e-18)
    zero = coefficients(0.0)
    for name in ("CL", "CY", "CD_pressure", "Cl", "Cm", "Cn"):
        assert np.all(normal[name] != 0)
        np.testing.assert_allclose(tiny[name], normal[name], rtol=1e-12, atol=1e-14)
        assert np.all(zero[name] == 0)


@pytest.mark.parametrize("kinds", [[], ["surface", "tip"]])
def test_gradient_needs_one_kind_per_panel(kinds):
    """An invalid count must not select the fold rule."""
    with pytest.raises(ValueError, match="kinds"):
        post.build_surface_gradient_operator(
            np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]), np.array([[0, 1, 2, 3]]),
            np.array([[0.5, 0.5, 0]]), np.array([[0, 0, 1]]), np.ones(1), kinds=np.asarray(kinds),
        )
