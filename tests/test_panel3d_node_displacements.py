# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for node displacements in the 3D panel method."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ventorum.agent import call_tool
from ventorum.airfoil import airfoil
from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    LiftingSurface,
    LinearAirfoil,
    NodeDisplacements,
    SolverSettings,
    WingSection,
)
from ventorum.core.errors import InputError
from ventorum.panel3d.mesh import mesh_aircraft, mesh_lifting_surface
from ventorum.solvers.panel3d import PanelMethodSolver
from ventorum.unsteady import time_response
from ventorum.viscous.alpha_correction import solve_viscous


def _test_wing(displacements: NodeDisplacements | None = None) -> LiftingSurface:
    """Return a test lifting surface with optional node displacements."""
    return LiftingSurface(
        name="wing",
        semi_span=2.0,
        sections=[
            WingSection(y_frac=0.0, chord=1.0, shape="0012"),
            WingSection(y_frac=1.0, chord=0.6, shape="0012"),
        ],
        is_symmetric=True,
        node_displacements=displacements,
    )


def _coords() -> np.ndarray:
    """Return unit-chord coordinates of a NACA 0012 section."""
    return airfoil("0012").coords


def _settings() -> SolverSettings:
    """Return test settings with a small mesh count."""
    return SolverSettings(n_panels=4, n_chord=6, panel_backend="numpy")


def _condition() -> FlightCondition:
    """Return a symmetric test flight condition."""
    return FlightCondition(V_inf=30.0, alpha=float(np.radians(3.0)))


def _tip_bend() -> NodeDisplacements:
    """Move both tip nodes up by 0.01 m on the four-strip mesh."""
    delta = np.zeros((5, 3))
    delta[-1, 2] = 0.01
    return NodeDisplacements(le=delta, te=delta.copy())


@pytest.mark.parametrize("le_disp,te_disp", [
    (np.array([[0.0, 0.0, 0.01], [0.0, 0.0, 0.01]]), np.zeros((2, 3))),
    (np.zeros((2, 3)), np.array([[0.0, 0.0, 0.01], [0.0, 0.0, 0.01]])),
    (np.array([[0.01, 0.0, 0.0], [0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0], [0.0, 0.01, 0.0]])),
])
def test_mesh_lifting_surface_refuses_nonzero_node_displacements(le_disp, te_disp):
    """Reject a displacement of either edge and identify the surface."""
    disp = NodeDisplacements(le=le_disp, te=te_disp)
    surf = _test_wing(disp)
    coords = _coords()

    with pytest.raises(InputError, match="wing.*node_displacements") as excinfo:
        mesh_lifting_surface(surf, coords, n_chord=6, n_span=4)

    msg = str(excinfo.value)
    assert "3D panel method does not yet support" in msg
    assert "vortex lattice" in msg


@pytest.mark.parametrize("edge", ["le", "te"])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("delta", [-1e-25, 1e-25])
def test_mesh_refuses_tiny_motion_on_one_edge(edge, axis, delta):
    """Reject a single non-zero displacement component [m] on a valid mesh."""
    disp = NodeDisplacements(le=np.zeros((5, 3)), te=np.zeros((5, 3)))
    getattr(disp, edge)[-1, axis] = delta
    with pytest.raises(InputError, match="wing.*node_displacements"):
        mesh_lifting_surface(_test_wing(disp), _coords(), n_chord=6, n_span=4)


def test_mesh_aircraft_refuses_nonzero_node_displacements():
    """Reject non-zero displacements on any surface of the aircraft."""
    le = np.zeros((3, 3))
    te = np.zeros((3, 3))
    te[1, 2] = 0.02
    disp = NodeDisplacements(le=le, te=te)
    ac = Aircraft(name="plane", surfaces=[_test_wing(disp)])

    with pytest.raises(InputError) as excinfo:
        mesh_aircraft(ac, {"wing": _coords()}, n_chord=6, n_span=4)

    msg = str(excinfo.value)
    assert "3D panel method does not yet support" in msg
    assert "vortex lattice" in msg


def test_factory_refuses_nonzero_node_displacements():
    """Reject non-zero displacements in a single solve."""
    le = np.zeros((3, 3))
    te = np.zeros((3, 3))
    le[2, 0] = 0.01
    disp = NodeDisplacements(le=le, te=te)
    ac = Aircraft(name="plane", surfaces=[_test_wing(disp)])
    solver = PanelMethodSolver()

    with pytest.raises(InputError) as excinfo:
        solver.solve(ac, _condition(), _settings())

    msg = str(excinfo.value)
    assert "3D panel method does not yet support" in msg
    assert "vortex lattice" in msg


def test_factory_solve_sweep_refuses_nonzero_node_displacements():
    """Reject non-zero displacements in a sweep."""
    le = np.zeros((3, 3))
    te = np.zeros((3, 3))
    te[0, 2] = 0.01
    disp = NodeDisplacements(le=le, te=te)
    ac = Aircraft(name="plane", surfaces=[_test_wing(disp)])
    solver = PanelMethodSolver()

    with pytest.raises(InputError) as excinfo:
        solver.solve_sweep(ac, _condition(), _settings(), np.radians([0.0, 2.0]))

    msg = str(excinfo.value)
    assert "3D panel method does not yet support" in msg
    assert "vortex lattice" in msg


def test_mesh_aircraft_names_displaced_second_surface():
    """Check every surface before the mesh builder reads the section coordinates."""
    tail = dataclasses.replace(_test_wing(_tip_bend()), name="tail")
    ac = Aircraft(name="plane", surfaces=[_test_wing(), tail])
    with pytest.raises(InputError, match="tail.*node_displacements"):
        mesh_aircraft(ac, {}, n_chord=6, n_span=4)


def test_unsteady_panel_refuses_node_displacements():
    """Reject a displaced wing before the panel time march."""
    settings = dataclasses.replace(_settings(), solver_type="panel3d")
    with pytest.raises(InputError, match="wing.*node_displacements"):
        time_response(_test_wing(_tip_bend()), _condition(), settings, n_steps=1)


def test_zero_displacements_keep_panel_march():
    """Keep the time grid [s], loads and pressure coefficients [-] unchanged."""
    settings = dataclasses.replace(_settings(), solver_type="panel3d")
    zeros = NodeDisplacements(le=np.zeros((5, 3)), te=np.zeros((5, 3)))
    args = dict(n_steps=1, store="strengths")
    ref = time_response(_test_wing(), _condition(), settings, **args)
    result = time_response(_test_wing(zeros), _condition(), settings, **args)
    for field in ("time", "CL", "CD", "CY", "Cl", "Cm", "Cn", "cp"):
        np.testing.assert_array_equal(getattr(result, field), getattr(ref, field))


def test_viscous_panel_refuses_node_displacements():
    """Reject a displaced wing before the polar correction."""
    with pytest.raises(InputError, match="wing.*node_displacements"):
        solve_viscous(_test_wing(_tip_bend()), _condition(), _settings(), LinearAirfoil(), model="panel3d")


def test_strip_ibl_refuses_node_displacements():
    """Reject a displaced wing before the strip boundary-layer calculation."""
    wing = _test_wing(_tip_bend())
    for section in wing.sections:
        section.shape = airfoil("0012", closed_te=True)
    with pytest.warns(RuntimeWarning, match="experimental"):
        with pytest.raises(InputError, match="wing.*node_displacements"):
            solve_viscous(wing, _condition(), _settings(), None, model="panel3d", coupling="v2_strip_ibl")


@pytest.mark.parametrize("mode,backend", [
    ("one_variable", "numpy"),
    ("moment_only", "numpy"),
    pytest.param("v2_strip_ibl", "numpy", marks=pytest.mark.slow),
    pytest.param("one_variable", "gpu", marks=pytest.mark.gpu),
    pytest.param("moment_only", "gpu", marks=pytest.mark.gpu),
])
def test_zero_displacements_keep_viscous_panel_loads(mode, backend, monkeypatch):
    """Keep the strip frame and loads of a tapered wing with tip twist [rad]."""
    if backend == "gpu":
        from ventorum import gpu

        if not gpu.available() or not gpu.warp_available():
            pytest.skip("The panel solver needs CUDA and Warp.")
        monkeypatch.setattr(gpu, "_device", "gpu")
        monkeypatch.setattr(gpu, "_precision", "float64")

    strip = mode == "v2_strip_ibl"
    shape = airfoil("0012", closed_te=True) if strip else "0012"
    wing = LiftingSurface(name="wing", semi_span=3.0, sections=[
        WingSection(0.0, 1.0, shape=shape),
        WingSection(1.0, 0.65, twist=0.03, shape=shape),
    ])
    settings = SolverSettings(n_panels=4, n_chord=40 if strip else 10, spacing="uniform",
                              panel_backend=backend, panel_cache=False)

    def solve(surface):
        if strip:
            with pytest.warns(RuntimeWarning, match="experimental"):
                return solve_viscous(surface, _condition(), settings, None, model="panel3d",
                                     coupling=mode, xtr=(0.1, 0.1))
        polar = LinearAirfoil(a0=5.0, Cm0=-0.04, Cd0=0.011)
        return solve_viscous(surface, _condition(), settings, polar, model="panel3d", decambering=mode)

    ref = solve(wing)
    zeros = NodeDisplacements(le=np.zeros((5, 3)), te=np.zeros((5, 3)))
    wing.node_displacements = zeros
    result = solve(wing)
    assert wing.node_displacements is zeros
    assert ref.converged and result.converged
    if backend == "gpu":
        assert ref.details["device"] == result.details["device"] == "gpu"
    assert result.totals == ref.totals
    np.testing.assert_array_equal(result.details["cp"], ref.details["cp"])
    np.testing.assert_array_equal(result.spanwise[0].Cm_section, ref.spanwise[0].Cm_section)


@pytest.mark.parametrize("tool", ["panel_analysis", "error_bars", "time_response"])
def test_panel_agent_refuses_node_displacements(tool):
    """Return the input error to the caller of each panel tool path."""
    disp = _tip_bend()
    wing = {"name": "wing", "span_m": 4.0, "chord_m": 1.0,
            "node_displacements": {"le_m": disp.le.tolist(), "te_m": disp.te.tolist()}}
    settings = {"n_chord": 6, "n_panels": 4, "panel_backend": "numpy"}
    args = {
        "panel_analysis": {"settings": settings},
        "error_bars": {"method": "panel3d", "panel_settings": settings},
        "time_response": {"settings": {**settings, "solver": "panel3d"}, "n_steps": 1},
    }
    result = call_tool(tool, {"wing": wing, **args[tool]})
    assert result["status"] == "error"
    assert result["error"]["type"] == "invalid_input"
    assert "wing" in result["error"]["message"]
    assert "node_displacements" in result["error"]["message"]


def test_mesh_builders_accept_all_zero_node_displacements():
    """Mesh builders accept all-zero node displacements with bit-identical output."""
    n_edges = 5
    zeros_disp = NodeDisplacements(
        le=np.zeros((n_edges, 3)),
        te=np.zeros((n_edges, 3)),
        eta=np.linspace(0.0, 1.0, n_edges),
    )
    surf_none = _test_wing(None)
    surf_zero = _test_wing(zeros_disp)
    coords = _coords()

    mesh_none = mesh_lifting_surface(surf_none, coords, n_chord=6, n_span=4)
    mesh_zero = mesh_lifting_surface(surf_zero, coords, n_chord=6, n_span=4)

    assert np.array_equal(mesh_zero.nodes, mesh_none.nodes)
    assert np.array_equal(mesh_zero.panels, mesh_none.panels)
    assert np.array_equal(mesh_zero.component, mesh_none.component)
    assert np.array_equal(mesh_zero.kind, mesh_none.kind)
    assert np.array_equal(mesh_zero.wake_edges, mesh_none.wake_edges)
    assert np.array_equal(mesh_zero.strip, mesh_none.strip)
    assert np.array_equal(mesh_zero.chord_index, mesh_none.chord_index)
    assert np.array_equal(mesh_zero.side, mesh_none.side)
    assert np.array_equal(mesh_zero.node_station, mesh_none.node_station)

    ac_none = Aircraft(name="plane", surfaces=[surf_none])
    ac_zero = Aircraft(name="plane", surfaces=[surf_zero])
    ac_mesh_none = mesh_aircraft(ac_none, {"wing": coords}, n_chord=6, n_span=4)
    ac_mesh_zero = mesh_aircraft(ac_zero, {"wing": coords}, n_chord=6, n_span=4)

    assert np.array_equal(ac_mesh_zero.nodes, ac_mesh_none.nodes)
    assert np.array_equal(ac_mesh_zero.panels, ac_mesh_none.panels)
    assert np.array_equal(ac_mesh_zero.component, ac_mesh_none.component)
    assert np.array_equal(ac_mesh_zero.wake_edges, ac_mesh_none.wake_edges)


def test_factory_accepts_all_zero_node_displacements():
    """PanelMethodSolver accepts all-zero displacements with bit-identical results."""
    n_edges = 5
    zeros_disp = NodeDisplacements(
        le=np.zeros((n_edges, 3)),
        te=np.zeros((n_edges, 3)),
        eta=np.linspace(0.0, 1.0, n_edges),
    )
    ac_none = Aircraft(name="plane", surfaces=[_test_wing(None)])
    ac_zero = Aircraft(name="plane", surfaces=[_test_wing(zeros_disp)])

    solver = PanelMethodSolver()
    st = _settings()
    cond = _condition()

    res_none = solver.solve(ac_none, cond, st)
    res_zero = solver.solve(ac_zero, cond, st)

    for field in ("CL", "CDi", "CY", "Cl", "Cm", "Cn", "CDi_nearfield", "e"):
        val_none = getattr(res_none.totals, field)
        val_zero = getattr(res_zero.totals, field)
        assert np.array_equal(np.asarray(val_zero), np.asarray(val_none)), field

    pa = res_none.details["panel_result"]
    pb = res_zero.details["panel_result"]
    for field in ("cp", "mu", "sigma", "velocity", "mu_w"):
        assert np.array_equal(getattr(pb, field), getattr(pa, field)), field

    assert np.array_equal(res_zero.details["cp"], res_none.details["cp"])
    for s_none, s_zero in zip(res_none.spanwise, res_zero.spanwise, strict=True):
        for f in dataclasses.fields(s_none):
            v_none = getattr(s_none, f.name)
            v_zero = getattr(s_zero, f.name)
            if isinstance(v_none, np.ndarray):
                assert np.array_equal(v_zero, v_none)
            else:
                assert v_zero == v_none
