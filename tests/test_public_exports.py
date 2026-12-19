"""Check the public Python names and the agent tool names."""

import pytest

import ventorum as vt
from ventorum import agent, solvers
from ventorum.agent.dispatcher import PREFIX, TOOL_FUNCTIONS
from ventorum.core import config, errors
from ventorum.geometry import displacements_from_section_motion, undeformed_nodes
from ventorum.solvers.panel3d import PanelMethodSolver


@pytest.mark.parametrize("module", [vt, agent, solvers])
def test_public_names(module):
    """List each export once and keep implementation names out of star imports."""
    names = set(module.__all__)
    assert len(names) == len(module.__all__)
    assert names <= set(dir(module))
    assert not names.intersection({"np", "annotations"})
    assert not any(name.startswith("_") for name in names)
    namespace = {}
    exec(f"from {module.__name__} import *", namespace)
    assert namespace.keys() - {"__builtins__"} == names
    for name in names:
        assert namespace[name] is getattr(module, name)


def test_top_level_exports():
    """Keep the public functions and classes and their original definitions."""
    expected = {
        "PanelMethodSolver": PanelMethodSolver,
        "VentorumError": errors.VentorumError,
        "InputError": errors.InputError,
        "GroundStrikeError": errors.GroundStrikeError,
        "ValidityError": errors.ValidityError,
        "save_aircraft_to_json": config.save_aircraft_to_json,
        "load_aircraft_from_json": config.load_aircraft_from_json,
        "undeformed_nodes": undeformed_nodes,
        "displacements_from_section_motion": displacements_from_section_motion,
    }
    assert "PanelMethodSolver" in solvers.__all__
    assert solvers.PanelMethodSolver is PanelMethodSolver
    for name, value in expected.items():
        assert name in vt.__all__
        assert getattr(vt, name) is value
    assert {"analyze", "analyze_sweep", "Aircraft", "call_tool", "plot_geometry"} <= set(vt.__all__)
    for name, value in vars(vt).items():
        if not name.startswith("_") and callable(value):
            assert name in vt.__all__


def test_lazy_panel_export(monkeypatch):
    """List the solver in both packages before the first access."""
    for module in (vt, solvers):
        monkeypatch.delitem(vars(module), "PanelMethodSolver", raising=False)
        assert "PanelMethodSolver" in dir(module)
        assert "PanelMethodSolver" not in vars(module)
    assert vt.PanelMethodSolver is PanelMethodSolver
    for module in (vt, solvers):
        assert vars(module)["PanelMethodSolver"] is PanelMethodSolver


def test_lazy_gradient_exports(monkeypatch):
    """List the gradient names before access and resolve them on star import."""
    names = {"gradients", "gradient_vjp", "check_gradients", "GradientResult"}
    for name in names:
        monkeypatch.delitem(vars(vt), name, raising=False)
    assert names <= set(vt.__all__)
    assert names <= set(dir(vt))
    assert names.isdisjoint(vars(vt))
    namespace = {}
    exec("from ventorum import *", namespace)
    for name in names:
        assert namespace[name] is getattr(vt.sensitivity, name)
        assert vars(vt)[name] is namespace[name]


def test_agent_exports_match_dispatcher():
    """Every tool has a short Python name in the agent package."""
    for tool, function in TOOL_FUNCTIONS.items():
        name = tool.removeprefix(PREFIX)
        assert name in agent.__all__
        assert getattr(agent, name) is function
    for name in ("trim", "derivative_matrix", "time_response", "tune_machine", "undeformed_nodes"):
        assert getattr(vt, name) is not getattr(agent, name)
