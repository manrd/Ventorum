"""Regression checks for gradient solver selection and wake conventions."""

from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.sensitivity.errors import GradientScopeError


@pytest.fixture(autouse=True)
def _float64_cpu():
    device, precision = gpu.get_device(), gpu.get_precision()
    gpu.set_device("cpu")
    gpu.set_precision("float64")
    yield
    gpu.set_device(device)
    gpu.set_precision(precision)


def _wing():
    return vt.LiftingSurface(
        semi_span=5.0,
        sections=[vt.WingSection(y_frac=0.0, chord=2.0), vt.WingSection(y_frac=1.0, chord=1.0)],
    )


def test_neutral_aileron_checks_the_hinge_inside_the_gap(monkeypatch):
    """Check the limiting branch when only the mean turns about a different hinge."""
    from ventorum.geometry.lattice import build_lattice
    from ventorum.sensitivity.topology import _control_join_branches
    from ventorum.solvers import factory

    wing = _wing()
    wing.controls = [vt.ControlSurface("flap", 0.2, 0.55, 0.75, 0.05),
                     vt.ControlSurface("aileron", 0.6, 0.95, 0.4, symmetric=False)]
    ac = vt.Aircraft(surfaces=[wing])
    st = vt.SolverSettings(n_panels=6, n_chord=8)
    lat = build_lattice(ac, st, n_chord=8, chord_spacing=st.chord_spacing)
    field = lat.geom_cache["flap_field"]
    gap = np.flatnonzero((lat.eta > 0.55) & (lat.eta < 0.6)).item()
    assert field["hinge"][gap] == 0.4
    np.testing.assert_array_equal(field["edge_hinge"][gap], [0.75, 0.4])
    assert field["coef"]["aileron"][gap, 0] == 0.0
    assert field["strip_coef"]["aileron"][gap] > 0.0

    builds = []
    original = factory.make_solver

    def counted(solver):
        builds.append(solver)
        return original(solver)

    monkeypatch.setattr(factory, "make_solver", counted)
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    # The trial geometry has the same hinges. It needs no extra solve.
    assert list(_control_join_branches(ac, lat, st, cond)) == []
    assert builds == ["vlm"]


@pytest.mark.parametrize("end,n_panels,n_chord", [(0.55, 6, 8), (0.6, 8, 8)])
def test_auto_solver_resolves_neutral_control_join(end, n_panels, n_chord, monkeypatch):
    import ventorum.solvers.factory as factory

    calls = []
    original = factory.make_solver

    def counted(canonical):
        calls.append(canonical)
        return original(canonical)

    monkeypatch.setattr(factory, "make_solver", counted)
    wing = _wing()
    wing.controls = [vt.ControlSurface(name="flap", eta_start=0.2, eta_end=end, hinge_x_c=0.75,
                                       deflection=np.radians(3.0)),
                     vt.ControlSurface(name="aileron", eta_start=0.6, eta_end=0.95, hinge_x_c=0.4,
                                       deflection=0.0, symmetric=False)]
    settings = vt.SolverSettings(n_panels=n_panels, n_chord=n_chord)
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    kwargs = dict(outputs=("CL", "Cl"), wrt=("controls",), method="reference")
    explicit = vt.gradients(wing, condition, replace(settings, solver_type="vlm"), **kwargs)
    explicit_builds = len(calls)
    calls.clear()
    auto = vt.gradients(wing, condition, settings, **kwargs)
    # The join builds a candidate even when its limiting geometry equals
    # the base geometry and no extra production solve is needed.
    assert explicit_builds > 1
    assert len(calls) == explicit_builds
    assert all(name == "vlm" for name in calls)
    assert auto.n_solves == explicit.n_solves
    for output in ("CL", "Cl"):
        for control in ("flap", "aileron"):
            assert auto.jacobian[output]["controls"][control] == pytest.approx(
                explicit.jacobian[output]["controls"][control], rel=1e-12, abs=1e-14,
            )


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_ground_body_wake_gradient_matches_production_replacement(solver):
    settings = vt.SolverSettings(solver_type=solver, n_panels=4, n_chord=2)
    # The lifting lines need h_min/c >= 1 on the largest chord (2 m here).
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=3.0)
    kwargs = dict(outputs=("CL", "Cm"), wrt=("alpha", "h"), method="reference")
    freestream = vt.gradients(_wing(), condition, settings, **kwargs)
    body = vt.gradients(_wing(), condition, replace(settings, wake_alignment="body"), **kwargs)
    for output in ("CL", "Cm"):
        for variable in ("alpha", "h"):
            assert body.jacobian[output][variable] == pytest.approx(
                freestream.jacobian[output][variable], rel=1e-12, abs=1e-14,
            )


@pytest.mark.parametrize("wrt", [("alpha",), ("nodes",), ("planform",), ("controls",)])
def test_repeated_surface_names_are_refused_before_the_solve(wrt, monkeypatch):
    import ventorum.solvers.factory as factory

    wing = _wing()
    wing.controls = [vt.ControlSurface(name="flap")]
    tail = replace(_wing(), position=np.array([6.0, 0.0, 0.5]))
    ac = vt.Aircraft(surfaces=[wing, tail])
    calls = []
    original = factory.make_solver

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(factory, "make_solver", counted)
    with pytest.raises(GradientScopeError, match="surface names.*unique|repeated surface"):
        vt.gradients(ac, vt.FlightCondition(V_inf=30.0, alpha=0.05), vt.SolverSettings(n_panels=4, n_chord=2),
                     outputs=("CL",), wrt=wrt, method="reference")
    assert not calls
