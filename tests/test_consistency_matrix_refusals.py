"""Check clear method refusals and ground contact across solver entry points."""

import numpy as np
import pytest

import ventorum as vt
from consistency_cases import CONFIGURATIONS, STEADY_SOLVERS, aircraft, condition, settings
from consistency_cases import cpu_float64  # noqa: F401
from ventorum.core.errors import InputError, ValidityError

UNSTEADY_MODES = ("harmonic", "march", "indicial", "flight")
MODES = (*STEADY_SOLVERS, *UNSTEADY_MODES)


def run_mode(mode, ac, cond):
    """Run one public CPU entry point, using a short march for input checks."""
    if mode in STEADY_SOLVERS:
        return vt.analyze(ac, cond, settings(mode))
    if mode == "harmonic":
        return vt.dynamic_derivatives(ac, cond, settings(), k=(0.0,))
    if mode == "march":
        return vt.time_response(ac, cond, settings(), n_steps=1)
    if mode == "indicial":
        return vt.indicial_response(ac, cond, settings(), kind="alpha", s_end=1.0)
    if mode == "flight":
        return vt.free_flight(ac, cond, settings(), mass=10.0, inertia=np.diag([2., 3., 4.]), dofs=(), n_steps=1)
    raise AssertionError(f"Unknown matrix mode: {mode}")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("part", ["wing_touch", "wing_below", "flap", "tail"])
def test_ground_contact_is_refused(mode, configuration, part):
    """Refuse touching or submerged wings, deflected flaps, and lowered tails."""
    if part == "tail" and configuration == "C1":
        pytest.skip("C1 has no horizontal tail.")
    ac = aircraft(configuration, "flap", solver=mode)
    cond = condition(0.5, alpha=0.0)
    if part == "wing_touch":
        ac.surfaces[0].position[2] = -0.5
    elif part == "wing_below":
        ac.surfaces[0].position[2] = -0.6
    elif part == "flap":
        cond = condition(0.05, alpha=0.0)
        ac.set_deflection("flap", 0.5)
    else:
        ac.surfaces[1].position[2] = -0.6
    # Match a diagnostic as well as an exception. An unrelated failure is not a refusal.
    with pytest.raises(ValueError, match="(?i)ground|clearance|touch|below"):
        run_mode(mode, ac, cond)


@pytest.mark.parametrize("mode", UNSTEADY_MODES)
def test_ring_closure_below_ground_is_refused(mode):
    """The trailing-edge ring closure must also stay above the ground [m]."""
    ac = aircraft("C1", "flap")
    ac.set_deflection("flap", 0.2)
    # The flap TE is above h = 0.055 m; its default aft closure is below it.
    cond = condition(0.055, alpha=0.0)
    with pytest.raises(ValueError, match="(?i)ground|clearance|closure"):
        run_mode(mode, ac, cond)


@pytest.mark.parametrize("configuration", ["C2", "C3"])
def test_fourier_refuses_several_surfaces(configuration):
    """The classical single lifting line cannot model interacting surfaces."""
    with pytest.raises(ValidityError, match="(?i)surface|single|one"):
        vt.analyze(aircraft(configuration), condition(), settings("fourier"))


@pytest.mark.parametrize("feature", ["ground", "sideslip", "dihedral", "aileron"])
def test_fourier_refuses_outside_model(feature):
    """Single-wing inputs outside the Fourier model give a clear refusal."""
    ac, cond = aircraft("C1", "multiple", deflection=0.0), condition()
    if feature == "ground":
        cond = condition(0.5)
    elif feature == "sideslip":
        cond = condition(beta=0.02)
    elif feature == "dihedral":
        ac.surfaces[0].dihedral = 0.05
    else:
        ac.set_deflection("aileron", 0.02)
    with pytest.raises(ValueError, match="(?i)fourier|symmetric|ground|dihedral|plan"):
        vt.analyze(ac, cond, settings("fourier"))


@pytest.mark.parametrize("solver", ["linear", "nonlinear", "fourier", "panel3d"])
@pytest.mark.parametrize("mode", UNSTEADY_MODES)
def test_unsteady_refuses_non_vlm_method(solver, mode):
    """The unsteady ring modes refuse the lifting-line and Fourier settings.

    The 3D panel setting has its own time march, indicial response and
    free flight, so only the harmonic mode refuses it.
    """
    if solver == "panel3d" and mode != "harmonic":
        pytest.skip("The 3D panel setting runs this unsteady mode.")
    ac, cond, st = aircraft("C1", solver=solver), condition(), settings(solver)
    with pytest.raises(InputError, match="vlm"):
        if mode == "harmonic":
            vt.dynamic_derivatives(ac, cond, st)
        elif mode == "march":
            vt.time_response(ac, cond, st, n_steps=1)
        elif mode == "indicial":
            vt.indicial_response(ac, cond, st, kind="alpha", s_end=1.0)
        else:
            vt.free_flight(ac, cond, st, mass=10.0, inertia=np.diag([2., 3., 4.]), n_steps=1)


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("height", [0.15, 0.5])
def test_lifting_line_refuses_insufficient_ground_clearance(solver, configuration, height):
    """A clear method limit is required even when no physical ground strike occurs."""
    with pytest.raises(ValidityError, match="h_min/c = 1.0.*vlm"):
        vt.analyze(aircraft(configuration, "multiple"), condition(height), settings(solver))


@pytest.mark.parametrize("mode", ["march", "flight"])
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_moving_control_ground_strike_is_refused(mode, configuration):
    """Check clearance after a control moves, not only at the initial state."""
    ac = aircraft(configuration, "multiple", deflection=0.0)
    controls = {name: (lambda t: 0.0 if t == 0.0 else 0.5) for name in ac.control_names()}
    common = dict(n_steps=2, controls=controls)
    with pytest.raises(ValueError, match="(?i)ground|clearance|below"):
        if mode == "march":
            vt.time_response(ac, condition(0.05, alpha=0.0), settings(), **common)
        else:
            vt.free_flight(ac, condition(0.05, alpha=0.0), settings(), mass=10.0,
                           inertia=np.diag([2., 3., 4.]), dofs=(), **common)


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("height", [None, 2.0])
def test_panel_rate_derivatives_give_actionable_refusal(configuration, height):
    """The rate tool names its supported solvers and the direct panel alternative."""
    with pytest.raises(ValueError, match="supports solver_type.*panel3d") as caught:
        vt.rate_derivatives(aircraft(configuration, "multiple", solver="panel3d"),
                            condition(height), settings("panel3d"))
    assert "FlightCondition" in str(caught.value)
    assert "analyze" in str(caught.value)
