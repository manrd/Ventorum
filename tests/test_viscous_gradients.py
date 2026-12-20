# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the adjoint gradients of the V1 viscous coupling."""

from __future__ import annotations

import numpy as np
import pytest

import ventorum as vt
from ventorum.core.datatypes import (
    FlightCondition,
    LiftingSurface,
    LinearAirfoil,
    SolverSettings,
    TabulatedAirfoil,
    WingSection,
)
from ventorum.sensitivity.errors import GradientScopeError
from ventorum.viscous.alpha_correction import solve_viscous


def make_wing(aspect_ratio: float = 8.0, chord: float = 1.0) -> LiftingSurface:
    """Return a rectangular wing."""
    return LiftingSurface(
        name="Wing",
        semi_span=0.5 * aspect_ratio * chord,
        sections=[WingSection(y_frac=0.0, chord=chord), WingSection(y_frac=1.0, chord=chord)],
    )


def make_stalling_polar() -> TabulatedAirfoil:
    """Return a synthetic polar that stalls at 10 deg and drops after it."""
    alpha = np.radians(np.linspace(-10.0, 25.0, 141))
    stall = np.radians(10.0)
    cl = np.where(alpha <= stall, 2 * np.pi * alpha, 2 * np.pi * stall - 1.5 * (alpha - stall))
    cd = np.where(alpha <= stall, 0.01 + 0.005 * alpha**2,
                  0.01 + 0.005 * stall**2 + 0.4 * (alpha - stall))
    cm = np.where(alpha <= stall, -0.1 - 0.05 * alpha, -0.1 - 0.05 * stall + 0.2 * (alpha - stall))
    return TabulatedAirfoil(name="StallingPolar", alpha=alpha, Cl_data=cl, Cd_data=cd,
                            Cm_data=cm, Re=1e6)


def make_linear_polar() -> LinearAirfoil:
    """Return a linear polar equal to the thin airfoil."""
    return LinearAirfoil(name="LinearPolar", a0=2 * np.pi, alpha_L0=0.0, Cd0=0.01, Cm0=-0.05)


def vlm_settings(**kwargs: object) -> SolverSettings:
    """Return vortex-lattice settings."""
    return SolverSettings(solver_type="vlm", n_panels=12, n_chord=2, **kwargs)


def test_state_hook_does_not_change_the_result() -> None:
    """The private state hook keeps the result bit-identical and fills the state."""
    wing = make_wing()
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    polar = make_stalling_polar()
    plain = solve_viscous(wing, condition, vlm_settings(), polar, model="vlm")
    state: dict = {}
    hooked = solve_viscous(wing, condition, vlm_settings(), polar, model="vlm", _state=state)
    assert plain.totals.CL == hooked.totals.CL
    assert plain.totals.CD_total == hooked.totals.CD_total
    assert np.array_equal(np.asarray(plain.spanwise[0].Cl), np.asarray(hooked.spanwise[0].Cl))
    for key in ("delta", "m", "D", "a_sec", "alpha0", "alpha0_ta", "cl_offset", "base",
                "scale", "gamma0", "G", "B", "strips", "polars", "lattice",
                "assembly_lattice", "loads_lattice"):
        assert key in state
    assert state["converged"] is True


def test_linear_polar_matches_the_inviscid_gradient() -> None:
    """A linear polar gives the inviscid gradient (the correction is zero)."""
    polar = make_linear_polar()
    wing = LiftingSurface(
        name="Wing", semi_span=4.0,
        sections=[WingSection(y_frac=0.0, chord=1.0, airfoil=polar.clone()),
                  WingSection(y_frac=1.0, chord=1.0, airfoil=polar.clone())])
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(4.0))
    settings = vlm_settings()
    inviscid = vt.gradients(wing, condition, settings, outputs=("CL", "CD", "Cm"), wrt=("alpha",))
    viscous = vt.gradients(wing, condition, settings, outputs=("CL", "CD", "Cm"), wrt=("alpha",),
                          coupling="v1", polars=polar)
    for name in ("CL", "CD", "Cm"):
        a = viscous.jacobian[name]["alpha"]
        b = inviscid.jacobian[name]["alpha"]
        # The inviscid gradient runs in the profile precision (float32 by
        # default) and the viscous one in float64 of the CPU solve.
        assert abs(a - b) <= 1e-5 * max(abs(b), 1.0), (name, a, b)


@pytest.mark.slow
def test_check_gradients_alpha_vlm() -> None:
    """The V1 gradient of the vortex lattice matches finite differences."""
    out = vt.check_gradients(make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                             vlm_settings(), outputs=("CL", "CD", "Cm"), wrt=("alpha",),
                             coupling="v1", polars=make_stalling_polar(), tol=1e-12)
    assert out["pass"], out["reasons"]


@pytest.mark.slow
def test_check_gradients_beta_vlm() -> None:
    """The V1 gradient of a sideslip matches finite differences."""
    out = vt.check_gradients(make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                             vlm_settings(), outputs=("CL", "CY", "Cm"), wrt=("beta",),
                             coupling="v1", polars=make_stalling_polar(), tol=1e-12)
    assert out["pass"], out["reasons"]


@pytest.mark.slow
def test_check_gradients_ground_effect() -> None:
    """The V1 height gradient in ground effect matches finite differences."""
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), h=2.0)
    out = vt.check_gradients(make_wing(), condition, vlm_settings(),
                             outputs=("CL", "CD"), wrt=("h",),
                             coupling="v1", polars=make_stalling_polar(), tol=1e-12)
    assert out["pass"], out["reasons"]


@pytest.mark.slow
def test_check_gradients_lifting_line() -> None:
    """The V1 gradient of the lifting line matches finite differences."""
    settings = SolverSettings(solver_type="linear", n_panels=12, n_chord=2)
    out = vt.check_gradients(make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                             settings, outputs=("CL", "CD", "Cm"), wrt=("alpha",),
                             coupling="v1", polars=make_stalling_polar(), tol=1e-12)
    assert out["pass"], out["reasons"]


def test_table_end_gives_a_one_sided_note() -> None:
    """A strip past the end of its polar is reported as one-sided."""
    alpha = np.radians(np.linspace(-8.0, 8.0, 33))
    polar = TabulatedAirfoil(name="ShortPolar", alpha=alpha, Cl_data=2 * np.pi * alpha,
                             Cd_data=0.01 + 0.005 * alpha**2, Re=1e6)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(9.5))
    result = vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",),
                          wrt=("alpha",), coupling="v1", polars=polar)
    assert any("Table end" in note for note in result.notes)


def test_post_stall_gives_a_branch_note() -> None:
    """A post-stall converged state is reported as a branch."""
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(12.0))
    result = vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",),
                          wrt=("alpha",), coupling="v1", polars=make_stalling_polar())
    assert any("Post-stall" in note or "branch" in note for note in result.notes)


@pytest.mark.parametrize("kwargs, text", [
    ({"decambering": "moment_only"}, "decambering"),
    ({"decambering": "fixed_lift"}, "decambering"),
    ({"decambering": "two_variable"}, "two-variable"),
    ({"wrt": ("nodes",)}, "nodes"),
    ({"wrt": ("controls",)}, "controls"),
    ({"wrt": ("sections",)}, "sections"),
])
def test_refused_inputs(kwargs: dict, text: str) -> None:
    """The inputs of the later stages are refused with a reason."""
    opts = {"outputs": ("CL",), "wrt": ("alpha",), "coupling": "v1",
            "polars": make_stalling_polar()}
    opts.update(kwargs)
    with pytest.raises(GradientScopeError, match=text):
        vt.gradients(make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                     vlm_settings(), **opts)


def test_polars_are_required() -> None:
    """The V1 dispatch needs the section polars."""
    with pytest.raises(ValueError, match="polars"):
        vt.gradients(make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                     vlm_settings(), outputs=("CL",), wrt=("alpha",), coupling="v1")
