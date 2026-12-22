# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the adjoint gradients of the V1 viscous coupling."""

from __future__ import annotations

import dataclasses
import types
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.polar_table import PolarTable
from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    LiftingSurface,
    LinearAirfoil,
    SolverSettings,
    TabulatedAirfoil,
    WingSection,
)
from ventorum.sensitivity.errors import GradientScopeError
from ventorum.solvers.vlm_settings import VLMSettings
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
    """A linear polar gives the inviscid gradient (the correction is zero).

    Both gradients run in float64, so the comparison is at round-off and not
    at the float32 floor of the inviscid path (the default partials precision).
    """
    from ventorum import gpu

    polar = make_linear_polar()
    wing = LiftingSurface(
        name="Wing", semi_span=4.0,
        sections=[WingSection(y_frac=0.0, chord=1.0, airfoil=polar.clone()),
                  WingSection(y_frac=1.0, chord=1.0, airfoil=polar.clone())])
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(4.0))
    settings = vlm_settings()
    old = gpu.get_precision()
    gpu.set_precision("float64")
    try:
        inviscid = vt.gradients(wing, condition, settings, outputs=("CL", "CD", "Cm"), wrt=("alpha",))
        viscous = vt.gradients(wing, condition, settings, outputs=("CL", "CD", "Cm"), wrt=("alpha",),
                              coupling="v1", polars=polar)
    finally:
        gpu.set_precision(old)
    for name in ("CL", "CD", "Cm"):
        a = viscous.jacobian[name]["alpha"]
        b = inviscid.jacobian[name]["alpha"]
        # The two formulations differ by the V1 coupling terms only, which
        # are zero for a linear polar equal to the section law.
        assert abs(a - b) <= 1e-9 * max(abs(b), 1.0), (name, a, b)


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


@pytest.mark.parametrize("mode", ["moment_only", "fixed_lift"])
def test_decambering_refusal_names_only_one_variable(mode: str) -> None:
    """The refusal message names one_variable only, not the refused two_variable mode."""
    with pytest.raises(GradientScopeError) as info:
        vt.gradients(make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                     vlm_settings(), outputs=("CL",), wrt=("alpha",), coupling="v1",
                     polars=make_stalling_polar(), decambering=mode)
    message = str(info.value)
    assert "one_variable" in message
    assert "two_variable" not in message


def test_viscous_gradients_docstring_refuses_all_three_decambering_modes() -> None:
    """The viscous_gradients docstring lists two_variable with the refused modes."""
    import inspect
    from ventorum.sensitivity.viscous import viscous_gradients

    doc = inspect.getdoc(viscous_gradients) or ""
    start = doc.index("decambering : str")
    paragraph = doc[start:].split("\n\n", 1)[0].replace("\n", " ")
    assert "two_variable" in paragraph
    assert "refused" in paragraph


def test_docs_refuse_two_variable_decambering() -> None:
    """The gradients docstring and the theory page refuse two-variable decambering in this stage."""
    import inspect
    from pathlib import Path

    doc = inspect.getdoc(vt.gradients) or ""
    start = doc.index("Decambering mode of the V1 coupling")
    paragraph = doc[start:].split("\n\n", 1)[0].replace("\n", " ")
    sentences = [s.strip() for s in paragraph.split(".") if "two_variable" in s]
    assert sentences and all("refused" in s for s in sentences), sentences
    page = Path(__file__).resolve().parents[1] / "docs" / "theory" / "gradients.md"
    text = " ".join(page.read_text(encoding="utf-8").split()).replace("`", "")
    assert '"two_variable", "moment_only" and "fixed_lift" are refused' in text


def test_docs_trust_sections_distinguish_v1() -> None:
    """The Trust sections say that the inviscid checks do not apply to the V1 path."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    user = " ".join((root / "docs" / "user" / "how_to_gradients.md").read_text(
        encoding="utf-8").split())
    assert "This section describes the inviscid gradients." in user
    assert "the V1 path checks only the forward output difference" in user
    assert "conditioning of the coupling Jacobian" in user
    theory = " ".join((root / "docs" / "theory" / "gradients.md").read_text(
        encoding="utf-8").split())
    assert "The forward check and the backward-error check below describe the inviscid gradients." in theory
    assert "The V1 viscous coupling path checks only the forward output difference" in theory
    assert "conditioning of the coupling Jacobian" in theory


def test_docs_state_the_float32_comparison_threshold() -> None:
    """The V1 float32 tolerance text names the 0.1 * rtol relative comparison threshold."""
    import inspect
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    phrase = "above the 0.1 * rtol = 1e-4 relative comparison threshold of the 1e-3 float32"
    for name in ("theory/gradients.md", "user/how_to_gradients.md"):
        text = " ".join((root / "docs" / name).read_text(
            encoding="utf-8").split()).replace("`", "")
        assert phrase in text, name
        assert "above the threshold of the 1e-3 float32" not in text, name
    doc = " ".join((inspect.getdoc(vt.check_gradients) or "").split()).replace("``", "")
    assert phrase in doc
    assert "above the threshold of" not in doc


def test_polars_are_required() -> None:
    """The V1 dispatch needs the section polars."""
    with pytest.raises(ValueError, match="polars"):
        vt.gradients(make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                     vlm_settings(), outputs=("CL",), wrt=("alpha",), coupling="v1")


def tapered_swept_wing() -> LiftingSurface:
    """Return a tapered swept wing (AR about 8, 20 deg of leading-edge sweep)."""
    return LiftingSurface(
        name="Wing", semi_span=3.0, sweep_le=np.radians(20.0),
        sections=[WingSection(y_frac=0.0, chord=1.0), WingSection(y_frac=1.0, chord=0.5)],
    )


def make_slope_polar(slope: float = 5.5) -> TabulatedAirfoil:
    """Return a stalling polar whose slope differs from the thin-airfoil section slope."""
    alpha = np.radians(np.linspace(-10.0, 25.0, 141))
    stall = np.radians(10.0)
    cl = np.where(alpha <= stall, slope * alpha, slope * stall - 1.5 * (alpha - stall))
    cd = np.where(alpha <= stall, 0.01 + 0.005 * alpha**2,
                  0.01 + 0.005 * stall**2 + 0.4 * (alpha - stall))
    cm = np.where(alpha <= stall, -0.1 - 0.05 * alpha, -0.1 - 0.05 * stall + 0.2 * (alpha - stall))
    return TabulatedAirfoil(name="SlopePolar", alpha=alpha, Cl_data=cl, Cd_data=cd,
                            Cm_data=cm, Re=1e6)


def output_scalars(result: object, axes: str = "body") -> dict[str, float]:
    """Return the five scalar outputs of one solve."""
    totals = result.totals
    moments = result.moments(axes)
    return {
        "CL": float(totals.CL),
        "CD": float(totals.CD_total if totals.CD_total is not None else totals.CDi),
        "Cm": float(moments["Cm"]),
        "Cl": float(moments["Cl"]),
        "Cn": float(moments["Cn"]),
    }


def assert_close_to_differences(label: str, difference: dict[str, float],
                                adjoint: dict[str, float], outputs: tuple[str, ...],
                                rtol: float = 1e-8) -> None:
    """Assert that each adjoint value matches its central difference.

    The scale is the larger of the two values, with an absolute floor of 1:
    a derivative that vanishes (dCL/dV_inf) is checked as an absolute value.
    """
    for name in outputs:
        fd = difference[name]
        adj = float(adjoint[name])
        scale = max(abs(fd), abs(adj), 1.0)
        assert abs(adj - fd) <= rtol * scale, (label, name, adj, fd)


@pytest.mark.parametrize("solver_type", ["linear", "nonlinear", "fourier"])
def test_lattice_solver_types_map_as_solve_viscous(solver_type: str) -> None:
    """The coupling maps every lattice solver type as solve_viscous does.

    solve_viscous uses the linear lifting line for 'linear', 'nonlinear' and
    'fourier' (the coupling does not use the nonlinear section law), so the
    V1 gradients of the three are the same.
    """
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    base = vt.gradients(make_wing(), condition, SolverSettings(solver_type="linear", n_panels=12),
                        outputs=("CL", "CD"), wrt=("alpha",), coupling="v1",
                        polars=make_stalling_polar())
    other = vt.gradients(make_wing(), condition, SolverSettings(solver_type=solver_type, n_panels=12),
                         outputs=("CL", "CD"), wrt=("alpha",), coupling="v1",
                         polars=make_stalling_polar())
    for name in ("CL", "CD"):
        assert other.jacobian[name]["alpha"] == base.jacobian[name]["alpha"]


def test_panel3d_is_refused() -> None:
    """The 3D panel coupling has no V1 adjoint in this stage."""
    settings = SolverSettings(solver_type="panel3d", n_panels=12, n_chord=2)
    with pytest.raises(GradientScopeError, match="panel"):
        vt.gradients(make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                     settings, outputs=("CL",), wrt=("alpha",), coupling="v1",
                     polars=make_stalling_polar())


def two_solution_polar(rating: str) -> TabulatedAirfoil:
    """Return the stalling polar with a two-solution rating on its linear range."""
    polar = make_stalling_polar()
    degrees = np.degrees(polar.alpha)
    polar.two_solution_rating = np.array(
        [rating if -5.0 <= a <= 20.0 else None for a in degrees], dtype=object)
    return polar


def test_two_solution_flag_gives_a_note() -> None:
    """A lower-level two-solution flag is reported with its rating in the notes."""
    result = vt.gradients(make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                          vlm_settings(), outputs=("CL",), wrt=("alpha",), coupling="v1",
                          polars=two_solution_polar("MODERATE"))
    note = next(n for n in result.notes if "Two-solution" in n)
    assert "MODERATE" in note


def test_unreliable_two_solution_is_refused() -> None:
    """A strip that reads an UNRELIABLE two-solution interval is refused."""
    with pytest.raises(GradientScopeError, match="UNRELIABLE"):
        vt.gradients(make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                     vlm_settings(), outputs=("CL",), wrt=("alpha",), coupling="v1",
                     polars=two_solution_polar("UNRELIABLE"))


def make_polar_table(re_axis: bool = False, height_axis: bool = False) -> PolarTable:
    """Return a polar table, with a varying Reynolds-number and/or height axis."""
    base = make_stalling_polar()
    # Two Reynolds numbers cover the strip Reynolds number of the test wing.
    re = np.array([1.0e6, 1.0e7])
    flap = np.array([0.0])
    h_over_c = np.array([0.5, 6.0]) if height_axis else None
    shape = (re.size, flap.size, base.alpha.size)
    cl = np.broadcast_to(base.Cl_data, shape).copy()
    cd = np.broadcast_to(base.Cd_data, shape).copy()
    cm = np.broadcast_to(base.Cm_data, shape).copy()
    if re_axis:
        # A different polar slope at each Reynolds number.
        cl[1] *= 6.0 / 5.5
    if height_axis:
        cl = np.repeat(cl[:, :, None, :], h_over_c.size, axis=2)
        cd = np.repeat(cd[:, :, None, :], h_over_c.size, axis=2)
        cm = np.repeat(cm[:, :, None, :], h_over_c.size, axis=2)
        cd[:, :, 1] *= 0.7
    return PolarTable(Re=re, flap_deg=flap, alpha_deg=np.degrees(base.alpha), Cl=cl, Cd=cd,
                      Cm=cm, h_over_c=h_over_c)


class _StubPolarSource:
    """Protocol-conforming live polar source whose slope depends on Reynolds number."""

    def polar(self, section: object, Re: float, alphas_deg: object, *, mach: float = 0.0,
              flap: tuple[float, float, float] | None = None, **options: object) -> TabulatedAirfoil:
        """Return a polar with a slope that grows with the Reynolds number."""
        del section, mach, flap, options
        alpha = np.radians(np.asarray(alphas_deg, dtype=float))
        slope = 2.0 * np.pi * (float(Re) / 1.0e6) ** 0.1
        return TabulatedAirfoil(
            name="StubPolar", alpha=alpha, Cl_data=slope * alpha,
            Cd_data=0.01 + 0.005 * alpha**2, Cm_data=-0.1 - 0.05 * alpha, Re=float(Re))


class _StubGroundPolarSource(_StubPolarSource):
    """Live polar source that accepts a ground height."""

    def polar(self, section: object, Re: float, alphas_deg: object, *, mach: float = 0.0,
              flap: tuple[float, float, float] | None = None, height: float | None = None,
              **options: object) -> TabulatedAirfoil:
        """Return the stub polar; the height keyword marks ground-effect support."""
        del height
        return super().polar(section, Re, alphas_deg, mach=mach, flap=flap, **options)


def make_source_wing() -> LiftingSurface:
    """Return a rectangular wing with a shape for the live polar source."""
    return LiftingSurface(
        name="Wing", semi_span=4.0,
        sections=[WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  WingSection(y_frac=1.0, chord=1.0, shape="0012")])


def test_varying_polar_axes() -> None:
    """The table axes that vary with an input are detected."""
    from ventorum.sensitivity.viscous import _varying_polar_axes

    assert _varying_polar_axes(make_stalling_polar()) == (False, False)
    assert _varying_polar_axes(make_polar_table(re_axis=True)) == (True, False)
    # The height table also has two Reynolds numbers (they cover the test wing).
    assert _varying_polar_axes(make_polar_table(height_axis=True)) == (True, True)
    assert _varying_polar_axes({"Wing": [make_polar_table(re_axis=True, height_axis=True)]}) == (True, True)
    # A live polar source runs at the strip Reynolds number; a ground source also at the height.
    source = _StubPolarSource()
    assert _varying_polar_axes(source) == (True, False)
    assert _varying_polar_axes({"Wing": [source]}) == (True, False)
    assert _varying_polar_axes(_StubGroundPolarSource()) == (True, True)


@pytest.mark.parametrize("input_name", ["V_inf", "rho"])
def test_live_polar_source_is_refused_for_reynolds_inputs(input_name: str) -> None:
    """A live polar source changes with the strip Reynolds number, so it refuses V_inf and rho."""
    source = _StubPolarSource()
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    with pytest.raises(GradientScopeError, match="Reynolds"):
        vt.gradients(make_source_wing(), condition, vlm_settings(), outputs=("CL",),
                     wrt=(input_name,), coupling="v1", polars=source)
    result = vt.gradients(make_source_wing(), condition, vlm_settings(), outputs=("CL",),
                          wrt=("alpha",), coupling="v1", polars=source)
    assert np.isfinite(result.jacobian["CL"]["alpha"])
    assert any("live polar sources are refused for V_inf, rho and ground-supported h" in note
               for note in result.notes)


def test_live_ground_polar_source_is_refused_for_height() -> None:
    """A live polar source with ground effect also changes with the height, so it refuses h."""
    source = _StubGroundPolarSource()
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), h=2.0)
    with pytest.raises(GradientScopeError, match="height"):
        vt.gradients(make_source_wing(), condition, vlm_settings(), outputs=("CL",),
                     wrt=("h",), coupling="v1", polars=source)


def height_reading_cases() -> list[tuple[str, object, LiftingSurface]]:
    """Return (label, polars, wing) for a height-axis table and a ground-capable source."""
    return [
        ("table", make_polar_table(height_axis=True), make_wing()),
        ("source", _StubGroundPolarSource(), make_source_wing()),
    ]


@pytest.mark.parametrize("solver_type", ["vlm", "linear"])
@pytest.mark.parametrize("input_name", ["alpha", "reference"])
@pytest.mark.parametrize("label, polars, wing", height_reading_cases(),
                         ids=["height_table", "ground_source"])
def test_height_reading_polar_refuses_ground_plane_inputs(
        label: str, polars: object, wing: LiftingSurface, solver_type: str,
        input_name: str) -> None:
    """In ground effect a height-reading polar refuses alpha and reference.

    The ground-plane normal rotates with alpha and its offset moves with the
    reference point. The VLM section images and the polar read height change
    with those inputs, and the V1 adjoint freezes that dependence: the
    gradient would be wrong by 0.3 to 1.6 percent without a note.
    """
    del label
    settings = SolverSettings(solver_type=solver_type, n_panels=12, n_chord=2)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), h=2.0)
    with pytest.raises(GradientScopeError, match="ground plane") as info:
        vt.gradients(wing, condition, settings, outputs=("CL",), wrt=(input_name,),
                     coupling="v1", polars=polars)
    assert input_name in str(info.value)


@pytest.mark.parametrize("solver_type", ["vlm", "linear"])
@pytest.mark.parametrize("label, polars, wing", height_reading_cases(),
                         ids=["height_table", "ground_source"])
def test_height_reading_polar_keeps_beta_in_ground_effect(
        label: str, polars: object, wing: LiftingSurface, solver_type: str) -> None:
    """Beta stays available in ground effect at zero bank: the ground normal does not depend on beta."""
    del label
    settings = SolverSettings(solver_type=solver_type, n_panels=12, n_chord=2)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), beta=np.radians(2.0), h=2.0)
    result = vt.gradients(wing, condition, settings, outputs=("CL",), wrt=("beta",),
                          coupling="v1", polars=polars)
    assert np.isfinite(result.jacobian["CL"]["beta"])


@pytest.mark.parametrize("solver_type", ["vlm", "linear"])
@pytest.mark.parametrize("label, polars, wing", height_reading_cases(),
                         ids=["height_table", "ground_source"])
def test_height_reading_polar_refuses_beta_with_bank(
        label: str, polars: object, wing: LiftingSurface, solver_type: str) -> None:
    """With a nonzero bank a height-reading polar refuses beta in ground effect.

    The ground-plane normal rotates with beta when the bank angle is not zero,
    so the VLM strip section images and the polar read height depend on beta.
    The V1 adjoint freezes that dependence: the beta gradient would be wrong.
    """
    del label
    settings = SolverSettings(solver_type=solver_type, n_panels=12, n_chord=2)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), beta=np.radians(2.0),
                                phi=np.radians(10.0), h=2.0)
    with pytest.raises(GradientScopeError, match="ground plane") as info:
        vt.gradients(wing, condition, settings, outputs=("CL",), wrt=("beta",),
                     coupling="v1", polars=polars)
    message = str(info.value)
    assert "'beta'" in message
    assert "bank" in message


def test_plain_polar_keeps_beta_at_nonzero_bank() -> None:
    """A polar without a height axis keeps beta at a nonzero bank in ground effect."""
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), beta=np.radians(2.0),
                                h=2.0, phi=np.radians(10.0))
    result = vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",),
                          wrt=("beta",), coupling="v1", polars=make_stalling_polar())
    assert np.isfinite(result.jacobian["CL"]["beta"])


@pytest.mark.parametrize("input_name", ["V_inf", "rho"])
def test_reynolds_varying_table_is_refused(input_name: str) -> None:
    """A polar table that varies with the Reynolds number refuses V_inf and rho."""
    table = make_polar_table(re_axis=True)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    with pytest.raises(GradientScopeError, match="Reynolds"):
        vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",), wrt=(input_name,),
                     coupling="v1", polars=table)
    # The inputs that do not move the table stay available.
    result = vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",),
                          wrt=("alpha",), coupling="v1", polars=table)
    assert np.isfinite(result.jacobian["CL"]["alpha"])


def test_height_varying_table_is_refused() -> None:
    """A polar table with a height axis refuses h in ground effect and keeps beta."""
    table = make_polar_table(height_axis=True)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), h=2.0)
    with pytest.raises(GradientScopeError, match="height"):
        vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",), wrt=("h",),
                     coupling="v1", polars=table)
    for input_name in ("alpha", "reference"):
        with pytest.raises(GradientScopeError, match="ground plane"):
            vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",),
                         wrt=(input_name,), coupling="v1", polars=table)
    result = vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",),
                          wrt=("beta",), coupling="v1", polars=table)
    assert np.isfinite(result.jacobian["CL"]["beta"])


def test_fixed_control_points_with_other_slope_is_refused() -> None:
    """A fixed-control-point VLM gradient with a section slope other than 2 pi is refused.

    The coupling assembles the raw influence matrix (control points at three
    quarters of the panel), while the fixed-point reference model recomputes
    the control points from the section slope (CLAF = a0 / (2 pi)). The two
    matrices differ and the adjoint is wrong by about 10 percent. The call
    refuses the case until the coupling formulation is decided.
    """
    settings = VLMSettings(solver_type="vlm", n_panels=12, n_chord=2,
                           fixed_control_points=True)
    wing = make_wing()
    for section in wing.sections:
        section.airfoil = LinearAirfoil(a0=5.5)
    with pytest.raises(GradientScopeError, match="fixed_control_points"):
        vt.gradients(wing, FlightCondition(V_inf=40.0, alpha=np.radians(5.0)), settings,
                     outputs=("CL", "Cm", "CD"), wrt=("alpha",), coupling="v1",
                     polars=make_slope_polar(), tol=1e-13)


def test_fixed_control_points_refusal_shows_small_deviation() -> None:
    """The fixed-control-point refusal prints the small deviation from 2 pi."""
    settings = VLMSettings(solver_type="vlm", n_panels=12, n_chord=2,
                           fixed_control_points=True)
    wing = make_wing()
    for section in wing.sections:
        section.airfoil = LinearAirfoil(a0=2.0 * np.pi * (1.0 + 1.0e-9))
    with pytest.raises(GradientScopeError, match="fixed_control_points") as info:
        vt.gradients(wing, FlightCondition(V_inf=40.0, alpha=np.radians(5.0)), settings,
                     outputs=("CL",), wrt=("alpha",), coupling="v1",
                     polars=make_slope_polar(), tol=1e-13)
    message = str(info.value)
    assert "from 1 to 1" not in message
    assert "a0/(2 pi) minus 1" in message
    assert "1e-09" in message


def test_fixed_control_points_refusal_states_single_deviation_as_a_value() -> None:
    """One shared slope deviation is printed as one value, not as a range."""
    settings = VLMSettings(solver_type="vlm", n_panels=12, n_chord=2,
                           fixed_control_points=True)
    wing = make_wing()
    for section in wing.sections:
        section.airfoil = LinearAirfoil(a0=2.0 * np.pi * (1.0 + 1.0e-9))
    with pytest.raises(GradientScopeError, match="fixed_control_points") as info:
        vt.gradients(wing, FlightCondition(V_inf=40.0, alpha=np.radians(5.0)), settings,
                     outputs=("CL",), wrt=("alpha",), coupling="v1",
                     polars=make_slope_polar(), tol=1e-13)
    message = str(info.value)
    assert "a0/(2 pi) minus 1 is 1e-09" in message
    assert "from 1e-09 to 1e-09" not in message


@pytest.mark.slow
def test_fixed_control_points_default_slope_matches_central_differences() -> None:
    """Fixed control points with the default 2 pi section slope match central differences."""
    settings = VLMSettings(solver_type="vlm", n_panels=12, n_chord=2,
                           fixed_control_points=True)
    wing = make_wing()
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    polar = make_slope_polar()
    outputs = ("CL", "Cm", "CD")
    gradient = vt.gradients(wing, condition, settings, outputs=outputs, wrt=("alpha",),
                            coupling="v1", polars=polar, tol=1e-13)
    step = 1e-5
    plus = solve_viscous(wing, dataclasses.replace(condition, alpha=condition.alpha + step),
                         settings, polar, model="vlm", tol=1e-13)
    minus = solve_viscous(wing, dataclasses.replace(condition, alpha=condition.alpha - step),
                          settings, polar, model="vlm", tol=1e-13)
    up, down = output_scalars(plus), output_scalars(minus)
    difference = {name: (up[name] - down[name]) / (2.0 * step) for name in outputs}
    adjoint = {name: gradient.jacobian[name]["alpha"] for name in outputs}
    assert_close_to_differences("fixed_control_points", difference, adjoint, outputs)


TWO_PI = 2.0 * np.pi

# Kinds of the fixed-control-point cases (see fixed_point_case).
FIXED_POINT_KINDS = ("rect", "tapered", "swept", "camber", "flap")

# Central-difference steps of the fixed-control-point cases: alpha [rad],
# beta [rad], V_inf [m/s] and h [m].
FIXED_POINT_STEPS = {"alpha": 1e-5, "beta": 1e-5, "V_inf": 1e-3, "h": 2e-5}

# Height of the moment reference point of the ground cases [m]. The chord is
# 1 m or less, so the wing is in strong ground effect.
FIXED_POINT_HEIGHT = 0.8


def slope_polar(slope: float, alpha_l0: float = 0.0) -> TabulatedAirfoil:
    """Return a stalling polar with the lift slope *slope* [1/rad] and the zero-lift angle *alpha_l0* [deg].

    The polar is the polar of :func:`make_slope_polar`, shifted by the
    zero-lift angle, on a grid from -12 deg to 25 deg.
    """
    alpha = np.radians(np.linspace(-12.0, 25.0, 149))
    a = alpha - np.radians(alpha_l0)
    stall = np.radians(10.0)
    cl = np.where(a <= stall, slope * a, slope * stall - 1.5 * (a - stall))
    cd = np.where(a <= stall, 0.01 + 0.005 * a**2, 0.01 + 0.005 * stall**2 + 0.4 * (a - stall))
    cm = np.where(a <= stall, -0.1 - 0.05 * a, -0.1 - 0.05 * stall + 0.2 * (a - stall))
    return TabulatedAirfoil(name="SlopePolar", alpha=alpha, Cl_data=cl, Cd_data=cd, Cm_data=cm,
                            Re=1e6)


def fixed_point_case(kind: str, a0: float) -> tuple[LiftingSurface, TabulatedAirfoil, VLMSettings]:
    """Return (wing, polar, settings) of one case with fixed control points.

    Every section airfoil has the lift slope *a0* [1/rad], and the stalling
    polar has the same slope. The kinds are ``"rect"`` (AR 8), ``"tapered"``
    (semi-span 3 m, taper ratio 0.5), ``"swept"`` (the tapered wing with a
    leading-edge sweep of 20 deg), ``"camber"`` (AR 8 with the NACA 4412 mean
    line, four chordwise panels, and a polar with a zero-lift angle of
    -4 deg), ``"flap"`` (AR 8 with a 6 deg flap from 20 to 60 percent of the
    semi-span, hinge at 75 percent of the chord, four chordwise panels) and
    ``"dihedral"`` (semi-span 4 m, taper ratio 0.6, sweep 10 deg, dihedral
    6 deg, three chordwise panels).
    """
    from ventorum.core.datatypes import ControlSurface

    geometry = {
        "rect": (4.0, 1.0, 1.0, 0.0, 0.0, 2),
        "tapered": (3.0, 1.0, 0.5, 0.0, 0.0, 2),
        "swept": (3.0, 1.0, 0.5, 20.0, 0.0, 2),
        "camber": (4.0, 1.0, 1.0, 0.0, 0.0, 4),
        "flap": (4.0, 1.0, 1.0, 0.0, 0.0, 4),
        "dihedral": (4.0, 1.0, 0.6, 10.0, 6.0, 3),
    }
    semi_span, c_root, c_tip, sweep, dihedral, n_chord = geometry[kind]
    extra = {"shape": "4412"} if kind == "camber" else {}
    sections = [WingSection(y_frac=y, chord=c, airfoil=LinearAirfoil(a0=a0), **extra)
                for y, c in ((0.0, c_root), (1.0, c_tip))]
    wing = LiftingSurface(name="Wing", semi_span=semi_span, sweep_le=np.radians(sweep),
                          dihedral=np.radians(dihedral), sections=sections)
    if kind == "flap":
        wing.controls = [ControlSurface(name="flap", eta_start=0.2, eta_end=0.6, hinge_x_c=0.75,
                                        deflection=np.radians(6.0), symmetric=True)]
    polar = slope_polar(a0, -4.0 if kind == "camber" else 0.0)
    settings = VLMSettings(solver_type="vlm", n_panels=12, n_chord=n_chord,
                           fixed_control_points=True)
    return wing, polar, settings


def fixed_point_inputs(kind: str, h: float | None) -> tuple[str, ...]:
    """Return the inputs of a fixed-control-point case.

    All cases take alpha, the ground cases also h. The cambered case also
    takes V_inf: its lift coefficient does not depend on the speed, so a
    wrong camber offset of the reference copy shows as a nonzero dCL/dV_inf.
    """
    wrt = ("alpha",) if h is None else ("alpha", "h")
    return wrt + (("V_inf",) if kind == "camber" else ())


def central_differences(wing: LiftingSurface, condition: FlightCondition, settings: object,
                        polar: object, wrt: tuple[str, ...],
                        outputs: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """Return the central differences of the outputs of solve_viscous for each input."""
    out: dict[str, dict[str, float]] = {}
    for key in wrt:
        step = FIXED_POINT_STEPS[key]
        x0 = float(getattr(condition, key))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            up = output_scalars(solve_viscous(wing, dataclasses.replace(condition, **{key: x0 + step}),
                                              settings, polar, model="vlm", tol=1e-13))
            down = output_scalars(solve_viscous(wing, dataclasses.replace(condition, **{key: x0 - step}),
                                                settings, polar, model="vlm", tol=1e-13))
        out[key] = {name: (up[name] - down[name]) / (2.0 * step) for name in outputs}
    return out


@pytest.fixture
def bypass_fixed_point_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the refusal of fixed control points with a section slope other than 2 pi.

    The tests of the reference copy use it until the refusal is lifted.
    """
    from ventorum.sensitivity import viscous

    monkeypatch.setattr(viscous, "_refuse_fixed_control_points", lambda lattice: None)


@pytest.mark.slow
@pytest.mark.parametrize("h", [None, FIXED_POINT_HEIGHT], ids=["free_air", "ground"])
@pytest.mark.parametrize("a0", [TWO_PI, 5.5, 4.0], ids=["slope_2pi", "slope_5.5", "slope_4"])
@pytest.mark.parametrize("kind", FIXED_POINT_KINDS)
def test_fixed_control_points_match_central_differences(
        kind: str, a0: float, h: float | None, bypass_fixed_point_refusal: None) -> None:
    """The V1 gradients with fixed control points match central differences of solve_viscous.

    The coupling assembles the influence matrix of the fixed control points
    (three quarters of each panel) without the section slope rows. The
    reference copy must use the same points and no rows for every section
    slope: the control-point shift a0 / (2 pi) gave errors of 9 to 59
    percent for the slopes 5.5 and 4, and a shifted camber line gave a
    nonzero dCL/dV_inf.
    """
    wing, polar, settings = fixed_point_case(kind, a0)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), h=h)
    wrt = fixed_point_inputs(kind, h)
    outputs = ("CL", "CD", "Cm")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gradient = vt.gradients(wing, condition, settings, outputs=outputs, wrt=wrt,
                                coupling="v1", polars=polar, tol=1e-13)
    assert gradient.device == "cpu"
    differences = central_differences(wing, condition, settings, polar, wrt, outputs)
    for key in wrt:
        adjoint = {name: gradient.jacobian[name][key] for name in outputs}
        assert_close_to_differences(f"{kind}:{a0:.4g}:{key}", differences[key], adjoint, outputs)


@pytest.mark.slow
def test_fixed_control_points_sideslip_matches_central_differences(
        bypass_fixed_point_refusal: None) -> None:
    """A sideslip case with fixed control points and slope 5.5 matches central differences.

    The production solve is symmetric, and the sideslip input needs the full
    system, so the gradient call solves again without the fold.
    """
    wing, polar, settings = fixed_point_case("dihedral", 5.5)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), beta=np.radians(3.0))
    wrt = ("alpha", "beta", "V_inf")
    outputs = ("CL", "CD", "Cm", "Cl", "Cn")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gradient = vt.gradients(wing, condition, settings, outputs=outputs, wrt=wrt,
                                coupling="v1", polars=polar, tol=1e-13)
    differences = central_differences(wing, condition, settings, polar, wrt, outputs)
    for key in wrt:
        adjoint = {name: gradient.jacobian[name][key] for name in outputs}
        assert_close_to_differences(f"dihedral:{key}", differences[key], adjoint, outputs)


@pytest.mark.parametrize("h", [None, FIXED_POINT_HEIGHT], ids=["free_air", "ground"])
@pytest.mark.parametrize("a0", [TWO_PI, 5.5], ids=["slope_2pi", "slope_5.5"])
@pytest.mark.parametrize("kind", ["swept", "camber", "flap"])
def test_reference_matrix_equals_the_coupling_matrix(
        kind: str, a0: float, h: float | None, bypass_fixed_point_refusal: None) -> None:
    """The reference copy of the V1 gradient assembles the production coupling matrix.

    The CPU coupling keeps the fixed control points and assembles no section
    slope rows. The matrix of the reference copy must equal it to round-off.
    """
    torch = pytest.importorskip("torch")
    from ventorum.sensitivity.viscous import _prepare_viscous

    wing, polar, settings = fixed_point_case(kind, a0)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), h=h)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prep, state = _prepare_viscous(wing, condition, settings, polar, "body", ("alpha",),
                                       ("CL",), "reference", "one_variable", 50, 1e-13, 1.0)
    production = np.asarray(state["lu_matrix"], dtype=float)
    model = prep["model"]
    n_model = int(model.b["n_unknowns"])
    assert production.shape == (n_model, n_model)
    with torch.no_grad():
        _, matrix, _ = model.forward(prep["t"], torch.zeros(n_model, dtype=torch.float64),
                                     system_only=True)
    difference = np.max(np.abs(matrix.cpu().numpy() - production))
    assert difference <= 1e-13 * np.max(np.abs(production)), difference


def fixed_point_gpu_cases() -> list[tuple[str, float, float | None]]:
    """Return (kind, a0, h) of the GPU cases with fixed control points.

    At a0 = 2 pi the section slope rows are not zero on tapered, swept,
    cambered and flapped strips; the GPU coupling never assembles them.
    """
    return [("tapered", TWO_PI, None), ("swept", TWO_PI, FIXED_POINT_HEIGHT),
            ("camber", TWO_PI, None), ("flap", TWO_PI, None),
            ("tapered", 5.5, FIXED_POINT_HEIGHT), ("camber", 5.5, None)]


def _gpu_ids() -> list[str]:
    return [f"{kind}-{a0:.4g}-{'ground' if h else 'free_air'}" for kind, a0, h in fixed_point_gpu_cases()]


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("kind, a0, h", fixed_point_gpu_cases(), ids=_gpu_ids())
def test_gpu_float64_fixed_control_points_match_central_differences(
        kind: str, a0: float, h: float | None, bypass_fixed_point_refusal: None) -> None:
    """On the GPU in float64 the V1 fixed-point gradients match central differences.

    The GPU coupling uses the raw influence kernels at the fixed control
    points. A reference copy with the section slope rows gave errors of
    2e-4 to 1e-3 at a0 = 2 pi without a refusal.
    """
    from ventorum import gpu

    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    wing, polar, settings = fixed_point_case(kind, a0)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), h=h)
    wrt = fixed_point_inputs(kind, h)
    outputs = ("CL", "CD", "Cm")
    old_dev, old_prec = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        gpu.set_precision("float64")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gradient = vt.gradients(wing, condition, settings, outputs=outputs, wrt=wrt,
                                    coupling="v1", polars=polar, tol=1e-13)
        differences = central_differences(wing, condition, settings, polar, wrt, outputs)
    finally:
        gpu.set_device(old_dev)
        gpu.set_precision(old_prec)
    assert gradient.device == "cuda"
    assert gradient.precision_primal == "float64"
    for key in wrt:
        adjoint = {name: gradient.jacobian[name][key] for name in outputs}
        assert_close_to_differences(f"{kind}:{a0:.4g}:{key}", differences[key], adjoint, outputs)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("kind, a0, h", fixed_point_gpu_cases(), ids=_gpu_ids())
def test_gpu_float32_fixed_control_points_pass_the_float32_gate(
        kind: str, a0: float, h: float | None, bypass_fixed_point_refusal: None) -> None:
    """A float32 GPU production solve gives the CPU float64 V1 gradient at the float32 gate.

    The gate is 1e-3 of the largest component of each output over the
    inputs. The CPU float64 gradient of the same case matches central
    differences to 1e-8 (test_fixed_control_points_match_central_differences).
    """
    from ventorum import gpu

    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    wing, polar, settings = fixed_point_case(kind, a0)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), h=h)
    wrt = fixed_point_inputs(kind, h)
    outputs = ("CL", "CD", "Cm")
    old_dev, old_prec = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        gpu.set_precision("float32")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gradient32 = vt.gradients(wing, condition, settings, outputs=outputs, wrt=wrt,
                                      coupling="v1", polars=polar, tol=1e-13)
        gpu.set_device("cpu")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gradient64 = vt.gradients(wing, condition, settings, outputs=outputs, wrt=wrt,
                                      coupling="v1", polars=polar, tol=1e-13)
    finally:
        gpu.set_device(old_dev)
        gpu.set_precision(old_prec)
    assert gradient32.device == "cuda"
    assert gradient32.precision_primal == "float32"
    assert gradient64.device == "cpu"
    for name in outputs:
        scale = max(abs(float(gradient64.jacobian[name][key])) for key in wrt)
        for key in wrt:
            a32 = float(gradient32.jacobian[name][key])
            a64 = float(gradient64.jacobian[name][key])
            assert abs(a32 - a64) <= 1e-3 * scale, (kind, a0, name, key, a32, a64)


def test_forward_check_limit_follows_the_primal_precision() -> None:
    """The V1 forward check uses 1e-4 for a float32 primal and 1e-8 for float64."""
    torch = pytest.importorskip("torch")
    from ventorum.sensitivity.viscous import _forward_difference

    class _Result:
        def __init__(self, cl: float, cd: float) -> None:
            self.totals = types.SimpleNamespace(CL=cl, CY=0.0, CDi=cd, CDp=0.0, CD_total=cd)

        def moments(self, axes: str) -> dict[str, float]:
            return {"Cl": 0.0, "Cm": 0.0, "Cn": 0.0}

    cl, cd = 0.5, 0.05
    outputs = {"CL": torch.tensor(cl * (1.0 + 5.0e-8), dtype=torch.float64),
               "CD": torch.tensor(cd * (1.0 + 5.0e-8), dtype=torch.float64)}
    prep32 = {"result": _Result(cl, cd), "axes": "body", "precision_primal": "float32"}
    assert _forward_difference(prep32, outputs, ("CL", "CD")) == pytest.approx(5.0e-8, rel=1.0e-3)
    prep64 = {"result": _Result(cl, cd), "axes": "body", "precision_primal": "float64"}
    with pytest.raises(RuntimeError, match="above"):
        _forward_difference(prep64, outputs, ("CL", "CD"))


@pytest.mark.gpu
def test_gpu_float32_primal_keeps_the_v1_gradient_and_names_its_precision() -> None:
    """A float32 GPU production solve keeps the V1 gradient and the note names its precision."""
    from ventorum import gpu

    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    old_dev, old_prec = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        gpu.set_precision("float32")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = vt.gradients(
                make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                vlm_settings(), outputs=("CL", "CD"), wrt=("alpha",), coupling="v1",
                polars=make_stalling_polar())
    finally:
        gpu.set_device(old_dev)
        gpu.set_precision(old_prec)
    assert result.device == "cuda"
    assert result.precision_primal == "float32"
    assert result.precision_gradient == "float64"
    assert result.forward_mismatch <= 1.0e-4
    note = next(n for n in result.notes if "The gradient runs" in n)
    assert "float32" in note and "GPU" in note
    assert np.isfinite(result.jacobian["CL"]["alpha"])


def test_gpu_check_gradients_v1_passes_by_default_is_marked_slow() -> None:
    """The GPU default check takes about 9 s with the GPU visible, so it is marked slow."""
    test = globals()["test_gpu_float32_check_gradients_v1_passes_by_default"]
    marks = [getattr(mark, "name", None) for mark in getattr(test, "pytestmark", [])]
    assert "slow" in marks


@pytest.mark.slow
@pytest.mark.gpu
def test_gpu_float32_check_gradients_v1_passes_by_default() -> None:
    """check_gradients(coupling='v1') passes by default on a float32 GPU production solve.

    The V1 gradient runs in float64, but the finite differences solve the
    coupling in the float32 production precision. The default tolerance must
    follow the production precision, or every component is skipped.
    """
    from ventorum import gpu

    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    old_dev, old_prec = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        gpu.set_precision("float32")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = vt.check_gradients(
                make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                vlm_settings(), outputs=("CL", "CD"), wrt=("alpha",), coupling="v1",
                polars=make_stalling_polar())
    finally:
        gpu.set_device(old_dev)
        gpu.set_precision(old_prec)
    assert out["pass"], out["reasons"]
    assert out["rtol"] == pytest.approx(1e-2)
    assert out["compared"] == 2
    assert out["details"]["CL:alpha"]["mode"] in ("relative", "column")


def test_state_hook_refuses_a_sequence_of_conditions() -> None:
    """The private state hook holds the state of one condition only."""
    conditions = [FlightCondition(V_inf=40.0, alpha=np.radians(3.0)),
                  FlightCondition(V_inf=40.0, alpha=np.radians(6.0))]
    with pytest.raises(ValueError, match="_state"):
        solve_viscous(make_wing(), conditions, vlm_settings(), make_stalling_polar(),
                      model="vlm", _state={})


def test_state_hook_refuses_hysteresis_and_seed() -> None:
    """The state hook holds one unseeded state and refuses hysteresis."""
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    with pytest.raises(ValueError, match="hysteresis"):
        solve_viscous(make_wing(), condition, vlm_settings(), make_stalling_polar(),
                      model="vlm", hysteresis=True, _state={})
    with pytest.raises(ValueError, match="asymmetric_seed"):
        solve_viscous(make_wing(), condition, vlm_settings(asymmetric_seed=0.1),
                      make_stalling_polar(), model="vlm", _state={})


@pytest.mark.parametrize("solver_type", ["vlm", "nonlinear"])
def test_nonzero_asymmetric_seed_is_refused(solver_type: str) -> None:
    """A seeded solve has no adjoint: every gradient entry point refuses the seed."""
    settings = SolverSettings(solver_type=solver_type, n_panels=12, n_chord=2,
                              asymmetric_seed=0.1)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    polar = make_stalling_polar()
    with pytest.raises(GradientScopeError, match="asymmetric_seed"):
        vt.gradients(make_wing(), condition, settings, outputs=("CL",), wrt=("alpha",),
                     coupling="v1", polars=polar)
    with pytest.raises(GradientScopeError, match="asymmetric_seed"):
        vt.gradients(make_wing(), condition, settings, outputs=("CL",), wrt=("alpha",))
    with pytest.raises(GradientScopeError, match="asymmetric_seed"):
        vt.gradient_vjp(make_wing(), condition, settings, seeds={"CL": 1.0}, wrt=("alpha",))
    with pytest.raises(GradientScopeError, match="asymmetric_seed"):
        vt.check_gradients(make_wing(), condition, settings, outputs=("CL",), wrt=("alpha",),
                           coupling="v1", polars=polar)


def test_gradients_have_no_hysteresis_option() -> None:
    """Hysteresis is not a keyword of the gradient functions."""
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    polar = make_stalling_polar()
    with pytest.raises(TypeError, match="hysteresis"):
        vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",), wrt=("alpha",),
                     coupling="v1", polars=polar, hysteresis=True)
    with pytest.raises(TypeError, match="hysteresis"):
        vt.check_gradients(make_wing(), condition, vlm_settings(), outputs=("CL",),
                           wrt=("alpha",), coupling="v1", polars=polar, hysteresis=True)


def test_solve_count_note() -> None:
    """The notes give the real work of one gradient call, not just one solve."""
    result = vt.gradients(make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                          vlm_settings(), outputs=("CL",), wrt=("alpha",), coupling="v1",
                          polars=make_stalling_polar())
    assert result.n_solves == 1
    assert any("lattice build" in note for note in result.notes)


def test_section_difference_indexes_the_height_flag_by_solved_strips() -> None:
    """The section differences read the height flag of the solved strips.

    The state holds the flag of all strips; a folded solve has fewer solved
    strips. Passing the full array to the section functions would read the
    wrong strips.
    """
    from ventorum.sensitivity.viscous import _SectionDifference

    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    settings = vlm_settings()
    state: dict = {}
    solve_viscous(make_wing(), condition, settings, make_stalling_polar(), model="vlm",
                  _state=state)
    prep = {"settings": settings, "condition": condition, "canonical": "vlm",
            "aircraft": Aircraft(name="SingleWing", surfaces=[make_wing()])}
    section_difference = _SectionDifference(prep, state, None)
    expected = np.asarray(state["uses_height"], dtype=bool)[state["strips"]]
    assert np.array_equal(section_difference.uses_height, expected)
    assert section_difference.uses_height.size == state["strips"].size


def test_section_difference_terms_include_a_sec_alpha0_and_alpha0_ta() -> None:
    """_add_section_terms adds the part_a, part_a0 and part_a0ta section differences.

    A height-reading polar table in ground effect gives nonzero height
    differences of a_sec, alpha0 and alpha0_ta on a cambered twisted VLM wing.
    The correction entry must contain each dot product; omitting any of the
    three terms changes the result.
    """
    from ventorum.sensitivity.viscous import (
        _add_section_terms,
        _SectionDifference,
    )

    wing = LiftingSurface(
        name="Wing", semi_span=4.0, sweep_le=np.radians(10.0),
        sections=[
            WingSection(y_frac=0.0, chord=1.0, shape="2412", twist=2.0),
            WingSection(y_frac=1.0, chord=0.5, shape="0012", twist=-2.0),
        ],
    )
    settings = vlm_settings()
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), h=2.0)
    polar = make_polar_table(height_axis=True)
    state: dict = {}
    solve_viscous(wing, condition, settings, polar, model="vlm", tol=1e-13, _state=state)
    prep = {
        "settings": settings, "condition": condition, "canonical": "vlm",
        "aircraft": Aircraft(name="SingleWing", surfaces=[wing]),
    }
    section_difference = _SectionDifference(prep, state, None)
    da, da0, da0ta, _db = section_difference.terms(("h",))[("h", None)]
    assert np.max(np.abs(da)) > 1e-2
    assert np.max(np.abs(da0)) > 1e-6
    assert np.max(np.abs(da0ta)) > 1e-6
    n = da.size
    zero = np.zeros(n)
    part_a = np.linspace(1.0, 2.0, n)
    part_a0 = np.linspace(-3.0, -1.0, n)
    part_a0ta = np.linspace(0.5, 1.5, n)
    empty_b = np.zeros((0, 0))
    for label, pa, pa0, pa0ta in (
            ("part_a", part_a, zero, zero),
            ("part_a0", zero, part_a0, zero),
            ("part_a0ta", zero, zero, part_a0ta)):
        expected = {"part_a": float(np.dot(part_a, da)),
                    "part_a0": float(np.dot(part_a0, da0)),
                    "part_a0ta": float(np.dot(part_a0ta, da0ta))}[label]
        assert abs(expected) > 1e-8, label
        entry: dict = {}
        _add_section_terms(entry, section_difference, ("h",), pa, pa0, pa0ta, empty_b)
        assert entry["h"] == pytest.approx(expected, rel=1e-12, abs=1e-15), label
    entry = {}
    _add_section_terms(entry, section_difference, ("h",), part_a, part_a0, part_a0ta, empty_b)
    expected = (float(np.dot(part_a, da)) + float(np.dot(part_a0, da0))
                + float(np.dot(part_a0ta, da0ta)))
    assert entry["h"] == pytest.approx(expected, rel=1e-12, abs=1e-15)


@pytest.mark.slow
def test_leaf_differences_match_central_differences() -> None:
    """The adjoint matches central differences of solve_viscous with a 5.5 polar.

    The polar slope differs from the section slope, so the central differences
    of the section relation and of the correction column are measurable. A
    cache key without the perturbed value gives zero for every leaf
    difference and errors of 1e-3 to 5e-2.
    """
    aircraft = Aircraft(name="SingleWing", surfaces=[tapered_swept_wing()])
    aircraft.compute_reference_values()
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), beta=np.radians(3.0), h=2.0)
    settings = vlm_settings()
    polar = make_slope_polar()
    outputs = ("CL", "CD", "Cm", "Cl", "Cn")
    gradient = vt.gradients(
        aircraft, condition, settings, outputs=outputs,
        wrt=("alpha", "beta", "V_inf", "h", "reference"), coupling="v1",
        polars=polar, tol=1e-13,
    )

    def solve(ac: Aircraft, cond: FlightCondition) -> dict[str, float]:
        return output_scalars(solve_viscous(ac, cond, settings, polar, model="vlm", tol=1e-13))

    steps = {"alpha": 1e-5, "beta": 1e-5, "V_inf": 1e-3, "h": 2e-5}
    for key, step in steps.items():
        x0 = float(getattr(condition, key))
        plus = solve(aircraft, dataclasses.replace(condition, **{key: x0 + step}))
        minus = solve(aircraft, dataclasses.replace(condition, **{key: x0 - step}))
        difference = {name: (plus[name] - minus[name]) / (2.0 * step) for name in outputs}
        adjoint = {name: gradient.jacobian[name][key] for name in outputs}
        assert_close_to_differences(key, difference, adjoint, outputs)

    ref_point = np.asarray(aircraft.moment_reference(), dtype=float)
    for key in ("S_ref", "b_ref", "c_ref"):
        x0 = float(getattr(aircraft, key))
        step = 1e-5 * abs(x0)

        def at(value: float, k: str = key) -> dict[str, float]:
            ac = aircraft.clone()
            setattr(ac, k, value)
            ac._auto_ref.discard(k)
            return solve(ac, condition)

        plus, minus = at(x0 + step), at(x0 - step)
        difference = {name: (plus[name] - minus[name]) / (2.0 * step) for name in outputs}
        adjoint = {name: gradient.jacobian[name]["reference"][key] for name in outputs}
        assert_close_to_differences(key, difference, adjoint, outputs)
    for k in range(3):
        step = 1e-5 * float(aircraft.c_ref)

        def at_point(value: float, kk: int = k) -> dict[str, float]:
            ac = aircraft.clone()
            point = ref_point.copy()
            point[kk] = value
            ac.ref_point = point
            return solve(ac, condition)

        plus, minus = at_point(ref_point[k] + step), at_point(ref_point[k] - step)
        difference = {name: (plus[name] - minus[name]) / (2.0 * step) for name in outputs}
        adjoint = {name: float(np.asarray(gradient.jacobian[name]["reference"]["ref_point"])
                              .reshape(3)[k]) for name in outputs}
        assert_close_to_differences(f"ref_point[{k}]", difference, adjoint, outputs)

