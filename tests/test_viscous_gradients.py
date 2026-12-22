# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the adjoint gradients of the V1 viscous coupling."""

from __future__ import annotations

import dataclasses
import os
import platform
import types
import warnings

import numpy as np
import pytest

from parity_platform import on_recording_platform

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
                             coupling="v1", polars=make_slope_polar(), tol=1e-12)
    assert out["pass"], out["reasons"]


@pytest.mark.slow
def test_check_gradients_beta_vlm() -> None:
    """The V1 gradient of a sideslip matches finite differences."""
    out = vt.check_gradients(make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                             vlm_settings(), outputs=("CL", "CY", "Cm"), wrt=("beta",),
                             coupling="v1", polars=make_slope_polar(), tol=1e-12)
    assert out["pass"], out["reasons"]


@pytest.mark.slow
def test_check_gradients_ground_effect() -> None:
    """The V1 height gradient in ground effect matches finite differences."""
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), h=2.0)
    out = vt.check_gradients(make_wing(), condition, vlm_settings(),
                             outputs=("CL", "CD"), wrt=("h",),
                             coupling="v1", polars=make_slope_polar(), tol=1e-12)
    assert out["pass"], out["reasons"]


@pytest.mark.slow
def test_check_gradients_lifting_line() -> None:
    """The V1 gradient of the lifting line matches finite differences."""
    settings = SolverSettings(solver_type="linear", n_panels=12, n_chord=2)
    out = vt.check_gradients(make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                             settings, outputs=("CL", "CD", "Cm"), wrt=("alpha",),
                             coupling="v1", polars=make_slope_polar(), tol=1e-12)
    assert out["pass"], out["reasons"]


def test_coupling_gradient_slope_5_5_matches_central_differences() -> None:
    """The default run checks the coupling terms of the V1 adjoint with a slope-5.5 polar.

    The attached slope 2 pi of the slow check tests equals the section slope,
    so the coupling terms nearly vanish and a broken coupling adjoint can pass
    them. This fast test uses the slope 5.5 polar, where the coupling terms are
    measurable, and is not marked slow, so the default test run sees a broken
    coupling adjoint.
    """
    wing = make_wing()
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    settings = vlm_settings()
    polar = make_slope_polar()
    outputs = ("CL", "CD", "Cm")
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
    assert_close_to_differences("slope 5.5", difference, adjoint, outputs)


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


def test_post_stall_note_names_another_close_root_from_a_nearby_cold_solve() -> None:
    """The post-stall note says a nearby cold solve can return another close root."""
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(12.0))
    result = vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",),
                          wrt=("alpha",), coupling="v1", polars=make_stalling_polar())
    note = next(n for n in result.notes if n.startswith("Post-stall"))
    assert "nearby cold solve can return another close root" in note
    assert "need not be differentiable there" in note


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


def test_docs_write_the_rate_onset_with_the_sign_of_the_code() -> None:
    """The V1 text writes the local strip onset with body rates as the code computes it.

    The theory page defines Omega = (-p, q, -r) [rad/s] in the geometry axes and
    the onset U(x) = V_inf d - Omega x (x - x_ref). The V1 sections of both
    pages must write the strip onset with the same sign, and
    ``rotation_velocity`` must give -Omega x (x - x_ref) [m/s].
    """
    from pathlib import Path

    from ventorum.aero.system import rotation_vector, rotation_velocity

    root = Path(__file__).resolve().parents[1]
    formula = "V_inf d(alpha, beta) - Omega x (x_qc - x_ref)"
    for name in ("theory/gradients.md", "user/how_to_gradients.md"):
        text = " ".join((root / "docs" / name).read_text(
            encoding="utf-8").split()).replace("`", "")
        assert formula in text, name
        assert "Omega = (-p, q, -r)" in text, name
        assert "omega x (r_s - r_ref)" not in text, name
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), p=0.8, q=0.4, r=0.3)
    points = np.array([[0.25, 3.0, 0.1], [0.5, -2.0, -0.2]])
    x_ref = np.array([0.3, 0.0, 0.1])
    omega = rotation_vector(condition)
    assert np.array_equal(omega, [-0.8, 0.4, -0.3])
    expected = -np.cross(omega, points - x_ref)
    assert np.allclose(rotation_velocity(condition, points, x_ref), expected, rtol=0.0, atol=1e-15)


def test_polars_are_required() -> None:
    """The V1 dispatch needs the section polars."""
    with pytest.raises(ValueError, match="polars"):
        vt.gradients(make_wing(), FlightCondition(V_inf=40.0, alpha=np.radians(5.0)),
                     vlm_settings(), outputs=("CL",), wrt=("alpha",), coupling="v1")


def test_polars_without_coupling_raise_value_error() -> None:
    """A polar given without a coupling raises a clear ValueError instead of being ignored."""
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    polar = make_stalling_polar()
    with pytest.raises(ValueError, match="polars") as info:
        vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",), wrt=("alpha",),
                     polars=polar)
    message = str(info.value)
    assert "coupling" in message
    assert "ignored" in message
    with pytest.raises(ValueError, match="polars"):
        vt.check_gradients(make_wing(), condition, vlm_settings(), outputs=("CL",),
                           wrt=("alpha",), polars=polar)


@pytest.mark.parametrize("keyword, value", [
    ("decambering", "moment_only"),
    ("max_iter", 10),
    ("tol", 1e-12),
    ("relaxation", 0.5),
])
def test_coupling_settings_without_coupling_raise_value_error(keyword: str, value: object) -> None:
    """A V1 coupling setting other than its default without a coupling raises ValueError.

    The inviscid path does not use decambering, max_iter, tol and
    relaxation, so such a value would be ignored without a message (for
    example tol=1e-12 given to check_gradients as a comparison tolerance).
    """
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    with pytest.raises(ValueError, match=f"'{keyword}'") as info:
        vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",), wrt=("alpha",),
                     **{keyword: value})
    message = str(info.value)
    assert "coupling='v1'" in message
    assert "ignored" in message
    with pytest.raises(ValueError, match=f"'{keyword}'"):
        vt.check_gradients(make_wing(), condition, vlm_settings(), outputs=("CL",),
                           wrt=("alpha",), **{keyword: value})


def test_coupling_settings_without_coupling_are_named_together() -> None:
    """One message names every V1 keyword that a call without a coupling would ignore."""
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    with pytest.raises(ValueError) as info:
        vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",), wrt=("alpha",),
                     polars=make_stalling_polar(), tol=1e-12, relaxation=0.5)
    message = str(info.value)
    for keyword in ("'polars'", "'tol'", "'relaxation'"):
        assert keyword in message
    assert "'max_iter'" not in message and "'decambering'" not in message
    assert "ignored" in message


def test_coupling_settings_at_their_defaults_are_accepted_without_coupling() -> None:
    """The default values of the V1 coupling settings, given explicitly, keep the inviscid call valid."""
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    plain = vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",), wrt=("alpha",))
    explicit = vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",), wrt=("alpha",),
                            decambering="one_variable", max_iter=50, tol=1e-6, relaxation=1.0)
    assert explicit.jacobian["CL"]["alpha"] == plain.jacobian["CL"]["alpha"]


def test_coupling_setting_defaults_agree_with_the_refusal() -> None:
    """gradients and check_gradients have the defaults that the refusal compares with.

    check_gradients passes its V1 settings to gradients, so a default of
    check_gradients that differs from the refused default would make every
    inviscid check raise ValueError.
    """
    import inspect

    from ventorum.sensitivity.adjoint import _V1_SETTING_DEFAULTS

    for function in (vt.gradients, vt.check_gradients):
        parameters = inspect.signature(function).parameters
        for name, default in _V1_SETTING_DEFAULTS.items():
            assert parameters[name].default == default, (function.__name__, name)
        assert parameters["polars"].default is None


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


#: Platform key of the pinned no-rate V1 gradients (see ``tests/parity_platform.py``).
_GRADIENT_PIN_PLATFORM = {
    "platform": "win32", "machine": "amd64", "python": "3.12",
    "numpy": "2.5", "scipy": "1.18", "numba": "0.68",
    "blas": "scipy-openblas 0.3.34.0.0", "isa": "avx2",
}

#: Library and CPU facts of the pinned no-rate V1 gradients that the platform
#: key does not hold:
#:
#: * ``openblas_core``: the kernel set that OpenBLAS selects for the CPU
#:   (``OPENBLAS_CORETYPE`` can force another one). The core type Sandybridge
#:   instead of Haswell changes 10 of the 28 values on this platform.
#: * ``torch``: the PyTorch minor version. The adjoint solves run in PyTorch,
#:   with the MKL build of PyTorch. MKL with SSE4.2 instructions instead of
#:   AVX2 changes 5 of the 28 values on this platform.
#: * ``cpu_vendor``: MKL selects its code path for the CPU, and the pinned
#:   bits come from an Intel CPU. OpenBLAS also selects the core type Haswell
#:   for an AMD Zen 2 CPU, so the core type does not show the vendor.
_GRADIENT_PIN_FACTS = {"openblas_core": "Haswell", "torch": "2.6", "cpu_vendor": "GenuineIntel"}

#: Environment variables that force another MKL code path than the one MKL
#: selects for the CPU. The pinned bits need the selected path.
_MKL_PATH_VARIABLES = ("MKL_ENABLE_INSTRUCTIONS", "MKL_CBWR", "MKL_DEBUG_CPU_TYPE")

#: PyTorch thread counts that give the pinned bits under these conditions.
#: Measured with 1, 2, 3 and 4 threads (the same count for Numba, OpenMP, MKL
#: and OpenBLAS): 2, 3 and 4 threads give the pinned bits, and 1 thread
#: changes four values (see ``GRADIENT_PIN_RTOL``). One Numba thread or one
#: OpenBLAS thread does not change the bits; one PyTorch thread does, also
#: when it is set with ``torch.set_num_threads``.
_GRADIENT_PIN_THREADS = (2, 3, 4)

#: Relative tolerance of the pinned no-rate V1 gradients [-] away from the
#: recording conditions (another platform, other library or CPU facts, or
#: another PyTorch thread count). The measured largest changes against the
#: pinned values are:
#:
#: * 1 PyTorch thread: 3.9e-15 (21 ulp of dCn/dalpha = 1.2e-3, a small
#:   derivative; three other values change by 1 or 2 ulp);
#: * the OpenBLAS core type Sandybridge: 1.8e-15; MKL with SSE4.2
#:   instructions: 7.8e-16;
#: * emulated older CPUs (OpenBLAS core type Sandybridge or Prescott, MKL
#:   with SSE4.2 instructions, Numba for a generic CPU, PyTorch without AVX,
#:   also with the FMA3 paths of the C math library and of NumPy off) with 1,
#:   2 and 4 threads: 2.8e-15 (15 ulp of dCn/dalpha);
#: * a second Windows machine (AMD Zen 2 CPU, another OpenBLAS build,
#:   PyTorch 2.15) with 1, 2 and 4 threads: 5.7e-15 (31 ulp of dCn/dalpha;
#:   8 or 9 values change).
#:
#: Five times the largest measured change is 2.9e-14. All these runs keep
#: the compiler and the C math library of Windows, and the Linux CI runners
#: change them too. Thus the bound has a larger margin: 1e-13, 17 times the
#: largest measured change and the bound of the free-air V2 pins on another
#: platform (``tests/test_strip_ibl.py``). A changed method stays above the
#: bound: a ten times larger step of the section differences (1e-5 instead
#: of 1e-6) changes 10 of the 28 values by 3.0e-14 to 5.5e-11, and 9 of them
#: by more than 1e-13. The four values that are zero by construction (the
#: moment about an axis does not change with the reference coordinate along
#: that axis) are exact zeros in all these runs, so the bound keeps them
#: exact.
GRADIENT_PIN_RTOL = 1e-13


def _gradient_pin_facts() -> dict[str, str]:
    """Return the OpenBLAS core types, the PyTorch minor version and the CPU vendor of this process."""
    import torch
    from threadpoolctl import threadpool_info

    cores = sorted({str(info.get("architecture")) for info in threadpool_info()
                    if info.get("internal_api") == "openblas"})
    processor = platform.processor()
    vendor = next((name for name in ("GenuineIntel", "AuthenticAMD") if name in processor), "other")
    return {"openblas_core": ",".join(cores), "torch": ".".join(torch.__version__.split(".")[:2]),
            "cpu_vendor": vendor}


def _gradient_pin_is_exact() -> bool:
    """Return True under the recording conditions of the pinned no-rate V1 gradients."""
    import torch

    return (on_recording_platform(_GRADIENT_PIN_PLATFORM)
            and _gradient_pin_facts() == _GRADIENT_PIN_FACTS
            and not any(os.environ.get(name) for name in _MKL_PATH_VARIABLES)
            and torch.get_num_threads() in _GRADIENT_PIN_THREADS)


def test_v1_gradients_without_rates_stay_bit_identical() -> None:
    """Pin the V1 gradients without body rates to the base commit.

    The reference-point term of the correction column is added only with body
    rates, and the Reynolds refusal for alpha, beta and the reference point
    applies only with body rates. The no-rate gradients, in free air and in
    ground effect, and a Reynolds-varying table without rates must stay the
    same.

    The values are the same bits under the recording conditions: the platform
    key ``_GRADIENT_PIN_PLATFORM``, the library and CPU facts
    ``_GRADIENT_PIN_FACTS`` and a PyTorch thread count in
    ``_GRADIENT_PIN_THREADS``. Elsewhere the last bits change with the CPU,
    the libraries and the thread count, and the values must agree to the
    measured bound ``GRADIENT_PIN_RTOL``.
    """
    from ventorum import gpu

    exact = _gradient_pin_is_exact()

    def check(got: object, want: float) -> None:
        value = float(got)
        if exact:
            assert value == want, (value, want)
        else:
            assert value == pytest.approx(want, rel=GRADIENT_PIN_RTOL, abs=0.0), (value, want)

    old_dev, old_prec = gpu.get_device(), gpu.get_precision()
    gpu.set_device("cpu")
    gpu.set_precision("float64")
    try:
        wing = make_wing()
        aircraft = Aircraft(name="AC", surfaces=[wing], ref_point=np.array([0.3, 0.0, 0.1]))
        aircraft.compute_reference_values()
        condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), beta=np.radians(2.0))
        polar = make_slope_polar()
        outputs = ("CL", "CD", "Cm", "Cl", "Cn")
        g = vt.gradients(aircraft, condition, vlm_settings(), outputs=outputs,
                         wrt=("alpha", "beta", "V_inf", "rho", "reference"), coupling="v1",
                         polars=polar, tol=1e-13)
        check(g.jacobian["CL"]["alpha"], 4.1147749806121094)
        check(g.jacobian["CL"]["beta"], -0.025670791154930254)
        check(g.jacobian["Cm"]["alpha"], 0.24955637445589682)
        check(g.jacobian["Cl"]["beta"], -0.009745238491251251)
        check(g.jacobian["Cn"]["alpha"], 0.0011692672088692883)
        ref = g.jacobian["Cm"]["reference"]
        check(ref["S_ref"], 0.010191085882896252)
        check(ref["c_ref"], 0.08152868706317001)
        for got, want in zip(ref["ref_point"], [0.3597340917407833, 0.0, 0.016058234299912495],
                             strict=True):
            check(got, want)

        llt = SolverSettings(solver_type="linear", n_panels=12)
        l = vt.gradients(aircraft, condition, llt, outputs=outputs,
                         wrt=("alpha", "beta", "reference"), coupling="v1",
                         polars=polar, tol=1e-13)
        check(l.jacobian["CL"]["alpha"], 4.09679250633546)
        check(l.jacobian["CL"]["beta"], -0.016786985489929476)
        lref = l.jacobian["Cm"]["reference"]
        check(lref["S_ref"], 0.010460334444225904)
        check(lref["c_ref"], 0.08368267555380723)
        for got, want in zip(lref["ref_point"], [0.3583458371758043, 0.0, 0.015993123410028433],
                             strict=True):
            check(got, want)

        ground = dataclasses.replace(condition, h=2.0)
        gl = vt.gradients(aircraft, ground, llt, outputs=outputs,
                          wrt=("alpha", "beta", "V_inf", "rho", "h", "reference"), coupling="v1",
                          polars=polar, tol=1e-13)
        check(gl.jacobian["CL"]["alpha"], 4.22618062257364)
        check(gl.jacobian["CL"]["h"], -0.010207251185235437)
        glref = gl.jacobian["Cm"]["reference"]
        check(glref["S_ref"], 0.010359956014402164)
        for got, want in zip(glref["ref_point"], [0.37315273759489104, 0.0, 0.018672550113371784],
                             strict=True):
            check(got, want)

        table = make_polar_table(re_axis=True)
        t = vt.gradients(aircraft, condition, vlm_settings(), outputs=outputs,
                         wrt=("alpha", "beta", "reference"), coupling="v1",
                         polars=table, tol=1e-13)
        check(t.jacobian["CL"]["alpha"], 4.691043746124897)
        check(t.jacobian["Cl"]["beta"], -0.011483846274124496)
        tref = t.jacobian["Cl"]["reference"]
        for got, want in zip(tref["ref_point"], [0.0, 0.05130698599547497, 4.935585214495958e-05],
                             strict=True):
            check(got, want)
    finally:
        gpu.set_device(old_dev)
        gpu.set_precision(old_prec)


@pytest.mark.parametrize(
    "label, settings, condition, slope, model",
    [
        ("vlm_free", vlm_settings(),
         FlightCondition(V_inf=40.0, alpha=np.radians(6.0), q=0.5), 5.5, "vlm"),
        ("vlm_ground", vlm_settings(),
         FlightCondition(V_inf=40.0, alpha=np.radians(6.0), beta=np.radians(2.0),
                         p=0.8, r=0.4, h=2.0), 5.5, "vlm"),
        ("llt_free", SolverSettings(solver_type="linear", n_panels=12),
         FlightCondition(V_inf=40.0, alpha=np.radians(6.0), beta=np.radians(2.0),
                         p=0.8, q=0.4, r=0.3), 5.5, "llt"),
        ("llt_ground", SolverSettings(solver_type="linear", n_panels=12),
         FlightCondition(V_inf=40.0, alpha=np.radians(6.0), beta=np.radians(2.0),
                         p=1.0, r=0.5, h=2.0), 4.0, "llt"),
        # p, q and r together, for both models in free air and in ground effect.
        ("vlm_free_pqr", SolverSettings(solver_type="vlm", n_panels=12, n_chord=2),
         FlightCondition(V_inf=40.0, alpha=np.radians(6.0), beta=np.radians(2.0),
                         p=1.0, q=0.5, r=0.5), 5.5, "vlm"),
        ("vlm_ground_pqr", SolverSettings(solver_type="vlm", n_panels=12, n_chord=2),
         FlightCondition(V_inf=40.0, alpha=np.radians(6.0), beta=np.radians(2.0),
                         p=1.0, q=0.5, r=0.5, h=2.0), 5.5, "vlm"),
        ("llt_free_pqr", SolverSettings(solver_type="linear", n_panels=12, n_chord=2),
         FlightCondition(V_inf=40.0, alpha=np.radians(6.0), beta=np.radians(2.0),
                         p=1.0, q=0.5, r=0.5), 5.5, "llt"),
        ("llt_ground_pqr", SolverSettings(solver_type="linear", n_panels=12, n_chord=2),
         FlightCondition(V_inf=40.0, alpha=np.radians(6.0), beta=np.radians(2.0),
                         p=1.0, q=0.5, r=0.5, h=2.0), 5.5, "llt"),
    ],
    ids=["vlm_free", "vlm_ground", "llt_free", "llt_ground",
         "vlm_free_pqr", "vlm_ground_pqr", "llt_free_pqr", "llt_ground_pqr"],
)
def test_reference_point_gradients_with_body_rates_match_central_differences(
        label: str, settings: SolverSettings, condition: FlightCondition, slope: float,
        model: str) -> None:
    """With body rates the reference-point gradient includes the rotation centre of B.

    The local onset of each strip is V_inf d(alpha, beta) - Omega x (x_qc - x_ref)
    at its quarter-chord point x_qc, with Omega = (-p, q, -r) [rad/s] in the
    geometry axes, so it changes with the moment reference point x_ref. The
    correction column B is linear in that onset, so its dependence on the
    reference point enters the coupling adjoint as a new central-difference
    term. Without it dCL/dref_point_z is 9 percent wrong for the vortex
    lattice and 1.7 to 2.4 percent for the lifting line in ground effect
    (slope other than 2 pi). The cases cover the vortex lattice and the
    lifting line, in free air and in ground effect, with q alone, p and r
    together, and p, q and r together. Central differences of solve_viscous
    (step 1e-5 c_ref) check the five outputs at 1e-8 in float64.
    """
    from ventorum import gpu

    old_dev, old_prec = gpu.get_device(), gpu.get_precision()
    gpu.set_device("cpu")
    gpu.set_precision("float64")
    try:
        wing = make_wing()
        aircraft = Aircraft(name="SingleWing", surfaces=[wing])
        aircraft.compute_reference_values()
        polar = make_slope_polar(slope)
        outputs = ("CL", "CD", "Cm", "Cl", "Cn")
        gradient = vt.gradients(aircraft, condition, settings, outputs=outputs,
                                wrt=("reference",), coupling="v1", polars=polar, tol=1e-13)
        ref_point = np.asarray(aircraft.moment_reference(), dtype=float)
        step = 1e-5 * float(aircraft.c_ref)
        for k in range(3):
            def solve_at(value: float, kk: int = k) -> dict[str, float]:
                ac = aircraft.clone()
                point = ref_point.copy()
                point[kk] = value
                ac.ref_point = point
                return output_scalars(solve_viscous(ac, condition, settings, polar,
                                                    model=model, tol=1e-13))

            plus = solve_at(ref_point[k] + step)
            minus = solve_at(ref_point[k] - step)
            for name in outputs:
                fd = (plus[name] - minus[name]) / (2.0 * step)
                adj = float(np.asarray(
                    gradient.jacobian[name]["reference"]["ref_point"]).reshape(3)[k])
                scale = max(abs(fd), abs(adj), 1e-3)
                assert abs(adj - fd) <= 1e-8 * scale, (label, k, name, adj, fd)
    finally:
        gpu.set_device(old_dev)
        gpu.set_precision(old_prec)


@pytest.mark.parametrize("solver_type", ["vlm", "linear"])
@pytest.mark.parametrize("polars_kind", ["table", "source"])
@pytest.mark.parametrize("input_name", ["alpha", "beta", "reference"])
def test_reynolds_varying_polar_with_body_rates_refuses_alpha_beta_reference(
        solver_type: str, polars_kind: str, input_name: str) -> None:
    """With body rates a Reynolds-varying polar refuses alpha, beta and reference.

    The strip Reynolds number uses the local onset speed
    |V_inf d(alpha, beta) - Omega x (x_qc - x_ref)| at the quarter-chord point
    x_qc of the strip, with Omega = (-p, q, -r) [rad/s] in the geometry axes.
    It depends on alpha, beta and the moment reference point x_ref. The V1
    adjoint freezes the polar selection at the converged state, so the
    gradient would miss that dependence.
    """
    if polars_kind == "table":
        polars = make_polar_table(re_axis=True)
        wing = make_wing()
    else:
        polars = _StubPolarSource()
        wing = make_source_wing()
    settings = vlm_settings() if solver_type == "vlm" else SolverSettings(
        solver_type="linear", n_panels=12)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(6.0), beta=np.radians(2.0),
                                p=1.0)
    with pytest.raises(GradientScopeError, match="Reynolds") as info:
        vt.gradients(wing, condition, settings, outputs=("CL",), wrt=(input_name,),
                     coupling="v1", polars=polars)
    message = str(info.value)
    assert input_name in message
    assert "body rates" in message
    assert "local onset speed" in message


@pytest.mark.parametrize("solver_type", ["vlm", "linear"])
@pytest.mark.parametrize("rates", [
    {"p": 1.0}, {"q": 0.5}, {"r": 0.5}, {"p": 1.0, "q": 0.5, "r": 0.5}],
    ids=["p", "q", "r", "p_q_r"])
def test_reynolds_varying_polar_with_body_rates_refuses_all_three_inputs_together(
        solver_type: str, rates: dict) -> None:
    """Each body rate triggers the refusal for alpha, beta and reference together."""
    settings = vlm_settings() if solver_type == "vlm" else SolverSettings(
        solver_type="linear", n_panels=12)
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(6.0), beta=np.radians(2.0),
                                **rates)
    with pytest.raises(GradientScopeError, match="Reynolds") as info:
        vt.gradients(make_wing(), condition, settings, outputs=("CL",),
                     wrt=("alpha", "beta", "reference"), coupling="v1",
                     polars=make_polar_table(re_axis=True))
    message = str(info.value)
    for name in ("alpha", "beta", "reference"):
        assert repr(name) in message


def test_reynolds_varying_polar_without_rates_keeps_alpha_beta_reference() -> None:
    """Without body rates the three inputs stay available; only V_inf and rho are refused."""
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(6.0), beta=np.radians(2.0))
    result = vt.gradients(make_wing(), condition, vlm_settings(), outputs=("CL",),
                          wrt=("alpha", "beta", "reference"), coupling="v1",
                          polars=make_polar_table(re_axis=True), tol=1e-13)
    assert np.isfinite(result.jacobian["CL"]["alpha"])
    assert np.isfinite(result.jacobian["CL"]["beta"])
    assert np.all(np.isfinite(result.jacobian["CL"]["reference"]["ref_point"]))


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


@pytest.mark.gpu
def test_gpu_float32_primal_keeps_the_section_differences_in_float64_on_the_host(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The section differences of the V1 gradient stay NumPy float64 arrays on the host.

    The gradient pages say that the central differences of the section
    relation and of the correction column B run in NumPy float64 on the host,
    also when the production solve runs in float32 on the GPU. Every
    evaluation of a float32 GPU case (all inputs, with a pitch rate for the
    reference-point term of B) must give NumPy float64 arrays.
    """
    from ventorum import gpu
    from ventorum.sensitivity import viscous

    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    seen: list[tuple] = []
    evaluate = viscous._SectionDifference.evaluate

    def recording(self: object, key: tuple, value: float,
                  need: tuple[str, ...] = ("section", "B")) -> tuple:
        out = evaluate(self, key, value, need)
        seen.append((key, need, out))
        return out

    monkeypatch.setattr(viscous._SectionDifference, "evaluate", recording)
    aircraft = Aircraft(name="AC", surfaces=[make_wing()], ref_point=np.array([0.3, 0.0, 0.1]))
    aircraft.compute_reference_values()
    condition = FlightCondition(V_inf=40.0, alpha=np.radians(5.0), beta=np.radians(2.0),
                                q=0.4, h=3.0)
    old_dev, old_prec = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        gpu.set_precision("float32")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = vt.gradients(
                aircraft, condition, vlm_settings(), outputs=("CL", "Cm"),
                wrt=("alpha", "beta", "V_inf", "h", "reference"), coupling="v1",
                polars=make_slope_polar(), tol=1e-7)
    finally:
        gpu.set_device(old_dev)
        gpu.set_precision(old_prec)
    assert result.device == "cuda"
    assert result.precision_primal == "float32"
    assert {key[0] for key, _, _ in seen} == {"alpha", "beta", "V_inf", "h", "reference"}
    for key, need, out in seen:
        for array in out:
            assert type(array) is np.ndarray and array.dtype == np.float64, (key, need, type(array))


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

