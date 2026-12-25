# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the scale of the two backward-error checks (inviscid and V1 gradients) in ground effect.

In ground effect an entry of the influence matrix is the sum of the influence
of the lattice (the wing part) and of its ground image (the image part). Very
near the ground the two parts almost cancel. The float32 error of an entry has
the size of the parts, so the scale of a check is the sum of the magnitudes of
the parts. A wrong reference copy is still refused.

A surface without load beside a loaded one has rows with a very small scale.
The elimination with partial pivoting is stable for the system, not for each
row, so the scale of a row has a floor relative to the largest scale.

The CPU tests make a float32 production state: they round both parts of the
matrix as a float32 solve does, and solve this system in float64.
"""

from __future__ import annotations

import contextlib
import dataclasses
import re
import warnings
from collections.abc import Callable, Iterator

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.bodies import SlenderBody
from ventorum.core.datatypes import (
    Aircraft,
    ControlSurface,
    FlightCondition,
    LiftingSurface,
    LinearAirfoil,
    SolverSettings,
    TabulatedAirfoil,
    WingSection,
)
from ventorum.sensitivity import adjoint, viscous
from ventorum.sensitivity.errors import GradientScopeError
from ventorum.solvers.vlm_settings import VLMSettings

torch = pytest.importorskip("torch")

#: Unit round-off of float32 [-].
U = 2.0**-24
#: Round-off floor of the check of a float32 production state [-].
FLOOR = 32.0 * U


@contextlib.contextmanager
def device(name: str, precision: str) -> Iterator[None]:
    """Select the device and the precision; restore the stored settings at the end."""
    old = gpu.get_device(), gpu._precision
    try:
        gpu.set_device(name)
        gpu.set_precision(precision)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        gpu.set_device(old[0])
        gpu.set_precision(old[1])


def wing(taper: float = 0.7, sweep_deg: float = 0.0, a0: float = 5.5) -> LiftingSurface:
    """Return a wing with a semi-span of 3.5 m and a root chord of 1 m."""
    return LiftingSurface(name="Wing", semi_span=3.5, sweep_le=float(np.radians(sweep_deg)), sections=[
        WingSection(y_frac=y, chord=chord, airfoil=LinearAirfoil(a0=a0)) for y, chord in ((0.0, 1.0), (1.0, taper))])


def flight(alpha_deg: float, h: float | None, beta_deg: float = 0.0) -> FlightCondition:
    """Return a flight condition; the height *h* of the reference point is in m."""
    return FlightCondition(V_inf=37.0, alpha=float(np.radians(alpha_deg)), beta=float(np.radians(beta_deg)), h=h)


def lattice(n_panels: int, n_chord: int, fixed: bool = False) -> VLMSettings:
    """Return the settings of a vortex lattice (panels per semi-span, chordwise rows)."""
    return VLMSettings(solver_type="vlm", n_panels=n_panels, n_chord=n_chord, fixed_control_points=fixed)


def polar() -> TabulatedAirfoil:
    """Return an attached section polar with the slope 5.1 per rad."""
    alpha = np.radians(np.linspace(-14.0, 14.0, 57))
    return TabulatedAirfoil(name="Polar", alpha=alpha, Cl_data=5.1 * alpha, Cd_data=0.01 + 0.005 * alpha**2,
                            Cm_data=-0.1 - 0.05 * alpha, Re=1e6)


#: Correct states very near the ground: (geometry, condition, settings). The former scale |A| gives more than 32 u.
NEAR_GROUND = {
    "h/c 0.02, 10 x 4": (wing(), flight(1.0, 0.02), lattice(10, 4)),
    "h/c 0.03, 6 x 2": (wing(), flight(1.0, 0.03), lattice(6, 2)),
    "h/c 0.02, 24 x 8": (wing(), flight(1.0, 0.02), lattice(24, 8)),
    "h/c 0.02, fixed points": (wing(1.0), flight(1.0, 0.02), lattice(6, 2, True)),
    "h/c 0.02, sideslip": (wing(), flight(1.0, 0.02, beta_deg=2.0), lattice(8, 4)),
}


def float32_matrix(parts: tuple) -> object:
    """Return the matrix that a float32 kernel makes from the wing part and the image part.

    Each part gets a relative error of at most 4 u, as the kernels of the GPU
    have, and the two parts are added in float32.
    """
    rng = np.random.default_rng(7)
    out = []
    for part in parts:
        error = torch.as_tensor(rng.uniform(-4.0 * U, 4.0 * U, tuple(part.shape)))
        out.append((part * (1.0 + error)).to(torch.float32))
    return (out[0] + out[1]).to(torch.float64)


def inviscid_case(name: str) -> tuple[dict, tuple]:
    """Return (prepared case, (wing part, image part, right-hand side)) of an inviscid case in float64 on the CPU."""
    geometry, condition, settings = NEAR_GROUND[name]
    with device("cpu", "float64"):
        prep = adjoint._prepare_case(geometry, condition, settings, "body", ("alpha",), ("CL",))
        matrix, rhs, _ = adjoint.float64_check_system(prep)
        free = dict(prep, condition=dataclasses.replace(prep["condition"], h=None))
        part = adjoint.float64_check_system(free)[0]
    return prep, (part, matrix - part, rhs)


def float32_state(prep: dict, parts: tuple) -> dict:
    """Return the prepared case with the state of a float32 production solve."""
    state = torch.linalg.solve(float32_matrix(parts[:2]), parts[2])
    return dict(prep, g_unknown=state.numpy(), precision_primal="float32")


def v1_case(name: str, single: bool = True) -> tuple[dict, dict]:
    """Return (prep, state) of the V1 gradient; with *single* the lattice solve has the float32 matrix."""
    geometry, condition, settings = NEAR_GROUND[name]
    with device("cpu", "float64"):
        prep, state = viscous._prepare_viscous(geometry, condition, settings, polar(), "body", ("alpha",), ("CL",),
                                               "auto", "one_variable", 50, 1e-12, 1.0)
        if single:
            zero = torch.zeros(int(prep["model"].b["n_unknowns"]), dtype=torch.float64)
            with torch.no_grad():
                _, matrix, rhs = prep["model"].forward(prep["t"], zero, system_only=True)
            free, base = adjoint.build_reference(
                prep["aircraft"], dataclasses.replace(prep["condition"], h=None), prep["settings"], prep["lattice"],
                "body", "cpu", "float64", prep["symmetric"], section_rows=False)
            with torch.no_grad():
                _, part, _ = free.forward(adjoint.make_input_tensors(free, base, (), "cpu", "float64"), zero,
                                          system_only=True)
            changed = float32_matrix((part, matrix - part))
            forcing = torch.as_tensor(np.asarray(state["B"], dtype=float))
            state.update(gamma0=torch.linalg.solve(changed, rhs).numpy(),
                         G=torch.linalg.solve(changed, forcing).numpy())
            prep["precision_primal"] = "float32"
    return prep, state


def v1_pass(prep: dict, state: dict) -> tuple[float, list[str]]:
    """Run the adjoint pass of a prepared V1 case; return (backward error of the note, notes).

    The loads of the case come from the float64 solve, so the comparison of
    the loads is left out.
    """
    with device("cpu", "float64"), pytest.MonkeyPatch.context() as patch:
        patch.setattr(viscous, "_forward_difference", lambda *args: 0.0)
        _, notes = viscous._viscous_pass(prep, state, ("alpha",), ("CL",))
    note = next(n for n in notes if n.startswith("Backward-error check"))
    return float(re.search(r"backward error ([0-9.eE+-]+) \(limit", note).group(1)), notes


# --------------------------------------------------------------------------- defective reference copies
def changed_sources(change: Callable[[dict], None]) -> Callable[[pytest.MonkeyPatch], None]:
    """Return a function that changes the vortices of the influence matrix of each reference copy."""
    def patch(monkeypatch: pytest.MonkeyPatch) -> None:
        real = adjoint.TorchReference._normal_matrix

        def matrix(self: object, P: object, N: object, a: object, bv: object, a_te: object, b_te: object, wd: object,
                   rc2: object, group: object, sign: object, *rest: object, **options: object) -> object:
            data = {"rc2": rc2, "sign": sign}
            change(data)
            return real(self, P, N, a, bv, a_te, b_te, wd, data["rc2"], group, data["sign"], *rest, **options)

        monkeypatch.setattr(adjoint.TorchReference, "_normal_matrix", matrix)
    return patch


def _no_image(data: dict) -> None:
    data["sign"] = data["sign"].clamp_min(0.0)


def _wrong_image_sign(data: dict) -> None:
    data["sign"] = data["sign"].abs()


def _one_image_missing(data: dict) -> None:
    images = torch.nonzero(data["sign"] < 0.0).reshape(-1)
    if images.numel():
        data["sign"] = data["sign"].index_fill(0, images[images.numel() // 2], 0.0)


def _double_core(data: dict) -> None:
    data["rc2"] = 4.0 * data["rc2"]


def one_entry(factor: float) -> Callable[[pytest.MonkeyPatch], None]:
    """Return a function that multiplies the largest entry of the middle row of each reference matrix by *factor*."""
    def patch(monkeypatch: pytest.MonkeyPatch) -> None:
        real = adjoint.TorchReference.forward

        def forward(self: object, t: dict, g: object, *, system_only: bool = False) -> tuple:
            outputs, matrix, rhs = real(self, t, g, system_only=system_only)
            row = matrix.shape[0] // 2
            column = int(torch.argmax(matrix[row].abs()))
            change = torch.zeros_like(matrix)
            change[row, column] = (factor - 1.0) * matrix[row, column].detach()
            return outputs, matrix + change, rhs

        monkeypatch.setattr(adjoint.TorchReference, "forward", forward)
    return patch


DEFECTS = {
    "no image": changed_sources(_no_image),
    "wrong image sign": changed_sources(_wrong_image_sign),
    "one image missing": changed_sources(_one_image_missing),
    "double core": changed_sources(_double_core),
    "sign of one entry": one_entry(-1.0),
    "one entry 1 % larger": one_entry(1.01),
}


# --------------------------------------------------------------------------- inviscid check
@pytest.mark.parametrize("name", list(NEAR_GROUND))
def test_float32_state_near_the_ground_passes_the_inviscid_check(name: str) -> None:
    """Regression: a correct float32 state very near the ground passes the float64 check at the round-off.

    With the scale |A| the same state is above the round-off floor of 32 u,
    and the check refused it.
    """
    prep, parts = inviscid_case(name)
    prep = float32_state(prep, parts)
    matrix, rhs, g, terms = adjoint.float64_check_system(prep, with_terms=True)
    assert adjoint._backward_error(matrix, rhs, g, terms) > FLOOR
    with device("cpu", "float64"):
        omega = adjoint._residual_check_float64(prep)
    assert omega <= 8.0 * U
    prep.update(bc_backward_error=0.0, bc_backward_error_float64=omega)
    assert not any("above the float32 round-off floor" in note for note in adjoint._bc_check_notes(prep))


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("defect", list(DEFECTS))
@pytest.mark.parametrize("name", ["h/c 0.02, 10 x 4", "h/c 0.02, sideslip"])
def test_inviscid_check_refuses_a_wrong_copy_near_the_ground(
        name: str, defect: str, precision: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A defective reference copy is refused very near the ground, for a float32 and a float64 state."""
    prep, parts = inviscid_case(name)
    if precision == "float32":
        prep = float32_state(prep, parts)
    DEFECTS[defect](monkeypatch)
    with device("cpu", "float64"), pytest.raises(RuntimeError, match="float64 system of the reference copy"):
        adjoint._residual_check_float64(prep)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_inviscid_refusal_of_a_float32_state_recommends_float64(precision: str,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """The refusal of a float32 state recommends float64 and does not say that the copy is wrong; float64 has no advice."""
    prep, parts = inviscid_case("h/c 0.02, 10 x 4")
    if precision == "float32":
        prep = float32_state(prep, parts)
    DEFECTS["no image"](monkeypatch)
    with device("cpu", "float64"), pytest.raises(RuntimeError, match=f"for a {precision} production state") as info:
        adjoint._residual_check_float64(prep)
    assert ("Repeat the call in float64" in str(info.value)) == (precision == "float32")
    assert "copy is wrong" not in str(info.value)


# --------------------------------------------------------------------------- V1 check
@pytest.mark.parametrize("name", list(NEAR_GROUND))
def test_float32_state_near_the_ground_passes_the_v1_check_without_a_note(name: str) -> None:
    """Regression: a correct float32 V1 state very near the ground is at the round-off and gets no note.

    With the scale |A| the state or its response is above the floor of 32 u.
    """
    omega, notes = v1_pass(*v1_case(name))
    assert 0.0 < omega <= 8.0 * U
    assert not any("above the float32 round-off floor" in note for note in notes)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("defect", list(DEFECTS))
def test_v1_check_refuses_a_wrong_copy_near_the_ground(
        defect: str, precision: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A defective reference copy is refused very near the ground, for a float32 and a float64 state."""
    case = v1_case("h/c 0.02, 10 x 4", single=precision == "float32")
    DEFECTS[defect](monkeypatch)
    with pytest.raises(GradientScopeError, match="backward error"):
        v1_pass(*case)


# --------------------------------------------------------------------------- scale
def tail_plane(body: bool = False) -> Aircraft:
    """Return a wing with a tail 0.3 m above its plane, and with a slender body when *body* is True."""
    tail = LiftingSurface(name="Tail", semi_span=1.2, n_panels=5, position=np.array([3.5, 0.0, 0.3]), sections=[
        WingSection(y_frac=y, chord=c, airfoil=LinearAirfoil(a0=5.5)) for y, c in ((0.0, 0.5), (1.0, 0.35))])
    sizes = [0.0, 0.3, 0.0]
    bodies = [SlenderBody(x=[-2.0, 1.0, 5.0], width=sizes, height=sizes, name="Hull")] if body else []
    return Aircraft(name="Plane", surfaces=[wing(), tail], bodies=bodies)


def flapped_wing() -> LiftingSurface:
    """Return a wing with a mean line and a deflected flap: its leg chains have hinge nodes."""
    cambered = wing()
    for section in cambered.sections:
        section.shape = "2412"
    cambered.controls = [ControlSurface(name="flap", eta_start=0.2, eta_end=0.6, hinge_x_c=0.7,
                                        deflection=float(np.radians(5.0)), symmetric=True)]
    return cambered


#: Cases of the scale: (geometry, condition, settings).
SCALE_CASES = {
    "wing and tail": (tail_plane(), flight(3.0, 0.1, beta_deg=1.0), lattice(6, 2)),
    "flap and mean line": (flapped_wing(), flight(1.0, 0.2), lattice(6, 5)),
    "body": (tail_plane(body=True), flight(2.0, 0.4), lattice(6, 3)),
    "linear lifting line": (tail_plane(), flight(3.0, 1.5, beta_deg=1.0),
                            SolverSettings(solver_type="linear", n_panels=6)),
    "nonlinear lifting line": (tail_plane(), flight(3.0, 1.5, beta_deg=1.0),
                               SolverSettings(solver_type="nonlinear", n_panels=6, tolerance=1e-12)),
}


@pytest.mark.parametrize("name", list(SCALE_CASES))
def test_scale_is_the_sum_of_the_wing_part_and_the_image_part(name: str) -> None:
    """The scale is |wing part| + |image part|, never smaller than |A|, and the model keeps its data."""
    with device("cpu", "float64"):
        prep = adjoint._prepare_case(*SCALE_CASES[name], "body", ("alpha",), ("CL",))
        model = prep["model"]
        t = adjoint.make_input_tensors(model, prep["base"], (), "cpu", "float64", prep)
        g = torch.as_tensor(prep["g_unknown"])
        with torch.no_grad():
            _, matrix, _ = model.forward(t, g, system_only=True)
        before = dict(model.b)
        scale = adjoint._matrix_terms(model, t, matrix, g)
        assert model.b.keys() == before.keys()
        assert all(model.b[key] is before[key] for key in before)
        free = dict(prep, condition=dataclasses.replace(prep["condition"], h=None))
        part = adjoint.float64_check_system(free)[0]
    assert torch.all(scale >= matrix.abs() * (1.0 - 1e-14))
    expected = part.abs() + (matrix - part).abs()
    torch.testing.assert_close(scale, expected, rtol=1e-12, atol=1e-12 * float(expected.max()))
    assert float((scale / matrix.abs()).max()) > 1.05


def test_free_air_and_states_at_the_round_off_need_no_second_assembly(monkeypatch: pytest.MonkeyPatch) -> None:
    """The parts are assembled only in ground effect and only for a state above the round-off."""
    def refuse(*args: object, **options: object) -> None:
        pytest.fail("The check assembled the parts of the matrix.")

    monkeypatch.setattr(adjoint, "_matrix_terms", refuse)
    monkeypatch.setattr(viscous, "_matrix_terms", refuse)
    options = {"outputs": ("CL",), "wrt": ("alpha",)}
    with device("cpu", "float64"):
        for h in (None, 0.02):
            vt.gradients(wing(), flight(1.0, h), lattice(10, 4), **options)
            vt.gradients(wing(), flight(1.0, h), lattice(10, 4), coupling="v1", polars=polar(), **options)
        # A wrong state in free air: the scale is |A|, and the check refuses it at once.
        prep = adjoint._prepare_case(wing(), flight(1.0, None), lattice(6, 2), "body", ("alpha",), ("CL",))
        prep["g_unknown"] = 1.001 * prep["g_unknown"]
        with pytest.raises(RuntimeError, match="float64 system"):
            adjoint._residual_check_float64(prep)


@pytest.mark.parametrize("name, coupling", [
    ("h/c 0.02, 10 x 4", None), ("h/c 0.02, 10 x 4", "v1"), ("flap and mean line", None), ("body", None),
    ("nonlinear lifting line", None), ("linear lifting line", "v1")])
def test_assembly_of_the_parts_does_not_change_the_gradient(name: str, coupling: str | None,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """The gradient has the same bits with and without the assembly of the two parts of the matrix."""
    geometry, condition, settings = {**NEAR_GROUND, **SCALE_CASES}[name]
    options: dict = {"outputs": ("CL", "CD", "Cm"), "wrt": ("alpha", "h")}
    if coupling is not None:
        options.update(coupling=coupling, polars=polar())
    calls = []
    real = adjoint._matrix_terms, adjoint._state_backward_error, viscous._coupling_backward_errors

    def count(*args: object) -> object:
        calls.append(1)
        return real[0](*args)

    monkeypatch.setattr(adjoint, "_matrix_terms", count)
    monkeypatch.setattr(viscous, "_matrix_terms", count)
    for precision in ("float64", "float32"):
        with device("cpu", precision):
            plain = vt.gradients(geometry, condition, settings, **options)
            assert not calls
            with monkeypatch.context() as patch:
                # The last argument is the level below which the parts are not necessary.
                patch.setattr(adjoint, "_state_backward_error", lambda *args: real[1](*args[:-1], -1.0))
                patch.setattr(viscous, "_coupling_backward_errors", lambda *args: real[2](*args[:-1], -1.0))
                other = vt.gradients(geometry, condition, settings, **options)
        assert calls
        calls.clear()
        assert plain.values == other.values
        assert plain.jacobian == other.jacobian


# --------------------------------------------------------------------------- floor of the row scale
def wing_and_fin() -> Aircraft:
    """Return an unswept wing with a semi-span of 10 m and a small fin of 0.4 m x 0.5 m, 10 m behind its nose."""
    tapered = LiftingSurface(name="Wing", semi_span=10.0, sections=[
        WingSection(y_frac=0.0, chord=1.0), WingSection(y_frac=1.0, chord=0.5)])
    fin = LiftingSurface(name="Fin", semi_span=0.4, n_panels=10, is_symmetric=False, dihedral=float(np.pi / 2.0),
                         position=np.array([10.0, 0.0, 0.0]),
                         sections=[WingSection(y_frac=0.0, chord=0.5), WingSection(y_frac=1.0, chord=0.5)])
    return Aircraft(name="WingFin", surfaces=[tapered, fin])


#: Solvers of the wing without load: (settings, coupling).
UNLOADED = {
    "lattice": (SolverSettings(solver_type="vlm", n_panels=20, n_chord=4), None),
    "lattice, V1": (SolverSettings(solver_type="vlm", n_panels=20, n_chord=4), "v1"),
    "linear lifting line": (SolverSettings(solver_type="linear", n_panels=20), None),
    "linear lifting line, V1": (SolverSettings(solver_type="linear", n_panels=20), "v1"),
}
#: Sideslip angles of these states [deg]. The round-off of the elimination is different for each angle.
SIDESLIPS = (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)


def unloaded_gradient(name: str, beta_deg: float) -> vt.GradientResult:
    """Return the sideslip gradient of the wing at zero lift with the loaded fin."""
    settings, coupling = UNLOADED[name]
    options = {} if coupling is None else {"coupling": coupling, "polars": polar()}
    return vt.gradients(wing_and_fin(), flight(0.0, None, beta_deg), settings, outputs=("CY", "Cn"), wrt=("beta",),
                        **options)


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("name", list(UNLOADED))
def test_wing_without_load_beside_a_loaded_fin_has_a_gradient(name: str, precision: str) -> None:
    """Regression: the check refused correct float64 states of a wing at zero lift with a small loaded fin.

    The scale of the rows of the wing is about 1e-7 of the scale of the rows
    of the fin. The round-off of the fin rows goes into the wing rows in the
    elimination, so the residual of a wing row is large relative to its own
    scale, but at the round-off relative to the largest scale.
    """
    with device("cpu", precision):
        results = [unloaded_gradient(name, beta) for beta in SIDESLIPS]
    assert all(result.precision_primal == "float64" for result in results)
    slopes = np.array([result.jacobian["CY"]["beta"] for result in results])
    assert np.all((slopes > -0.018) & (slopes < -0.015))


@pytest.mark.parametrize("name", ["lattice", "linear lifting line"])
def test_gradient_of_a_wing_without_load_matches_central_differences(name: str) -> None:
    """The gradient of the state that the check refused is the derivative of the production result."""
    settings, _ = UNLOADED[name]
    step = 1e-5
    with device("cpu", "float64"):
        result = unloaded_gradient(name, 5.0)
        values = [vt.analyze(wing_and_fin(), dataclasses.replace(flight(0.0, None), beta=np.radians(5.0) + sign * step),
                             settings).totals for sign in (1.0, -1.0)]
    for output in ("CY", "Cn"):
        difference = (getattr(values[0], output) - getattr(values[1], output)) / (2.0 * step)
        assert result.jacobian[output]["beta"] == pytest.approx(difference, rel=1e-6)


def test_floor_of_the_row_scale_covers_the_elimination_with_pivoting() -> None:
    """The LU solve of two equations with very different scales is stable for the system, not for each equation.

    The first equation has a scale of 1e-9 of the second one. The pivot of
    the first column is in the second equation, so the elimination puts the
    round-off of the second equation into the first one.
    """
    rng = np.random.default_rng(3)
    own, floor = [], []
    for _ in range(200):
        matrix = np.array([[1.0, 1e-9 * rng.uniform(1.0, 2.0)], [rng.uniform(2.0, 4.0), rng.uniform(1.0, 2.0)]])
        rhs = np.array([0.0, rng.uniform(1.0, 2.0)])
        x = np.linalg.solve(matrix, rhs)
        residual, scale = np.abs(matrix @ x - rhs), np.abs(matrix) @ np.abs(x) + np.abs(rhs)
        assert np.max(residual) <= 1e-15 * np.max(scale)
        own.append(np.max(residual / scale))
        floor.append(adjoint._backward_error(*(torch.as_tensor(v) for v in (matrix, rhs, x))))
    assert max(own) > adjoint._RESIDUAL_TOL_FLOAT64
    assert max(floor) <= 0.1 * adjoint._RESIDUAL_TOL_FLOAT64


def test_floor_of_the_row_scale_is_relative_to_the_largest_scale() -> None:
    """A row of the check has its own scale plus a fixed part of the largest scale of the system."""
    part = adjoint._ROW_SCALE_FLOOR
    assert part == 1e-4
    matrix = torch.diag(torch.tensor([1.0, 1e-3, 1e-12], dtype=torch.float64))
    g, zero = torch.ones(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
    for row, own in enumerate((1.0, 1e-3, 1e-12)):
        # The state solves the system exactly, except for the residual 1e-6 of one row.
        rhs = matrix @ g
        rhs[row] = rhs[row] + 1e-6
        scale = torch.maximum(rhs.abs(), matrix.abs() @ g) + matrix.abs() @ g
        expected = 1e-6 / (float(scale[row]) + part * float(scale.max()))
        assert adjoint._backward_error(matrix, rhs, g, matrix.abs() @ g) == pytest.approx(expected, rel=1e-9), own
    assert adjoint._backward_error(matrix, zero, zero) == 0.0


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("place", ["matrix", "right-hand side", "state"])
def test_backward_error_of_a_value_that_is_not_finite_is_not_finite(place: str, value: float) -> None:
    """A matrix, a right-hand side or a state with a value that is not finite never looks like a correct state."""
    matrix, g = torch.eye(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)
    rhs = matrix @ g
    {"matrix": matrix[1], "right-hand side": rhs, "state": g}[place][1] = value
    assert not np.isfinite(adjoint._backward_error(matrix, rhs, g))


def test_an_infinite_scale_does_not_switch_the_check_off() -> None:
    """An infinite term of one row is refused: it would give an infinite floor, and each residual would then be 0."""
    matrix, g = torch.eye(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)
    terms = torch.tensor([1.0, float("inf"), 1.0], dtype=torch.float64)
    assert adjoint._backward_error(matrix, matrix @ g, g, terms) == float("inf")


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_note_of_rows_that_the_check_hardly_sees(precision: str) -> None:
    """A wing at zero lift beside a loaded fin gets a note with the number of its equations. A loaded wing gets none."""
    settings, _ = UNLOADED["lattice"]
    text = "The check hardly sees an error of the reference copy there."
    with device("cpu", precision):
        unloaded = unloaded_gradient("lattice", 5.0)
        loaded = vt.gradients(wing_and_fin(), flight(4.0, None, 5.0), settings, outputs=("CY",), wrt=("beta",))
    notes = [note for note in unloaded.notes if text in note]
    assert len(notes) == 1
    # All equations of the wing: two sides with 20 strips and 4 rows. The 40 equations of the fin do not count.
    assert notes[0].startswith(f"In {2 * 20 * 4} equations of the boundary-condition check")
    assert not any(text in note for note in loaded.notes)


def scaled_block(rows: str, columns: str, factor: float) -> Callable[[pytest.MonkeyPatch, dict], None]:
    """Return a function that multiplies the influence of one surface on another in each reference matrix."""
    def patch(monkeypatch: pytest.MonkeyPatch, prep: dict) -> None:
        lattice_data = prep["lattice"]
        column = np.asarray(prep["model"].b["panel_column_full"].cpu())
        surface = np.zeros(int(prep["model"].b["n_unknowns"]), dtype=int)
        surface[column] = np.asarray(lattice_data.strip_surface)[np.asarray(lattice_data.panel_strip)]
        names = np.array([s.name for s in lattice_data.surfaces])[surface]
        change = torch.as_tensor(np.where(np.outer(names == rows, names == columns), factor, 1.0))
        real = adjoint.TorchReference.forward

        def forward(self: object, t: dict, g: object, *, system_only: bool = False) -> tuple:
            outputs, matrix, rhs = real(self, t, g, system_only=system_only)
            return outputs, matrix * change.to(matrix), rhs

        monkeypatch.setattr(adjoint.TorchReference, "forward", forward)
    return patch


@pytest.mark.parametrize("rows, columns, size", [
    ("Wing", "Wing", 1e-4), ("Wing", "Fin", 1e-3), ("Fin", "Fin", 1e-8), ("Fin", "Wing", 0.1)])
def test_inviscid_check_refuses_a_wrong_copy_beside_a_surface_without_load(
        rows: str, columns: str, size: float, monkeypatch: pytest.MonkeyPatch) -> None:
    """A wrong influence of the wing or of the fin is refused also when the wing has no load.

    The rows of the wing have a very small scale. The floor of the row scale
    makes the check less strict in these rows only. An error in the columns
    of the wing has the factor of its small circulation.
    """
    settings, _ = UNLOADED["lattice"]
    with device("cpu", "float64"):
        prep = adjoint._prepare_case(wing_and_fin(), flight(0.0, None, 5.0), settings, "body", ("beta",), ("CY",))
        assert adjoint._residual_check_float64(prep) <= 0.1 * adjoint._RESIDUAL_TOL_FLOAT64
        scaled_block(rows, columns, 1.0 + size)(monkeypatch, prep)
        with pytest.raises(RuntimeError, match="float64 system of the reference copy"):
            adjoint._residual_check_float64(prep)


@pytest.mark.parametrize("rows, columns, size", [("Wing", "Wing", 1e-7), ("Wing", "Fin", 1e-3), ("Fin", "Wing", 1e-6)])
def test_v1_response_shows_an_error_of_a_surface_without_load(rows: str, columns: str, size: float,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """The response to one equal correction loads all strips: the V1 check sees an error of the wing at zero lift.

    No row of this second system has a very small scale, so the floor of the
    row scale almost does not change its value.
    """
    settings, _ = UNLOADED["lattice"]
    with device("cpu", "float64"):
        prep, state = viscous._prepare_viscous(wing_and_fin(), flight(0.0, None, 5.0), settings, polar(), "body",
                                               ("alpha",), ("CL",), "auto", "one_variable", 50, 1e-12, 1.0)
        scaled_block(rows, columns, 1.0 + size)(monkeypatch, prep)
        with pytest.raises(GradientScopeError, match="for the response"):
            viscous._viscous_pass(prep, state, ("alpha",), ("CL",))


# --------------------------------------------------------------------------- limits
def test_both_checks_have_the_same_limits() -> None:
    """The inviscid check and the V1 check have one limit and one floor for each production precision."""
    prep = {"precision_primal": "float32", "canonical": "vlm"}
    assert adjoint._float64_check_limit(prep) == viscous._residual_limit("float32") == 1e-5
    prep["precision_primal"] = "float64"
    assert adjoint._float64_check_limit(prep) == viscous._residual_limit("float64") == 1e-9
    assert adjoint._RESIDUAL_FLOOR_FLOAT32 == viscous._RESIDUAL_FLOOR_FLOAT32 == FLOOR


@pytest.mark.parametrize("precision, tolerance, floor, limit", [
    ("float32", 1e-6, 1e-4, 1e-4), ("float32", 1e-12, FLOOR, 1e-5), ("float64", 1e-6, 1e-4, 1e-4),
    ("float64", 1e-12, 1e-9, 1e-9)])
def test_levels_of_the_nonlinear_line_follow_the_solver_tolerance(precision: str, tolerance: float, floor: float,
                                                                  limit: float) -> None:
    """The nonlinear lifting line stops at its tolerance: its limit and its note are at least 100 times above it."""
    prep = {"precision_primal": precision, "canonical": "nonlinear",
            "settings": SolverSettings(solver_type="nonlinear", tolerance=tolerance)}
    assert adjoint._float64_check_limit(prep) == pytest.approx(limit, rel=1e-12)
    assert adjoint._float64_check_floor(prep) == pytest.approx(floor, rel=1e-12)


@pytest.mark.parametrize("tolerance", [1e-12, 1e-13])
def test_nonlinear_line_with_a_very_small_tolerance_passes_near_zero_lift(tolerance: float) -> None:
    """Correct states of the nonlinear line near zero lift pass with a residual above 100 times the tolerance.

    The solve stops at the tolerance of the section Cl. At a very small lift
    this absolute tolerance is a larger relative residual. The limit is at
    least 1e-9.
    """
    slender = LiftingSurface(name="Wing", semi_span=15.0, sections=[
        WingSection(y_frac=y, chord=1.0, airfoil=LinearAirfoil(a0=5.5)) for y in (0.0, 1.0)])
    settings = SolverSettings(solver_type="nonlinear", n_panels=20, tolerance=tolerance, max_iterations=100)
    values = []
    with device("cpu", "float64"):
        for alpha in np.geomspace(2e-5, 2e-4, 12):
            condition = FlightCondition(V_inf=40.0, alpha=float(alpha))
            prep = adjoint._prepare_case(slender, condition, settings, "body", ("alpha",), ("CL",))
            values.append(adjoint._residual_check_float64(prep))
    assert max(values) > 100.0 * tolerance
    assert max(values) <= 1e-9


def test_inviscid_state_above_the_floor_gets_a_note() -> None:
    """A float32 state between the round-off floor and the limit passes, and the result has a note."""
    prep, parts = inviscid_case("h/c 0.02, 10 x 4")
    prep = float32_state(prep, parts)
    prep.update(bc_backward_error=0.0, bc_backward_error_float64=2.0 * FLOOR)
    notes = adjoint._bc_check_notes(prep)
    assert any("above the float32 round-off floor" in note and "float64" in note for note in notes)
    prep["bc_backward_error_float64"] = 0.5 * FLOOR
    assert not any("above the float32 round-off floor" in note for note in adjoint._bc_check_notes(prep))


@pytest.mark.parametrize("state, response, above", [
    (2.0 * FLOOR, 0.1 * FLOOR, True), (0.1 * FLOOR, 2.0 * FLOOR, True), (0.9 * FLOOR, 0.9 * FLOOR, False)])
def test_v1_state_above_the_floor_gets_a_note(state: float, response: float, above: bool,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """A float32 V1 state or response between the round-off floor and the limit passes, and the result has a note."""
    case = v1_case("h/c 0.02, 10 x 4")
    monkeypatch.setattr(viscous, "_coupling_backward_errors", lambda *args: (state, response))
    omega, notes = v1_pass(*case)
    assert omega == pytest.approx(max(state, response), rel=1e-2)
    found = [note for note in notes if "above the float32 round-off floor" in note]
    assert len(found) == int(above)
    if above:
        assert f"The backward error {max(state, response):.2e} of the float32 production state" in found[0]
        assert "the coupling matrix" in found[0]


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("solver, tolerance", [("nonlinear", 1e-6), ("nonlinear", 1e-3), ("nonlinear", 1e-13),
                                               ("linear", 1e-6), ("vlm", 1e-6)])
def test_note_of_the_inviscid_check_gives_the_limit_of_the_check(solver: str, tolerance: float, precision: str) -> None:
    """Regression: the note of the nonlinear lifting line gave the limit of the linear solvers.

    The limit of the nonlinear line follows the tolerance of the solver. The
    note said, for example, "backward error 6.03e-07 (limit 1e-09)".
    """
    settings = SolverSettings(solver_type=solver, n_panels=6, tolerance=tolerance)
    with device("cpu", precision):
        result = vt.gradients(wing(), flight(0.64, None), settings, outputs=("CL",), wrt=("alpha",))
        prep = adjoint._prepare_case(wing(), flight(0.64, None), settings, "body", ("alpha",), ("CL",))
    note = next(n for n in result.notes if n.startswith("Boundary-condition check"))
    values = [float(v) for v in re.findall(r"backward error ([0-9.e+-]+) |and ([0-9.e+-]+) in", note) for v in v if v]
    limits = [float(v) for v in re.findall(r"limit ([0-9.e+-]+[0-9])", note)]
    tight = max(1e-9, 100.0 * tolerance) if solver == "nonlinear" else 1e-9
    coarse = max(3e-2, 100.0 * tolerance) if solver == "nonlinear" else 3e-2
    assert adjoint._float64_check_limit(prep) == pytest.approx(tight, rel=1e-12)
    assert limits == pytest.approx([tight] if precision == "float64" else [coarse, tight], rel=1e-6)
    assert len(values) == len(limits)
    assert all(value <= limit for value, limit in zip(values, limits))


# --------------------------------------------------------------------------- float32 production solves of the GPU
def _gpu_case(name: str) -> tuple:
    """Return (geometry, condition, settings) of a float32 state that the inviscid check refused."""
    return {
        "h/c 0.03, 10 x 4": (wing(), flight(1.0, 0.03), lattice(10, 4)),
        "h/c 0.02, 10 x 8": (wing(), flight(1.0, 0.02), lattice(10, 8)),
        "h/c 0.02, 24 x 8": (wing(), flight(1.0, 0.02), lattice(24, 8)),
        "sweep 80 deg, 40 x 8": (wing(sweep_deg=80.0), flight(6.0, None), lattice(40, 8, True)),
    }[name]


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["h/c 0.03, 10 x 4", "h/c 0.02, 10 x 8", "h/c 0.02, 24 x 8", "sweep 80 deg, 40 x 8"])
def test_gpu_float32_states_that_the_inviscid_check_refused_pass(name: str) -> None:
    """Regression: valid float32 states near the ground and with a high sweep give their gradient."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    geometry, condition, settings = _gpu_case(name)
    with device("gpu", "float32"):
        result = vt.gradients(geometry, condition, settings, outputs=("CL", "Cm"), wrt=("alpha",))
    assert result.precision_primal == "float32"
    with device("cpu", "float64"):
        reference = vt.gradients(geometry, condition, settings, outputs=("CL", "Cm"), wrt=("alpha",))
    for output in ("CL", "Cm"):
        value, exact = (float(r.jacobian[output]["alpha"]) for r in (result, reference))
        assert abs(value - exact) <= 1e-3 * abs(exact), output
    # The state with a high sweep is near the round-off floor: the GPU sets the side.
    if not name.startswith("sweep"):
        assert not any("above the float32 round-off floor" in note for note in result.notes)


@pytest.mark.gpu
def test_gpu_float32_v1_state_near_the_ground_gets_no_note() -> None:
    """A correct float32 V1 state at h/c 0.02 is below the round-off floor."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    geometry, condition, settings = NEAR_GROUND["h/c 0.02, fixed points"]
    with device("gpu", "float32"):
        result = vt.gradients(geometry, condition, settings, outputs=("CL",), wrt=("alpha",), coupling="v1",
                              polars=polar())
    assert result.precision_primal == "float32"
    assert not any("above the float32 round-off floor" in note for note in result.notes)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("name", list(UNLOADED))
def test_gpu_wing_without_load_beside_a_loaded_fin_has_a_gradient(name: str, precision: str) -> None:
    """Regression: a wing at zero lift with a small loaded fin has a gradient for each GPU production solve.

    The float32 round-off of the influence of the fin on the wing is large
    relative to the scale of the wing rows, so the check refused all these
    float32 states.
    """
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    with device("gpu", precision):
        results = [unloaded_gradient(name, beta) for beta in SIDESLIPS]
    assert all(result.precision_primal == precision for result in results)
    with device("cpu", "float64"):
        exact = unloaded_gradient(name, SIDESLIPS[0])
    for output in ("CY", "Cn"):
        slope = exact.jacobian[output]["beta"]
        assert results[0].jacobian[output]["beta"] == pytest.approx(slope, rel=1e-3 if precision == "float32" else 1e-8)
