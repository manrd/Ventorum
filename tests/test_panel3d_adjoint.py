# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the adjoint gradients of the 3D panel solver (flight-condition inputs)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg

import ventorum as vt
from ventorum import FlightCondition, LiftingSurface, SolverSettings, WingSection
from ventorum.panel3d.solver import PanelSolver, transposed_lu_solve
from ventorum.sensitivity.panel3d_adjoint import (
    _trefftz_wash,
    _trefftz_wash_transpose,
)


def _wing(name: str = "Wing", semi_span: float = 3.0, chord: float = 1.0) -> LiftingSurface:
    """Return a small rectangular wing."""
    return LiftingSurface(
        name=name,
        semi_span=semi_span,
        is_symmetric=True,
        sections=[WingSection(y_frac=e, chord=chord, shape="2412") for e in (0.0, 1.0)],
    )


def _settings(**kwargs) -> SolverSettings:
    """Return small panel settings (few panels, fast tests)."""
    return SolverSettings(solver_type="panel3d", n_panels=4, n_chord=3, **kwargs)


def _dense_case(n: int = 40, seed: int = 0) -> np.ndarray:
    """Return a small dense matrix with real pivoting."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, n)) + 0.5 * np.eye(n)


def test_transposed_solve_matches_dense_scipy() -> None:
    """The scipy LU transposed solve gives A^T x = b to round-off."""
    a = _dense_case()
    lu = scipy.linalg.lu_factor(a)
    b = np.arange(a.shape[0], dtype=float)
    x = transposed_lu_solve(lu, b)
    np.testing.assert_allclose(a.T @ x, b, rtol=0.0, atol=1e-12)


def test_transposed_solve_matches_dense_torch() -> None:
    """The torch LU transposed solve gives A^T x = b to round-off."""
    torch = pytest.importorskip("torch")
    a = _dense_case(seed=3)
    lu, piv = torch.linalg.lu_factor(torch.as_tensor(a))
    b = np.arange(a.shape[0], dtype=float)
    x = transposed_lu_solve((lu, piv), b)
    np.testing.assert_allclose(a.T @ x, b, rtol=0.0, atol=1e-12)


def test_transposed_solve_dot_product_identity() -> None:
    """<A^-1 x, y> = <x, A^-T y> for the transposed solve on both LU paths."""
    torch = pytest.importorskip("torch")
    a = _dense_case(n=25, seed=5)
    rng = np.random.default_rng(1)
    x = rng.standard_normal(a.shape[0])
    y = rng.standard_normal(a.shape[0])
    lu_t, piv = torch.linalg.lu_factor(torch.as_tensor(a.copy()))
    forward = (
        scipy.linalg.lu_solve(scipy.linalg.lu_factor(a), x),
        torch.linalg.lu_solve(lu_t, piv, torch.as_tensor(x).unsqueeze(-1)).squeeze(-1).numpy(),
    )
    for lu, inv_x in zip((scipy.linalg.lu_factor(a), (lu_t, piv)), forward):
        at_y = transposed_lu_solve(lu, y)
        assert np.dot(inv_x, y) == pytest.approx(np.dot(x, at_y), rel=1e-12)


def test_trefftz_wash_transpose_matches_the_matrix() -> None:
    """The transpose product of the wash helper equals an explicit K^T z."""
    from ventorum.sensitivity.panel3d_adjoint import _prepare_case, _solve_unit

    ac = vt.Aircraft(surfaces=[_wing()])
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    case = _prepare_case(ac, cond, _settings())
    _solve_unit(case, ("alpha",), ("CDi",))
    unit, cfg = case["unit"], case["cfg"]
    unit._trefftz_geometry(cfg)
    factors = cfg.trefftz_factors
    n = len(cfg.full_wake.wake_up)
    signs = (1.0, -1.0)
    columns = []
    for t in range(n):
        gv = np.zeros(len(signs) * n)
        for k, sign in enumerate(signs):
            gv[k * n + t] = sign
        columns.append(_trefftz_wash(factors, gv))
    k_mat = np.column_stack(columns)
    z = np.random.default_rng(2).standard_normal(n)
    np.testing.assert_allclose(_trefftz_wash_transpose(factors, z, False), k_mat.T @ z,
                               rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("half_case", [False, True])
def test_panel_gradients_check_free_air(half_case) -> None:
    """check_gradients passes for the flight-condition inputs in free air."""
    ac = vt.Aircraft(surfaces=[_wing()])
    cond = FlightCondition(
        V_inf=30.0,
        alpha=np.radians(4.0),
        beta=0.0 if half_case else np.radians(2.0),
        q=np.radians(0.5),
    )
    result = vt.check_gradients(
        ac, cond, _settings(),
        outputs=("CL", "CY", "CDi", "Cl", "Cm", "Cn"),
        wrt=("alpha", "beta", "V_inf", "rho", "p", "q", "r"),
        n_directions=1,
    )
    assert result["pass"], result["reasons"]
    assert all(group["compared"] for group in result["groups"].values())


def test_panel_gradients_ground_two_heights() -> None:
    """check_gradients passes in ground effect at two heights (h and alpha)."""
    ac = vt.Aircraft(surfaces=[_wing()])
    for height in (0.8, 2.0):
        cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=height)
        result = vt.check_gradients(
            ac, cond, _settings(),
            outputs=("CL", "CDi", "Cm"),
            wrt=("alpha", "h"),
            n_directions=1,
        )
        assert result["pass"], (height, result["reasons"])


def test_panel_gradients_wing_and_tail() -> None:
    """check_gradients passes for a wing and a horizontal tail."""
    wing = _wing()
    tail = LiftingSurface(
        name="Tail",
        semi_span=1.2,
        is_symmetric=True,
        position=np.array([-3.5, 0.0, 0.2]),
        sections=[WingSection(y_frac=e, chord=0.5, shape="0012") for e in (0.0, 1.0)],
    )
    ac = vt.Aircraft(surfaces=[wing, tail])
    cond = FlightCondition(V_inf=25.0, alpha=np.radians(5.0))
    result = vt.check_gradients(
        ac, cond, _settings(),
        outputs=("CL", "CDi", "Cm"),
        wrt=("alpha", "q"),
        n_directions=1,
    )
    assert result["pass"], result["reasons"]


def test_panel_gradients_refuse_out_of_scope() -> None:
    """The panel adjoint raises GradientScopeError for the later stages."""
    ac = vt.Aircraft(surfaces=[_wing()])
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    st = _settings()
    for outputs, wrt in (
        (("CDp",), ("alpha",)),
        (("CL",), ("h",)),
        (("CL",), ("nodes",)),
        (("CL",), ("phi",)),
        (("CL",), ("mach",)),
    ):
        with pytest.raises(vt.GradientScopeError):
            vt.gradients(ac, cond, st, outputs=outputs, wrt=wrt)
    # A vector output gets the panel message, not the generic gradient_vjp hint:
    # gradient_vjp refuses the panel solver.
    with pytest.raises(vt.GradientScopeError, match="3D panel"):
        vt.gradients(ac, cond, st, outputs=("strip_force",), wrt=("alpha",))
    # The panel adjoint has one path of the partials: a method choice is refused.
    with pytest.raises(vt.GradientScopeError, match="method"):
        vt.gradients(ac, cond, st, outputs=("CL",), wrt=("alpha",), method="reference")
    with pytest.raises(vt.GradientScopeError):
        vt.gradient_vjp(ac, cond, st, seeds={"CL": 1.0}, wrt=("alpha",))
    with pytest.raises(vt.GradientScopeError):
        vt.gradients(ac, cond, _settings(panel_kutta="pressure"), outputs=("CL",), wrt=("alpha",))
    with pytest.raises(vt.GradientScopeError):
        vt.gradients(ac, FlightCondition(V_inf=30.0, mach=0.1), st, outputs=("CL",), wrt=("alpha",))
    with pytest.raises(vt.GradientScopeError):
        vt.gradients(ac, cond, st, outputs=("CL",), wrt=("alpha",), axes="stability")


def test_panel_rho_derivative_is_zero_with_a_note() -> None:
    """The panel coefficients do not depend on rho: d/drho is zero and the note says so."""
    ac = vt.Aircraft(surfaces=[_wing()])
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    grad = vt.gradients(ac, cond, _settings(), outputs=("CL", "Cm", "CDi"),
                        wrt=("rho", "alpha"))
    assert any("rho" in note for note in grad.notes)
    for o in ("CL", "Cm", "CDi"):
        scale = max(abs(grad.jacobian[o]["alpha"]), 1.0)
        assert abs(grad.jacobian[o]["rho"]) <= 1e-10 * scale


def test_panel_plain_solve_is_unchanged() -> None:
    """A plain solve still drops its factors; the adjoint flag keeps them."""
    from ventorum.airfoil import airfoil
    from ventorum.panel3d.mesh import mesh_lifting_surface

    mesh = mesh_lifting_surface(_wing(), airfoil("2412").coords, n_chord=3, n_span=3, half=False)
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))

    plain = PanelSolver(mesh)
    res_plain = plain.solve(cond)
    cfg_plain = next(iter(plain._configs.values()))
    assert cfg_plain.systems["full"] is None

    kept = PanelSolver(mesh)
    kept._keep_factors_adjoint = True
    res_kept = kept.solve(cond)
    cfg_kept = next(iter(kept._configs.values()))
    assert cfg_kept.systems["full"] is not None
    assert res_kept.CL == pytest.approx(res_plain.CL, rel=1e-12)


def test_panel_adjoint_forces_direct_ground_lu() -> None:
    """A gradient call in ground effect uses the direct LU, not Krylov."""
    from ventorum.airfoil import airfoil
    from ventorum.panel3d.mesh import mesh_lifting_surface

    mesh = mesh_lifting_surface(_wing(), airfoil("2412").coords, n_chord=3, n_span=3, half=True)
    solver = PanelSolver(mesh, backend="numpy", ground_solver="krylov")
    solver._keep_factors_adjoint = True
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=1.0)
    solver.solve(cond)
    cfg = next(iter(solver._configs.values()))
    assert cfg.ground_solver == "direct"
    assert cfg.systems["sym"] is not None


@pytest.mark.gpu
def test_panel_gradients_gpu_float32() -> None:
    """The GPU float32 adjoint meets a 1e-5 per-component gate against the CPU float64 adjoint.

    The measured relative differences of the 14 components of the two GPU
    adjoint tests are 2.1e-8 to 2.9e-6, so the gate 1e-5 is at least 3.4
    times the worst measurement.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    ac = vt.Aircraft(surfaces=[_wing()])
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), beta=np.radians(1.0))
    outs = ("CL", "CY", "Cm", "CDi")
    wrt = ("alpha", "beta")
    on_gpu = vt.gradients(ac, cond, _settings(panel_backend="gpu"), outputs=outs, wrt=wrt)
    on_cpu = vt.gradients(ac, cond, _settings(panel_backend="numpy"), outputs=outs, wrt=wrt)
    assert on_gpu.precision_gradient == "float32"
    assert on_gpu.device == "cuda"
    for o in outs:
        assert on_gpu.values[o] == pytest.approx(on_cpu.values[o], rel=5e-3, abs=1e-6)
        for w in wrt:
            cpu = on_cpu.jacobian[o][w]
            diff = abs(on_gpu.jacobian[o][w] - cpu)
            # Measured relative differences are 2.1e-8 to 2.9e-6; the gate
            # 1e-5 is 3.4 times the worst of them.
            assert diff <= 1e-5 * max(abs(cpu), 1e-12), (o, w, diff, cpu)


def test_assembly_step_is_not_round_off_limited() -> None:
    """The assembly step of the ground differences is 1e-5 relative.

    The difference of the float64 assembly has a truncation error of order
    step^2 and a round-off floor of order eps / step, amplified by the LU
    solve. On the measured ladder of the gradient (h=0.5 m, beta 3 deg,
    6 x 5 half mesh, all outputs and inputs) the largest relative change
    between consecutive steps grows from 1e-7 at 1e-5 to 1.5e-6 at 3e-7:
    below 1e-5 the round-off dominates. The theory page states both terms.
    """
    import ventorum.sensitivity.panel3d_adjoint as p3a

    assert p3a._ASSEMBLY_STEP == 1e-5
    manual = (Path(__file__).resolve().parents[1] / "docs" / "theory" / "gradients.md").read_text(
        encoding="utf-8")
    section = manual.split("### 3D panel solver (flight-condition inputs)")[1].split("\n### ")[0]
    section = " ".join(section.split())
    assert "square of the step" in section
    assert "eps / step" in section


def _production_values(ac, cond, st) -> dict:
    """Return the scalar outputs of one production panel solve."""
    res = vt.analyze(ac, cond, st)
    if isinstance(res, list):
        res = res[0]
    totals = res.totals
    return {"CL": float(totals.CL), "Cm": float(totals.Cm), "CDi": float(totals.CDi)}


def test_panel_ground_gradient_at_the_far_field_switch() -> None:
    """Near the far-field switch the ground gradient is the frozen-mask derivative.

    At phi=0.1, h=2.0 a pair is about 1.2e-6 relative from the switch (with
    the far-field ratio 6). A central difference with the assembly step
    (1e-5) crosses it, so it does not give the derivative of the smooth
    branch (the mask flips inside the step). With the frozen mask the gradient matches a central difference at
    a step that does not cross (1e-7 relative) to the assembly accuracy, and
    the result carries the note.
    """
    ac = vt.Aircraft(surfaces=[_wing()])
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=2.0, phi=0.1)
    st = SolverSettings(solver_type="panel3d", n_panels=6, n_chord=5)
    grad = vt.gradients(ac, cond, st, outputs=("CL", "CDi", "Cm"), wrt=("alpha", "h"))
    assert any("cross the switch" in note for note in grad.notes)
    for name in ("alpha", "h"):
        x0 = float(getattr(cond, name))
        step = 1e-7 * (1.0 if name == "alpha" else abs(x0))
        plus = _production_values(ac, dataclasses.replace(cond, **{name: x0 + step}), st)
        minus = _production_values(ac, dataclasses.replace(cond, **{name: x0 - step}), st)
        for o in ("CL", "CDi", "Cm"):
            fd = (plus[o] - minus[o]) / (2.0 * step)
            rel = abs(grad.jacobian[o][name] - fd) / max(abs(fd), 1e-12)
            assert rel <= 1e-5, (name, o, rel)


def test_panel_ground_far_field_mask_frozen_is_a_no_op_away_from_the_switch() -> None:
    """The frozen mask changes no assembly when no pair crosses the switch.

    At a step far inside the margin (a hundredth of it) the frozen assembly
    is the production assembly; at the assembly step it is not. The case is
    near the switch (margin about 1.2e-6 with the far-field ratio 6), and
    the test measures the margin, so it does not depend on the ratio.
    """
    from ventorum.sensitivity.panel3d_adjoint import (
        _ASSEMBLY_STEP,
        _config_of,
        _far_margin,
        _ground_system,
        _prepare_case,
        _solve_unit,
    )

    ac = vt.Aircraft(surfaces=[_wing()])
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=2.0, phi=0.1)
    st = SolverSettings(solver_type="panel3d", n_panels=6, n_chord=5)
    case = _prepare_case(ac.clone(), cond, st.clone())
    _solve_unit(case, ("h",), ("CL",))
    unit, cfg = case["solver"], case["cfg"]
    margin = _far_margin(unit, cfg)
    assert 0.0 < margin < _ASSEMBLY_STEP
    for step, crosses in ((margin / 100.0, False), (_ASSEMBLY_STEP, True)):
        differences = []
        for side in (-1.0, 1.0):
            pert = dataclasses.replace(cond, h=float(cond.h) * (1.0 + side * step))
            cfg_pert = _config_of(unit, pert)
            a_frozen, rhs_frozen = _ground_system(unit, cfg_pert, "sym", base_cfg=cfg)
            a_free, rhs_free = _ground_system(unit, cfg_pert, "sym")
            differences.append(max(float(np.max(np.abs(a_frozen - a_free))),
                                   float(np.max(np.abs(rhs_frozen - rhs_free)))))
        assert (max(differences) > 0.0) == crosses


@pytest.mark.gpu
def test_panel_gradients_gpu_ground() -> None:
    """The GPU float32 ground adjoint meets a 1e-5 per-component gate against the CPU float64 adjoint.

    The measured relative differences of the 14 components of the two GPU
    adjoint tests are 2.1e-8 to 2.9e-6, so the gate 1e-5 is at least 3.4
    times the worst measurement. Regression: the ground assembly folded the
    numpy strip system into a CUDA matrix, so ``index_add_`` got a numpy
    array.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    ac = vt.Aircraft(surfaces=[_wing()])
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=1.0)
    outs = ("CL", "CDi", "Cm")
    wrt = ("alpha", "h")
    on_gpu = vt.gradients(ac, cond, _settings(panel_backend="gpu"), outputs=outs, wrt=wrt)
    on_cpu = vt.gradients(ac, cond, _settings(panel_backend="numpy"), outputs=outs, wrt=wrt)
    assert on_gpu.precision_gradient == "float32"
    assert on_gpu.device == "cuda"
    for o in outs:
        assert on_gpu.values[o] == pytest.approx(on_cpu.values[o], rel=5e-3, abs=1e-6)
        for w in wrt:
            cpu = on_cpu.jacobian[o][w]
            diff = abs(on_gpu.jacobian[o][w] - cpu)
            # Measured relative differences are 2.1e-8 to 2.9e-6; the gate
            # 1e-5 is 3.4 times the worst of them.
            assert diff <= 1e-5 * max(abs(cpu), 1e-12), (o, w, diff, cpu)


@pytest.mark.gpu
def test_panel_gradients_gpu_ground_check() -> None:
    """check_gradients passes in ground effect on the GPU.

    The GPU solve runs in float64 here: in float32 the noise of the
    production solve is above the resolution of the check, and every
    component is skipped (no compared component). The float32 adjoint is
    covered by ``test_panel_gradients_gpu_ground`` above.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    ac = vt.Aircraft(surfaces=[_wing()])
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=1.0)
    old = vt.gpu.get_precision()
    vt.gpu.set_precision("float64")
    try:
        result = vt.check_gradients(
            ac, cond, _settings(panel_backend="gpu"),
            outputs=("CL", "CDi", "Cm"), wrt=("alpha", "h"), n_directions=1,
        )
    finally:
        vt.gpu.set_precision(old)
    assert result["pass"], result["reasons"]


def test_panel_gradient_result_record() -> None:
    """The gradient result records the values, the margin note and the counts."""
    ac = vt.Aircraft(surfaces=[_wing()])
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    res = vt.gradients(ac, cond, _settings(), outputs=("CL", "CD", "Cm"),
                       wrt=("alpha", "V_inf"))
    both = vt.gradients(ac, cond, _settings(), outputs=("CD", "CDi"), wrt=("alpha",))
    assert set(res.values) == {"CL", "CD", "Cm"}
    assert set(res.jacobian) == {"CL", "CD", "Cm"}
    assert both.jacobian["CD"]["alpha"] == both.jacobian["CDi"]["alpha"]
    # One transposed solve handles all outputs of a parity.
    assert res.n_adjoint == 1
    assert res.method == "adjoint"
    assert any("near/far choice" in n for n in res.notes)
    # The aircraft of the caller is not changed.
    assert ac.surfaces[0].semi_span == 3.0
