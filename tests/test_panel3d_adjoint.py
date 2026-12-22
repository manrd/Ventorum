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


def _wing(name: str = "Wing", semi_span: float = 3.0, chord: float = 1.0,
          shape: str = "2412") -> LiftingSurface:
    """Return a small rectangular wing."""
    return LiftingSurface(
        name=name,
        semi_span=semi_span,
        is_symmetric=True,
        sections=[WingSection(y_frac=e, chord=chord, shape=shape) for e in (0.0, 1.0)],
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


def _panel_all_values(ac, cond, st):
    """Return the production panel outputs of one condition."""
    res = vt.analyze(ac, cond, st)
    if isinstance(res, list):
        res = res[0]
    totals = res.totals
    return {
        "CL": float(totals.CL),
        "CY": float(totals.CY),
        "CDi": float(totals.CDi),
        "Cl": float(totals.Cl),
        "Cm": float(totals.Cm),
        "Cn": float(totals.Cn),
    }


@pytest.mark.parametrize("ref_y", [0.0, 0.3])
def test_panel_gradients_ground_lateral_match_full_mesh_differences(ref_y) -> None:
    """Lateral ground gradients on a half mesh match full-mesh central differences.

    At beta = 0 in ground effect the perturbed wake turns both halves to the
    same side, so the half-mesh mirror wake is not the production geometry.
    The adjoint uses the full-mesh assembly for the lateral input.

    The bound 1e-8 holds for this wing, not in general: the beta derivatives
    hold the round-off of the assembly difference (step 1e-5), which limits
    their accuracy to about 1e-7 (a swept wing and tail gives 3.2e-8 for
    dCY/dbeta, the same as the full-mesh adjoint). Here the largest measured
    difference on two platforms is 1.6e-9 (dCl/dbeta).
    """
    ac = vt.Aircraft(surfaces=[_wing(shape="0012")],
                     ref_point=np.array([0.5, ref_y, 0.0]))
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=0.8)
    st = SolverSettings(solver_type="panel3d", n_panels=4, n_chord=4, panel_backend="numpy")
    outs = ("CL", "CY", "CDi", "Cl", "Cm", "Cn")
    wrt = ("beta", "p", "r")
    grad = vt.gradients(ac, cond, st, outputs=outs, wrt=wrt)
    assert grad.symmetric and grad.n_adjoint == 2
    ref_st = st.clone()
    ref_st.use_symmetry = False
    # The loads are quadratic in the rates (Morino Kutta condition), so a rate
    # step has no truncation error and a large step only lowers the round-off.
    # The loads are not polynomials in beta: keep its small step.
    steps = {"beta": 1e-5, "p": 1e-2, "r": 1e-2}
    for name in wrt:
        x0 = float(getattr(cond, name))
        step = steps[name]
        plus = _panel_all_values(ac, dataclasses.replace(cond, **{name: x0 + step}), ref_st)
        minus = _panel_all_values(ac, dataclasses.replace(cond, **{name: x0 - step}), ref_st)
        for o in outs:
            fd = (plus[o] - minus[o]) / (2.0 * step)
            adj = grad.jacobian[o][name]
            # Relative error 1e-8 for components with a resolved reference;
            # symmetry zeros are checked below.
            if abs(fd) > 1e-9:
                assert abs(adj - fd) <= 1e-8 * abs(fd), (ref_y, name, o, adj, fd)
            else:
                assert abs(adj - fd) <= 1e-9, (ref_y, name, o, adj, fd)


def test_panel_gradients_ground_lateral_symmetry_zeros() -> None:
    """The lateral ground derivative keeps the symmetry zeros of a symmetric wing.

    The zeros are not exact: they hold the round-off of the full-mesh
    assembly difference (step 1e-5), as the full-mesh adjoint does. This
    rectangle gives about 2e-11, so the bound 1e-10 is specific to this
    case. A swept wing and tail gives dCL/dbeta -2.0e-9, which is 4e-10 of
    dCL/dalpha.
    """
    ac = vt.Aircraft(surfaces=[_wing(shape="0012")])
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=0.8)
    st = SolverSettings(solver_type="panel3d", n_panels=4, n_chord=4, panel_backend="numpy")
    grad = vt.gradients(ac, cond, st, outputs=("CL", "CDi", "Cm"), wrt=("beta",))
    for o in ("CL", "CDi", "Cm"):
        assert abs(grad.jacobian[o]["beta"]) <= 1e-10, (o, grad.jacobian[o]["beta"])


@pytest.mark.parametrize("ref_y", [0.3, -0.2])
def test_panel_gradients_free_air_off_plane_rates_match_full_mesh_differences(ref_y) -> None:
    """Free-air p and r gradients with an off-plane reference point match the full mesh.

    Regression: on a half mesh the antisymmetric system took the roll and
    yaw unit onsets about a reference point off the symmetry plane as
    antisymmetric. About such a point they also hold a symmetric part (a
    heave -p y_ref and a surge r y_ref), so dCL/dp, dCDi/dp and dCm/dp were
    almost zero. The production solve of a nonzero p or r uses the
    full-mesh sub-solver, so the reference is the full mesh.

    In free air the loads are quadratic in p and r (linear onset, quadratic
    pressure and Trefftz drag), so the central difference has no truncation
    error. Only the round-off of the solve remains: the measured relative
    differences are 2e-13 to 1.2e-10. Two components are zero by the shape
    of this wing (no panel faces sideways, so dCY/dp is zero; the section
    is symmetric, so a surge along the chord sheds no circulation and
    dCDi/dr is zero); the adjoint gives them below 1e-17.
    """
    ac = vt.Aircraft(surfaces=[_wing(shape="0012")],
                     ref_point=np.array([0.5, ref_y, 0.0]))
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    st = SolverSettings(solver_type="panel3d", n_panels=4, n_chord=4, panel_backend="numpy")
    outs = ("CL", "CY", "CDi", "Cl", "Cm", "Cn")
    wrt = ("p", "r")
    grad = vt.gradients(ac, cond, st, outputs=outs, wrt=wrt)
    assert grad.symmetric and grad.n_adjoint == 2
    ref_st = st.clone()
    ref_st.use_symmetry = False
    step = 1e-3
    for name in wrt:
        plus = _panel_all_values(ac, dataclasses.replace(cond, **{name: step}), ref_st)
        minus = _panel_all_values(ac, dataclasses.replace(cond, **{name: -step}), ref_st)
        for o in outs:
            fd = (plus[o] - minus[o]) / (2.0 * step)
            adj = grad.jacobian[o][name]
            if abs(fd) > 1e-9:
                assert abs(adj - fd) <= 1e-8 * abs(fd), (ref_y, name, o, adj, fd)
            else:
                assert abs(adj - fd) <= 1e-12, (ref_y, name, o, adj, fd)


@pytest.mark.gpu
def test_panel_gradients_gpu_ground_lateral() -> None:
    """The GPU float32 lateral ground adjoint meets the 1e-5 gate of the CPU one."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    ac = vt.Aircraft(surfaces=[_wing(shape="0012")])
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=1.0)
    outs = ("CL", "CY", "CDi", "Cl", "Cm", "Cn")
    wrt = ("beta", "p", "r")
    on_gpu = vt.gradients(ac, cond, _settings(panel_backend="gpu"), outputs=outs, wrt=wrt)
    on_cpu = vt.gradients(ac, cond, _settings(panel_backend="numpy"), outputs=outs, wrt=wrt)
    assert on_gpu.precision_gradient == "float32"
    assert on_gpu.device == "cuda"
    for o in outs:
        assert on_gpu.values[o] == pytest.approx(on_cpu.values[o], rel=5e-3, abs=1e-6)
        for w in wrt:
            cpu = on_cpu.jacobian[o][w]
            diff = abs(on_gpu.jacobian[o][w] - cpu)
            # Nonzero components differ by at most 3.3e-6 relative (gate
            # 1e-5). A symmetry zero has no relative scale of its own: its
            # measured absolute difference is 1.2e-12, against the 1e-11
            # floor of the 1e-6 scale used here. The gate 1e-5 is specific
            # to this wing: a swept wing and tail with the reference point
            # at y = 0.2 m gives 1.25e-5 for dCDi/dr (a small value,
            # 2.8e-5), inside the documented float32 gate of 1e-3.
            assert diff <= 1e-5 * max(abs(cpu), 1e-6), (o, w, diff, cpu)


@pytest.mark.gpu
def test_panel_gradients_gpu_free_air_off_plane_rates() -> None:
    """The GPU float32 free-air p and r gradients with an off-plane reference point are right.

    The free-air full-mesh source sums of these inputs are assembled on the
    host in float64; the GPU float32 factors give the adjoint vectors. The
    reference is the central difference of the production solve on the
    full mesh (CPU, float64), as in the CPU test above.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    ac = vt.Aircraft(surfaces=[_wing(shape="0012")], ref_point=np.array([0.5, 0.3, 0.0]))
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    outs = ("CL", "CY", "CDi", "Cl", "Cm", "Cn")
    wrt = ("p", "r")
    on_gpu = vt.gradients(ac, cond, _settings(panel_backend="gpu"), outputs=outs, wrt=wrt)
    assert on_gpu.precision_gradient == "float32"
    assert on_gpu.device == "cuda"
    ref_st = _settings(panel_backend="numpy")
    ref_st.use_symmetry = False
    step = 1e-3
    fd = {}
    for w in wrt:
        plus = _panel_all_values(ac, dataclasses.replace(cond, **{w: step}), ref_st)
        minus = _panel_all_values(ac, dataclasses.replace(cond, **{w: -step}), ref_st)
        fd[w] = {o: (plus[o] - minus[o]) / (2.0 * step) for o in outs}
    for o in outs:
        # dCY/dp and dCDi/dr are zero for this wing (no panel faces sideways,
        # and a surge along the chord of a symmetric section sheds no
        # circulation), so they have no relative scale of their own. They
        # use the largest derivative of the same output: float32 gives
        # them 5.9e-11 absolute, 3.7e-7 of that scale.
        scale = max(abs(fd[w][o]) for w in wrt)
        for w in wrt:
            diff = abs(on_gpu.jacobian[o][w] - fd[w][o])
            # Measured against the CPU float64 adjoint (which equals the
            # differences to 1e-10): at most 3.5e-7 relative for the nonzero
            # components (gate 1e-5, as the other GPU adjoint tests of this wing).
            assert diff <= 1e-5 * max(abs(fd[w][o]), scale), (o, w, diff, fd[w][o])


_GROUND_LONGITUDINAL_BASELINE = {
    "CL": {"alpha": 4.996241567375001, "h": -0.06262776115198543,
           "V_inf": -3.119206282153897e-14, "rho": -2.416812026394898e-12,
           "p": -2.0355271362162932e-13, "q": 0.11318960520063524,
           "r": 1.7578710040797093e-13},
    "CY": {"alpha": 9.401613752541132e-16, "h": -2.5672114589855918e-20,
           "V_inf": 3.3164196067412025e-17, "rho": -6.277283242807775e-17,
           "p": -0.00021887753000713708, "q": 2.9302380381066627e-20,
           "r": -0.00016223052235197588},
    "CDi": {"alpha": 0.13441737831261202, "h": 0.0007182764514530749,
            "V_inf": -3.0726289568239196e-16, "rho": -9.44067197810507e-15,
            "p": 0.0, "q": 0.0031342654147654414, "r": 0.0},
    "Cl": {"alpha": 1.725198774308178e-13, "h": -1.2473464073886087e-18,
           "V_inf": 4.655222362608648e-15, "rho": 1.206812119850516e-13,
           "p": -0.04692941797655385, "q": 5.653213531501994e-15,
           "r": 0.00500085732433663},
    "Cm": {"alpha": -1.2892681399643362, "h": 0.01813135236247687,
           "V_inf": 2.3595275039367536e-14, "rho": -3.3986419121178253e-13,
           "p": -7.63308118832379e-14,
           "q": -0.03886774987647108, "r": -1.1796208043183868e-13},
    "Cn": {"alpha": 3.204055882634598e-14, "h": -4.107520009832216e-19,
           "V_inf": -1.3158040619437277e-16, "rho": 5.280734486957732e-16,
           "p": -0.0024383295656538366, "q": 4.476417617444633e-16,
           "r": 6.762499812994552e-05},
}
_FREE_AIR_BASELINE = {
    "CL": {"alpha": 4.334711255963004, "beta": 2.1279271718143794e-12,
           "V_inf": -1.1905754160324022e-13, "rho": 8.307791340732462e-13,
           "p": 1.295165010850804e-13, "q": 0.0988926204724682,
           "r": 1.202749402720915e-13},
    "CY": {"alpha": -3.0769131127280073e-16, "beta": 0.015704519920909862,
           "V_inf": -1.783905606377673e-17, "rho": -1.54149975121826e-16,
           "p": 8.497434526855141e-18, "q": -1.532844633472263e-34,
           "r": -0.00018160188852359035},
    "CDi": {"alpha": 0.1598561819424013, "beta": 0.0,
            "V_inf": -1.4609624274242172e-16, "rho": 1.1800839972631338e-15,
            "p": 0.0, "q": 0.0036778644127306026, "r": 0.0},
    "Cl": {"alpha": -2.3487471302647934e-13, "beta": -0.01896707193914977,
           "V_inf": -1.1626058872589443e-14, "rho": -1.2932076895465012e-13,
           "p": -0.041544639682853914, "q": -4.005013996323177e-15,
           "r": 0.004399797204634384},
    "Cm": {"alpha": -1.0697947653305517, "beta": -2.0816768399219898e-13,
           "V_inf": 2.4537663567691936e-14, "rho": 2.265761274745217e-13,
           "p": -1.1563276180825018e-14, "q": -0.03417892689284612,
           "r": -5.088557938430472e-14},
    "Cn": {"alpha": -2.849717693809098e-15, "beta": 0.001052368808296404,
           "V_inf": -1.6998044457371082e-15, "rho": 2.2948706620326907e-15,
           "p": -0.001967901616253353, "q": -2.3424645805972157e-16,
           "r": 5.433757914673128e-05},
}


_PIN_OUTPUTS = ("CL", "CY", "CDi", "Cl", "Cm", "Cn")
_PIN_GROUND_WRT = ("alpha", "h", "V_inf", "rho", "p", "q", "r")
_PIN_FREE_WRT = ("alpha", "beta", "V_inf", "rho", "p", "q", "r")

#: Relative bound [-] of the pinned ground alpha and h derivatives on every
#: platform. These derivatives hold the round-off of the central difference
#: of the float64 assembly (relative step 1e-5, ``_ASSEMBLY_STEP``): an entry
#: that rounds one unit differently changes the difference by about
#: eps / step, and the adjoint solve amplifies that. Derivation of the bound:
#: a move of alpha or h by 1, 2, 3 or 4 ulps up or down (16 cases) changes
#: these derivatives by up to 5.2e-8 relative (dCDi/dh at h - 1 ulp; dCm/dh
#: 3.9e-8, dCL/dh 2.5e-8, the alpha derivatives at most 1.1e-9). Such a move
#: changes only the rounding of the assembled entries, as another math
#: library, BLAS or vector instruction set does. With 1, 2 and 4 BLAS threads
#: the change is at most 7.1e-15. The bound 3e-7 is 5.8 times the largest
#: measured change. The other pinned components do not use the assembly
#: difference. The rates, V_inf and rho keep 1e-12 relative with a 1e-12
#: absolute floor (largest measured share of the check 0.08 in free air and
#: 0.12 in ground effect).
_GROUND_ASSEMBLY_PIN_RTOL = 3e-7

#: Bound [-] of the pinned free-air alpha and beta derivatives, relative with
#: a floor of the same size. They hold the round-off of a central difference
#: of the loads (step 1e-4 rad): one rounding unit of CL (5.6e-17) gives about
#: 5.6e-13 in dCL/dalpha, and several of them add. A move of alpha or V_inf by
#: 1 to 4 ulps changes them by up to 1.45 times 1e-12 on a second platform
#: (Zen 2); the largest change is 0.15 of this bound.
_FREE_ANGLE_PIN_TOL = 1e-11


def _pin_case(cond, wrt):
    """Return the gradients of the pinned wing for one condition."""
    ac = vt.Aircraft(surfaces=[_wing(shape="0012")])
    st = SolverSettings(solver_type="panel3d", n_panels=4, n_chord=4, panel_backend="numpy")
    return vt.gradients(ac, cond, st, outputs=_PIN_OUTPUTS, wrt=wrt)


def _assert_pins(grad, cond, wrt, baseline) -> None:
    """Compare the gradients of one pinned condition with their pins.

    The ground alpha and h derivatives use ``_GROUND_ASSEMBLY_PIN_RTOL``,
    the free-air alpha and beta derivatives ``_FREE_ANGLE_PIN_TOL``.
    The other components keep 1e-12 relative with an explicit 1e-12
    absolute floor (the default floor of ``pytest.approx``).
    """
    for o in _PIN_OUTPUTS:
        for w in wrt:
            want = baseline[o][w]
            got = grad.jacobian[o][w]
            if abs(want) < 1e-10:
                assert abs(got) <= 1e-9, (o, w, got, want)
            elif cond.h is not None and w in ("alpha", "h"):
                assert abs(got - want) <= _GROUND_ASSEMBLY_PIN_RTOL * abs(want), (o, w, got, want)
            elif cond.h is None and w in ("alpha", "beta"):
                assert abs(got - want) <= _FREE_ANGLE_PIN_TOL * max(abs(want), 1.0), (o, w, got, want)
            else:
                assert got == pytest.approx(want, rel=1e-12, abs=1e-12), (o, w, got, want)


def test_panel_gradient_parity_for_untouched_paths() -> None:
    """Pin the ground longitudinal and free-air gradients of the half-mesh adjoint."""
    ground = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=0.8)
    free = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    for cond, wrt, baseline in (
        (ground, _PIN_GROUND_WRT, _GROUND_LONGITUDINAL_BASELINE),
        (free, _PIN_FREE_WRT, _FREE_AIR_BASELINE),
    ):
        _assert_pins(_pin_case(cond, wrt), cond, wrt, baseline)


def test_panel_gradient_pins_accept_assembly_round_off() -> None:
    """The ground pins accept the round-off of a one-ulp move of the height.

    A move of h by one ulp changes only the rounding of the assembled ground
    entries, as another math library or BLAS does: the pin check must accept
    it. The move h - 1 ulp gives the largest measured change of the ground
    alpha and h derivatives (5.2e-8 relative, dCDi/dh).
    """
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=float(np.nextafter(0.8, 0.0)))
    _assert_pins(_pin_case(cond, _PIN_GROUND_WRT), cond, _PIN_GROUND_WRT,
                 _GROUND_LONGITUDINAL_BASELINE)
