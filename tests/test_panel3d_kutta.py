# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for the Ventorum-3DP pressure Kutta condition option.

Published sources
-----------------
* Kinnas, S. A. and Hsin, C. Y., 1992, Boundary element method for the
  analysis of the unsteady flow around extreme propeller geometries,
  AIAA Journal, Vol. 30, No. 3 (iterative pressure Kutta).
* Katz, J. and Plotkin, A., 2001, Low-Speed Aerodynamics, 2nd ed.,
  Cambridge University Press, section 12.4 (the Kutta condition).
* Maskew, B., 1987, Program VSAERO Theory Document, NASA CR-4023.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg

from ventorum.airfoil import airfoil
from ventorum.core.datatypes import FlightCondition, LiftingSurface, WingSection
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.solver import PanelSolver


def _naca0012_coordinates(n: int = 61) -> np.ndarray:
    """Selig ordered unit-chord coordinates of a NACA 0012 section."""
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * 0.12 * (
        0.2969 * np.sqrt(np.maximum(x, 1e-12))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )
    upper = np.column_stack([x, yt])[::-1]
    lower = np.column_stack([x, -yt])[1:]
    return np.vstack([upper, lower])


def _naca2412_coordinates(n: int = 61) -> np.ndarray:
    """Selig ordered unit-chord coordinates of a NACA 2412 section.

    Thickness follows the NACA 4-digit thickness equation. Camber follows
    the NACA 4-digit camber line with maximum camber 2 percent at 40 percent
    chord. The section is the sum of camber and thickness on the x stations.
    """
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * 0.12 * (
        0.2969 * np.sqrt(np.maximum(x, 1e-12))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )
    m_camber = 0.02
    p_camber = 0.4
    yc = np.where(
        x < p_camber,
        m_camber / p_camber**2 * (2.0 * p_camber * x - x**2),
        m_camber / (1.0 - p_camber) ** 2 * ((1.0 - 2.0 * p_camber) + 2.0 * p_camber * x - x**2),
    )
    upper = np.column_stack([x, yc + yt])[::-1]
    lower = np.column_stack([x, yc - yt])[1:]
    return np.vstack([upper, lower])


def _rectangular_wing_surface(semi_span: float = 4.0, chord: float = 1.0) -> LiftingSurface:
    """Symmetric rectangular wing surface definition (AR 8 with defaults)."""
    return LiftingSurface(
        name="Wing",
        semi_span=semi_span,
        sections=[
            WingSection(y_frac=0.0, chord=chord),
            WingSection(y_frac=1.0, chord=chord),
        ],
        is_symmetric=True,
    )


def _te_jump(solver: PanelSolver, cp: np.ndarray) -> float:
    """Maximum trailing-edge pressure jump over the solved mesh strips."""
    up_idx = np.asarray(solver.wake.wake_up)
    lo_idx = np.asarray(solver.wake.wake_lo)
    return float(np.max(np.abs(cp[up_idx] - cp[lo_idx])))


def test_pressure_kutta_at_a_tapered_wing_root():
    """A trailing-edge kink must not cause a large pressure jump or unload the root."""
    wing = LiftingSurface(
        semi_span=3.0,
        sections=[WingSection(y_frac=0.0, chord=1.0, x_le=0.0),
                  WingSection(y_frac=1.0, chord=0.4, x_le=0.0)],
    )
    mesh = mesh_lifting_surface(wing, airfoil("2412").coords, n_chord=12, n_span=6, half=True)
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    morino = PanelSolver(mesh, backend="numpy")
    linear = morino.solve(cond)
    pressure = PanelSolver(mesh, backend="numpy", kutta="pressure").solve(cond)
    assert _te_jump(morino, linear.cp) < 0.05
    assert pressure.kutta_converged
    assert pressure.CL == pytest.approx(linear.CL, rel=0.04)
    assert pressure.CDi_trefftz == pytest.approx(linear.CDi_trefftz, rel=0.08)
    np.testing.assert_allclose(pressure.mu_w, linear.mu_w, rtol=0.05)


# Default (Morino) run stored after the change to the node-based surface
# gradient with sharp edges at the panel kind changes. The doublets and the
# Trefftz drag equal the run of the first solver version; the pressure
# values follow the present gradient method. The pressure values were
# stored again after the change to least-squares node values in the
# surface gradient: with the previous inverse-distance node values
# (_build_surface_gradient_operator_shepard) the run gives the previous
# stored values to 5e-13 relative, so only the gradient moves them. On this
# coarse mesh (8 chordwise panels) the near-field pressure drag is about
# 1.9 times the Trefftz drag (it was negative before); the trust score
# gives a note below 16 chordwise panels. CDi_trefftz was stored again
# after the change to the VLM Trefftz evaluation point and per-strip core
# (old: 0.004233828611102339). It was stored again after the merge of the
# trailing vortices per trace node with one core per node from the
# shortest adjacent strip (old: 0.004823228167026525).
# The pressure and velocity values use the inverse-distance fit at
# the trailing edge. Smooth section interpolation changes the mesh
# between input stations, so the doublets and Trefftz drag also change.
_STORED_MORINO = {
    "CL": 0.33177065331434835,
    "CD_pressure": 0.008032930866348507,
    "CDi_trefftz": 0.004823618722812586,
    "Cm": -0.07969232033658903,
    "cp_sum": -32.96724435758726,
    "cp_abs_sum": 68.07946796355539,
    "cp_0": -0.927502312096439,
    "cp_100": -0.40749777704814605,
    "mu_abs_sum": 783.1417036824207,
    "velocity_abs_sum": 16302.441491172614,
}


def test_default_morino_matches_stored_run():
    """Verify the default option against a stored Morino run.

    The default and an explicit ``kutta="morino"`` give the same result bit
    for bit, and both equal the stored run. On the machine that stored the
    values they are equal bit for bit; the test allows 1e-12 relative
    (1e-15 absolute for the coefficients near zero), because other LAPACK
    and BLAS builds can round the last bits differently.
    """
    surf = _rectangular_wing_surface()
    coords = _naca0012_coordinates(61)
    mesh = mesh_lifting_surface(surf, coords, n_chord=8, n_span=8)
    cond = FlightCondition(V_inf=50.0, alpha=np.radians(4.0))

    solver_default = PanelSolver(mesh, far_ratio=np.inf)
    res_default = solver_default.solve(cond)

    solver_morino = PanelSolver(mesh, far_ratio=np.inf, kutta="morino")
    res_morino = solver_morino.solve(cond)

    assert res_default.CL == res_morino.CL
    assert res_default.CD_pressure == res_morino.CD_pressure
    assert res_default.CDi_trefftz == res_morino.CDi_trefftz
    assert np.array_equal(res_default.cp, res_morino.cp)
    assert np.array_equal(res_default.mu, res_morino.mu)
    assert np.array_equal(res_default.sigma, res_morino.sigma)
    assert np.array_equal(res_default.velocity, res_morino.velocity)
    assert res_default.kutta == "morino"
    assert res_morino.kutta_iters == 0

    stored = _STORED_MORINO
    for name in ("CL", "CD_pressure", "CDi_trefftz", "Cm"):
        assert getattr(res_default, name) == pytest.approx(stored[name], rel=1e-12), name
    for name in ("CY", "Cl", "Cn"):
        assert abs(getattr(res_default, name)) < 1e-13, name
    assert float(np.sum(res_default.cp)) == pytest.approx(stored["cp_sum"], rel=1e-12)
    assert float(np.sum(np.abs(res_default.cp))) == pytest.approx(stored["cp_abs_sum"], rel=1e-12)
    assert float(res_default.cp[0]) == pytest.approx(stored["cp_0"], rel=1e-12)
    assert float(res_default.cp[100]) == pytest.approx(stored["cp_100"], rel=1e-12)
    assert float(np.sum(np.abs(res_default.mu))) == pytest.approx(stored["mu_abs_sum"], rel=1e-12)
    assert float(np.sum(np.abs(res_default.velocity))) == pytest.approx(
        stored["velocity_abs_sum"], rel=1e-12
    )


def _run_pressure_case(coords: np.ndarray, label: str) -> None:
    """Run one pressure Kutta case with factorization counting."""
    surf = _rectangular_wing_surface()
    mesh = mesh_lifting_surface(surf, coords, n_chord=10, n_span=10)
    cond = FlightCondition(V_inf=50.0, alpha=np.radians(4.0))

    solver_morino = PanelSolver(mesh, far_ratio=np.inf, kutta="morino")
    res_morino = solver_morino.solve(cond)

    calls = {"n": 0}
    orig = scipy.linalg.lu_factor

    def counting(a, *args, **kwargs):
        calls["n"] += 1
        return orig(a, *args, **kwargs)

    scipy.linalg.lu_factor = counting
    try:
        # The test counts SciPy factorizations: hold the CPU LU at SciPy.
        solver = PanelSolver(mesh, far_ratio=np.inf, kutta="pressure", cpu_lu="scipy")
        res = solver.solve(cond)
    finally:
        scipy.linalg.lu_factor = orig

    jump = _te_jump(solver, res.cp)
    print(f"{label}: Morino CL={res_morino.CL:.6f}, pressure CL={res.CL:.6f}")
    print(f"{label}: iters={res.kutta_iters}, residual={res.kutta_residual:.3e}, jump={jump:.3e}")
    assert calls["n"] == 1, f"factorization count is {calls['n']}, expected 1"
    assert solver.factorization_count == 1
    assert res.kutta_iters <= 20
    assert jump < 1e-6
    assert res.kutta_residual < 1e-6
    assert abs(res.CL - res_morino.CL) / abs(res_morino.CL) < 0.05


def test_pressure_kutta_naca0012():
    """Verify pressure Kutta removes the trailing-edge jump on NACA 0012."""
    _run_pressure_case(_naca0012_coordinates(61), "NACA0012")


def test_pressure_kutta_naca2412():
    """Verify pressure Kutta removes the trailing-edge jump on NACA 2412."""
    _run_pressure_case(_naca2412_coordinates(61), "NACA2412")


def test_symmetric_alpha_zero_matches_morino():
    """Verify pressure equals Morino to 1e-10 on a symmetric wing at alpha 0."""
    surf = _rectangular_wing_surface()
    coords = _naca0012_coordinates(61)
    # The square-root floor lifts the single shared nose point [m].
    # Put it on the symmetry plane for this identity only.
    coords[len(coords) // 2, 1] = 0.0
    np.testing.assert_array_equal(coords[:, 1], -coords[::-1, 1])
    mesh = mesh_lifting_surface(surf, coords, n_chord=8, n_span=8)
    cond = FlightCondition(V_inf=50.0, alpha=0.0)

    solver_morino = PanelSolver(mesh, far_ratio=np.inf, kutta="morino")
    res_morino = solver_morino.solve(cond)

    solver = PanelSolver(mesh, far_ratio=np.inf, kutta="pressure")
    res = solver.solve(cond)

    assert abs(res.CL - res_morino.CL) < 1e-10
    assert np.max(np.abs(res.cp - res_morino.cp)) < 1e-10
    assert np.max(np.abs(res.mu - res_morino.mu)) < 1e-10


def test_alpha_zero_with_the_original_leading_edge_offset():
    """Check the zero-step fit on the original, slightly asymmetric mesh."""
    surf = _rectangular_wing_surface()
    coords = _naca0012_coordinates(61)
    assert coords[len(coords) // 2, 1] > 0.0
    mesh = mesh_lifting_surface(surf, coords, n_chord=8, n_span=8)
    cond = FlightCondition(V_inf=50.0, alpha=0.0)
    solver = PanelSolver(mesh, far_ratio=np.inf, kutta="morino")
    morino = solver.solve(cond)
    result = PanelSolver(mesh, far_ratio=np.inf, kutta="pressure").solve(cond)
    assert result.kutta_converged and result.kutta_iters == 0
    np.testing.assert_allclose(result.mu, morino.mu, atol=1e-10, rtol=0)
    assert result.kutta_panel_residual == pytest.approx(morino.kutta_residual, abs=1e-12)

    # At zero correction the two extrapolated potential increments
    # must agree. The edge runs along y. The centroid-to-edge vectors
    # are transverse, so the other side fixes the transverse speed.
    up, lo, a, b = mesh.wake_edges.T
    vel = morino.velocity.copy()
    for u, l, i, j in zip(up, lo, a, b):
        target, other = (u, l) if abs(vel[u, 1]) <= abs(vel[l, 1]) else (l, u)
        mid = (mesh.nodes[i] + mesh.nodes[j]) / 2
        r = mid - solver.centroids[target]
        s = mid - solver.centroids[other]
        increment = cond.V_inf * s[0] - vel[other] @ s
        transverse = cond.V_inf * r[0] - increment
        vel[target] += (transverse - vel[target] @ r) * r / (r @ r)
    cp = 1.0 - np.sum(vel**2, axis=1) / cond.V_inf**2
    cl = -np.sum(cp * solver.areas * solver.normals[:, 2]) / solver.S_ref
    assert abs(result.CL - cl) < 1e-10
    assert np.max(np.abs(result.cp - cp)) < 1e-10
    assert np.max(np.abs(result.cp - morino.cp)) > 1e-10


def test_pressure_kutta_half_mesh():
    """Verify pressure Kutta converges on the solved half mesh."""
    surf = _rectangular_wing_surface()
    coords = _naca0012_coordinates(51)
    mesh = mesh_lifting_surface(surf, coords, n_chord=8, n_span=6, half=True)
    cond = FlightCondition(V_inf=50.0, alpha=np.radians(4.0))

    solver = PanelSolver(mesh, far_ratio=np.inf, kutta="pressure")
    res = solver.solve(cond)

    jump = _te_jump(solver, res.cp)
    assert res.kutta_iters <= 20
    assert jump < 1e-6
    assert res.kutta_residual < 1e-6


def test_pressure_kutta_ground():
    """Verify pressure Kutta converges in ground effect on the solved mesh."""
    surf = _rectangular_wing_surface()
    coords = _naca0012_coordinates(51)
    mesh = mesh_lifting_surface(surf, coords, n_chord=8, n_span=6)
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=1.0)

    solver = PanelSolver(mesh, far_ratio=np.inf, kutta="pressure")
    res = solver.solve(cond)

    jump = _te_jump(solver, res.cp)
    assert res.kutta_iters <= 20
    assert jump < 1e-6
    assert res.kutta_residual < 1e-6


def test_pressure_kutta_half_mesh_asymmetric_equals_full_mesh():
    """Verify the pressure Kutta on a half mesh with sideslip and roll rate.

    The flow is not symmetric, so the wake corrections of the left and the
    right strips differ. The half mesh solves them with its symmetric and
    antisymmetric factorizations (no new factorization) and must equal the
    full-mesh pressure Kutta solve to 1e-10.
    """
    surf = _rectangular_wing_surface()
    coords = _naca0012_coordinates(51)
    mesh_half = mesh_lifting_surface(surf, coords, n_chord=8, n_span=6, half=True)
    mesh_full = mesh_lifting_surface(surf, coords, n_chord=8, n_span=6, half=False)
    cond = FlightCondition(V_inf=50.0, alpha=np.radians(4.0), beta=np.radians(5.0), p=0.5)

    solver_half = PanelSolver(mesh_half, far_ratio=np.inf, kutta="pressure")
    res_half = solver_half.solve(cond)
    res_full = PanelSolver(mesh_full, far_ratio=np.inf, kutta="pressure").solve(cond)

    assert res_half.kutta_converged and res_full.kutta_converged
    assert solver_half.factorization_count == 2
    n_half = len(mesh_half.panels)
    for name in ("CL", "CD_pressure", "CDi_trefftz", "CY", "Cl", "Cm", "Cn"):
        assert abs(getattr(res_half, name) - getattr(res_full, name)) < 1e-10, name
    assert np.max(np.abs(res_half.cp - res_full.cp[:n_half])) < 1e-10
    assert np.max(np.abs(res_half.mu - res_full.mu[:n_half])) < 1e-10
    n_strips = len(res_half.mu_w)
    assert np.max(np.abs(res_half.mu_w - res_full.mu_w[:n_strips])) < 1e-10
    # The right and left trailing edges of the full mesh carry no pressure jump.
    full_jump = np.abs(res_full.cp[mesh_full.wake_edges[:, 0]] - res_full.cp[mesh_full.wake_edges[:, 1]])
    assert float(np.max(full_jump)) < 1e-6


def test_pressure_sensitivity_cached_per_configuration_and_symmetry_case():
    """Verify the pressure Kutta wake response is solved once per symmetry case.

    The response depends only on the configuration and on the symmetry case
    of the flow. Four conditions in one configuration (three symmetric, one
    with sideslip) need two solves on a half mesh. The results must equal
    the results of one new solver per condition to round-off.
    """
    surf = _rectangular_wing_surface()
    coords = _naca0012_coordinates(51)
    mesh = mesh_lifting_surface(surf, coords, n_chord=8, n_span=6, half=True)
    conds = [
        FlightCondition(V_inf=50.0, alpha=np.radians(2.0)),
        FlightCondition(V_inf=50.0, alpha=np.radians(4.0), beta=np.radians(5.0)),
        FlightCondition(V_inf=50.0, alpha=np.radians(6.0)),
        FlightCondition(V_inf=40.0, alpha=np.radians(3.0)),
    ]

    solver = PanelSolver(mesh, far_ratio=np.inf, kutta="pressure")
    calls = []
    original = solver._pressure_sensitivity

    def counted(cfg, coeffs):
        calls.append(1)
        return original(cfg, coeffs)

    solver._pressure_sensitivity = counted
    batch = solver.solve_conditions(conds)
    assert len(calls) == 2
    # A second call in the same configuration reuses the cached response.
    solver.solve_conditions(conds[:1])
    assert len(calls) == 2

    for cond, res in zip(conds, batch):
        ref = PanelSolver(mesh, far_ratio=np.inf, kutta="pressure").solve(cond)
        for name in ("CL", "CD_pressure", "CDi_trefftz", "CY", "Cl", "Cm", "Cn"):
            assert abs(getattr(res, name) - getattr(ref, name)) < 1e-12, name
        assert np.max(np.abs(res.cp - ref.cp)) < 1e-12
        assert np.max(np.abs(res.mu_w - ref.mu_w)) < 1e-12


def _singular_diagnostics(kres, jacobians: list[np.ndarray]) -> str:
    """Return the state of a pressure Kutta solve for the message of a failed check."""
    import platform

    import threadpoolctl

    lines = [f"n_iters {kres.n_iters}, residual {kres.residual!r}, converged {kres.converged}, "
             f"lstsq_steps {kres.lstsq_steps}, machine {platform.machine()} {platform.processor()}"]
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as feats
        lines.append("numpy CPU features: " + " ".join(k for k, v in feats.items() if v and k.startswith("AVX")))
    except ImportError:
        lines.append("numpy CPU features: unknown")
    lines += [f"BLAS {d.get('internal_api')} {d.get('version')} {d.get('architecture')}"
              for d in threadpoolctl.threadpool_info() if d.get("user_api") == "blas"]
    for k, jac in enumerate(jacobians):
        lines.append(f"Jacobian {k}: {jac.tolist()!r}, rows equal {np.array_equal(jac[0], jac[1])}, "
                     f"columns equal {np.array_equal(jac[:, 0], jac[:, 1])}, det {np.linalg.det(jac)!r}")
    return "; ".join(lines)


@pytest.mark.parametrize("kernel_rounding", [False, True])
def test_singular_newton_jacobian_counts_the_least_squares_steps(monkeypatch, kernel_rounding):
    """Verify a singular Newton Jacobian is counted in the result.

    Two unknowns with the same sensitivity column and the same
    trailing-edge pair make the Jacobian singular. The iteration takes the
    least-squares step and the result counts it.

    With ``kernel_rounding`` the solve sees the rounding of an OpenBLAS
    kernel that leaves a pivot of about 1e-17 instead of 0 (SkylakeX on the
    CI runners): it gives no error. The singular test must not depend on it.
    """
    from ventorum.panel3d.kutta import solve_pressure_kutta
    from ventorum.panel3d.solver import _condition_arrays

    surf = _rectangular_wing_surface()
    mesh = mesh_lifting_surface(surf, _naca0012_coordinates(51), n_chord=8, n_span=6)
    cond = FlightCondition(V_inf=50.0, alpha=np.radians(4.0))
    solver = PanelSolver(mesh, far_ratio=np.inf, kutta="pressure")
    res = solver.solve(cond)
    assert res.kutta_lstsq_steps == 0
    cfg = next(iter(solver._configs.values()))
    _, z_full, up, lo, _ = cfg.pressure_wake["sym"]
    coeffs = _condition_arrays([cond])[0][0]
    mu_full0 = cfg.unit_mu @ coeffs
    onset = solver._condition_velocity(cond, solver._full_geom.centroid)
    jacobians: list[np.ndarray] = []
    real_solve = np.linalg.solve

    def recording_solve(a, b):
        jacobians.append(np.array(a, copy=True))
        if kernel_rounding:
            a = np.asarray(a, dtype=float) + 1e-16 * np.abs(a).max() * np.eye(len(a))
        return real_solve(a, b)

    monkeypatch.setattr(np.linalg, "solve", recording_solve)
    kres = solve_pressure_kutta(
        mu_full0, z_full[:, [0, 0]], solver._grad_op, up[[0, 0]], lo[[0, 0]],
        solver._full_geom.normal, onset, float(cond.V_inf),
    )
    monkeypatch.undo()
    assert kres.lstsq_steps >= 1, _singular_diagnostics(kres, jacobians)
    assert kres.lstsq_steps <= kres.n_iters


def test_numerical_rank_test_of_the_newton_jacobian():
    """The singular test uses the singular values, not an exact zero pivot."""
    from ventorum.panel3d.kutta import _numerically_singular

    a = 0.36463807605379106  # the Jacobian entry of the CI runner
    assert _numerically_singular(np.array([[a, a], [a, a]]))
    assert _numerically_singular(np.zeros((3, 3)))
    assert not _numerically_singular(np.eye(4))
    assert not _numerically_singular(np.array([[1.0, 0.0], [0.0, 1e-12]]))
    # A value that is not finite is not tested and raises no error.
    assert not _numerically_singular(np.full((2, 2), np.nan))
    assert not _numerically_singular(np.full((2, 2), np.inf))


def test_non_finite_trailing_edge_speed_stops_not_converged():
    """A trailing-edge speed that is not finite stops the iteration, with no error.

    The singular test used to run an SVD on the non-finite Jacobian, which
    raised "SVD did not converge".
    """
    from ventorum.panel3d.kutta import solve_pressure_kutta
    from ventorum.panel3d.solver import _condition_arrays

    surf = _rectangular_wing_surface()
    mesh = mesh_lifting_surface(surf, _naca0012_coordinates(51), n_chord=8, n_span=6)
    cond = FlightCondition(V_inf=50.0, alpha=np.radians(4.0))
    solver = PanelSolver(mesh, far_ratio=np.inf, kutta="pressure")
    solver.solve(cond)
    cfg = next(iter(solver._configs.values()))
    _, z_full, up, lo, _ = cfg.pressure_wake["sym"]
    coeffs = _condition_arrays([cond])[0][0]
    mu_full0 = cfg.unit_mu @ coeffs
    onset = np.array(solver._condition_velocity(cond, solver._full_geom.centroid), dtype=float)
    onset[up[0]] = np.nan
    kres = solve_pressure_kutta(
        mu_full0, z_full, solver._grad_op, up, lo, solver._full_geom.normal, onset, float(cond.V_inf),
    )
    assert not kres.converged
    assert kres.lstsq_steps == 0
