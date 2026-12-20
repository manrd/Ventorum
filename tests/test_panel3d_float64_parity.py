"""Separate float64 assembly errors from solve errors on a swept wing.

Use the separate NumPy influence matrices as the reference. Check the
pivoted factorization and each solve by substitution (Higham, Accuracy
and Stability of Numerical Algorithms, 2nd ed., 2002, chapters 7 and 9).
"""

from dataclasses import replace

import numpy as np
import pytest

from ventorum import gpu
from ventorum.airfoil import airfoil
from ventorum.core.datatypes import FlightCondition, LiftingSurface, WingSection
from ventorum.panel3d import kernels
from ventorum.panel3d.images import reflect_panels_plane
from ventorum.panel3d.kutta import strip_influence_matrix
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.solver import PanelSolver, _fold_wake


@pytest.fixture(params=[
    "numba", pytest.param("warp", marks=pytest.mark.gpu), pytest.param("torch", marks=pytest.mark.gpu),
])
def backend(request):
    """Select one float64 backend and restore the kernel setting after the test."""
    if request.param == "numba":
        yield "numba"
        return
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or (request.param == "warp" and not gpu.warp_available()):
        pytest.skip(f"The {request.param} CUDA kernels are not available.")
    previous = gpu.get_kernel_backend()
    try:
        gpu.set_kernel_backend(request.param)
        assert gpu.kernel_backend("panel3d") == request.param
        yield "gpu"
    finally:
        gpu.set_kernel_backend(previous)


def _wing(ns, nc, sweep):
    """Return the right half of a wing with span 5 m, chord 1 m and sweep in deg."""
    wing = LiftingSurface(
        semi_span=2.5, sweep_le=np.radians(sweep), spacing="uniform",
        sections=[WingSection(y_frac=y, chord=1.0) for y in (0.0, 1.0)],
    )
    return mesh_lifting_surface(wing, airfoil("0012", n_points=73).coords, n_chord=nc, n_span=ns, half=True)


def _host(array):
    """Return a NumPy view of a host array or a copy of a device array."""
    return array if isinstance(array, np.ndarray) else array.cpu().numpy()


# The perturbation bound has four round-off terms. Allow a factor 4 for
# each term: the 2-norm adds the errors of n rows, and a half mesh adds
# the mirror influences in a different order than the full mesh.
_ROUND_OFF_FACTOR = 16


def _check(actual, expected, stage):
    """Check one array to 1e-12 relative to its largest entry, with a 1e-14 floor."""
    actual = _host(actual)
    assert actual.dtype == expected.dtype == np.float64
    assert actual.shape == expected.shape
    error = np.max(np.abs(actual - expected))
    limit = max(1e-14, 1e-12 * np.max(np.abs(expected)))
    assert error <= limit, f"{stage}: {error:.3e} > {limit:.3e}"


def _check_lu(factors, matrix):
    """Check the factors with the returned row exchanges: P A = L U.

    This check does not show that the backend exchanged rows. It shows
    that the factors and the returned pivots are consistent. Partial
    pivoting also gives multipliers with |L| <= 1.
    """
    lu, pivots = map(_host, factors)
    assert lu.dtype == np.float64
    assert np.max(np.abs(np.tril(lu, -1))) <= 1. + 1e-12
    if not isinstance(factors[0], np.ndarray):
        pivots = pivots - 1  # PyTorch numbers the rows from one.
    rows = np.arange(len(matrix))
    for i, j in enumerate(pivots):
        rows[i], rows[j] = rows[j], rows[i]
    lower = np.tril(lu, -1) + np.eye(len(matrix))
    _check(lower @ np.triu(lu), matrix[rows], "pivoted LU")


def _check_solutions(a, b, x, matrix, rhs, unit):
    """Check each solve stage, then bound the difference of the solutions per column."""
    for k in range(b.shape[1]):
        _check(a @ x[:, k], b[:, k], f"NumPy solve {k}")
        _check(rhs[:, k], b[:, k], f"right-hand side {k}")
        _check(matrix @ unit[:, k], rhs[:, k], f"solve {k}")

    def norm(columns):
        return np.linalg.norm(columns, axis=0)

    # The stage checks above are the protection against a wrong backend.
    # The bound below explains the remaining difference of the solutions:
    # A (unit - x) = delta_b - delta_A unit + r_ref - r_backend.
    # The bound contains the residual of the backend solve, so a wrong
    # solution also makes the bound large. Thus also require that the
    # bound is at round-off scale: each of the four terms is the round-off
    # of a float64 sum of n products, of order n eps ||A|| ||x||. Divided
    # by sigma_min, each term is of order n eps kappa_2(A) ||x||.
    # The factor of this scale is _ROUND_OFF_FACTOR.
    singular = np.linalg.svd(a, compute_uv=False)
    sigma_min = singular[-1]
    residuals = norm(b - a @ x) + norm(rhs - matrix @ unit)
    bound = (norm(rhs - b) + norm((matrix - a) @ unit) + residuals) / sigma_min
    assert np.all(np.isfinite(bound))
    assert np.all(norm(unit - x) <= np.maximum(1e-14, bound))
    scale = len(a) * np.finfo(float).eps * singular[0] / sigma_min * norm(x)
    assert np.all(bound <= _ROUND_OFF_FACTOR * scale)


def _capture_systems(solver, cfg, parities, monkeypatch):
    """Save the unmodified matrix and signed right-hand sides before each solve."""
    matrices = []
    systems = {}
    factorize = solver._factorize
    solve = solver._unit_solutions

    def capture(matrix):
        matrices.append(_host(matrix).copy())
        return factorize(matrix)

    def capture_rhs(config, lu, sums, cols, parity, *images):
        systems[parity] = matrices.pop(), -_host(sums)
        solve(config, lu, sums, cols, parity, *images)

    monkeypatch.setattr(solver, "_factorize", capture)
    monkeypatch.setattr(solver, "_unit_solutions", capture_rhs)
    solver._ensure_direct(cfg, parities)
    assert list(systems) == parities
    return systems


@pytest.mark.parametrize("height", [None, 0.8], ids=["free", "ground"])
def test_full_and_half_unit_systems(backend, height, monkeypatch):
    """Check all six unit onsets, both mirror signs and the wake columns."""
    half = PanelSolver(_wing(4, 8, 33.), backend=backend, dtype="float64", cpu_lu="scipy",
                       kutta="pressure", n_wake=3)
    full = half._full_mesh_solver()
    condition = FlightCondition(V_inf=30., alpha=np.radians(4.), p=0.2, r=0.1, h=height)
    full_cfg = full._new_config(*full._config_key(condition, None))
    wake = full_cfg.wake
    points = full.centroids
    # The default far ratio of the 3D panel solver changed from 5 to 6 (the
    # accuracy rule of the far-field card), so this independent reference
    # assembly uses the ratio of the solver it checks.
    b, a = kernels.influence_matrices(points, full.body_verts, far_ratio=full.far_ratio)
    d = kernels.doublet_potential(points, wake.panels, far_ratio=full.far_ratio)
    if full_cfg.ground is not None:
        bg, ag = kernels.influence_matrices(
            points, reflect_panels_plane(full.body_verts, *full_cfg.ground), far_ratio=full.far_ratio)
        b += bg
        a += ag
        d += kernels.doublet_potential(
            points, reflect_panels_plane(wake.panels, *full_cfg.ground), far_ratio=full.far_ratio)
    strips = strip_influence_matrix(d, wake.strip_panel_indices)
    a[:, wake.wake_up] += strips
    a[:, wake.wake_lo] -= strips
    rhs = -b @ full._unit_sigma
    full_reference = np.linalg.solve(a, rhs)

    for solver, parities in ((full, ["full"]), (half, ["sym", "asym"])):
        cfg = solver._new_config(*solver._config_key(condition, None))
        systems = _capture_systems(solver, cfg, parities, monkeypatch)
        n = len(solver.centroids)
        reference = np.empty_like(full_reference)
        for parity, (matrix, actual_rhs) in systems.items():
            sign, cols = solver._parity_sign_cols(parity)
            expected = a[:n, :n]
            if solver.mesh.half:
                expected = expected + sign * a[:n, n:]
            _check(matrix, expected, parity + " matrix with wake")
            _check_lu(cfg.systems[parity], matrix)
            x = full_reference[:n, cols]
            _check_solutions(expected, rhs[:n, cols], x, matrix, actual_rhs, cfg.unit_mu[:, cols])
            # Isolate the LU solve and reflection with identical inputs.
            reference[:n, cols] = np.linalg.solve(matrix, actual_rhs)
            if solver.mesh.half:
                reference[n:, cols] = sign * reference[:n, cols]
            for k in cols:
                _check(matrix @ cfg.unit_mu[:, k], rhs[:n, k], f"{parity} onset {k}")
            influence = solver._strip_system(cfg, parity)
            m = influence.shape[1]
            target = strips[:n, :m]
            if solver.mesh.half:
                target = target + sign * strips[:n, m:]
            _check(influence, target, parity + " wake strips")
            response = solver._solve_host(cfg, parity, -influence)
            _check(matrix @ response, -influence, parity + " wake sensitivity")
        unit = solver._full_unit_mu(cfg.unit_mu)
        for k in range(6):
            _check(unit[:, k], reference[:, k], f"full doublets {k}")


@pytest.mark.slow
@pytest.mark.parametrize("ns,sweep", [(6, 45.), (11, 33.)])
def test_wide_root_assembly(backend, ns, sweep, monkeypatch):
    """Check thin trailing-edge pairs and the long wake of the pressure solve."""
    solver = PanelSolver(_wing(ns, 36, sweep), backend=backend, dtype="float64",
                         kutta="pressure", cpu_lu="scipy")
    points = solver.centroids
    # The default far ratio of the 3D panel solver changed from 5 to 6 (the
    # accuracy rule of the far-field card); compare at the ratio of the solver.
    b, c = kernels.influence_matrices(points, solver.body_verts, far_ratio=solver.far_ratio)
    bm, cm = kernels.influence_matrices(points, solver._body_verts_m, far_ratio=solver.far_ratio)
    source, doublet = solver._matrices(points, solver.body_verts)
    _check(source, b, "source")
    _check(doublet, c, "doublet")
    far = kernels._far_mask(points, kernels._precompute_geometry(solver.body_verts), solver.far_ratio)
    assert far.any() and not far.all()
    _check(_host(source)[far], b[far], "far source")
    _check(_host(doublet)[far], c[far], "far doublet")
    a, sums = solver._body_system("sym")
    _check(a, c + cm, "symmetric body")
    for j, k in enumerate((0, 2, 4)):
        _check(sums[:, j], (b + bm) @ solver._unit_sigma[:, k], f"source sum {k}")
    cfg = solver._new_config(("free",), None, None)
    matrix, rhs = _capture_systems(solver, cfg, ["sym"], monkeypatch)["sym"]
    strips = np.zeros((len(points), ns))
    for name, panels in (("self", cfg.wake.panels), ("m", cfg.wake_panels_m)):
        d = kernels.doublet_potential(points, panels, far_ratio=solver.far_ratio)
        _check(cfg.strips[name], d, name + " wake")
        strips += d
    expected = _fold_wake(c + cm, strips, cfg.wake)
    _check(matrix, expected, "matrix with wake")
    _check_lu(cfg.systems["sym"], matrix)
    # Pressure Kutta also solves for the sensitivity to each wake strip.
    influence = solver._strip_system(cfg, "sym")
    response = solver._solve_host(cfg, "sym", -influence)
    reference_rhs = np.column_stack((-(b + bm) @ solver._unit_sigma[:, (0, 2, 4)], -strips))
    reference = np.linalg.solve(expected, reference_rhs)
    actual = np.column_stack((cfg.unit_mu[:, (0, 2, 4)], response))
    _check_solutions(expected, reference_rhs, reference, matrix, np.column_stack((rhs, -influence)), actual)


@pytest.mark.slow
def test_roll_damping_with_common_doublets(backend, monkeypatch):
    """Check the full rate system and replay its doublets on the CPU."""
    wing = LiftingSurface(
        semi_span=4., sections=[WingSection(y, 1., x_le=-0.25, shape="0006") for y in (0., 1.)],
    )
    mesh = mesh_lifting_surface(wing, airfoil("0006").coords, n_span=16, n_chord=16, spacing="auto")
    solver = PanelSolver(mesh, backend=backend, dtype="float64", cpu_lu="scipy")
    cpu = PanelSolver(mesh, backend="numpy", cpu_lu="scipy")
    cfg = solver._new_config(("free",), None, None)
    matrix, rhs = _capture_systems(solver, cfg, ["full"], monkeypatch)["full"]
    a, b = cpu._free_matrices_host()
    expected_rhs = -b @ cpu._unit_sigma
    _check(matrix, a, "full rate matrix")
    _check_solutions(a, expected_rhs, np.linalg.solve(a, expected_rhs), matrix, rhs, cfg.unit_mu)

    # The stability roll rate has body components p cos(alpha) and p sin(alpha).
    alpha = np.radians(4.)
    ca, sa = np.cos(alpha), np.sin(alpha)
    step = 0.01
    rate = step * 2. * 30. / solver.b_ref
    conditions = [FlightCondition(V_inf=30., alpha=alpha, p=v * ca, r=v * sa) for v in (rate, -rate)]
    coeffs = np.array([solver._condition_coeffs(c) for c in conditions])
    results = solver._evaluate_results_batch(cfg, conditions, coeffs)
    common = replace(cfg, unit_mu=cfg.unit_mu.copy())
    cpu._update_unit_gradients(common)
    replay = [cpu._evaluate_result(common, c) for c in conditions]

    def cl_p(pair):
        return (ca * (pair[0].Cl - pair[1].Cl) + sa * (pair[0].Cn - pair[1].Cn)) / (2. * step)

    for result, expected in zip(results, replay, strict=True):
        _check(result.cp, expected.cp, "pressure with roll rate")
    _check(np.asarray(cl_p(results)), np.asarray(cl_p(replay)), "Cl_p with common doublets")
