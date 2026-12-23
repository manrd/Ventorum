# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU tests of the Tenuon dense LU factorization and its use in the GPU solves.

These tests need a CUDA GPU and the Tenuon package built with CUDA and
cuSOLVER. CI has no Tenuon, so they skip with the capability reason there.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ventorum import gpu
from ventorum.gpu import tenuon_parity as gtp
from ventorum.gpu import tenuon_support as ts
from ventorum.hardware import profile as profile_mod
from ventorum.utils.tenuon_parity_store import ventorum_version


def _need_tenuon():
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    ok, reason = gpu.tenuon_available()
    if not ok:
        pytest.skip(f"Tenuon is not available: {reason}")


@pytest.fixture
def tenuon_backend(monkeypatch):
    """Select the Tenuon kernel backend with a valid record for this capability set (test only)."""
    _need_tenuon()
    meta = ts.tenuon_metadata()
    families = {name: True for name in ("lattice", "trefftz", "vjp", "panel3d", "panel2d", "bodies", "dense")}
    record = {"parity": "ok", "version": meta["version"], "gpu": meta["gpu"],
              "capabilities": meta["capabilities"], "tolerances": {"float64": 1.0e-11},
              "worst": {}, "families": families, "errors": [],
              "ventorum_version": ventorum_version(), "check_suite": gtp.CHECK_SUITE_VERSION}
    real = profile_mod.tuned_setting

    def fake(*keys, default=None):
        if keys == ("gpu", "tenuon"):
            return record
        return real(*keys, default=default)

    monkeypatch.setattr(profile_mod, "tuned_setting", fake)
    old_k = gpu.get_kernel_backend()
    monkeypatch.setattr(gpu, "_kernels", old_k)
    gpu.set_kernel_backend("tenuon")
    yield
    from ventorum.panel3d import cache as panel_cache
    from ventorum.panel3d import kernels_tenuon

    panel_cache.clear_cache()
    kernels_tenuon.release_geometry()


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    scale = float(np.max(np.abs(b))) if b.size else 0.0
    diff = float(np.max(np.abs(a - b))) if a.size else 0.0
    return diff / scale if scale > 0 else diff


def _backward(A, x, b) -> float:
    A = np.asarray(A, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    r = A @ x - b
    den = np.linalg.norm(A) * np.linalg.norm(x) + np.linalg.norm(b)
    return float(np.linalg.norm(r) / max(den, 1e-300))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_tenuon_dense_single_factorization_is_bit_identical(tenuon_backend, dtype):
    """A single Tenuon factorization and solve are bit-identical to the torch LU calls."""
    torch = pytest.importorskip("torch")
    from ventorum.gpu import linalg_tenuon as LT

    rng = np.random.default_rng(0)
    n = 64 if dtype == "float64" else 320
    A = rng.standard_normal((n, n)) / math.sqrt(n) + 4.0 * np.eye(n)
    B = rng.standard_normal((n, 6))
    tdt = torch.float64 if dtype == "float64" else torch.float32
    An = A.astype(dtype)
    Bn = B.astype(dtype)
    At = torch.as_tensor(An, dtype=tdt, device="cuda:0")
    Bt = torch.as_tensor(Bn, dtype=tdt, device="cuda:0")
    A_before = At.clone()
    B_before = Bt.clone()
    factor = LT.factorize(At)
    x = LT.solve(factor, Bt)
    assert torch.equal(At, A_before) and torch.equal(Bt, B_before)
    lu, piv = torch.linalg.lu_factor(At)
    x_torch = torch.linalg.lu_solve(lu, piv, Bt)
    assert x.shape == x_torch.shape and x.dtype == tdt
    assert torch.equal(x, x_torch)
    x_np = x.cpu().numpy().astype(np.float64)
    x_ref = np.linalg.solve(An.astype(np.float64), Bn.astype(np.float64))
    if dtype == "float64":
        assert _rel(x_np, x_ref) <= 1.0e-13
        assert factor.mixed is False and factor.nbytes == 8 * n * n
    else:
        assert _rel(x_np, x_ref) <= 1.0e-5
        assert factor.nbytes == 4 * n * n
    assert _backward(An.astype(np.float64), x_np, Bn.astype(np.float64)) <= 1.0e-7
    # Non-contiguous (C-order) inputs run on a Fortran-order copy and the inputs stay unchanged.
    A_short = At[:8, :8]
    B_short = Bt[:8, :]
    factor_s = LT.factorize(A_short)
    x_s = LT.solve(factor_s, B_short)
    assert torch.equal(At[:8, :8], A_before[:8, :8]) and torch.equal(Bt[:8, :], B_before[:8, :])
    x_s_ref = np.linalg.solve(A_short.cpu().numpy().astype(np.float64), B_short.cpu().numpy().astype(np.float64))
    assert _rel(x_s.cpu().numpy(), x_s_ref) <= (1.0e-13 if dtype == "float64" else 1.0e-5)


@pytest.mark.gpu
def test_tenuon_dense_mixed_precision_matches_the_refined_path(tenuon_backend):
    """The float64 mixed-precision path (n >= 256) matches the float64 reference to 1e-14."""
    torch = pytest.importorskip("torch")
    from ventorum.gpu import linalg_tenuon as LT

    assert LT.MIXED_MIN_SIZE == 256
    rng = np.random.default_rng(3)
    n = 320
    A = rng.standard_normal((n, n)) / math.sqrt(n) + 4.0 * np.eye(n)
    B = rng.standard_normal((n, 4))
    At = torch.as_tensor(A, dtype=torch.float64, device="cuda:0")
    Bt = torch.as_tensor(B, dtype=torch.float64, device="cuda:0")
    factor = LT.factorize(At)
    assert factor.mixed is True and factor.nbytes == 12 * n * n
    assert factor.last_refinement_iterations == 0 and factor.refinement_fallback is False
    x = LT.solve(factor, Bt).cpu().numpy()
    x_ref = np.linalg.solve(A, B)
    assert _rel(x, x_ref) <= 1.0e-14
    assert _backward(A, x, B) <= 1.0e-15
    assert factor.last_refinement_iterations == factor.lu.last_refinement_iterations
    assert 1 <= factor.last_refinement_iterations <= 10
    assert factor.refinement_fallback is False
    # Below 256 rows the operator uses the float64 LU.
    small = LT.factorize(At[:32, :32])
    assert small.mixed is False and small.nbytes == 8 * 32 * 32
    LT.solve(small, Bt[:32, :])
    assert small.last_refinement_iterations == 0 and small.refinement_fallback is False


@pytest.mark.gpu
def test_tenuon_dense_rejects_bad_shapes_and_singular(tenuon_backend):
    """Bad shapes raise ValueError and a singular matrix raises RuntimeError in the Tenuon operator."""
    torch = pytest.importorskip("torch")
    from ventorum.gpu import linalg_tenuon as LT

    A = torch.eye(4, dtype=torch.float64, device="cuda:0")
    with pytest.raises(ValueError):
        LT.factorize(A[:4, :3])
    factor = LT.factorize(A)
    with pytest.raises(ValueError):
        LT.solve(factor, torch.zeros((3, 1), dtype=torch.float64, device="cuda:0"))
    zero = torch.zeros((4, 4), dtype=torch.float64, device="cuda:0")
    with pytest.raises(RuntimeError, match="singular"):
        LT.factorize(zero)
    # The caller's matrix is not changed by a failed factorization.
    assert torch.equal(zero, torch.zeros_like(zero))


@pytest.mark.gpu
def test_tenuon_dense_direct_float32_matches_torch_and_singular_semantics(tenuon_backend, monkeypatch):
    """engine._direct uses the Tenuon LU for large float32 systems, with the torch fallback semantics."""
    torch = pytest.importorskip("torch")
    from ventorum.gpu import engine, linalg_tenuon as LT
    from ventorum.gpu.engine import kernels

    rng = np.random.default_rng(2)
    n = engine.DIRECT64_MAX_N + 8
    K = 2
    A = rng.normal(size=(K, n, n)) + n * np.eye(n)
    b = rng.normal(size=(K, n))
    MT = torch.as_tensor(np.ascontiguousarray(A.astype("float32").transpose(0, 2, 1)), device="cuda")
    bt = torch.as_tensor(b, device="cuda")
    x_tenuon = engine._direct(MT, bt, None, kernels("float32")).clone()
    assert x_tenuon.dtype == torch.float64
    real_ready = LT.ready
    monkeypatch.setattr(LT, "ready", lambda t: False)
    x_torch = engine._direct(MT, bt, None, kernels("float32")).clone()
    monkeypatch.setattr(LT, "ready", real_ready)
    assert _rel(x_tenuon.cpu().numpy(), x_torch.cpu().numpy()) <= 1.0e-14
    good = np.linalg.solve(A.astype("float32").astype(float), b[..., None])[..., 0]
    assert _rel(x_tenuon.cpu().numpy(), good) <= 1.0e-13
    # One singular case: the Tenuon path raises LinAlgError as the torch path, and the deferred check marks it.
    A_bad = A.copy()
    A_bad[1, :, 0] = 0.0
    A_bad[1, 0, :] = 0.0
    MT_bad = torch.as_tensor(np.ascontiguousarray(A_bad.astype("float32").transpose(0, 2, 1)), device="cuda")
    with pytest.raises(torch.linalg.LinAlgError):
        engine._direct(MT_bad, bt, None, kernels("float32"))
    pending: list = []
    with engine.deferred_direct_checks(pending):
        engine._direct(MT_bad, bt, None, kernels("float32"))
    assert engine.any_deferred_bad(pending)
    assert pending[0].cpu().tolist() == [False, True]
    # The same singular system on the torch path has the same bad mask.
    monkeypatch.setattr(LT, "ready", lambda t: False)
    pending_t: list = []
    with engine.deferred_direct_checks(pending_t):
        engine._direct(MT_bad, bt, None, kernels("float32"))
    assert pending_t[0].cpu().tolist() == pending[0].cpu().tolist()
    with pytest.raises(torch.linalg.LinAlgError):
        engine._direct(MT_bad, bt, None, kernels("float32"))


@pytest.mark.gpu
def test_tenuon_dense_newton_solve_matches_torch_and_marks_singular(tenuon_backend, monkeypatch):
    """engine.newton_solve on Tenuon matches the torch LU path and marks a singular case."""
    torch = pytest.importorskip("torch")
    from ventorum.gpu import engine, linalg_tenuon as LT
    from ventorum.gpu.engine import kernels

    rng = np.random.default_rng(5)
    K, n = 3, 48
    JT = torch.as_tensor(rng.normal(size=(K, n, n)), dtype=torch.float64, device="cuda")
    rhs = torch.as_tensor(rng.normal(size=(K, n)), dtype=torch.float64, device="cuda")
    x_tenuon, bad_tenuon = engine.newton_solve(JT, rhs, kernels("float64"))
    real_ready = LT.ready
    monkeypatch.setattr(LT, "ready", lambda t: False)
    x_torch, bad_torch = engine.newton_solve(JT, rhs, kernels("float64"))
    monkeypatch.setattr(LT, "ready", real_ready)
    assert not bad_tenuon.any() and not bad_torch.any()
    assert _rel(x_tenuon.cpu().numpy(), x_torch.cpu().numpy()) <= 1.0e-14
    ref = np.linalg.solve(JT.cpu().numpy().transpose(0, 2, 1), rhs.cpu().numpy()[..., None])[..., 0]
    assert _rel(x_tenuon.cpu().numpy(), ref) <= 1.0e-13
    # A singular case is marked in the mask, not raised.
    JT_bad = JT.clone()
    JT_bad[1].zero_()
    x_bad, bad = engine.newton_solve(JT_bad, rhs, kernels("float64"))
    assert bad.cpu().tolist() == [False, True, False]
    assert torch.equal(x_bad[0], x_tenuon[0]) and torch.equal(x_bad[2], x_tenuon[2])


@pytest.mark.gpu
def test_tenuon_dense_panel3d_factorization_and_solve(tenuon_backend):
    """The panel3d GPU factorization helpers and a small panel solve use Tenuon and match numpy."""
    torch = pytest.importorskip("torch")
    from ventorum.core.datatypes import FlightCondition
    from ventorum.gpu import linalg_tenuon as LT
    from ventorum.panel3d import gpu as PG
    from ventorum.panel3d.mesh import PanelMesh
    from ventorum.panel3d.solver import PanelSolver, transposed_lu_solve
    from ventorum.reference.analytic3d import sphere_quad_mesh

    rng = np.random.default_rng(7)
    A_np = rng.normal(size=(24, 24)) + 24.0 * np.eye(24)
    B_np = rng.normal(size=(24, 5))
    A = torch.as_tensor(A_np, dtype=torch.float64, device="cuda:0")
    B = torch.as_tensor(B_np, dtype=torch.float64, device="cuda:0")
    factor = PG.lu_factor_device(A)
    assert LT.is_factor(factor)
    sol = PG.lu_solve_device(factor, B)
    sol2, factor2 = PG.factorize_solve(A, B)
    x_ref = np.linalg.solve(A_np, B_np)
    assert _rel(sol.cpu().numpy(), x_ref) <= 1.0e-13
    assert _rel(sol2.cpu().numpy(), x_ref) <= 1.0e-13
    assert LT.is_factor(factor2)
    with pytest.raises(RuntimeError, match="transposed"):
        transposed_lu_solve(factor, B_np)
    nodes, panels = sphere_quad_mesh(1.0, 6, 12)
    nodes_x = np.column_stack([nodes[:, 2], nodes[:, 1], -nodes[:, 0]])
    mesh = PanelMesh(nodes=nodes_x, panels=panels, component=np.zeros(len(panels), dtype=int),
                     kind=np.full(len(panels), "surface"), wake_edges=np.empty((0, 4), dtype=int))
    cond = FlightCondition(V_inf=1.0, alpha=0.0)
    res_ref = PanelSolver(mesh, far_ratio=5.0, backend="numpy").solve(cond)
    torch_calls = []
    orig = torch.linalg.lu_factor
    try:
        torch.linalg.lu_factor = lambda *a, **k: (torch_calls.append(1), orig(*a, **k))[1]
        res_new = PanelSolver(mesh, far_ratio=5.0, backend="gpu", dtype=torch.float64).solve(cond)
    finally:
        torch.linalg.lu_factor = orig
    assert not torch_calls
    for a, b in ((res_new.CL, res_ref.CL), (res_new.CD_pressure, res_ref.CD_pressure), (res_new.Cm, res_ref.Cm)):
        assert abs(a - b) <= 1.0e-10 or abs(a - b) / max(abs(b), 1e-8) <= 1.0e-8
    # An adjoint solve keeps the torch factors (the transposed solve needs them).
    adj = PanelSolver(mesh, far_ratio=5.0, backend="gpu", dtype=torch.float64)
    adj._keep_factors_adjoint = True
    res_adj = adj.solve(cond)
    assert abs(res_adj.CL - res_ref.CL) <= 1.0e-10 or abs(res_adj.CL - res_ref.CL) / max(abs(res_ref.CL), 1e-8) <= 1.0e-8
    assert isinstance(adj._configs[next(iter(adj._configs))].systems["full"], tuple)
