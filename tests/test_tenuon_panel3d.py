# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU tests of the Tenuon 3-D panel kernels and the panel GPU backend.

These tests need a CUDA GPU and the Tenuon package built with CUDA and
cuSOLVER. CI has no Tenuon, so they skip with the capability reason there.
"""

from __future__ import annotations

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
    """Select the Tenuon kernel backend with a test record for this capability set."""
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
    monkeypatch.setattr(gpu, "_device", gpu.get_device())
    monkeypatch.setattr(gpu, "_precision", gpu._precision)
    gpu.set_kernel_backend("tenuon")
    yield
    from ventorum.panel3d import cache as panel_cache
    from ventorum.panel3d import kernels_tenuon

    panel_cache.clear_cache()
    kernels_tenuon.release_geometry()


def _sphere_arrays():
    from ventorum.reference.analytic3d import sphere_quad_mesh

    nodes, idx = sphere_quad_mesh(1.0, 6, 12)
    corners = np.ascontiguousarray(nodes[idx])
    targets = np.ascontiguousarray(corners.mean(axis=1))
    corners_b = corners[:, ::-1, :].copy()
    corners_b[..., 2] = -1.6 - corners_b[..., 2]
    return corners, targets, np.ascontiguousarray(corners_b)


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    scale = float(np.max(np.abs(b)))
    return float(np.max(np.abs(a - b))) / scale if scale > 0 else float(np.max(np.abs(a - b)))


@pytest.mark.gpu
def test_tenuon_panel3d_kernel_parity(tenuon_backend):
    """The Tenuon panel kernels agree with the numpy reference (float64 and float32 output)."""
    torch = pytest.importorskip("torch")
    from ventorum.panel3d import gpu as PG
    from ventorum.panel3d import kernels as PK
    from ventorum.panel3d import kernels_tenuon as KT

    corners, targets, corners_b = _sphere_arrays()
    M = corners.shape[0]
    rng = np.random.default_rng(21)
    sigma = np.ascontiguousarray(rng.standard_normal((M, 6)))
    sign = -1.0
    B_ref, C_ref = PK.influence_matrices(targets, corners, far_ratio=5.0)
    R_ref = PK.source_rhs(targets, corners, sigma, far_ratio=5.0)
    Cpair_ref, Rpair_ref = PK.pair_system(targets, corners, corners_b, sign, sigma, far_ratio=5.0)
    assert PG._kernel_module()[1] == "_tenuon"
    B, C = PG.influence_matrices_device(targets, corners, device="cuda:0", dtype=torch.float64, far_ratio=5.0)
    assert _rel(B.cpu().numpy(), B_ref) <= 1.0e-11
    assert _rel(C.cpu().numpy(), C_ref) <= 1.0e-11
    R_direct = KT.source_rhs_tenuon(targets, corners, sigma, device="cuda:0", dtype=torch.float64)
    assert _rel(R_direct.cpu().numpy(), R_ref) <= 1.0e-11
    B_only = KT.source_matrix_tenuon(targets, corners, device="cuda:0", dtype=torch.float64)
    assert _rel(B_only.cpu().numpy(), B_ref) <= 1.0e-11
    B_only32 = KT.source_matrix_tenuon(targets, corners, device="cuda:0", dtype=torch.float32)
    assert B_only32.dtype == torch.float32
    assert _rel(B_only32.to(torch.float64).cpu().numpy(), B_ref) <= 2.0e-7
    Rpair_direct = KT.source_pair_rhs_tenuon(targets, corners, corners_b, sign, sigma, device="cuda:0",
                                             dtype=torch.float64)
    assert _rel(Rpair_direct.cpu().numpy(), Rpair_ref) <= 1.0e-11
    Cpair, Rpair = PG.pair_system_device(targets, corners, corners_b, sign, sigma, device="cuda:0",
                                         dtype=torch.float64, far_ratio=5.0)
    assert _rel(Cpair.cpu().numpy(), Cpair_ref) <= 1.0e-11
    assert _rel(Rpair.cpu().numpy(), Rpair_ref) <= 1.0e-11
    C2 = PG.doublet_pair_matrix_device(targets, corners, corners_b, sign, device="cuda:0",
                                       dtype=torch.float64, far_ratio=5.0)
    assert _rel(C2.cpu().numpy(), Cpair_ref) <= 1.0e-11
    x = torch.as_tensor(rng.standard_normal((M, 2)), dtype=torch.float64, device="cuda:0")
    prod = PG.doublet_pair_matvec_device(targets, corners, corners_b, sign, x, device="cuda:0", far_ratio=5.0)
    assert _rel(prod.cpu().numpy(), Cpair_ref @ x.cpu().numpy()) <= 1.0e-11
    # float32 output (float64 assembly rounded to float32).
    B32, C32 = PG.influence_matrices_device(targets, corners, device="cuda:0", dtype=torch.float32, far_ratio=5.0)
    assert B32.dtype == torch.float32 and C32.dtype == torch.float32
    assert _rel(B32.to(torch.float64).cpu().numpy(), B_ref) <= 2.0e-7
    assert _rel(C32.to(torch.float64).cpu().numpy(), C_ref) <= 2.0e-7
    Cpair32, _ = PG.pair_system_device(targets, corners, corners_b, sign, sigma, device="cuda:0",
                                       dtype=torch.float32, far_ratio=5.0)
    assert Cpair32.dtype == torch.float32
    assert _rel(Cpair32.to(torch.float64).cpu().numpy(), Cpair_ref) <= 2.0e-7


@pytest.mark.gpu
def test_tenuon_panel3d_geometry_cache_follows_edited_corners(tenuon_backend):
    """An in-place edit of the panel corners is seen by the geometry cache (no stale handle)."""
    torch = pytest.importorskip("torch")
    from ventorum.panel3d import kernels as PK
    from ventorum.panel3d import kernels_tenuon as KT

    corners, targets, _ = _sphere_arrays()
    B0, C0 = KT.influence_matrices_tenuon(targets, corners, device="cuda:0", dtype=torch.float64)
    B_ref, C_ref = PK.influence_matrices(targets, corners, far_ratio=5.0)
    assert _rel(B0.cpu().numpy(), B_ref) <= 1.0e-11
    # Move one target point of one panel: the cached handle must be rebuilt.
    corners[0, 0, 2] += 0.05
    B1, C1 = KT.influence_matrices_tenuon(targets, corners, device="cuda:0", dtype=torch.float64)
    B_ref2, C_ref2 = PK.influence_matrices(targets, corners, far_ratio=5.0)
    assert _rel(B1.cpu().numpy(), B_ref2) <= 1.0e-11
    assert _rel(C1.cpu().numpy(), C_ref2) <= 1.0e-11
    assert not np.allclose(B0.cpu().numpy(), B1.cpu().numpy())


@pytest.mark.gpu
def test_tenuon_panel3d_geometry_cache_release_and_capability_change(tenuon_backend, monkeypatch):
    """gpu.release() frees the cached Tenuon geometry and a new capability set drops it."""
    torch = pytest.importorskip("torch")
    from ventorum import gpu as gpu_mod
    from ventorum.gpu import memory as gpu_memory
    from ventorum.gpu import tenuon_support as ts
    from ventorum.panel3d import kernels_tenuon as KT

    corners, targets, _ = _sphere_arrays()
    B0, C0 = KT.influence_matrices_tenuon(targets, corners, device="cuda:0", dtype=torch.float64)
    assert KT.geometry_bytes() > 0
    assert gpu_memory.tenuon_geometry_bytes() == KT.geometry_bytes()
    held = gpu_mod.cache_bytes()
    assert held >= KT.geometry_bytes()
    assert gpu_mod.release() >= KT.geometry_bytes()
    assert KT.geometry_bytes() == 0
    assert gpu_mod.cache_bytes() == 0
    B1, C1 = KT.influence_matrices_tenuon(targets, corners, device="cuda:0", dtype=torch.float64)
    assert torch.equal(B0, B1) and torch.equal(C0, C1)
    assert KT.geometry_bytes() > 0
    # Another capability set drops the geometry handles built by the old probe.
    meta = ts.tenuon_metadata()
    stale = dict(meta)
    stale["capabilities"] = dict(meta["capabilities"], version="0.0.0-stale")
    monkeypatch.setattr(ts, "_tenuon_meta", stale)
    monkeypatch.setattr(ts, "_tenuon_status", None)
    ok, reason = gpu_mod.tenuon_available()
    assert ok is True and reason is None
    assert KT.geometry_bytes() == 0


@pytest.mark.gpu
def test_tenuon_panel3d_solver_matches_numpy(tenuon_backend):
    """A small sphere panel solve on the Tenuon GPU backend matches the numpy reference."""
    torch = pytest.importorskip("torch")
    from ventorum.core.datatypes import FlightCondition
    from ventorum.panel3d.mesh import PanelMesh
    from ventorum.panel3d.solver import PanelSolver
    from ventorum.reference.analytic3d import sphere_quad_mesh

    nodes, panels = sphere_quad_mesh(1.0, 6, 12)
    nodes_x = np.column_stack([nodes[:, 2], nodes[:, 1], -nodes[:, 0]])
    mesh = PanelMesh(nodes=nodes_x, panels=panels, component=np.zeros(len(panels), dtype=int),
                     kind=np.full(len(panels), "surface"), wake_edges=np.empty((0, 4), dtype=int))
    cond = FlightCondition(V_inf=1.0, alpha=0.0)
    res_ref = PanelSolver(mesh, far_ratio=5.0, backend="numpy").solve(cond)
    res_new = PanelSolver(mesh, far_ratio=5.0, backend="gpu", dtype=torch.float64).solve(cond)
    for name, a, b in (("CL", res_new.CL, res_ref.CL), ("CD", res_new.CD_pressure, res_ref.CD_pressure),
                       ("Cm", res_new.Cm, res_ref.Cm)):
        err = abs(a - b) / max(abs(b), 1e-8)
        assert err <= 1.0e-10 or abs(a - b) <= 1.0e-10, (name, a, b)
    cp_scale = max(float(np.max(np.abs(res_ref.cp))), 1e-8)
    cp_err = float(np.max(np.abs(res_new.cp - res_ref.cp)))
    assert cp_err / cp_scale <= 1.0e-10 or cp_err <= 1.0e-10


@pytest.mark.gpu
def test_tenuon_panel3d_dispatch_names_the_kernel_backend(tenuon_backend):
    """The 3D panel GPU record names Tenuon as the kernel backend when it selected Tenuon."""
    pytest.importorskip("torch")
    from ventorum import gpu as gpu_select
    from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, SolverSettings, WingSection
    from ventorum.solvers.panel3d import PanelMethodSolver

    wing = LiftingSurface(
        name="wing", semi_span=1.5,
        sections=[WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  WingSection(y_frac=1.0, chord=0.7, shape="0012")],
    )
    ac = Aircraft(name="w", surfaces=[wing])
    cond = FlightCondition(V_inf=30.0, alpha=float(np.radians(4.0)))
    gpu_select.set_precision("float64")
    cpu = PanelMethodSolver().solve(ac, cond, SolverSettings(solver_type="panel3d", n_panels=4, n_chord=8,
                                                             panel_backend="numpy"))
    res = PanelMethodSolver().solve(ac, cond, SolverSettings(solver_type="panel3d", n_panels=4, n_chord=8,
                                                             panel_backend="gpu"))
    disp = res.details["dispatch"]
    assert disp["device"] == "gpu" and disp["backends"]["kernel"] == "gpu"
    assert disp["backends"]["kernel_backend"] == "tenuon"
    assert disp["backends"]["solve"] == "tenuon"
    assert "refinement_steps" not in disp["backends"] and "refinement_fallback" not in disp["backends"]
    assert res.totals.CL == pytest.approx(cpu.totals.CL, rel=1.0e-9, abs=1.0e-12)
    assert res.totals.Cm == pytest.approx(cpu.totals.Cm, rel=1.0e-9, abs=1.0e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("ground", [False, True], ids=["free_air", "ground_effect"])
def test_tenuon_panel3d_mixed_dense_solve_record_and_agreement(tenuon_backend, ground):
    """A float64 GPU solve with 256 rows or more uses Tenuon mixed DenseLU and records the refinement."""
    pytest.importorskip("torch")
    from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, SolverSettings, WingSection
    from ventorum.panel3d import cache as panel_cache
    from ventorum.panel3d import kernels_tenuon as KT
    from ventorum.solvers.panel3d import PanelMethodSolver

    wing = LiftingSurface(
        name="wing", semi_span=1.5,
        sections=[WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  WingSection(y_frac=1.0, chord=0.7, shape="0012")],
    )
    ac = Aircraft(name="w", surfaces=[wing])
    cond = FlightCondition(V_inf=30.0, alpha=float(np.radians(4.0)), h=0.5 if ground else None)
    st_cpu = SolverSettings(solver_type="panel3d", n_panels=16, n_chord=12, panel_backend="numpy",
                            panel_cache=False)
    st_gpu = SolverSettings(solver_type="panel3d", n_panels=16, n_chord=12, panel_backend="gpu")
    old_prec = gpu._precision
    panel_cache.clear_cache()
    try:
        cpu = PanelMethodSolver().solve(ac, cond, st_cpu)
        panel_cache.clear_cache()
        gpu.set_precision("float64")
        res = PanelMethodSolver().solve(ac, cond, st_gpu)
        cond2 = FlightCondition(V_inf=30.0, alpha=float(np.radians(5.0)), h=0.5 if ground else None)
        res_cached = PanelMethodSolver().solve(ac, cond2, st_gpu)
    finally:
        panel_cache.clear_cache()
        KT.release_geometry()
        gpu.set_precision(old_prec)
    disp = res.details["dispatch"]
    assert disp["device"] == "gpu" and disp["precision"] == "float64"
    assert disp["backends"]["kernel_backend"] == "tenuon"
    assert disp["backends"]["solve"] == "tenuon_mixed"
    assert isinstance(disp["backends"]["refinement_steps"], int)
    assert 1 <= disp["backends"]["refinement_steps"] <= 10
    assert disp["backends"]["refinement_fallback"] is False
    assert res.totals.CL == pytest.approx(cpu.totals.CL, rel=1.0e-9, abs=1.0e-12)
    assert res.totals.Cm == pytest.approx(cpu.totals.Cm, rel=1.0e-9, abs=1.0e-12)
    disp_cached = res_cached.details["dispatch"]
    assert disp_cached["cached_solver"] is True
    if not ground:
        assert disp_cached["factorization_count"] == 0
    assert disp_cached["backends"]["solve"] == "tenuon_mixed"
    assert 1 <= disp_cached["backends"]["refinement_steps"] <= 10


@pytest.mark.gpu
def test_tenuon_panel3d_plain_dense_solve_record_for_float32_and_cached_solve(tenuon_backend):
    """A Tenuon float32 or small float64 solve records plain Tenuon, also on a cached solver call."""
    pytest.importorskip("torch")
    from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, SolverSettings, WingSection
    from ventorum.panel3d import cache as panel_cache
    from ventorum.panel3d import kernels_tenuon as KT
    from ventorum.solvers.panel3d import PanelMethodSolver

    wing = LiftingSurface(
        name="wing", semi_span=1.5,
        sections=[WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  WingSection(y_frac=1.0, chord=0.7, shape="0012")],
    )
    ac = Aircraft(name="w", surfaces=[wing])
    cond = FlightCondition(V_inf=30.0, alpha=float(np.radians(4.0)))
    st = SolverSettings(solver_type="panel3d", n_panels=4, n_chord=8, panel_backend="gpu")
    old_prec = gpu._precision
    panel_cache.clear_cache()
    try:
        gpu.set_precision("float32")
        res32 = PanelMethodSolver().solve(ac, cond, st)
        gpu.set_precision("float64")
        res64 = PanelMethodSolver().solve(ac, cond, st)
        res_cached = PanelMethodSolver().solve(
            ac, FlightCondition(V_inf=30.0, alpha=float(np.radians(5.0))), st)
    finally:
        panel_cache.clear_cache()
        KT.release_geometry()
        gpu.set_precision(old_prec)
    for res in (res32, res64, res_cached):
        backends = res.details["dispatch"]["backends"]
        assert backends["kernel_backend"] == "tenuon"
        assert backends["solve"] == "tenuon"
        assert "refinement_steps" not in backends and "refinement_fallback" not in backends
    assert res_cached.details["dispatch"]["cached_solver"] is True


@pytest.mark.gpu
def test_tenuon_panel3d_solver_cache_follows_the_kernel_backend(monkeypatch):
    """The 3D panel solver cache key contains the kernel backend and the record names only the backend that ran."""
    _need_tenuon()
    pytest.importorskip("torch")
    from tenuon import ops as tops
    from ventorum.hardware import profile as prof
    from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, SolverSettings, WingSection
    from ventorum.panel3d import cache as panel_cache
    from ventorum.panel3d import kernels_tenuon as KT
    from ventorum.solvers.panel3d import PanelMethodSolver

    meta = ts.tenuon_metadata()
    families = {name: True for name in ("lattice", "trefftz", "vjp", "panel3d", "panel2d", "bodies", "dense")}
    record = {"parity": "ok", "version": meta["version"], "gpu": meta["gpu"],
              "capabilities": meta["capabilities"], "tolerances": {"float64": 1.0e-11},
              "worst": {}, "families": families, "errors": [],
              "ventorum_version": ventorum_version(), "check_suite": gtp.CHECK_SUITE_VERSION}
    real_tuned = profile_mod.tuned_setting

    def fake_tuned(*keys, default=None):
        if keys == ("gpu", "tenuon"):
            return record
        return real_tuned(*keys, default=default)

    monkeypatch.setattr(profile_mod, "tuned_setting", fake_tuned)
    old_k, old_dev, old_prec = gpu.get_kernel_backend(), gpu.get_device(), gpu.get_precision()
    monkeypatch.setattr(gpu, "_kernels", old_k)
    monkeypatch.setattr(gpu, "_device", old_dev)
    monkeypatch.setattr(gpu, "_precision", old_prec)
    first_backend = "warp" if gpu.warp_available() else "torch"
    wing = LiftingSurface(
        name="wing", semi_span=1.5,
        sections=[WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  WingSection(y_frac=1.0, chord=0.7, shape="0012")],
    )
    ac = Aircraft(name="w", surfaces=[wing])
    cond = FlightCondition(V_inf=30.0, alpha=float(np.radians(4.0)))
    st = SolverSettings(solver_type="panel3d", n_panels=4, n_chord=8, panel_backend="gpu")
    panel_cache.clear_cache()
    try:
        gpu.set_precision("float64")
        gpu.set_kernel_backend(first_backend)
        res_first = PanelMethodSolver().solve(ac, cond, st)
        disp_first = res_first.details["dispatch"]
        assert disp_first["cached_solver"] is False
        assert "kernel_backend" not in disp_first["backends"]
        # Switch to Tenuon: a new solver is built, the kernel operators run and the record names them.
        calls = []
        for name in ("laplace_polygon_matrices", "laplace_polygon_double_sets",
                     "laplace_polygon_single_matvec", "laplace_polygon_pair_system"):
            real_op = getattr(tops, name)

            def counted(*args, _real=real_op, **kwargs):
                calls.append(1)
                return _real(*args, **kwargs)

            monkeypatch.setattr(tops, name, counted)
        gpu.set_kernel_backend("tenuon")
        res_tenuon = PanelMethodSolver().solve(ac, cond, st)
        disp_tenuon = res_tenuon.details["dispatch"]
        assert disp_tenuon["cached_solver"] is False
        assert disp_tenuon["backends"]["kernel_backend"] == "tenuon"
        assert calls
        # Switch back: a fresh solver of the first backend runs with no Tenuon call and no kernel_backend key.
        calls.clear()
        gpu.set_kernel_backend(first_backend)
        res_back = PanelMethodSolver().solve(ac, cond, st)
        disp_back = res_back.details["dispatch"]
        assert calls == []
        assert "kernel_backend" not in disp_back["backends"]
        assert res_back.totals.CL == res_first.totals.CL
        assert res_tenuon.totals.CL == pytest.approx(res_first.totals.CL, rel=1.0e-9, abs=1.0e-12)
    finally:
        panel_cache.clear_cache()
        KT.release_geometry()
        gpu.set_kernel_backend(old_k)
        gpu.set_device(old_dev)
        gpu.set_precision(old_prec)
        prof.reset_profile_cache()


@pytest.mark.gpu
def test_tenuon_panel3d_viscous_source_response_matches_cpu(tenuon_backend, monkeypatch):
    """The V2 source response builds its source matrices with the Tenuon single-layer operator."""
    pytest.importorskip("torch")
    from dataclasses import replace

    from ventorum.core.datatypes import FlightCondition, LiftingSurface, SolverSettings, WingSection
    from ventorum.panel3d import kernels_tenuon as KT
    from ventorum.viscous.alpha_correction import solve_viscous

    wing = LiftingSurface(
        name="Wing", semi_span=2.0,
        sections=[WingSection(y, 1.0, shape="0012") for y in (0, 1)],
    )
    condition = FlightCondition(V_inf=30., alpha=np.radians(2.))
    settings = SolverSettings(n_panels=2, n_chord=10, spacing="uniform", panel_kutta="morino")
    args = dict(model="panel3d", coupling="v2_strip_ibl")
    gpu.set_device("cpu")
    cpu = solve_viscous(wing, condition, settings, None, **args)
    calls = []
    real = KT.source_matrix_tenuon

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(KT, "source_matrix_tenuon", counting)
    gpu.set_device("gpu")
    gpu.set_precision("float64")
    device = solve_viscous(wing, condition, replace(settings, panel_backend="GPU"), None, **args)
    assert calls and cpu.converged and device.converged, (calls, cpu.details["notes"], device.details["notes"])
    for key in ("CL", "CDi", "CDp", "Cm"):
        assert getattr(device.totals, key) == pytest.approx(getattr(cpu.totals, key), rel=1.0e-9, abs=1.0e-12)
    np.testing.assert_allclose(device.details["cp"], cpu.details["cp"], rtol=0, atol=1.0e-8)


@pytest.mark.gpu
def test_the_measurement_script_supports_the_sentence_of_the_guides():
    """The script that measures the mixed solve runs here and its result agrees with the stored sentence."""
    _need_tenuon()
    pytest.importorskip("torch")
    import re
    from pathlib import Path

    from validation import document_numbers as numbers
    from validation import panel3d_tenuon_solve as measurement

    old = (gpu.get_kernel_backend(), gpu.get_device(), gpu._precision)
    rows = measurement.measure()
    assert (gpu.get_kernel_backend(), gpu.get_device(), gpu._precision) == old
    assert [row["height_m"] for row in rows] == [None, 0.5]
    for row in rows:
        assert row["solver"] == "tenuon_mixed" and row["unknowns"] >= 256
        assert row["refinement_steps"] >= 1 and row["refinement_fallback"] is False
        assert max(row["CL"], row["CDi"], row["Cm"]) < 1.0e-9
    # The stored bounds hold here too (the measured values depend on the GPU, so the test does not compare the text).
    stored = (Path(numbers.ROOT) / "docs" / "_measured.inc").read_text(encoding="utf-8")
    for row, place in zip(rows, ("free air", "ground effect")):
        bound = float(re.search(rf"less than (\S+) relative in {place}", stored).group(1))
        assert max(row["CL"], row["CDi"], row["Cm"]) < bound


def _march_case(ground: bool):
    """Return the arguments of a short time march of a wing with more than 256 panels on its half mesh."""
    from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, SolverSettings, WingSection

    wing = LiftingSurface(name="wing", semi_span=1.5, sections=[
        WingSection(y_frac=0.0, chord=1.0, shape="0012"), WingSection(y_frac=1.0, chord=0.7, shape="0012")])
    settings = SolverSettings(solver_type="panel3d", n_panels=12, n_chord=12, panel_backend="gpu", panel_cache=False)
    return (Aircraft(name="w", surfaces=[wing]),
            FlightCondition(V_inf=30.0, alpha=float(np.radians(4.0)), h=0.6 if ground else None), settings)


@pytest.mark.gpu
@pytest.mark.parametrize("precision,ground", [("float64", False), ("float64", True), ("float32", False)])
def test_panel_time_march_names_the_tenuon_dense_solver(tenuon_backend, precision, ground):
    """The execution note of the march names Tenuon DenseLU, its mixed mode and the refinement steps."""
    pytest.importorskip("torch")
    import warnings

    import ventorum as vt

    if not gpu.warp_available():
        pytest.skip("The panel march needs Warp for the wake.")
    results = {}
    for backend in ("tenuon", "warp"):
        gpu.set_kernel_backend(backend)
        gpu.set_precision(precision)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results[backend] = vt.time_response(*_march_case(ground), n_steps=3, motion={"pitch": lambda t: 0.5 * t})
    new, ref = results["tenuon"], results["warp"]
    assert (new.device, new.precision) == (ref.device, ref.precision) == ("gpu", precision)
    note = next(text for text in new.notes if text.startswith("The source-doublet march ran on the GPU"))
    assert "Tenuon DenseLU" in note
    if precision == "float64":
        assert "mixed precision" in note and "refinement" in note
        steps = int(note.split(" refinement step")[0].rsplit(" ", 1)[1])
        assert 1 <= steps <= 10
    else:
        assert "mixed precision" not in note
    assert not any("Tenuon" in text for text in ref.notes)
    tolerance = 1.0e-9 if precision == "float64" else 1.0e-5
    np.testing.assert_allclose(new.CL, ref.CL, rtol=tolerance)
    np.testing.assert_allclose(new.Cm, ref.Cm, rtol=tolerance)


def test_dense_solve_record_keeps_one_summary_of_many_solves():
    """The record of the Tenuon dense solves is one summary: a long march does not store one entry per solve."""
    from types import SimpleNamespace

    from ventorum.panel3d.solver import PanelSolver

    solver = object.__new__(PanelSolver)
    solver._full_solver = None
    solver._tenuon_solve_last = None
    solver.reset_dense_solve_record()
    assert solver.dense_solve_record() is None
    for steps in (1, 4, 2):
        solver._record_tenuon_solve(SimpleNamespace(mixed=True, last_refinement_iterations=steps, refinement_fallback=False))
    solver._record_tenuon_solve(SimpleNamespace(mixed=False, last_refinement_iterations=0, refinement_fallback=False))
    assert solver.dense_solve_record() == {"solve": "tenuon_mixed", "refinement_steps": 4, "refinement_fallback": False}
    held = [value for value in vars(solver).values() if isinstance(value, list)]
    assert all(len(value) <= 1 for value in held)
    # A call that uses cached solutions names the last solve that served the solver.
    solver.reset_dense_solve_record()
    assert solver.dense_solve_record() == {"solve": "tenuon", "refinement_steps": 0, "refinement_fallback": False}


@pytest.mark.gpu
def test_tuned_tenuon_choice_does_not_switch_the_gpu_panel_path(tenuon_backend, monkeypatch):
    """A tuned float64 Tenuon choice switches the lattice, not the 3D panel solve and its time march."""
    pytest.importorskip("torch")
    import warnings
    from collections import Counter

    from tenuon import ops as tops

    import ventorum as vt
    from ventorum.panel3d import cache as panel_cache

    if not gpu.warp_available():
        pytest.skip("The panel march needs Warp for the wake.")
    record_lookup = profile_mod.tuned_setting
    tuned = {"on": False}

    def fake(*keys, default=None):
        if keys == ("gpu", "kernels") and tuned["on"]:
            return {"float32": "warp", "float64": "tenuon"}
        return record_lookup(*keys, default=default)

    monkeypatch.setattr(profile_mod, "tuned_setting", fake)
    counts = Counter()
    for name in ("laplace_polygon_matrices", "laplace_polygon_double_sets", "laplace_polygon_single_matvec",
                 "laplace_polygon_pair_system", "precompute_polygons_3d"):
        real_op = getattr(tops, name)

        def counted(*args, _real=real_op, **kwargs):
            counts["panel"] += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(tops, name, counted)

    class CountingLU(tops.DenseLU):
        def factorize(self, *args, **kwargs):
            counts["dense"] += 1
            return super().factorize(*args, **kwargs)

    monkeypatch.setattr(tops, "DenseLU", CountingLU)
    gpu.set_precision("float64")
    ac, cond, st = _march_case(False)
    st.panel_cache = True

    def run():
        panel_cache.clear_cache()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return (vt.analyze(ac, cond, st),
                    vt.time_response(ac, cond, st, n_steps=2, motion={"pitch": lambda t: 0.5 * t}))

    gpu.set_kernel_backend("auto")
    ref, ref_march = run()
    tuned["on"] = True
    assert gpu.kernel_backend("lattice") == "tenuon"
    new, new_march = run()
    assert counts == {}
    assert new.details["dispatch"]["backends"] == ref.details["dispatch"]["backends"] == {"kernel": "gpu", "solve": "torch"}
    assert new_march.notes == ref_march.notes
    assert new.totals.CL == pytest.approx(ref.totals.CL, rel=1.0e-13)
    np.testing.assert_allclose(new_march.CL, ref_march.CL, rtol=1.0e-12)
    # A manual selection switches the same path to Tenuon.
    gpu.set_kernel_backend("tenuon")
    manual, manual_march = run()
    assert counts["panel"] > 0 and counts["dense"] > 0
    assert manual.details["dispatch"]["backends"]["kernel_backend"] == "tenuon"
    assert "Tenuon DenseLU" in manual_march.notes[0]
