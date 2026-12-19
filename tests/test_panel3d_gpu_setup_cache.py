# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity tests of the device setup reuse of the GPU 3D panel path.

The GPU path keeps the device geometry of each panel set and point set
between the pair kernel calls of a solve. It must not change a bit of
the results. These tests check:

* a float32 GPU solve (free air and two ground configurations, half
  mesh, both parities) gives the same bits with the reuse turned on and
  turned off, and in a second solve of the same process;
* the same for the Morino and the pressure Kutta in ground effect, also
  against the earlier path (one kernel call per wake strip matrix and
  a host strip system uploaded for each use);
* kept device geometry follows in-place edits, the geometry constants,
  the epsilon and the precision, obeys its bounds and goes with its array;
* the joined strip matrices of a configuration have the bits of separate
  calls, and the device strip copies follow new host arrays;
* the source sums of fewer than six columns have the bits of a call with
  zero-padded columns (the kernel skips the unused columns);
* the float64 residual products with the kept float64 blocks of the
  float32 assembly have the bits of the kernel pass, follow edits, go
  with their arrays, obey the budget, and give way when a memory check
  does not fit; outside a solve call nothing is kept;
* a solve call holds its kept blocks, kept geometry and strip copies
  during the call only (the blocks on the solver, within the memory
  beyond its estimate), the solver-level budget keeps at most the margin
  beyond the estimate, and the strips of a configuration go with their
  device copies.

Published sources
-----------------
* Katz, J. and Plotkin, A., 2001, Low-Speed Aerodynamics, 2nd ed.,
  Cambridge University Press, chapter 12.
* Carson, E. and Higham, N. J., 2018, Accelerating the solution of linear
  systems by iterative refinement in three precisions, SIAM Journal on
  Scientific Computing, 40(2), A817-A847.
"""

from __future__ import annotations

import numpy as np
import pytest

from ventorum.core.datatypes import FlightCondition, LiftingSurface, WingSection
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.solver import PanelSolver

#: Fields of PanelResult that the parity tests compare bit for bit.
_FIELDS = ("CL", "CD_pressure", "CY", "Cl", "Cm", "Cn", "CDi_trefftz", "cp", "mu", "sigma", "velocity",
           "mu_w", "kutta_residual", "Cn_trefftz", "CY_farfield")


def _need_warp():
    """Return torch; skip the test when the Warp panel kernels cannot run."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("A GPU of PyTorch is not available.")
    pytest.importorskip("warp")
    return torch


def _naca0012_coordinates(n: int = 31) -> np.ndarray:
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


def _wing_mesh(half: bool = True, n_chord: int = 8, n_span: int = 6):
    """Rectangular NACA 0012 wing of semi-span 3 m and chord 1 m."""
    surf = LiftingSurface(
        name="Wing",
        semi_span=3.0,
        sections=[WingSection(y_frac=0.0, chord=1.0), WingSection(y_frac=1.0, chord=1.0)],
        is_symmetric=True,
    )
    return mesh_lifting_surface(surf, _naca0012_coordinates(), n_chord=n_chord, n_span=n_span, half=half)


def _conditions():
    """Free air with a roll rate (both parities) and two ground attitudes at h = 0.6 m."""
    return [
        FlightCondition(V_inf=30.0, alpha=np.radians(4.0), p=0.2),
        FlightCondition(V_inf=30.0, alpha=np.radians(2.0), h=0.6),
        FlightCondition(V_inf=30.0, alpha=np.radians(5.0), h=0.6),
    ]


def _separate_strip_matrices(self, sets, wake):
    """Compute each strip matrix with its own kernel call (the earlier path)."""
    return {name: self._strip_matrix(panels, wake)[0] for name, panels in sets.items()}


def _host_strip_system(self, cfg, parity):
    """Upload the host strip system of one system for each use (the earlier path)."""
    import torch

    return torch.as_tensor(self._strip_system(cfg, parity), dtype=torch.float64, device=self._gpu_device)


def _solve(mesh, kutta: str, conditions):
    """Solve on the GPU in float32; return the results and the solve records per configuration."""
    solver = PanelSolver(mesh, backend="gpu", dtype="float32", kutta=kutta)
    results = solver.solve_conditions(conditions)
    records = {
        key: (cfg.unit_mu.copy(), dict(cfg.float64_residuals))
        for key, cfg in solver._configs.items()
    }
    return results, records


def _assert_same_bits(first, second) -> None:
    """Compare two solves bit for bit (results and solve records)."""
    results_a, records_a = first
    results_b, records_b = second
    assert len(results_a) == len(results_b)
    for res_a, res_b in zip(results_a, results_b):
        for name in _FIELDS:
            a = getattr(res_a, name)
            b = getattr(res_b, name)
            if a is None or b is None:
                assert a is b, name
                continue
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=name)
    assert records_a.keys() == records_b.keys()
    for key in records_a:
        np.testing.assert_array_equal(records_a[key][0], records_b[key][0])
        assert records_a[key][1] == records_b[key][1]
        assert records_a[key][1], "the float32 GPU solve records its float64 residuals"


@pytest.mark.gpu
@pytest.mark.parametrize("kutta", ["morino", "pressure"])
def test_gpu_solve_bits_do_not_depend_on_setup_reuse(monkeypatch, kutta: str) -> None:
    """Turn the device geometry reuse off and on: every result bit stays the same."""
    _need_warp()
    from ventorum import gpu
    from ventorum.panel3d import kernels_warp

    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    mesh = _wing_mesh()
    conditions = _conditions() if kutta == "morino" else _conditions()[1:]
    with monkeypatch.context() as patch:
        # The earlier path: no kept device geometry or float64 matrices,
        # one kernel call per strip matrix and a host strip system uploaded
        # for each use. The names exist from the version with the reuse on;
        # on an older version these settings change nothing.
        patch.setattr(kernels_warp, "GEOMETRY_CACHE_ENTRIES", 0, raising=False)
        patch.setattr(kernels_warp, "MATRIX_CACHE_BYTES", 0, raising=False)
        patch.setattr(PanelSolver, "_strip_matrices", _separate_strip_matrices, raising=False)
        patch.setattr(PanelSolver, "_strip_system_device", _host_strip_system, raising=False)
        cold = _solve(mesh, kutta, conditions)
    first = _solve(mesh, kutta, conditions)
    second = _solve(mesh, kutta, conditions)
    _assert_same_bits(cold, first)
    _assert_same_bits(cold, second)


def _kernel_inputs():
    """Return (points, panels, mirror) of a small half wing: float64 host arrays in m."""
    from ventorum.panel3d.images import mirror_panels_y

    solver = PanelSolver(_wing_mesh(n_chord=6, n_span=4), backend="numpy")
    points = np.array(solver.centroids, copy=True)
    panels = np.array(solver.body_verts, copy=True)
    return points, panels, mirror_panels_y(panels)


def _matrix(points, panels, mirror):
    """Return the float64 doublet pair matrix of the Warp kernel on the host."""
    from ventorum.panel3d.kernels_warp import doublet_pair_matrix_warp

    return doublet_pair_matrix_warp(points, panels, mirror, 1.0, dtype="float64", device="cuda").cpu().numpy()


@pytest.mark.gpu
def test_kept_geometry_follows_in_place_edits() -> None:
    """An array edited in place gets new device arrays: the result follows the edit."""
    torch = _need_warp()
    from ventorum.panel3d.kernels_warp import doublet_pair_matvec_warp, pair_system_warp

    points, panels, mirror = _kernel_inputs()
    before = _matrix(points, panels, mirror)
    np.testing.assert_array_equal(_matrix(points, panels, mirror), before)
    # Move one panel and one target in place (same array objects).
    panels[3] += np.array([0.01, 0.02, 0.03])
    after = _matrix(points, panels, mirror)
    fresh = _matrix(points.copy(), panels.copy(), mirror.copy())
    np.testing.assert_array_equal(after, fresh)
    assert not np.array_equal(after, before)
    points[5] += np.array([0.0, 0.0, 0.05])
    moved = _matrix(points, panels, mirror)
    np.testing.assert_array_equal(moved, _matrix(points.copy(), panels.copy(), mirror.copy()))
    assert not np.array_equal(moved, after)

    # The matrix-vector product and the source sums follow too.
    x = torch.linspace(-1.0, 1.0, len(panels), dtype=torch.float64, device="cuda")
    sigma = np.linspace(0.5, 1.5, len(panels))
    prod = doublet_pair_matvec_warp(points, panels, mirror, -1.0, x, device="cuda").cpu().numpy()
    _, rhs = pair_system_warp(points, panels, mirror, -1.0, sigma, device="cuda", dtype="float64")
    mirror[0] += np.array([0.0, -0.02, 0.01])
    prod_new = doublet_pair_matvec_warp(points, panels, mirror, -1.0, x, device="cuda").cpu().numpy()
    _, rhs_new = pair_system_warp(points, panels, mirror, -1.0, sigma, device="cuda", dtype="float64")
    prod_ref = doublet_pair_matvec_warp(points.copy(), panels.copy(), mirror.copy(), -1.0, x,
                                        device="cuda").cpu().numpy()
    _, rhs_ref = pair_system_warp(points.copy(), panels.copy(), mirror.copy(), -1.0, sigma, device="cuda",
                                  dtype="float64")
    np.testing.assert_array_equal(prod_new, prod_ref)
    np.testing.assert_array_equal(rhs_new.cpu().numpy(), rhs_ref.cpu().numpy())
    assert not np.array_equal(prod_new, prod)
    assert not np.array_equal(rhs_new.cpu().numpy(), rhs.cpu().numpy())


@pytest.mark.gpu
def test_kept_geometry_follows_the_geometry_constants(monkeypatch) -> None:
    """A changed constant of the host precompute gives new device arrays."""
    _need_warp()
    from ventorum.panel3d import kernels

    points, panels, mirror = _kernel_inputs()
    before = _matrix(points, panels, mirror)
    # Edges shorter than 0.6 panel diameters now count as degenerate.
    monkeypatch.setattr(kernels, "_DEGENERATE_EDGE", 0.6)
    changed = _matrix(points, panels, mirror)
    np.testing.assert_array_equal(changed, _matrix(points.copy(), panels.copy(), mirror.copy()))
    assert not np.array_equal(changed, before)
    monkeypatch.undo()
    np.testing.assert_array_equal(_matrix(points, panels, mirror), before)


@pytest.mark.gpu
def test_kept_geometry_key_holds_epsilon_and_precision() -> None:
    """Another epsilon or kernel precision of the same array gives other device arrays."""
    _need_warp()
    from ventorum.panel3d import kernels_warp

    _, panels, _ = _kernel_inputs()
    eps = float(np.finfo(np.float64).eps)
    first = kernels_warp._device_geometry(panels, eps, np.float64, "cuda:0")
    assert kernels_warp._device_geometry(panels, eps, np.float64, "cuda:0") is first
    wider = kernels_warp._device_geometry(panels, 4.0 * eps, np.float64, "cuda:0")
    assert wider is not first
    assert not np.array_equal(wider["tol"].numpy(), first["tol"].numpy())
    single = kernels_warp._device_geometry(panels, eps, np.float32, "cuda:0")
    assert single["cen"].dtype != first["cen"].dtype
    # The kept host copy is read-only.
    assert all(not entry.bits.flags.writeable for entry in kernels_warp._kept.values())


@pytest.mark.gpu
def test_kept_geometry_is_bounded_and_goes_with_its_array(monkeypatch) -> None:
    """The kept entries obey the count limit and go when their host arrays go."""
    _need_warp()
    import gc

    from ventorum.panel3d import kernels_warp

    monkeypatch.setattr(kernels_warp, "GEOMETRY_CACHE_ENTRIES", 3)
    points, panels, _ = _kernel_inputs()
    sets = [panels + 10.0 * k for k in range(5)]
    for pans in sets:
        _matrix(points, pans, None)
        assert len(kernels_warp._kept) <= 3
    ids = {id(points)} | {id(p) for p in sets}
    assert {key[0] for key in kernels_warp._kept} <= ids
    del sets, pans
    gc.collect()
    held = {key[0] for key in kernels_warp._kept}
    assert held <= {id(points)}
    assert kernels_warp._kept_bytes == sum(entry.nbytes for entry in kernels_warp._kept.values())
    # Zero entries turns the reuse off: a call keeps nothing new.
    monkeypatch.setattr(kernels_warp, "GEOMETRY_CACHE_ENTRIES", 0)
    extra = panels + 50.0
    _matrix(points, extra, None)
    assert id(extra) not in {key[0] for key in kernels_warp._kept}


def _ground_config(solver):
    """Return the ground configuration of one condition at h = 0.6 m with its strips."""
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(3.0), h=0.6)
    key, wake_dir, gp = solver._config_key(cond, None)
    cfg = solver._new_config(key, wake_dir, gp)
    return cfg


@pytest.mark.gpu
def test_joined_strip_matrices_have_the_bits_of_separate_calls(monkeypatch) -> None:
    """One launch for the wake, its mirror and their images gives the bits of four launches."""
    torch = _need_warp()
    from ventorum import gpu

    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    solver = PanelSolver(_wing_mesh(), backend="gpu", dtype="float32")
    cfg = _ground_config(solver)
    solver._config_strips(cfg)
    assert set(cfg.strips) == {"self", "m", "g", "yg"}
    normal, offset = cfg.ground
    from ventorum.panel3d.solver import reflect_panels_plane

    sets = {"self": cfg.wake.panels, "m": cfg.wake_panels_m,
            "g": reflect_panels_plane(cfg.wake.panels, normal, offset),
            "yg": reflect_panels_plane(cfg.wake_panels_m, normal, offset)}
    for name, panels in sets.items():
        separate = solver._strip_matrix(panels, cfg.wake)[0]
        np.testing.assert_array_equal(cfg.strips[name], separate, err_msg=name)
        assert not cfg.strips[name].flags.writeable
    for parity in ("sym", "asym"):
        host = solver._strip_system(cfg, parity)
        device = solver._strip_system_device(cfg, parity)
        np.testing.assert_array_equal(device.cpu().numpy(), host, err_msg=parity)
        # The fold of the float32 system rounds on the device; the earlier
        # path rounded during the upload. Both round to nearest.
        rounded = torch.as_tensor(host, dtype=torch.float32, device=device.device)
        np.testing.assert_array_equal(device.to(torch.float32).cpu().numpy(), rounded.cpu().numpy())


@pytest.mark.gpu
def test_device_strips_follow_new_host_arrays(monkeypatch) -> None:
    """A new or writeable host strip matrix gets a new device copy; the wake indices follow edits."""
    torch = _need_warp()
    from ventorum import gpu

    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    solver = PanelSolver(_wing_mesh(), backend="gpu", dtype="float32")
    cfg = _ground_config(solver)
    solver._config_strips(cfg)
    first = solver._strip_system_device(cfg, "sym").cpu().numpy()
    # A new writeable array replaces the wake strips: the device result follows it, and every
    # later edit of that array too (a writeable array is never kept).
    changed = np.array(cfg.strips["self"], copy=True)
    cfg.strips["self"] = changed
    changed *= 2.0
    second = solver._strip_system_device(cfg, "sym").cpu().numpy()
    np.testing.assert_array_equal(second, solver._strip_system(cfg, "sym"))
    assert not np.array_equal(second, first)
    changed += 1.0
    np.testing.assert_array_equal(solver._strip_system_device(cfg, "sym").cpu().numpy(),
                                  solver._strip_system(cfg, "sym"))

    class _Wake:
        wake_up = np.array([3, 4, 5])
        wake_lo = np.array([0, 1, 2])

    wake = _Wake()
    up, lo = solver._wake_index_device(wake)
    assert up.tolist() == [3, 4, 5] and lo.tolist() == [0, 1, 2]
    wake.wake_up[1] = 7
    up, lo = solver._wake_index_device(wake)
    assert up.tolist() == [3, 7, 5] and lo.dtype == torch.int64


@pytest.mark.gpu
def test_source_sums_skip_the_unused_columns() -> None:
    """The source sums of K < 6 columns have the bits of a call with zero-padded columns."""
    torch = _need_warp()
    from ventorum.panel3d.kernels_warp import source_pair_rhs_warp

    points, panels, mirror = _kernel_inputs()
    rng = np.random.default_rng(5)
    sigma = rng.standard_normal((len(panels), 6))
    for k in (1, 3, 6):
        padded = np.zeros((len(panels), 6))
        padded[:, :k] = sigma[:, :k]
        for sign, other in ((-1.0, mirror), (1.0, None)):
            part = source_pair_rhs_warp(points, panels, other, sign, sigma[:, :k], device="cuda", dtype="float64")
            full = source_pair_rhs_warp(points, panels, other, sign, padded, device="cuda", dtype="float64")
            np.testing.assert_array_equal(part.cpu().numpy(), full[:, :k].cpu().numpy())
            np.testing.assert_array_equal(full[:, k:].cpu().numpy(), 0.0)
    flat = source_pair_rhs_warp(points, panels, mirror, 1.0, sigma[:, 0], device="cuda", dtype="float64")
    assert flat.shape == (len(points),) and flat.dtype == torch.float64


def _launch_counter(monkeypatch):
    """Count the Warp kernel launches; return the list that grows by one per launch."""
    import warp as wp

    launches = []
    real = wp.launch

    def counted(*args, **kwargs):
        launches.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(wp, "launch", counted)
    return launches


def _scope():
    """Return (store, context manager) of a float64 matrix scope as a solve call opens it."""
    from ventorum.panel3d import kernels_warp

    store = kernels_warp._MatrixStore()
    return store, kernels_warp._matrix_scope(store)


@pytest.mark.gpu
@pytest.mark.parametrize("block_bytes", [None, 2048], ids=["one_block", "many_blocks"])
def test_kept_float64_blocks_give_the_kernel_product(monkeypatch, block_bytes) -> None:
    """The product with the kept float64 blocks of the float32 assembly has the bits of the kernel pass."""
    torch = _need_warp()
    from ventorum.panel3d import kernels_warp
    from ventorum.panel3d.kernels_warp import doublet_pair_matvec_warp, pair_system_warp

    if block_bytes is not None:
        monkeypatch.setattr(kernels_warp, "BLOCK_BYTES", block_bytes)
    points, panels, mirror = _kernel_inputs()
    sigma = np.linspace(0.5, 1.5, 3 * len(panels)).reshape(-1, 3)
    x = torch.linspace(-1.0, 1.0, 3 * len(panels), dtype=torch.float64, device="cuda").reshape(-1, 3)
    launches = _launch_counter(monkeypatch)
    store, scope = _scope()
    with scope:
        for sign in (1.0, -1.0):
            mat32, _ = pair_system_warp(points, panels, mirror, sign, sigma, device="cuda", dtype="float64",
                                        out_dtype="float32")
            assert mat32.dtype == torch.float32
            entry = next(reversed(store.entries.values()))
            assert len(entry.blocks) == (1 if block_bytes is None else -(-len(points) // entry.rows))
            launches.clear()
            kept = doublet_pair_matvec_warp(points, panels, mirror, sign, x, device="cuda")
            assert not launches, "the kept blocks need no kernel launch"
            with kernels_warp._matrix_scope(kernels_warp._MatrixStore()):
                again = doublet_pair_matvec_warp(points, panels, mirror, sign, x, device="cuda")
            assert launches, "without the kept blocks the kernel runs"
            np.testing.assert_array_equal(kept.cpu().numpy(), again.cpu().numpy())
        # Another block size, far-field ratio or panel pair does not use a kept matrix.
        for kwargs, other in (({"block_rows": 5}, mirror), ({"far_ratio": 4.0}, mirror), ({}, None)):
            launches.clear()
            doublet_pair_matvec_warp(points, panels, other, 1.0, x, device="cuda", **kwargs)
            assert launches
    # Outside a scope the products run the kernel, and the assembly keeps nothing.
    launches.clear()
    doublet_pair_matvec_warp(points, panels, mirror, 1.0, x, device="cuda")
    assert launches
    assert kernels_warp._active_matrix_store() is None and kernels_warp.release_kept_matrices() == 0
    pair_system_warp(points, panels, mirror, 1.0, sigma, device="cuda", dtype="float64", out_dtype="float32")
    assert kernels_warp._active_matrix_store() is None


@pytest.mark.gpu
def test_kept_float64_blocks_follow_edits_and_go_with_their_arrays(monkeypatch) -> None:
    """An edited array, a release, a freed array or a small budget gives a new kernel pass."""
    _need_warp()
    import gc

    import torch

    from ventorum.panel3d import kernels_warp
    from ventorum.panel3d.kernels_warp import doublet_pair_matvec_warp, pair_system_warp

    points, panels, mirror = _kernel_inputs()
    sigma = np.ones((len(panels), 3))
    x = torch.linspace(-1.0, 1.0, len(panels), dtype=torch.float64, device="cuda")
    store, scope = _scope()
    with scope:
        pair_system_warp(points, panels, mirror, 1.0, sigma, device="cuda", dtype="float64", out_dtype="float32")
        assert len(store.entries) == 1
        before = doublet_pair_matvec_warp(points, panels, mirror, 1.0, x, device="cuda").cpu().numpy()
        mirror[2] += np.array([0.01, -0.03, 0.02])
        launches = _launch_counter(monkeypatch)
        edited = doublet_pair_matvec_warp(points, panels, mirror, 1.0, x, device="cuda").cpu().numpy()
        assert launches
        fresh = doublet_pair_matvec_warp(points.copy(), panels.copy(), mirror.copy(), 1.0, x, device="cuda")
        np.testing.assert_array_equal(edited, fresh.cpu().numpy())
        assert not np.array_equal(edited, before)
        monkeypatch.undo()
        # A release empties the store of the scope; a freed array drops its matrix too.
        pair_system_warp(points, panels, mirror, 1.0, sigma, device="cuda", dtype="float64", out_dtype="float32")
        assert store.entries and kernels_warp.release_kept_matrices() > 0
        assert not store.entries and store.nbytes == 0
        pair_system_warp(points, panels, mirror, 1.0, sigma, device="cuda", dtype="float64", out_dtype="float32")
        assert store.entries
        del mirror
        gc.collect()
        assert not store.entries and store.nbytes == 0
        # A float64 output (no float32 solve), a zero cap and a small budget keep nothing.
        pair_system_warp(points, panels, None, 1.0, sigma, device="cuda", dtype="float64", out_dtype="float64")
        assert not store.entries
        monkeypatch.setattr(kernels_warp, "MATRIX_CACHE_BYTES", 0)
        pair_system_warp(points, panels, None, 1.0, sigma, device="cuda", dtype="float64", out_dtype="float32")
        assert not store.entries
        monkeypatch.undo()
        store.budget = 8 * len(points) * len(panels) - 1
        pair_system_warp(points, panels, None, 1.0, sigma, device="cuda", dtype="float64", out_dtype="float32")
        assert not store.entries
        store.budget = 8 * len(points) * len(panels)
        pair_system_warp(points, panels, None, 1.0, sigma, device="cuda", dtype="float64", out_dtype="float32")
        assert len(store.entries) == 1 and store.budget == 0


@pytest.mark.gpu
def test_memory_checks_drop_the_kept_matrices_before_a_refusal(monkeypatch) -> None:
    """A memory check that does not fit empties the store of the call and measures again."""
    _need_warp()
    from ventorum.panel3d import gpu as gpu_mod
    from ventorum.panel3d.kernels_warp import pair_system_warp

    points, panels, mirror = _kernel_inputs()
    store, scope = _scope()
    with scope:
        pair_system_warp(points, panels, mirror, 1.0, np.ones((len(panels), 3)), device="cuda", dtype="float64",
                         out_dtype="float32")
        assert store.entries
        sizes = iter([100, 10**12])
        monkeypatch.setattr(gpu_mod, "free_device_bytes", lambda device=None: next(sizes))
        assert gpu_mod._usable_bytes("cuda:0", 1000) == 10**12
        assert not store.entries
        # Enough memory: nothing is dropped.
        pair_system_warp(points, panels, mirror, 1.0, np.ones((len(panels), 3)), device="cuda", dtype="float64",
                         out_dtype="float32")
        monkeypatch.setattr(gpu_mod, "free_device_bytes", lambda device=None: 10**12)
        assert gpu_mod._usable_bytes("cuda:0", 1000) == 10**12
        assert store.entries


@pytest.mark.gpu
@pytest.mark.parametrize("kutta", ["morino", "pressure"])
def test_a_solve_call_holds_no_device_memory_after_it_ends(monkeypatch, kutta: str) -> None:
    """The kept float64 matrices and strip copies live on the solver during the call only.

    During the call the solver holds the store (the panel cache counts it);
    after the call the solver holds the device memory of the earlier path.
    The kept blocks take only memory beyond the estimate of the configuration.
    """
    _need_warp()
    from ventorum import gpu
    from ventorum.panel3d import gpu as gpu_mod
    from ventorum.panel3d import kernels_warp
    from ventorum.panel3d.cache import solver_bytes

    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    mesh = _wing_mesh()
    conditions = _conditions() if kutta == "morino" else _conditions()[1:]
    seen = []
    real_defect = PanelSolver._unit_defect

    def recorded(self, cfg, parity, *args, **kwargs):
        store = self._float64_store
        seen.append((store is not None and store is kernels_warp._active_matrix_store(),
                     0 if store is None else store.nbytes, solver_bytes(self)[1]))
        return real_defect(self, cfg, parity, *args, **kwargs)

    checks = []
    real_check = gpu_mod.check_device_memory

    def checked(n_panels, dtype, device=None, **options):
        checks.append(gpu_mod.free_device_bytes(device) - gpu_mod.required_bytes(n_panels, dtype, **options))
        return real_check(n_panels, dtype, device, **options)

    monkeypatch.setattr(PanelSolver, "_unit_defect", recorded)
    monkeypatch.setattr(gpu_mod, "check_device_memory", checked)
    solver = PanelSolver(mesh, backend="gpu", dtype="float32", kutta=kutta)
    with_reuse = solver.solve_conditions(conditions)
    assert seen and all(active for active, _, _ in seen)
    kept = [held for _, held, _ in seen]
    assert max(kept) > 0, "the float32 assembly keeps its float64 blocks"
    assert all(device >= held for _, held, device in seen), "solver_bytes counts the store"
    assert max(kept) <= max(checks), "the kept blocks fit in the memory beyond the estimate"
    assert solver._float64_store is None and not solver._gpu_strips
    # The device geometry that the call used goes with the call too.
    own = {id(solver.centroids), id(solver.body_verts), id(solver._body_verts_m)}
    assert not own & {key[0] for key in kernels_warp._kept}
    after = solver_bytes(solver)[1]
    monkeypatch.setattr(kernels_warp, "MATRIX_CACHE_BYTES", 0)
    plain = PanelSolver(mesh, backend="gpu", dtype="float32", kutta=kutta)
    without = plain.solve_conditions(conditions)
    assert solver_bytes(plain)[1] == after
    _assert_same_bits((with_reuse, {}), (without, {}))


@pytest.mark.gpu
@pytest.mark.parametrize("margin_blocks", [0.5, 1.5], ids=["below_one", "one_and_a_half"])
def test_a_solve_call_keeps_blocks_only_within_the_memory_beyond_its_estimate(monkeypatch, margin_blocks) -> None:
    """The budget of the kept blocks is free memory minus the estimate at each check.

    The measured free memory is replaced by the estimate plus a margin at the
    check (the same idea as the reviewer's budget probe). A margin below one
    8 N^2 block keeps nothing; a margin of one and a half blocks keeps one block.
    The bits equal the solve without a constrained memory.
    """
    _need_warp()
    from ventorum import gpu
    from ventorum.panel3d import gpu as gpu_mod
    from ventorum.panel3d import kernels_warp

    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    mesh = _wing_mesh()
    conditions = [FlightCondition(V_inf=30.0, alpha=np.radians(4.0), p=0.2)]
    solver = PanelSolver(mesh, backend="gpu", dtype="float32")
    block = 8 * len(solver.centroids) ** 2
    reference = PanelSolver(mesh, backend="gpu", dtype="float32").solve_conditions(conditions)
    margin = int(margin_blocks * block)
    kept = []
    real_store = kernels_warp._store_matrix

    def store(store_, *args, **kwargs):
        kept.append(sum(b.numel() * b.element_size() for b in args[-1]))
        return real_store(store_, *args, **kwargs)

    monkeypatch.setattr(kernels_warp, "_store_matrix", store)
    armed, current = [False], [0]
    real_check = gpu_mod.check_device_memory
    real_free = gpu_mod.free_device_bytes

    def checked(n_panels, dtype, device=None, **options):
        current[0] = gpu_mod.required_bytes(n_panels, dtype, **options)
        out = real_check(n_panels, dtype, device, **options)
        # The next free-memory reading is the one of the budget in the solver.
        armed[0] = True
        return out

    def free(device=None):
        if armed[0]:
            armed[0] = False
            return current[0] + margin
        return real_free(device)

    monkeypatch.setattr(gpu_mod, "check_device_memory", checked)
    monkeypatch.setattr(gpu_mod, "free_device_bytes", free)
    constrained = solver.solve_conditions(conditions)
    if margin_blocks < 1.0:
        assert not kept, "a margin below one block keeps nothing"
    else:
        assert kept == [block], "a margin of one and a half blocks keeps one 8 N^2 block"
    assert sum(kept) <= margin
    _assert_same_bits((constrained, {}), (reference, {}))


@pytest.mark.gpu
def test_a_half_mesh_call_clears_the_full_solver_device_state(monkeypatch) -> None:
    """The wake index tensors of the full-mesh sub-solver go at the end of the call too."""
    _need_warp()
    from ventorum import gpu

    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    conditions = [FlightCondition(V_inf=30.0, alpha=np.radians(2.0), beta=np.radians(5.0), h=0.6)]
    solver = PanelSolver(_wing_mesh(), backend="gpu", dtype="float32")
    solver.solve_conditions(conditions)
    sub = solver._full_solver
    assert sub is not None, "a sideslip in ground effect uses the full-mesh sub-solver"
    assert sub._gpu_wake_index is None and not sub._gpu_strips


@pytest.mark.gpu
def test_strips_go_with_their_configuration(monkeypatch) -> None:
    """Clearing the strips of a configuration drops their device copies; each set is its own array."""
    _need_warp()
    from ventorum import gpu

    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    solver = PanelSolver(_wing_mesh(), backend="gpu", dtype="float32")
    cfg = _ground_config(solver)
    solver._config_strips(cfg)
    names = ("self", "m", "g", "yg")
    assert set(solver._gpu_strips) == set(names)
    for i, a in enumerate(names):
        assert cfg.strips[a].base is None or cfg.strips[a].base.shape == cfg.strips[a].shape
        for b in names[i + 1:]:
            assert not np.shares_memory(cfg.strips[a], cfg.strips[b])
    other = _ground_config(solver)
    other.strips["self"] = np.zeros_like(cfg.strips["self"])
    solver._clear_strips(other)
    assert set(solver._gpu_strips) == set(names), "the copies of another configuration stay"
    solver._clear_strips(cfg)
    assert not cfg.strips and not solver._gpu_strips


@pytest.mark.gpu
def test_gpu_post_arms_follow_the_reference_point(monkeypatch) -> None:
    """An edit of the reference point rebuilds the cached geometry arms of the GPU post-processing."""
    _need_warp()
    from ventorum import gpu
    from ventorum.panel3d.solver import _condition_arrays

    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    mesh = _wing_mesh()
    condition = _conditions()[0]
    solver = PanelSolver(mesh, backend="gpu", dtype="float64")
    solver.solve_conditions([condition])
    cfg = next(iter(solver._configs.values()))
    coeffs = _condition_arrays([condition])[0]
    solver._evaluate_results_batch(cfg, [condition], coeffs)
    geometry = cfg.gpu_post[0]
    old_arm = geometry["arm"].clone()
    # An unchanged reference point keeps the cached tensors.
    solver._evaluate_results_batch(cfg, [condition], coeffs)
    assert cfg.gpu_post[0] is geometry
    # A new reference point rebuilds them, like the Trefftz arms.
    new_point = np.array([0.3, 0.0, 0.2])
    solver.ref_point = new_point.copy()
    solver._evaluate_results_batch(cfg, [condition], coeffs)
    fresh = PanelSolver(mesh, backend="gpu", dtype="float64", ref_point=new_point)
    fresh.solve_conditions([condition])
    fresh_cfg = next(iter(fresh._configs.values()))
    np.testing.assert_array_equal(cfg.gpu_post[0]["arm"].cpu().numpy(), fresh_cfg.gpu_post[0]["arm"].cpu().numpy())
    np.testing.assert_array_equal(cfg.gpu_post[0]["moment_arm"].cpu().numpy(),
                                  fresh_cfg.gpu_post[0]["moment_arm"].cpu().numpy())
    assert not np.array_equal(cfg.gpu_post[0]["arm"].cpu().numpy(), old_arm.cpu().numpy())
