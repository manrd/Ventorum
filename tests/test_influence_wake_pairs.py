# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity and work counts for shared wake pairs in influence matrices."""

from __future__ import annotations

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero import vortex as V
from ventorum.aero.system import build_sources, make_ground_plane, panel_targets
from ventorum.geometry.lattice import build_lattice
from ventorum.solvers.core import _unknown_map


def _case(symmetry=True, ground=False, chord_spacing="uniform", n_chord=4):
    """Return a small wing and tail with different source core groups."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=4.0, sweep_le=np.radians(15.0),
        sections=[vt.WingSection(y_frac=0.0, chord=1.2), vt.WingSection(y_frac=1.0, chord=0.6)],
    )
    tail = vt.LiftingSurface(
        name="tail", semi_span=1.2, position=np.array([3.5, 0.0, 0.2]),
        sections=[vt.WingSection(y_frac=0.0, chord=0.5), vt.WingSection(y_frac=1.0, chord=0.4)],
    )
    st = vt.SolverSettings(n_panels=6, n_chord=n_chord, chord_spacing=chord_spacing, use_symmetry=symmetry)
    lat = build_lattice(vt.Aircraft(surfaces=[wing, tail]), st, collocation="vlm",
                        n_chord=n_chord, chord_spacing=chord_spacing)
    assert lat.n_chord == n_chord
    cond = vt.FlightCondition(alpha=np.radians(4.0))
    gp = make_ground_plane(lat, 0.8, cond.alpha, height_ref="min") if ground else None
    umap = _unknown_map(lat, cond, gp, symmetry)
    return lat, cond, gp, umap


@pytest.fixture(params=["numpy", "numba", "cython", "torch"])
def backend(request, monkeypatch):
    """Select each available CPU backend without a machine profile."""
    if request.param == "cython" and not V._HAVE_CYTHON:
        pytest.skip("The Cython extension is not built.")
    if request.param == "torch":
        pytest.importorskip("torch")
        monkeypatch.setenv("VENTORUM_TORCH_DEVICE", "cpu")
    monkeypatch.setattr(V, "_kernel_backend", request.param)
    return request.param


@pytest.mark.parametrize("symmetry", [False, True])
@pytest.mark.parametrize("ground", [False, True])
@pytest.mark.parametrize("chord_spacing", ["uniform", "cosine"])
def test_cached_matrix_keeps_source_order(backend, monkeypatch, symmetry, ground, chord_spacing):
    """Shared pairs keep the matrix bits, source signs and target core rule."""
    lat, cond, gp, umap = _case(symmetry, ground, chord_spacing)
    rows = umap.unknown_panels
    tg = panel_targets(lat, rows)
    cache = {}
    for angle in (cond.alpha, np.radians(-2.0)):
        direction = np.array([np.cos(angle), 0.0, np.sin(angle)])
        src = build_sources(lat, direction, umap, gp)
        monkeypatch.setattr(V, "_WAKE_MERGE_ENABLED", False)
        ref = V.influence_matrix(lat.cp[rows], lat.normal_bc[rows], src, umap.n, tg, cache, "matrix")
        monkeypatch.setattr(V, "_WAKE_MERGE_ENABLED", True)
        new = V.influence_matrix(lat.cp[rows], lat.normal_bc[rows], src, umap.n, tg, cache, "matrix")
        np.testing.assert_array_equal(new, ref)
        with monkeypatch.context() as context:
            context.setattr(V, "_kernel_backend", "numpy")
            numpy_ref = V.influence_matrix(lat.cp[rows], lat.normal_bc[rows], src, umap.n, tg)
        assert np.max(np.abs(new - numpy_ref)) <= 1e-12 * max(1.0, np.max(np.abs(numpy_ref)))


def test_cached_wake_evaluates_each_pair_once(backend, monkeypatch):
    """Compiled assembly evaluates only representatives after the fixed call."""
    if backend == "numpy":
        pytest.skip("The numpy reference keeps the full horseshoe calculation.")
    lat, cond, gp, umap = _case()
    src = build_sources(lat, np.array([1.0, 0.0, 0.0]), umap, gp)
    rows = umap.unknown_panels
    calls = []
    original = V._normal_influence

    def counted(name, args, parts, kin):
        calls.append((parts, args[2].shape[0]))
        return original(name, args, parts, kin)

    monkeypatch.setattr(V, "_normal_influence", counted)
    cache = {}
    for _ in range(2):
        V.influence_matrix(lat.cp[rows], lat.normal_bc[rows], src, umap.n,
                           panel_targets(lat, rows), cache, "matrix")
    assert calls == [(1, src.n), (2, lat.n_strips), (2, lat.n_strips)]


@pytest.mark.parametrize("n_chord", [1, 4])
def test_uncached_and_cache_limit_fallbacks(backend, monkeypatch, n_chord):
    """Unique pairs and a refused cache keep the existing matrix path."""
    lat, cond, gp, umap = _case(n_chord=n_chord)
    rows = umap.unknown_panels
    src = build_sources(lat, np.array([1.0, 0.0, 0.0]), umap, gp)
    args = (lat.cp[rows], lat.normal_bc[rows], src, umap.n, panel_targets(lat, rows))
    ref = V.influence_matrix(*args)
    monkeypatch.setattr(V, "_CACHE_LIMIT_BYTES", 0)
    np.testing.assert_array_equal(V.influence_matrix(*args, cache={}, cache_key="matrix"), ref)


def test_cached_chain_with_irregular_columns(backend, monkeypatch):
    """Leg chains and unequal source counts retain signed source order."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=4.0,
        sections=[vt.WingSection(y_frac=y, chord=1.0, shape="2412") for y in (0.0, 1.0)],
        controls=[vt.ControlSurface("flap", 0.0, 1.0, 0.7, np.radians(5.0))],
    )
    lat = build_lattice(vt.Aircraft(surfaces=[wing]), vt.SolverSettings(n_panels=6), n_chord=6)
    umap = _unknown_map(lat, vt.FlightCondition(), None, False)
    src = build_sources(lat, np.array([1.0, 0.0, 0.0]), umap, None)
    assert src.has_chains
    src.column = np.arange(src.n) % 7
    src.sign = np.where(np.arange(src.n) % 3, 1.0, -1.0)
    tg = panel_targets(lat, np.arange(lat.n_panels))
    args = (lat.cp, lat.normal_bc, src, 7, tg)
    monkeypatch.setattr(V, "_WAKE_MERGE_ENABLED", False)
    ref = V.influence_matrix(*args, cache={}, cache_key="matrix")
    monkeypatch.setattr(V, "_WAKE_MERGE_ENABLED", True)
    new = V.influence_matrix(*args, cache={}, cache_key="matrix")
    np.testing.assert_array_equal(new, ref)


@pytest.mark.parametrize("name", ["numba", "cython"])
def test_wake_fold_kernel_matches_numpy(name, monkeypatch):
    """The compiled table fold follows numpy additions in source order."""
    if name == "cython" and not V._HAVE_CYTHON:
        pytest.skip("The Cython extension is not built.")
    rng = np.random.default_rng(18)
    table = rng.normal(size=(40, 5))
    inverse = np.repeat(np.arange(5, dtype=np.int64), 3)
    columns = np.arange(15, dtype=np.int64) % 4
    signs = np.where(np.arange(15) % 3, 1.0, -1.0)
    ref = np.zeros((40, 4))
    np.add.at(ref, (slice(None), columns), table[:, inverse] * signs)
    if name == "numba":
        new = V._nb.fold_wake_kernel(table, inverse, signs, columns, 4)
        np.testing.assert_array_equal(new, ref)
    else:
        for openmp in (True, False):
            monkeypatch.setattr(V, "_CY_OPENMP", openmp)
            new = V._cy_call("fold_wake_kernel", table, inverse, signs, columns, 4)
            np.testing.assert_array_equal(new, ref)


def test_older_cython_extension_keeps_unmerged_path(monkeypatch):
    """An older optional extension still computes the cached matrix."""
    if not V._HAVE_CYTHON:
        pytest.skip("The Cython extension is not built.")
    monkeypatch.setattr(V, "_kernel_backend", "cython")
    lat, cond, gp, umap = _case()
    rows = umap.unknown_panels
    src = build_sources(lat, np.array([1.0, 0.0, 0.0]), umap, gp)
    args = (lat.cp[rows], lat.normal_bc[rows], src, umap.n, panel_targets(lat, rows))
    ref = V.influence_matrix(*args, cache={}, cache_key="matrix")
    monkeypatch.delattr(V._cy, "fold_wake_kernel", raising=False)
    new = V.influence_matrix(*args, cache={}, cache_key="matrix")
    np.testing.assert_array_equal(new, ref)


def test_pair_table_respects_the_memory_limit(backend, monkeypatch):
    """A folded matrix can fit when its mostly unique wake table does not."""
    lat, cond, gp, umap = _case()
    rows = umap.unknown_panels
    src = build_sources(lat, np.array([1.0, 0.0, 0.0]), umap, gp)
    src.rc = np.linspace(1e-4, 2e-4, src.n)
    src.rc[1] = src.rc[0]
    assert V._wake_pair_groups(src)[0].n == src.n - 1
    args = (lat.cp[rows], lat.normal_bc[rows], src, umap.n, panel_targets(lat, rows))
    monkeypatch.setattr(V, "_WAKE_MERGE_ENABLED", False)
    ref = V.influence_matrix(*args, cache={}, cache_key="matrix")
    monkeypatch.setattr(V, "_WAKE_MERGE_ENABLED", True)
    monkeypatch.setattr(V, "_CACHE_LIMIT_BYTES", len(rows) * umap.n * 8)
    calls = []
    original = V._normal_influence

    def counted(name, packed, parts, kin):
        calls.append((parts, packed[2].shape[0]))
        return original(name, packed, parts, kin)

    monkeypatch.setattr(V, "_normal_influence", counted)
    new = V.influence_matrix(*args, cache={}, cache_key="matrix")
    np.testing.assert_array_equal(new, ref)
    assert calls == ([] if backend == "numpy" else [(1, src.n), (2, src.n)])


@pytest.mark.gpu
@pytest.mark.parametrize("kernel", ["warp", "torch"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("symmetry", [False, True])
@pytest.mark.parametrize("ground", [False, True])
def test_gpu_wake_table_matches_unmerged(monkeypatch, kernel, precision, symmetry, ground):
    """The existing GPU twin shares wake pairs and keeps the matrix values."""
    from ventorum import gpu

    if not gpu.available() or (kernel == "warp" and not gpu.warp_available()):
        pytest.skip("The requested GPU backend is not available.")
    import torch

    from ventorum.gpu import engine

    monkeypatch.setattr(gpu, "_kernels", kernel)
    lat, cond, gp, umap = _case(symmetry, ground)
    dl = engine.DeviceLattice(lat, precision)
    md = dl.unknown_map(lat, umap)
    direction = engine._f64(np.array([[np.cos(cond.alpha), 0.0, np.sin(cond.alpha)]]))
    cs = engine.CaseData(dl, direction, [gp])
    ref = engine.vlm_system(dl, md, cs, 0, 1).cpu().numpy()
    calls = []
    launch = engine.launch

    def counted(kern, dim, inputs):
        if kern is dl.k.wake_table:
            calls.append(dim)
        return launch(kern, dim, inputs)

    monkeypatch.setattr(engine, "launch", counted)
    new = engine.vlm_system(dl, md, cs, 0, 1, lat).cpu().numpy()
    assert calls == [(1, lat.n_strips, umap.n)] * (2 if ground else 1)
    # In float32 the wake-table path and the plain path of the existing GPU
    # twin round differently (one float32 unit), also before the CPU change;
    # float64 is exact in free air.
    if not ground and precision == "float64":
        np.testing.assert_array_equal(new, ref)
    else:
        tol = 1e-12 if precision == "float64" else 1e-5
        assert np.max(np.abs(new - ref)) <= tol * max(1.0, np.max(np.abs(ref)))
    monkeypatch.setattr(V, "_kernel_backend", "numpy")
    rows = umap.unknown_panels
    src = build_sources(lat, direction.cpu().numpy()[0], umap, gp)
    numpy_ref = V.influence_matrix(lat.cp[rows], lat.normal_bc[rows], src, umap.n, panel_targets(lat, rows))
    tol = 1e-12 if precision == "float64" else 1e-5
    assert np.max(np.abs(new[0].T - numpy_ref)) <= tol * max(1.0, np.max(np.abs(numpy_ref)))
    torch.cuda.synchronize()
