# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity tests of the 3D panel Numba pair kernel.

The pair kernel of the base commit is frozen in this file as a private
reference function (``_pair_nb_frozen``). Every public Numba entry point
that runs the pair kernel must return the same bits as the frozen copy,
and must agree with the numpy reference of
:mod:`ventorum.panel3d.kernels` to round-off.

Cases:

* a wing panel set from the mesh builder,
* the same set with its mirror about y = 0 (symmetry pair),
* the same set with its ground image (ground pair),
* a planar wake strip set (doublet-only path).

Targets: own centroids, near field (0.05 to 1 diameter), far field
(8 and 40 diameters), points on the panel plane, edge midpoints and
corners. Both the float64 path and the float32 developer path of the
on-plane band are checked. The results must not depend on the target
block size of the kernel, and the kernel must not read an empty second
panel set.
"""

from __future__ import annotations

import numpy as np
import pytest

from numba import get_num_threads, njit, prange, set_num_threads

from ventorum.airfoil import airfoil
from ventorum.core.datatypes import LiftingSurface, WingSection
from ventorum.panel3d import kernels as ref
from ventorum.panel3d import kernels_numba as nb
from ventorum.panel3d.images import mirror_panels_y, reflect_panels_plane
from ventorum.panel3d.mesh import mesh_lifting_surface

_GROUND = (np.array([0.0, 0.0, 1.0]), -0.7)

#: Helpers of the base kernel. The task does not change them, so the
#: frozen copy calls the same functions.
_pair_bc = nb._pair_bc
_pair_c = nb._pair_c
_geometry_nb = nb._geometry_nb


@njit(cache=True, parallel=True, fastmath=False)
def _pair_nb_frozen(P, pan_a, pan_b, sign, has_b, S, C, R, want_c, want_rhs, far_ratio, use_far, eps, factor,
                    tile=0):
    """Base-commit pair kernel, kept as the reference of the parity tests.

    This is a copy of ``ventorum.panel3d.kernels_numba._pair_nb`` before
    the tiling and hoisting change. The unused *tile* parameter lets the
    test substitute it for the new kernel, whose call adds that argument.
    """
    ga = _geometry_nb(pan_a, eps, factor)
    gb = _geometry_nb(pan_b, eps, factor)
    cen_a, nor_a, lax_a, max_a, xl_a, yl_a, dx_a, dy_a, el_a, act_a, cor_a, ar_a, di_a, tol_a = ga[:14]
    cen_b, nor_b, lax_b, max_b, xl_b, yl_b, dx_b, dy_b, el_b, act_b, cor_b, ar_b, di_b, tol_b = gb[:14]
    fc_a, qm_a = ga[14], ga[15]
    fc_b, qm_b = gb[14], gb[15]
    nM = pan_a.shape[0]
    nK = S.shape[1]
    for i in prange(P.shape[0]):
        px = P[i, 0]
        py = P[i, 1]
        pz = P[i, 2]
        acc = np.zeros(nK, dtype=np.float64)
        for j in range(nM):
            if want_rhs:
                b, c = _pair_bc(px, py, pz, cen_a[j], fc_a[j], qm_a[j], nor_a[j], lax_a[j], max_a[j], xl_a[j],
                                yl_a[j], dx_a[j], dy_a[j], el_a[j], act_a[j], ar_a[j], di_a[j],
                                tol_a[j], far_ratio, use_far)
                if has_b:
                    b2, c2 = _pair_bc(px, py, pz, cen_b[j], fc_b[j], qm_b[j], nor_b[j], lax_b[j], max_b[j],
                                      xl_b[j], yl_b[j], dx_b[j], dy_b[j], el_b[j], act_b[j],
                                      ar_b[j], di_b[j], tol_b[j], far_ratio, use_far)
                    b = b + sign * b2
                    c = c + sign * c2
                for k in range(nK):
                    acc[k] += b * S[j, k]
            else:
                c = _pair_c(px, py, pz, cen_a[j], fc_a[j], qm_a[j], nor_a[j], lax_a[j], max_a[j], xl_a[j],
                            yl_a[j], el_a[j], act_a[j], ar_a[j], di_a[j], tol_a[j], far_ratio,
                            use_far)
                if has_b:
                    c2 = _pair_c(px, py, pz, cen_b[j], fc_b[j], qm_b[j], nor_b[j], lax_b[j], max_b[j], xl_b[j],
                                 yl_b[j], el_b[j], act_b[j], ar_b[j], di_b[j], tol_b[j],
                                 far_ratio, use_far)
                    c = c + sign * c2
            if want_c:
                C[i, j] = c
        if want_rhs:
            for k in range(nK):
                R[i, k] = acc[k]


def _rel_err(new: np.ndarray, reference: np.ndarray) -> float:
    """Return the maximum relative difference of *new* against *reference* [-]."""
    denom = float(np.max(np.abs(reference)))
    if denom == 0.0:
        return float(np.max(np.abs(new)))
    return float(np.max(np.abs(new - reference)) / denom)


def _assert_parity(new: np.ndarray, reference: np.ndarray, tol: float, name: str) -> None:
    """Assert agreement to *tol* relative or 1e-14 absolute."""
    err = _rel_err(new, reference)
    abs_err = float(np.max(np.abs(new - reference)))
    assert err <= tol or abs_err <= 1e-14, f"{name}: rel {err:.3e} abs {abs_err:.3e} above {tol:.1e}"


def _assert_same_bits(new: np.ndarray, reference: np.ndarray, name: str) -> None:
    """Assert that two arrays have the same dtype, shape and bit patterns."""
    assert new.dtype == reference.dtype, f"{name}: dtype {new.dtype} != {reference.dtype}"
    assert new.shape == reference.shape, f"{name}: shape {new.shape} != {reference.shape}"
    assert np.array_equal(new, reference), f"{name}: max rel {_rel_err(new, reference):.3e}, not bit-identical"


def _wing_panels() -> np.ndarray:
    """Return a half wing panel set of a rectangular wing in m."""
    surface = LiftingSurface(
        name="Wing",
        semi_span=2.0,
        sections=[WingSection(y_frac=0.0, chord=1.0), WingSection(y_frac=1.0, chord=1.0)],
        is_symmetric=True,
    )
    mesh = mesh_lifting_surface(surface, airfoil("0012").coords, n_chord=4, n_span=4, half=True)
    return np.ascontiguousarray(np.asarray(mesh.nodes)[np.asarray(mesh.panels)], dtype=np.float64)


def _wake_panels(n: int = 8, chord: float = 0.6, span: float = 2.0) -> np.ndarray:
    """Return a planar wake strip set with n strips in m."""
    ys = np.linspace(0.0, span, n + 1)
    return np.ascontiguousarray(np.array([
        [[0.0, ys[k], 0.0], [0.0, ys[k + 1], 0.0], [chord, ys[k + 1], 0.0], [chord, ys[k], 0.0]]
        for k in range(n)
    ], dtype=np.float64))


def _pair_sets(kind: str):
    """Return (panels_a, panels_b or None, sign) of one pair case."""
    wing = _wing_panels()
    if kind == "wing":
        return wing, None, 1.0
    if kind == "mirror":
        return wing, np.ascontiguousarray(mirror_panels_y(wing)), -1.0
    if kind == "ground":
        return wing, np.ascontiguousarray(reflect_panels_plane(wing, *_GROUND)), 1.0
    if kind == "ground_antisym":
        return wing, np.ascontiguousarray(reflect_panels_plane(wing, *_GROUND)), -1.0
    if kind == "wake":
        return _wake_panels(), None, 1.0
    if kind == "wake_mirror":
        wake = _wake_panels()
        return wake, np.ascontiguousarray(mirror_panels_y(wake)), 1.0
    raise ValueError(f"unknown pair kind {kind}")


def _targets(panels: np.ndarray, seed: int = 9) -> np.ndarray:
    """Return own-centroid, near, far, on-plane, edge and corner targets in m."""
    rng = np.random.default_rng(seed)
    geom = ref._precompute_geometry(panels)
    pts = [geom.centroid]
    for scale in (0.05, 0.3, 1.0, 8.0, 40.0):
        direction = rng.normal(size=(len(panels), 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        pts.append(geom.centroid + scale * geom.diameter[:, None] * direction)
    # On the panel plane, inside and outside the panel.
    pts.append(geom.centroid + 0.2 * geom.diameter[:, None] * geom.l_axis)
    pts.append(geom.centroid + 2.0 * geom.diameter[:, None] * geom.m_axis)
    # Edges and corners of every panel.
    pts.append(0.5 * (panels + np.roll(panels, -1, axis=1)).reshape(-1, 3))
    pts.append(panels.reshape(-1, 3))
    return np.ascontiguousarray(np.vstack(pts))


def _sigma(n_panels: int, n_cols: int = 3, seed: int = 3) -> np.ndarray:
    """Return source strengths with shape (M, K) in m/s."""
    return np.random.default_rng(seed).normal(size=(n_panels, n_cols))


def _reference(points, panels_a, panels_b, sign, sigma, far_ratio):
    """Return the pair results from the separate numpy matrices."""
    b_a, c_a = ref.influence_matrices(points, panels_a, far_ratio=far_ratio)
    if panels_b is None:
        return c_a, b_a @ sigma
    b_b, c_b = ref.influence_matrices(points, panels_b, far_ratio=far_ratio)
    return c_a + sign * c_b, (b_a + sign * b_b) @ sigma


_KINDS = ["wing", "mirror", "ground", "ground_antisym", "wake", "wake_mirror"]


def _entry_results(points, panels_a, panels_b, sign, sigma, far_ratio):
    """Return the results of every public Numba entry point that uses the pair kernel."""
    return {
        "pair_system": nb.pair_system_numba(points, panels_a, panels_b, sign, sigma, far_ratio=far_ratio),
        "source_pair_rhs": nb.source_pair_rhs_numba(points, panels_a, panels_b, sign, sigma, far_ratio=far_ratio),
        "doublet_pair_matrix": nb.doublet_pair_matrix_numba(points, panels_a, panels_b, sign, far_ratio=far_ratio),
    }


@pytest.mark.parametrize("far_ratio", [5.0, np.inf])
@pytest.mark.parametrize("kind", _KINDS)
def test_pair_entry_points_match_frozen_kernel(kind, far_ratio, monkeypatch):
    """Every pair entry point returns the same bits as the frozen base kernel."""
    panels_a, panels_b, sign = _pair_sets(kind)
    points = _targets(panels_a)
    sigma = _sigma(len(panels_a))
    new = _entry_results(points, panels_a, panels_b, sign, sigma, far_ratio)
    with monkeypatch.context() as patch:
        patch.setattr(nb, "_pair_nb", _pair_nb_frozen)
        frozen = _entry_results(points, panels_a, panels_b, sign, sigma, far_ratio)
    for name in new:
        got, expected = new[name], frozen[name]
        if isinstance(got, tuple):
            for part, got_part, exp_part in zip(("C", "R"), got, expected):
                _assert_same_bits(got_part, exp_part, f"{name} {part} {kind} far={far_ratio}")
        else:
            _assert_same_bits(got, expected, f"{name} {kind} far={far_ratio}")


@pytest.mark.parametrize("far_ratio", [5.0, np.inf])
@pytest.mark.parametrize("kind", _KINDS)
def test_pair_entry_points_match_numpy(kind, far_ratio):
    """Every pair entry point agrees with the numpy reference to round-off."""
    panels_a, panels_b, sign = _pair_sets(kind)
    points = _targets(panels_a)
    sigma = _sigma(len(panels_a))
    exp_c, exp_r = _reference(points, panels_a, panels_b, sign, sigma, far_ratio)
    got_c, got_r = nb.pair_system_numba(points, panels_a, panels_b, sign, sigma, far_ratio=far_ratio)
    _assert_parity(got_c, exp_c, 1e-12, f"pair_system C {kind} far={far_ratio}")
    _assert_parity(got_r, exp_r, 1e-12, f"pair_system R {kind} far={far_ratio}")
    _assert_parity(nb.source_pair_rhs_numba(points, panels_a, panels_b, sign, sigma, far_ratio=far_ratio),
                   exp_r, 1e-12, f"source_pair_rhs {kind} far={far_ratio}")
    _assert_parity(nb.doublet_pair_matrix_numba(points, panels_a, panels_b, sign, far_ratio=far_ratio),
                   exp_c, 1e-12, f"doublet_pair_matrix {kind} far={far_ratio}")


@pytest.mark.parametrize("far_ratio", [5.0, np.inf])
def test_influence_matrices_numba_matches_numpy(far_ratio):
    """influence_matrices_numba agrees with the numpy reference to round-off."""
    for kind in ("wing", "mirror", "ground", "wake"):
        panels_a, panels_b, _ = _pair_sets(kind)
        for panels in ([panels_a] if panels_b is None else [panels_a, panels_b]):
            points = _targets(panels)
            exp_b, exp_c = ref.influence_matrices(points, panels, far_ratio=far_ratio)
            got_b, got_c = nb.influence_matrices_numba(points, panels, far_ratio=far_ratio)
            assert got_b.dtype == np.float64 and got_c.dtype == np.float64
            _assert_parity(got_b, exp_b, 1e-12, f"influence B {kind} far={far_ratio}")
            _assert_parity(got_c, exp_c, 1e-12, f"influence C {kind} far={far_ratio}")


def test_pair_float32_developer_path(unsafe_float32_kernels, monkeypatch):
    """The float32 path gives the same bits as the frozen kernel and stays in float32.

    The float32 on-plane band is a developer path (see
    :func:`ventorum.panel3d.kernels._local_band_factor`). Both kernels
    convert the inputs to float64, so their results must be identical.
    Against the float64 numpy reference the existing float32 gate 1e-4
    holds.
    """
    for kind in ("wing", "ground", "wake"):
        panels_a, panels_b, sign = _pair_sets(kind)
        points = _targets(panels_a)
        sigma = _sigma(len(panels_a))
        pans_a32 = panels_a.astype(np.float32)
        pans_b32 = None if panels_b is None else panels_b.astype(np.float32)
        pts32 = points.astype(np.float32)
        sig32 = sigma.astype(np.float32)
        new = _entry_results(pts32, pans_a32, pans_b32, sign, sig32, 5.0)
        # Restore the new kernel after each kind, so that every kind
        # compares the new kernel with the frozen one.
        with monkeypatch.context() as patch:
            patch.setattr(nb, "_pair_nb", _pair_nb_frozen)
            frozen = _entry_results(pts32, pans_a32, pans_b32, sign, sig32, 5.0)
        assert nb._pair_nb is not _pair_nb_frozen
        for name in new:
            got, expected = new[name], frozen[name]
            if isinstance(got, tuple):
                for part, got_part, exp_part in zip(("C", "R"), got, expected):
                    _assert_same_bits(got_part, exp_part, f"{name} {part} f32 {kind}")
            else:
                _assert_same_bits(got, expected, f"{name} f32 {kind}")
        exp_c, exp_r = _reference(points, panels_a, panels_b, sign, sigma, 5.0)
        got_c, got_r = nb.pair_system_numba(pts32, pans_a32, pans_b32, sign, sig32, far_ratio=5.0)
        assert got_c.dtype == np.float32 and got_r.dtype == np.float32
        floors = {
            "C": _rel_err(got_c.astype(np.float64), exp_c),
            "R": _rel_err(got_r.astype(np.float64), exp_r),
        }
        print(f"float32 pair floors {kind}: {floors}")
        for name, err in floors.items():
            assert err <= 1e-4, f"float32 pair {name} {kind} floor {err:.3e} above 1e-4"


def test_pair_targets_on_plane_edges_and_corners():
    """On-plane targets, edges and corners of both sets stay finite and match numpy.

    Targets sit exactly on the panel plane of the first set: the corners
    and the edge midpoints. The doublet potential takes the body-side
    limit there, so the comparison uses the numpy reference on the same
    inputs.
    """
    panels_a, panels_b, sign = _pair_sets("mirror")
    points = np.ascontiguousarray(np.vstack([
        panels_a.reshape(-1, 3),
        0.5 * (panels_a + np.roll(panels_a, -1, axis=1)).reshape(-1, 3),
        panels_b.reshape(-1, 3),
        0.5 * (panels_b + np.roll(panels_b, -1, axis=1)).reshape(-1, 3),
    ]))
    sigma = _sigma(len(panels_a))
    exp_c, exp_r = _reference(points, panels_a, panels_b, sign, sigma, np.inf)
    got_c, got_r = nb.pair_system_numba(points, panels_a, panels_b, sign, sigma, far_ratio=np.inf)
    assert np.all(np.isfinite(got_c)) and np.all(np.isfinite(got_r))
    _assert_parity(got_c, exp_c, 1e-12, "on-plane C")
    _assert_parity(got_r, exp_r, 1e-12, "on-plane R")


def test_pair_kernel_does_not_read_an_empty_second_set():
    """Without a second panel set the pair kernel does not read that set.

    The entry points pass an empty (0, 4, 3) array when there is no
    second set. The compiled kernel has no bounds checks, so a read of
    that array can stop the process with an access violation. The pure
    Python form of the kernel (``py_func``) indexes numpy arrays, which
    check the bounds: a read of the empty set raises IndexError there.
    The targets are one near-field and one far-field point.
    """
    panels = np.zeros((3, 4, 3))
    for j in range(3):
        panels[j] = [[j, 0.0, 0.0], [j, 1.0, 0.0], [j + 1.0, 1.0, 0.0], [j + 1.0, 0.0, 0.0]]
    points = np.array([[0.5, 0.5, 0.2], [20.0, 0.0, 1.0]])
    sigma = np.ones((3, 1))
    eps = float(np.finfo(np.float64).eps)
    factor = ref._local_band_factor(eps)
    exp_b, exp_c = ref.influence_matrices(points, panels, far_ratio=5.0)
    for want_rhs in (True, False):
        mat = np.empty((2, 3))
        sig = sigma if want_rhs else np.zeros((1, 0))
        rhs = np.zeros((2, 1)) if want_rhs else np.zeros((1, 0))
        nb._pair_nb.py_func(points, panels, np.empty((0, 4, 3)), 1.0, False, sig, mat, rhs, True, want_rhs,
                            5.0, True, eps, factor, 1)
        _assert_parity(mat, exp_c, 1e-12, f"py_func C want_rhs={want_rhs}")
        if want_rhs:
            _assert_parity(rhs, exp_b @ sigma, 1e-12, "py_func R")


def test_pair_results_do_not_depend_on_the_block_size(monkeypatch):
    """The pair kernel gives the same bits for every target block size.

    The block size follows from the target count and the thread count,
    so it changes from one machine to the next. Each target has its own
    sums, so every block size must give the bits of the frozen kernel.
    """
    for kind in ("wing", "ground"):
        panels_a, panels_b, sign = _pair_sets(kind)
        points = _targets(panels_a)
        sigma = _sigma(len(panels_a))
        with monkeypatch.context() as patch:
            patch.setattr(nb, "_pair_nb", _pair_nb_frozen)
            frozen = _entry_results(points, panels_a, panels_b, sign, sigma, 5.0)
        for tile in (1, 3, 32, 64, len(points) + 5):
            with monkeypatch.context() as patch:
                patch.setattr(nb, "_pair_tile", lambda n_points, tile=tile: tile)
                new = _entry_results(points, panels_a, panels_b, sign, sigma, 5.0)
            for name in new:
                got, expected = new[name], frozen[name]
                if isinstance(got, tuple):
                    for part, got_part, exp_part in zip(("C", "R"), got, expected):
                        _assert_same_bits(got_part, exp_part, f"{name} {part} {kind} tile={tile}")
                else:
                    _assert_same_bits(got, expected, f"{name} {kind} tile={tile}")


def test_pair_block_size_gives_work_to_all_threads():
    """A call with few targets has at least one target block per thread.

    A call with many targets uses the largest block size.
    """
    old = get_num_threads()
    try:
        for n_threads in sorted({1, old}):
            set_num_threads(n_threads)
            for n_points in (1, 2, 31, 32, 33, 102, 1000, 6440):
                tile = nb._pair_tile(n_points)
                assert 1 <= tile <= nb._PAIR_TILE
                n_blocks = -(-n_points // tile)
                assert n_blocks >= min(n_points, n_threads), (n_points, n_threads, tile)
            assert nb._pair_tile(10**6) == nb._PAIR_TILE
    finally:
        set_num_threads(old)
