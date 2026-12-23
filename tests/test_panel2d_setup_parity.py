# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity tests of the setup speed paths of Ventorum-2D.

The inviscid matrix assembly of :mod:`ventorum.panel2d.solver` and the
panel influences of :mod:`ventorum.panel2d.influence` must give the
values of the former assembly bit for bit. The reference functions of
this file are that former assembly: they evaluate the near and the far
form of each influence on all points and keep the one that applies, and
they take the trailing-edge gap column from the full body source matrix.
The tests run the solvers with these functions in place (reference) and
without them, and compare every output exactly. The bounded cache of the
system matrix must return the matrix of a new assembly bit for bit and
must miss when an input changes. The lift-only probe of the viscous
cold start and the deflected shapes of the flap continuation give the
values of the full computation bit for bit. The wake velocities of the
coupling setup keep the order of the sums of the former contraction, and
the V1 coupling with live 2D polars keeps the bits of the former assembly:
another order of the sums moves the Newton path of the 2D solves.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import threading
from collections import OrderedDict

import numpy as np
import pytest
import scipy.linalg
import torch

from ventorum.airfoil.geometry import AirfoilShape
from ventorum.panel2d import coupling as cp
from ventorum.panel2d import influence as inf
from ventorum.panel2d import solver as sv
from ventorum.panel2d.solver import solve_inviscid
from ventorum.panel2d.viscous import prepare_case, solve_viscous, solve_viscous_flapped

ANGLES = [-4.0, 0.0, 4.0, 8.0]


# ---------------------------------------------------------------------------
# Reference forms (the former assembly)
# ---------------------------------------------------------------------------


def _ref_linear_vortex_stream_influence(xi, eta, length):
    """Return the former linear vortex influence: both forms on all points."""
    xp = inf._xp_of(xi, eta, length)
    x = inf._as(xp, xi)
    e = inf._as(xp, eta, x if xp is not np else None)
    L = inf._as(xp, length, x if xp is not np else None)
    k = 1.0 / (4.0 * math.pi)
    i0 = inf._f0(xp, x, e) - inf._f0(xp, x - L, e)
    df1 = inf._f1(xp, x, e) - inf._f1(xp, x - L, e)
    near1 = k * ((1.0 - x / L) * i0 + df1 / L)
    near2 = k * ((x / L) * i0 - df1 / L)
    p0, p1, _, _ = inf._far_terms(xp, x, e, L)
    far1 = k * (0.5 * p0 - p1 / L)
    far2 = k * (0.5 * p0 + p1 / L)
    far = inf._far(x, e, L)
    psi1 = xp.where(far, far1, near1)
    psi2 = xp.where(far, far2, near2)
    return inf._scalar_out((psi1, psi2), xi, eta, length)


def _ref_source_standard(xp, x, e, L):
    """Return the former source integral: both forms on all points."""
    t1 = x
    t2 = x - L
    r1 = t1 * t1 + e * e
    r2 = t2 * t2 + e * e
    tiny = inf._tiny(xp, x)
    r1 = xp.where(r1 > tiny, r1, tiny + 0.0 * r1)
    r2 = xp.where(r2 > tiny, r2, tiny + 0.0 * r2)
    pa = xp.arctan2(e, t1)
    pb = xp.arctan2(e, t2)
    near = t1 * pa + 0.5 * e * xp.log(r1) - (t2 * pb + 0.5 * e * xp.log(r2))
    _, _, i0, lam = inf._far_terms(xp, x, e, L)
    far = 0.5 * L * (pa + pb) - (x - 0.5 * L) * i0 + 0.5 * e * lam
    return xp.where(inf._far(x, e, L), far, near)


def _ref_vortex_stream_matrix(nodes, layout, field=None, ground=False):
    """Return the former vortex stream matrix: the full body source matrix for the gap column."""
    xp = sv._xp(nodes)
    field_is_nodes = field is None
    if field_is_nodes:
        field = nodes
    ps, pe = sv.panel_ends(nodes, layout)
    xi, eta, L, _ = sv._local(xp, field, ps, pe)
    eta = xp.where(abs(eta) < 1e-12 * L, 0.0 * eta + 0.0, eta)
    a1, a2 = sv.linear_vortex_stream_influence(xi, eta, L)
    if ground:
        mxi, meta, mL, _ = sv._local(xp, field, sv._mirror(ps), sv._mirror(pe))
        b1, b2 = sv.linear_vortex_stream_influence(mxi, meta, mL)
        a1 = a1 - b1
        a2 = a2 - b2
    out = sv.panel_to_node(a1, a2, layout)
    if any(p >= 0 for p in layout.te_panel):
        src = sv._te_source_stream_matrix(xp, nodes, layout, field, xi, eta, L, ground,
                                          field_is_nodes=field_is_nodes)
        out = out * 1.0
        for b, p in enumerate(layout.te_panel):
            if p < 0:
                continue
            s, e = layout.node_ranges[b]
            col = layout.te_kv[b] * (a1[..., :, p] + a2[..., :, p]) + layout.te_ks[b] * src[..., :, p]
            out[..., :, s] = out[..., :, s] + col
            out[..., :, e - 1] = out[..., :, e - 1] - col
    return out


@contextlib.contextmanager
def reference_assembly():
    """Run the former assembly inside the context (and isolate the free-air cache)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(inf, "linear_vortex_stream_influence", _ref_linear_vortex_stream_influence)
        mp.setattr(sv, "linear_vortex_stream_influence", _ref_linear_vortex_stream_influence)
        mp.setattr(inf, "_source_standard", _ref_source_standard)
        mp.setattr(sv, "vortex_stream_matrix", _ref_vortex_stream_matrix)
        mp.setattr(cp, "_free_air", OrderedDict())
        yield


@contextlib.contextmanager
def own_free_air_cache():
    """Give the solves inside the context an empty free-air cache of their own.

    The cache of the module can hold the LU factorization of the same section from an earlier test of
    the process. A test that sets up a case outside the solver (for example with ``prepare_case``)
    factorizes with several BLAS threads, and the last bits then differ from those of the solver,
    which uses one thread. A solve that reads such an entry does not keep its bits. The reference
    assembly already has its own cache.
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cp, "_free_air", OrderedDict())
        yield


# ---------------------------------------------------------------------------
# Sections and comparison
# ---------------------------------------------------------------------------


def _sections():
    blunt = AirfoilShape.naca("2412", n_points=161)
    sharp = blunt.coords.copy()
    sharp[0] = sharp[-1] = 0.5 * (sharp[0] + sharp[-1])
    return {
        "blunt161": blunt,
        "blunt321": AirfoilShape.naca("4412", n_points=321),
        "sharp161": sharp,
        "two_bodies": [AirfoilShape.naca("0012", n_points=81).coords,
                       AirfoilShape.naca("0012", n_points=61).coords * 0.4 + np.array([1.05, -0.12])],
    }


def _values(obj):
    """Return the fields of a result as a dict of numpy arrays (lists element by element)."""
    out = {}
    for name, value in vars(obj).items():
        if isinstance(value, dict):
            for k, v in value.items():
                out[f"{name}.{k}"] = v
            continue
        out[name] = value
    return out


def _assert_identical(new, ref, path="result"):
    """Assert that two results are equal bit for bit (NaN equal to NaN)."""
    if isinstance(ref, dict):
        assert set(new) == set(ref), path
        for k in ref:
            _assert_identical(new[k], ref[k], f"{path}.{k}")
        return
    if isinstance(ref, (list, tuple)) and not (len(ref) and isinstance(ref[0], (int, float, np.floating))):
        assert len(new) == len(ref), path
        for i, (a, b) in enumerate(zip(new, ref)):
            _assert_identical(a, b, f"{path}[{i}]")
        return
    if isinstance(ref, torch.Tensor):
        new, ref = new.detach().cpu().numpy(), ref.detach().cpu().numpy()
    if isinstance(ref, str) or ref is None:
        assert new == ref, path
        return
    a = np.asarray(new)
    b = np.asarray(ref)
    assert a.shape == b.shape and a.dtype == b.dtype, path
    if b.dtype.kind in "fc":
        assert a.tobytes() == b.tobytes() or np.array_equal(a, b, equal_nan=True) and \
            np.array_equal(np.signbit(a), np.signbit(b)), (path, np.nanmax(np.abs(a - b)))
    else:
        assert np.array_equal(a, b), path


# ---------------------------------------------------------------------------
# Influences and matrices
# ---------------------------------------------------------------------------


def _local_points(rng, n=600):
    """Return field points near and far from unit panels, on the panel line and at its ends."""
    L = rng.uniform(0.002, 0.05, size=(1, 37))
    x = rng.uniform(-0.3, 0.3, size=(n, 1)) + 0.0 * L
    e = rng.uniform(-0.2, 0.2, size=(n, 1)) * np.where(rng.uniform(size=(n, 1)) < 0.5, 0.05, 1.0) + 0.0 * L
    e[:40] = 0.0
    x[40:60] = 0.0
    x[60:80] = L[0]
    return x, e, L


def test_influences_equal_the_reference_forms():
    """The vortex and source stream influences equal both-forms-everywhere evaluation bit for bit."""
    rng = np.random.default_rng(11)
    x, e, L = _local_points(rng)
    _assert_identical(inf.linear_vortex_stream_influence(x, e, L), _ref_linear_vortex_stream_influence(x, e, L))
    # Scalars and broadcast shapes.
    for args in ((0.3, 0.01, 0.02), (0.01, 0.0, 0.02), (x[:, 0], e[:, 0], 0.02), (x[:5], e[:5], L)):
        _assert_identical(inf.linear_vortex_stream_influence(*args), _ref_linear_vortex_stream_influence(*args))
    new = (inf.source_panel_stream_influence(x, e, L), inf.wake_source_stream_influence(x, e, L),
           inf.source_panel_stream_influence(0.01, -0.001, 0.02))
    with reference_assembly():
        ref = (inf.source_panel_stream_influence(x, e, L), inf.wake_source_stream_influence(x, e, L),
               inf.source_panel_stream_influence(0.01, -0.001, 0.02))
    _assert_identical(new, ref)
    # The torch path keeps the former form.
    tx, te_, tL = (torch.as_tensor(a) for a in (x, e, L))
    _assert_identical(inf.linear_vortex_stream_influence(tx, te_, tL),
                      _ref_linear_vortex_stream_influence(tx, te_, tL))


@pytest.mark.parametrize("case", ["blunt161", "blunt321", "sharp161", "two_bodies"])
@pytest.mark.parametrize("ground", [False, True])
def test_matrices_equal_the_reference_assembly(case, ground):
    """Vortex, source and system matrices equal the former assembly bit for bit (also batched)."""
    sec = _sections()[case]
    bodies = [b.coords if isinstance(b, AirfoilShape) else b for b in (sec if isinstance(sec, list) else [sec])]
    layout = sv.panel_layout(bodies)
    if ground:
        nodes = np.stack([np.vstack(sv.place_in_ground_effect(bodies, a, 0.3, "pivot", (0.25, 0.0)))
                          for a in (0.0, 4.0)])
    else:
        nodes = np.vstack(bodies)[None]
    field = nodes[:, ::5] + np.array([0.004, -0.003])
    wake = np.stack([np.linspace(1.0, 2.5, 9), np.full(9, 0.4 if ground else 0.02)], 1)

    def run():
        out = []
        for k in range(nodes.shape[0]):
            out += [sv.vortex_stream_matrix(nodes[k], layout, ground=ground),
                    sv.vortex_stream_matrix(nodes[k], layout, field=field[k], ground=ground),
                    sv.body_source_stream_matrix(nodes[k], layout, ground=ground),
                    sv.wake_source_stream_matrix(nodes[k], wake, ground=ground),
                    sv.system_matrix(nodes[k], layout, ground=ground)]
        out += [sv.system_matrix(nodes, layout, ground=ground),
                sv.vortex_stream_matrix(nodes, layout, field=field, ground=ground)]
        return out

    new = run()
    with reference_assembly():
        ref = run()
    _assert_identical(new, ref)
    # A batched matrix holds the matrices of its slices bit for bit.
    batched = sv.system_matrix(nodes, layout, ground=ground)
    for k in range(nodes.shape[0]):
        _assert_identical(batched[k], sv.system_matrix(nodes[k], layout, ground=ground))


def test_torch_matrices_equal_the_reference_assembly():
    """The torch assembly keeps the former form bit for bit."""
    sec = _sections()["blunt161"].coords
    layout = sv.panel_layout([sec])
    nodes = torch.as_tensor(np.stack([sv.place_in_ground_effect([sec], a, 0.3, "pivot", (0.25, 0.0))[0]
                                      for a in (0.0, 4.0)]))
    new = [sv.system_matrix(nodes, layout, ground=True), sv.system_matrix(nodes[0] + 1.0, layout)]
    with reference_assembly():
        ref = [sv.system_matrix(nodes, layout, ground=True), sv.system_matrix(nodes[0] + 1.0, layout)]
    _assert_identical(new, ref)


# ---------------------------------------------------------------------------
# Solver outputs (the parity set)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["blunt161", "blunt321", "sharp161"])
@pytest.mark.parametrize("height", [None, 0.2, 0.5])
def test_inviscid_solutions_equal_the_reference(case, height):
    """solve_inviscid gives the former results bit for bit (single angle, several angles, repeated calls)."""
    sec = _sections()[case]
    with reference_assembly():
        ref = [_values(solve_inviscid(sec, 4.0, height=height)), _values(solve_inviscid(sec, ANGLES, height=height))]
    for _ in range(2):
        new = [_values(solve_inviscid(sec, 4.0, height=height)), _values(solve_inviscid(sec, ANGLES, height=height))]
        _assert_identical(new, ref)


def test_inviscid_special_paths_equal_the_reference():
    """Two bodies, prescribed sources and the torch backend give the former results bit for bit."""
    secs = _sections()
    sigma = np.random.default_rng(5).normal(scale=0.01, size=sv.panel_layout([secs["blunt161"].coords]).n_panels)

    def run():
        out = []
        for h in (None, 0.5):
            out.append(_values(solve_inviscid(secs["two_bodies"], ANGLES, height=h)))
            out.append(_values(solve_inviscid(secs["blunt161"], ANGLES, height=h, sigma=sigma)))
            out.append(_values(solve_inviscid(secs["blunt161"], ANGLES, height=h, backend="torch",
                                              dtype=torch.float64)))
        return out

    with reference_assembly():
        ref = run()
    _assert_identical(run(), ref)


def _viscous_values(res):
    out = _values(res)
    out.pop("details", None)
    return out


VISCOUS_CASES = {
    "single": lambda: solve_viscous(AirfoilShape.naca("0012", n_points=161), 4.0, 1e6),
    "ground": lambda: solve_viscous(AirfoilShape.naca("4412", n_points=161), 4.0, 1e6, height=0.2),
    "polar5": lambda: solve_viscous(AirfoilShape.naca("2412", n_points=161), [-2.0, 0.0, 2.0, 4.0, 6.0], 1e6),
}


def _assert_case_equals_the_reference(case):
    """Compare two production solves of a case (the second one reads the cache) with the reference."""
    with reference_assembly():
        ref = _viscous_values(VISCOUS_CASES[case]())
    with own_free_air_cache():
        _assert_identical(_viscous_values(VISCOUS_CASES[case]()), ref)
        assert case == "ground" or cp._free_air
        _assert_identical(_viscous_values(VISCOUS_CASES[case]()), ref)


@pytest.mark.parametrize("case", sorted(VISCOUS_CASES))
def test_viscous_solutions_equal_the_reference(case):
    """solve_viscous gives the former loads, distributions, transition and counters bit for bit."""
    _assert_case_equals_the_reference(case)


def test_the_parity_does_not_depend_on_an_earlier_test():
    """An entry that another test left in the free-air cache does not reach the parity solves.

    The parity test failed by 6.7e-16 in Cl when an earlier test of the same process had set up the
    same section outside the one-thread BLAS context of the solver. The entry of this test differs by
    1e-13 relative, so the result does not depend on the number of BLAS threads.
    """
    coords = np.asarray(AirfoilShape.naca("0012", n_points=161).coords, dtype=np.float64)
    with own_free_air_cache():
        cp._free_air_matrices(coords, sv.panel_layout([coords]))
        key, (lu, psi) = next(iter(cp._free_air.items()))
    other = ((lu[0] * (1.0 + 1e-13), lu[1]), psi)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cp, "_free_air", OrderedDict({key: other}))
        changed = solve_viscous(coords, 4.0, 1e6)
        assert cp._free_air[key] is other, "the solve must read the entry of this section"
        _assert_case_equals_the_reference("single")
        assert cp._free_air[key] is other
    with own_free_air_cache():
        assert changed.Cl != solve_viscous(coords, 4.0, 1e6).Cl


def test_a_setup_outside_the_solver_keeps_the_bits_of_a_later_solve(monkeypatch):
    """The free-air entry has the same bits from a setup outside the solver and from a solve.

    Regression: ``prepare_case`` outside a solver factorized the matrix with all BLAS threads, and the
    solvers factorize on one thread. The last bits of the two factors differ. The entry stays in the
    cache of the process, so a later ``solve_viscous`` of the section gave another Cl (4e-15 here).
    """
    from ventorum.utils import parallel

    ctl = parallel._blas_controller()
    if ctl is None:
        pytest.skip("threadpoolctl is not installed: the BLAS thread count cannot be set")
    shape = AirfoilShape.naca("2412", n_points=161)
    with own_free_air_cache():
        fresh = _viscous_values(solve_viscous(shape, 4.0, 1e6))
        (entry,) = cp._free_air.values()
    threads = []
    factor = scipy.linalg.lu_factor

    def spy(matrix, *args, **kwargs):
        threads.append(max(lib["num_threads"] for lib in ctl.info() if lib["user_api"] == "blas"))
        return factor(matrix, *args, **kwargs)

    monkeypatch.setattr(scipy.linalg, "lu_factor", spy)
    with own_free_air_cache(), ctl.limit(limits=4, user_api="blas"):
        prepare_case(shape, 4.0, 1e6, ncrit=9.0, xtr=(1.0, 1.0), height=None, height_reference="pivot",
                     wake_length=1.0, n_wake=30)
        (outside,) = cp._free_air.values()
        assert threads == [1]
        _assert_identical([*outside[0], outside[1]], [*entry[0], entry[1]])
        _assert_identical(_viscous_values(solve_viscous(shape, 4.0, 1e6)), fresh)
        (after,) = cp._free_air.values()
        assert after is outside, "the solve must read the entry of the setup"


@pytest.mark.slow
def test_flapped_continuation_equals_the_reference():
    """A flapped section with deflection continuation (3 angles) gives the former results bit for bit."""

    def run():
        res = solve_viscous_flapped(AirfoilShape.naca("2412", n_points=161), [4.0, 8.0, -2.0], 1e6,
                                    x_hinge=0.75, deflection_deg=10.0)
        details = [(d["reached_deflection"], d["step_history"]) for d in res.details]
        return _viscous_values(res), details

    with reference_assembly():
        ref, ref_details = run()
    with own_free_air_cache():
        new, new_details = run()
    _assert_identical(new, ref)
    assert new_details == ref_details


# ---------------------------------------------------------------------------
# Cache of the system matrix
# ---------------------------------------------------------------------------


@pytest.fixture
def empty_cache(monkeypatch):
    """Give the test an empty matrix cache and zero work counters."""
    monkeypatch.setattr(sv, "_matrices", OrderedDict())
    monkeypatch.setattr(sv, "_matrix_counts", {"hits": 0, "builds": 0})
    return sv._matrix_counts


def _case(ground=False, n_points=161):
    coords = AirfoilShape.naca("2412", n_points=n_points).coords
    layout = sv.panel_layout([coords])
    if ground:
        coords = sv.place_in_ground_effect([coords], 4.0, 0.3, "pivot", (0.25, 0.0))[0]
    return coords, layout


@pytest.mark.parametrize("ground", [False, True])
def test_cache_hit_equals_a_new_assembly_and_returns_copies(empty_cache, ground):
    """A hit is the matrix of a new assembly; the caller gets a new writeable array each time."""
    nodes, layout = _case(ground)
    direct = sv.system_matrix(nodes, layout, ground=ground)
    first = sv._cached_system_matrix(nodes, layout, ground=ground)
    second = sv._cached_system_matrix(nodes, layout, ground=ground)
    assert empty_cache == {"hits": 1, "builds": 1}
    _assert_identical(first, direct)
    _assert_identical(second, direct)
    assert first.flags.writeable and second.flags.writeable and first.flags.c_contiguous
    stored = next(iter(sv._matrices.values()))
    assert not stored.flags.writeable
    assert not np.shares_memory(second, stored) and not np.shares_memory(first, stored)
    second[:] = 7.0
    first[0, 0] = np.nan
    _assert_identical(sv._cached_system_matrix(nodes, layout, ground=ground), direct)


def test_cache_follows_a_changed_influence_constant(empty_cache, monkeypatch):
    """A changed constant of the influence module bypasses the cache, and the result follows it."""
    nodes, layout = _case()
    base = sv._cached_system_matrix(nodes, layout)
    monkeypatch.setattr(inf, "_TWO_PI", inf._TWO_PI / 2.0)
    changed = sv._cached_system_matrix(nodes, layout)
    _assert_identical(changed, sv.system_matrix(nodes, layout))
    assert not np.array_equal(changed, base)
    monkeypatch.undo()
    _assert_identical(sv._cached_system_matrix(nodes, layout), base)


def test_cache_misses_when_an_input_changes(empty_cache):
    """Edited and copied nodes, the ground setting and the layout are in the key; results follow the inputs."""
    nodes, layout = _case()
    nodes = nodes.copy()
    base = sv._cached_system_matrix(nodes, layout)
    # Edit the node array in place.
    nodes[40, 1] += 1e-3
    edited = sv._cached_system_matrix(nodes, layout)
    assert empty_cache["builds"] == 2
    _assert_identical(edited, sv.system_matrix(nodes, layout))
    assert not np.array_equal(edited, base)
    # A copy holds the same values: the result is the matrix of the copy.
    copy = nodes.copy()
    _assert_identical(sv._cached_system_matrix(copy, layout), sv.system_matrix(copy, layout))
    # An edited copy misses and does not change the result of the original.
    copy[10, 0] -= 2e-3
    builds = empty_cache["builds"]
    _assert_identical(sv._cached_system_matrix(copy, layout), sv.system_matrix(copy, layout))
    assert empty_cache["builds"] == builds + 1
    _assert_identical(sv._cached_system_matrix(nodes, layout), edited)
    # Ground on and off.
    lifted = nodes + np.array([0.0, 0.5])
    builds = empty_cache["builds"]
    free = sv._cached_system_matrix(lifted, layout)
    ground = sv._cached_system_matrix(lifted, layout, ground=True)
    assert empty_cache["builds"] == builds + 2
    _assert_identical(free, sv.system_matrix(lifted, layout))
    _assert_identical(ground, sv.system_matrix(lifted, layout, ground=True))
    # Another layout of the same nodes: other trailing-edge coefficients, a sharp edge.
    builds = empty_cache["builds"]
    other = dataclasses.replace(layout, te_kv=[0.5 * layout.te_kv[0]])
    _assert_identical(sv._cached_system_matrix(nodes, other), sv.system_matrix(nodes, other))
    sharp = sv.panel_layout([nodes])
    sharp.sharp = [True]
    sharp.te_panel, sharp.te_kv, sharp.te_ks = [-1], [0.0], [0.0]
    sharp.idx1, sharp.idx2, sharp.panel_body = sharp.idx1[:-1], sharp.idx2[:-1], sharp.panel_body[:-1]
    _assert_identical(sv._cached_system_matrix(nodes, sharp), sv.system_matrix(nodes, sharp))
    assert empty_cache["builds"] == builds + 2
    # The same values in a replaced layout hit.
    hits = empty_cache["hits"]
    _assert_identical(sv._cached_system_matrix(nodes, dataclasses.replace(layout)), edited)
    assert empty_cache["hits"] == hits + 1


def test_cache_key_follows_the_sharp_edge_setting(empty_cache, monkeypatch):
    """A changed SHARP_TE_GAP gives another layout of the same section and another matrix."""
    nodes, _ = _case()
    blunt = sv.panel_layout([nodes])
    monkeypatch.setattr(sv, "SHARP_TE_GAP", 1.0)
    sharp = sv.panel_layout([nodes])
    assert blunt.sharp == [False] and sharp.sharp == [True]
    a = sv._cached_system_matrix(nodes, blunt)
    b = sv._cached_system_matrix(nodes, sharp)
    assert empty_cache == {"hits": 0, "builds": 2}
    _assert_identical(a, sv.system_matrix(nodes, blunt))
    _assert_identical(b, sv.system_matrix(nodes, sharp))


@pytest.mark.parametrize("field", ["idx1", "idx2", "panel_body"])
def test_cache_key_follows_each_index_array_of_the_layout(empty_cache, field):
    """A layout that differs from another one only in an index array has its own cache entry.

    The index arrays idx1 and idx2 give the end nodes of each panel, so another array gives another
    matrix: the result follows the layout. The matrix does not read panel_body, but the key holds
    every field of the layout, so a layout that differs only in panel_body also misses.
    """
    nodes, layout = _case(n_points=81)
    # Panel 40 runs from node 40 to node 41. Start it at node 39, end it at node 42, or give it another body.
    changed = np.array(getattr(layout, field), copy=True)
    changed[40] = {"idx1": 39, "idx2": 42, "panel_body": 1}[field]
    other = dataclasses.replace(layout, **{field: changed})
    assert not np.array_equal(getattr(other, field), getattr(layout, field))
    for name in ("node_ranges", "sharp", "idx1", "idx2", "panel_body", "te_panel", "te_kv", "te_ks"):
        if name != field:
            assert np.array_equal(getattr(other, name), getattr(layout, name)), name
    first = sv._cached_system_matrix(nodes, layout)
    second = sv._cached_system_matrix(nodes, other)
    assert empty_cache == {"hits": 0, "builds": 2}
    _assert_identical(first, sv.system_matrix(nodes, layout))
    _assert_identical(second, sv.system_matrix(nodes, other))
    assert np.array_equal(first, second) == (field == "panel_body")
    # Each layout hits its own entry.
    _assert_identical(sv._cached_system_matrix(nodes, other), second)
    _assert_identical(sv._cached_system_matrix(nodes, layout), first)
    assert empty_cache == {"hits": 2, "builds": 2}


def test_batched_call_stores_each_member(empty_cache):
    """A batch stores the matrix of each member; a member alone then hits with its own matrix."""
    coords = AirfoilShape.naca("4412", n_points=161).coords
    layout = sv.panel_layout([coords])
    nodes = np.stack([sv.place_in_ground_effect([coords], a, 0.2, "pivot", (0.25, 0.0))[0] for a in (0.0, 4.0)])
    batched = sv._cached_system_matrix(nodes, layout, ground=True)
    assert empty_cache == {"hits": 0, "builds": 2}
    single = sv._cached_system_matrix(nodes[1], layout, ground=True)
    assert empty_cache == {"hits": 1, "builds": 2}
    _assert_identical(single, sv.system_matrix(nodes[1], layout, ground=True))
    _assert_identical(batched, sv.system_matrix(nodes, layout, ground=True))
    again = sv._cached_system_matrix(nodes, layout, ground=True)
    assert empty_cache == {"hits": 3, "builds": 2}
    _assert_identical(again, batched)
    # A batch with one new member is assembled again as a whole.
    more = np.concatenate([nodes, nodes[:1] + np.array([0.0, 0.1])])
    _assert_identical(sv._cached_system_matrix(more, layout, ground=True), sv.system_matrix(more, layout, ground=True))
    assert empty_cache == {"hits": 3, "builds": 5}


def test_cache_is_bounded(empty_cache, monkeypatch):
    """The cache keeps at most the set number of matrices and bytes and drops the least recently used first."""
    nodes, layout = _case(n_points=81)
    variants = [nodes + np.array([0.0, 0.01 * k]) for k in range(5)]
    monkeypatch.setattr(sv, "_MATRIX_CACHE_SIZE", 3)
    for v in variants[:3]:
        sv._cached_system_matrix(v, layout)
    sv._cached_system_matrix(variants[0], layout)
    sv._cached_system_matrix(variants[3], layout)
    assert len(sv._matrices) == 3
    kept = {k[2] for k in sv._matrices}
    assert kept == {variants[k].tobytes() for k in (0, 2, 3)}
    size = next(iter(sv._matrices.values())).nbytes
    monkeypatch.setattr(sv, "_MATRIX_CACHE_BYTES", int(2.5 * size))
    sv._cached_system_matrix(variants[4], layout)
    assert len(sv._matrices) == 2
    assert sum(a.nbytes for a in sv._matrices.values()) <= 2.5 * size


def test_replaced_assembly_or_torch_does_not_use_the_cache(empty_cache, monkeypatch):
    """A replaced assembly function, a disabled cache or torch nodes assemble the matrix each time."""
    nodes, layout = _case()
    direct = sv.system_matrix(nodes, layout)
    calls = []
    real = sv.panel_to_node

    def counted(a1, a2, lay):
        calls.append(1)
        return real(a1, a2, lay)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sv, "panel_to_node", counted)
        for _ in range(2):
            _assert_identical(sv._cached_system_matrix(nodes, layout), direct)
        mp.setattr(sv, "system_matrix", lambda *args, **kwargs: "replaced")
        assert sv._cached_system_matrix(nodes, layout) == "replaced"
    assert len(calls) == 2 and len(sv._matrices) == 0 and empty_cache == {"hits": 0, "builds": 0}
    monkeypatch.setattr(sv, "_MATRIX_CACHE", False)
    _assert_identical(sv._cached_system_matrix(nodes, layout), direct)
    assert len(sv._matrices) == 0
    monkeypatch.setattr(sv, "_MATRIX_CACHE", True)
    t = sv._cached_system_matrix(torch.as_tensor(nodes), layout)
    assert isinstance(t, torch.Tensor) and len(sv._matrices) == 0
    # The reference assembly of these tests replaces assembly functions: it never stores a matrix.
    with reference_assembly():
        solve_inviscid(AirfoilShape.naca("2412", n_points=161), ANGLES, height=0.4)
    assert len(sv._matrices) == 0


def test_solvers_share_the_cached_matrices(empty_cache):
    """The zero-lift probe and the coupling setup share matrices; results equal those without the cache."""
    shape = AirfoilShape.naca("4412", n_points=161)

    def run():
        cp._free_air.clear()
        return [_viscous_values(solve_viscous(shape, 4.0, 1e6, height=0.2)),
                _viscous_values(solve_viscous(shape, [2.0, 4.0], 1e6))]

    cached = run()
    assert empty_cache["hits"] >= 2
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sv, "_MATRIX_CACHE", False)
        counts = dict(empty_cache)
        uncached = run()
        assert empty_cache == counts
    _assert_identical(cached, uncached)


def test_cache_is_safe_with_threads(empty_cache):
    """Calls from several threads give the matrix of a new assembly."""
    nodes, layout = _case(n_points=81)
    variants = [nodes + np.array([0.0, 0.01 * k]) for k in range(3)]
    direct = [sv.system_matrix(v, layout) for v in variants]
    errors = []

    def work(seed):
        rng = np.random.default_rng(seed)
        for _ in range(12):
            k = int(rng.integers(3))
            if not np.array_equal(sv._cached_system_matrix(variants[k], layout), direct[k]):
                errors.append(k)

    threads = [threading.Thread(target=work, args=(s,)) for s in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors
    assert empty_cache["hits"] + empty_cache["builds"] == 48


def test_free_air_cache_refuses_an_invalid_lu_factor(monkeypatch):
    """A cached factor with an invalid pivot is not used: the entry is removed and the error names the matrix."""
    monkeypatch.setattr(cp, "_free_air", OrderedDict())
    coords = AirfoilShape.naca("0012", n_points=81).coords
    layout = sv.panel_layout([coords])
    lu, psi = cp._free_air_matrices(coords, layout)
    key = next(iter(cp._free_air))
    bad_pivots = lu[1].copy()
    bad_pivots[3] = -1
    cp._free_air[key] = ((lu[0], bad_pivots), psi)
    with pytest.raises(np.linalg.LinAlgError, match=r"invalid \(pivot index"):
        cp._free_air_matrices(coords, layout)
    assert key not in cp._free_air
    again, _ = cp._free_air_matrices(coords, layout)
    _assert_identical(again[0], lu[0])
    _assert_identical(again[1], lu[1])


def test_free_air_cache_separates_layouts_with_the_same_nodes(monkeypatch):
    """Two panel layouts with the same node bytes do not share a free-air cache entry."""
    monkeypatch.setattr(cp, "_free_air", OrderedDict())
    coords = AirfoilShape.naca("0012", n_points=21).coords.copy()
    coords[0] = coords[0] + np.array([0.0, 0.002])  # trailing-edge gap above SHARP_TE_GAP
    blunt = sv.panel_layout([coords])
    assert blunt.sharp == [False]
    sharp = dataclasses.replace(
        blunt, sharp=[True], idx1=blunt.idx1[:-1], idx2=blunt.idx2[:-1],
        panel_body=blunt.panel_body[:-1], te_panel=[-1], te_kv=[0.0], te_ks=[0.0])
    lu_blunt, psi_blunt = cp._free_air_matrices(coords, blunt)
    lu_sharp, psi_sharp = cp._free_air_matrices(coords, sharp)
    assert len(cp._free_air) == 2
    expected_blunt = scipy.linalg.lu_factor(sv.system_matrix(coords, blunt, ground=False))
    expected_sharp = scipy.linalg.lu_factor(sv.system_matrix(coords, sharp, ground=False))
    _assert_identical(lu_blunt[0], expected_blunt[0])
    _assert_identical(lu_blunt[1], expected_blunt[1])
    _assert_identical(lu_sharp[0], expected_sharp[0])
    _assert_identical(lu_sharp[1], expected_sharp[1])
    _assert_identical(psi_blunt, sv.body_source_stream_matrix(coords, blunt, ground=False))
    _assert_identical(psi_sharp, sv.body_source_stream_matrix(coords, sharp, ground=False))
    assert not np.array_equal(lu_blunt[0], lu_sharp[0])
    # A hit for the first layout still returns the first layout's values.
    lu_again, psi_again = cp._free_air_matrices(coords, blunt)
    _assert_identical(lu_again[0], expected_blunt[0])
    _assert_identical(lu_again[1], expected_blunt[1])
    _assert_identical(psi_again, psi_blunt)


def test_lu_pivot_check_accepts_a_valid_factor_and_refuses_a_zero_diagonal():
    """The pivot check passes a LAPACK factor and names the row of a zero diagonal of U."""
    A = np.array([[4.0, 3.0, 2.0], [3.0, 4.0, 3.0], [2.0, 3.0, 4.0]])
    lu = scipy.linalg.lu_factor(A)
    sv.check_lu_pivots(lu[0], lu[1], "the test matrix")
    bad = lu[0].copy()
    bad[1, 1] = 0.0
    with pytest.raises(np.linalg.LinAlgError, match=r"zero or non-finite diagonal: .*U\[1, 1\] = 0.0"):
        sv.check_lu_pivots(bad, lu[1], "the test matrix")


def _corrupt_zero_based_pivots(real):
    """Return a lu_factor wrapper that returns 0-based pivots with the first entry equal to n."""

    def corrupt(a, *args, **kwargs):
        lu, piv = real(a, *args, **kwargs)
        n = lu.shape[-1]
        bad = np.ones_like(piv)
        bad[0] = n
        return lu, bad

    return corrupt


def test_scipy_lu_paths_declare_the_zero_based_pivot_base(monkeypatch):
    """A corrupt 0-based pivot array with an entry equal to n is refused on each scipy LU path."""
    coords = AirfoilShape.naca("0012", n_points=81).coords
    layout = sv.panel_layout([coords])
    monkeypatch.setattr(scipy.linalg, "lu_factor", _corrupt_zero_based_pivots(scipy.linalg.lu_factor))
    monkeypatch.setattr(cp, "_free_air", OrderedDict())
    with pytest.raises(np.linalg.LinAlgError, match="pivot index"):
        cp._free_air_matrices(coords, layout)
    with pytest.raises(np.linalg.LinAlgError, match="pivot index"):
        solve_inviscid(coords, [0.0], backend="numpy")
    with pytest.raises(np.linalg.LinAlgError, match="pivot index"):
        cp.build_coupling_system(coords, 2.0, height=1.0)


def test_free_air_cache_hit_declares_the_zero_based_pivot_base(monkeypatch):
    """A corrupt 0-based pivot array with an entry equal to n is refused on a cache hit and the entry is removed."""
    coords = AirfoilShape.naca("0012", n_points=81).coords
    layout = sv.panel_layout([coords])
    monkeypatch.setattr(cp, "_free_air", OrderedDict())
    lu, psi = cp._free_air_matrices(coords, layout)
    key = next(iter(cp._free_air))
    bad = np.ones_like(lu[1])
    bad[0] = lu[0].shape[-1]
    cp._free_air[key] = ((lu[0], bad), psi)
    with pytest.raises(np.linalg.LinAlgError, match="pivot index"):
        cp._free_air_matrices(coords, layout)
    assert key not in cp._free_air


def test_batched_lu_factor_error_names_the_matrix_and_row():
    """The error of a batched factor reports the row inside the failing matrix, not a flat index."""
    factor = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    factor[1, 2, 2] = 0.0
    pivots = np.broadcast_to(np.arange(1, 5), (2, 4))
    with pytest.raises(np.linalg.LinAlgError, match=r"U\[2, 2\] = 0\.0") as err:
        sv.check_lu_pivots(factor, pivots, "the test batch", base=1)
    msg = str(err.value)
    assert "matrix 1" in msg and "U[6, 6]" not in msg


def test_torch_checked_solve_keeps_the_bits_of_solve():
    """A valid torch solve keeps the bits of torch.linalg.solve (the check is read only)."""
    A = torch.tensor([[2.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
    rhs = torch.tensor([1.0, 2.0], dtype=torch.float64)
    assert torch.equal(sv._torch_checked_solve(A, rhs, "the test matrix"), torch.linalg.solve(A, rhs))


def test_torch_checked_solve_names_an_invalid_pivot(monkeypatch):
    """The oneMKL pivot error becomes a LinAlgError with the matrix name and the invalid pivot."""
    A = torch.eye(4, dtype=torch.float64)
    rhs = torch.ones(4, dtype=torch.float64)

    def fail(a, b):
        raise RuntimeError("Pivots given to lu_solve must all be greater or equal to 1")

    monkeypatch.setattr(torch.linalg, "solve", fail)
    monkeypatch.setattr(torch.linalg, "lu_factor",
                        lambda a: (torch.eye(4, dtype=torch.float64), torch.tensor([1, 2, 0, 4])))
    with pytest.raises(np.linalg.LinAlgError, match="free-air inviscid influence matrix") as err:
        sv._torch_checked_solve(A, rhs, "the free-air inviscid influence matrix (5 nodes)")
    assert "pivot index" in str(err.value) and "Pivots given to lu_solve" in str(err.value)


def test_torch_checked_solve_lets_a_cuda_out_of_memory_pass_unchanged(monkeypatch):
    """A CUDA out-of-memory error keeps its type: the memory fallback of the solvers must see it."""
    A = torch.eye(4, dtype=torch.float64)
    rhs = torch.ones(4, dtype=torch.float64)

    def fail(a, b):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1 GiB")

    def no_diagnostic(a):
        raise AssertionError("the diagnostic factorization must not run for a device error")

    monkeypatch.setattr(torch.linalg, "solve", fail)
    monkeypatch.setattr(torch.linalg, "lu_factor", no_diagnostic)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="CUDA out of memory") as err:
        sv._torch_checked_solve(A, rhs, "the free-air inviscid influence matrix (5 nodes)")
    assert type(err.value) is torch.cuda.OutOfMemoryError


def test_torch_checked_solve_reports_a_singular_matrix_with_the_pivot_detail():
    """A singular matrix gives a LinAlgError that names the matrix and the zero pivot of the diagnostic."""
    A = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=torch.float64)
    rhs = torch.tensor([1.0, 2.0], dtype=torch.float64)
    with pytest.raises(np.linalg.LinAlgError, match="the test matrix") as err:
        sv._torch_checked_solve(A, rhs, "the test matrix")
    msg = str(err.value)
    assert "singular" in msg
    assert "torch.linalg.lu_factor: U[2,2] is zero" in msg


def test_inviscid_torch_path_keeps_the_lu_on_one_thread(monkeypatch):
    """The inviscid torch solve runs under the one-thread LU context (the same rule as the batch)."""
    seen = []
    real = torch.linalg.solve

    def spy(a, b):
        seen.append(torch.get_num_threads())
        return real(a, b)

    monkeypatch.setattr(torch.linalg, "solve", spy)
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(max(2, old))
        solve_inviscid(AirfoilShape.naca("0012", n_points=81), [0.0, 4.0], backend="torch", device="cpu")
    finally:
        torch.set_num_threads(old)
    assert seen and set(seen) == {1}


# ---------------------------------------------------------------------------
# Lift-only probe and deflected shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("height", [None, 0.3])
def test_lift_only_probe_equals_the_full_solve(height):
    """The lift-only inviscid solve and the zero-lift angle equal the values of the full solve bit for bit."""
    from ventorum.panel2d import viscous as vs

    shape = AirfoilShape.naca("4412", n_points=161).coords
    opts = {} if height is None else {"height": height}
    full = solve_inviscid(shape, list(vs.ZERO_LIFT_PROBE_ANGLES), **opts)
    cl_circulation, cl_pressure = sv._solve_inviscid(shape, list(vs.ZERO_LIFT_PROBE_ANGLES), _lift_only=True,
                                                     **opts)
    _assert_identical(cl_circulation, full.Cl_circulation)
    _assert_identical(cl_pressure, full.Cl_pressure)
    cl = full.Cl_circulation if height is None else full.Cl_pressure
    a_hi = vs.ZERO_LIFT_PROBE_ANGLES[1]
    expected = float(-a_hi * cl[0] / (cl[1] - cl[0]))
    assert vs.zero_lift_angle(shape, dict(height=height, chord_ref=None)) == expected
    if height is None:
        # The torch path in free air (one matrix, not batched). The batched torch CPU solve of the
        # ground path can give wrong values after a change of the torch thread count in the same
        # process (torch 2.6.0), so this test does not use it.
        t_circ, t_pres = sv._solve_inviscid(shape, [0.0, 4.0], _lift_only=True, backend="torch")
        t_full = solve_inviscid(shape, [0.0, 4.0], backend="torch")
        _assert_identical((t_circ, t_pres), (t_full.Cl_circulation, t_full.Cl_pressure))


def test_flapped_continuation_deflects_each_deflection_once(monkeypatch):
    """solve_viscous_flapped makes the deflected shape of each deflection value once per call."""
    calls = []
    real = AirfoilShape.with_flap

    def counted(self, *args, **kwargs):
        calls.append(kwargs.get("deflection", args[1] if len(args) > 1 else None))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(AirfoilShape, "with_flap", counted)
    res = solve_viscous_flapped(AirfoilShape.naca("2412", n_points=121), [2.0, 4.0], 1e6, x_hinge=0.75,
                                deflection_deg=5.0, step_deg=2.5)
    assert len(calls) == len(set(calls))
    used = {0.0, 5.0} | {d for details in res.details for d, _, _ in details["step_history"]}
    assert set(calls) == used


def _flap_shape_fields(shape):
    """Return the fields of a deflected shape that must be equal bit for bit."""
    ref = shape.reference
    return (shape.name, shape.coords.shape, shape.coords.tobytes(), None if ref is None else repr(ref))


def test_flapped_continuation_solves_the_shape_of_each_deflection(monkeypatch):
    """Each deflected shape that the continuation solves equals a new with_flap result bit for bit.

    The steps of 0.7 deg give deflections that differ by less than 1 deg (0.7 and 1.4 deg). A cache of
    the shapes that merges such values (for example by a rounded key) would give the shape of 0.7 deg
    at 1.4 deg. The test records every shape that the solver passes to the coupling setup and compares
    it with the shape of a new with_flap call of the same exact deflection.
    """
    from ventorum.panel2d import viscous as vs

    base = AirfoilShape.naca("2412", n_points=121)
    flap = dict(x_hinge=0.75, y_hinge=0.5, hinge_treatment="repanel", n_arc=None, n_panels=None)
    solved = []
    real_prepare = vs.prepare_case

    def spy(body, *args, **kwargs):
        solved.append(body)
        return real_prepare(body, *args, **kwargs)

    monkeypatch.setattr(vs, "prepare_case", spy)
    res = solve_viscous_flapped(base, [2.0, 4.0], 1e6, x_hinge=0.75, y_hinge=0.5, deflection_deg=2.1,
                                step_deg=0.7, hinge_treatment="repanel")
    deflections = {0.0, 2.1} | {d for details in res.details for d, _, _ in details["step_history"]}
    assert len(deflections) >= 4
    assert any(abs(a - b) < 1.0 for a in deflections for b in deflections if a < b)
    fresh = {d: _flap_shape_fields(base.with_flap(deflection=d, **flap)) for d in sorted(deflections)}
    assert len(set(f[2] for f in fresh.values())) == len(fresh)
    used = {}
    for body in solved:
        fields = _flap_shape_fields(body)
        matches = [d for d, f in fresh.items() if f == fields]
        assert len(matches) == 1, "the solver used a shape that is not the shape of a deflection of the path"
        used[matches[0]] = used.get(matches[0], 0) + 1
    assert set(used) == deflections, sorted(deflections - set(used))


# ---------------------------------------------------------------------------
# Wake velocity of the coupling setup and the V1 coupling with live 2D polars
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("height", [None, 0.2])
def test_wake_velocities_keep_the_single_contraction(height):
    """q_inv and q_src of the coupling setup equal the single einsum contraction bit for bit.

    A contraction in another order (for example one that contracts the wake tangent with the velocity
    matrices first and then uses a matrix product) gives other last bits. These bits move the stopping
    decisions of the Newton solver: a live polar of the V1 coupling took 15 % more Newton iterations.
    The setup keeps the order of the sums of the einsum.
    """
    shape = AirfoilShape.naca("2412", n_points=161)
    sys_ = cp.build_coupling_system(shape, 4.0, height=height)
    wake = sys_.wake_nodes
    dw = wake[1:] - wake[:-1]
    tw = dw / np.hypot(dw[:, 0], dw[:, 1])[:, None]
    vg, vs = cp._velocity_matrices(0.5 * (wake[:-1] + wake[1:]), sys_.nodes, sys_.layout, wake, sys_.ground)
    q_inv = np.einsum("kc,kcn,n->k", tw, vg, sys_.gamma_inv) + tw @ sys_.e_drag
    q_src = np.einsum("kc,kcn,nm->km", tw, vg, sys_.gamma_src) + np.einsum("kc,kcm->km", tw, vs)
    _assert_identical(sys_.q_inv, q_inv, "q_inv")
    _assert_identical(sys_.q_src, q_src, "q_src")


#: Result of the small V1 case below with the code before the speed changes (the bits of the base tree).
#: The last bits of a dense solve depend on the BLAS kernels of the CPU, so the test of these values runs
#: only when the environment variable VENTORUM_BIT_PINS is 1 (on the machine that produced them).
V1_SMALL_PIN = {
    "CL": "0x1.514dd25576f31p-1",
    "Cm": "-0x1.8f9890a048d64p-3",
    "CD_total": "0x1.9329dfed0f1d2p-6",
    "residual_history": ["0x1.05a21a8449ac0p-6", "0x1.34f5df44ca000p-14", "0x1.67d1780000000p-30"],
    "newton_calls": 22,
}


def _v1_live_polar_small():
    """Solve the V1 coupling of a rectangular wing with live 2D polars; return the values and the Newton calls.

    The source angle grid is short (-4 to 12 deg in steps of 1 deg), so the case takes about 5 s. The wing
    has aspect ratio 8 and a NACA 2412 section of 121 points; the speed is 30 m/s at 6 deg.
    """
    import ventorum as vt
    from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource
    from ventorum.panel2d import vii
    from ventorum.viscous import alpha_correction as ac

    calls = {"newton": 0, "lm": 0}

    def spy(mp, name, key):
        real = getattr(vii, name)

        def wrapped(*args, **kwargs):
            calls[key] += 1
            return real(*args, **kwargs)

        mp.setattr(vii, name, wrapped)

    shape = AirfoilShape.naca("2412", n_points=121)
    wing = vt.LiftingSurface(name="RectangularWing", semi_span=4.0,
                             sections=[vt.WingSection(y_frac=0.0, chord=1.0, shape=shape),
                                       vt.WingSection(y_frac=1.0, chord=1.0, shape=shape)],
                             sweep_le=0.0, dihedral=0.0)
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(6.0))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=2)
    with pytest.MonkeyPatch.context() as mp:
        spy(mp, "_newton_iterations", "newton")
        spy(mp, "_lm_step", "lm")
        mp.setattr(ac, "SOURCE_ALPHAS_DEG", np.arange(-4.0, 12.0 + 1e-9, 1.0))
        res = ac.solve_viscous(wing, condition, settings, Ventorum2DPolarSource(cache=False), model="vlm")
    values = {"totals": dataclasses.asdict(res.totals), "residual_history": [float(x) for x in res.residual_history],
              "spanwise": [dataclasses.asdict(s) for s in res.spanwise]}
    return values, dict(calls)


@pytest.mark.slow
def test_v1_live_polar_equals_the_former_assembly():
    """The V1 coupling with live 2D polars gives the result of the former assembly bit for bit, with equal Newton work."""
    with reference_assembly(), pytest.MonkeyPatch.context() as mp:
        mp.setattr(sv, "_MATRIX_CACHE", False)
        ref, ref_calls = _v1_live_polar_small()
    with own_free_air_cache():
        new, new_calls = _v1_live_polar_small()
    assert new_calls == ref_calls
    assert new_calls["newton"] > 0
    _assert_identical(new, ref)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("VENTORUM_BIT_PINS") != "1",
                    reason="The last bits of a dense solve depend on the CPU; set VENTORUM_BIT_PINS=1 on the machine "
                           "that produced the pinned values.")
def test_v1_live_polar_keeps_the_bits_of_the_base_tree():
    """The V1 coupling with live 2D polars gives the bits and the Newton work of the tree before the speed changes."""
    with own_free_air_cache():
        values, calls = _v1_live_polar_small()
    totals = values["totals"]
    for name in ("CL", "Cm", "CD_total"):
        assert float(totals[name]).hex() == float.fromhex(V1_SMALL_PIN[name]).hex(), name
    assert [float(x).hex() for x in values["residual_history"]] ==         [float.fromhex(h).hex() for h in V1_SMALL_PIN["residual_history"]]
    assert calls["newton"] == V1_SMALL_PIN["newton_calls"]
