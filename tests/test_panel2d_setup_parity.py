# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity tests of the setup speed paths of Ventorum-2D.

The inviscid matrix assembly of :mod:`ventorum.panel2d.solver` and the
panel influences of :mod:`ventorum.panel2d.influence` must give the
values of the former assembly bit for bit. The reference functions of
this file are that former assembly: they evaluate the near and the far
form of each influence on all points and keep the one that applies, and
they take the trailing-edge gap column from the full body source matrix.
The tests run the solvers with these functions in place (reference) and
without them, and compare every output exactly.
"""

from __future__ import annotations

import contextlib
import math
from collections import OrderedDict

import numpy as np
import pytest
import torch

from ventorum.airfoil.geometry import AirfoilShape
from ventorum.panel2d import coupling as cp
from ventorum.panel2d import influence as inf
from ventorum.panel2d import solver as sv
from ventorum.panel2d.solver import solve_inviscid
from ventorum.panel2d.viscous import solve_viscous, solve_viscous_flapped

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


@pytest.mark.parametrize("case", sorted(VISCOUS_CASES))
def test_viscous_solutions_equal_the_reference(case):
    """solve_viscous gives the former loads, distributions, transition and counters bit for bit."""
    with reference_assembly():
        ref = _viscous_values(VISCOUS_CASES[case]())
    _assert_identical(_viscous_values(VISCOUS_CASES[case]()), ref)
    _assert_identical(_viscous_values(VISCOUS_CASES[case]()), ref)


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
    new, new_details = run()
    _assert_identical(new, ref)
    assert new_details == ref_details
