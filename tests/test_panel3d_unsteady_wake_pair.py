"""Parity tests of the wake-panel pair evaluation in the 3D panel march.

The wake matrix of the base commit is frozen in this file as a private
reference function (``_wake_matrix_frozen``). It evaluates the real panels,
the symmetry mirror, the ground image and the mirror of the image with
separate pair-kernel calls and adds the matrices left to right.

The tests require:

* the same bits for the wake matrix of the new path in free air, with
  symmetry, in ground effect and with both at once,
* the same bits for every step load and for the wake strengths and corners
  of a short march in the same four cases,
* the stacked pair kernel to give the same bits as the chain of two-set
  calls it replaces.

A half mesh in ground effect has four panel sets. Summing the last pair
first changes the rounding (measured 1.9e-16 relative on a small case), so
the stacked kernel keeps the left-to-right order of the additions.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_panel3d_unsteady import _coeffs, _march, _wing

import ventorum as vt
from ventorum.aero.system import GroundPlane
from ventorum.panel3d import kernels as K
from ventorum.panel3d import kernels_numba as nb
from ventorum.panel3d.images import ground_plane_parameters, mirror_panels_y, reflect_panels_plane
from ventorum.panel3d.unsteady import _PanelStepper

#: Two-set calls are fused in one kernel call only for more than one set.
_NC = 4
_STEPS = 3


def _wake_matrix_frozen(self, panels):
    """Return the wake matrix of the base commit with separate pair calls.

    This is a copy of ``_PanelStepper._wake_matrix`` before the stacked pair
    kernel. The tests substitute it for the new method.
    """
    solver = self.solver
    d = solver._doublet(solver.centroids, panels)
    if solver.mesh.half:
        d += solver._doublet(solver.centroids, mirror_panels_y(panels))
    if self._plane is not None:
        image = reflect_panels_plane(panels, *self._plane)
        d += solver._doublet(solver.centroids, image)
        if solver.mesh.half:
            d += solver._doublet(solver.centroids, mirror_panels_y(image))
    return d


def _ground(ac, cond):
    """Return the ground plane of a condition."""
    return GroundPlane(*ground_plane_parameters(cond, ac.ref_point))


def _case(kind):
    """Build and move a short march of one case.

    Parameters
    ----------
    kind : str
        ``"free"`` (full mesh), ``"symmetry"`` (half mesh), ``"ground"``
        (full mesh over the plane) or ``"ground_symmetry"`` (both).

    Returns
    -------
    tuple
        (march, loads list). The march has shed wake rows and a current
        ground plane.
    """
    ac = _wing(section="0012", n_span=3)
    cond = vt.FlightCondition(V_inf=10.0, alpha=0.05)
    kw = {}
    if kind in ("symmetry", "ground_symmetry"):
        kw["longitudinal"] = True
    if kind in ("ground", "ground_symmetry"):
        cond = vt.FlightCondition(V_inf=10.0, alpha=0.05, h=0.5)
        kw["ground"] = _ground(ac, cond)
    march = _march(ac, cond, _NC, **kw)
    assert march.solver.mesh.half == (kind in ("symmetry", "ground_symmetry"))
    loads = []
    for step in range(_STEPS):
        loads.append(march.advance(z=0.002 * step, pitch=0.01 * step))
    assert (march._plane is not None) == (kind in ("ground", "ground_symmetry"))
    return march, loads


def _record(loads):
    """Return the compared fields of one step load."""
    return {
        "coeffs": _coeffs(loads),
        "strip_cl": loads.strip_cl.copy(),
        "mu_w": loads.mu_w.copy(),
        "cp": loads.cp.copy(),
    }


def _same_bits(got, expected, name):
    """Assert equal shape and equal bits of two arrays."""
    assert got.shape == expected.shape, f"{name}: shape {got.shape} != {expected.shape}"
    assert np.array_equal(got, expected), f"{name}: not bit-identical"


_KINDS = ["free", "symmetry", "ground", "ground_symmetry"]


@pytest.mark.parametrize("kind", _KINDS)
def test_wake_matrix_matches_base(kind, monkeypatch):
    """The stacked wake matrix gives the bits of the separate pair calls."""
    march, _ = _case(kind)
    panels = np.concatenate(march._rows) if march._rows else march._sheet
    with monkeypatch.context() as patch:
        patch.setattr(_PanelStepper, "_wake_matrix", _wake_matrix_frozen)
        expected = march._wake_matrix(panels)
    got = march._wake_matrix(panels)
    _same_bits(got, expected, f"wake matrix {kind}")


@pytest.mark.parametrize("kind", ["symmetry", "ground", "ground_symmetry"])
def test_wake_matrix_follows_the_far_ratio_of_the_solver(kind, monkeypatch):
    """A non-default far-field ratio of the solver reaches the stacked wake matrix."""
    march, _ = _case(kind)
    panels = np.concatenate(march._rows) if march._rows else march._sheet
    default = march._wake_matrix(panels)
    # The default far ratio of the 3D panel solver changed from 5 to 6 (the
    # accuracy rule of the far-field card). On this small mesh ratio 6 has no
    # far pair, so use the small ratio 1.0 as the non-default value: it must
    # give a different matrix from the default.
    march.solver.far_ratio = 1.0
    with monkeypatch.context() as patch:
        patch.setattr(_PanelStepper, "_wake_matrix", _wake_matrix_frozen)
        expected = march._wake_matrix(panels)
    got = march._wake_matrix(panels)
    _same_bits(got, expected, f"wake matrix {kind} far=1")
    assert not np.array_equal(got, default)


@pytest.mark.parametrize("kind", _KINDS)
def test_march_loads_and_wake_match_base(kind, monkeypatch):
    """Every step load and the final wake give the bits of the base march."""
    with monkeypatch.context() as patch:
        patch.setattr(_PanelStepper, "_wake_matrix", _wake_matrix_frozen)
        base_march, base_loads = _case(kind)
    new_march, new_loads = _case(kind)
    assert len(base_loads) == len(new_loads)
    for step, (base, new) in enumerate(zip(base_loads, new_loads)):
        base_fields, new_fields = _record(base), _record(new)
        for name in base_fields:
            _same_bits(new_fields[name], base_fields[name], f"{kind} step {step} {name}")
    _same_bits(new_march.wake_strengths(), base_march.wake_strengths(), f"{kind} wake strengths")
    _same_bits(new_march.wake_corners(), base_march.wake_corners(), f"{kind} wake corners")


def _wake_sets(march):
    """Return the panel sets of the current wake matrix, in addition order."""
    panels = np.concatenate(march._rows) if march._rows else march._sheet
    sets = [panels]
    if march.solver.mesh.half:
        sets.append(mirror_panels_y(panels))
    if march._plane is not None:
        image = reflect_panels_plane(panels, *march._plane)
        sets.append(image)
        if march.solver.mesh.half:
            sets.append(mirror_panels_y(image))
    return sets


@pytest.mark.parametrize("far_ratio", [5.0, np.inf])
@pytest.mark.parametrize("kind", _KINDS)
def test_stacked_pair_kernel_matches_separate_calls(kind, far_ratio):
    """The stacked kernel gives the bits of the left-to-right chain of calls."""
    march, _ = _case(kind)
    sets = _wake_sets(march)
    points = march.solver.centroids
    expected = nb.doublet_pair_matrix_numba(points, sets[0], None, far_ratio=far_ratio)
    for panels in sets[1:]:
        expected = expected + nb.doublet_pair_matrix_numba(points, panels, None, far_ratio=far_ratio)
    got = nb.doublet_pair_sets_numba(points, sets, far_ratio=far_ratio)
    _same_bits(got, expected, f"stacked kernel {kind} far={far_ratio}")


@pytest.mark.parametrize("far_ratio", [5.0, np.inf])
@pytest.mark.parametrize("kind", _KINDS)
def test_stacked_pair_kernel_matches_numpy_reference(kind, far_ratio):
    """The stacked Numba kernel agrees with the numpy reference to round-off."""
    march, _ = _case(kind)
    sets = _wake_sets(march)
    points = march.solver.centroids
    got = nb.doublet_pair_sets_numba(points, sets, far_ratio=far_ratio)
    ref = K.doublet_pair_matrix(points, sets[0], None, far_ratio=far_ratio)
    for panels in sets[1:]:
        ref = ref + K.doublet_pair_matrix(points, panels, None, far_ratio=far_ratio)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    rel = float(np.max(np.abs(got - ref))) / max(float(np.max(np.abs(ref))), 1e-300)
    print(f"stacked pair kernel against numpy {kind} far={far_ratio}: {rel:.3e}")
    assert rel <= 1e-13


@pytest.mark.parametrize("kind", _KINDS)
def test_stacked_kernel_does_not_depend_on_block_size(kind, monkeypatch):
    """The target block size changes no bit of the stacked kernel result."""
    march, _ = _case(kind)
    sets = _wake_sets(march)
    points = march.solver.centroids
    expected = nb.doublet_pair_sets_numba(points, sets)
    for tile in (1, 3, 32, len(points) + 5):
        with monkeypatch.context() as patch:
            patch.setattr(nb, "_pair_tile", lambda n_points, tile=tile: tile)
            got = nb.doublet_pair_sets_numba(points, sets)
        _same_bits(got, expected, f"stacked kernel tile={tile} {kind}")


@pytest.mark.parametrize("kind", ["symmetry", "ground_symmetry"])
def test_numpy_backend_keeps_separate_calls(kind, monkeypatch):
    """The NumPy backend still evaluates each set with its own pair call."""
    ac = _wing(section="0012", n_span=3)
    cond = vt.FlightCondition(V_inf=10.0, alpha=0.05)
    kw = {"longitudinal": True}
    if kind == "ground_symmetry":
        cond = vt.FlightCondition(V_inf=10.0, alpha=0.05, h=0.5)
        kw["ground"] = _ground(ac, cond)
    march = _march(ac, cond, _NC, backend="numpy", **kw)
    for step in range(2):
        march.advance(pitch=0.01 * step)
    panels = np.concatenate(march._rows) if march._rows else march._sheet
    calls = []
    original = type(march.solver)._doublet

    def counting(self, points, panels):
        calls.append(1)
        return original(self, points, panels)

    monkeypatch.setattr(type(march.solver), "_doublet", counting)
    march._wake_matrix(panels)
    expected = 4 if kind == "ground_symmetry" else 2
    assert len(calls) == expected, calls


@pytest.mark.parametrize("kind", ["symmetry", "ground", "ground_symmetry"])
def test_wake_matrix_uses_one_stacked_call(kind, monkeypatch):
    """The Numba path evaluates every wake set in one kernel call."""
    march, _ = _case(kind)
    panels = np.concatenate(march._rows) if march._rows else march._sheet
    calls = []
    original = nb.doublet_pair_sets_numba

    def counting(points, panels_sets, far_ratio=5.0):
        calls.append(len(panels_sets))
        return original(points, panels_sets, far_ratio=far_ratio)

    def refuse(*args, **kwargs):
        raise AssertionError("the Numba path must not call _doublet")

    monkeypatch.setattr(nb, "doublet_pair_sets_numba", counting)
    monkeypatch.setattr(type(march.solver), "_doublet", refuse)
    march._wake_matrix(panels)
    expected = 4 if kind == "ground_symmetry" else 2
    assert calls == [expected], calls
