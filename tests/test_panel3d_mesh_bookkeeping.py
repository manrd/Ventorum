"""Bit parity of mesh bookkeeping and strip membership."""

from dataclasses import fields

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.core.datatypes import ControlSurface, LiftingSurface, WingSection
from ventorum.panel3d import mesh as mesh_mod
from ventorum.solvers import panel3d as adapter


def _surface(kind):
    return LiftingSurface(
        name="Wing", semi_span=3.0, sweep_le=0.17, dihedral=0.09,
        is_symmetric=kind != "one_side", mirror_y=kind == "one_side",
        sections=[WingSection(y_frac=0.0, chord=1.2, twist=0.02),
                  WingSection(y_frac=1.0, chord=0.7, twist=-0.03)],
        controls=([ControlSurface(name="flap", eta_start=0.3, eta_end=0.7,
                                  hinge_x_c=0.75, deflection=0.1)]
                  if kind == "control" else []),
    )


@pytest.mark.parametrize("kind", ["plain", "one_side", "control"])
@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("trailing_edge", ["close", "base"])
@pytest.mark.parametrize("n_chord", [1, 2, 8])
@pytest.mark.parametrize("tip", ["flat", "none"])
def test_mesh_matches_scalar_bookkeeping(monkeypatch, kind, half, trailing_edge, n_chord, tip):
    surface = _surface(kind)
    coords = airfoil("2412").coords
    options = dict(n_chord=n_chord, n_span=5, half=half, tip=tip,
                   trailing_edge=trailing_edge)
    actual = mesh_mod.mesh_lifting_surface(surface, coords, **options)
    monkeypatch.setattr(mesh_mod, "_plain_mesh_bookkeeping", mesh_mod._plain_mesh_bookkeeping_reference)
    monkeypatch.setattr(mesh_mod, "_finish_mesh", mesh_mod._finish_mesh_reference)
    expected = mesh_mod.mesh_lifting_surface(surface, coords, **options)
    for field in fields(actual):
        left, right = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(left, np.ndarray):
            assert np.array_equal(left, right), field.name
        else:
            assert left == right, field.name


@pytest.mark.parametrize("kind", ["plain", "one_side", "control"])
@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("metadata", [False, True])
def test_strip_maps_match_scalar_bookkeeping(kind, half, metadata):
    surface = _surface(kind)
    mesh = mesh_mod.mesh_lifting_surface(surface, airfoil("2412").coords,
                                        n_chord=8, n_span=5, half=half)
    if not metadata:
        mesh.strip = None
    eta, _ = mesh_mod._surface_eta(surface, 5, "cosine")
    args = (mesh, surface, 5, eta, 17, half)
    assert adapter._surface_strip_maps(*args) == adapter._surface_strip_maps_reference(*args)


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("n_chord", [1, 2, 7])
def test_mixed_trailing_edges_keep_node_and_panel_order(symmetric, n_chord):
    """Sharp and blunt stations can share a spanwise strip."""
    rng = np.random.default_rng(71)
    upper = rng.normal(size=(5, n_chord + 1, 3))
    lower = rng.normal(size=upper.shape)
    sharp = np.array([True, False, False, True, True])
    args = (upper, lower, sharp, "flat", symmetric, None)
    actual = mesh_mod._plain_mesh_bookkeeping(*args)
    expected = mesh_mod._plain_mesh_bookkeeping_reference(*args)
    for name in actual:
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
    options = dict(ns=5, half=False, tip="flat", mirror_full=symmetric,
                   mirror_flip=not symmetric)
    actual_mesh = mesh_mod._finish_mesh(actual, **options)
    expected_mesh = mesh_mod._finish_mesh_reference(expected, **options)
    for field in fields(actual_mesh):
        np.testing.assert_array_equal(getattr(actual_mesh, field.name),
                                      getattr(expected_mesh, field.name), err_msg=field.name)


@pytest.mark.parametrize("antisymmetric", [False, True])
def test_control_gap_bookkeeping_matches_scalar(monkeypatch, antisymmetric):
    """Gap closures keep side triangles and root station order."""
    surface = _surface("control")
    surface.controls[0].eta_start = 0.0 if antisymmetric else 0.3
    surface.controls[0].symmetric = not antisymmetric
    options = dict(n_chord=8, n_span=5, half=False, control_edge="gap")
    coords = airfoil("2412").coords
    actual = mesh_mod.mesh_lifting_surface(surface, coords, **options)
    monkeypatch.setattr(mesh_mod, "_finish_mesh", mesh_mod._finish_mesh_reference)
    expected = mesh_mod.mesh_lifting_surface(surface, coords, **options)
    for field in fields(actual):
        np.testing.assert_array_equal(getattr(actual, field.name), getattr(expected, field.name),
                                      err_msg=field.name)
    eta, _ = mesh_mod._surface_eta(surface, 5, "cosine")
    args = (actual, surface, 5, eta, 23, False)
    assert adapter._surface_strip_maps(*args) == adapter._surface_strip_maps_reference(*args)


@pytest.mark.parametrize("name", ["_plain_mesh_bookkeeping", "_finish_mesh", "_flip_panels"])
def test_replaced_bookkeeping_helper_misses_geometry_cache(monkeypatch, name):
    """A replacement mesh helper must run even when a solver was cached."""
    import ventorum as vt
    from ventorum.panel3d import cache

    surface = _surface("plain")
    for section in surface.sections:
        section.shape = "2412"
    aircraft = vt.Aircraft(surfaces=[surface])
    settings = vt.SolverSettings(solver_type="panel3d", panel_backend="numpy",
                                 n_chord=4, n_panels=4, use_symmetry=False)
    condition = vt.FlightCondition(V_inf=30.0, alpha=0.04)
    calls = []
    original = getattr(mesh_mod, name)

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    cache.clear_cache()
    try:
        expected = vt.analyze(aircraft, condition, settings)
        monkeypatch.setattr(mesh_mod, name, counted)
        actual = vt.analyze(aircraft, condition, settings)
        assert calls
        assert not actual.details["dispatch"]["cached_solver"]
        np.testing.assert_array_equal(actual.details["cp"], expected.details["cp"])
    finally:
        cache.clear_cache()
