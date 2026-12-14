# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Check fused ring sums against the original tensor contraction."""

from __future__ import annotations

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero import vortex
from ventorum.aero import vortex_ring as vr
from ventorum.aero import vortex_ring_numba as nb
from ventorum.aero.system import GroundPlane
from ventorum.geometry import lattice_cache
from ventorum.unsteady import timedomain as td


@pytest.fixture(params=["numpy", "numba"])
def backend(request):
    if request.param == "numba" and not nb.HAVE_NUMBA:
        pytest.skip("Numba is not installed.")
    old = vortex._kernel_backend
    vortex.set_kernel_backend(request.param)
    try:
        yield request.param
    finally:
        vortex.set_kernel_backend(old)


def _tensor_sum(points, corners, rc, gamma, **kwargs):
    """Use the tensor and contraction from the original time march."""
    return vr.ring_velocity(points, corners, rc, **kwargs).swapaxes(1, 2) @ gamma


def _relative_error(actual, reference):
    """Return the relative maximum norm, with no absolute tolerance floor."""
    error = float(np.max(np.abs(actual - reference), initial=0.0))
    scale = float(np.max(np.abs(reference), initial=0.0))
    return error / scale if scale else (0.0 if error == 0.0 else np.inf)


@pytest.mark.parametrize("mode", ["scalar", "strip", "pair", "zero"])
@pytest.mark.parametrize("ground", [False, True])
@pytest.mark.parametrize("bent", [False, True])
def test_kernel_parity(backend, mode, ground, bent, monkeypatch):
    rng = np.random.default_rng(831)
    points = rng.normal(size=(17, 3))
    corners = rng.normal(size=(15, 4, 3))
    gamma = rng.normal(size=15)
    # Repeat strip radii over three wake rows, as the march core cache does.
    rc = {"scalar": 0.02, "strip": np.tile(rng.uniform(0.01, 0.04, 5), 3),
          "pair": rng.uniform(0.01, 0.04, (17, 15)), "zero": 0.0}[mode]
    nodes = rng.normal(size=(15, 2, 2, 3)) if bent else None
    counts = rng.integers(0, 3, size=(15, 2)) if bent else None
    # Exercise several numpy row chunks and non-contiguous views.
    monkeypatch.setattr(vr, "_CHUNK_BUDGET", 36 * 15 * 3)
    points = points[::-1]
    corners = corners[::-1]
    gamma = gamma[::-1]
    vortex.set_kernel_backend("numpy")
    kw = dict(side_nodes=nodes, side_counts=counts)
    expected = _tensor_sum(points, corners, rc, gamma, backend="numpy", **kw)
    numpy_sum = vr._ring_velocity_sum(points, corners, rc, gamma, backend="numpy", **kw)
    got = vr._ring_velocity_sum(points, corners, rc, gamma, backend=backend, **kw)
    if ground:
        plane = GroundPlane(normal=np.array([0.0, 0.0, 1.0]), offset=-0.8)
        images = plane.reflect_points(corners)
        image_kw = dict(side_nodes=None if nodes is None else plane.reflect_points(nodes), side_counts=counts)
        expected -= _tensor_sum(points, images, rc, gamma, backend="numpy", **image_kw)
        numpy_sum -= vr._ring_velocity_sum(points, images, rc, gamma, backend="numpy", **image_kw)
        got -= vr._ring_velocity_sum(points, images, rc, gamma, backend=backend, **image_kw)
    assert got.shape == (17, 3)
    for name, value in (("numpy", numpy_sum), (backend, got)):
        error = _relative_error(value, expected)
        print(f"kernel {name} {mode} ground={ground} bent={bent}: relative max norm={error:.17g}")
        assert error <= 1e-13


@pytest.mark.parametrize("m,n", [(0, 5), (4, 0), (0, 0), (4, 1)])
def test_empty_and_zero_strengths(backend, m, n):
    got = vr._ring_velocity_sum(np.ones((m, 3)), np.zeros((n, 4, 3)), 0.01,
                               np.zeros(n), backend=backend)
    np.testing.assert_array_equal(got, np.zeros((m, 3)))


def test_prepared_core_and_no_tensor(backend, monkeypatch):
    rng = np.random.default_rng(29)
    points = rng.normal(size=(7, 3))
    corners = rng.normal(size=(12, 4, 3))
    gamma = rng.normal(size=12)
    rc = rng.uniform(0.01, 0.03, size=(7, 12))
    expected = _tensor_sum(points, corners, rc, gamma, backend=backend)
    core = vr._PreparedRingCore(rc, 7, 12, backend=backend)

    def forbidden(*args, **kwargs):
        pytest.fail("The fused Numba path must reuse packed cores and avoid tensor kernels.")

    if backend == "numba":
        monkeypatch.setattr(nb, "pack_rc2", forbidden)
        monkeypatch.setattr(nb, "ring_velocity_kernel", forbidden)
        monkeypatch.setattr(nb, "ring_poly_velocity_kernel", forbidden)
        monkeypatch.setattr(vr, "ring_velocity", forbidden)
    got = vr._ring_velocity_sum(points, corners, core, gamma, backend=backend)
    assert _relative_error(got, expected) <= 1e-13


@pytest.mark.parametrize("image_only", [False, True])
def test_bound_images_and_point_cores(backend, image_only, monkeypatch):
    rng = np.random.default_rng(96)
    points = rng.normal(size=(13, 3))
    corners = rng.normal(size=(7, 4, 3))
    nodes = rng.normal(size=(7, 2, 2, 3))
    counts = rng.integers(0, 3, size=(7, 2))
    gamma = rng.normal(size=7)
    rc = rng.uniform(0.01, 0.04, size=(13, 7))
    ground = GroundPlane(normal=np.array([0.1, 0.2, 1.0]), offset=-0.8)
    monkeypatch.setattr(td, "_LOAD_POINT_CHUNK", 5)
    kw = dict(ground=ground, backend=backend, image_only=image_only)
    actual = td._bound_velocity_at(points, corners, nodes, counts, gamma, rc, **kw)
    with monkeypatch.context() as patch:
        patch.setattr(td, "_ring_velocity_sum", _tensor_sum)
        expected = td._bound_velocity_at(points, corners, nodes, counts, gamma, rc, **kw)
    assert _relative_error(actual, expected) <= 1e-13


@pytest.mark.parametrize("field", ["points", "corners", "gamma", "side_counts"])
def test_invalid_shapes(backend, field):
    args = dict(P=np.zeros((3, 3)), corners=np.zeros((5, 4, 3)), rc=0.01,
                gamma=np.ones(5), backend=backend)
    if field == "points":
        args["P"] = np.zeros((3, 2))
    elif field == "corners":
        args["corners"] = np.zeros((5, 3, 3))
    elif field == "gamma":
        args["gamma"] = np.ones((5, 1))
    else:
        args["side_counts"] = np.zeros((5, 2), dtype=int)
    with pytest.raises(ValueError):
        vr._ring_velocity_sum(**args)


def _case(kind, ground, initial_wake="steady"):
    lattice_cache.clear()
    wing = vt.LiftingSurface(
        name="wing", semi_span=2.0, n_panels=4,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=0.8)],
        controls=[vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0,
                                    hinge_x_c=0.5, deflection=0.0)],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.2, 0.0, 0.0]))
    ac.compute_reference_values()
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=2, panel_backend="numpy")
    cond = vt.FlightCondition(V_inf=20.0, alpha=0.04, beta=0.03, h=0.8 if ground else None)
    if kind == "indicial":
        return vt.indicial_response(ac, cond, st, kind="gust", s_end=3.0)
    if kind == "dynamic":
        return vt.dynamic_derivatives(ac, cond, st, k=(0.0, 0.1))
    kw = dict(n_steps=5, dt=0.015, store="strengths", initial_wake=initial_wake,
              gust=vt.one_minus_cosine(amplitude=0.3, length=2.0, direction="vertical"),
              controls={"flap": np.linspace(0.0, 0.01, 6)})
    if initial_wake == "steady":
        kw["initial_wake_length"] = 0.9
    if kind == "time":
        return vt.time_response(ac, cond, st, motion={"pitch": np.linspace(0.0, 0.004, 6)}, **kw)
    return vt.free_flight(ac, cond, st, mass=400.0, inertia=np.diag([80.0, 120.0, 180.0]),
                          dofs=("z", "pitch"), initial_state={"pitch_dot": 0.002, "z_dot": -0.01}, **kw)


def _history_arrays(result):
    if isinstance(result, vt.DynamicDerivativesResult):
        for name in ("derivatives", "H_theta", "H_z", "H_pureq"):
            values = getattr(result, name)
            yield name, np.stack([values[key] for key in sorted(values)])
        yield "mean_state", np.array(list(result.mean_state.values()))
        yield "k0", np.array(list(result.k0.values()))
    else:
        yield "coefficients", np.stack([getattr(result, key) for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn")])
        yield "strip_cl", result.strip_cl
        for name in ("gamma_bound", "gamma_wake", "wake_corners", "z", "pitch", "z_dot", "pitch_dot"):
            value = getattr(result, name, None)
            if value is not None:
                yield name, np.asarray(value)


@pytest.mark.parametrize("kind,initial_wake", [("time", "steady"), ("time", "impulsive"),
                                              ("free", "steady"), ("free", "impulsive"),
                                              ("indicial", "impulsive"), ("dynamic", "impulsive")])
@pytest.mark.parametrize("ground", [False, True])
def test_histories_match_tensor_path(backend, kind, initial_wake, ground, monkeypatch):
    # Small chunks exercise both full and partial wake blocks and point blocks.
    monkeypatch.setattr(td, "_WAKE_ROW_CHUNK", 2)
    monkeypatch.setattr(td, "_LOAD_POINT_CHUNK", 11)
    actual = dict(_history_arrays(_case(kind, ground, initial_wake)))
    with monkeypatch.context() as patch:
        patch.setattr(td, "_ring_velocity_sum", _tensor_sum)
        expected = dict(_history_arrays(_case(kind, ground, initial_wake)))
    assert actual.keys() == expected.keys()
    for name in actual:
        error = _relative_error(actual[name], expected[name])
        print(f"history {backend} {kind} {initial_wake} ground={ground} {name}: relative max norm={error:.17g}")
        assert error <= 1e-12, (name, error)
        if name == "coefficients":
            # Each coefficient on the scale of all coefficients of the history: a
            # coefficient near zero (for example Cn of a nearly symmetric case) has
            # only round-off of that scale, not of its own size.
            scale = max(float(np.max(np.abs(np.asarray(expected[name])))), np.finfo(float).tiny)
            for label, got, ref in zip(("CL", "CD", "CY", "Cl", "Cm", "Cn"), actual[name], expected[name]):
                error = float(np.max(np.abs(np.asarray(got) - np.asarray(ref)))) / scale
                print(f"coefficient {backend} {kind} {initial_wake} ground={ground} {label}: error / scale={error:.17g}")
                assert error <= 1e-12, (label, error)
