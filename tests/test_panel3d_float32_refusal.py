# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Check the float32 guard, the local band and the original long-panel defect."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from ventorum.panel3d import kernels
from ventorum.panel3d.kernels import (
    UNSAFE_FLOAT32_ENV,
    influence_matrices,
    unsafe_float32_kernels,
)
from ventorum.panel3d.kernels_numba import doublet_velocity_numba, influence_matrices_numba

#: One long wake-like panel: 50 m streamwise, 0.05 m wide [m].
_LONG_PANEL = np.array([[[1.0, 0.0, 0.0], [51.0, 0.0, 0.0], [51.0, 0.05, 0.0], [1.0, 0.05, 0.0]]])


def _point(z: float) -> np.ndarray:
    """Target just upstream of the panel leading edge, z [m] above its plane."""
    return np.array([[0.9, 0.025, z]])


@pytest.mark.parametrize("kernel", [influence_matrices, influence_matrices_numba])
def test_cpu_kernels_refuse_float32_inputs(kernel, monkeypatch):
    """Float32 points or panels raise a ValueError that gives the reason."""
    monkeypatch.delenv(UNSAFE_FLOAT32_ENV, raising=False)
    for pts, pans in ((_point(1e-4).astype(np.float32), _LONG_PANEL),
                      (_point(1e-4), _LONG_PANEL.astype(np.float32))):
        with pytest.raises(ValueError, match="refuse float32"):
            kernel(pts, pans)


@pytest.mark.parametrize("kernel", [influence_matrices, influence_matrices_numba])
def test_cpu_kernels_accept_float64_and_integer_inputs(kernel):
    """Float64 and integer inputs keep working (integer inputs count as float64)."""
    _, c = kernel(_point(1e-4), _LONG_PANEL)
    assert float(c[0, 0]) != 0.0
    b, _ = kernel(np.array([[0, 0, 5]]), np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]]))
    assert np.isfinite(b).all()


@pytest.mark.gpu
@pytest.mark.parametrize("kb", ["warp", "torch"])
def test_warp_kernels_refuse_float32_arithmetic(kb, monkeypatch):
    """The GPU kernels (Warp and PyTorch) refuse float32 arithmetic, also with float64 inputs."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("A GPU of PyTorch is not available.")
    if kb == "warp":
        pytest.importorskip("warp")
        from ventorum.panel3d.kernels_warp import influence_matrices_warp
    else:
        from ventorum.panel3d.kernels_torch import influence_matrices_torch as influence_matrices_warp

    monkeypatch.delenv(UNSAFE_FLOAT32_ENV, raising=False)
    with pytest.raises(ValueError, match="refuse float32 arithmetic"):
        influence_matrices_warp(_point(1e-4), _LONG_PANEL, dtype="float32")
    with pytest.raises(ValueError, match="refuse float32"):
        influence_matrices_warp(_point(1e-4).astype(np.float32), _LONG_PANEL.astype(np.float32))
    _, c = influence_matrices_warp(_point(1e-4), _LONG_PANEL, dtype="float64")
    assert float(c.cpu()[0, 0]) != 0.0


def test_developer_path_needs_the_environment_variable(monkeypatch):
    """The context manager alone does not open the path."""
    monkeypatch.delenv(UNSAFE_FLOAT32_ENV, raising=False)
    with pytest.raises(RuntimeError, match=UNSAFE_FLOAT32_ENV):
        with unsafe_float32_kernels("investigation"):
            pass
    monkeypatch.setenv(UNSAFE_FLOAT32_ENV, "yes")
    with pytest.raises(RuntimeError):
        with unsafe_float32_kernels("investigation"):
            pass


def test_developer_path_needs_a_reason_and_warns(monkeypatch):
    """An empty reason is refused; every entry warns; the path closes on exit."""
    monkeypatch.setenv(UNSAFE_FLOAT32_ENV, "1")
    with pytest.raises(ValueError, match="reason"):
        with unsafe_float32_kernels("  "):
            pass
    with pytest.warns(RuntimeWarning, match="Unsafe float32 panel kernels"):
        with unsafe_float32_kernels("band study"):
            influence_matrices(_point(1e-4).astype(np.float32), _LONG_PANEL.astype(np.float32))
    with pytest.raises(ValueError, match="refuse float32"):
        influence_matrices(_point(1e-4).astype(np.float32), _LONG_PANEL)


@pytest.mark.parametrize("kernel", [influence_matrices, influence_matrices_numba])
def test_developer_path_reproduces_the_float32_band_zeroing(kernel, monkeypatch):
    """Regression fixture of the defect under investigation (float32 on-plane band).

    Float64: the doublet potential of the 50 m panel at 0.1 mm above its plane
    is about -1.96e-5. Float32 inputs: the target falls in the float32 band and
    the potential is exactly zero. At 0.3 mm it agrees with float64. The
    local band is off here to keep the old result as a control.
    """
    _, c64 = kernel(_point(1e-4), _LONG_PANEL)
    _, c64_far = kernel(_point(3e-4), _LONG_PANEL)
    monkeypatch.setattr(kernels, "_local_band_factor", lambda eps: 0.0)
    monkeypatch.setenv(UNSAFE_FLOAT32_ENV, "1")
    with pytest.warns(RuntimeWarning):
        with unsafe_float32_kernels("regression fixture of the float32 band"):
            _, c32 = kernel(_point(1e-4).astype(np.float32), _LONG_PANEL.astype(np.float32))
            _, c32_far = kernel(_point(3e-4).astype(np.float32), _LONG_PANEL.astype(np.float32))
    assert abs(float(c64[0, 0]) + 1.959278e-5) < 1e-10
    assert float(c32[0, 0]) == 0.0
    assert abs(float(c32_far[0, 0]) - float(c64_far[0, 0])) <= 1e-5 * abs(float(c64_far[0, 0]))


@pytest.fixture(name="backend", params=[
    "numpy", "numba", pytest.param("torch", marks=pytest.mark.gpu), pytest.param("warp", marks=pytest.mark.gpu),
])
def _backend_fixture(request):
    """Return the panel kernels with the requested backend and precision.

    The fixture name is ``backend``. Keep the fixture function under a
    private name so the static marker scan does not mistake its returned
    callable for a module helper called by the tests. The torch and warp
    parameters carry the gpu marker themselves.
    """
    name = request.param
    suffix = "" if name == "numpy" else "_" + name
    device = name in ("torch", "warp")
    if device:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA is unavailable.")
        if name == "warp":
            pytest.importorskip("warp")
    module = importlib.import_module("ventorum.panel3d.kernels" + suffix)

    def run(function, points, panels, *args, precision="float32"):
        fn = getattr(module, function + suffix)
        kwargs = {"dtype": precision} if device else {}
        values = fn(points, panels, *args, **kwargs)
        if not isinstance(values, tuple):
            values = (values,)
        return tuple(v.cpu().numpy() if device else v for v in values)

    return run


def _check(actual, expected):
    """Check each influence array against the float64 scale with an absolute floor."""
    assert actual.dtype == np.float32
    error = np.max(np.abs(actual - expected))
    assert error <= max(1e-14, 1e-5 * np.max(np.abs(expected)))


@pytest.mark.slow
def test_float32_wake_band(unsafe_float32_kernels, backend):
    """Keep the two signs at 0.1 mm and the self and edge limits on a 50 m wake."""
    points = np.array([[0.9, 0.025, 1e-4], [0.9, 0.025, -1e-4],
                       [26.0, 0.025, 0.0], [1.0, 0.025, 0.0], [1.0, 0.0, 0.0]])
    b, c = influence_matrices(points, _LONG_PANEL)
    x = points.astype(np.float32)
    p = _LONG_PANEL.astype(np.float32)
    got_b, got_c = backend("influence_matrices", x, p)
    _check(got_b, b)
    _check(got_c[:2], c[:2])
    _check(got_c[2:], c[2:])
    assert got_c[0, 0] < 0 < got_c[1, 0]
    # A single panel set exercises the wake path. Its ground image has
    # reversed corner order and lies 1 m below the wake.
    image = p[:, ::-1].copy()
    image[:, :, 2] = -1.0
    sigma = np.ones((1, 1), dtype=np.float32)
    wake, = backend("doublet_pair_matrix", x[:2], p, None)
    _check(wake, c[:2])
    pair, rhs = backend("pair_system", x, p, image, 1.0, sigma)
    image_b, image_c = influence_matrices(points, image.astype(float))
    _check(pair, c + image_c)
    _check(rhs, b + image_b)


def test_float32_nearest_edge(unsafe_float32_kernels, backend):
    """A small positive height can be significant near the edge of a unit panel [m]."""
    panels = np.array([[[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]])
    # The first projection is 1/64 m outside the edge. The second is
    # inside. Both heights are below 32 eps times area / diameter.
    points = np.array([[-1 / 64, 0.5, 2.0**-20], [1 / 64, 0.5, 2.0**-20]])
    b, c = influence_matrices(points, panels)
    got_b, got_c = backend("influence_matrices", points.astype(np.float32), panels.astype(np.float32))
    _check(got_b, b)
    assert got_c[0, 0] < 0
    _check(got_c, c)


def test_float32_local_width_and_self_limit(unsafe_float32_kernels, backend):
    """Separate the local width cap from the distance to the nearest edge [m]."""
    panel = _LONG_PANEL.astype(np.float32)
    # The upstream distance exceeds the width. The height lies above
    # the width cutoff but below 32 eps times the upstream distance.
    point = np.array([[0.75, 0.025, 2.0**-21]], dtype=np.float32)
    _, got = backend("influence_matrices", point, panel)
    _, expected = influence_matrices(point.astype(float), panel.astype(float))
    _check(got, expected)
    assert got[0, 0] < 0
    # A small positive rounding error at the centre stays in the band.
    centre = np.array([[26., 0.025, 2.0**-25]], dtype=np.float32)
    _, got = backend("influence_matrices", centre, panel)
    _check(got, np.array([[0.5]]))


def _rotated_wake():
    """Rotate the 50 m wake and both long-edge midpoints about +z by 0.65 rad."""
    c, s = np.cos(0.65), np.sin(0.65)
    rotation = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    points = np.array([[26., 0., 0.], [26., 0.05, 0.]])
    return points @ rotation, _LONG_PANEL @ rotation


@pytest.mark.parametrize("inputs", [np.float32, np.float64])
@pytest.mark.parametrize("position", ["original", "translated", "rotated"])
def test_float32_edge_limit(unsafe_float32_kernels, backend, position, inputs, request):
    """Both long edges give +1/4 after a translation in m or an in-plane rotation."""
    if position == "rotated":
        points, panel = _rotated_wake()
    else:
        y = 20.0 if position == "translated" else 0.0
        # At y = 20 m the binary width leaves the centroid halfway
        # between float32 values. Both edges are exactly representable.
        width = 26215 * 2.0**-19 if inputs == np.float32 else 0.05
        panel = _LONG_PANEL.copy()
        panel[0, :, 1] = [y, y, y + width, y + width]
        points = np.array([[26., y, 0.], [26., y + width, 0.]])
    x, p = points.astype(inputs), panel.astype(inputs)
    # The GPU runs in float32 also when the input coordinates are float64.
    _, got = backend("influence_matrices", x, p)
    wake, = backend("doublet_pair_matrix", x, p, None)
    for values in (got, wake):
        assert values.dtype == (np.float32 if request.node.get_closest_marker("gpu") else inputs)
        assert values.shape == (2, 1)
        assert np.all(np.abs(values - 0.25) <= 1e-5 * 0.25)


@pytest.mark.parametrize("offset", [[0., 20., 0.], [256., 0., 0.]])
def test_float32_short_edge_limit(unsafe_float32_kernels, backend, offset):
    """The two short edges keep the straight-edge limit after rotation and translation."""
    _, panel = _rotated_wake()
    panel += offset
    points = panel[0, [[1, 2], [3, 0]]].mean(axis=1)
    _, got = backend("influence_matrices", points.astype(np.float32), panel.astype(np.float32))
    _check(got, np.full((2, 1), 0.25))


@pytest.mark.slow
@pytest.mark.parametrize("inputs", [np.float32, np.float64])
def test_float32_translated_rectangle(unsafe_float32_kernels, backend, inputs, request):
    """Keep the limits on and near all four sides of a translated 50 m by 1/16 m panel."""
    panel = np.array([[-25., 0., 0.], [25., 0., 0.], [25., 1 / 16, 0.], [-25., 1 / 16, 0.]])
    edge = np.roll(panel, -1, axis=0) - panel
    middle = panel + edge / 2
    # Sample each open segment near both vertices and at three interior positions.
    step = np.sign(edge) * 2.0**-17
    along = np.vstack([panel + step, panel + edge / 4, middle, middle + edge / 4, panel + edge - step])
    # Resolve the two sides of each edge. Use smaller offsets across the long edges.
    inward = np.array([[0., 2.0**-18, 0.], [-2.0**-17, 0., 0.],
                       [0., -2.0**-18, 0.], [2.0**-17, 0., 0.]])
    points = np.vstack([along, panel, middle + inward, middle - inward])
    limits = np.repeat([0.25, 0.125, 0.5, 0.0], [len(along), 4, 4, 4])
    gpu = request.node.get_closest_marker("gpu")
    offsets = [(0., 0.), (26., 0.), (26., 20.), (-26., -20.)]
    if gpu and inputs == np.float64:
        # Rounding the world coordinates to float32 first would erase the offsets.
        offsets.append((256., 128.))
    for dx, dy in offsets:
        shift = np.array([dx, dy, 0.])
        x = (points + shift).astype(inputs)
        p = (panel + shift).astype(inputs)
        np.testing.assert_array_equal(x - shift, points)
        np.testing.assert_array_equal(p - shift, panel)
        _, influence = backend("influence_matrices", x, p[None])
        wake, = backend("doublet_pair_matrix", x, p[None], None)
        for values in (influence, wake):
            assert values.dtype == (np.float32 if gpu else inputs)
            np.testing.assert_allclose(values[:, 0], limits, rtol=1e-5, atol=1e-14,
                                       err_msg=f"Panel offset in m: {shift}")


@pytest.mark.slow
def test_float32_translated_short_sides(unsafe_float32_kernels, backend):
    """A shift in x must not remove a short side in y from the plane test."""
    panel = np.array([[-25., 0., 0.], [25., 0., 0.], [25., 1 / 16, 0.], [-25., 1 / 16, 0.]])
    middle = (panel + np.roll(panel, -1, axis=0)) / 2
    points = np.vstack([middle, panel, panel.mean(axis=0)])
    limits = np.repeat([0.25, 0.125, 0.5], [4, 4, 1])
    for dx in (0., 2.0**16):
        shift = [dx, 0., 0.]
        x = (points + shift).astype(np.float32)
        p = (panel[None] + shift).astype(np.float32)
        _, influence = backend("influence_matrices", x, p)
        wake, = backend("doublet_pair_matrix", x, p, None)
        for values in (influence, wake):
            _check(values[:, 0], limits)


@pytest.mark.slow
def test_float32_translated_midpoints(unsafe_float32_kernels, backend):
    """Round each midpoint separately after rotation in rad and translation in m."""
    for angle in (0.1, 0.35, 0.65):
        c, s = np.cos(angle), np.sin(angle)
        panel = _LONG_PANEL @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
        for shift in ([0., 0., 0.], [0., 20., 0.], [256., 0., 0.]):
            p = panel + shift
            x = (p[0] + np.roll(p[0], -1, axis=0)) / 2
            _, influence = backend("influence_matrices", x.astype(np.float32), p.astype(np.float32))
            wake, = backend("doublet_pair_matrix", x.astype(np.float32), p.astype(np.float32), None)
            for values in (influence, wake):
                _check(values, np.full((4, 1), 0.25))


def test_float32_tangential_rounding(unsafe_float32_kernels, backend):
    """A large x coordinate must not widen the height or the long-edge test in m."""
    panel = _LONG_PANEL + [256., 0., 0.]
    points = np.array([[282., 2.0**-18, 0.], [282., 0.025, 2.0**-19], [282., 0.0125, 2.0**-19]])
    # Require exact translation invariance, also over the triangle diagonal.
    original = (points - [256., 0., 0.]).astype(np.float32)
    _, expected = backend("influence_matrices", original, _LONG_PANEL.astype(np.float32))
    _, got = backend("influence_matrices", points.astype(np.float32), panel.astype(np.float32))
    assert got[0, 0] > 0.25
    assert got[1, 0] < 0
    np.testing.assert_array_equal(got, expected)
    # Check the plane limit and the off-plane formula away from the diagonal.
    _, expected = influence_matrices(points[::2], panel)
    got = got[::2]
    _check(got, expected)


@pytest.mark.parametrize("velocity", [kernels.doublet_velocity, doublet_velocity_numba])
def test_float32_singular_segment(unsafe_float32_kernels, velocity):
    """Omit the singular segment after independent rounding of its midpoint [m]."""
    points, panel = _rotated_wake()
    expected = kernels.doublet_velocity(points[:1], panel)
    got = velocity(points[:1].astype(np.float32), panel.astype(np.float32))
    _check(got, expected)


@pytest.mark.parametrize("velocity", [kernels.doublet_velocity, doublet_velocity_numba])
def test_float64_singular_segment(velocity):
    """Check the finite part and the resolved vortex velocity on a 50 m side."""
    diameter = np.linalg.norm(_LONG_PANEL[0, 2] - _LONG_PANEL[0, 0])
    tol = 32 * np.finfo(float).eps * (diameter + np.linalg.norm(_LONG_PANEL.mean(axis=1)))
    points = np.array([[26., tol / 2, 0.], [26., 2 * tol, 0.]])
    v = velocity(points, _LONG_PANEL)
    # Sum the Biot-Savart contributions on the symmetry line. Only
    # the second target receives the term from the side at y = 0 m.
    a, y = 25., points[:, 1]
    d = 0.05 - y
    expected = (np.hypot(a, d) / d + y / np.hypot(a, y)) / (2 * np.pi * a)
    expected[1] += a / (2 * np.pi * y[1] * np.hypot(a, y[1]))
    assert v.dtype == np.float64
    np.testing.assert_allclose(v[:, 0, 2], expected, rtol=1e-12, atol=1e-14)


def test_float32_nearest_vertex(unsafe_float32_kernels, backend):
    """The projection is beyond both finite sides of a 1 m square."""
    panel = np.array([[[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]])
    point = np.array([[-1 / 32, -1 / 32, 2.0**-22]])
    _, expected = influence_matrices(point, panel)
    _, got = backend("influence_matrices", point.astype(np.float32), panel.astype(np.float32))
    assert got[0, 0] < 0
    _check(got, expected)


def test_float32_side_extension(unsafe_float32_kernels, backend):
    """The nearest endpoint is 1/4 m away, even on the line of the side."""
    panel = np.array([[[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]])
    cutoff = np.float32(2.0**-20)
    above = np.nextafter(cutoff, np.float32(np.inf))
    points = np.array([[-0.25, 0., h] for h in (2.0**-21, cutoff, above)])
    _, got = backend("influence_matrices", points.astype(np.float32), panel.astype(np.float32))
    _check(got[:2], np.zeros((2, 1)))
    _, expected = influence_matrices(points[2:], panel)
    assert got[2, 0] < 0
    _check(got[2:], expected)


@pytest.mark.parametrize("inclined", [False, True])
def test_float32_coordinate_floor(unsafe_float32_kernels, backend, inclined):
    """The normal coordinate floor alone protects the body-side limit."""
    if inclined:
        # Rotate about +y by 0.55 rad. Round the centre independently.
        c, s = np.cos(0.55), np.sin(0.55)
        panel = _LONG_PANEL @ np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]])
        centre = panel.mean(axis=1)
    else:
        # One float32 step above z = 16 m exceeds the width cutoff.
        panel = _LONG_PANEL + [0., 0., 16.]
        centre = panel.mean(axis=1) + [0., 0., 2.0**-19]
    _, got = backend("influence_matrices", centre.astype(np.float32), panel.astype(np.float32))
    _check(got, np.array([[0.5]]))


def test_float64_band_unchanged(backend):
    """The original float64 cutoff in m still gives the same two one-sided limits."""
    panel = np.array([[[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]]])
    scale = np.linalg.norm(panel.mean(axis=1)) + np.linalg.norm(panel[0, 2] - panel[0, 0])
    tol = 32 * np.finfo(float).eps * scale
    points = np.array([[0., 0., tol / 2], [0., 0., 2 * tol]])
    _, c = backend("influence_matrices", points, panel, precision="float64")
    assert c.dtype == np.float64
    assert c[0, 0] == 0.5
    assert c[1, 0] < 0
