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
from ventorum.panel3d.kernels_numba import influence_matrices_numba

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


@pytest.fixture(params=[
    "numpy", "numba", pytest.param("torch", marks=pytest.mark.gpu), pytest.param("warp", marks=pytest.mark.gpu),
])
def backend(request):
    """Return the panel kernels with the requested backend and precision."""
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
