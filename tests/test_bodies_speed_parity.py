"""Pin the slender-body results of the vectorised paths.

The tests in this file compare the production code with direct reference
implementations written from the same formulas. They pass with the direct
loops and with the vectorised paths.

The full batch comparisons are marked slow. Run them with
``-m "slow or not slow"``.
"""

from __future__ import annotations

import contextlib
import dataclasses

import numpy as np
import pytest

import ventorum as vt
from ventorum.bodies import aerodynamics, ground, lattice
from ventorum.bodies.aerodynamics import line_velocity
from ventorum.bodies.geometry import SlenderBody
from ventorum.bodies.ground import _image_field
from ventorum.core.errors import InputError
from ventorum.utils.validation import _check_array

# --- direct reference implementations (the original loops) -------------------


def _loop_line_velocity(targets, points, sources, doublets):
    """Sum the line field one target at a time [m/s]."""
    targets = _check_array("targets [m]", targets, (None, 3))
    points = _check_array("points [m]", points, (None, 3))
    sources = _check_array("sources [m^3/s]", sources, (len(points),))
    doublets = _check_array("doublets [m^4/s]", doublets, (len(points), 3))
    velocity = np.empty_like(targets)
    for i, target in enumerate(targets):
        delta = target - points
        r2 = np.einsum("ij,ij->i", delta, delta)
        if np.any(r2 == 0):
            raise InputError("A velocity target coincides with a line singularity.")
        radial = sources - 3 * np.einsum("ij,ij->i", doublets, delta) / r2
        velocity[i] = np.sum((radial[:, None] * delta + doublets) / (r2 * np.sqrt(r2))[:, None], axis=0)
    return velocity / (4 * np.pi)


def _loop_image_field(targets, directions, images, sources, doublets):
    """Return the image velocity [m/s] and its derivative one target at a time."""
    velocity = np.empty_like(targets)
    gradient = np.empty_like(targets)
    for i, (point, p) in enumerate(zip(targets, directions, strict=True)):
        r = point - images
        d2 = np.einsum("ij,ij->i", r, r)
        factor = 1 / (4 * np.pi * d2 * np.sqrt(d2))
        projection = np.einsum("ij,ij->i", doublets, r) / d2
        radial = sources - 3 * projection
        field = (radial[:, None] * r + doublets) * factor[:, None]
        velocity[i] = field.sum(axis=0)
        shift = r @ p
        change = -3 * (doublets @ p - 2 * projection * shift) / d2
        gradient[i] = np.sum(factor * radial) * p
        gradient[i] += (factor * change) @ r - (3 * shift / d2) @ field
    return velocity, gradient


# --- signatures --------------------------------------------------------------


def _digest(value):
    """Return an exact, hashable digest of a result value."""
    if isinstance(value, np.ndarray):
        return ("array", value.shape, str(value.dtype), value.tobytes().hex())
    if isinstance(value, (np.floating, float)):
        return float(value).hex()
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None or isinstance(value, str):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (type(value).__name__, tuple((f.name, _digest(getattr(value, f.name)))
                                           for f in dataclasses.fields(value)))
    if isinstance(value, dict):
        return tuple((_digest(k), _digest(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(_digest(v) for v in value)
    return repr(value)


def _result_signature(result):
    """Return the exact values of one solver result."""
    return {
        "totals": _digest(result.totals),
        "spanwise": _digest(result.spanwise),
        "body_loads": _digest(result.details.get("body_loads")),
        "converged": result.converged,
        "iterations": result.iterations,
    }


TOTAL_KEYS = ("CL", "CY", "CDi", "CDp", "CD_total", "Cl", "Cm", "Cn")


def _totals(result):
    return np.array([getattr(result.totals, key) for key in TOTAL_KEYS], dtype=float)


# --- path switching ----------------------------------------------------------


@contextlib.contextmanager
def _direct_paths(ground=False):
    """Use the direct loops in place of the production functions."""
    old_aero = aerodynamics.line_velocity
    old_lattice = lattice.line_velocity
    aerodynamics.line_velocity = _loop_line_velocity
    lattice.line_velocity = _loop_line_velocity
    old_image = None
    if ground:
        from ventorum.bodies import ground as ground_module

        old_image = ground_module._image_field
        ground_module._image_field = _loop_image_field
    try:
        yield
    finally:
        aerodynamics.line_velocity = old_aero
        lattice.line_velocity = old_lattice
        if ground:
            from ventorum.bodies import ground as ground_module

            ground_module._image_field = old_image


# --- shared workloads --------------------------------------------------------


def _bodies_aircraft():
    wing = vt.LiftingSurface(name="Wing", semi_span=5.0)
    tail = vt.LiftingSurface(
        name="Tail",
        semi_span=2.0,
        position=np.array([4.0, 0.0, 1.2]),
        sections=[vt.WingSection(y_frac=e, chord=0.7) for e in (0.0, 1.0)],
    )
    body = SlenderBody(
        name="F",
        x=[-2.5, 0.0, 3.0, 5.8],
        width=[0.0, 0.8, 0.8, 0.0],
        height=[0.0, 1.0, 1.0, 0.0],
    )
    return vt.Aircraft(surfaces=[wing, tail], ref_point=[0.5, 0.0, 0.0], bodies=[body])


def _conditions(ground_h):
    values = []
    for angle in range(-4, 13):
        extra = {} if ground_h is None else {"h": ground_h}
        values.append(vt.FlightCondition(V_inf=35.0, alpha=np.radians(angle), **extra))
    return values


def _run_batch(solver_type, ground_h, capture):
    """Solve the 17 conditions and record the body wash of every call."""
    aircraft = _bodies_aircraft()
    settings = vt.SolverSettings(solver_type=solver_type, n_panels=24)
    old_wash = lattice._BodyModel.wash

    def wash(self, points, strips, condition, ref_point):
        value = old_wash(self, points, strips, condition, ref_point)
        capture.append(np.asarray(value).tobytes().hex())
        return value

    lattice._BodyModel.wash = wash
    try:
        return [_result_signature(vt.analyze(aircraft.clone(), condition, settings.clone()))
                for condition in _conditions(ground_h)]
    finally:
        lattice._BodyModel.wash = old_wash


def _batch_signature(solver_type, ground_h):
    wash = []
    results = _run_batch(solver_type, ground_h, wash)
    return results, wash


# --- direct kernel parity ----------------------------------------------------


def _line_case():
    rng = np.random.default_rng(7)
    points = np.column_stack((np.linspace(-2.0, 2.0, 9), np.zeros(9), np.zeros(9)))
    sources = rng.normal(size=9)
    doublets = rng.normal(size=(9, 3))
    targets = rng.normal(size=(23, 3)) * np.array([3.0, 2.0, 2.0])
    return targets, points, sources, doublets


def test_line_velocity_matches_the_loop():
    case = _line_case()
    assert np.array_equal(line_velocity(*case), _loop_line_velocity(*case))


def test_line_velocity_empty_inputs():
    points = np.zeros((0, 3))
    targets = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    result = line_velocity(targets, points, np.zeros(0), np.zeros((0, 3)))
    assert result.shape == targets.shape
    assert np.array_equal(result, np.zeros_like(targets))
    empty = line_velocity(np.zeros((0, 3)), points, np.zeros(0), np.zeros((0, 3)))
    assert empty.shape == (0, 3)


def test_line_velocity_keeps_the_validation():
    points = np.array([[0.0, 0.0, 0.0]])
    with pytest.raises(InputError):
        line_velocity(points, points, np.array([1.0]), np.zeros((1, 3)))
    with pytest.raises(InputError):
        line_velocity(np.zeros((2, 2)), points, np.array([1.0]), np.zeros((1, 3)))
    with pytest.raises(InputError):
        line_velocity(np.zeros((2, 3)), points, np.array([1.0, 2.0]), np.zeros((1, 3)))


def _image_case(size=17, n_images=13):
    rng = np.random.default_rng(11)
    targets = rng.normal(size=(size, 3)) * np.array([2.0, 1.5, 1.0])
    images = rng.normal(size=(n_images, 3)) * np.array([2.0, 1.5, -1.0])
    directions = rng.normal(size=(size, 3))
    sources = rng.normal(size=n_images)
    doublets = rng.normal(size=(n_images, 3))
    return targets, directions, images, sources, doublets


def test_image_field_matches_the_loop():
    case = _image_case()
    velocity, gradient = _image_field(*case)
    loop_velocity, loop_gradient = _loop_image_field(*case)
    assert np.array_equal(velocity, loop_velocity)
    assert np.array_equal(gradient, loop_gradient)


# --- row chunks and memory layout --------------------------------------------


class _EinsumCounter:
    """Forward the numpy namespace and count the einsum calls.

    Both vectorised kernels call einsum two times in each row chunk.
    """

    def __init__(self):
        self.calls = 0

    def __getattr__(self, name):
        return getattr(np, name)

    def einsum(self, *args, **kwargs):
        self.calls += 1
        return np.einsum(*args, **kwargs)


def _count_chunks(monkeypatch, module, function, *args):
    """Return the result of function(*args) and its number of row chunks."""
    counter = _EinsumCounter()
    with monkeypatch.context() as patch:
        patch.setattr(module, "np", counter)
        value = function(*args)
    assert counter.calls % 2 == 0
    return value, counter.calls // 2


# 23 targets and 9 points: the chunk has max(1, size // 9) targets.
@pytest.mark.parametrize("pair_chunk, chunks", [(1, 23), (20, 12), (50, 5), (200, 2)])
def test_line_velocity_chunks_match_the_loop(monkeypatch, pair_chunk, chunks):
    case = _line_case()
    whole, whole_chunks = _count_chunks(monkeypatch, aerodynamics, line_velocity, *case)
    assert whole_chunks == 1
    monkeypatch.setattr(aerodynamics, "_PAIR_CHUNK", pair_chunk)
    chunked, count = _count_chunks(monkeypatch, aerodynamics, line_velocity, *case)
    assert count == chunks
    assert np.array_equal(chunked, whole)
    assert np.array_equal(chunked, _loop_line_velocity(*case))


# 17 targets and 13 images. The image field reads the chunk size of the
# aerodynamics module at call time.
@pytest.mark.parametrize("pair_chunk, chunks", [(1, 17), (30, 9), (100, 3), (200, 2)])
def test_image_field_chunks_match_the_loop(monkeypatch, pair_chunk, chunks):
    case = _image_case()
    whole, whole_chunks = _count_chunks(monkeypatch, ground, _image_field, *case)
    assert whole_chunks == 1
    monkeypatch.setattr(aerodynamics, "_PAIR_CHUNK", pair_chunk)
    chunked, count = _count_chunks(monkeypatch, ground, _image_field, *case)
    assert count == chunks
    loop = _loop_image_field(*case)
    for got, single, want in zip(chunked, whole, loop, strict=True):
        assert np.array_equal(got, single)
        assert np.array_equal(got, want)


def _target_layouts(targets):
    """Return the same targets [m] in memory layouts that are not C-ordered."""
    return {
        "fortran": np.asfortranarray(targets),
        "row_strided": np.repeat(targets, 2, axis=0)[::2],
        "column_strided": np.repeat(targets, 2, axis=1)[:, ::2],
    }


def _layout_line_case():
    rng = np.random.default_rng(5)
    count = 33
    points = np.column_stack((np.linspace(-2.0, 2.0, count), 0.01 * rng.normal(size=count),
                              0.01 * rng.normal(size=count)))
    sources = rng.normal(size=count)
    doublets = rng.normal(size=(count, 3))
    targets = rng.normal(size=(23, 3)) * np.array([3.0, 2.0, 2.0]) + np.array([0.0, 0.0, 3.0])
    return targets, points, sources, doublets


@pytest.mark.parametrize("layout", ["fortran", "row_strided", "column_strided"])
@pytest.mark.parametrize("pair_chunk", [None, 200])
def test_line_velocity_does_not_depend_on_the_target_layout(monkeypatch, layout, pair_chunk):
    targets, points, sources, doublets = _layout_line_case()
    if pair_chunk is not None:
        monkeypatch.setattr(aerodynamics, "_PAIR_CHUNK", pair_chunk)
    view = _target_layouts(targets)[layout]
    assert not view.flags.c_contiguous
    got = line_velocity(view, points, sources, doublets)
    # The loop is the code before the vectorisation.
    assert np.array_equal(got, _loop_line_velocity(view, points, sources, doublets))
    assert np.array_equal(got, line_velocity(targets, points, sources, doublets))


@pytest.mark.parametrize("layout", ["fortran", "row_strided", "column_strided"])
@pytest.mark.parametrize("pair_chunk", [None, 200])
def test_image_field_does_not_depend_on_the_target_layout(monkeypatch, layout, pair_chunk):
    targets, directions, images, sources, doublets = _image_case(size=23, n_images=33)
    if pair_chunk is not None:
        monkeypatch.setattr(aerodynamics, "_PAIR_CHUNK", pair_chunk)
    view = _target_layouts(targets)[layout]
    assert not view.flags.c_contiguous
    got = _image_field(view, directions, images, sources, doublets)
    loop = _loop_image_field(view, directions, images, sources, doublets)
    contiguous = _image_field(targets, directions, images, sources, doublets)
    for value, want, same in zip(got, loop, contiguous, strict=True):
        assert np.array_equal(value, want)
        assert np.array_equal(value, same)


# --- full result parity (slow) -----------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("solver_type, ground_h", [
    ("vlm", None),
    ("linear", None),
    ("nonlinear", None),
    # The lifting-line solvers refuse ground effect below h_min/c = 1.
    ("vlm", 1.2),
])
def test_bodies_batch_17_is_unchanged(solver_type, ground_h):
    direct = _batch_signature(solver_type, ground_h)
    with _direct_paths(ground=ground_h is not None):
        reference = _batch_signature(solver_type, ground_h)
    assert reference == direct


@pytest.mark.slow
def test_body_gradient_is_unchanged():
    aircraft = _bodies_aircraft()
    condition = vt.FlightCondition(V_inf=35.0, alpha=np.radians(4.0))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=4)

    # The tail clears the body, so CL and Cm contain the load of the body in
    # the field of the surfaces. The nodes are not an input of these outputs.
    def run():
        return [vt.gradients(aircraft, condition, settings, wrt=("alpha",), outputs=("CL", "Cm")),
                vt.gradients(aircraft, condition, settings, wrt=("alpha", "nodes"), outputs=("CY", "CDi"))]

    direct = _digest(run())
    with _direct_paths():
        reference = _digest(run())
    assert reference == direct


@pytest.mark.gpu
@pytest.mark.slow
def test_bodies_free_air_gpu_case():
    from ventorum import gpu

    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    aircraft = _bodies_aircraft()
    condition = vt.FlightCondition(V_inf=35.0, alpha=np.radians(4.0))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=24)
    device, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("cpu")
        cpu = vt.analyze(aircraft.clone(), condition, settings)
        gpu.set_device("gpu")
        gpu.set_precision("float64")
        first = vt.analyze(aircraft.clone(), condition, settings)
        second = vt.analyze(aircraft.clone(), condition, settings)
    finally:
        gpu.set_device(device)
        gpu.set_precision(precision)
    assert first.details["dispatch"]["device"] == "gpu"
    assert _result_signature(first) == _result_signature(second)
    np.testing.assert_allclose(_totals(first), _totals(cpu), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(first.details["body_loads"][0].force,
                               cpu.details["body_loads"][0].force, rtol=1e-9, atol=1e-12)
    for left, right in zip(first.spanwise, cpu.spanwise, strict=True):
        np.testing.assert_allclose(left.Cl, right.Cl, rtol=1e-9, atol=1e-12)
