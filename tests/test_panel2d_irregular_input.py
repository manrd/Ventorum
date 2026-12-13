"""Check the viscous input path on smooth sections and isolated coordinate errors."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ventorum.airfoil import AirfoilShape
from ventorum.airfoil.paneling import repanel
from ventorum.panel2d import viscous as vs
from ventorum.panel2d import viscous_batch as vb
from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch


def _noisy():
    shape = AirfoilShape.naca("0009")
    k = shape.leading_edge_index
    shape.coords[[k - 2, k + 2], 1] += 0.0013
    return shape


@pytest.mark.parametrize("code", ["0006", "0009", "0012", "2412", "23012", "4412", "0021", "6418"])
@pytest.mark.parametrize("n", [40, 120, 160])
def test_smooth_nodes_are_unchanged(code, n):
    shape = AirfoilShape.naca(code)
    expected = repanel(shape.coords, n_panels=n)
    new = shape.repanel(n)
    assert np.array_equal(new.coords, expected)
    for points in (shape.coords, new.coords):
        original = points.copy()
        body, note = vs._viscous_input(points, None)
        assert note is None
        assert np.array_equal(body, original)
        assert np.array_equal(points, original)


@pytest.mark.parametrize("code", ["2206", "23006", "2412", "4412", "4421", "6418"])
@pytest.mark.parametrize("spacing", ["cosine", "uniform"])
def test_offset_nose_tangent_is_not_a_curvature_error(code, spacing):
    for n in (41, 81, 161, 321):
        coords = AirfoilShape.naca(code, n_points=n, spacing=spacing).coords
        expected = coords.copy()
        body, note = vs._viscous_input(coords, None)
        assert note is None
        assert np.array_equal(body, expected)


@pytest.mark.parametrize("station", [1, 2, 10])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("dy", [0.00025, 0.0005, 0.00075, 0.001])
def test_one_displaced_ordinate(station, side, dy):
    shape = AirfoilShape.naca("0009")
    i = shape.leading_edge_index + side * station
    original = shape.coords.copy()
    shape.coords[i, 1] += dy
    noisy = shape.coords.copy()
    with pytest.warns(UserWarning, match="curvature"):
        body, note = vs._viscous_input(shape.coords, None)
    assert "curvature" in note
    assert np.array_equal(noisy, shape.coords)
    assert np.array_equal(body[:, 0], original[:, 0])
    assert np.array_equal(np.delete(body, i, axis=0), np.delete(original, i, axis=0))
    assert abs(body[i, 1] - original[i, 1]) < 0.01 * dy


def test_correction_in_chord_axes():
    shape = _noisy()
    clean = AirfoilShape.naca("0009")
    transform = np.array([[2.4, 1.8], [-1.8, 2.4]])
    origin = np.array([7., -3.])
    coords = shape.coords @ transform + origin
    with pytest.warns(UserWarning, match="curvature"):
        body, _ = vs._viscous_input(coords, None)
    assert np.max(np.abs(body - (clean.coords @ transform + origin))) < 3e-6
    with pytest.warns(UserWarning, match="curvature"):
        unit, _ = vs._viscous_input(shape.coords, None)
    np.testing.assert_allclose(body, unit @ transform + origin, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("kind", ["flat", "offset", "reverse"])
def test_local_abscissa_defect(kind):
    coords = AirfoilShape.naca("0009").coords
    k = len(coords) // 2
    if kind == "flat":
        coords[k - 1:k + 2, 0] = 0.
    elif kind == "offset":
        coords[k - 1, 0] = 2e-6
    else:
        coords[k + 2, 0] = 0.5 * coords[k + 1, 0]
    original = coords.copy()
    with pytest.warns(UserWarning, match="curvature"):
        body, _ = vs._viscous_input(coords, None)
    assert np.array_equal(original, coords)
    assert np.all(np.diff(body[k::-1, 0]) > 0.)
    assert np.all(np.diff(body[k:, 0]) > 0.)
    assert np.max(np.abs(body - AirfoilShape.naca("0009").coords)) < 1.e-4


@pytest.mark.parametrize("side", [-1, 1])
def test_reversed_abscissa_keeps_its_neighbours(side):
    shape = AirfoilShape.naca("0009")
    k = shape.leading_edge_index
    i = k + 2 * side
    original = shape.coords.copy()
    shape.coords[i, 0] = 0.5 * shape.coords[k + side, 0]
    with pytest.warns(UserWarning, match="curvature"):
        body, _ = vs._viscous_input(shape.coords, None)
    assert np.flatnonzero((body != original).any(axis=1)).tolist() == [i]
    assert np.array_equal(body[:, 1], original[:, 1])
    assert abs(body[i, 0] - original[i, 0]) < 1e-6


def test_combined_correction_uses_the_distance_limit():
    shape = AirfoilShape.naca("0009")
    k = shape.leading_edge_index
    shape.coords[k + 2, 0] = 0.5 * shape.coords[k + 1, 0]
    shape.coords[k - 1, 1] += 0.0024999
    original = shape.coords.copy()
    body, note = vs._viscous_input(shape.coords, None)
    assert note is None
    assert np.array_equal(body, original)


def test_local_camber_error_away_from_the_nose():
    shape = AirfoilShape.naca("0009")
    original = shape.coords.copy()
    k = shape.leading_edge_index
    j = np.argmin(abs(shape.upper()[:, 0] - 0.3))
    shape.coords[[k - j, k + j], 1] += 0.002
    with pytest.warns(UserWarning, match="curvature"):
        body, _ = vs._viscous_input(shape.coords, None)
    assert np.max(np.abs(body - original)) < 1e-6


def test_do_not_smooth_across_a_self_intersection():
    points = _noisy().coords
    points[11, 1] = -0.1
    original = points.copy()
    body, note = vs._viscous_input(points, None)
    assert note is None
    assert np.array_equal(body, original)


def test_flap_reference_excludes_correction():
    flap = _noisy().with_flap(0.75, 10.0, hinge_treatment="none")
    original = flap.coords.copy()
    body, note = vs._viscous_input(flap.coords, flap.reference)
    assert note is None
    assert np.array_equal(body, original)


@pytest.mark.slow
@pytest.mark.parametrize("height", [None, 0.2])
def test_displaced_mean_line_viscous_sweep(height):
    shape = _noisy()
    original = shape.coords.copy()
    angles = [-2., 0., 4.]
    # The clean section needs intermediate angles for the step from 0 to 4 deg.
    ref = vs.solve_viscous(AirfoilShape.naca("0009"), [-2., 0., 1., 2., 3., 4.], 7.6e6, height=height)
    with pytest.warns(UserWarning, match="curvature"):
        polar = vs.solve_viscous(shape, angles, 7.6e6, height=height)
    assert np.array_equal(shape.coords, original)
    assert ref.converged.all() and polar.converged.all()
    assert all("curvature" in reason for reason in polar.reason)
    for name in ("Cl", "Cd", "Cm"):
        np.testing.assert_allclose(getattr(polar, name), getattr(ref, name)[[0, 1, 5]], rtol=0., atol=1e-5)
    if height is None:
        assert np.max(np.abs(polar.coordinates[1] - ref.coordinates[1])) < 1e-6


def test_smoothing_keeps_the_reference_for_transition(monkeypatch):
    shape = AirfoilShape.naca("0009")
    shape.coords[shape.leading_edge_index - 1, 0] = 2e-6
    reference = shape.reference_geometry()
    observed = []
    original = vs.prepare_case

    def record(*args, **kwargs):
        observed.append(kwargs.get("reference"))
        return original(*args, **kwargs)

    monkeypatch.setattr(vs, "prepare_case", record)
    with pytest.warns(UserWarning, match="curvature"):
        vs.solve_viscous(shape, 0., 2e6)
    assert observed and all(ref == reference for ref in observed)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_batch_crosses_a_large_warm_start_step(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    shape = _noisy()
    with pytest.warns(UserWarning, match="curvature"):
        rows = solve_viscous_batch([ViscousCase(shape, a, 7.6e6) for a in (0., 4.)], device=device)
    assert rows.converged.all()
    assert rows[1].newton_iterations <= vs.WORK_BUDGET
    assert rows[1].residual < 1e-6


def test_cpu_sequence_keeps_the_start_rule(monkeypatch):
    seen = []

    def record(*args):
        cache = args[-1]
        seen.append(cache["smoothed"])
        cache["state"] = True
        return {"converged": False}, None

    monkeypatch.setattr(vs, "_solve_angle", record)
    monkeypatch.setattr(vs, "restart_false_branches", lambda *args, **kwargs: None)
    case = ViscousCase(_noisy(), 0., 1e5)
    plan = dict(case=case, body=case.coordinates.coords, kw={}, rules=vs.StopRules(),
                up=[0.], dn=[-2.], cache={"smoothed": True})
    vb._cpu_sequence(plan)
    assert seen == [True, True]
    assert plan["cache"] == {"smoothed": True}


@pytest.mark.parametrize("fail_at", [1., 4.])
def test_unresolved_step_cannot_return_an_intermediate_solution(monkeypatch, fail_at):
    def setup(body, alpha, *args):
        return SimpleNamespace(sys=SimpleNamespace(alpha=alpha))

    attempts = []

    def solve(case, *args):
        angle = case.sys.alpha
        attempts.append(angle)
        return SimpleNamespace(converged=angle != fail_at and angle != 4., state=None, residual=1.)

    monkeypatch.setattr(vs, "_attempt_setup", setup)
    monkeypatch.setattr(vs, "warm_state", lambda *args: None)
    monkeypatch.setattr(vs, "_solve_one", solve)
    target, result = vs._warm_path(None, 4., 1.e6, (setup(None, 0.), None), 1.e-6, 50, {}, 0, smoothed=True)
    assert attempts[:2] == [4., 1.]
    assert target.sys.alpha == 4.
    assert not result.converged


@pytest.mark.parametrize("fraction", [0.05, 0.15, 0.25])
def test_short_collinear_panel_at_the_nose(fraction):
    points = AirfoilShape.naca("0009").coords
    k = len(points) // 2 + 3
    extra = points[k] + fraction * (points[k + 1] - points[k])
    body = np.insert(points, k + 1, extra, axis=0)
    original = body.copy()
    with pytest.warns(UserWarning, match="curvature"):
        result = vs.solve_viscous(body, 0., 5e5)
    assert result.converged
    assert np.array_equal(body, original)
    assert result.coordinates.shape == body.shape
    lengths = np.linalg.norm(np.diff(result.coordinates[k:k + 3], axis=0), axis=1)
    assert max(lengths) / min(lengths) < 1.1
    assert abs(result.Cl) < 0.001


@pytest.mark.slow
def test_repanelled_nose_in_ground_effect():
    with pytest.warns(RuntimeWarning, match="fixed-point"):
        shape = _noisy().repanel(160)
    with pytest.warns(UserWarning, match="curvature"):
        result = vs.solve_viscous(shape, np.arange(12.), 7.6e6, height=0.2)
    assert result.converged.all()
    assert np.all(result.residual < 1e-6)


def test_redistribution_does_not_hide_a_curvature_error():
    with pytest.warns(RuntimeWarning, match="fixed-point"):
        shape = _noisy().repanel(160)
    original = shape.coords.copy()
    with pytest.warns(UserWarning, match="curvature"):
        row = vs.solve_viscous(shape, 0., 7.6e6)
    assert row.converged
    assert "curvature" in row.reason
    assert abs(row.Cl) < 0.01
    assert np.array_equal(shape.coords, original)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_batch_reports_the_same_corrected_input(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    shape = _noisy()
    with pytest.warns(UserWarning, match="curvature"):
        ref = vs.solve_viscous(shape, 0., 7.6e6)
    cases = [ViscousCase(shape.coords, 0., 7.6e6), ViscousCase(AirfoilShape.naca("0009"), 0., 7.6e6)]
    with pytest.warns(UserWarning, match="curvature") as caught:
        row, clean = solve_viscous_batch(cases, device=device)
    assert len(caught) == 1
    assert "curvature" in row.reason and "curvature" not in clean.reason
    assert row.converged and ref.converged and clean.converged
    assert np.array_equal(row.coordinates, ref.coordinates)
    assert np.array_equal(clean.coordinates, cases[1].coordinates.coords)
    np.testing.assert_allclose([row.Cl, row.Cd, row.Cm], [ref.Cl, ref.Cd, ref.Cm], rtol=1e-12, atol=1e-14)
