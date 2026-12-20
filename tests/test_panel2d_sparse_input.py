"""Check the viscous solve mesh and the distributions at sparse input points."""

import numpy as np
import pytest

from ventorum.airfoil import AirfoilShape
from ventorum.airfoil.paneling import AirfoilSpline
from ventorum.panel2d import _conditioning
from ventorum.panel2d import viscous as vs
from ventorum.panel2d.solver import place_in_ground_effect

FIELDS = ("Cp", "ue", "H", "Cf", "theta", "delta_star")


def _sparse(n=61, *, closed_te=True):
    """Omit one upper nose station from a synthetic section [chord units]."""
    points = AirfoilShape.naca("2412", n_points=n, closed_te=closed_te).coords
    return np.delete(points, n // 2 - 1, axis=0)


def test_sparse_sections_share_a_solve_resolution():
    counts = []
    for n, closed in ((61, True), (97, False)):
        points = _sparse(n, closed_te=closed)
        original = points.copy()
        with pytest.warns(UserWarning, match="sparse"):
            row = vs.solve_viscous(points, 2., 1e6, return_solve_mesh=True)
        assert row.converged, row.reason
        assert "sparse" in row.reason
        assert np.array_equal(original, points)
        assert np.array_equal(row.coordinates[[0, -1]], points[[0, -1]])
        counts.append(len(row.coordinates))
        assert counts[-1] > n
        lengths = np.linalg.norm(np.diff(row.coordinates, axis=0), axis=1)
        assert lengths.min() > 0.
        assert lengths.max() > 2. * lengths.min()
        assert np.all(lengths[[0, -1]] < np.median(lengths))
        for name in FIELDS:
            assert getattr(row, name).shape == (counts[-1],)
    assert counts[0] == counts[1]


def test_solve_stations_follow_the_input_spline():
    points = _sparse(97, closed_te=False)
    nodes, stations, samples = _conditioning._sparse_mesh(points)
    curve = AirfoilSpline(points)
    assert stations[0] == 0. and stations[-1] == curve.length
    assert curve.s_leading_edge in stations
    assert np.all(np.diff(stations) > 0.)
    np.testing.assert_allclose(curve(stations), nodes, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(curve(samples), points, rtol=1e-12, atol=1e-14)
    matrix = np.array([[2.4, 1.8], [-1.8, 2.4]])
    shift = np.array([7., -3.])
    moved = _conditioning._sparse_mesh(points @ matrix + shift)
    np.testing.assert_allclose(moved[0], nodes @ matrix + shift, rtol=1e-12, atol=1e-14)


def test_large_turn_refines_the_same_spline():
    points = np.delete(AirfoilShape.naca("0006", n_points=97, closed_te=False).coords, 47, axis=0)
    nodes, stations, samples = _conditioning._sparse_mesh(points)
    assert len(nodes) == 201
    assert len(samples) == len(points)
    np.testing.assert_allclose(nodes, AirfoilSpline(points)(stations), rtol=1e-12, atol=1e-14)
    dx, dy = np.diff(nodes, axis=0).T
    assert np.max(np.abs(np.diff(np.unwrap(np.arctan2(dy, dx))))) < np.pi / 8.


@pytest.mark.parametrize("closed_te", [False, True])
def test_strongly_cambered_cosine_section_keeps_its_mesh(closed_te):
    # Nine percent camber at 61 cosine points gives unequal nose panels
    # below the 1.5 length ratio of the screen.
    points = AirfoilShape.naca("9412", n_points=61, closed_te=closed_te).coords
    surface, note = _conditioning._viscous_input(points, None)
    assert note is None
    assert _conditioning._sparse_mesh(surface) is None


def test_check_mesh_refines_the_selected_mesh():
    points = _sparse()
    nodes, stations, samples = _conditioning._sparse_mesh(points)
    fine, fine_stations, fine_samples = _conditioning._sparse_mesh(points, refine=vs._MESH_CHECK_RATIO)
    assert len(fine) - 1 == round(vs._MESH_CHECK_RATIO * (len(nodes) - 1))
    assert np.array_equal(fine_samples, samples)
    assert fine_stations[0] == stations[0] and fine_stations[-1] == stations[-1]
    np.testing.assert_allclose(fine, AirfoilSpline(points)(fine_stations), rtol=1e-12, atol=1e-14)
    assert np.array_equal(fine[[0, -1]], points[[0, -1]])


def test_sparse_result_reports_the_internal_mesh_uncertainty():
    points = _sparse()
    with pytest.warns(UserWarning, match="sparse"):
        row = vs.solve_viscous(points, 2., 1e6)
    assert row.converged, row.reason
    info = row.details["internal_mesh"]
    assert row.load_suitability["mesh"] == info
    assert len(row.load_suitability["upper"]["Re_theta"]) > len(points) // 2
    n_check = len(_conditioning._sparse_mesh(points, refine=vs._MESH_CHECK_RATIO)[0])
    assert info["solve_nodes"] == len(_conditioning._sparse_mesh(points)[0])
    assert info["check_nodes"] == n_check
    assert info["check_converged"]
    assert all(np.isfinite(info[k]) for k in ("dCl", "dCd", "dCm"))
    # The difference is small on this mild case but not zero.
    assert 0. < abs(info["dCl"]) < 0.05
    assert f"second internal mesh with {n_check} nodes" in row.reason
    assert "repanel()" in row.reason and "return_solve_mesh=True" in row.reason
    with pytest.warns(UserWarning, match="sparse"):
        sweep = vs.solve_viscous(points, [0., 2.], 1e6)
    assert isinstance(sweep.details, list) and len(sweep.details) == 2
    assert sweep.details[1]["internal_mesh"]["check_nodes"] == n_check
    assert sweep.details[1]["internal_mesh"]["check_converged"]


def test_failed_check_mesh_is_reported(monkeypatch):
    points = _sparse()
    n_check = len(_conditioning._sparse_mesh(points, refine=vs._MESH_CHECK_RATIO)[0])
    solve = vs._solve_angle

    def fail_on_check_mesh(body, alpha, *args, **kwargs):
        if len(body) == n_check:
            return vs._failed_row(alpha, body, "forced failure"), None
        return solve(body, alpha, *args, **kwargs)

    monkeypatch.setattr(vs, "_solve_angle", fail_on_check_mesh)
    with pytest.warns(UserWarning, match="sparse"):
        row = vs.solve_viscous(points, 2., 1e6)
    assert row.converged
    assert not row.details["internal_mesh"]["check_converged"]
    assert np.isnan(row.details["internal_mesh"]["dCl"])
    assert f"second internal mesh with {n_check} nodes did not converge" in row.reason
    assert "forced failure" not in row.reason

    sparse_mesh = vs._sparse_mesh
    monkeypatch.setattr(vs, "_solve_angle", solve)
    monkeypatch.setattr(vs, "_sparse_mesh", lambda p, refine=1.: None if refine != 1. else sparse_mesh(p))
    with pytest.warns(UserWarning, match="sparse"):
        row = vs.solve_viscous(points, 2., 1e6)
    assert row.details["internal_mesh"]["check_nodes"] is None
    assert "No second internal mesh is available" in row.reason


def test_clean_result_has_no_internal_mesh_details():
    row = vs.solve_viscous(AirfoilShape.naca("2412"), [0., 2.], 1e6)
    assert isinstance(row.details, list)
    assert all("internal_mesh" not in d for d in row.details)
    assert all("near_wake" in d for d in row.details)


def test_unusable_spline_keeps_the_input(monkeypatch):
    def no_nose(points):
        raise ValueError("Cannot locate the leading edge")

    monkeypatch.setattr(_conditioning, "AirfoilSpline", no_nose)
    assert _conditioning._sparse_mesh(_sparse()) is None


def test_keep_resolved_and_unsuitable_contours(monkeypatch):
    assert _conditioning._sparse_mesh(AirfoilShape.naca("0012", n_points=61).coords) is None
    assert _conditioning._sparse_mesh(AirfoilShape.naca("0012", n_points=15).coords) is None
    crossing = _sparse()
    crossing[10, 1] = -0.2
    assert _conditioning._sparse_mesh(crossing) is None
    # A spline overshoot can make a second crossing check necessary.
    checks = iter([None, (3, 8)])
    monkeypatch.setattr(_conditioning, "polygon_self_intersection", lambda points: next(checks))
    assert _conditioning._sparse_mesh(_sparse()) is None


def test_stored_reference_protects_sparse_flap_corners():
    shape = AirfoilShape(coords=_sparse()).with_flap(0.75, 5., hinge_treatment="none")
    with pytest.warns(UserWarning, match="did not converge"):
        row = vs.solve_viscous(shape, 2., 1e6, work_budget=1, return_solve_mesh=True)
    assert np.array_equal(row.coordinates, shape.coords)
    assert "sparse" not in row.reason


@pytest.mark.slow
def test_sparse_sweep_returns_input_stations_and_solve_loads():
    points = _sparse()
    _, stations, _ = _conditioning._sparse_mesh(points)
    samples = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    angles = [-2., 0., 4., 0.]
    with pytest.warns(UserWarning, match="sparse"):
        result = vs.solve_viscous([points], angles, 1e6)
    with pytest.warns(UserWarning, match="sparse"):
        fine = vs.solve_viscous(points, angles, 1e6, return_solve_mesh=True)
    assert result.converged.all() and fine.converged.all()
    for name in ("Cl", "Cd", "Cm", "Cl_circulation", "Cd_pressure", "Cd_friction", "transition_positions",
                 "separation_flags", "residual", "newton_iterations", "linear_solves", "newton_solves"):
        assert np.array_equal(getattr(result, name), getattr(fine, name))
    for i in range(len(angles)):
        assert np.array_equal(result.coordinates[i], points)
        for field in FIELDS:
            sampled = getattr(result, field)[i]
            values = getattr(fine, field)[i]
            assert sampled.shape == (len(points),)
            assert np.array_equal(sampled[[0, -1]], values[[0, -1]])
            assert np.isfinite(sampled).sum() >= len(points) - 2
            np.testing.assert_allclose(sampled, np.interp(samples, stations, values),
                                       rtol=1e-12, atol=1e-14, equal_nan=True)
        for key in fine.wake[i]:
            assert np.array_equal(result.wake[i][key], fine.wake[i][key])
    dense = vs.solve_viscous(AirfoilShape.naca("2412", n_points=161), angles, 1e6)
    assert dense.converged.all()
    for name, limit in (("Cl", 0.02), ("Cd", 0.001), ("Cm", 0.005)):
        np.testing.assert_allclose(getattr(result, name), getattr(dense, name), rtol=0., atol=limit)


@pytest.mark.parametrize("height_reference", ["pivot", "trailing_edge"])
def test_sparse_ground_placement_and_reference(height_reference, monkeypatch):
    shape = AirfoilShape(coords=_sparse())
    reference = shape.reference_geometry()
    points, _, _, pivot = vs.resolve_body(shape)
    observed = []
    prepare = vs.prepare_case

    def record(*args, **kwargs):
        observed.append((kwargs["reference"], kwargs["chord_ref"], kwargs["moment_ref"], kwargs["pivot"]))
        return prepare(*args, **kwargs)

    monkeypatch.setattr(vs, "prepare_case", record)
    with pytest.warns(UserWarning, match="sparse"):
        row = vs.solve_viscous(shape, 2., 1e6, height=0.5, height_reference=height_reference,
                               chord_ref=1.1, moment_ref=(0.3, 0.01))
    assert row.converged, row.reason
    assert observed and all(item == (reference, 1.1, (0.3, 0.01), pivot) for item in observed)
    placed = place_in_ground_effect([points], 2., 0.5, height_reference, pivot)[0]
    np.testing.assert_allclose(row.coordinates, placed, rtol=1e-12, atol=1e-14)


def test_input_station_can_touch_ground_between_solve_nodes():
    points = _sparse()
    nodes, _, samples = _conditioning._sparse_mesh(points)
    # Make the tangent at the lowest input point parallel to the ground.
    dx, dy = AirfoilSpline(points).derivative(samples[np.argmin(points[:, 1])])
    angle = np.degrees(np.arctan2(dy, dx))
    pivot = vs.resolve_body(points)[-1]
    placed = place_in_ground_effect([points, nodes], angle, 1., "pivot", pivot)
    heights = [1. - p[:, 1].min() for p in placed]
    assert heights[0] > heights[1]
    height = np.mean(heights)
    for opt, expected in ((False, points), (True, nodes)):
        with pytest.warns(UserWarning, match="sparse"), pytest.warns(UserWarning, match="touches the ground"):
            row = vs.solve_viscous(points, angle, 1e6, height=height, return_solve_mesh=opt)
        assert not row.converged and row.newton_iterations == 0
        assert "touches the ground" in row.reason
        assert np.array_equal(row.coordinates, expected)
        assert row.Cp.shape == (len(expected),) and np.isnan(row.Cp).all()


@pytest.mark.parametrize("options", [{"height": 0.01}, {"work_budget": 1}])
def test_sparse_failure_keeps_nan_distributions(options):
    points = _sparse()
    with pytest.warns(UserWarning, match="sparse"), pytest.warns(UserWarning, match="did not converge"):
        row = vs.solve_viscous(points, 2., 1e6, **options)
    assert not row.converged and np.isnan(row.Cl)
    assert "sparse" in row.reason
    assert np.array_equal(row.coordinates, points)
    for name in FIELDS:
        assert getattr(row, name).shape == (len(points),)
        assert np.isnan(getattr(row, name)).all()


def test_check_input_false_keeps_sparse_mesh():
    points = _sparse()
    with pytest.warns(UserWarning, match="did not converge"):
        row = vs.solve_viscous(points, 2., 1e6, check_input=False, return_solve_mesh=True, work_budget=1)
    assert "sparse" not in row.reason
    assert np.array_equal(row.coordinates, points)
    with pytest.raises(TypeError, match="return_solve_mesh"):
        vs.solve_viscous(points, 2., 1e6, return_solve_mesh="no")


@pytest.mark.parametrize("shape", [AirfoilShape.naca("4412"), AirfoilShape.naca("0012").repanel(120)])
def test_clean_dense_solve_is_bit_identical(shape):
    ref = vs.solve_viscous(shape, 2., 1e6, check_input=False)
    assert ref.converged
    for opt in (False, True):
        row = vs.solve_viscous(shape, 2., 1e6, return_solve_mesh=opt)
        for field in vs._FIELDS:
            if field == "wake":
                for key in ref.wake:
                    assert np.array_equal(row.wake[key], ref.wake[key], equal_nan=True)
            elif field == "reason":
                assert row.reason == ref.reason
            elif field in ("trip_diagnostics", "load_suitability"):
                np.testing.assert_equal(getattr(row, field), getattr(ref, field))
            else:
                assert np.array_equal(getattr(row, field), getattr(ref, field), equal_nan=True)
