"""Check body geometry, input, aircraft copies and body-free results."""

import copy
import dataclasses
import json

import numpy as np
import pytest
from scipy.special import ellipe

import ventorum as vt
from ventorum.aero.system import check_ground_clearance
from ventorum.bodies import SlenderBody, check_body_clearance, check_body_support, validate_body
from ventorum.core.errors import GroundStrikeError, InputError, ValidityError
from ventorum.geometry import lattice_cache
from ventorum.geometry.transform import rotation_matrix
from ventorum.utils.validation import LENGTH_LIMIT_M


def _float(**changes):
    values = dict(name="Float", x=[0, 2, 5], width=[0, 1, 0], height=[0, 0.6, 0])
    return SlenderBody(**(values | changes))


@pytest.mark.parametrize("changes", [
    {"name": ""}, {"name": 1}, {"x": [1]}, {"x": [[1, 2, 3]]}, {"x": [0, 0, 3]},
    {"x": [0, 4, 3]}, {"x": [0, np.inf, 3]}, {"width": [0, -1, 0]},
    {"width": [0, True, 0]}, {"height": [0, 1]}, {"height": [0, np.nan, 0]},
    {"height": [0, 0, 0]}, {"centerline_z": [1, 2]}, {"position": [0, 2]},
    {"position": [0, 2, np.nan]}, {"mirror_y": 1}, {"roll": np.inf}, {"pitch": True},
    {"yaw": 4.0}, {"separation_x": 0}, {"separation_x": 6}, {"separation_x": np.nan},
    {"x": [-LENGTH_LIMIT_M, 0, LENGTH_LIMIT_M]}, {"height": [0, 2 * LENGTH_LIMIT_M, 0]},
    {"position": [0, 0, 2 * LENGTH_LIMIT_M]}, {"profile": "unknown"}, {"profile": "spheroid"},
    {"width": [0, "1", 0]}, {"height": np.array([0, 1j, 0])},
])
def test_invalid_input(changes):
    with pytest.raises(InputError):
        _float(**changes)


def test_validation_after_an_edit():
    body = _float()
    validate_body(body)
    body.height[1] = -1
    with pytest.raises(InputError, match="height"):
        validate_body(body)
    with pytest.raises(InputError, match="height"):
        vt.aircraft_to_json(vt.Aircraft(bodies=[body]))
    with pytest.raises(InputError):
        validate_body(vt.LiftingSurface())


def test_area_slope_volume_and_drag_inputs():
    body = _float()
    area = np.pi * 0.5 * 0.3
    np.testing.assert_allclose(body.area([0, 1, 2, 5]), [0, area / 4, area, 0], rtol=1e-14)
    np.testing.assert_allclose(body.area_slope([1, 3]), [area / 2, -4 * area / 9], rtol=1e-14)
    assert body.volume() == pytest.approx(area * 5 / 3, rel=1e-14)
    assert body.base_area() == 0.0
    cylinder = SlenderBody(x=[1, 5], width=[1, 1], height=[0.6, 0.6])
    assert cylinder.length == 4
    assert cylinder.base_area() == pytest.approx(area, rel=1e-14)
    assert cylinder.fineness() == pytest.approx(4 / np.sqrt(0.6), rel=1e-14)
    assert cylinder.wetted_area() == pytest.approx(4 * 4 * 0.5 * ellipe(1 - 0.6**2), rel=1e-12)
    cone = SlenderBody(x=[0, 4], width=[0, 2], height=[0, 2])
    assert cone.wetted_area() == pytest.approx(np.pi * np.sqrt(17), rel=1e-12)
    assert cone.area(2) == pytest.approx(np.pi / 4, rel=1e-14)
    with pytest.raises(InputError):
        cone.area(5)
    with pytest.raises(InputError):
        cone.area(True)
    taper = SlenderBody(x=[0, 4], width=[1, 2], height=[2, 1])
    assert taper.fineness() == pytest.approx(4 / 1.5, rel=1e-14)


def test_replaced_station_arrays():
    body = _float()
    body.x = [1, 2, 4]
    body.width = [0, 2, 0]
    body.height = [0, 1, 0]
    body.separation_x = 3.0
    validate_body(body)
    assert body.fineness() == pytest.approx(3 / np.sqrt(2), rel=1e-14)
    assert body.volume() == pytest.approx(np.pi / 2, rel=1e-14)
    assert check_body_clearance(body, vt.GroundPlane([0, 0, 1], -1)) == pytest.approx(0.5, abs=1e-14)


def test_position_attitude_and_twin_bodies():
    right = _float(position=[1, 2, 3], centerline_z=[0, 0.02, 0.1], roll=0.1, pitch=0.2, yaw=0.05)
    left = right.mirrored()
    assert left.mirror_y and left.name != right.name
    expected = np.array([[0, 0, 0], [2, 0, 0.02], [5, 0, 0.1]]) @ rotation_matrix(0.1, 0.2, 0.05).T + [1, 2, 3]
    np.testing.assert_allclose(right.centers(), expected, rtol=1e-14)
    np.testing.assert_allclose(left.centers(), expected * [1, -1, 1], rtol=1e-14)
    np.testing.assert_array_equal(left.mirrored("R").centers(), right.centers())
    left.width[1] = 2
    assert right.width[1] == 1


def test_body_copy_and_json_round_trip():
    body = _float(position=[1, 0.5, 0.1], roll=0.2, pitch=0.01, yaw=-0.03,
                  centerline_z=[0, 0.02, 0], separation_x=3.5)
    ac = vt.Aircraft(bodies=[body, body.mirrored("Left")])
    ac.compute_reference_values()
    text = vt.aircraft_to_json(ac)
    data = json.loads(text)
    assert data["S_ref"] is None
    assert data["bodies"][1]["mirror_y"] is True
    assert data["bodies"][0]["separation_x"] == 3.5
    for other in (ac.clone(), copy.copy(ac), copy.deepcopy(ac), vt.aircraft_from_json(text)):
        assert vt.aircraft_to_json(other) == text
        assert other.bodies is not ac.bodies
        for original, new in zip(ac.bodies, other.bodies):
            for key in ("x", "width", "height", "position", "centerline_z"):
                assert not np.shares_memory(getattr(original, key), getattr(new, key))
            np.testing.assert_array_equal(original.centers(), new.centers())
    assert not vt.Aircraft().bodies


@pytest.mark.parametrize("data", [None, {}, [1], [{}], [{"x": [0, 2], "width": [0, 1], "height": [0, True]}]])
def test_bad_bodies_in_json(data):
    with pytest.raises(InputError):
        vt.aircraft_from_json(json.dumps({"surfaces": [], "bodies": data}))


def test_body_fingerprint_tracks_array_and_scalar_edits():
    ac = vt.Aircraft(bodies=[_float()])
    before = lattice_cache._fingerprint(ac.bodies)
    assert before == lattice_cache._fingerprint(ac.clone().bodies)
    ac.bodies[0].width[1] += 0.01
    changed = lattice_cache._fingerprint(ac.bodies)
    assert before != changed
    ac.bodies[0].separation_x = 3.5
    assert changed != lattice_cache._fingerprint(ac.bodies)


@pytest.mark.parametrize("method", ["fourier", "FOURIER"])
def test_fourier_still_refuses_bodies(method):
    ac = vt.Aircraft()
    check_body_support(ac, method)
    ac.bodies.append(_float())
    with pytest.raises(ValidityError, match=method):
        check_body_support(ac, method)


@pytest.mark.parametrize("method", ["panel3d", "3dp"])
def test_panel3d_body_support_release_rule(method):
    ac = vt.Aircraft()
    check_body_support(ac, method)
    # A body alone and a body clear of every lifting surface are accepted.
    check_body_support(vt.Aircraft(surfaces=[], bodies=[_float()]), method)
    check_body_support(vt.Aircraft(bodies=[_float(position=[0, 0, -2])]), method)
    # A lifting surface that touches or enters a body is a refused junction.
    with pytest.raises(ValidityError, match="junction") as exc:
        check_body_support(vt.Aircraft(bodies=[_float()]), method)
    assert "Float" in str(exc.value)
    assert "Wing" in str(exc.value)
    for supported in ("linear", "nonlinear", "vlm"):
        check_body_support(ac, supported)


def test_body_strike_when_wing_is_clear():
    body = _float(position=[0, 0, -0.2])
    plane = vt.GroundPlane([0, 0, 1], -0.5)
    lattice = vt.build_lattice(vt.Aircraft(), vt.SolverSettings(n_panels=6))
    assert check_ground_clearance(lattice, plane) > 0
    assert check_body_clearance(body, None) is None
    with pytest.raises(GroundStrikeError, match="Float"):
        check_body_clearance(body, plane)
    body.position[2] = 0
    assert check_body_clearance(body, plane) == pytest.approx(0.2, abs=1e-14)
    body.roll = np.pi / 2
    with pytest.raises(GroundStrikeError):
        check_body_clearance(body, vt.GroundPlane([0, 0, 1], -0.45))


@pytest.mark.parametrize("height", [-0.3, 0.0, 0.1])
def test_body_that_crosses_the_ground_gives_no_endless_bisection(height):
    # The centre line is below the plane, on it, and above it with the skin below it.
    from ventorum.bodies.lattice import _quadrature, bind_bodies
    from ventorum.gpu.pipeline import body_work_estimate

    body = _float()
    centres = np.zeros_like(body.x) if body.centerline_z is None else body.centerline_z
    plane = vt.GroundPlane([0, 0, 1], float(np.min(body.centers()[:, 2])) - height)
    if height <= 0:
        with pytest.raises(GroundStrikeError, match="Float"):
            _quadrature(body, None, centres, plane)
    with pytest.raises(GroundStrikeError, match="Float"):
        check_body_clearance(body, plane)
    # The work estimate counts only the cases that the solver accepts.
    ac = vt.Aircraft(bodies=[body])
    lattice = vt.build_lattice(ac, vt.SolverSettings(n_panels=6))
    bind_bodies(lattice, ac)
    clear = vt.GroundPlane([0, 0, 1], plane.offset - 2.0)
    conditions = [vt.FlightCondition()] * 2
    work = body_work_estimate(lattice, conditions[:1], "vlm", grounds=[clear])
    assert work > 0
    assert body_work_estimate(lattice, conditions[:1], "vlm", grounds=[plane]) == 0
    assert body_work_estimate(lattice, conditions, "vlm", grounds=[clear, plane]) == work


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_legacy_aircraft_and_empty_list_are_identical(solver):
    text = vt.aircraft_to_json(vt.Aircraft())
    assert "bodies" not in json.loads(text)
    legacy = vt.aircraft_from_json(text)
    assert legacy.bodies == []
    explicit = vt.Aircraft(bodies=[])
    assert vt.aircraft_to_json(explicit) == text
    settings = vt.SolverSettings(solver_type=solver, n_panels=8, n_chord=2 if solver == "vlm" else 1)
    a, b = [vt.analyze(ac, vt.FlightCondition(alpha=0.06, beta=0.01), settings) for ac in (legacy, explicit)]
    assert a.totals.trust is not None
    assert a.totals == b.totals
    assert len(a.spanwise) == len(b.spanwise) > 0
    for left, right in zip(a.spanwise, b.spanwise):
        for field in dataclasses.fields(left):
            assert np.array_equal(getattr(left, field.name), getattr(right, field.name))
