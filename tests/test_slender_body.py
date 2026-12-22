"""Check isolated bodies against the analytical limits of Munk, Lamb and Spreiter."""

from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum.bodies import (
    SlenderBody,
    check_body_clearance,
    interference_factors,
    isolated_loads,
    lamb_factor,
    line_velocity,
)
from ventorum.core.errors import GroundStrikeError, InputError
from ventorum.reference.analytic3d import prolate_spheroid_coefficients


def _loads(body, *, ref=None, **condition):
    return isolated_loads(body, vt.FlightCondition(**condition), S_ref=13, b_ref=9, c_ref=1.5, ref_point=ref)


def _factor(body):
    """Return the finite-length factor k2 - k1 [-]. All profiles use it, so each slender limit below has it."""
    return lamb_factor(body.fineness())


@pytest.mark.parametrize("f", [4, 6, 8, 12, 20])
def test_closed_spheroid(f):
    radius = 0.4
    a = radius * f
    body = SlenderBody(x=[-a, 0, a], width=[0, 2 * radius, 0], height=[0, 2 * radius, 0], profile="spheroid")
    volume = 4 * np.pi * a * radius**2 / 3
    assert body.volume() == pytest.approx(volume, rel=1e-14)
    assert body.area(-a / 2) == pytest.approx(0.75 * np.pi * radius**2, rel=1e-14)
    assert body.area_slope(a / 2) == pytest.approx(-np.pi * radius**2 / a, rel=1e-14)
    axial, transverse, _ = prolate_spheroid_coefficients(a, radius)
    factor = transverse / (2 - transverse) - axial / (2 - axial)
    assert lamb_factor(f) == pytest.approx(factor, rel=1e-12)
    slope = 2 * factor * volume / (13 * 1.5)
    for angle in [-0.08, 0.01, 0.1]:
        result = _loads(body, alpha=angle, beta=angle)
        assert result.CL == result.CY == 0
        assert result.Cm / angle == pytest.approx(slope, rel=1e-12)
        assert result.Cn / angle == pytest.approx(-slope * 1.5 / 9, rel=1e-12)
        shifted = _loads(body, alpha=angle, beta=angle, ref=[1, 2, -3])
        assert shifted.Cm == pytest.approx(result.Cm, rel=1e-12, abs=1e-14)
        assert shifted.Cn == pytest.approx(result.Cn, rel=1e-12, abs=1e-14)


def _rounded(radius, length, nose, tail, intervals=12):
    """Return a round cylinder with an elliptic nose and an elliptic tail of the given lengths [m]."""
    angle = np.linspace(0, np.pi / 2, intervals + 1)
    x = np.concatenate((nose * (1 - np.cos(angle)), length - tail + tail * np.sin(angle)))
    size = 2 * radius * np.concatenate((np.sin(angle), np.cos(angle)))
    size[-1] = 0
    keep = np.append(True, np.diff(x) > 1e-9)
    return SlenderBody(x[keep], size[keep], size[keep])


@pytest.mark.parametrize("radius,length,nose,tail", [(0.5, 8, 1, 3), (0.9, 8, 1.5, 3), (0.9, 9, 6, 3), (0.5, 8, 4, 4)])
def test_finite_length_factor_of_a_linear_profile(radius, length, nose, tail):
    """The factor at the body fineness holds for bodies that are not spheroids.

    The 3D panel solver has no slender-body assumption. The slender limit
    (factor one) is 10 to 30 % above its moment, the factor within 5 %.
    """
    body = _rounded(radius, length, nose, tail)
    result = _loads(body, alpha=0.03)
    square = np.sum(np.diff(body.x) * (body.width[1:]**2 + body.width[1:] * body.width[:-1] + body.width[:-1]**2)) / 3
    slender = np.pi / 2 * square * 0.03 / (13 * 1.5)
    assert result.CL == 0 and result.Cm == pytest.approx(slender * _factor(body), rel=1e-12)
    aircraft = vt.Aircraft(surfaces=[], bodies=[body], S_ref=13, b_ref=9, c_ref=1.5)
    settings = vt.SolverSettings(solver_type="panel3d", panel_body_n_rings=16, panel_body_n_circ=24)
    panel = vt.analyze(aircraft, vt.FlightCondition(alpha=0.03), settings).totals.Cm
    assert abs(result.Cm / panel - 1) < 0.055 and slender / panel > 1.09


def test_linear_profile_tends_to_the_spheroid():
    spheroid = SlenderBody([0, 3, 6], [0, 1, 0], [0, 1, 0], profile="spheroid")
    linear = _rounded(0.5, 6, 3, 3, intervals=60)
    for changes in ({}, {"separation_x": 4.0}):
        a, b = (_loads(replace(body, **changes), alpha=0.04, beta=0.02, q=0.1) for body in (spheroid, linear))
        for key in ("CL", "CY", "Cm", "Cn"):
            assert getattr(b, key) == pytest.approx(getattr(a, key), rel=1e-3, abs=1e-12)


def test_factor_changes_sign_for_a_body_that_is_wider_than_long():
    """An oblate spheroid has more apparent mass along its axis. The moment turns its edge into the stream."""
    for length, sign in ((1.02, 1), (0.98, -1), (0.5, -1)):
        moment = _loads(_rounded(0.5, length, length / 2, length / 2), alpha=0.03).Cm
        assert np.sign(moment) == sign
    assert abs(_loads(_rounded(0.5, 1, 0.5, 0.5), alpha=0.03).Cm) < 1e-15


def test_spheroid_geometry_and_limits():
    assert abs(lamb_factor(1)) < 1e-14
    assert lamb_factor(1e8) == pytest.approx(1, rel=1e-12)
    with pytest.raises(InputError):
        lamb_factor(0)
    body = SlenderBody(x=[0, 3, 6], width=[0, 2, 0], height=[0, 2, 0], profile="spheroid")
    assert vt.aircraft_from_json(vt.aircraft_to_json(vt.Aircraft(bodies=[body]))).bodies[0].profile == "spheroid"
    e = np.sqrt(1 - 1 / 9)
    assert body.wetted_area() == pytest.approx(2 * np.pi * (1 + 3 * np.arcsin(e) / e), rel=1e-12)
    n = np.array([0.6, 0, 0.8])
    clearance = 3 * n[0] + 2 - np.hypot(3 * n[0], n[2])
    assert check_body_clearance(body, vt.GroundPlane(n, -2)) == pytest.approx(clearance, rel=1e-12)
    with pytest.raises(GroundStrikeError):
        check_body_clearance(body, vt.GroundPlane(n, -0.1))


def test_spheroid_loads_are_continuous_at_the_tail():
    body = SlenderBody(x=[0, 2, 4], width=[0, 2, 0], height=[0, 2, 0], profile="spheroid")
    complete = _loads(body, alpha=0.1, beta=0.05, ref=[2, 0, 0])
    for station in (4.0, np.nextafter(4.0, 0.0)):
        body.separation_x = station
        cut = _loads(body, alpha=0.1, beta=0.05, ref=[2, 0, 0])
        np.testing.assert_allclose([cut.CL, cut.CY, cut.Cm, cut.Cn],
                                   [complete.CL, complete.CY, complete.Cm, complete.Cn],
                                   rtol=1e-12, atol=1e-14)


def test_pitched_cone_force_in_wind_axes():
    pitch, alpha, beta = np.radians([15.0, 10.0, 5.0])
    body = SlenderBody(x=[0, 2], width=[0, 1], height=[0, 1], pitch=pitch)
    result = _loads(body, alpha=alpha, beta=beta)
    # Resolve the two transverse loads from the cone frame to wind axes.
    incidence = alpha + pitch
    scale = 2 * np.pi * 0.25 / 13 * _factor(body)
    assert result.CL == pytest.approx(scale * incidence * np.cos(incidence), rel=1e-12)
    side = incidence * np.sin(incidence) * np.sin(beta) - beta * np.cos(beta)
    assert result.CY == pytest.approx(scale * side, rel=1e-12)


def test_cone_and_cut_off_afterbody():
    body = SlenderBody(x=[0, 6], width=[0, 1], height=[0, 1], position=[2, 0, 0])
    alpha, beta = 0.04, 0.03
    result = _loads(body, alpha=alpha, beta=beta, ref=[2, 0, 0])
    fc = vt.FlightCondition(alpha=alpha, beta=beta)
    scale = 0.5 * fc.rho * fc.V_inf**2 * 13
    _, cy, cz = result.force / scale
    assert cz == pytest.approx(2 * np.pi * 0.25 * 0.04 / 13 * _factor(body), rel=1e-12)
    assert cy == pytest.approx(-2 * np.pi * 0.25 * 0.03 / 13 * _factor(body), rel=1e-12)
    assert result.CL == pytest.approx(cz * np.cos(alpha), rel=1e-12)
    assert result.CY == pytest.approx(cy * np.cos(beta) + cz * np.sin(alpha) * np.sin(beta), rel=1e-12)
    assert -1.5 * result.Cm / cz == pytest.approx(2 * 6 / 3, rel=1e-12)
    assert -9 * result.Cn / cy == pytest.approx(2 * 6 / 3, rel=1e-12)
    aft = _loads(body, alpha=0.04, ref=[6, 0, 0])
    assert abs(aft.Cm) < 1e-14
    closed = SlenderBody(x=[0, 6, 9], width=[0, 1, 0], height=[0, 1, 0])
    assert _loads(closed, alpha=0.04).CL == 0.0
    closed.separation_x = 3
    cut = _loads(closed, alpha=0.04)
    # Each body has the factor of its own complete length.
    assert cut.CL / _factor(closed) == pytest.approx(result.CL / _factor(body) / 4, rel=1e-12)
    assert -1.5 * cut.Cm / (cut.force[2] / scale) == pytest.approx(2, rel=1e-12)
    assert closed.base_area() == 0.0


def test_truncated_spheroid_uses_effective_base_and_partial_volume():
    # The equator is the effective base. The volume ahead of it is 2 a S_b / 3.
    body = SlenderBody(x=[0, 3, 6], width=[0, 1, 0], height=[0, 1, 0], profile="spheroid", separation_x=3)
    fc = vt.FlightCondition(alpha=0.04, V_inf=25, rho=1.1)
    result = isolated_loads(body, fc, S_ref=7, b_ref=4, c_ref=2)
    axial, transverse, _ = prolate_spheroid_coefficients(3, 0.5)
    factor = transverse / (2 - transverse) - axial / (2 - axial)
    lift = factor * fc.rho * fc.V_inf**2 * fc.alpha * np.pi / 4
    np.testing.assert_allclose(result.force, [0, 0, lift], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(result.moment, [0, -lift, 0], rtol=1e-12, atol=1e-14)
    assert body.base_area() == 0


def test_replaced_stations_with_effective_base():
    body = SlenderBody(x=[0, 4], width=[0, 1], height=[0, 1], separation_x=3.0)
    body.x = [0, 6]
    result = _loads(body, alpha=0.04)
    assert result.CL == pytest.approx(2 * np.pi * 0.25**2 * 0.04 * np.cos(0.04) / 13 * _factor(body), rel=1e-12)


def test_elliptic_added_mass_rates_and_camber():
    body = SlenderBody(x=[0, 6], width=[0, 1.2], height=[0, 0.6], centerline_z=[0, 0.06])
    alpha, beta = 0.05, 0.03
    q, r, speed = 0.12, -0.04, 40
    result = _loads(body, alpha=alpha, beta=beta, q=q, r=r, V_inf=speed)
    vertical, lateral = 2 * np.pi * np.array([0.6**2, 0.3**2]) / 13 * _factor(body)
    cz = vertical * (alpha - 0.01 + 6 * q / speed)
    cy = lateral * (-beta + 6 * r / speed)
    assert result.CL == pytest.approx(cz * np.cos(alpha), rel=1e-12)
    assert result.CY == pytest.approx(cy * np.cos(beta) + cz * np.sin(alpha) * np.sin(beta), rel=1e-12)
    # For a cone A(x) varies as x^2. The first moment of d(x A) is 3 L^2 A_b / 4.
    assert result.Cm == pytest.approx(-vertical * (4 * (alpha - 0.01) + 27 * q / speed) / 1.5, rel=1e-12)
    assert result.Cn == pytest.approx(-lateral * (-4 * beta + 27 * r / speed) / 9, rel=1e-12)


def test_closed_elliptic_body_has_multhopp_moment_and_no_lift():
    body = SlenderBody(x=[0, 2, 7, 9], width=[0, 1, 1, 0], height=[0, 0.5, 0.5, 0])
    result = _loads(body, alpha=0.05, beta=0.05)
    assert result.CL == result.CY == 0
    integral = (5 + 4 / 3) * _factor(body)  # Integral of the square of the width [m^3], with the factor.
    assert result.Cm == pytest.approx(np.pi * integral * 0.05 / (2 * 13 * 1.5), rel=1e-12)
    assert result.Cn == pytest.approx(-np.pi * integral * 0.25 * 0.05 / (2 * 13 * 9), rel=1e-12)


def test_body_attitude_and_mirrored_loads():
    right = SlenderBody(x=[0, 4], width=[0, 1], height=[0, 0.5], position=[0, 2, 0], pitch=0.02, yaw=0.01)
    a = _loads(right, alpha=0)
    b = _loads(right.mirrored(), alpha=0)
    assert a.CL > 0 and a.CY > 0 and a.Cl < 0
    np.testing.assert_allclose([a.CL, a.CY, a.Cl, a.Cm, a.Cn], [b.CL, -b.CY, -b.Cl, b.Cm, -b.Cn], rtol=1e-12, atol=1e-14)
    rolled = SlenderBody(x=[0, 4], width=[0, 1], height=[0, 0.5], roll=np.pi / 2)
    c = _loads(rolled, alpha=0.03)
    assert c.CL == pytest.approx(2 * np.pi * 0.25**2 * 0.03 * np.cos(0.03) / 13 * _factor(rolled), rel=1e-12)
    assert abs(c.CY) < 1e-14


def test_interference_identity_and_limits():
    for t in np.linspace(0, 1, 1001, endpoint=False):
        wing, body = interference_factors(t)
        assert abs(wing + body - (1 + t)**2) < 1e-14
        assert 1 <= wing <= 2 and 0 <= body <= 2
    t = 0.5
    wing, body = interference_factors(t)
    expected = 2 * ((1 + t**2)**2 * np.arctan(t) + t * (1 - t**2) - np.pi * t**2) / (np.pi * (1 - t)**2)
    assert body == pytest.approx(expected, rel=1e-12)
    t = 0.75
    expected = (np.pi * (1 + t**4) - 2 * (1 + t**2)**2 * np.arctan(t) - 2 * t * (1 - t**2)) / (np.pi * (1 - t)**2)
    assert interference_factors(t)[0] == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(interference_factors(1e-15), [1, 0], atol=1e-14, rtol=0)
    np.testing.assert_allclose(interference_factors(np.nextafter(1.0, 0.0)), [2, 2], atol=1e-14, rtol=0)
    for bad in (-0.01, 1, np.inf):
        with pytest.raises(InputError):
            interference_factors(bad)


def test_long_cylinder_upwash_and_image():
    radius, speed, alpha = 0.5, 50, 0.04
    x = np.linspace(-50, 50, 2001)
    points = np.zeros((x.size - 1, 3))
    points[:, 0] = 0.5 * (x[1:] + x[:-1])
    doublets = np.zeros_like(points)
    doublets[:, 2] = 2 * np.pi * radius**2 * speed * alpha * np.diff(x)
    y = np.array([-1.5, 0.6, 1.2])
    targets = np.column_stack((np.zeros_like(y), y, np.zeros_like(y)))
    u = line_velocity(targets, points, np.zeros(len(points)), doublets)
    np.testing.assert_allclose(u[:, 2], speed * alpha * radius**2 / y**2, rtol=0.01)
    h = 3.0
    ground = vt.GroundPlane([0, 0, 1], -h)
    image = line_velocity([[0, 0, 0]], ground.reflect_points(points), np.zeros(len(points)), ground.reflect_directions(doublets))
    assert image[0, 2] == pytest.approx(speed * alpha * radius**2 / (4 * h**2), rel=0.01)


def test_sources_and_doublets_on_a_tilted_ground():
    points = np.array([[0.2, -0.1, 0.3], [1.3, 0.1, 0.0]])
    sources = np.array([1.2, -1.2])
    dipoles = np.array([[0.2, -0.1, 0.7], [0.1, -0.3, 0.1]])
    plane = vt.GroundPlane(vt.ground_normal(0.13, -0.07, 0.3), -1.2)
    x = np.array([[0, 0, 0], [0.5, -0.2, 0.1], [1.0, 0.3, 0]])
    targets = 0.5 * (x + plane.reflect_points(x))
    real = line_velocity(targets, points, sources, dipoles)
    image = line_velocity(targets, plane.reflect_points(points), sources, plane.reflect_directions(dipoles))
    assert np.max(np.abs((real + image) @ plane.normal)) < 1e-13
    np.testing.assert_allclose(line_velocity([[0, 2, 0]], [[0, 0, 0]], [1], [[0, 0, 0]]),
                               [[0, 1 / (16 * np.pi), 0]], rtol=1e-14)
    with pytest.raises(InputError):
        line_velocity(points, points, sources, dipoles)


def test_newman_image_source_suction_and_far_field():
    # A closed double cone. Each source carries V times the change of area [m^3/s].
    stations = np.linspace(-2, 2, 65)
    area = np.pi * (0.2 * (1 - np.abs(stations) / 2))**2
    points = np.zeros((len(area) - 1, 3))
    points[:, 0] = (stations[:-1] + stations[1:]) / 2
    rho, speed = 1.2, 30
    sources = speed * np.diff(area)

    def suction(h):
        plane = vt.GroundPlane([0, 0, 1], -h)
        velocity = line_velocity(points, plane.reflect_points(points), sources, np.zeros_like(points))
        return -rho * sources @ velocity[:, 2]

    assert suction(1) < 0
    assert suction(400) < 0
    assert abs(suction(400)) < 1e-6
    assert suction(400) / suction(800) == pytest.approx(16, rel=1e-4)
