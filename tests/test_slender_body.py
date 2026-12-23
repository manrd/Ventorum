"""Check isolated bodies against the analytical limits of Munk, Lamb and Spreiter."""

from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.system import freestream_direction, rotation_velocity
from ventorum.bodies import (
    SlenderBody,
    check_body_clearance,
    interference_factors,
    isolated_loads,
    lamb_factor,
    line_velocity,
)
from ventorum.core.errors import GroundStrikeError, InputError
from ventorum.reference.analytic3d import ellipsoid_coefficients, prolate_spheroid_coefficients


def _loads(body, *, ref=None, **condition):
    return isolated_loads(body, vt.FlightCondition(**condition), S_ref=13, b_ref=9, c_ref=1.5, ref_point=ref)


def _factor(body):
    """Return the finite-length factor k2 - k1 [-] of a round body. It acts on the couple about the middle of the body."""
    return lamb_factor(body.fineness())


def _elliptic_factors(body):
    """Return the couple of an ellipsoid divided by its slender limit, in pitch and in yaw [-].

    The ellipsoid has the length and the largest width and height of the body.
    """
    a, b, c = body.length / 2, body.width.max() / 2, body.height.max() / 2
    k1, ky, kz = (k / (2 - k) for k in ellipsoid_coefficients(a, b, c))
    return (kz - k1) * c / b, (ky - k1) * b / c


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


def _ellipsoid(length, width, height, **changes):
    """Return an ellipsoid [m] with straight lines between 61 stations."""
    angle = np.linspace(0, np.pi, 61)
    size = np.sin(angle)
    size[[0, -1]] = 0
    return SlenderBody(-length / 2 * np.cos(angle), width * size, height * size, **changes)


@pytest.mark.parametrize("width, height", [(1.0, 1.0), (1.0, 0.6), (1.5, 2.25), (2.0, 0.8), (0.3, 1.8)])
def test_ellipsoid_moments_are_exact(width, height):
    """The pitching and the yawing moment have the closed form of H. Lamb (1932), article 114."""
    k1, ky, kz = (k / (2 - k) for k in ellipsoid_coefficients(4, width / 2, height / 2))
    for body in (_ellipsoid(8, width, height), _ellipsoid(8, height, width, roll=np.pi / 2)):
        pitch, yaw = _loads(body, alpha=0.04, ref=[1, 2, 3]), _loads(body, alpha=0, beta=0.03, ref=[1, 2, 3])
        assert not pitch.force.any() and not yaw.force.any()
        volume = body.volume()
        assert volume == pytest.approx(np.pi / 6 * 8 * width * height, rel=1e-3)
        assert pitch.Cm == pytest.approx(2 * (kz - k1) * volume * 0.04 / (13 * 1.5), rel=1e-12)
        assert yaw.Cn == pytest.approx(-2 * (ky - k1) * volume * 0.03 / (13 * 9), rel=1e-12)


@pytest.mark.parametrize("height, tail", [(0.6, 0.6), (1.0, 0.4), (0.4, 1.0)])
def test_elliptic_sections_against_the_panel_method(height, tail):
    """A body with a constant or a changing section shape: both moments are within 10 % of the 3D panel solver.

    The width is 1 m, and the height changes from the nose to the tail. The
    square of the width sets the moment in pitch, and the square of the
    height the moment in yaw. The section area does not: with a changing
    shape, a moment from the area is more than 25 % wrong.
    """
    angle = np.linspace(0, np.pi / 2, 9)
    x = np.concatenate((2 - 2 * np.cos(angle), [3, 4, 5], 6 + 2 * np.sin(angle)))
    size = np.concatenate((np.sin(angle), np.ones(3), np.cos(angle)))
    size[-1] = 0
    body = SlenderBody(x, size, size * np.interp(x, [2, 6], [height, tail]))
    aircraft = vt.Aircraft(surfaces=[], bodies=[body], S_ref=13, b_ref=9, c_ref=1.5)
    settings = vt.SolverSettings(solver_type="panel3d", panel_body_n_rings=12, panel_body_n_circ=32, use_symmetry=False)
    condition = dict(alpha=0.02, beta=0.02)
    panel, actual = vt.analyze(aircraft, vt.FlightCondition(**condition), settings).totals, _loads(body, **condition)
    limit = 0.03 if height == tail else 0.1
    assert actual.Cm == pytest.approx(panel.Cm, rel=limit) and actual.Cn == pytest.approx(panel.Cn, rel=limit)
    k1, ky, kz = (k / (2 - k) for k in ellipsoid_coefficients(4, 0.5, max(height, tail) / 2))
    area = 2 * body.volume() * 0.02 / 13 * np.array([(kz - k1) / 1.5, (k1 - ky) / 9])
    if height != tail:
        assert np.all(np.abs(area / [panel.Cm, panel.Cn] - 1) > 0.25)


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
    scale = 2 * np.pi * 0.25 / 13
    assert result.CL == pytest.approx(scale * incidence * np.cos(incidence), rel=1e-12)
    side = incidence * np.sin(incidence) * np.sin(beta) - beta * np.cos(beta)
    assert result.CY == pytest.approx(scale * side, rel=1e-12)


def test_cone_and_cut_off_afterbody():
    """The lift at an open end is the slender limit. The finite length changes the couple about the middle only."""
    body = SlenderBody(x=[0, 6], width=[0, 1], height=[0, 1], position=[2, 0, 0])
    alpha, beta = 0.04, 0.03
    result = _loads(body, alpha=alpha, beta=beta, ref=[2, 0, 0])
    fc = vt.FlightCondition(alpha=alpha, beta=beta)
    scale = 0.5 * fc.rho * fc.V_inf**2 * 13
    _, cy, cz = result.force / scale
    assert cz == pytest.approx(2 * np.pi * 0.25 * 0.04 / 13, rel=1e-12)
    assert cy == pytest.approx(-2 * np.pi * 0.25 * 0.03 / 13, rel=1e-12)
    assert result.CL == pytest.approx(cz * np.cos(alpha), rel=1e-12)
    assert result.CY == pytest.approx(cy * np.cos(beta) + cz * np.sin(alpha) * np.sin(beta), rel=1e-12)
    # The slender centre of pressure is 2 L / 3 aft of the apex. This is 1 m aft of the middle of the body.
    centre = 3 + _factor(body)
    assert -1.5 * result.Cm / cz == pytest.approx(centre, rel=1e-12)
    assert -9 * result.Cn / cy == pytest.approx(centre, rel=1e-12)
    aft = _loads(body, alpha=0.04, ref=[2 + centre, 0, 0])
    assert abs(aft.Cm) < 1e-14
    closed = SlenderBody(x=[0, 6, 9], width=[0, 1, 0], height=[0, 1, 0])
    assert _loads(closed, alpha=0.04).CL == 0.0
    closed.separation_x = 3
    cut = _loads(closed, alpha=0.04)
    # The area at the separation station gives the lift. The slender centre of pressure is 2 m aft of
    # the apex, 2.5 m ahead of the middle of the complete body. The complete length sets the factor.
    assert cut.CL == pytest.approx(result.CL / 4, rel=1e-12)
    assert -1.5 * cut.Cm / (cut.force[2] / scale) == pytest.approx(4.5 - 2.5 * _factor(closed), rel=1e-12)
    assert closed.base_area() == 0.0


@pytest.mark.parametrize("attitude", [{}, dict(roll=0.3, pitch=0.02, yaw=-0.03, position=[0.4, 1, 0.2], mirror_y=True)])
def test_force_of_an_open_end_moves_to_the_reference_point(attitude):
    """The moment is the couple about the middle of the body with the finite-length factor, plus the moment of the force.

    Sum the slender load in small steps along a body with a bent centre
    line, with body rates. The middle is the centre of the section at half
    the length.
    """
    condition = vt.FlightCondition(alpha=0.05, beta=-0.03, p=0.1, q=0.2, r=-0.1)
    body = SlenderBody([-1, 1, 5, 7], [0, 1, 1, 0.5], [0, 1, 1, 0.5], centerline_z=[0, 0, 0.2, 0.1], **attitude)
    origin, axes = body._frame()
    middle, reference = origin + axes @ [3, 0, 0.1], np.array([0.5, -0.4, 0.3])
    stream = freestream_direction(condition.alpha, condition.beta) @ axes
    force, couple, before = np.zeros(3), np.zeros(3), np.zeros(3)
    for k, slope in enumerate(np.diff(body.centerline_z) / np.diff(body.x)):
        x = np.linspace(body.x[k], body.x[k + 1], 4001)
        points = origin + np.outer(x, axes[:, 0]) + np.outer(np.interp(x, body.x, body.centerline_z), axes[:, 2])
        flow = np.array([np.arcsin(stream[1]), np.arctan2(stream[2], stream[0]) - slope])
        flow = flow + rotation_velocity(condition, points - reference) @ axes[:, 1:] / condition.V_inf
        momentum = condition.rho * condition.V_inf**2 * (body.area(x)[:, None] * flow) @ axes[:, 1:].T
        # The first step is the change of the slope at the joint.
        steps = np.diff(momentum, axis=0, prepend=before[None])
        arms = np.vstack((points[:1], (points[1:] + points[:-1]) / 2)) - middle
        force, couple, before = force + steps.sum(axis=0), couple + np.cross(arms, steps).sum(axis=0), momentum[-1]
    result = isolated_loads(body, condition, S_ref=13, b_ref=9, c_ref=1.5, ref_point=reference)
    np.testing.assert_allclose(result.force, force, rtol=1e-10)
    expected = _factor(body) * couple + np.cross(middle - reference, force)
    np.testing.assert_allclose(result.moment, expected, rtol=0, atol=1e-7 * np.max(np.abs(couple)))


def test_end_of_a_body_can_be_an_edge():
    """A flat tail has a force without a section area. It is the limit of a thin open end."""
    alpha, beta = 0.04, 0.03
    loads = []
    for height in (0, 1e-9, 1e-6):
        body = SlenderBody([0, 2, 6, 8], [0, 1, 1, 0.6], [0, 1, 1, height])
        loads.append(_loads(body, alpha=alpha, beta=beta, ref=[1, 0, 0]))
        assert body.base_area() == pytest.approx(np.pi / 4 * 0.6 * height, rel=1e-12)
    # The lift of a slender wing with the trailing-edge span 0.6 m (R. T. Jones, NACA Report 835).
    assert loads[0].CL == pytest.approx(2 * np.pi * 0.3**2 * alpha * np.cos(alpha) / 13, rel=1e-12)
    for key in ("CL", "CY", "Cm", "Cn"):
        assert getattr(loads[1], key) == pytest.approx(getattr(loads[0], key), rel=1e-8)
        assert getattr(loads[2], key) == pytest.approx(getattr(loads[0], key), rel=1e-5)


#: Sizes [m] of a front face: round, elliptic, a horizontal edge and a vertical edge.
_FRONTS = [(0.6, 0.6), (0.5, 0.3), (0.6, 0.0), (0.0, 0.5)]


@pytest.mark.parametrize("front", _FRONTS)
@pytest.mark.parametrize("tail, stop", [((0.4, 0.4), None), ((0.0, 0.0), None), ((0.0, 0.0), 6.5)])
def test_solid_front_face_has_no_momentum_ahead_of_it(front, tail, stop):
    """The force is the flux at the end of the body only, and a blunt front is the limit of a very short pointed nose."""
    width, height = ([a, 1, 1, b] for a, b in zip(front, tail))
    options = dict(centerline_z=[0.05, 0, 0, 0.1], position=[0.4, 1, 0.2], roll=0.3, pitch=0.02, yaw=-0.03, separation_x=stop)
    body = SlenderBody([-1, 1, 5, 7], width, height, **options)
    condition = dict(alpha=0.05, beta=-0.03, p=0.1, q=0.2, r=-0.1, ref=[0.5, -0.4, 0.3])
    blunt, step = _loads(body, **condition), 1e-7
    options["centerline_z"] = [0.05, *options["centerline_z"]]
    pointed = _loads(SlenderBody([-1 - step, -1, 1, 5, 7], [0, *width], [0, *height], **options), **condition)
    np.testing.assert_allclose(blunt.force, pointed.force, rtol=1e-12, atol=1e-12 * np.max(np.abs(pointed.moment)))
    np.testing.assert_allclose(blunt.moment, pointed.moment, rtol=0, atol=1e-6 * np.max(np.abs(pointed.moment)))
    if stop is None and not any(tail):
        assert not blunt.force.any()
    # Without attitude, camber and rates, the lift is the slender limit of the end section.
    plain = SlenderBody([-1, 1, 5, 7], width, height, separation_x=stop)
    end = np.interp(7 if stop is None else stop, plain.x, plain.width)
    assert _loads(plain, alpha=0.04).CL == pytest.approx(np.pi / 2 * end**2 * 0.04 * np.cos(0.04) / 13, rel=1e-12)


def test_flat_faced_cylinder_has_its_lift_at_the_front_face():
    """All of the added mass starts to move at the front face, so the slender lift acts there, 3 m ahead of the middle."""
    body = SlenderBody([0, 6], [1, 1], [1, 1])
    result, lift = _loads(body, alpha=0.04), 2 * np.pi * 0.25 * 0.04 / 13
    assert result.CL == pytest.approx(lift * np.cos(0.04), rel=1e-12)
    assert result.Cm == pytest.approx((3 * _factor(body) - 3) * lift / 1.5, rel=1e-12)


def test_truncated_spheroid_uses_effective_base_and_partial_volume():
    # The equator is the effective base. The volume ahead of it is 2 a S_b / 3 = 2 S_b. The middle of the
    # body is at the equator, so the slender couple about it is 2 m times the lift.
    body = SlenderBody(x=[0, 3, 6], width=[0, 1, 0], height=[0, 1, 0], profile="spheroid", separation_x=3)
    fc = vt.FlightCondition(alpha=0.04, V_inf=25, rho=1.1)
    result = isolated_loads(body, fc, S_ref=7, b_ref=4, c_ref=2)
    axial, transverse, _ = prolate_spheroid_coefficients(3, 0.5)
    factor = transverse / (2 - transverse) - axial / (2 - axial)
    lift = fc.rho * fc.V_inf**2 * fc.alpha * np.pi / 4
    np.testing.assert_allclose(result.force, [0, 0, lift], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(result.moment, [0, (2 * factor - 3) * lift, 0], rtol=1e-12, atol=1e-14)
    assert body.base_area() == 0


def test_replaced_stations_with_effective_base():
    body = SlenderBody(x=[0, 4], width=[0, 1], height=[0, 1], separation_x=3.0)
    body.x = [0, 6]
    result = _loads(body, alpha=0.04)
    assert result.CL == pytest.approx(2 * np.pi * 0.25**2 * 0.04 * np.cos(0.04) / 13, rel=1e-12)


def test_elliptic_added_mass_rates_and_camber():
    body = SlenderBody(x=[0, 6], width=[0, 1.2], height=[0, 0.6], centerline_z=[0, 0.06])
    alpha, beta = 0.05, 0.03
    q, r, speed = 0.12, -0.04, 40
    result = _loads(body, alpha=alpha, beta=beta, q=q, r=r, V_inf=speed)
    vertical, lateral = 2 * np.pi * np.array([0.6**2, 0.3**2]) / 13
    pitch, yaw = _elliptic_factors(body)
    cz = vertical * (alpha - 0.01 + 6 * q / speed)
    cy = lateral * (-beta + 6 * r / speed)
    assert result.CL == pytest.approx(cz * np.cos(alpha), rel=1e-12)
    assert result.CY == pytest.approx(cy * np.cos(beta) + cz * np.sin(alpha) * np.sin(beta), rel=1e-12)
    # For a cone A(x) varies as x^2. Divided by the area of the base, the first moment of the slender load
    # about the apex is 2 L / 3 = 4 m for a constant flow, and 3 L^2 / 4 = 27 m^2 for a rate about the apex.
    # About the middle, 3 m aft of the apex, the moments are 4 - 3 = 1 m and 27 - 3 * 6 = 9 m^2.
    assert result.Cm == pytest.approx(-(vertical * pitch * (alpha - 0.01 + 9 * q / speed) + 3 * cz) / 1.5, rel=1e-12)
    assert result.Cn == pytest.approx(-(lateral * yaw * (-beta + 9 * r / speed) + 3 * cy) / 9, rel=1e-12)
    # The centres of the sections are on a line with the slope 0.01 through the origin, also at the middle.
    assert result.Cl == pytest.approx(-0.01 * result.Cn, rel=1e-12)


def test_closed_elliptic_body_has_multhopp_moment_and_no_lift():
    body = SlenderBody(x=[0, 2, 7, 9], width=[0, 1, 1, 0], height=[0, 0.5, 0.5, 0])
    result = _loads(body, alpha=0.05, beta=0.05)
    assert result.CL == result.CY == 0
    integral = 5 + 4 / 3  # Integral of the square of the width [m^3].
    pitch, yaw = _elliptic_factors(body)
    assert result.Cm == pytest.approx(np.pi * integral * pitch * 0.05 / (2 * 13 * 1.5), rel=1e-12)
    assert result.Cn == pytest.approx(-np.pi * integral * 0.25 * yaw * 0.05 / (2 * 13 * 9), rel=1e-12)


def test_body_attitude_and_mirrored_loads():
    right = SlenderBody(x=[0, 4], width=[0, 1], height=[0, 0.5], position=[0, 2, 0], pitch=0.02, yaw=0.01)
    a = _loads(right, alpha=0)
    b = _loads(right.mirrored(), alpha=0)
    assert a.CL > 0 and a.CY > 0 and a.Cl < 0
    np.testing.assert_allclose([a.CL, a.CY, a.Cl, a.Cm, a.Cn], [b.CL, -b.CY, -b.Cl, b.Cm, -b.Cn], rtol=1e-12, atol=1e-14)
    rolled = SlenderBody(x=[0, 4], width=[0, 1], height=[0, 0.5], roll=np.pi / 2)
    c = _loads(rolled, alpha=0.03)
    assert c.CL == pytest.approx(2 * np.pi * 0.25**2 * 0.03 * np.cos(0.03) / 13, rel=1e-12)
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
