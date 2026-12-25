"""Check the load of a slender body in the field of the lifting surfaces.

The reference values come from a program that was written before the module,
from the same equations, with 400 cells on the body axis. All moments are
about the quarter chord of a wing with S = 6 m^2 and c = 1 m, per rad.
"""

from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.system import GroundPlane, build_sources, make_unknown_map
from ventorum.aero.vortex import horseshoe_velocity_tensor, ray_velocity, segment_velocity
from ventorum.bodies import SlenderBody, induced, lamb_factor
from ventorum.solvers.factory import make_solver

_SPEED = 50.0


def _spheroid(radius, centre, half=4.0, **changes):
    size = [0.0, 2.0 * radius, 0.0]
    return SlenderBody(**(dict(x=[centre - half, centre, centre + half], width=size, height=size,
                               profile="spheroid") | changes))


def _ellipsoid(radius, centre, ratio, stations=120):
    """Return an ellipsoid of length 8 m with half width *radius* and height / width *ratio*."""
    angle = np.linspace(0.0, np.pi, stations + 1)
    size = 2.0 * radius * np.sin(angle)
    size[[0, -1]] = 0.0
    return SlenderBody(centre - 4.0 * np.cos(angle), size, ratio * size)


def _wing(semi_span=3.0, chord=1.0, height=0.0, **changes):
    airfoil = vt.LinearAirfoil(a0=2.0 * np.pi, alpha_L0=0.0, Cd0=0.0, Cm0=0.0)
    return vt.LiftingSurface(**(dict(
        name="Wing", semi_span=semi_span, position=np.array([0.0, 0.0, height]),
        sections=[vt.WingSection(y_frac=y, chord=chord, airfoil=airfoil) for y in (0.0, 1.0)]) | changes))


def _settings(n_panels=24, n_chord=4, solver="vlm"):
    return vt.SolverSettings(solver_type=solver, n_panels=n_panels, n_chord=n_chord, spacing="half-cosine",
                             chord_spacing="cosine", wake_alignment="body")


def _solve(surfaces, settings=None, **condition):
    """Return the lattice and the circulation per unit V sin(alpha) [m] of the surfaces alone."""
    surfaces = surfaces if isinstance(surfaces, list) else [surfaces]
    case = vt.FlightCondition(**(dict(V_inf=_SPEED, alpha=0.05) | condition))
    details = vt.analyze(vt.Aircraft(surfaces=surfaces), case, settings or _settings()).details
    return details["lattice"], details["gamma"] / (_SPEED * np.sin(case.alpha))


def _outer(body, lattice, crosses, **options):
    return induced.outer_vortices(body, induced.surface_vortices(lattice), crosses, **options)


def _complete(outer, gamma, rows=None):
    """Return K M(P) per rad: the couple of the surface plus the moment of the covered strips."""
    rows = induced.direct_rows(outer) if rows is None else rows
    return 2.0 / 6.0 * ((rows.moment + outer.carried) @ gamma)


# --- body integrals ----------------------------------------------------------


def test_uniform_upwash_gives_the_munk_moment():
    body = _spheroid(0.5, 0.25)
    k1, ky, kz = induced.inertia_factors(body)
    assert k1 == pytest.approx(0.02925, abs=5e-6) and kz == pytest.approx(0.94473, abs=5e-6)
    assert ky == pytest.approx(kz, rel=1e-14) and kz - k1 == pytest.approx(lamb_factor(8.0), rel=1e-12)
    volume = body.volume()
    errors = []
    for cells in (induced.AXIS_CELLS, 2 * induced.AXIS_CELLS):
        points, weights = induced.axis_rule(body, cells)
        assert abs(weights[:, 0].sum()) < 1e-14
        for station in (-3.0, 0.25, 7.0):
            moment = np.sum(weights[:, 1] - station * weights[:, 0])
            errors.append(moment / ((kz - k1) * volume) - 1.0)
        assert np.all((points[:, 0] >= body.x[0]) & (points[:, 0] <= body.x[-1]))
    np.testing.assert_allclose(errors[:3], errors[0], rtol=1e-9)
    assert 0.0 < errors[0] < 0.002
    assert errors[3] == pytest.approx(errors[0] / 4.0, rel=0.02)


@pytest.mark.parametrize("roll", [0.0, 0.4])
def test_uniform_upwash_on_sections_that_change_along_the_body(roll):
    """The couple is that of the isolated body: the square of the local width sets the added mass, not the section area.

    A closed body has no force, also with a blunt front face.
    """
    from ventorum.bodies import isolated_loads

    condition = vt.FlightCondition(alpha=1e-4)
    for front, height in ((0.0, [0.0, 1.0, 0.35, 0.0]), (0.0, [0.0, 0.35, 1.0, 0.0]), (0.0, [0.0, 0.6, 0.6, 0.0]),
                          (0.7, [0.4, 1.0, 0.35, 0.0]), (0.7, [0.0, 0.6, 0.6, 0.0]), (0.0, [0.5, 1.0, 1.0, 0.0])):
        body = SlenderBody([-3.0, -1.0, 3.0, 5.0], [front, 1.0, 0.8, 0.0], height, roll=roll)
        weights = induced.axis_rule(body, 1000)[1]
        isolated = isolated_loads(body, condition, 1.0, 1.0, 1.0).moment[1]
        assert abs(weights[:, 0].sum()) < 1e-14
        assert weights[:, 1].sum() == pytest.approx(isolated / (condition.rho * condition.V_inf**2 * condition.alpha), rel=3e-5)


@pytest.mark.slow
@pytest.mark.parametrize("width, height", [(1.0, 0.35), (0.35, 1.0)])
def test_fuselage_with_a_flat_or_a_thin_rear_below_a_wing(width, height):
    """The moment in the field of the wing is within 0.03 per rad of the 3D panel solver.

    The section is a circle at the nose. The width or the height decreases
    toward the tail. The wing is clear of the body.
    """
    angle = np.linspace(0.0, 0.5 * np.pi, 11)
    x = np.concatenate((2.0 - 2.0 * np.cos(angle), np.arange(3.0, 6.0), 6.0 + 2.0 * np.sin(angle)))
    size = np.concatenate((np.sin(angle), np.ones(3), np.cos(angle)))
    size[-1] = 0.0
    body = SlenderBody(x - 3.75, *(size * np.interp(x, [2.0, 6.0], [1.0, end]) for end in (width, height)))
    wing = vt.LiftingSurface(name="Wing", semi_span=3.0, position=np.array([0.0, 0.0, 1.0]),
                             sections=[vt.WingSection(y, 1.0, shape="0012") for y in (0.0, 1.0)])
    panel = vt.SolverSettings(solver_type="panel3d", n_panels=16, n_chord=20, panel_body_n_rings=12, panel_body_n_circ=28)

    def slope(surfaces, settings, pick):
        aircraft = vt.Aircraft(surfaces=surfaces, bodies=[body], S_ref=6.0, b_ref=6.0, c_ref=1.0,
                               ref_point=np.array([0.25, 0.0, 0.0]))
        low, high = (pick(vt.analyze(aircraft, vt.FlightCondition(alpha=a), settings)).Cm for a in (-0.05, 0.05))
        return (high - low) / 0.1

    def pressure(result):
        return next(load for load in result.details["component_loads"] if load.kind == "body")

    reference = slope([wing], panel, pressure) - slope([], panel, pressure)
    value = slope([wing], _settings(), lambda result: result.details["body_induced_loads"][0])
    assert value == pytest.approx(reference, abs=0.03)


@pytest.mark.slow
def test_blunt_nose_below_a_wing():
    """The moment in the field of a wing is within 0.015 per rad of the 3D panel solver.

    The panel solver refuses a flat nose with a wing, so its body has a
    short elliptic cap on the front face. With the momentum of the front face
    as at an open end, the difference is 0.02.
    """
    angle = np.linspace(0.0, 0.5 * np.pi, 9)
    x = np.concatenate(([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0], 5.0 + 3.0 * np.sin(angle[1:]))) - 2.0
    size = np.concatenate(([0.6, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0], np.cos(angle[1:])))
    size[-1] = 0.0
    cap = np.concatenate((-2.0 - 0.15 * np.cos(angle[:-1]), x)), np.concatenate((0.6 * np.sin(angle[:-1]), size))
    wing = vt.LiftingSurface(name="Wing", semi_span=3.0, position=np.array([0.0, 0.0, 1.0]),
                             sections=[vt.WingSection(y, 1.0, shape="0012") for y in (0.0, 1.0)])
    panel = vt.SolverSettings(solver_type="panel3d", n_panels=14, n_chord=16, panel_body_n_rings=20, panel_body_n_circ=24)

    def slope(surfaces, body, settings, pick):
        aircraft = vt.Aircraft(surfaces=surfaces, bodies=[body], S_ref=6.0, b_ref=6.0, c_ref=1.0,
                               ref_point=np.array([0.25, 0.0, 0.0]))
        low, high = (pick(vt.analyze(aircraft, vt.FlightCondition(alpha=a), settings)) for a in (-0.05, 0.05))
        return np.array([high.CL - low.CL, high.Cm - low.Cm]) / 0.1

    def pressure(result):
        return next(load for load in result.details["component_loads"] if load.kind == "body")

    capped = SlenderBody(cap[0], cap[1], cap[1])
    reference = slope([wing], capped, panel, pressure) - slope([], capped, panel, pressure)
    lift, moment = slope([wing], SlenderBody(x, size, size), _settings(), lambda result: result.details["body_induced_loads"][0])
    assert lift == pytest.approx(reference[0], abs=0.005) and moment == pytest.approx(reference[1], abs=0.015)


@pytest.mark.parametrize("profile", ["spheroid", "linear"])
@pytest.mark.parametrize("end", [None, 1.5])
def test_open_ends_match_the_momentum_flux(profile, end):
    """The end terms give the load of the two-term model on the part ahead of the base.

    Integrate the load per unit length for a quadratic upwash directly. The
    square of the local width sets the added mass. The linear body has a
    solid front face: the momentum starts there in one step.
    """
    if profile == "spheroid":
        body = _spheroid(0.4, 0.5, 3.0, separation_x=end)
    else:
        body = SlenderBody([-2.0, 0.0, 3.0], [0.3, 0.8, 0.5], [0.2, 0.6, 0.7], separation_x=end)
    k1, _, kz = induced.inertia_factors(body)

    def upwash(x):
        return 0.3 + 0.2 * x - 0.05 * x**2, 0.2 - 0.1 * x

    stop = body.x[-1] if end is None else end
    nodes, weight = np.polynomial.legendre.leggauss(40)
    force = moment = 0.0
    edges = np.unique(np.append(body.x[body.x < stop], stop))
    for a, b in zip(edges[:-1], edges[1:]):
        x = 0.5 * (a + b) + 0.5 * (b - a) * nodes
        w, slope = upwash(x)
        added, change = body.area(x), body.area_slope(x)
        if profile == "linear":
            # The added mass with the factor of the ellipsoid with the largest width and height.
            width, rate = np.interp(x, body.x, body.width), np.diff(np.interp([a, b], body.x, body.width)) / (b - a)
            ratio = np.max(body.height) / np.max(body.width)
            added, change = ratio * np.pi / 4.0 * width**2, ratio * np.pi / 2.0 * width * rate
        load = (kz - k1) * (change * w + added * slope) + (1.0 + k1) * body.area(x) * slope
        force += 0.5 * (b - a) * weight @ load
        moment -= 0.5 * (b - a) * weight @ (x * load)
    start = (kz - k1) * np.max(body.height) / np.max(body.width) * np.pi / 4.0 * body.width[0]**2 * upwash(body.x[0])[0]
    force, moment = force + start, moment - body.x[0] * start
    points, weights = induced.axis_rule(body, 2000)
    w = upwash(points[:, 0])[0]
    assert -weights[:, 0] @ w == pytest.approx(force, rel=1e-5)
    assert weights[:, 1] @ w == pytest.approx(moment, rel=1e-5)


@pytest.mark.parametrize("front", [(0.6, 0.6), (0.5, 0.3), (0.6, 0.0), (0.0, 0.5)])
@pytest.mark.parametrize("crosses, height", [(True, 0.1), (False, 0.9)])
def test_blunt_front_is_the_limit_of_a_short_nose(front, crosses, height):
    """A solid front face has no transverse momentum ahead of it, in the field of the vortices and of their images."""
    lattice, gamma = _solve(_wing(height=height))
    plane, loads = GroundPlane([0.0, 0.0, 1.0], -2.0), []
    for step in (0.0, 1e-7):
        x, sizes = [-3.0, -1.5, 2.0, 5.0], [[size, 1.0, 1.0, 0.4] for size in front]
        if step:
            x, sizes = [x[0] - step, *x], [[0.0, *size] for size in sizes]
        outer = _outer(SlenderBody(x, *sizes, roll=0.2), lattice, [crosses])
        rows = induced.direct_rows(outer), induced.image_rows(outer, plane)
        loads.append([value @ gamma for row in rows for value in (row.force, row.moment)])
    assert np.count_nonzero(loads[0]) == (2 if crosses else 4)
    np.testing.assert_allclose(loads[0], loads[1], rtol=1e-6)


# --- vortex field ------------------------------------------------------------


def test_wash_sums_match_the_reference_kernels():
    generator = np.random.default_rng(3)
    points = generator.normal(size=(7, 3))
    start, end = generator.normal(size=(2, 11, 3))
    up = np.array([0.3, -0.5, 0.8])
    weights = generator.normal(size=(7, 2))
    # Two points are on the first line: on the segment and beyond its end.
    # The third point is an end of the second segment. These pairs give no wash.
    start[0], end[0] = [-1.0, 0.0, 0.0], [2.0, 0.0, 0.0]
    points[0], points[1], points[2] = [0.5, 0.0, 0.0], [3.0, 0.0, 0.0], start[1]
    reference = weights.T @ (segment_velocity(points, start, end, 0.0) @ up)
    sums = induced._wash_sums(points, up, weights, start, end)
    np.testing.assert_allclose(sums, reference.T, rtol=1e-12, atol=1e-14)
    ahead = np.array([0.8, 0.0, -0.6])
    reference = weights.T @ (ray_velocity(points, start, np.tile(ahead, (11, 1)), 0.0) @ up)
    sums = induced._wash_sums(points, up, weights, start, start + induced._RAY_LENGTH * 8.0 * ahead)
    np.testing.assert_allclose(sums, reference.T, rtol=1e-12, atol=1e-14)


def _curved_lattice():
    """Return a lattice with a cambered, swept wing, a deflected flap and a tail above the body."""
    from ventorum.core.datatypes import ControlSurface

    wing = vt.LiftingSurface(
        name="Wing", semi_span=3.0, sweep_le=0.3, dihedral=0.05, incidence=0.03,
        sections=[vt.WingSection(y_frac=y, chord=1.2 - 0.4 * y, shape="2412", twist=-0.03 * y) for y in (0.0, 1.0)],
        controls=[ControlSurface(name="flap", eta_start=0.3, eta_end=0.8, hinge_x_c=0.7, deflection=0.2)])
    tail = vt.LiftingSurface(name="Tail", semi_span=1.2, position=np.array([3.5, 0.0, 1.1]),
                             sections=[vt.WingSection(y_frac=y, chord=0.6) for y in (0.0, 1.0)])
    aircraft = vt.Aircraft(surfaces=[wing, tail])
    lattice = make_solver("vlm").build(aircraft, vt.SolverSettings(n_panels=8, n_chord=4), vt.FlightCondition())
    assert lattice.leg_next is not None and lattice.leg_next.any()
    return lattice


@pytest.mark.parametrize("attitude", [{}, dict(roll=0.3, pitch=-0.08, yaw=0.1)])
@pytest.mark.parametrize("plane", [None, GroundPlane([0.0, 0.0, 1.0], -3.0), GroundPlane([-0.1, 0.05, 1.0], -3.5)])
def test_rows_of_clear_surfaces_use_the_lattice_vortices(attitude, plane):
    """The rows of a body below the surfaces match the horseshoes of the lattice and their images.

    The lattice has leg chains and hinge nodes. The reference uses the
    production kernel without a core, with the wake rays of the two fields.
    """
    lattice = _curved_lattice()
    body = SlenderBody([-3.0, 0.0, 2.0, 5.0], [0.0, 0.7, 0.8, 0.0], [0.0, 0.9, 0.7, 0.0],
                       centerline_z=[0.0, 0.0, 0.05, 0.1], position=[0.0, 0.1, -1.1], **attitude)
    outer = _outer(body, lattice, [False, False])
    origin, axes = body._frame()
    points, up = origin + outer.points @ axes.T, axes @ outer.up
    assert np.linalg.norm(up) == pytest.approx(1.0) and up[2] > 0.9 and up @ axes[:, 0] == pytest.approx(0.0, abs=1e-15)
    rays = axes[:, 0] if plane is None else axes[:, 0] - (axes[:, 0] @ plane.normal) * plane.normal
    sources = build_sources(lattice, rays / np.linalg.norm(rays), make_unknown_map(lattice, False), plane)
    sources.rc[:] = 0.0
    tensor = horseshoe_velocity_tensor(points, sources) @ up
    n = lattice.n_panels
    rows = induced.direct_rows(outer) if plane is None else induced.image_rows(outer, plane)
    wash = tensor[:, :n] if plane is None else tensor[:, n:]
    for actual, expected in ((rows.force, -outer.weights[:, 0] @ wash), (rows.moment, outer.weights[:, 1] @ wash)):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12 * np.max(np.abs(expected)))


def _skin(body, points, vertical=1.0):
    """Return an outer system with one left and one right wrapped vortex, for the closure tests."""
    lattice, _ = _solve(_wing(height=0.35 * vertical), _settings(8, 1))
    outer = _outer(body, lattice, [True])
    assert len(outer.left) == len(outer.right) == 1
    return replace(outer, points=np.column_stack((outer.skin[0, 0] + points, 0.0 * points, 0.0 * points)))


@pytest.mark.parametrize("vertical", [1.0, -1.0])
def test_wrapped_vortex_on_a_circle(vertical):
    """The wrapped vortex has the closed forms of a circle, and the field of a polygon on the skin."""
    body, radius = SlenderBody([-4.0, 1.0, 4.0], [0.0, 1.25, 0.0], [0.0, 1.25, 0.0]), 0.5
    wing_station = 0.25
    xi = np.array([-radius, 0.5 * radius, radius, 2.0 * radius])
    outer = _skin(body, xi, vertical)
    x, y, z = outer.skin[1]
    radius, slope = 0.5 * np.interp(x, body.x, body.width), 0.125
    assert x == pytest.approx(wing_station) and z == pytest.approx(0.35 * vertical)
    assert y == pytest.approx(np.sqrt(radius**2 - z**2), rel=1e-12)
    np.testing.assert_allclose(outer.skin[0], [x, -y, z], rtol=1e-12)
    wash, load = induced._wrapped(outer)
    expected = -y * xi / (4.0 * np.pi * (xi**2 + radius**2) ** 1.5)
    np.testing.assert_allclose(wash, [expected, expected], rtol=1e-12)
    force = y * (1.0 + induced.inertia_factors(body)[0]) / (1.0 + slope**2)
    np.testing.assert_allclose(load, [[force, -force * (x + radius * slope)]] * 2, rtol=1e-12)

    angle = np.linspace(np.arctan2(z, -y), np.arctan2(z, y), 101)
    if vertical < 0.0:
        angle = np.linspace(np.arctan2(z, -y) + 2.0 * np.pi, np.arctan2(z, y) + 2.0 * np.pi, 101)
    nodes = np.column_stack((np.full(101, x), radius * np.cos(angle), radius * np.sin(angle)))
    polygon = segment_velocity(outer.points, nodes[:-1], nodes[1:], 0.0).sum(axis=1)[:, 2]
    np.testing.assert_allclose(wash.sum(axis=0), polygon, rtol=1e-4)


def test_wrapped_vortex_on_an_ellipse():
    """A rolled ellipse with a raised wing: the field and the force of a polygon on the skin."""
    body = SlenderBody([-4.0, 1.0, 4.0], [0.0, 1.25, 0.0], [0.0, 0.9, 0.3], roll=0.4)
    xi = np.array([-0.4, 0.2, 0.7])
    outer = _skin(body, xi, 0.4)
    wash, load = induced._wrapped(outer)
    k1 = induced.inertia_factors(body)[0]
    a, b, da, db, _ = (value[0] for value in induced._section(body, outer.skin[:1, 0]))
    for k in range(2):
        x, y, z = outer.skin[k]
        start = np.arctan2(z / b, y / a)
        angle = np.linspace(start, np.arctan2(outer.up[2] * a, outer.up[1] * b), 4001)
        nodes = np.column_stack((np.full(4001, x), a * np.cos(angle), b * np.sin(angle)))
        nodes = nodes if k == 0 else nodes[::-1]
        assert min(nodes[0] @ np.cross(outer.up, [1.0, 0.0, 0.0]), 0.0) == pytest.approx(
            0.0 if k else nodes[0] @ np.cross(outer.up, [1.0, 0.0, 0.0]), abs=1e-12)
        middle, line = 0.5 * (nodes[1:] + nodes[:-1]), np.diff(nodes, axis=0)
        field = segment_velocity(outer.points, nodes[:-1], nodes[1:], 0.0).sum(axis=1) @ outer.up
        np.testing.assert_allclose(wash[k], field, rtol=1e-6)
        # Force of the stream (1 + k1) t / |t|^2 along the skin on the line.
        tangent = np.column_stack((np.ones(4000), da / a * middle[:, 1], db / b * middle[:, 2]))
        stream = (1.0 + k1) * tangent / np.sum(tangent**2, axis=1)[:, None]
        force = np.cross(stream, line)
        assert load[k, 0] == pytest.approx(force.sum(axis=0) @ outer.up, rel=1e-6)
        moment = np.cross(middle, force).sum(axis=0) @ np.cross(outer.up, [1.0, 0.0, 0.0])
        assert load[k, 1] == pytest.approx(moment, rel=1e-6)


@pytest.mark.parametrize("profile", ["spheroid", "linear"])
@pytest.mark.parametrize("sweep", [0.0, 0.6, -0.9, 1.3])
def test_covered_parts_end_on_the_skin(profile, sweep):
    """The ends of the covered parts are on the skin, or on a blunt end of the body."""
    if profile == "spheroid":
        body = _spheroid(0.4, 0.1, 0.9)
    else:
        body = SlenderBody([-0.8, 0.2, 1.0], [0.0, 0.8, 0.5], [0.0, 0.5, 0.7], centerline_z=[0.0, 0.05, 0.1])
    y = np.linspace(-1.5, 1.5, 9)
    for height in (0.0, 0.2, 0.24):
        for start in np.linspace(-1.2, 1.2, 13):
            line = np.column_stack((start + sweep * (y - 0.1), y, height + 0.05 * y))
            cut = induced._covered(body, line[:-1], line[1:])
            t = np.linspace(0.0, 1.0, 2001)
            for (t0, t1), p, q in zip(cut, line[:-1], line[1:]):
                inside = induced._level(body, p + t[:, None] * (q - p)) < 0.0
                if t0 > t1:
                    assert np.count_nonzero(inside) <= 1
                    continue
                np.testing.assert_array_equal(inside, (t > t0) & (t < t1) | inside & ((t == t0) | (t == t1)))
                for end in (t0, t1):
                    if 0.0 < end < 1.0:
                        point = p + end * (q - p)
                        a, b, _, _, centre = induced._section(body, point[:1])
                        assert a[0] > 0.0 and b[0] > 0.0
                        skin = np.hypot(point[1] / a[0], (point[2] - centre[0]) / b[0])
                        assert skin == pytest.approx(1.0, abs=1e-9) or point[0] == pytest.approx(1.0, abs=1e-12)


# --- ends of the body --------------------------------------------------------

#: Width and height [m] of the end section of a fuselage.
_ENDS = {"blunt end": (0.3, 0.3), "flat tail": (0.3, 0.0), "rudder post": (0.0, 0.3), "point": (0.0, 0.0)}


def _fuselage(end, nose=False):
    """Return a fuselage with this end section at x = 5 m, or its mirror image with the section at x = -5 m."""
    x, (width, height) = np.array([-2.0, -1.0, 1.0, 5.0]), _ENDS[end]
    width, height = np.array([0.0, 1.0, 1.0, width]), np.array([0.0, 1.0, 1.0, height])
    return SlenderBody(-x[::-1], width[::-1], height[::-1]) if nose else SlenderBody(x, width, height)


def _swept_tail(fin, station, chord, sweep, height=0.0):
    """Return a swept tail plane or fin with the leading edge of its root at (station, 0, height) [m]."""
    return _wing(1.2, chord, name="Fin" if fin else "Tail", sweep_le=sweep, is_symmetric=not fin,
                 dihedral=np.pi / 2 if fin else 0.0, position=np.array([station, 0.0, height]))


@pytest.mark.parametrize("nose", [False, True])
@pytest.mark.parametrize("end", _ENDS)
def test_vortices_through_the_end_of_a_body(end, nose):
    """A part inside the body stops on a section of the body, not behind its end, and all rows are finite.

    The bound vortices of random swept tail planes and fins leave the body
    through its end face, a horizontal edge or a vertical edge.
    """
    generator, body, through = np.random.default_rng(6), _fuselage(end, nose), 0
    plane = GroundPlane([0.0, 0.0, 1.0], -2.0)
    for _ in range(40):
        fin, height = bool(generator.integers(2)), generator.choice([0.0, 0.05])
        station, chord, sweep = generator.uniform([4.2, 0.5, 0.1], [4.9, 1.1, 0.8])
        if nose:
            station, sweep = -station - chord, sweep * generator.choice([-1.0, 1.0])
        lattice = make_solver("vlm").build(vt.Aircraft(surfaces=[_swept_tail(fin, station, chord, sweep, height)]),
                                           _settings(12, 6), vt.FlightCondition())
        outer = _outer(body, lattice, [True])
        half_width, half_height = induced._section(body, outer.skin[:, 0])[:2]
        assert np.all((half_width > 0.0) & (half_height > 0.0))
        through += np.count_nonzero(np.abs(outer.skin[:, 0]) > 5.0 - 1e-9)
        assert np.all(np.isfinite(outer.gain)) and np.all(np.isfinite(outer.station))
        for rows in (induced.direct_rows(outer), induced.image_rows(outer, plane)):
            assert np.all(np.isfinite(rows.force)) and np.all(np.isfinite(rows.moment))
    assert through >= 4 or end == "point"


@pytest.mark.parametrize("end, fin", [("blunt end", False), ("flat tail", False), ("rudder post", True)])
def test_tail_through_the_end_of_the_fuselage(end, fin):
    """The pitching moment of the aircraft is a number for each place, chord and sweep of the tail."""
    settings, case, wing = _settings(12, 6), vt.FlightCondition(alpha=0.05), _wing(4.0)
    for station in (4.4, 4.5, 4.7, 4.8):
        for chord in (0.6, 0.8):
            for sweep in (25.0, 30.0, 35.0):
                surfaces = [wing, _swept_tail(fin, station, chord, np.radians(sweep))]
                result = vt.analyze(vt.Aircraft(surfaces=surfaces, bodies=[_fuselage(end)]), case, settings)
                assert np.isfinite(result.totals.Cm), (station, chord, sweep)
                assert result.totals.trust.rating != "UNRELIABLE"


@pytest.mark.parametrize("sweep, nose", [(0.0, False), (20.0, False), (-20.0, False), (0.0, True), (-20.0, True)])
@pytest.mark.parametrize("width", [0.3, 0.6])
def test_surface_at_an_open_end_gives_a_steady_load(width, sweep, nose):
    """The load changes little when a bound vortex of a tail or a canard passes close to the centre of an end face.

    The field of the vortex is singular there. The end section is its core.
    The load also changes with the part of the chord outside the body, so
    the distances are at most 1 % of a chord.
    """
    x, size = np.array([-2.0, -1.0, 1.0, 5.0]), np.array([0.0, 1.0, 1.0, width])
    body = SlenderBody(-x[::-1], size[::-1], size[::-1]) if nose else SlenderBody(x, size, size)
    settings, loads = _settings(12, 6), []
    # The root of the bound vortex of the third chordwise row, from the leading edge of the surface [m].
    lattice = make_solver("vlm").build(vt.Aircraft(surfaces=[_swept_tail(False, 0.0, 0.8, np.radians(sweep))]), settings,
                                       vt.FlightCondition())
    row = lattice.a[(lattice.a[:, 1] == 0.0), 0][2]
    for distance in (-8e-3, -1e-3, 0.0, 1e-15, 1e-12, 1e-9, 1e-6, 1e-4, 1e-3, 8e-3):
        # The bound vortex is at this distance outside the body.
        station = (-5.0 - distance if nose else 5.0 + distance) - row
        surfaces = [_wing(4.0), _swept_tail(False, station, 0.8, np.radians(sweep))]
        result = vt.analyze(_aircraft(surfaces=surfaces, bodies=[body]), vt.FlightCondition(alpha=0.05), settings)
        loads.append(result.details["body_induced_loads"][0].Cm / 0.05)
    assert np.ptp(loads) < 0.03, loads


@pytest.mark.parametrize("height", [0.0, 0.005, 0.06])
@pytest.mark.parametrize("sweep, row", [(0.0, 1), (0.0, 4), (30.0, 3)])
def test_tail_plane_at_a_flat_tail_gives_a_steady_load(height, sweep, row):
    """The fuselage ends in a horizontal edge, or nearly in an edge, and a row of the tail plane is close ahead of it.

    The vortex around the body comes down to the axis there. Before, the
    slope of the moment changed by up to 0.6 per rad within 2 mm.
    """
    x, width = np.array([-2.0, -1.0, 1.0, 5.0]), np.array([0.0, 1.0, 1.0, 0.6])
    body, settings, loads = SlenderBody(x, width, [0.0, 1.0, 1.0, height]), _settings(12, 6), []
    lattice = make_solver("vlm").build(vt.Aircraft(surfaces=[_swept_tail(False, 0.0, 0.8, np.radians(sweep))]), settings,
                                       vt.FlightCondition())
    # The end of the root vortex of this chordwise row at the rim of the body, which is 0.3 m from the axis.
    place = lattice.a[(lattice.a[:, 1] == 0.0), 0][row] + 0.3 * np.tan(np.radians(sweep))
    for distance in (0.03, 0.02, 0.01, 0.006, 0.003, 0.002, 1e-3, 1e-4, 1e-6, 1e-9):
        surfaces = [_wing(4.0), _swept_tail(False, 5.0 - distance - place, 0.8, np.radians(sweep))]
        result = vt.analyze(_aircraft(surfaces=surfaces, bodies=[body]), vt.FlightCondition(alpha=0.05), settings)
        loads.append(result.details["body_induced_loads"][0].Cm / 0.05)
    assert np.ptp(loads) < 0.03, loads


def test_tail_plane_behind_a_thin_end():
    """The load tends to that of an edge when the end becomes thin. Before, it grew without a limit."""
    x, width, loads = [-2.0, -1.0, 1.0, 5.0], [0.0, 1.0, 1.0, 0.6], []
    surfaces = [_wing(4.0), _swept_tail(False, 5.0, 0.8, 0.0)]
    for height in (0.0, 1e-6, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.3, 0.6):
        body = SlenderBody(x, width, [0.0, 1.0, 1.0, height])
        result = vt.analyze(_aircraft(surfaces=surfaces, bodies=[body]), vt.FlightCondition(alpha=0.05), _settings(12, 6))
        loads.append(result.details["body_induced_loads"][0].Cm / 0.05)
    assert loads[1] == pytest.approx(loads[0], abs=1e-3) and np.ptp(loads) < 0.25, loads
    assert np.max(np.abs(np.diff(loads))) < 0.12, loads


@pytest.mark.parametrize("nose", [False, True])
@pytest.mark.parametrize("end, sweep, dihedral", [("blunt end", 30.0, 0.0), ("blunt end", 5.0, 0.0), ("blunt end", -25.0, 0.0),
                                                  ("blunt end", 30.0, 0.35), ("flat tail", 30.0, 0.0), ("flat tail", -25.0, 0.0)])
def test_swept_row_through_an_end_face_gives_a_continuous_load(end, sweep, dihedral, nose):
    """The load has no step when a swept row starts to leave the body through its end face, at the centre or at the rim.

    The row has one bound vortex per side with the same circulation in each
    strip. Its root moves through the end. Before, the vortex went around the
    complete section as soon as a small part of it was in the body, and the
    load changed by up to 70 % at the centre.
    """
    settings, body, side = _settings(8, 1), _fuselage(end, nose), -1.0 if nose else 1.0
    # The root is at the end, or it is so far inside that a row without dihedral leaves at the rim.
    places = [0.0] + [-0.15 * np.tan(np.radians(sweep))] * (sweep > 0.0 and dihedral == 0.0)
    for place in places:
        loads, faces = [], []
        for distance in (place - 1e-6, place + 1e-6):
            surface = _wing(1.2, 0.8, sweep_le=np.radians(side * sweep), dihedral=dihedral,
                            position=np.array([side * (5.0 + distance) - 0.2, 0.0, 0.0]))
            lattice = make_solver("vlm").build(vt.Aircraft(surfaces=[surface]), settings, vt.FlightCondition())
            outer = _outer(body, lattice, [True])
            faces.append(np.count_nonzero(np.abs(outer.skin[:, 0]) > 5.0 - 1e-9))
            loads.append(np.sum(induced.direct_rows(outer).moment))
        assert sorted(faces) == [0, 2]
        assert loads[0] == pytest.approx(loads[1], rel=2e-3), (place, loads)


def test_path_of_a_vortex_that_leaves_through_an_end_face():
    """A point on the face at the fraction s of the radius: s^2 of the path around the rim, 1 - s^2 of the straight path.

    Compare with polygons along the two paths. The stations are more than
    one radius ahead of the end, so the core of the end has no effect. The
    vortex on the face has the force of the stream (1 + k1) V.
    """
    body = replace(_fuselage("blunt end"), roll=0.3)
    lattice, _ = _solve(_wing(1.2, 0.8, sweep_le=0.5, position=np.array([4.75, 0.0, 0.04])), _settings(6, 1))
    outer = _outer(body, lattice, [True])
    assert len(outer.left) == len(outer.right) == 1
    points = np.column_stack((np.linspace(1.0, 4.8, 7), np.zeros(7), np.zeros(7)))
    outer = replace(outer, points=points, weights=np.random.default_rng(2).normal(size=(7, 2)))
    wash, load = induced._wrapped(outer)
    sums = induced._through_face(outer, load + (wash @ outer.weights) * [-1.0, 1.0])
    c, s = outer.up[2], outer.up[1]
    for k, (x, y, z) in enumerate(outer.skin):
        assert x == pytest.approx(5.0) and not np.isclose(y, 0.0)
        share = (y**2 + z**2) / 0.15**2
        assert 0.05 < share < 0.6
        start = np.arctan2(z, y)
        crown = np.arctan2(c, s)
        arc = start + np.linspace(0.0, (crown - start + np.pi) % (2.0 * np.pi) - np.pi, 3001)
        around = np.column_stack((np.full(3001, x), 0.15 * np.cos(arc), 0.15 * np.sin(arc)))
        plane = [x, y - c * (c * y - s * z), z + s * (c * y - s * z)]
        expected = np.zeros(2)
        for weight, path in ((share, np.vstack(([x, y, z], around))), (1.0 - share, np.array([[x, y, z], plane]))):
            path = path if k == 0 else path[::-1]
            field = segment_velocity(points, path[:-1], path[1:], 0.0).sum(axis=1) @ outer.up
            expected += weight * (field @ outer.weights) * [-1.0, 1.0]
        # The width of each complete path is the lateral distance of the point from the plane of the body axis.
        # The arc on the skin has the slope of the skin: it adds the difference to the load on the face.
        lift = (1.0 + induced.inertia_factors(body)[0]) * abs(c * y - s * z)
        width = 0.15 * abs(np.cos(start - crown + 0.5 * np.pi))
        arc_only = load[k] - (1.0 + induced.inertia_factors(body)[0]) * width * np.array([1.0, -x])
        expected += lift * np.array([1.0, -x]) + share * arc_only
        np.testing.assert_allclose(sums[k], expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("sweep", [25.0, 0.0, -20.0, -35.0])
@pytest.mark.parametrize("distance", [0.2, 0.5])
def test_canard_at_the_nose_converges_with_the_spanwise_mesh(distance, sweep):
    """The nose of a slender body is inside the chord of a swept canard.

    Legs that start beside the thin nose run deep inside the body. They need
    the core also in a chordwise row that crosses the skin.
    """
    body, loads = _fuselage("point", nose=True), []
    for n_panels in (8, 16, 32, 64):
        lattice, gamma = _solve(_swept_tail(False, -5.25 + distance, 0.8, np.radians(sweep)), _settings(n_panels, 6))
        loads.append(_complete(_outer(body, lattice, [True]), gamma))
    assert np.ptp(loads) < 0.04 * abs(np.mean(loads)), loads


@pytest.mark.parametrize("width", [0.3, 0.6])
def test_clear_tail_directly_behind_an_open_end(width):
    """A tail plane that starts at the end face gives nearly the load of a tail plane behind a pointed body."""
    loads = []
    for end in (width, 0.0):
        body = SlenderBody([-2.0, -1.0, 1.0, 5.0], [0.0, 1.0, 1.0, end], [0.0, 1.0, 1.0, end])
        surfaces = [_wing(4.0), _swept_tail(False, 5.0, 0.8, 0.0)]
        result = vt.analyze(_aircraft(surfaces=surfaces, bodies=[body]), vt.FlightCondition(alpha=0.05), _settings(12, 6))
        assert result.details["lattice"].geom_cache["body_model"].field.outer[0].clears.any()
        loads.append(result.details["body_induced_loads"][0].Cm / 0.05)
    assert loads[0] == pytest.approx(loads[1], abs=0.15)


@pytest.mark.parametrize("end", ["blunt end", "flat tail", "rudder post", "point"])
@pytest.mark.parametrize("sweep", [0.0, 30.0])
def test_strip_edge_on_the_axis_of_a_pod(end, sweep):
    """A pod starts inside the chord of a wing, and a strip edge of the wing is on its axis.

    The legs that start at this edge ahead of the nose run inside the pod.
    A distance of round-off size between them and the axis changes nothing.
    """
    width, height = _ENDS[end]
    nose, loads = 1.5 * np.tan(np.radians(sweep)) + 0.3, []
    lattice, gamma = _solve(_wing(sweep_le=np.radians(sweep)), replace(_settings(12, 4), spacing="uniform"), beta=0.05)
    assert np.any(np.abs(lattice.a[:, 1] - 1.5) < 1e-12)
    for offset in (0.0, 3e-16, 1e-12, 1e-9, 1e-6, 1e-4):
        body = SlenderBody([nose, nose + 0.4, nose + 2.0, nose + 3.0], [width, 0.4, 0.4, 0.0], [height, 0.4, 0.4, 0.0],
                           position=[0.0, 1.5 + offset, 0.0])
        loads.append(induced.direct_rows(_outer(body, lattice, [True])).moment @ gamma)
    np.testing.assert_allclose(loads, loads[0], atol=0.002)


# --- complete rows -----------------------------------------------------------

#: Height / width, transverse factor kz, and the complete moment K M(P) [1/rad].
_ELLIPTIC = [(0.6, 1.5969, -0.2473), (1.5, 0.6185, -0.2270), (1.0, 0.9447, -0.2392)]


@pytest.mark.parametrize("ratio, factor, moment", _ELLIPTIC)
def test_elliptic_sections(ratio, factor, moment):
    lattice, gamma = _solve(_wing(), _settings(48, 8))
    outer = _outer(_ellipsoid(0.5, 0.25, ratio), lattice, [True])
    assert induced.inertia_factors(outer.body)[2] == pytest.approx(factor, abs=5e-5)
    assert outer.gain[0] == pytest.approx(1.1326, abs=5e-5)
    assert _complete(outer, gamma) == pytest.approx(moment, abs=0.002)


def test_linear_sections_tend_to_the_spheroid():
    lattice, gamma = _solve(_wing())
    exact = _complete(_outer(_spheroid(0.5, 0.25), lattice, [True], cells=480), gamma)
    errors = [abs(_complete(_outer(_ellipsoid(0.5, 0.25, 1.0, n), lattice, [True], cells=480), gamma) - exact)
              for n in (60, 120, 240)]
    # The slope of the skin at the wing changes in steps from one interval to the next.
    assert errors[2] < errors[1] < errors[0] < 1e-3 and errors[2] < 2e-4


def test_twisted_wing_at_zero_lift_has_a_finite_moment():
    sections = [vt.WingSection(y_frac=y, chord=1.0, twist=-0.1 * y) for y in (0.0, 1.0)]
    wing = _wing(sections=sections)
    low, high = (_solve(wing, alpha=a)[1] * _SPEED * np.sin(a) for a in (0.02, 0.06))
    lattice = _solve(wing, alpha=0.02)[0]
    lift = [np.sum(g * (lattice.b - lattice.a)[:, 1]) for g in (low, high)]
    gamma = low - lift[0] / (lift[1] - lift[0]) * (high - low)
    rows = induced.direct_rows(_outer(_spheroid(0.5, 0.25), lattice, [True]))
    assert abs(np.sum(gamma * (lattice.b - lattice.a)[:, 1])) < 1e-12
    assert abs(rows.moment @ gamma) > 0.02 * abs(rows.moment @ high)
    assert rows.moment @ (2.0 * gamma) == pytest.approx(2.0 * (rows.moment @ gamma), rel=1e-14)
    assert rows.moment @ np.zeros(lattice.n_panels) == 0.0
    assert not rows.force.any()


def test_high_and_low_wing_are_equal():
    values = []
    for height in (0.35, -0.35):
        lattice, gamma = _solve(_wing(height=height))
        values.append(_complete(_outer(_spheroid(0.5, 0.25), lattice, [True]), gamma))
    assert values[0] == pytest.approx(values[1], abs=1e-10)


@pytest.mark.parametrize("radius, centre", [(0.3, 0.25), (0.9, 0.25), (0.9, -1.5)])
def test_resolution(radius, centre):
    body, values = _spheroid(radius, centre), []
    for n_panels, n_chord in ((12, 1), (24, 4), (48, 8)):
        lattice, gamma = _solve(_wing(), _settings(n_panels, n_chord))
        values.append(_complete(_outer(body, lattice, [True]), gamma))
    assert np.ptp(values) < 0.015
    fine = _complete(_outer(body, lattice, [True], cells=2 * induced.AXIS_CELLS), gamma)
    assert values[-1] == pytest.approx(fine, abs=0.002)


@pytest.mark.parametrize("height", [0.0, 0.3])
def test_rows_do_not_depend_on_the_body_axes(height):
    """A round body has the same rows after a roll. A mirrored pair has mirrored rows."""
    lattice, gamma = _solve(_wing(height=height))
    round_body = _spheroid(0.5, 0.25)
    expected = induced.direct_rows(_outer(round_body, lattice, [True]))
    for roll in (0.7, np.pi / 2, -2.5):
        rows = induced.direct_rows(_outer(replace(round_body, roll=roll), lattice, [True]))
        np.testing.assert_allclose(rows.moment, expected.moment, atol=1e-10 * np.max(np.abs(expected.moment)))
    # A quarter turn exchanges the width and the height.
    wide = _ellipsoid(0.5, 0.25, 0.6)
    turned = SlenderBody(wide.x, wide.height, wide.width, roll=np.pi / 2)
    rows = [induced.direct_rows(_outer(body, lattice, [True])).moment for body in (wide, turned)]
    np.testing.assert_allclose(rows[1], rows[0], atol=1e-10 * np.max(np.abs(rows[0])))
    # A body beside the plane of symmetry, and its mirror image.
    side = _spheroid(0.4, 0.25, position=[0.0, 1.1, 0.05], yaw=0.02, roll=0.1)
    right, left = (induced.direct_rows(_outer(body, lattice, [True])).moment for body in (side, side.mirrored()))
    np.testing.assert_allclose(left[lattice.panel_mirror], right, atol=1e-10 * np.max(np.abs(right)))


def test_split_surfaces_give_the_rows_of_one_surface():
    """Two half wings, or a wing with a joined outer panel, are one surface for the body."""
    body = _spheroid(0.5, 0.25)
    lattice, gamma = _solve(_wing())
    expected = _complete(_outer(body, lattice, [True]), gamma)
    half = _wing(is_symmetric=False)
    halves, circulation = _solve([half, half.mirrored()])
    assert _complete(_outer(body, halves, [True, True]), circulation) == pytest.approx(expected, rel=1e-10)

    tip = _wing(1.5, name="Outer", position=np.array([0.0, 1.5, 0.0]), is_symmetric=False)
    whole = _solve(_wing(), replace(_settings(24, 4), spacing="uniform"))
    split, circulation = _solve([_wing(1.5, name="Inner"), tip, tip.mirrored()],
                                replace(_settings(12, 4), spacing="uniform"))
    assert len(set(split.strip_core_group)) == 1
    outer = _outer(body, split, [True, False, False])
    assert not outer.clears.any() and not induced.direct_rows(outer).force.any()
    np.testing.assert_allclose(outer.gain, 1.1326, atol=5e-5)
    np.testing.assert_allclose(outer.station, 0.25, rtol=1e-12)
    junction = [induced.Junction(*side) for side in outer.junction[0]]
    assert [side.aspect for side in junction] == pytest.approx([6.0, 6.0])
    expected = _complete(_outer(body, whole[0], [True]), whole[1])
    assert _complete(outer, circulation) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("nose", [0.02, 0.2, 0.4, 0.8, 0.97])
def test_body_end_inside_the_chord(nose):
    """A body that starts inside the wing chord has a finite load that depends smoothly on its place.

    The legs of the rows ahead of the nose run inside the body.
    """
    values = []
    for shift in (0.0, 1e-3):
        for offset in (0.0, 1e-9, 1e-17):
            body = SlenderBody([nose + shift, nose + 1.0 + shift, 5.0], [0.0, 0.5, 0.0], [0.0, 0.5, 0.0],
                               position=[0.0, offset, 0.0])
            lattice, gamma = _solve(_wing(), _settings(24, 8))
            values.append(induced.direct_rows(_outer(body, lattice, [True])).moment @ gamma)
    assert np.all(np.isfinite(values)) and np.all(np.abs(np.divide(values, 3.0)) < 0.1)
    np.testing.assert_allclose(values[1:3], values[0], rtol=1e-6)
    assert values[3] == pytest.approx(values[0], rel=2e-3)


def test_only_the_legs_inside_the_body_are_calculated_again(monkeypatch):
    """One kernel call gives the field of all vortices. A leg inside the body needs one more call."""
    calls, original = [], induced._wash_sums
    monkeypatch.setattr(induced, "_wash_sums", lambda *args: calls.append(len(args[3])) or original(*args))
    tail = _wing(1.2, 0.6, 0.75, name="Tail")
    tail.position[0] = 3.2
    lattice = make_solver("vlm").build(vt.Aircraft(surfaces=[_wing(), tail]), _settings(24, 8), vt.FlightCondition())
    induced.direct_rows(_outer(_spheroid(0.5, 0.25), lattice, [True, False]))
    assert len(calls) == 1

    # The nose is inside the chord. The mean line has leg chains: a leg of a row ahead of the nose
    # continues on the legs of the rows that cross the skin.
    calls.clear()
    wing = _wing(sections=[vt.WingSection(y_frac=y, chord=1.0, shape="2412") for y in (0.0, 1.0)])
    lattice = make_solver("vlm").build(vt.Aircraft(surfaces=[wing]), _settings(12, 8), vt.FlightCondition())
    outer = _outer(SlenderBody([0.4, 1.4, 5.0], [0.0, 0.5, 0.0], [0.0, 0.5, 0.0]), lattice, [True])
    assert outer.chain.any()
    rows = induced.direct_rows(outer)
    inside = np.abs(np.stack((lattice.a[:, 1], lattice.b[:, 1]))) < 0.25
    assert 1 < len(calls) <= 1 + inside.sum() + 2 * lattice.n_strips
    # With all legs calculated again, the rows have the same bits.
    monkeypatch.setattr(induced, "chain_prefix", lambda flags, chain, axis: np.ones_like(flags))
    np.testing.assert_array_equal(induced.direct_rows(outer).moment, rows.moment)


def test_small_body_inside_one_strip():
    """A body between two strip edges is found. Its load tends to zero with its volume."""
    lattice, gamma = _solve(_wing(), vt.SolverSettings(n_panels=4, n_chord=2, spacing="uniform", wake_alignment="body"))
    loads = []
    for radius in (0.04, 0.004):
        outer = _outer(_spheroid(radius, 0.4, position=[0.0, 0.37, 0.0]), lattice, [True])
        assert len(outer.left) == len(outer.right) == 2 and not outer.whole.all()
        assert outer.gain == pytest.approx(np.ones(len(outer.gain)), abs=0.02)
        loads.append(induced.direct_rows(outer).moment @ gamma)
    assert abs(loads[1]) < 0.1 * abs(loads[0]) and np.all(np.isfinite(loads))


def test_surface_inside_the_body_gives_no_load():
    lattice, gamma = _solve([_wing(), _wing(0.2, 0.3, name="Inside", position=np.array([1.5, 0.0, 0.0]))])
    outer = _outer(_spheroid(0.5, 0.25), lattice, [True, True])
    rows = induced.direct_rows(outer)
    inside = lattice.strip_surface[lattice.panel_strip] == 1
    assert not rows.moment[inside].any() and not rows.force.any()
    assert np.all(np.isfinite(rows.moment)) and rows.moment[~inside].any()


def test_fin_on_the_plane_of_symmetry_adds_nothing():
    fin = _wing(1.5, name="Fin", is_symmetric=False, dihedral=np.pi / 2, position=np.array([3.0, 0.0, 0.2]))
    lattice, _ = _solve([_wing(), fin])
    outer = _outer(_spheroid(0.5, 0.25), lattice, [True, True])
    rows = induced.direct_rows(outer)
    image = induced.image_rows(outer, GroundPlane([0.0, 0.0, 1.0], -2.0))
    fin_panels = lattice.strip_surface[lattice.panel_strip] == 1
    for values in (rows.moment, image.moment, rows.force, image.force):
        assert np.max(np.abs(values[fin_panels])) < 1e-15


#: Height / body radius, force and moment about the quarter chord of the
#: surface, both divided by the lift of the surface.
_CLEAR = [(1.0, -0.0417, 0.0249), (1.4, -0.0350, 0.0137), (2.0, -0.0269, 0.0030), (3.0, -0.0177, -0.0057)]


@pytest.mark.parametrize("height, force, moment", _CLEAR)
def test_surface_that_clears_the_body(height, force, moment):
    lattice, gamma = _solve(_wing(1.5, 0.7, 0.5 * height), _settings(48, 8))
    rows = induced.direct_rows(_outer(_spheroid(0.5, -2.56), lattice, [False]))
    lift = np.sum(gamma * (lattice.b - lattice.a)[:, 1])
    assert rows.force @ gamma / lift == pytest.approx(force, abs=2e-4)
    assert (rows.moment + 0.175 * rows.force) @ gamma / lift == pytest.approx(moment, abs=2e-4)


# --- surfaces at an end of the body --------------------------------------------


def _at_the_end(kind, distance, sweep):
    """Return a tail plane behind x = 5 m or a canard ahead of x = -5 m at this distance [m], negative inside the body."""
    station = 5.0 + distance if kind == "tail" else -5.8 - distance
    return _swept_tail(False, station, 0.8, np.radians(sweep))


@pytest.mark.parametrize("kind", ["tail", "canard"])
@pytest.mark.parametrize("end", _ENDS)
@pytest.mark.parametrize("sweep, n_chord", [(0.0, 6), (30.0, 6), (-25.0, 1), (0.0, 1)])
def test_load_has_no_step_when_a_surface_leaves_the_body(kind, end, sweep, n_chord):
    """The load of a crossing surface tends to the load of a surface that clears the body.

    The circulation is the same on both sides of this place. Before, the body
    got no force from a crossing surface, so its load had a step.
    """
    from ventorum.bodies.lattice import _crosses_body

    body, settings = _fuselage(end, nose=kind == "canard"), _settings(8, n_chord)

    def lattice(distance):
        surfaces = [_at_the_end(kind, distance, sweep)]
        return make_solver("vlm").build(vt.Aircraft(surfaces=surfaces), settings, vt.FlightCondition())

    low, high, loads = -0.2, 0.3, []
    for _ in range(40):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if _crosses_body(lattice(middle).surfaces[0], body) else (low, middle)
    _, gamma = _solve(_at_the_end(kind, low, sweep), settings)
    for distance, crosses in ((low - 1e-6, True), (high + 1e-6, False)):
        outer = _outer(body, lattice(distance), [crosses])
        assert outer.clears.all() == (not crosses) and outer.pushes.all()
        for rows in (induced.direct_rows(outer), induced.image_rows(outer, GroundPlane([0.0, 0.0, 1.0], -2.0))):
            loads.append([rows.force @ gamma, rows.moment @ gamma])
    np.testing.assert_allclose(loads[:2], loads[2:], rtol=0, atol=1e-4)
    assert abs(loads[0][0]) > 1e-3


@pytest.mark.parametrize("method", ("vlm", "linear"))
def test_canard_leaves_the_nose_in_small_steps(method):
    """The slope of the pitching moment changes by less than 0.03 per rad when the canard moves by 2 cm. Before: 0.15."""
    settings, slopes = _settings(12, 6 if method == "vlm" else 1, method), []
    for distance in np.arange(-0.9, 0.1, 0.02) + 0.003:
        aircraft = _aircraft(surfaces=[_wing(), _at_the_end("canard", distance, 0.0)], bodies=[_fuselage("blunt end", nose=True)])
        result = vt.analyze(aircraft, vt.FlightCondition(alpha=0.03), settings)
        slopes.append(result.details["body_induced_loads"][0].Cm / 0.03)
    assert np.max(np.abs(np.diff(slopes))) < 0.03, slopes


def test_part_of_the_chord_outside_the_body():
    """The part grows from zero to one with the distance. It sets the force, and the factor K falls to one."""
    body, gains = _fuselage("blunt end"), []
    for distance, part in ((-1.0, 0.0), (-0.8, 0.0), (-0.6, 0.25), (-0.4, 0.5), (-0.1, 0.875)):
        lattice, gamma = _solve(_at_the_end("tail", distance, 0.0), _settings(8, 4))
        outer = _outer(body, lattice, [True])
        assert outer.exposed == pytest.approx(np.full(len(outer.exposed), part), abs=1e-12)
        assert outer.partial[0] == (part > 0.0) == outer.pushes.all() == bool(induced.direct_rows(outer).force.any())
        gains.append(outer.gain[0])
    assert np.all(np.diff(gains) < 0.0) and 1.0 < gains[-1] < 1.02
    # Both ends of a short pod are inside the chord. The pod is beside the plane of symmetry.
    lattice, _ = _solve(_wing())
    pod = SlenderBody([0.2, 0.5, 0.9], [0.0, 0.2, 0.0], [0.0, 0.2, 0.0], position=[0.0, 1.1, 0.0])
    assert _outer(pod, lattice, [True]).exposed == pytest.approx(0.3, abs=1e-12)


# --- fins and pylons ----------------------------------------------------------


def _upright(name, height, chord, position, sweep=0.0, dihedral=np.pi / 2):
    """Return a fin or a pylon with the leading edge of its root at *position* [m]."""
    return _wing(height, chord, name=name, sweep_le=sweep, dihedral=dihedral, is_symmetric=False,
                 position=np.array(position, dtype=float))


def _gull_wing(dihedral, inner=0.7):
    """Return a wing with an inner panel of this length [m] and dihedral [rad] from the plane of symmetry."""
    y, z = inner * np.cos(dihedral), inner * np.sin(dihedral)
    outer = _wing(3.0 - y, name="Outer", position=np.array([0.0, y, z]), is_symmetric=False)
    return [_wing(inner, name="Inner", dihedral=dihedral), outer, outer.mirrored()]


@pytest.mark.parametrize("angle, carries", [(0.0, True), (30.0, True), (59.0, True), (60.0, False), (80.0, False)])
def test_steep_panels_do_not_carry_the_lift_of_the_body(angle, carries):
    """The panels of a gull wing are one surface. An inner panel of 60 deg or more is a pylon."""
    lattice = make_solver("vlm").build(vt.Aircraft(surfaces=_gull_wing(np.radians(angle))), _settings(8, 2),
                                       vt.FlightCondition())
    assert len(set(lattice.strip_core_group)) == 1
    outer = _outer(_spheroid(0.5, 0.25), lattice, [True, False, False])
    np.testing.assert_array_equal(outer.carries, [carries, False, False])
    surface = lattice.strip_surface[lattice.panel_strip]
    np.testing.assert_array_equal(outer.clears, (surface > 0) & (not carries))


@pytest.mark.parametrize("radius", [0.3, 0.5, 0.9])
def test_force_of_the_outer_panels_changes_its_sign_with_the_dihedral(radius):
    """This is the reason for the limit between a panel of a wing and a pylon.

    Beside the body, the outer panels lift the body, and the covered strips
    of the inner panel carry this lift. Above the body, they push it down.
    """
    force = []
    for angle in (0.0, 40.0, 80.0, 89.0):
        lattice, gamma = _solve(_gull_wing(np.radians(angle), 1.4 * radius), _settings(12, 4))
        rows = induced.direct_rows(_outer(_spheroid(radius, 0.25), lattice, [False] * 3))
        panels = lattice.strip_surface[lattice.panel_strip] > 0
        force.append(rows.force[panels] @ gamma[panels])
    assert force[0] > force[1] > 0.0 > force[2] > force[3]


def _held_surfaces(layout):
    """Return a body, the lifting surfaces, and the fin or the pylon that holds one of them.

    The chords are equal at each joint, so the lattice joins the surfaces.
    """
    if layout.startswith("T-tail"):
        sweep, (x, z) = 0.35, (3.6, 1.2)
        tail = _wing(1.1, 0.6, name="Tail", position=np.array([x + z * np.tan(sweep), 0.0, z]))
        if layout == "T-tail":
            return _spheroid(0.5, 0.75), [_wing(), tail], [_upright("Fin", z, 0.6, [x, 0.0, 0.0], sweep)]
        tail.is_symmetric = False
        fins = [_upright("Low fin", 0.7, 0.6, [x, 0.0, 0.0], sweep),
                _upright("High fin", 0.5, 0.6, [x + 0.7 * np.tan(sweep), 0.0, 0.7], sweep)]
        return _spheroid(0.5, 0.75), [_wing(), tail, tail.mirrored()], fins
    height = 1.3 * 0.9
    pylon = _upright("Pylon", height, 1.0, [0.0, 0.0, 0.0])
    if layout == "wing on a pylon":
        return _spheroid(0.9, 0.25), [_wing(height=height)], [pylon]
    outer = _wing(1.5, height=height, name="Outer", is_symmetric=False)
    outer.position[1] = 1.5
    return _spheroid(0.9, 0.25), [_wing(1.5, height=height), outer, outer.mirrored()], [pylon]


@pytest.mark.parametrize("layout", ["T-tail", "T-tail of two halves", "wing on a pylon", "wing of three panels"])
@pytest.mark.parametrize("condition", [{}, dict(q=0.2, h=1.5)])
def test_fin_or_pylon_without_circulation_changes_nothing(layout, condition):
    """A tail plane on a fin and a wing on a pylon clear the body, as without the fin or the pylon.

    The first fin or pylon has strips that are not narrower than those of the
    surface on it. The second one has narrower strips. They set the vortex
    core of all the strips at the joint, and this changes the loads a little.
    """
    body, surfaces, narrow = _held_surfaces(layout)
    wide = [holder.clone() for holder in narrow]
    for holder in wide:
        holder.n_panels, holder.spacing = 4, "uniform"
    case = vt.FlightCondition(alpha=0.05, **condition)
    free, *others = (vt.analyze(_aircraft(surfaces=surfaces + extra, bodies=[body]), case, _settings(20, 4))
                     for extra in ([], wide, narrow))
    first = free.details["body_induced_loads"][0]
    assert first.CL < 0.0
    for held, limit in zip(others, (1e-9, 2e-4)):
        groups = [len(set(result.details["lattice"].strip_core_group)) for result in (free, held)]
        assert groups[0] == groups[1]
        for key in ("CL", "Cm"):
            assert getattr(held.totals, key) == pytest.approx(getattr(free.totals, key), rel=limit)
        second = held.details["body_induced_loads"][0]
        np.testing.assert_allclose([second.CL, second.Cm], [first.CL, first.Cm], rtol=limit)
        # A fin in the plane of the body axis gives no load, so it needs no note.
        assert _load_notes(held) == _load_notes(free)


def _load_notes(result):
    """Return the trust notes on the load in the field of the surfaces."""
    return [note for note in result.totals.trust.warnings if note.startswith("Body load in the field of the surfaces")]


def test_fin_with_a_small_inclination_changes_little():
    """A fin with a dihedral of 1.57 rad is vertical too: the body keeps the force from the tail plane."""
    body, surfaces, (fin,) = _held_surfaces("T-tail")
    fin.dihedral = 1.57
    free, held = (vt.analyze(_aircraft(surfaces=surfaces + extra, bodies=[body]), vt.FlightCondition(alpha=0.05),
                             _settings(10, 4)) for extra in ([], [fin]))
    first, second = (result.details["body_induced_loads"][0] for result in (free, held))
    np.testing.assert_allclose([second.CL, second.Cm], [first.CL, first.Cm], rtol=1e-4)
    assert _load_notes(held) == _load_notes(free)


def test_left_fin_does_not_need_a_mirror_copy():
    """A left fin with its own position has the rows of the mirror copy of the right fin."""
    right = _upright("Right", 1.0, 0.8, [1.0, 0.2, 0.0], 0.3)
    left, rows = _upright("Left", 1.0, 0.8, [1.0, -0.2, 0.0], 0.3), []
    for other in (right.mirrored(), left):
        lattice = make_solver("vlm").build(vt.Aircraft(surfaces=[right, other]), _settings(8, 2), vt.FlightCondition())
        outer = _outer(_spheroid(0.5, 0.25), lattice, [True, True])
        assert not outer.carries.any() and np.all(outer.junction[..., 2] < 1.0)
        moment = induced.direct_rows(outer).moment
        rows.append([np.sort(np.abs(moment[lattice.strip_surface[lattice.panel_strip] == k])) for k in (0, 1)])
    np.testing.assert_allclose(rows[0][1], rows[0][0], rtol=1e-9)
    np.testing.assert_allclose(rows[1], rows[0], rtol=1e-9)


def _twin_fins(cant=0.0, offset=0.2, station=3.1):
    """Return two fins with their roots inside the body, *offset* [m] beside its axis, and *cant* [deg] outward."""
    fin = _upright("Fin", 1.2, 0.7, [station, offset, 0.0], dihedral=np.radians(90.0 - cant))
    return [fin, fin.mirrored()]


def _polygon_load(body, lattice, gamma):
    """Return the force and the moment about the origin of a round body, from polygons and the kernels of the lattice.

    This is the complete two-term model with gain one: the field of the
    exposed vortices and of the vortices around the body on its skin, and the
    force of the stream (1 + k1) V on the latter. The body is on the x axis,
    and the wake is parallel to it. A bound vortex starts or ends in the body
    at most once.
    """
    points, weights = induced.axis_rule(body)
    k1, ahead = induced.inertia_factors(body)[0], np.array([[1.0, 0.0, 0.0]])
    inside = 0.25 * np.pi * np.interp(np.stack((lattice.a, lattice.b))[..., 0], body.x, body.width)**2 > np.pi * np.sum(
        np.stack((lattice.a, lattice.b))[..., 1:]**2, axis=2)
    force = moment = 0.0
    for j, circulation in enumerate(gamma):
        ends, aft, wash = [lattice.a[j], lattice.b[j]], [lattice.a_te[j], lattice.b_te[j]], 0.0
        for side, sign in ((0, -1.0), (1, 1.0)):
            if not inside[side, j]:
                wash = wash + sign * (segment_velocity(points, ends[side][None], aft[side][None], 0.0)[:, 0, 2]
                                      + ray_velocity(points, aft[side][None], ahead, 0.0)[:, 0, 2])
        if inside[:, j].all():
            continue
        if inside[:, j].any():
            # Bisect for the skin point, then go on the skin to the crown or to the keel.
            side = int(inside[1, j])
            low, high = ends[side], ends[1 - side]
            for _ in range(60):
                middle = 0.5 * (low + high)
                in_body = np.hypot(middle[1], middle[2]) < 0.5 * np.interp(middle[0], body.x, body.width)
                low, high = (middle, high) if in_body else (low, middle)
            skin, radius = 0.5 * (low + high), np.hypot(middle[1], middle[2])
            ends[side] = skin
            angle = np.linspace(np.arctan2(skin[2], skin[1]), np.copysign(0.5 * np.pi, skin[2]), 801)
            arc = np.column_stack((np.full(801, skin[0]), radius * np.cos(angle), radius * np.sin(angle)))
            arc = arc if side == 1 else arc[::-1]
            wash = wash + segment_velocity(points, arc[:-1], arc[1:], 0.0).sum(axis=1)[:, 2]
            slope = np.interp(skin[0] + 1e-6, body.x, body.width) - np.interp(skin[0] - 1e-6, body.x, body.width)
            slope, middle, line = slope / 4e-6, 0.5 * (arc[1:] + arc[:-1]), np.diff(arc, axis=0)
            stream = np.column_stack((np.ones(800), slope * middle[:, 1:] / radius)) * (1.0 + k1) / (1.0 + slope**2)
            lift = np.cross(stream, line)
            force += circulation * lift[:, 2].sum()
            moment += circulation * np.cross(middle, lift)[:, 1].sum()
        wash = wash + segment_velocity(points, ends[0][None], ends[1][None], 0.0)[:, 0, 2]
        force -= circulation * (weights[:, 0] @ wash)
        moment += circulation * (weights[:, 1] @ wash)
    return force, moment


@pytest.mark.parametrize("cant", [0.0, 15.0, 29.0])
def test_fins_beside_the_axis_give_the_load_of_the_model(cant):
    """The strips of two fins do not span the body between them, so the body gets the force that they do not carry.

    The load is that of the complete two-term model minus the lift of the
    covered strips at their bound vortices. The tail plane on the fins keeps
    its own load.
    """
    body = SlenderBody([-3.2, 0.0, 2.0, 4.8], [0.0, 1.0, 1.0, 0.1], [0.0, 1.0, 1.0, 0.1])
    top = 0.2 + 1.2 * np.sin(np.radians(cant))
    tail = _wing(top, 0.7, 1.2 * np.cos(np.radians(cant)), name="Tail")
    tail.position[0] = 3.1
    lattice, gamma = _solve([*_twin_fins(cant), tail], _settings(8, 3))
    outer = _outer(body, lattice, [True, True, False])
    assert len(set(lattice.strip_core_group)) == 1 and not outer.carries.any()
    np.testing.assert_array_equal(outer.upright, [True, True, False])
    rows = induced.direct_rows(outer)
    force, moment = _polygon_load(body, lattice, gamma)
    t = (np.arange(2000) + 0.5) / 2000
    points = lattice.a[:, None] + t[:, None] * (lattice.b - lattice.a)[:, None]
    covered = np.hypot(points[..., 1], points[..., 2]) < 0.5 * np.interp(points[..., 0], body.x, body.width)
    lift = (gamma * (lattice.b - lattice.a)[:, 1])[:, None] * covered / 2000
    fins = lattice.strip_surface[lattice.panel_strip] < 2
    assert abs(rows.force[fins] @ gamma[fins]) > 0.01 and (abs(lift.sum()) > 0.005) == (cant > 0.0)
    assert rows.force @ gamma == pytest.approx(force - lift.sum(), abs=2e-4)
    assert rows.moment @ gamma == pytest.approx(moment + (lift * points[..., 0]).sum(), abs=5e-4)


@pytest.mark.parametrize("dihedral", [45.0, 65.0, 80.0])
def test_strips_of_a_v_tail_carry_the_lift_of_the_body(dihedral):
    """The covered strips of a V-tail meet at the axis and span the body, for each inclination: a couple, no force."""
    tail = _wing(1.2, 0.7, dihedral=np.radians(dihedral), name="V-tail", position=np.array([3.1, 0.0, 0.0]))
    lattice, gamma = _solve([tail], _settings(8, 3))
    outer = _outer(_spheroid(0.5, 0.75), lattice, [True])
    rows = induced.direct_rows(outer)
    assert not outer.upright.any() and not rows.force.any() and outer.gain[0] > 1.2
    assert abs(rows.moment @ gamma) > 0.0


@pytest.mark.parametrize("method", ("vlm", "linear", "nonlinear"))
def test_force_of_twin_fins_is_a_part_of_the_totals(method):
    """The force has an arm to the reference point. The side force and the lateral moments of the body stay zero."""
    settings, case = _settings(8, 3 if method == "vlm" else 1, method), vt.FlightCondition(alpha=0.05)
    surfaces, records = [_wing(), *_twin_fins(20.0)], []
    for point in ([0.25, 0.0, 0.0], [-1.0, 0.3, 0.4]):
        aircraft = _aircraft(surfaces=surfaces, bodies=[_spheroid(0.5, 0.75)], ref_point=np.array(point))
        clean = vt.analyze(replace(aircraft, bodies=[]), case, settings).totals
        result = vt.analyze(aircraft, case, settings)
        load, = result.details["body_induced_loads"]
        assert load.CL > 0.001 and load.CY == load.Cl == load.Cn == 0.0
        assert result.totals.CL == pytest.approx(clean.CL + load.CL, rel=1e-12)
        records.append(load)
    assert records[0].CL == records[1].CL
    assert records[1].Cm == pytest.approx(records[0].Cm - 1.25 * records[0].CL / np.cos(case.alpha), rel=1e-12)
    # The wing alone gives a couple.
    wing = vt.analyze(_aircraft(surfaces=surfaces[:1], bodies=[_spheroid(0.5, 0.75)]), case, settings)
    assert wing.details["body_induced_loads"][0].CL == 0.0


# --- ground ------------------------------------------------------------------

#: Radius [m], station of the body centre [m], height [m] and K M(P) [1/rad].
_GROUND = [(0.5, 0.25, 1.0, -0.1321), (0.5, -1.0, 1.0, 0.0907), (0.9, 0.25, 1.5, -0.4790)]


@pytest.mark.parametrize("radius, centre, height, moment", _GROUND)
def test_image_field(radius, centre, height, moment):
    """The plane is parallel to the body axis, at a small incidence of the flow."""
    plane = GroundPlane([0.0, 0.0, 1.0], -height)
    aircraft = vt.Aircraft(surfaces=[_wing()])
    settings = replace(_settings(48, 8), wake_alignment="freestream")
    case = vt.FlightCondition(V_inf=_SPEED, alpha=1e-4)
    details = make_solver("vlm").solve(aircraft, case, settings, ground=plane).details
    gamma = details["gamma"] / (_SPEED * np.sin(case.alpha))
    outer = _outer(_spheroid(radius, centre), details["lattice"], [True])
    direct, image = induced.direct_rows(outer), induced.image_rows(outer, plane)
    rows = induced.InducedRows(direct.force + image.force, direct.moment + image.moment)
    assert not rows.force.any()
    assert _complete(outer, gamma, rows) == pytest.approx(moment, abs=0.003)
    far = induced.image_rows(outer, GroundPlane([0.0, 0.0, 1.0], -1000.0))
    assert abs(far.moment @ gamma) / 3.0 < 1e-4


# --- lattice solvers ---------------------------------------------------------

_METHODS = ("vlm", "linear", "nonlinear")


def _swept(semi_span, taper=1.0, sweep=0.0, height=0.0):
    """Return a wing with a root chord of 1 m and its area, mean chord and reference point.

    *sweep* is the sweep of the quarter-chord line [deg].
    """
    slope = np.tan(np.radians(sweep)) + 0.25 * (1.0 - taper) / semi_span
    airfoil = vt.LinearAirfoil(a0=2.0 * np.pi, alpha_L0=0.0, Cd0=0.0, Cm0=0.0)
    wing = _wing(semi_span, height=height, sweep_le=np.arctan(slope),
                 sections=[vt.WingSection(y_frac=y, chord=c, airfoil=airfoil) for y, c in ((0.0, 1.0), (1.0, taper))])
    chord = 2.0 / 3.0 * (1.0 + taper + taper**2) / (1.0 + taper)
    station = semi_span / 3.0 * (1.0 + 2.0 * taper) / (1.0 + taper) * slope + 0.25 * chord
    return wing, dict(S_ref=semi_span * (1.0 + taper), c_ref=chord, b_ref=2.0 * semi_span,
                      ref_point=np.array([station, 0.0, height]))


def _two_half_spheroids(radius, joint, nose, tail, intervals=60):
    angle = np.linspace(0.0, 0.5 * np.pi, intervals + 1)
    x = np.concatenate((joint - nose * np.cos(angle), joint + tail * np.sin(angle)[1:]))
    size = 2.0 * radius * np.concatenate((np.sin(angle), np.cos(angle)[1:]))
    size[[0, -1]] = 0.0
    return SlenderBody(x, size, size)


#: Body, wing (semi-span [m], taper, sweep [deg], height [m]), K, and the
#: increment K M(P) - M_c(P) of the pitching moment [1/rad].
_LAYOUTS = {
    "tau 0.1": (_spheroid(0.3, 0.25), (3.0,), 1.0770, -0.0895),
    "tau 0.167": (_spheroid(0.5, 0.25), (3.0,), 1.1326, -0.2428),
    "wing aft": (_spheroid(0.5, -1.0), (3.0,), 1.1255, 0.0132),
    "wing ahead": (_spheroid(0.5, 2.0), (3.0,), 1.1183, -0.5910),
    "tau 0.3": (_spheroid(0.9, 0.25), (3.0,), 1.2528, -0.7257),
    "tau 0.3, wing aft": (_spheroid(0.9, -1.5), (3.0,), 1.2246, 0.3078),
    "fineness 13": (_spheroid(0.5, 0.25, 6.5), (3.0,), 1.1326, -0.4131),
    "aspect ratio 12": (_spheroid(0.5, 0.25), (6.0,), 1.0636, -0.0617),
    "sweep 35 deg": (_spheroid(0.5, 0.25), (3.0, 1.0, 35.0), 1.1321, -0.3436),
    "taper 0.5": (_spheroid(0.5, 0.25), (3.0, 0.5), 1.1326, -0.4284),
    "raised wing": (_spheroid(0.5, 0.25), (3.0, 1.0, 0.0, 0.35), 1.1326, -0.2384),
    "two half spheroids": (
        _two_half_spheroids(0.828707, 0.5, 0.555470 * 18.854302, 0.444530 * 18.854302),
        (3.724171, 0.742365, 29.980733), 1.1816, -1.4709),
    "swept and tapered": (_spheroid(0.807810, 0.5 + 7.530218 * (1.0 - 2.0 * 0.503481), 7.530218),
                          (4.463850, 0.614966, 28.919953), 1.1449, -1.1671),
}


@pytest.mark.parametrize("name", _LAYOUTS)
def test_reference_layouts(name):
    body, shape, gain, increment = _LAYOUTS[name]
    wing, reference = _swept(*shape)
    aircraft = vt.Aircraft(surfaces=[wing], bodies=[body], **reference)
    result = vt.analyze(aircraft, vt.FlightCondition(alpha=0.03), _settings(48, 8))
    load, = result.details["body_induced_loads"]
    assert load.Cm / np.sin(0.03) == pytest.approx(increment, abs=0.002)
    outer, = result.details["lattice"].geom_cache["body_model"].field.outer
    np.testing.assert_allclose(outer.gain, gain, atol=1e-4)


def _aircraft(tail_height=None, **changes):
    surfaces = [_wing()]
    if tail_height is not None:
        surfaces.append(_wing(1.2, 0.6, tail_height, name="Tail"))
        surfaces[-1].position[0] = 3.2
    options = dict(surfaces=surfaces, bodies=[_spheroid(0.5, 0.25)], S_ref=6.0, c_ref=1.0, b_ref=6.0,
                   ref_point=np.array([0.25, 0.0, 0.0]))
    return vt.Aircraft(**(options | changes))


@pytest.mark.parametrize("method", _METHODS)
def test_crossing_surfaces_change_the_pitching_moment_only(method):
    """Every other output keeps its bits: loads, drag, span loads and circulation."""
    settings = _settings(12, 4 if method == "vlm" else 1, method)
    case = vt.FlightCondition(alpha=0.05, beta=0.03, p=0.2, q=0.1, r=0.05)
    aircraft = _aircraft(0.0)
    clean = vt.analyze(replace(aircraft, bodies=[]), case, settings)
    result = vt.analyze(aircraft, case, settings)
    np.testing.assert_array_equal(result.details["gamma"], clean.details["gamma"])
    isolated, = result.details["body_loads"]
    load, = result.details["body_induced_loads"]
    assert isolated.CL == isolated.CY == 0.0 != load.Cm
    assert not load.force.any() and not load.moment[[0, 2]].any()
    for key in ("CL", "CY", "CDi", "CDi_nearfield", "e", "CY_farfield", "Cn_trefftz"):
        assert getattr(result.totals, key) == getattr(clean.totals, key), key
    assert result.totals.Cl == clean.totals.Cl + isolated.Cl and result.totals.Cn == clean.totals.Cn + isolated.Cn
    assert result.totals.Cm == clean.totals.Cm + isolated.Cm + load.Cm
    moment = result.details["loads"].extras["moment_total_geometry_axes"]
    scale = 0.5 * case.rho * case.V_inf**2 * 6.0
    assert moment[1] / scale == pytest.approx(result.totals.Cm, rel=1e-12)
    np.testing.assert_array_equal(result.details["loads"].extras["force_total_body"],
                                  clean.details["loads"].extras["force_total_body"] + isolated.force)
    for left, right in zip(result.spanwise, clean.spanwise, strict=True):
        for key in ("gamma", "Cl", "local_lift", "Cd_i", "alpha_i"):
            np.testing.assert_array_equal(getattr(left, key), getattr(right, key))


@pytest.mark.parametrize("method", _METHODS)
def test_reference_point_and_clear_surface(method):
    """A couple does not depend on the reference point. The force of a clear tail has an arm."""
    settings = _settings(12, 4 if method == "vlm" else 1, method)
    case = vt.FlightCondition(alpha=0.05, beta=0.03)
    for height in (0.0, 0.75):
        records = [vt.analyze(_aircraft(height, ref_point=np.array(point)), case, settings)
                   for point in ([0.25, 0.0, 0.0], [-1.0, 0.3, 0.4])]
        first, second = (record.details["body_induced_loads"][0] for record in records)
        if height == 0.0:
            assert first.Cm == second.Cm and first.CL == 0.0
            continue
        assert first.CL == second.CL != 0.0
        assert second.Cm == pytest.approx(first.Cm - 1.25 * first.CL / np.cos(case.alpha), rel=1e-12)
        assert first.CY == first.Cl == first.Cn == 0.0 and not first.moment[[0, 2]].any()
        # The force is along the lift direction. It is a separate part of the lift.
        lift = np.array([-np.sin(case.alpha), 0.0, np.cos(case.alpha)])
        scale = 3.0 * case.rho * case.V_inf**2
        np.testing.assert_allclose(first.force, first.CL * scale * lift, rtol=1e-12, atol=1e-14)
        surfaces = records[0].details["loads"].strip_force.sum(axis=0) @ lift / scale
        assert records[0].totals.CL - first.CL == pytest.approx(surfaces, rel=1e-12)


def test_lifting_lines_agree_with_the_lattice():
    values = []
    for method in _METHODS:
        settings = _settings(24, 8 if method == "vlm" else 1, method)
        result = vt.analyze(_aircraft(), vt.FlightCondition(alpha=0.04), settings)
        values.append(result.details["body_induced_loads"][0].Cm / np.sin(0.04))
    assert values[0] == pytest.approx(-0.2428, abs=0.003)
    assert values[1] == pytest.approx(values[0], abs=0.02) and values[2] == pytest.approx(values[0], abs=0.02)


@pytest.mark.parametrize("method", _METHODS)
def test_sweep_and_batch_match_single(method):
    """Sweeps and mixed batches give the load of a single solve."""
    settings = replace(_settings(8, 3 if method == "vlm" else 1, method), tolerance=1e-13)
    aircraft = _aircraft(0.75)
    aircraft.compute_reference_values()
    solver = make_solver(method)
    cases = [vt.FlightCondition(alpha=a) for a in (0.02, 0.05)]
    cases += [replace(case, h=2.5, beta=0.02) for case in cases]
    lattice = solver.build(aircraft, settings, cases[0])
    batch = solver.solve_batch(lattice, cases, settings, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref,
                               ref_point=aircraft.moment_reference(), continuation=False)
    sweep = vt.analyze_sweep(aircraft, np.degrees([0.02, 0.05]), settings=settings)
    for index, result in enumerate((*batch, *sweep)):
        single = vt.analyze(aircraft, cases[index % 4], settings)
        for key in ("body_loads", "body_induced_loads"):
            for left, right in zip(result.details[key], single.details[key], strict=True):
                np.testing.assert_allclose(left.force, right.force, rtol=1e-11, atol=1e-13)
                np.testing.assert_allclose(left.moment, right.moment, rtol=1e-11, atol=1e-13)
        assert result.totals.Cm == pytest.approx(single.totals.Cm, rel=1e-11)
        assert result.totals.CL == pytest.approx(single.totals.CL, rel=1e-11)
    assert batch[2].details["body_induced_loads"][0].Cm != batch[0].details["body_induced_loads"][0].Cm


def test_rows_are_calculated_once_per_geometry_and_plane(monkeypatch):
    from ventorum.bodies import lattice as body_lattice
    from ventorum.geometry import lattice_cache

    lattice_cache.clear()
    count = {"direct_rows": 0, "image_rows": 0, "_crosses_body": 0}
    for name in count:
        original = getattr(body_lattice, name)

        def counted(*args, original=original, name=name):
            count[name] += 1
            return original(*args)

        monkeypatch.setattr(body_lattice, name, counted)
    aircraft, settings = _aircraft(), _settings(8, 3)
    vt.analyze_sweep(aircraft, [1.0, 2.0, 3.0], settings=settings)
    first = vt.analyze(aircraft, vt.FlightCondition(alpha=0.03), settings)
    assert count == {"direct_rows": 1, "image_rows": 0, "_crosses_body": 1}
    for height in (2.0, 3.0, 2.0):
        vt.analyze(aircraft, vt.FlightCondition(alpha=0.03, h=height), settings)
    assert count == {"direct_rows": 1, "image_rows": 2, "_crosses_body": 1}
    # Another body or another wing has other rows. The first rows stay correct.
    aircraft.bodies[0].width *= 1.1
    aircraft.bodies[0].height *= 1.1
    second = vt.analyze(aircraft, vt.FlightCondition(alpha=0.03), settings)
    aircraft.surfaces[0].position[0] += 0.1
    third = vt.analyze(aircraft, vt.FlightCondition(alpha=0.03), settings)
    assert count["direct_rows"] == 3
    again = vt.analyze(_aircraft(), vt.FlightCondition(alpha=0.03), settings)
    moments = [result.details["body_induced_loads"][0].Cm for result in (first, second, third, again)]
    assert moments[0] == moments[3] and len(set(moments)) == 3


def test_changed_lattice_uses_its_own_vortices():
    """A copy of the lattice with moved nodes does not use the coefficients of the first geometry."""
    settings, case = _settings(8, 3), vt.FlightCondition(alpha=0.03)
    aircraft = _aircraft()
    details = vt.analyze(aircraft, case, settings).details
    shift = np.array([0.4, 0.0, 0.0])
    aircraft.surfaces[0].position = aircraft.surfaces[0].position + shift
    expected = vt.analyze(aircraft, case, settings)
    lattice = details["lattice"]
    moved = replace(lattice, surfaces=[replace(s, edge_le=s.edge_le + shift, edge_te=s.edge_te + shift)
                                       for s in lattice.surfaces],
                    **{name: getattr(lattice, name) + shift for name in (
                        "a", "b", "a_te", "b_te", "cp", "qc_mid", "le_left", "le_right", "te_left", "te_right")})
    loads = vt.compute_loads(moved, details["gamma"], case, 6.0, 6.0, 1.0, ref_point=details["ref_point"],
                             wake_dir=details["wake_dir"])
    actual, = loads.extras["body_induced_loads"]
    assert actual.Cm == pytest.approx(expected.details["body_induced_loads"][0].Cm, rel=1e-9)
    assert abs(actual.Cm - details["body_induced_loads"][0].Cm) > 0.02 * abs(actual.Cm)


def test_ground_limit_and_height():
    """Far above the ground the load is that of free air. Near the ground the image reduces the couple."""
    settings, case = _settings(12, 4), vt.FlightCondition(alpha=0.03)
    free, far, near = (vt.analyze(_aircraft(), replace(case, h=h), settings).details["body_induced_loads"][0].Cm
                       for h in (None, 1000.0, 1.0))
    assert far == pytest.approx(free, abs=1e-4 * case.alpha)
    assert free < 0.0 and 0.4 < near / free < 0.7


@pytest.mark.parametrize("method", _METHODS)
def test_derivatives_and_trim_have_the_new_moment(method):
    """The static margin and the trim follow the pitching moment of the solves."""
    from ventorum.core.datatypes import ControlSurface

    settings = _settings(8, 3 if method == "vlm" else 1, method)
    aircraft = _aircraft(0.0)
    aircraft.surfaces[1].controls = [ControlSurface(name="elevator", eta_start=0.0, eta_end=1.0, hinge_x_c=0.7)]
    case = vt.FlightCondition(alpha=0.03)
    step = np.radians(0.5)
    low, high = (vt.analyze(aircraft, replace(case, alpha=case.alpha + d), settings) for d in (-step, step))
    slope = {key: (getattr(high.totals, key) - getattr(low.totals, key)) / (2.0 * step) for key in ("CL", "Cm")}
    result = vt.static_derivatives(aircraft, case, settings)
    assert result.derivatives["Cm_alpha"] == pytest.approx(slope["Cm"], rel=1e-9)
    assert result.neutral_point_x == pytest.approx(0.25 - slope["Cm"] / slope["CL"], rel=1e-9)
    clean = vt.static_derivatives(replace(aircraft, bodies=[]), case, settings)
    parts = [(high.details[key][0].Cm - low.details[key][0].Cm) / (2.0 * step)
             for key in ("body_loads", "body_induced_loads")]
    assert result.derivatives["Cm_alpha"] - clean.derivatives["Cm_alpha"] == pytest.approx(sum(parts), rel=1e-9)
    assert parts[0] > 1.0 and parts[1] < -0.1
    trimmed = vt.trim(aircraft, case, settings, CL_target=0.3, pitch_control="elevator")
    assert trimmed.converged and abs(trimmed.result.totals.Cm) < 1e-7
    assert abs(trimmed.result.details["body_induced_loads"][0].Cm) > 1e-3


# --- trust notes -------------------------------------------------------------


def _field_notes(aircraft, method="vlm", **condition):
    """Return the notes on the load in the field of the surfaces, without the common note."""
    import warnings

    settings = _settings(8, 3 if method == "vlm" else 1, method)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = vt.analyze(aircraft, vt.FlightCondition(**({"alpha": 0.03} | condition)), settings)
    prefix = "Body load in the field of the surfaces"
    assert not any(prefix in str(item.message) for item in record)
    notes = [note for note in result.totals.trust.warnings if note.startswith(prefix)]
    assert notes == [note for note in result.details["notes"] if note.startswith(prefix)]
    assert "fineness 4.4 to 13" in notes[0] and "0.05 per rad or 25 %" in notes[0]
    assert "a wing aspect ratio of 4 to 12" in notes[0]
    return notes[1:], result


@pytest.mark.parametrize("method", _METHODS)
def test_common_note_does_not_change_the_score(method):
    notes, result = _field_notes(_aircraft(0.0), method)
    assert notes == []
    clean = vt.analyze(_aircraft(0.0, bodies=[]), vt.FlightCondition(alpha=0.03),
                       _settings(8, 3 if method == "vlm" else 1, method)).totals.trust
    trust = result.totals.trust
    assert (trust.score, trust.rating, trust.factors) == (clean.score, clean.rating, clean.factors)
    assert not any("Body load" in note for note in clean.warnings)


def test_notes_name_each_value_outside_the_comparison():
    def outside(**changes):
        condition = changes.pop("condition", {})
        notes, _ = _field_notes(_aircraft(**changes), **condition)
        assert len(notes) == 1 and "is outside the comparison: " in notes[0], notes
        return notes[0].split("is outside the comparison: ")[1]

    slender = _spheroid(0.25, 0.25)
    assert outside(bodies=[slender]) == "fineness 16 (checked 4.4 to 13)."
    assert outside(bodies=[_spheroid(0.5, 0.25, 2.1)]) == "fineness 4.2 (checked 4.4 to 13)."
    assert _field_notes(_aircraft(bodies=[_spheroid(0.5, 0.25, 2.2)]))[0] == []
    # The limits of the aspect ratio also apply near the ground.
    for condition in ({}, dict(h=1.0)):
        for semi_span, ratio in ((1.5, 3), (6.5, 13)):
            low = outside(surfaces=[_wing(semi_span)], bodies=[_spheroid(0.3, 0.25, 3.0)], condition=condition)
            assert low == f"aspect ratio {ratio} at 'Wing' (checked 4 to 12)."
    flat = _ellipsoid(0.5, 0.25, 0.5)
    assert outside(bodies=[flat]) == "section height / width 0.5 (checked 0.6 to 1.5)."
    assert "height / body radius 0.8 at 'Wing' (checked up to 0.7)" in outside(surfaces=[_wing(height=0.4)])
    wide = outside(bodies=[_spheroid(0.95, 0.25, 6.0)])
    assert wide.startswith("body radius / semi-span 0.317 at 'Wing' (checked up to 0.3)")
    assert outside(bodies=[_spheroid(0.5, 0.25, position=[0.0, 0.4, 0.0])]).startswith("a body beside the plane")
    assert outside(bodies=[_spheroid(0.5, 0.25, yaw=0.02)]).startswith("a body beside the plane")
    assert outside(bodies=[_spheroid(0.5, 0.25, separation_x=3.0)]) == "an open end or a separation station."
    for front, end, expected in ((0.5, 0.0, "a blunt nose."), (0.0, 0.5, "an open end or a separation station."),
                                 (0.5, 0.5, "a blunt nose; an open end or a separation station.")):
        sizes = [front, 1.0, 1.0, end]
        assert outside(bodies=[SlenderBody([-3.0, -1.0, 1.5, 4.0], sizes, sizes)]) == expected
    long_nose = SlenderBody([-7.0, 0.0, 1.0, 4.0], [0.0, 1.6, 1.6, 0.0], [0.0, 1.6, 1.6, 0.0])
    assert outside(bodies=[long_nose]) == "a long nose and a short tail at 'Wing' with a large body radius."
    pod = SlenderBody([0.5, 2.5, 7.0], [0.0, 0.9, 0.0], [0.0, 0.9, 0.0])
    assert outside(bodies=[pod]) == "an end of the body inside the chord of 'Wing'."
    near = outside(condition=dict(h=0.7))
    assert near == "ground clearance 0.19 chords (checked down to 0.25)."
    twins = [_spheroid(0.4, 0.25, name=name, position=[0.0, y, 0.0]) for name, y in (("Left", -1.2), ("Right", 1.2))]
    notes, _ = _field_notes(_aircraft(bodies=twins))
    assert [note.split("] ")[0][-5:] for note in notes] == ["[Left", "Right"]
    assert all("more than one body on one surface" in note for note in notes)
    # Bodies with the same name give one note.
    notes, _ = _field_notes(_aircraft(bodies=[replace(body, name="Pod") for body in twins]))
    assert len(notes) == 1


def test_note_of_fins_beside_the_axis():
    """The comparison has no vertical surface, so each one beside the axis gets a note and not the ranges of a wing."""
    notes, _ = _field_notes(_aircraft(surfaces=[_wing(), *_twin_fins(15.0)], bodies=[_spheroid(0.5, 0.75)]))
    assert len(notes) == 1 and notes[0].endswith(
        "[Body] is outside the comparison: the vertical surface 'Fin' beside the body axis; "
        "the vertical surface 'Fin (mirror)' beside the body axis.")
    # A V-tail has its root on the axis, so the ranges of a wing apply to it.
    tail = _wing(1.4, 0.7, dihedral=np.radians(65.0), name="V-tail", position=np.array([3.1, 0.0, 0.0]))
    notes, _ = _field_notes(_aircraft(surfaces=[_wing(), tail], bodies=[_spheroid(0.4, 0.75)]))
    assert len(notes) == 1 and "outside the comparison: height / body radius 0.906 at 'V-tail'" in notes[0]


def test_pylons_do_not_change_the_notes():
    """A wing on a fuselage above two pods is on one body only, also when pylons join the pods to the wing."""
    pod = SlenderBody([-0.4, 0.4, 1.4, 2.4], [0.0, 0.4, 0.4, 0.0], [0.0, 0.4, 0.4, 0.0], name="Pod",
                      position=[0.0, 1.5, -0.5])
    pylon = _upright("Pylon", 0.5, 1.0, [0.0, 1.5, -0.5])
    bodies, settings, notes = [_spheroid(0.5, 0.25), pod, pod.mirrored()], replace(_settings(8, 3), spacing="uniform"), []
    for pylons in ([], [pylon, pylon.mirrored()]):
        result = vt.analyze(_aircraft(surfaces=[_wing(), *pylons], bodies=bodies), vt.FlightCondition(alpha=0.03), settings)
        assert len(set(result.details["lattice"].strip_core_group)) == 1
        notes.append([note for note in result.details["notes"] if "field of the surfaces" in note])
    assert notes[0] == notes[1] and "more than one body" not in " ".join(notes[0])


def test_aspect_ratio_of_a_wing_of_several_surfaces():
    """Two half wings, the panels of a wing with a break and the winglets count as one wing."""
    half, gap = _wing(is_symmetric=False), _wing(2.7, is_symmetric=False, position=np.array([0.0, 0.3, 0.0]))
    tip = _wing(1.5, name="Outer", is_symmetric=False, position=np.array([0.0, 1.5, 0.0]), sections=[
        vt.WingSection(y_frac=y, chord=c) for y, c in ((0.0, 1.0), (1.0, 0.5))])
    winglet = _upright("Winglet", 0.5, 1.0, [0.0, 3.0, 0.0])
    for surfaces, expected in (([_wing()], 6.0), ([half, half.mirrored()], 6.0), ([gap, gap.mirrored()], 6.0),
                               ([_wing(1.5), tip, tip.mirrored()], 6.0 / 0.875),
                               ([_wing(), winglet, winglet.mirrored()], 6.0)):
        lattice = make_solver("vlm").build(vt.Aircraft(surfaces=surfaces), _settings(8, 2), vt.FlightCondition())
        body = _spheroid(0.5, 0.25)
        crosses = [bool(np.min(np.abs(s.edge_le[:, 1])) < 0.5) for s in lattice.surfaces]
        outer = _outer(body, lattice, crosses)
        aspect = [induced.Junction(*side).aspect for k in np.flatnonzero(crosses) for side in outer.junction[k]]
        np.testing.assert_allclose(aspect, expected, rtol=1e-9)


def test_notes_of_clear_surfaces_sideslip_and_ground():
    notes, _ = _field_notes(_aircraft(0.75))
    assert len(notes) == 1 and "a surface that clears it" in notes[0]
    for condition in (dict(beta=0.02), dict(p=0.1), dict(r=0.1)):
        notes, _ = _field_notes(_aircraft(0.0), **condition)
        assert len(notes) == 1 and "The side force, the rolling moment and the yawing moment" in notes[0]
    assert _field_notes(_aircraft(0.0), q=0.1)[0] == []
    # The body is 66 % ahead of the quarter chord of the wing.
    ahead = _aircraft(bodies=[_spheroid(0.5, -1.0)])
    assert _field_notes(ahead)[0] == [] and _field_notes(ahead, h=1.3)[0] == []
    notes, _ = _field_notes(ahead, h=1.0)
    assert len(notes) == 1 and "[Body] is mostly ahead of 'Wing' at a ground clearance of 0.52 chords" in notes[0]
    assert "40 % too small" in notes[0]
    assert _field_notes(_aircraft(), h=1.0)[0] == []
