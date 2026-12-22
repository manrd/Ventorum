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


@pytest.mark.parametrize("profile", ["spheroid", "linear"])
@pytest.mark.parametrize("end", [None, 1.5])
def test_open_ends_match_the_momentum_flux(profile, end):
    """The end terms give the load of the two-term model on the part ahead of the base.

    Integrate the load per unit length for a quadratic upwash directly.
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
        load = (kz - k1) * (body.area_slope(x) * w + body.area(x) * slope) + (1.0 + k1) * body.area(x) * slope
        force += 0.5 * (b - a) * weight @ load
        moment -= 0.5 * (b - a) * weight @ (x * load)
    points, weights = induced.axis_rule(body, 2000)
    w = upwash(points[:, 0])[0]
    assert -weights[:, 0] @ w == pytest.approx(force, rel=1e-5)
    assert weights[:, 1] @ w == pytest.approx(moment, rel=1e-5)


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
                        skin = np.hypot(point[1] / a[0], (point[2] - centre[0]) / b[0])
                        assert skin == pytest.approx(1.0, abs=1e-9) or point[0] == pytest.approx(1.0, abs=1e-12)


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
