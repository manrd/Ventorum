"""Check the line images, loads and ground clearance of slender bodies."""

from dataclasses import fields, replace

import numpy as np
import pytest
from scipy.integrate import quad

import ventorum as vt
from ventorum import gpu
from ventorum.aero.system import ground_plane_from_condition, make_unknown_map
from ventorum.bodies import SlenderBody, check_body_clearance, isolated_loads
from ventorum.core.errors import GroundStrikeError, ValidityError
from ventorum.ground_effect import GroundEffectSweep, analyze_ground_effect
from ventorum.ground_effect.solver import find_bank_strike_limit
from ventorum.solvers.factory import make_solver
from ventorum.solvers.lattice_base import ground_probe_lattice

METHODS = ("vlm", "linear", "nonlinear")


def _settings(method="vlm"):
    return vt.SolverSettings(solver_type=method, n_panels=6, n_chord=3 if method == "vlm" else 1,
                             tolerance=1e-13)


def _body(**changes):
    sizes = [0., 0.4, 0.]
    return SlenderBody(**(dict(x=[-2., 0., 2.], width=sizes, height=sizes, name="Hull") | changes))


def _aircraft(z, **changes):
    tail = vt.LiftingSurface(name="Tail", position=[4., 0., z], semi_span=1.5,
                             sections=[vt.WingSection(y_frac=y, chord=0.6) for y in (0., 1.)])
    body = _body(x=[-3., 1., 6.], **changes)
    return vt.Aircraft(surfaces=[vt.LiftingSurface(), tail], bodies=[body])


def _coefficients(result):
    return [getattr(result.totals, name) for name in ("CL", "CY", "Cl", "Cm", "Cn", "CDi")]


@pytest.mark.parametrize("angles", [(0., 0., 0.), (0.13, -0.07, 0.3), (-0.1, 0.04, -0.22)])
def test_normal_velocity_at_wall(angles):
    from ventorum.bodies.lattice import _body_velocity

    alpha, beta, phi = angles
    body = _body(roll=0.2, yaw=-0.08, pitch=0.05, height=[0., 0.3, 0.],
                 position=[1., 0.5, -0.1], centerline_z=[0., 0.06, 0.])
    fc = vt.FlightCondition(alpha=alpha, beta=beta, phi=phi, h=1., q=0.09)
    ref = np.array([0.2, 0., 0.1])
    plane = ground_plane_from_condition(None, fc, ref)
    points = np.array([[-0.5, 0.7, 0.], [1., -0.3, 0.4], [2., 0.4, 0.]])
    wall = (points + plane.reflect_points(points)) / 2
    real = _body_velocity(body, wall, fc, ref, None)
    both = _body_velocity(body, wall, fc, ref, plane)
    assert np.max(np.abs(real @ plane.normal)) > 1e-6 * fc.V_inf
    assert np.max(np.abs(both @ plane.normal)) < 1e-13 * fc.V_inf
    np.testing.assert_allclose(both, real + plane.reflect_directions(real), rtol=1e-12, atol=1e-14)


def test_spheroid_suction_and_far_field():
    # For S = pi R^2 (1 - x^2/A^2), integrate S'(x) S'(x-d) at fixed d.
    body = _body(profile="spheroid")
    ac = vt.Aircraft(bodies=[body])
    fc = vt.FlightCondition(V_inf=30, alpha=0., rho=1.2)
    a, radius = body.length / 2, body.width[1] / 2
    volume = 4 * np.pi * a * radius**2 / 3

    def suction(h):
        load = vt.analyze(ac, replace(fc, h=h), _settings()).details["body_loads"][0]
        np.testing.assert_allclose(load.force[:2], 0., rtol=0, atol=1e-14)
        np.testing.assert_allclose(load.moment, 0., rtol=0, atol=1e-14)
        assert load.force[2] < 0.
        return -load.force[2]

    h = 0.7

    def kernel(d):
        half = a - d / 2
        return 2 * half * (half**2 / 3 - d**2 / 4) / np.hypot(d, 2*h)**3

    scale = fc.rho * (fc.V_inf * 2 * np.pi * radius**2 / a**2)**2 / (4 * np.pi)
    assert suction(h) == pytest.approx(scale * 4*h * quad(kernel, 0., 2*a, epsabs=1e-14)[0], rel=1e-12)
    far = 100 * body.length
    asymptote = 3 * fc.rho * (fc.V_inf * volume)**2 / (4 * np.pi * (2 * far)**4)
    assert suction(far) == pytest.approx(asymptote, rel=3e-5)
    assert suction(far / 2) / suction(far) == pytest.approx(16., rel=1e-4)


def test_pitch_and_reference_transfer():
    from ventorum.bodies.ground import image_loads

    body = _body()
    ac = vt.Aircraft(bodies=[body])
    fc = vt.FlightCondition(alpha=0.06, h=0.6)
    load = vt.analyze(ac, fc, _settings()).details["body_loads"][0]
    free = isolated_loads(body, fc, ac.S_ref, ac.b_ref, ac.c_ref)
    opposite = vt.analyze(ac, replace(fc, alpha=-fc.alpha), _settings()).details["body_loads"][0]
    plane = ground_plane_from_condition(None, fc)
    assert load.Cm > free.Cm > 0
    assert load.Cm == pytest.approx(-opposite.Cm, rel=1e-12)
    assert load.CL == pytest.approx(opposite.CL, rel=1e-12)
    np.testing.assert_allclose(load.force, plane.normal * (load.force @ plane.normal), atol=1e-13)
    ref = np.array([0.2, -0.1, 0.3])
    moved = make_solver("vlm").solve(ac, fc, _settings(), ground=plane, ref_point=ref)
    shifted = moved.details["body_loads"][0]
    np.testing.assert_allclose(shifted.force, load.force, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(shifted.moment, load.moment - np.cross(ref, load.force), rtol=1e-12, atol=1e-14)
    far = vt.analyze(ac, replace(fc, h=100 * body.length), _settings()).details["body_loads"][0]
    assert abs(far.CL) < 1e-12
    assert far.Cm == pytest.approx(free.Cm, rel=1e-8)
    # The complete source line tends to an axial dipole of strength V times volume.
    # Add the transverse dipole and use their common image at the centre.
    height = 100 * body.length
    plane = ground_plane_from_condition(None, replace(fc, h=height))
    volume = np.pi * 0.2**2 * body.length / 3
    p = fc.V_inf * volume * np.array([1., 0., 2 * fc.alpha])
    n = plane.normal
    u = (p + n * (p @ n)) / (4 * np.pi * (2*height)**3)
    stream = fc.V_inf * np.array([np.cos(fc.alpha), 0., np.sin(fc.alpha)])
    expected = fc.rho * (np.cross(p, u) + np.cross(volume * u * [1., 2., 2.], stream))
    _, moment = image_loads(body, fc, np.zeros(3), plane)
    np.testing.assert_allclose(moment, expected, rtol=1e-4, atol=1e-15)


def test_image_doublet_added_mass_and_wash():
    from ventorum.bodies.lattice import _transverse_velocity

    # A uniform circular line has no sources. Its reflected doublets
    # change the transverse dipole by 2 S times their upwash on the axis.
    a, radius, h = 4., 0.2, 1.
    body = SlenderBody([-a, a], [2*radius]*2, [2*radius]*2)
    fc = vt.FlightCondition(alpha=0.04)
    plane = vt.GroundPlane([0, 0, 1], -h)
    z = 0.35
    target = np.array([[0., 0., z]])
    free = _transverse_velocity(body, target, fc, None)
    both = _transverse_velocity(body, target, fc, None, plane)
    d = 2*h + z
    factor = fc.V_inf * fc.alpha * radius**2
    expected = factor * a * (a*a + 2*d*d) / (d*d * np.hypot(a, d)**3)
    np.testing.assert_allclose(both - free, [[0., 0., expected]], rtol=1e-12, atol=1e-14)
    ac = vt.Aircraft(bodies=[body])
    result = make_solver("vlm").solve(ac, fc, _settings(), ground=plane)
    load = result.details["body_loads"][0]
    isolated = isolated_loads(body, fc, ac.S_ref, ac.b_ref, ac.c_ref)
    # Integral of the finite-line image velocity over the real line [m^2/s].
    integral = factor * (2*a)**2 / ((2*h)**2 * np.hypot(2*a, 2*h))
    change = fc.rho * fc.V_inf * np.cos(fc.alpha) * 2 * np.pi * radius**2 * integral
    assert load.moment[1] - isolated.moment[1] == pytest.approx(change, rel=1e-12)


def test_image_gradient_against_source_pair():
    from ventorum.bodies import line_velocity
    from ventorum.bodies.ground import _image_field

    points = np.array([[0., 0.2, 0.4], [1., -0.3, 0.1]])
    images = np.array([[-0.7, 0.3, -0.9], [0.5, 0.7, -0.5]])
    sources = np.array([0.8, -0.8])
    doublets = np.array([[0.2, -0.2, -0.5], [-0.3, 0.1, -0.2]])
    p = np.array([[0.3, 0.5, -0.1], [0., -0.8, 0.6]])

    def field(step):
        return line_velocity(points + step*p, images, sources, doublets)

    velocity, gradient = _image_field(points, p, images, sources, doublets)
    np.testing.assert_allclose(velocity, field(0.), rtol=1e-12, atol=1e-14)
    h = 0.0005
    expected = (8*(field(h) - field(-h)) - (field(2*h) - field(-2*h))) / (12*h)
    np.testing.assert_allclose(gradient, expected, rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize("method", METHODS)
def test_tail_onset_with_explicit_mirror(method):
    from ventorum.bodies.lattice import _transverse_velocity
    from ventorum.solvers import core

    ac = _aircraft(0.45)
    fc = vt.FlightCondition(alpha=0., h=3.)
    st = _settings(method)
    result = vt.analyze(ac, fc, st)
    assert result.symmetry_used
    lat, gp = result.details["lattice"], result.details["ground"]
    umap = make_unknown_map(lat, True)
    indices = umap.unknown_panels
    strips = lat.panel_strip[indices]
    targets = lat.cp[indices].copy()
    if method != "vlm":
        targets += 0.5 * lat.chord[strips, None] * lat.chord_dir[strips]
    body = ac.bodies[0]
    mirror = replace(body, position=[0., 0., -2 * fc.h])
    wash = _transverse_velocity(body, targets, fc, None)
    image = _transverse_velocity(mirror, targets, fc, None)
    assert np.linalg.norm(image[lat.strip_surface[strips] == 1]) > 1e-6
    onset = np.tile([fc.V_inf, 0., 0.], (len(indices), 1))
    tail = lat.strip_surface[strips] == 1
    onset[tail] += wash[tail] + image[tail]
    gamma = result.details["gamma"][indices]
    if method == "vlm":
        expected = -np.sum(onset * lat.normal_bc[indices], axis=1)
        np.testing.assert_allclose(vt.assemble_system_matrix(ac, fc, st) @ gamma, expected,
                                   rtol=1e-12, atol=1e-14)
    else:
        tensor, = core.llt_velocity_tensors(lat, umap, result.details["wake_dir"][None, :], [gp])
        velocity = onset + np.einsum("ijk,j->ik", tensor, gamma)
        normal = np.sum(velocity * lat.normal[strips], axis=1)
        if method == "linear":
            speed = np.linalg.norm(onset, axis=1)
            lhs = 2 * np.linalg.norm(np.cross(onset, lat.dl[strips]), axis=1) * gamma
            rhs = speed * lat.area[strips] * lat.a0[strips] * normal
        else:
            # The relation of the section plane. The chord axis is normal to the bound vortex.
            axis = np.cross(lat.dl[strips], lat.normal[strips])
            axis /= np.sum(axis * lat.chord_dir[strips], axis=1)[:, None]
            chordwise = np.sum(velocity * axis, axis=1)
            lhs = 2 * gamma
            rhs = (lat.chord[strips] * np.hypot(normal, chordwise) * lat.a0[strips]
                   * np.arctan2(normal, chordwise))
        np.testing.assert_allclose(lhs, rhs, rtol=1e-11, atol=1e-12)


def test_ground_fixed_points_and_truncated_body():
    ac = _aircraft(0.45, separation_x=4.)
    fc = vt.FlightCondition(alpha=0.04, h=2.)
    st = vt.VLMSettings(n_chord=4, n_panels=6, fixed_control_points=True)
    angles = np.linspace(-0.25, 0.25, 11)
    polar = vt.TabulatedAirfoil(alpha=angles, Cl_data=6 * angles, Cd_data=angles**2)
    for section in ac.surfaces[0].sections:
        section.airfoil = polar
    with pytest.warns(RuntimeWarning, match="tabulated"):
        result = vt.analyze(ac, fc, st)
    assert result.details["section_feedback_margin"] > 0.
    assert result.details["body_loads"][0].CL > 0.
    with pytest.raises(GroundStrikeError):
        vt.assemble_system_matrix(ac, replace(fc, h=0.1), st)


def test_truncated_spheroid_image_force_and_moment():
    from ventorum.bodies.ground import image_loads

    body = _body(profile="spheroid", separation_x=0.5)
    fc = vt.FlightCondition(alpha=0., h=1., V_inf=30., rho=1.2)
    plane = ground_plane_from_condition(None, fc)
    force, moment = image_loads(body, fc, np.zeros(3), plane)

    # At zero incidence only the sources contribute to the incident field.
    # Integrate the complete image and the attached part of the real line
    # on separate intervals. Include the couple of the induced dipole.
    a, radius = body.length / 2, body.width[1] / 2
    t, w = np.polynomial.legendre.leggauss(64)
    half = (body.separation_x + a) / 2
    x = half * (1 + t) - a
    area = np.pi * radius**2 * (1 - (x / a)**2)
    slope = -2 * np.pi * radius**2 / a**2
    dx = x[:, None] - a*t
    dz = 2 * fc.h
    kernel = fc.V_inf * slope * (a*t) * (a*w) / (4 * np.pi * np.hypot(dx, dz)**3)
    ux = np.sum(dx * kernel, axis=1)
    uz = dz * np.sum(kernel, axis=1)
    source = fc.V_inf * slope * x
    fx = -fc.rho * source * ux
    fz = -fc.rho * source * uz
    my = -x * fz + fc.rho * fc.V_inf * 2 * area * uz
    np.testing.assert_allclose(force, half * np.array([w @ fx, 0., w @ fz]), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(moment, [0., half * (w @ my), 0.], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_tail_axial_force_matches_source_and_mirror_line(method):
    from copy import copy

    A, B, h = 2., 0.2, 3.
    fc = vt.FlightCondition(alpha=0., h=h, rho=1.2, V_inf=30.)
    tail = vt.LiftingSurface(name="Tail", position=[2.5, 0., 0.35], semi_span=1.5,
                             sections=[vt.WingSection(y_frac=y, chord=0.6) for y in (0., 1.)])
    ac = vt.Aircraft(
        surfaces=[vt.LiftingSurface(), tail],
        bodies=[SlenderBody([-A, 0., A], [0., 2*B, 0.], [0., 2*B, 0.], profile="spheroid")])
    x, w = np.polynomial.legendre.leggauss(96)
    q = -2 * np.pi * B**2 * fc.V_inf * x * w

    def wash(points, z):
        r = points[:, None, :] - np.column_stack([A*x, 0*x, 0*x + z])[None, :, :]
        return (r[:, :, 2] / np.linalg.norm(r, axis=2)**3) @ q / (4 * np.pi)

    settings = vt.SolverSettings(solver_type=method, n_panels=6,
                                 n_chord=3 if method == "vlm" else 1, tolerance=1e-13)
    result = vt.analyze(ac, fc, settings)
    d = result.details
    lattice = d["lattice"]
    blank = copy(lattice)
    blank.geom_cache = copy(lattice.geom_cache)
    blank.geom_cache.pop("body_model")

    def loads(lat):
        return vt.compute_loads(lat, d["gamma"], fc, ac.S_ref, ac.b_ref, ac.c_ref,
                                ground=d["ground"], ref_point=d["ref_point"], wake_dir=d["wake_dir"],
                                alpha_eff_strip=d["loads"].alpha_eff)

    with_body = loads(lattice)
    delta = (with_body.strip_force - loads(blank).strip_force)[:, 0]
    factor = -fc.rho * d["gamma"] * (lattice.b - lattice.a)[:, 1]
    factor[lattice.strip_surface[lattice.panel_strip] == 0] = 0.
    real, image = [(factor * wash(lattice.force_points, z)).reshape(
        lattice.n_strips, lattice.n_chord).sum(axis=1) for z in (0., -2 * h)]
    assert np.max(np.abs(image)) > 1e-6
    np.testing.assert_allclose(delta, real + image, rtol=1e-10, atol=1e-16)


@pytest.mark.parametrize("method", METHODS)
def test_surface_selection_and_load_sum(method):
    ac = _aircraft(0.)
    st = _settings(method)
    fc = vt.FlightCondition(alpha=0.04, h=3.)
    clean = vt.analyze(replace(ac, bodies=[]), fc, st)
    result = vt.analyze(ac, fc, st)
    np.testing.assert_array_equal(result.details["gamma"], clean.details["gamma"])
    assert "Body wash on no surfaces." in result.details["notes"]
    load, = result.details["body_loads"]
    # Both surfaces cross the body: their field, with its ground image, adds
    # a pitching couple only.
    induced, = result.details["body_induced_loads"]
    for key in ("CL", "CY", "Cl", "Cn"):
        assert getattr(result.totals, key) == getattr(clean.totals, key) + getattr(load, key)
        assert getattr(induced, key) == 0
    assert induced.Cm != 0 and result.totals.Cm == clean.totals.Cm + load.Cm + induced.Cm
    assert result.totals.CDi == clean.totals.CDi


@pytest.mark.parametrize("method", METHODS)
def test_clear_tail_in_ground_batch(method):
    ac = _aircraft(0.45, profile="linear", position=[0., 0.2, 0.])
    right = replace(ac.surfaces[1], is_symmetric=False, position=[4., 0.3, 0.45])
    ac.surfaces[1:] = [right, right.mirrored()]
    fc = vt.FlightCondition(alpha=0.045, beta=0.01, q=0.02)
    st = _settings(method)
    st.report_condition = True
    solver = make_solver(method)
    ac.compute_reference_values()
    lattice = solver.build(ac, st, fc)
    other = replace(fc, h=3.5, phi=0.06)
    plane = ground_plane_from_condition(lattice, replace(fc, h=3.))
    batch = solver.solve_batch(lattice, [fc, fc, other], st, ac.S_ref, ac.b_ref, ac.c_ref,
                               grounds=[plane, None, None], continuation=False)
    for result, condition in zip(batch, (replace(fc, h=3.), fc, other), strict=True):
        single = vt.analyze(ac, condition, st)
        assert result.converged and not result.symmetry_used
        assert "Body wash on Tail, Tail (mirror)." in result.details["notes"]
        np.testing.assert_allclose(result.details["gamma"], single.details["gamma"], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(_coefficients(result), _coefficients(single), rtol=1e-12, atol=1e-14)
    clean = vt.analyze(replace(ac, bodies=[]), other, st)
    assert np.linalg.norm(batch[-1].details["gamma"] - clean.details["gamma"]) > 1e-6
    if method != "nonlinear":
        matrix = vt.assemble_system_matrix(ac, other, st)
        assert batch[-1].details["condition_number"] >= 1.
        assert matrix.shape == (lattice.n_panels, lattice.n_panels)
    again = solver.solve_lattice(batch[0].details["lattice"], fc, st, ac.S_ref, ac.b_ref, ac.c_ref)
    np.testing.assert_allclose(_coefficients(again), _coefficients(batch[1]), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_direct_free_circulation_after_ground_solve(method):
    ac = _aircraft(0.45)
    st = _settings(method)
    fc = vt.FlightCondition(alpha=0.035)
    solver = make_solver(method)
    free = solver.solve(ac, fc, st)
    ground = solver.solve(ac, replace(fc, h=3.), st)
    assert np.linalg.norm(ground.details["gamma"] - free.details["gamma"]) > 1e-6
    for lattice in (solver.build(ac, st, fc), ground.details["lattice"]):
        gamma, _, info = solver.solve_circulation(lattice, fc, st, None, free.details["wake_dir"])
        assert info.converged
        np.testing.assert_allclose(gamma, free.details["gamma"], rtol=1e-12, atol=1e-14)


def _check_replayed_loads(actual, result):
    expected = result.details["loads"]
    np.testing.assert_allclose(actual.strip_force, expected.strip_force, rtol=1e-12, atol=1e-14)
    body, = actual.extras["body_loads"]
    reference, = result.details["body_loads"]
    np.testing.assert_allclose(body.force, reference.force, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(body.moment, reference.moment, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(_coefficients(actual), _coefficients(result), rtol=1e-12, atol=1e-14)
    for strip, target in zip(actual.spanwise, result.spanwise, strict=True):
        np.testing.assert_allclose(strip.alpha_i, target.alpha_i, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(strip.local_lift, target.local_lift, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("tail", [False, True])
def test_public_loads_on_ground_result(method, tail):
    ac = vt.Aircraft(bodies=[_body(profile="spheroid")])
    if tail:
        ac.surfaces.append(vt.LiftingSurface(
            name="Tail", position=[2.5, 0., 0.35], semi_span=1.5,
            sections=[vt.WingSection(y_frac=y, chord=0.6) for y in (0., 1.)]))
    h = 0.7 if method == "vlm" and not tail else 3.
    fc = vt.FlightCondition(V_inf=30., rho=1.2, alpha=0., h=h)
    result = vt.analyze(ac, fc, _settings(method))
    d = result.details
    assert d["body_loads"][0].force[2] < 0.
    if tail:
        assert "Body wash on Tail." in d["notes"]
    loads = vt.compute_loads(
        d["lattice"], d["gamma"], result.condition, ac.S_ref, ac.b_ref, ac.c_ref,
        ground=d["ground"], ref_point=d["ref_point"], wake_dir=d["wake_dir"],
        alpha_eff_strip=d["loads"].alpha_eff)
    _check_replayed_loads(loads, result)


@pytest.mark.parametrize("method", METHODS)
def test_mixed_body_loads_on_ground_result(method):
    from ventorum.aero.loads import compute_loads_batch
    from ventorum.bodies.coupling import case_lattice

    ac = _aircraft(0.45)
    fc = vt.FlightCondition(alpha=0.035, q=0.02)
    st = _settings(method)
    solver = make_solver(method)
    planes = [vt.GroundPlane([0, 0, 1], -3.), None, vt.GroundPlane([0, 0, 1], -4.)]
    results = [solver.solve(ac, fc, st, ground=plane) for plane in planes]
    details = [r.details for r in results]
    lattice = details[0]["lattice"]
    # Use one condition for all rows. The specified plane must also
    # override a plane that the circulation solve has already set.
    for lat in (lattice, case_lattice(lattice, planes[0])):
        batch = compute_loads_batch(
            lat, np.stack([d["gamma"] for d in details]), [fc] * len(planes),
            ac.S_ref, ac.b_ref, ac.c_ref, grounds=planes, ref_point=details[0]["ref_point"],
            wake_dirs=np.stack([d["wake_dir"] for d in details]),
            alpha_eff_strips=np.stack([d["loads"].alpha_eff for d in details]))
        for loads, result in zip(batch, results, strict=True):
            _check_replayed_loads(loads, result)
    assert lattice.geom_cache["body_model"].ground is None


@pytest.mark.parametrize("prior", ["free", "ground", "both"])
@pytest.mark.parametrize("tail_z", [0., 0.45])
def test_vlm_body_ground_cache_order(tail_z, prior):
    from ventorum.geometry import lattice_cache

    ac = _aircraft(tail_z)
    clean = replace(ac, bodies=[])
    st = replace(_settings(), n_panels=10, n_chord=2)
    fc = vt.FlightCondition(alpha=0.035, h=3.)
    lattice_cache.clear()
    cold = vt.analyze(ac, fc, st)
    if prior in ("free", "both"):
        vt.analyze(clean, replace(fc, h=None), st)
    if prior in ("ground", "both"):
        vt.analyze(clean, fc, st)
    warm = vt.analyze(ac, fc, st)
    reused = make_solver("vlm").solve_lattice(
        cold.details["lattice"], fc, st, ac.S_ref, ac.b_ref, ac.c_ref, ref_point=cold.details["ref_point"])
    cases = [reused, warm]
    if tail_z == 0.:
        # The tail crosses the body. The body adds no wash or induced drag.
        cases.append(vt.analyze(clean, fc, st))
    for case in cases:
        np.testing.assert_array_equal(case.details["gamma"], cold.details["gamma"])
        np.testing.assert_array_equal(case.details["loads"].extras["trefftz_normalwash"],
                                      cold.details["loads"].extras["trefftz_normalwash"])
        assert case.totals.CDi == cold.totals.CDi


@pytest.mark.parametrize("prior", ["none", "free", "ground"])
def test_vlm_body_free_air_limit(prior):
    from ventorum.aero.loads import trefftz_induced_drag
    from ventorum.geometry import lattice_cache

    ac = _aircraft(0.45)
    st = replace(_settings(), n_panels=10, n_chord=2)
    fc = vt.FlightCondition(alpha=0.035)
    # The surface cache can already contain the real or the image wake.
    lattice_cache.clear()
    if prior != "none":
        clean = replace(ac, bodies=[])
        vt.analyze(clean, fc if prior == "free" else replace(fc, h=3.), st)
    free = vt.analyze(ac, fc, st)
    lattice = free.details["lattice"]
    assert np.ptp(lattice.width[lattice.surfaces[0].strips]) > 0.
    h = 100 * ac.bodies[0].length
    far = [vt.analyze(ac, replace(fc, h=h*factor), st) for factor in (1., 10., 100.)]
    # At h/L = 100, use the free-air lattice with the actual circulation
    # and its image. This isolates the core rule from the physical change.
    details = far[0].details
    induced, _, _ = trefftz_induced_drag(lattice, details["loads"].strip_gamma, details["wake_dir"],
                                         fc.rho, details["ground"])
    scale = 0.5 * fc.rho * fc.V_inf**2 * ac.S_ref
    assert far[0].totals.CDi == pytest.approx(induced / scale, rel=1e-12, abs=1e-14)
    for key in ("CL", "Cm", "CDi"):
        delta = np.array([getattr(case.totals, key) - getattr(free.totals, key) for case in far])
        assert np.all(np.abs(delta[1:]) < 0.02 * np.abs(delta[:-1]))
    # At finite height the image wake still changes the induced drag.
    # Extrapolate in 1/h. Cancel the terms of orders two and three.
    drag = np.array([case.totals.CDi for case in far])
    without_second = (10**2 * drag[1:] - drag[:-1]) / (10**2 - 1)
    limit = (10**3 * without_second[1] - without_second[0]) / (10**3 - 1)
    assert limit == pytest.approx(free.totals.CDi, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("tail", [False, True])
def test_body_first_strike(method, tail):
    body = _body(position=[0., 0., -0.3])
    alpha = 0.
    if tail:
        body = _body(x=[-2., 0., 8.], separation_x=1.)
        alpha = 0.08
    ac = vt.Aircraft(bodies=[body])
    st = _settings(method)
    fc = vt.FlightCondition(h=0.5, alpha=alpha)
    with pytest.raises(GroundStrikeError):
        vt.analyze(ac, fc, st)
    with pytest.raises(GroundStrikeError):
        analyze_ground_effect(ac, fc.h, np.degrees(alpha), settings=st)
    with pytest.raises(GroundStrikeError):
        vt.height_derivatives(ac, fc, st)


def test_probe_height_step_and_stepped_strike():
    ac = vt.Aircraft(bodies=[_body(position=[0., 0., -0.3])])
    fc = vt.FlightCondition(h=0.8, alpha=0.)
    st = _settings()
    probe = ground_probe_lattice(ac, st)
    assert np.min(probe.all_points()[:, 2]) == pytest.approx(-0.5, abs=1e-14)
    clean = ground_probe_lattice(replace(ac, bodies=[]), st)
    assert np.min(clean.all_points()[:, 2]) == 0.
    result = vt.height_derivatives(ac, fc, st)
    assert result.h_min_m == pytest.approx(0.3, abs=1e-14)
    assert result.steps["h_m"] == pytest.approx(0.015, abs=1e-14)
    step = result.steps["h_m"]
    plus, minus = [vt.analyze(ac, replace(fc, h=fc.h+s*step), st).totals.CL for s in (1., -1.)]
    assert result.derivatives["CL_h"] == pytest.approx((plus-minus)*ac.c_ref/(2*step), rel=1e-10)
    ac.bodies = [_body(x=[-2., 0., 10.])]
    with pytest.raises(GroundStrikeError):
        vt.height_derivatives(ac, replace(fc, h=0.3), st, alpha_step_deg=2.)


@pytest.mark.parametrize("near", [False, True])
def test_tilted_spheroid_height_step(near):
    ac = vt.Aircraft(bodies=[_body(profile="spheroid", position=[0., 0., -0.4])])
    alpha = np.radians(5.)
    contact = 0.4 * np.cos(alpha) + np.hypot(2 * np.sin(alpha), 0.2 * np.cos(alpha))
    fc = vt.FlightCondition(alpha=alpha, h=contact + 0.002 if near else 1.)
    gap = fc.h - contact
    result = vt.height_derivatives(ac, fc, _settings(), alpha_step_deg=0.001,
                                   beta_step_deg=0.001, phi_step_deg=0.001)
    assert result.h_min_m == pytest.approx(gap, abs=1e-14)
    assert result.base.details["h_min"] == pytest.approx(gap, abs=1e-14)
    assert result.steps["h_m"] == pytest.approx(0.05 * gap, abs=1e-14)
    assert all(result.case_converged)
    assert not any("hinge nodes" in note for note in result.notes)
    if near:
        with pytest.raises(GroundStrikeError, match="case 'alpha \\+"):
            vt.height_derivatives(ac, fc, _settings(), alpha_step_deg=0.5)


def test_tilted_spheroid_uncertainty_uses_true_gap():
    """The h uncertainty uses the true gap, now with the adjoint gradient.

    The behaviour changed with the GPU and adjoint support of bodies in
    ground effect (this test: the adjoint): the h uncertainty now takes the
    adjoint gradient of the production solve, not central differences.
    """
    from ventorum.core.input_uncertainty import _smallest_clearance

    ac = vt.Aircraft(bodies=[_body(profile="spheroid", position=[0., 0., -0.4])])
    alpha = np.radians(5.)
    contact = 0.4 * np.cos(alpha) + np.hypot(2 * np.sin(alpha), 0.2 * np.cos(alpha))
    st = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=3)
    gap = 0.002
    fc = vt.FlightCondition(alpha=alpha, h=contact + gap)
    assert _smallest_clearance(ac, fc, st) == pytest.approx(gap, abs=1e-14)
    sigma = 1e-5
    bars = vt.input_error_bars(ac, fc, st, uncertainties={"h": sigma})
    assert bars.bars["CL"].status == "input_only"
    assert bars.bars["CL"].gradient_methods == {"h": "adjoint"}
    half = bars.bars["CL"].layers["input"].half_width
    # The coverage factor is 2 and the bar holds the adjoint h gradient.
    adjoint = vt.gradients(ac, fc, st, wrt=("h",), outputs=("CL", "CD", "CY", "Cl", "Cm", "Cn"))
    assert half / (2 * sigma) == pytest.approx(abs(adjoint.jacobian["CL"]["h"]), rel=1e-12, abs=1e-12)
    # The adjoint gradient is float32. Central differences of the production
    # solve at a step of 5 % of the true gap agree with it to 1.05e-7 relative
    # (9.4e-8 to 1.5e-7 over steps 0.02 to 0.1 of the gap). The tolerance
    # rel=1e-5 is about 95 times that measured difference, so it pins the
    # agreement instead of the generic float32 gate of 1e-3.
    step = 0.05 * gap
    plus = vt.analyze(ac, replace(fc, h=fc.h + step), st)
    minus = vt.analyze(ac, replace(fc, h=fc.h - step), st)
    expected = (plus.totals.CL - minus.totals.CL) / (2 * step)
    assert half / (2 * sigma) == pytest.approx(abs(expected), rel=1e-5, abs=1e-12)
    with pytest.raises(GroundStrikeError):
        vt.input_error_bars(ac, replace(fc, h=contact - 0.002), st, uncertainties={"h": sigma})


@pytest.mark.parametrize("gap", [0.266, 0.302])
def test_tilted_spheroid_derivative_mesh_and_height_column(gap):
    from ventorum.solvers.derivative_matrix import mesh_probe_conditions

    ac = vt.Aircraft(bodies=[_body(profile="spheroid", position=[0., 0., -0.4])])
    ac.compute_reference_values()
    alpha = np.radians(5.)
    contact = 0.4 * np.cos(alpha) + np.hypot(2 * np.sin(alpha), 0.2 * np.cos(alpha))
    fc = vt.FlightCondition(alpha=alpha, h=contact + gap)
    auto = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=None)
    rp = np.asarray(ac.moment_reference(), dtype=float)
    cases = mesh_probe_conditions(ac, fc, auto, ["height"], rp)
    assert fc.h - cases[-1].h == pytest.approx(0.05 * gap, abs=1e-14)
    hd = vt.height_derivatives(ac, fc, auto)
    solver = make_solver("vlm")
    assert max(solver.resolve_n_chord(ac, auto, c, None, rp) for c in cases) == hd.n_chord
    dm = vt.derivative_matrix(ac, fc, auto, groups=["height"])
    assert hd.h_min_m == pytest.approx(gap, abs=1e-13)
    assert dm.base.details["lattice"].n_chord == hd.base.details["lattice"].n_chord == hd.n_chord
    np.testing.assert_allclose(dm.matrix[:, 1], hd.matrix[:, 3], rtol=1e-12, atol=1e-14)
    if gap == 0.266:
        assert hd.n_chord == 8
    else:
        assert hd.n_chord == 7


def test_minimum_and_sweep():
    body = _body(profile="spheroid", position=[0., 0., -0.5], pitch=0.03)
    ac = vt.Aircraft(bodies=[body])
    st = _settings()
    result = analyze_ground_effect(ac, 0.3, 4., 1., settings=st, height_ref="min")
    assert result.h_min == pytest.approx(0.3, abs=1e-14)
    assert result.h_tip_left > result.h_min and result.h_tip_right > result.h_min
    assert check_body_clearance(body, result.solver_result.details["ground"]) == pytest.approx(0.3, abs=1e-14)
    sweep = GroundEffectSweep(ac, settings=replace(st, n_chord=None), backend="serial")
    grid = sweep.run_sweep([0.6, 0.85, 1.], [4.], [0., 1.])
    np.testing.assert_array_equal(grid.is_strike[:, 0], [[True, True], [False, False], [False, False]])
    assert not grid.refused.any()
    assert grid.n_chord > 4
    for i in (1, 2):
        single = analyze_ground_effect(ac, grid.heights[i], 4., 1., settings=replace(st, n_chord=grid.n_chord))
        assert grid.h_min[i, 0, 1] == single.h_min == single.solver_result.details["h_min"]
        assert grid.CL[i, 0, 1] == pytest.approx(single.CL, rel=1e-12)


@pytest.mark.parametrize("profile", ["spheroid", "linear"])
def test_first_bank_contact_can_be_brief(profile):
    body = _body(profile=profile, position=[0., 4., -10.])
    ac = vt.Aircraft(bodies=[body])
    h = np.hypot(4., 10.) + 0.2 - 1e-7
    expected = np.degrees(np.arctan2(4., 10.) - np.arccos((h-0.2) / np.hypot(4., 10.)))
    limit = find_bank_strike_limit(ac, _settings(), h, 0., 0., np.zeros(3), "ref")
    assert abs(limit - expected) < 0.02


def test_bank_contact_at_tip_and_at_rest():
    body = _body(centerline_z=[0., 0., -1.], position=[0., 2., 0.])
    ac = vt.Aircraft(bodies=[body], surfaces=[vt.LiftingSurface(semi_span=0.5)])
    assert find_bank_strike_limit(ac, _settings(), 1., 0., 0., np.zeros(3), "ref") == 0.
    expected = np.degrees(np.arctan2(2., 1.) - np.arccos(1.3 / np.sqrt(5)))
    bank = find_bank_strike_limit(ac, _settings(), 1.3, 0., 0., np.zeros(3), "ref")
    assert abs(bank - expected) < 0.02


@pytest.mark.parametrize("method", ["fourier", "panel3d"])
def test_refuse_other_ground_solvers(method):
    with pytest.raises(ValidityError):
        analyze_ground_effect(vt.Aircraft(bodies=[_body()]), 4., settings=_settings(method))


def _empty_parity(method, device, tol=1e-12):
    ac = vt.Aircraft()
    st = _settings(method)
    fc = vt.FlightCondition(h=3., alpha=0.04)
    original = vt.analyze(ac, fc, st)
    body = vt.analyze(replace(ac, bodies=[_body()]), fc, st)
    assert body.details["dispatch"]["device"] == device
    if device == "gpu":
        # The forced GPU runs a body in ground effect (it fell back to the
        # CPU before the GPU support); it agrees with the CPU path.
        gpu.set_device("cpu")
        try:
            reference = vt.analyze(replace(ac, bodies=[_body()]), fc, st)
        finally:
            gpu.set_device("gpu")
        assert reference.details["dispatch"]["device"] == "cpu"
        np.testing.assert_allclose(body.details["gamma"], reference.details["gamma"], rtol=tol,
                                   atol=1e-14)
        for name in ("CL", "CY", "Cl", "Cm", "Cn", "CDi"):
            np.testing.assert_allclose(getattr(body.totals, name), getattr(reference.totals, name),
                                       rtol=tol, atol=1e-14, err_msg=f"Total {name}")
        for left, right in zip(body.details["body_loads"], reference.details["body_loads"],
                               strict=True):
            # The body terms are float64 on both devices.
            np.testing.assert_allclose(left.force, right.force, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(left.moment, right.moment, rtol=1e-12, atol=1e-14)
    empty = vt.analyze(replace(ac, bodies=[]), fc, st)
    assert original.details["dispatch"]["device"] == empty.details["dispatch"]["device"] == device
    assert original.totals == empty.totals
    np.testing.assert_array_equal(original.details["gamma"], empty.details["gamma"])
    for left, right in zip(original.spanwise, empty.spanwise, strict=True):
        for field in fields(left):
            np.testing.assert_array_equal(getattr(left, field.name), getattr(right, field.name))


@pytest.mark.parametrize("method", METHODS)
def test_empty_cpu(method):
    _empty_parity(method, "cpu")


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("precision,tol", [("float64", 1e-12), ("float32", 1e-5)])
def test_empty_gpu(method, precision, tol):
    """An empty aircraft and a body in ground effect on the forced GPU.

    The behaviour changed with the GPU and adjoint support of bodies in
    ground effect (this test: the GPU): a body case now runs on the GPU
    instead of falling back to the CPU. The GPU result agrees with the CPU
    result to round-off in float64 and within the documented parity
    tolerance in float32.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    device, old_precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        gpu.set_precision(precision)
        _empty_parity(method, "gpu", tol)
    finally:
        gpu.set_device(device)
        gpu.set_precision(old_precision)
