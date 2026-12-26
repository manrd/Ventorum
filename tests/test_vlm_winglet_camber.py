"""Check the VLM at a wing and winglet joint with two section profiles."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.geometry import lattice


@pytest.fixture
def edges_apart(monkeypatch):
    """Keep the edges of the definition at each joint.

    The lattice puts the edges of a joint on one line (tests/test_joint_lines.py). A tip then lies on one strip edge of the
    winglet, and the next edge is an interior one. The partial weight of its legs is for edges that stay apart.
    """
    monkeypatch.setattr(lattice, "joint_lines", lambda surfaces: [])


def _aircraft(angle, wing="4412", winglet=None):
    """Make a tapered wing and mirrored winglets at the given dihedral [deg]."""
    def section(eta, chord, shape):
        if isinstance(shape, float):
            from ventorum.airfoil import airfoil
            from ventorum.airfoil.naca import naca4_camber

            # Use common chord stations so the mean height can vary continuously.
            polar = vt.LinearAirfoil(alpha_L0=-1.75 * shape)
            points = airfoil("0012").coords.copy()
            points[:, 1] += naca4_camber(points[:, 0], shape, 0.4)[0]
            shape = points
        else:
            polar = vt.LinearAirfoil(alpha_L0={"4412": -0.07, "2412": -0.035, "2312": -0.035}.get(shape, 0.))
        return vt.WingSection(eta, chord, shape=shape, airfoil=polar)

    main = vt.LiftingSurface("Wing", semi_span=4., sections=[
        section(0., 1.5, wing), section(1., 0.6, wing)])
    tip = vt.LiftingSurface("Winglet", semi_span=0.8, is_symmetric=False,
                            dihedral=np.radians(angle), position=np.array([0., 4., 0.]),
                            sections=[section(0., 0.6, winglet), section(1., 0.3, winglet)])
    return vt.Aircraft(surfaces=[main, tip, tip.mirrored()])


def _settings(n):
    return vt.SolverSettings(solver_type="vlm", n_panels=n, n_chord=4, spacing="cosine")


def _flow(beta, height=None):
    return vt.FlightCondition(V_inf=30., alpha=np.radians(4.), beta=np.radians(beta), h=height)


def _loads(result):
    t = result.totals
    return np.array([t.CL, t.CDi, t.CY, t.Cl, t.Cm, t.Cn])


@pytest.mark.slow
@pytest.mark.parametrize("wing, winglet", [
    ("4412", 1.e-5), ("4412", 0.001), ("4412", 0.005), ("4412", 0.01),
    ("4412", "2412"), ("2412", "4412"), (0.04, 0.039),
])
def test_different_camber_refinement(wing, winglet):
    """Bound all six coefficients across meshes, including the nearly flat winglet."""
    ac = _aircraft(80., wing, winglet)
    loads = []
    for n in (10, 20, 30, 40, 60, 80):
        result = vt.analyze(ac, _flow(5.), _settings(n))
        assert result.converged
        loads.append(_loads(result))
        assert result.totals.trust.rating != "HIGH"
        assert any("unverified" in note and "camber" in note for note in result.details["notes"])
    loads = np.array(loads)
    assert np.all(loads[:, 0] > 0.)
    assert np.all(loads[:, 2] < 0.)
    assert np.max(np.ptp(loads, axis=0)) < 0.02
    assert np.max(np.abs(loads[-1] - loads[3])) < 0.001


@pytest.mark.parametrize("base, sign, n", [
    (0., 1., 10), (0.04, -1., 10), (0.04, 1., 10), (0.04, -1., 20),
    (0., 1., 20),
])
def test_camber_continuity(base, sign, n):
    """Vary the joint profile at fixed leg quadrature, including a flat root."""
    from ventorum.aero.loads import leg_force_rules

    settings = _settings(n)
    if n == 10:
        # Uniform strips keep the first interior edge outside the join
        # tolerance. The cosine case also checks a shared interior edge.
        settings.spacing = "uniform"

    def solve(value):
        ac = _aircraft(80., 0.04, value)
        if base == 0.:
            # Keep a cambered tip. A fully flat strip stores the trailing
            # edge in place of each leg node and uses another load quadrature.
            tip = _aircraft(80., winglet=0.001)
            for surface, other in zip(ac.surfaces[1:], tip.surfaces[1:]):
                surface.sections[-1] = other.sections[-1]
        return vt.analyze(ac, _flow(5.), settings)

    ref = solve(base)
    for delta in (1.e-5, 1.e-3):
        other = solve(base + sign * delta)
        np.testing.assert_array_equal(leg_force_rules(ref.details["lattice"])[2],
                                      leg_force_rules(other.details["lattice"])[2])
        for name in ("a", "b", "cp", "a_kink", "b_kink"):
            x, y = (getattr(r.details["lattice"], name) for r in (ref, other))
            assert np.max(np.abs(x - y)) < 2. * delta
        assert np.max(np.abs(_loads(ref) - _loads(other))) < 2. * delta


def test_one_strip_from_joint():
    """Keep both legs of the first interior edge on the tangential rule."""
    from ventorum.aero.loads import LEG_KINK, LEG_SHARED, leg_force_rules

    for gap in (-1.e-12, 0., 1.e-12):
        ac = _aircraft(80., None, None)
        ac.surfaces[0].semi_span += gap
        lat = lattice.build_lattice(ac, _settings(20), n_chord=4)
        _, scale, kind = leg_force_rules(lat)
        first = lat.surfaces[1].strips.start
        k = np.arange(first * 4, first * 4 + 4)
        assert np.all(kind[k] == LEG_KINK)
        assert np.all(scale[k] == 0.)
        interior = np.r_[lat.n_panels + k, k + 4]
        assert np.all(kind[interior] == LEG_SHARED)
        assert np.all(scale[interior] == 1.)


@pytest.mark.slow
def test_interior_leg_blend_derivative(edges_apart):
    """Differentiate the leg force inside the transition at a partial overlap."""
    from ventorum.aero.loads import leg_force_rules

    st, fc = _settings(8), _flow(5.)
    outputs = ("CY", "CL", "Cm")

    def aircraft(dy):
        ac = _aircraft(45., None, None)
        for surf in ac.surfaces[1:]:
            surf.sections[-1].chord = 0.6
        ac.surfaces[0].semi_span += 0.08 * 0.4 * (1. - np.cos(np.pi / 8.)) + dy
        return ac

    def loads(dy):
        t = vt.analyze(aircraft(dy), fc, st).totals
        return np.array([getattr(t, name) for name in outputs])

    precision = gpu._precision
    try:
        gpu.set_precision("float64")
        ac = aircraft(0.)
        lat = lattice.build_lattice(ac, st, n_chord=4)
        scale = leg_force_rules(lat)[1]
        p = lat.surfaces[1].strips.start * 4
        assert 0. < scale[p + 4] < 1.
        assert scale[p + 4] == scale[lat.n_panels + p]
        jac = vt.gradients(ac, fc, st, wrt=("planform",), outputs=outputs).jacobian
        grad = [jac[o]["planform"]["Wing"]["semi_span"] for o in outputs]
        step = 1.e-6
        np.testing.assert_allclose(grad, (loads(step) - loads(-step)) / (2. * step),
                                   rtol=1.e-6, atol=1.e-10)
    finally:
        gpu.set_precision(precision)


@pytest.mark.slow
@pytest.mark.parametrize("wing, winglet", [
    (None, None), ("0012", "0012"), ("4412", None), ("4412", "2412"),
])
def test_tip_crossing_gradients(wing, winglet):
    """Compare the semi-span adjoint on both sides and across the old force step."""
    fc, st = _flow(5.), _settings(8)
    outputs = ("CY", "CL", "Cm")

    def aircraft(gap):
        ac = _aircraft(80., wing, winglet)
        ac.surfaces[0].semi_span += gap
        return ac

    def loads(gap):
        t = vt.analyze(aircraft(gap), fc, st).totals
        return np.array([getattr(t, name) for name in outputs])

    precision = gpu._precision
    try:
        gpu.set_precision("float64")
        step = 1.e-5
        values = np.array([loads(i * step) for i in (-1., -0.5, 0., 0.5, 1.)])
        # Both one-sided slopes converge to the same derivative at contact.
        left = (3. * values[2] - 4. * values[1] + values[0]) / step
        right = (4. * values[3] - 3. * values[2] - values[4]) / step
        np.testing.assert_allclose(left, right, rtol=1.e-5, atol=1.e-10)
        gradients = []
        for gap in (-step, 0., step):
            jac = vt.gradients(aircraft(gap), fc, st, wrt=("planform",), outputs=outputs).jacobian
            grad = np.array([jac[o]["planform"]["Wing"]["semi_span"] for o in outputs])
            gradients.append(grad)
            fine = (loads(gap + step / 2.) - loads(gap - step / 2.)) / step
            coarse = (loads(gap + step) - loads(gap - step)) / (2. * step)
            np.testing.assert_allclose(grad, (4. * fine - coarse) / 3., rtol=1.e-6, atol=1.e-10)
        np.testing.assert_allclose(0.5 * (gradients[0] + gradients[2]), gradients[1],
                                   rtol=1.e-4, atol=1.e-10)
    finally:
        gpu.set_precision(precision)


def _overlap(angle, gap, wing="4412", winglet="2412"):
    """Move the tip by gap [m] past a constant-chord winglet at angle [deg]."""
    ac = _aircraft(angle, wing, winglet)
    for surf in ac.surfaces[1:]:
        surf.sections[-1].chord = 0.6
    ac.surfaces[0].semi_span += gap
    return ac


@pytest.mark.slow
@pytest.mark.parametrize("angle", [-45., 45.])
@pytest.mark.parametrize("gap", [0.00222416918, 0.006396577532462095])
def test_cambered_segment_crossing(angle, gap):
    """Check both sides of the former segment switches at a connected tip."""
    from ventorum.aero.loads import LEG_KINK, leg_force_rules

    fc, st = _flow(5.), _settings(8)
    outputs = ("CY", "CL", "Cm")

    def loads(delta):
        result = vt.analyze(_overlap(angle, gap + delta), fc, st)
        lat = result.details["lattice"]
        assert np.unique(lat.strip_core_group).size == 1
        _, scale, kind = leg_force_rules(lat)
        p = lat.surfaces[1].strips.start * 4 + np.arange(4)
        assert np.all(kind[p] == LEG_KINK)
        assert np.all(scale[p] == 0.)
        rows = np.r_[p + 4, p + lat.n_panels]
        rows = np.r_[rows, rows + 2 * lat.n_panels]
        np.testing.assert_array_equal(scale[rows], scale[rows[0]])
        return np.array([getattr(result.totals, name) for name in outputs])

    precision = gpu._precision
    try:
        gpu.set_precision("float64")
        jac = vt.gradients(_overlap(angle, gap), fc, st, wrt=("planform",), outputs=outputs).jacobian
        grad = [jac[o]["planform"]["Wing"]["semi_span"] for o in outputs]
        center = loads(0.)
        for step in (1.e-5, 1.e-6):
            lo, left, right, hi = [loads(i * step) for i in (-1., -0.5, 0.5, 1.)]
            backward = (3. * center - 4. * left + lo) / step
            forward = (4. * right - 3. * center - hi) / step
            # The joint stays closed, so the slopes are small, and the noise of the solve counts against the largest one.
            size = np.max(np.abs(forward))
            np.testing.assert_allclose(backward, forward, rtol=1.e-5, atol=1.e-5 * size)
            fd = (4. * (right - left) - 0.5 * (hi - lo)) / (3. * step)
            np.testing.assert_allclose(grad, fd, rtol=1.e-6, atol=1.e-6 * size)
    finally:
        gpu.set_precision(precision)


def test_first_interior_fold_keeps_kink_rule():
    """Keep the force constraint where the winglet changes direction."""
    from ventorum.aero.loads import LEG_KINK, leg_force_rules

    ac = _overlap(0., 0., None, None)
    first = 0.5 * (1. - np.cos(np.pi / 8.))
    for surf in ac.surfaces[1:]:
        surf.sections = [vt.WingSection(eta, 0.6, z_le=z)
                         for eta, z in ((0., 0.), (first, 0.), (1., -0.4))]
    lat = lattice.build_lattice(ac, _settings(8), n_chord=4)
    _, scale, kind = leg_force_rules(lat)
    p = lat.surfaces[1].strips.start * 4 + np.arange(4)
    rows = np.r_[p + 4, p + lat.n_panels]
    assert np.all(kind[rows] == LEG_KINK)
    assert np.all(scale[rows] == 0.)


def test_unrelated_t_junction_keeps_the_kink_and_partial_blend(edges_apart):
    """Keep the partner guard at a fence T-junction on a straight interior edge."""
    from ventorum.aero.loads import LEG_KINK, leg_force_rules

    gap = 0.00222416918
    base = _overlap(-45., gap)
    lat = lattice.build_lattice(base, _settings(8), n_chord=4)
    root = lat.surfaces[1].edge_le_chord[1]
    fence = vt.LiftingSurface(
        name="Fence", semi_span=0.5, is_symmetric=False,
        position=root.copy(), dihedral=np.radians(45.),
        sections=[vt.WingSection(0., 0.6, shape="2412", airfoil=vt.LinearAirfoil(alpha_L0=-0.035)),
                  vt.WingSection(1., 0.6, shape="2412", airfoil=vt.LinearAirfoil(alpha_L0=-0.035))],
    )
    fenced = _overlap(-45., gap)
    fenced.surfaces.append(fence)
    lat_fenced = lattice.build_lattice(fenced, _settings(8), n_chord=4)
    _, scale, kind = leg_force_rules(lat_fenced)

    # The right winglet edge 1 has an unrelated fence partner. The guard
    # keeps the kink rule and removes the force.
    p = lat_fenced.surfaces[1].strips.start * 4 + np.arange(4)
    rows = np.r_[p + 4, p + lat_fenced.n_panels]
    if lat_fenced.a_kink is not None:
        rows = np.r_[rows, rows + 2 * lat_fenced.n_panels]
    assert np.all(kind[rows] == LEG_KINK)
    assert np.all(scale[rows] == 0.)

    # The mirror winglet has no fence and keeps its partial interior blend.
    s_left = lat_fenced.surfaces[2].strips.stop - 1
    p_left = s_left * 4 + np.arange(4)
    rows_left = np.r_[p_left, lat_fenced.n_panels + p_left - 4]
    if lat_fenced.a_kink is not None:
        rows_left = np.r_[rows_left, rows_left + 2 * lat_fenced.n_panels]
    assert np.all(kind[rows_left] == LEG_KINK)
    np.testing.assert_allclose(scale[rows_left], 0.51055638, rtol=0., atol=1.e-8)


@pytest.mark.gpu
@pytest.mark.slow
def test_downward_leg_blend_gpu():
    """Compare the partial force on a downward winglet on the CPU and GPU."""
    if not gpu.available():
        pytest.skip("No CUDA GPU.")
    old, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_precision("float64")
        loads = []
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            result = vt.analyze(_overlap(-45., 0.00222416918), _flow(5.), _settings(8))
            assert result.details.get("device", "cpu") == device
            loads.append(_loads(result))
        np.testing.assert_allclose(*loads, rtol=1.e-12, atol=1.e-14)
    finally:
        gpu.set_device(old)
        gpu.set_precision(precision)


@pytest.mark.parametrize("pitch", [0., 0.23])
@pytest.mark.parametrize("profiles, flap", [((None, None), False), (("4412", "2412"), False),
                                            (("4412", "2412"), True)])
def test_partial_leg_transform(pitch, profiles, flap, edges_apart):
    """Keep the leg weights and rotate the loads with and without a flap."""
    from ventorum.aero.loads import compute_loads, leg_force_rules
    from ventorum.geometry.transform import rotation_matrix, transform_lattice

    gap = 0.08 * 0.4 * (1. - np.cos(np.pi / 8.))
    fc = _flow(5.)
    ac = _overlap(45., gap, *profiles)
    if flap:
        ac.surfaces[0].controls = [vt.ControlSurface("flap", 0., 0.5, hinge_x_c=0.75, deflection=0.1)]
    result = vt.analyze(ac, fc, _settings(8))
    lat, gamma = result.details["lattice"], result.details["gamma"]
    rotation = rotation_matrix(pitch=pitch)
    moved = transform_lattice(lat, rotation) if pitch else transform_lattice(lat)
    base = compute_loads(lat, gamma, fc, 8.4, 8., 1.05)
    flow = _flow(5.)
    flow.alpha -= pitch
    other = compute_loads(moved, gamma, flow, 8.4, 8., 1.05)
    if not pitch:
        assert _loads(other).tobytes() == _loads(base).tobytes()
        assert other.strip_force.tobytes() == base.strip_force.tobytes()
    for name in ("force_total_body", "moment_total_geometry_axes"):
        # The round-off of a small component follows the size of the vector.
        np.testing.assert_allclose(other.extras[name], rotation @ base.extras[name],
                                   rtol=1.e-12, atol=1.e-13 * np.linalg.norm(base.extras[name]))
    normal, scale, kind = leg_force_rules(lat)
    assert ("flap_field" in lat.geom_cache) == flap
    assert np.any((scale > 0.) & (scale < 1.))
    new_normal, new_scale, new_kind = leg_force_rules(moved)
    if not pitch:
        np.testing.assert_array_equal(new_normal, normal)
        assert new_scale.tobytes() == scale.tobytes()
    np.testing.assert_allclose(new_normal, normal @ rotation.T, rtol=1.e-12, atol=1.e-14)
    np.testing.assert_allclose(new_scale, scale, rtol=1.e-12, atol=1.e-14)
    np.testing.assert_array_equal(new_kind, kind)
    for original, new in zip(lat.geom_cache["leg_blends"], moved.geom_cache["leg_blends"], strict=True):
        assert original[:2] == new[:2]
        np.testing.assert_array_equal(original[2], new[2])


def _three_surfaces(third):
    """Attach a lower branch to the same tip as the upper winglet."""
    ac = _aircraft(80., "4412", "2412")
    lower = _aircraft(-55., winglet=third).surfaces[1]
    lower.name = "Lower"
    ac.surfaces.extend([lower, lower.mirrored()])
    return ac


def _wrapped_aircraft():
    """Make three surfaces at one root with directions 175, 165 and -165 deg."""
    airfoil = vt.LinearAirfoil(alpha_L0=-0.035)
    surfaces = []
    for name, angle in (("Middle", 175.), ("Upper", 165.), ("Lower", -165.)):
        surfaces.append(vt.LiftingSurface(
            name=name, semi_span=0.8, is_symmetric=False, position=np.zeros(3),
            dihedral=np.radians(angle),
            sections=[vt.WingSection(0., 0.6, shape="2412", airfoil=airfoil),
                      vt.WingSection(1., 0.6, shape="2412", airfoil=airfoil)],
        ))
    return vt.Aircraft(name="wrapped_joint", surfaces=surfaces)


@pytest.mark.parametrize("flat", [False, True])
def test_three_surfaces_with_an_interior_station(flat):
    """Use the interpolated profile where two ends meet a through surface."""
    ac = _three_surfaces("4412")
    through = ac.surfaces[0]
    through.semi_span = 8.
    through.sections = [vt.WingSection(0., 0.6, shape=None if flat else "0012"),
                        vt.WingSection(1., 0.6, shape=None if flat else "2412")]
    lat = lattice.build_lattice(ac, _settings(8), n_chord=4)
    main, upper, _, lower, _ = lat.surfaces
    joint = lat.a[12 * 4:13 * 4]
    for sf in (upper, lower):
        row = sf.strips.start * 4
        np.testing.assert_allclose(lat.a[row:row + 4], joint, rtol=1.e-12, atol=1.e-14)
    frame = lat.camber_frames[main.index]
    expected = 0. if flat else 0.5 * 0.6 * frame["lines"][-1].at(joint[:, 0] / 0.6)
    np.testing.assert_allclose(np.linalg.norm(joint[:, 1:] - [4., 0.], axis=1), expected,
                               rtol=1.e-12, atol=1.e-14)


@pytest.mark.slow
@pytest.mark.parametrize("lower", ["4412", None])
def test_through_wing_section_gradient(lower):
    """Move the section that sets both blend lengths at the through wing."""
    fc, st = _flow(5.), _settings(12)
    outputs = ("CY", "CL", "Cm")

    def aircraft(delta):
        ac = _three_surfaces(lower)
        wing = ac.surfaces[0]
        wing.semi_span = 8.
        wing.sections = [vt.WingSection(eta, 0.6, shape=shape, airfoil=vt.LinearAirfoil(alpha_L0=alpha))
                         for eta, shape, alpha in ((0., "0012", 0.), (0.72 + delta, "2412", -0.035),
                                                   (1., "2412", -0.035))]
        return ac

    def loads(delta):
        result = vt.analyze(aircraft(delta), fc, st)
        frames = result.details["lattice"].camber_frames
        if lower is None:
            assert "joint_height" in frames[0]["folds"][0]
            assert "target" not in frames[0]["folds"][0]
        else:
            for si in (1, 3):
                assert frames[si]["folds"][0]["target"] == (0, 18)
        return np.array([getattr(result.totals, name) for name in outputs])

    precision = gpu._precision
    try:
        gpu.set_precision("float64")
        jac = vt.gradients(aircraft(0.), fc, st, wrt=("planform",), outputs=outputs).jacobian
        grad = [jac[o]["planform"]["Wing"]["sections"][1]["y_frac"] for o in outputs]
        step = 1.e-4
        coarse = (loads(step) - loads(-step)) / (2. * step)
        fine = (loads(step / 2.) - loads(-step / 2.)) / step
        np.testing.assert_allclose(grad, (4. * fine - coarse) / 3., rtol=1.e-6, atol=2.e-8)
    finally:
        gpu.set_precision(precision)


def test_three_surface_mean_direction():
    """The straight wing can point along the mean of the three branches."""
    ac = _three_surfaces("2412")
    for surf in ac.surfaces[3:]:
        surf.dihedral = np.radians(-80.)
    lat = lattice.build_lattice(ac, _settings(10), n_chord=4)
    for frame in lat.camber_frames:
        assert np.all(np.isfinite(frame["normal"]))
    np.testing.assert_allclose(lat.camber_frames[0]["normal"][-1], [0., 0., 1.], atol=1.e-14)


def test_wrapped_three_branch_direction_and_turns():
    """Unwrap the branch angles across the angle cut at a three-branch root."""
    from ventorum.geometry.lattice import CAMBER_FOLD_BLEND_FACTOR, _NumpyOps, camber_span_field

    ac = _wrapped_aircraft()
    lat = lattice.build_lattice(ac, _settings(8), n_chord=4)
    for sf in lat.surfaces:
        np.testing.assert_array_equal(sf.edge_le[0], lat.surfaces[0].edge_le[0])
    angles = np.radians([175., 165., -165.])
    mean = angles[0] + np.arctan2(np.sin(angles - angles[0]), np.cos(angles - angles[0])).mean()
    expected_bis = np.array([0., np.cos(mean), np.sin(mean)])
    expected_normal = np.cross([1., 0., 0.], expected_bis)
    for frame in lat.camber_frames:
        np.testing.assert_allclose(frame["normal"][0], expected_normal, rtol=0., atol=1.e-14)

    # Check every branch turn and the shorter blend on a single synthetic fold.
    turns = np.abs(angles[0] + np.arctan2(np.sin(angles - angles[0]),
                                          np.cos(angles - angles[0])) - mean)
    chord = 0.6
    peak = 0.02
    distance = 1.e-3
    le, te, frac, folds = [], [], [], []
    for index, angle in enumerate(angles):
        direction = np.array([0., np.cos(angle), np.sin(angle)])
        edge_le = np.array([[0., 0., 0.], distance * direction])
        edge_te = edge_le + np.array([chord, 0., 0.])
        le.append(edge_le)
        te.append(edge_te)
        frac.append(np.array([0.5]))
        folds.append({"surface": index, "node": 0,
                      "branches": [(0, 0), (1, 0), (2, 0)],
                      "members": [(index, 0, peak)], "prev": None, "next": None})
    s_node, s_cp, lengths = camber_span_field(_NumpyOps, le, te, frac, folds)
    owned = chord * peak
    for index, angle in enumerate(angles):
        length = CAMBER_FOLD_BLEND_FACTOR * turns[index] * owned
        np.testing.assert_allclose(lengths[index][0], length, rtol=1.e-12, atol=1.e-14)
        direction = np.array([0., np.cos(angle), np.sin(angle)])
        np.testing.assert_allclose(s_node[index][0], expected_bis, rtol=0., atol=1.e-14)
        for point, d in ((s_node[index][1], distance), (s_cp[index][0], 0.5 * distance)):
            t = np.clip(d / length, 0., 1.)
            b = t * t * (3. - 2. * t)
            expected = (np.sin((1. - b) * turns[index]) * expected_bis
                        + np.sin(b * turns[index]) * direction)
            expected /= np.linalg.norm(expected)
            np.testing.assert_allclose(point, expected, rtol=0., atol=1.e-14)


@pytest.mark.slow
def test_wrapped_three_branch_gradient():
    """Compare the adjoint with finite differences for each branch at the wrapped root."""
    fc, st = _flow(5.), _settings(8)
    outputs = ("CY", "CL", "Cm")
    precision = gpu._precision
    try:
        gpu.set_precision("float64")
        ac = _wrapped_aircraft()
        jac = vt.gradients(ac, fc, st, wrt=("planform",), outputs=outputs).jacobian
        step = 1.e-5

        def loads(surface_name, delta):
            other = _wrapped_aircraft()
            for surf in other.surfaces:
                if surf.name == surface_name:
                    surf.dihedral += delta
            t = vt.analyze(other, fc, st).totals
            return np.array([getattr(t, o) for o in outputs])

        for name in ("Middle", "Upper", "Lower"):
            grad = np.array([jac[o]["planform"][name]["dihedral"] for o in outputs])
            coarse = (loads(name, step) - loads(name, -step)) / (2. * step)
            fine = (loads(name, 0.5 * step) - loads(name, -0.5 * step)) / step
            reference = (4. * fine - coarse) / 3.
            np.testing.assert_allclose(grad, reference, rtol=1.e-6, atol=1.e-10)
    finally:
        gpu.set_precision(precision)


@pytest.mark.slow
def test_three_surface_gradient():
    """Check the common offset direction when one branch turns."""
    ac, st, fc = _three_surfaces("2312"), _settings(12), _flow(5.)
    outputs = ("CL", "CY", "Cm")

    def loads(angle):
        other = ac.clone()
        other.surfaces[3].dihedral += angle
        t = vt.analyze(other, fc, st).totals
        return np.array([getattr(t, name) for name in outputs])

    precision = gpu._precision
    try:
        gpu.set_precision("float64")
        jac = vt.gradients(ac, fc, st, wrt=("planform",), outputs=outputs).jacobian
        grad = [jac[o]["planform"]["Lower"]["dihedral"] for o in outputs]
        step = 1.e-5
        np.testing.assert_allclose(grad, (loads(step) - loads(-step)) / (2. * step),
                                   rtol=1.e-6, atol=1.e-10)
    finally:
        gpu.set_precision(precision)


@pytest.mark.slow
@pytest.mark.parametrize("third", [None, "2312", "2412"])
def test_three_surface_refinement(third):
    """The three branches meet on one mean line as the cosine strips narrow."""
    ac = _three_surfaces(third)
    loads = []
    for n in (10, 20, 40, 80):
        result = vt.analyze(ac, _flow(5.), _settings(n))
        assert result.converged
        loads.append(_loads(result))
        lat = result.details["lattice"]
        start = lat.surfaces[1].strips.start * 4
        joint = lat.b[start - 4:start]
        for index in (1, 3):
            row = lat.surfaces[index].strips.start * 4
            np.testing.assert_array_equal(lat.a[row:row + 4], joint)
        if third is None:
            np.testing.assert_array_equal(joint[:, 2], 0.)
        else:
            # The sampled peak depends on the camber station. Check
            # every chord fraction against the smaller physical profile.
            target = lat.camber_frames[3]["lines"][0]
            height = 0.6 * target.at(joint[:, 0] / 0.6)
            angle = np.radians((80. - 55.) / 3.)
            direction = np.array([-np.sin(angle), np.cos(angle)])
            np.testing.assert_allclose(joint[:, 1:] - [4., 0.], height[:, None] * direction,
                                       rtol=1.e-12, atol=1.e-14)
            if third == "2412":
                assert np.max(np.linalg.norm(joint[:, 1:] - [4., 0.], axis=1)) > 0.01
        assert result.totals.trust.rating != "HIGH"
    loads = np.array(loads)
    assert np.all(loads[:, 0] > 0.)
    assert np.all(loads[:, 2] < 0.)
    assert np.max(np.ptp(loads, axis=0)) < 0.02
    assert np.max(np.abs(loads[-1] - loads[-2])) < 0.001


@pytest.mark.slow
@pytest.mark.parametrize("third", [None, "2312", "2412"])
def test_lateral_moment_chord_refinement(third):
    """Check roll and yaw separately on three chord grids at fixed span resolution."""
    moments = []
    for nc in (4, 6, 8):
        st = _settings(40)
        st.n_chord = nc
        result = vt.analyze(_three_surfaces(third), _flow(5.), st)
        assert result.converged
        assert result.totals.trust.rating != "HIGH"
        moments.append([result.totals.Cl, result.totals.Cn])
    coarse, fine = np.abs(np.diff(moments, axis=0))
    assert fine[0] < coarse[0]
    # Roll still depends on the chord grid. Use each fine moment as its
    # own scale. Yaw changes little but need not approach monotonically.
    assert np.all(fine <= np.array([0.11, 0.01]) * np.abs(moments[-1]) + 1.e-14)


def test_flat_root_cosine_geometry():
    """Keep the joint group and the lattice continuous at the flat limit on a cosine mesh."""
    def build(height):
        ac = _aircraft(80., 0.04, height)
        tip = _aircraft(80., winglet=0.001)
        for surface, other in zip(ac.surfaces[1:], tip.surfaces[1:]):
            surface.sections[-1] = other.sections[-1]
        return lattice.build_lattice(ac, _settings(20), n_chord=4)

    ref = build(0.)
    # This mesh puts the first interior winglet edge in the join group.
    assert any(len(group) > 2 for group in ref.camber_frames[1]["joined"].values())
    for delta in (1.e-8, 1.e-5, 1.e-3):
        lat = build(delta)
        assert [f["joined"] for f in lat.camber_frames] == [f["joined"] for f in ref.camber_frames]
        for name in ("a", "b", "cp", "a_kink", "b_kink"):
            assert np.max(np.abs(getattr(lat, name) - getattr(ref, name))) < 2. * delta


@pytest.mark.parametrize("reverse", [False, True])
def test_flat_limit_of_edge_offsets(reverse):
    """A finite mismatch must not leave a height step at the flat limit."""
    def build(height):
        shapes = (0.04, height)
        ac = _aircraft(80., *(shapes[::-1] if reverse else shapes))
        return lattice.build_lattice(ac, _settings(20), n_chord=4)

    ref = build(0.)
    for delta in (1.e-5, 1.e-3):
        lat = build(delta)
        for name in ("a", "b", "cp", "a_kink", "b_kink"):
            # The chord is parallel to x. A straight leg has constant y and z.
            x, y = (getattr(l, name)[:, 1:] for l in (ref, lat))
            assert np.max(np.abs(x - y)) < 2. * delta


def test_matching_root_with_different_tip():
    """Keep the span variation of an interior edge as the end profiles approach equality."""
    def build(height):
        ac = _aircraft(80., 0.04, height)
        for surface, other in zip(ac.surfaces[1:], _aircraft(80., winglet=0.02).surfaces[1:]):
            surface.sections[-1] = other.sections[-1]
        return lattice.build_lattice(ac, _settings(20), n_chord=4)

    ref = build(0.04)
    for delta in (1.e-9, 1.e-5, 1.e-3):
        lat = build(0.04 + delta)
        for name in ("a", "b", "cp", "a_kink", "b_kink"):
            assert np.max(np.abs(getattr(lat, name) - getattr(ref, name))) < 2. * delta


def test_different_camber_hinge():
    """The height difference is a function of chord fraction, not a peak ratio."""
    ac = _aircraft(0., winglet="2312")
    ac.surfaces[0].controls = [vt.ControlSurface(name="flap", eta_start=0., eta_end=1.,
                                                hinge_x_c=0.75, deflection=0.)]
    lat = lattice.build_lattice(ac, _settings(20), n_chord=4)
    wing, tip, _ = lat.camber_frames
    a, b = wing["lines"][-1], tip["lines"][0]
    xi = np.union1d(a.x, b.x)
    delta = np.max(np.abs(a.at(xi) - b.at(xi)))
    length = lattice.CAMBER_FOLD_BLEND_FACTOR * wing["chord"][-1] * delta
    t = (wing["le"][-1, 1] - wing["le"][-2, 1]) / length
    assert 0. < t < 1.
    weight = t * t * (3. - 2. * t)
    hinge, _ = lat.geom_cache["flap_hinges"][lat.surfaces[0].strips.stop - 1]
    z = weight * a.at(0.75) + (1. - weight) * b.at(0.75)
    np.testing.assert_allclose(hinge[2], wing["chord"][-2] * z, rtol=1.e-12, atol=1.e-14)


@pytest.mark.parametrize("winglet", [None, "2412"])
def test_small_fold_height_and_rating(winglet):
    """Use the height blend at zero dihedral. Limit the rating only above the kink angle."""
    from ventorum.core.trust import WINGLET_KINK_NOTE_DEG

    for angle in (0., 1.e-4, 1., 5., WINGLET_KINK_NOTE_DEG, WINGLET_KINK_NOTE_DEG + 1.e-4):
        result = vt.analyze(_aircraft(angle, winglet=winglet), _flow(5.), _settings(20))
        lat = result.details["lattice"]
        assert lat.camber_frames[0]["cp_factor"][-1] < 1.
        trust = result.totals.trust
        cap = angle > WINGLET_KINK_NOTE_DEG
        assert any("unverified" in w and "camber" in w for w in trust.warnings) == cap
        assert trust.rating == ("MODERATE" if cap else "HIGH")
        if angle == 0.:
            ref = result
        elif angle == 1.e-4:
            np.testing.assert_allclose(_loads(result), _loads(ref), rtol=0., atol=1.e-6)
            np.testing.assert_allclose(lat.cp, ref.details["lattice"].cp, rtol=0., atol=2.e-6)


@pytest.mark.parametrize("shape", ["0012", "2412", "4412"])
def test_matching_camber_bits(shape, monkeypatch):
    """A matched pair keeps the ordinary fold and all its original offsets."""
    ac = _aircraft(80., shape, shape)
    actual = vt.analyze(ac, _flow(5.), _settings(20))
    assert all("cp_factor" not in f for f in actual.details["lattice"].camber_frames)
    monkeypatch.setattr(lattice, "_joint_camber_factors", lambda *args, **kwargs: None)
    ref = vt.analyze(ac.clone(), _flow(5.), _settings(20))
    for name in ("a", "b", "cp", "a_kink", "b_kink", "normal_bc"):
        np.testing.assert_array_equal(getattr(actual.details["lattice"], name), getattr(ref.details["lattice"], name))
    np.testing.assert_array_equal(actual.details["gamma"], ref.details["gamma"])
    np.testing.assert_array_equal(_loads(actual), _loads(ref))


@pytest.mark.slow
@pytest.mark.parametrize("angle", [80., 90.])
@pytest.mark.parametrize("beta", [0., 5.])
@pytest.mark.parametrize("ground", [False, True])
def test_one_sided_camber_refinement(angle, beta, ground):
    """Lift and yaw used to change sign as the strips got narrower."""
    ac = _aircraft(angle)
    ac.compute_reference_values()
    flow = _flow(beta, 0.2 * ac.c_ref if ground else None)
    loads = []
    for n in (10, 20, 30, 40, 80):
        result = vt.analyze(ac, flow, _settings(n))
        assert result.converged
        _check_trust(result)
        t = result.totals
        loads.append([t.CL, t.CDi, t.CY, t.Cl, t.Cm, t.Cn])
    loads = np.array(loads)
    assert np.all(loads[:, 0] > 0.5)
    assert np.all(np.ptp(loads, axis=0) < 0.02)
    assert np.all(np.abs(loads[-1] - loads[-2]) < 0.005)
    assert np.max(np.abs(loads[-1] - loads[-2])) < 0.001


@pytest.mark.parametrize("flat", [None, "0012"])
def test_one_sided_camber_geometry(flat):
    """The legs lie on one chord at both joints. The wing still has camber slope."""
    ac = _aircraft(90., winglet=flat)
    lat = lattice.build_lattice(ac, _settings(40), n_chord=4)
    wing, right, left = lat.surfaces
    for inner, outer in ((wing, right), (left, wing)):
        i = slice((inner.strips.stop - 1) * 4, inner.strips.stop * 4)
        j = slice(outer.strips.start * 4, (outer.strips.start + 1) * 4)
        np.testing.assert_array_equal(lat.b[i], lat.a[j])
        np.testing.assert_array_equal(lat.b[i, 2], 0.)
        np.testing.assert_array_equal(lat.b_kink[i, 2], 0.)
        np.testing.assert_array_equal(lat.a_kink[j, 2], 0.)
    assert lat.normal_bc[0, 0] < 0. < lat.normal_bc[3, 0]
    assert lat.cp[0:4, 2].max() < 0.001
    assert lat.cp[40 * 4:41 * 4, 2].max() > 0.04
    # Keep physical camber for ground clearance, including at the tip.
    _, height = lat.camber_frames[0]["profile_points"]
    assert height[-1].max() > 0.02


@pytest.mark.parametrize("wing, winglet", [(None, None), ("0012", "0012"), ("4412", "4412"),
                                          ("4412", "2412"), (None, "4412")])
def test_ordinary_winglet_lattice(wing, winglet):
    """Preserve the fold blend at a matched joint and cover camber on the outer side."""
    ac = _aircraft(80., wing, winglet)
    lat = lattice.build_lattice(ac, _settings(20), n_chord=4)
    joint = lat.b[39 * 4:40 * 4]
    if wing == "4412" and winglet == "2412":
        # The common height is now that of the smaller profile. Measure
        # it along the offset normal, which turns through the fold.
        assert np.max(np.linalg.norm(joint[:, 1:] - [4., 0.], axis=1)) > 0.01
        assert any("unverified" in note and "camber" in note for note in lat.join_warnings)
    elif wing == "4412":
        assert np.max(joint[:, 2]) > 0.01
    else:
        np.testing.assert_array_equal(joint[:, 2], 0.)
    assert any("one-sided camber" in note for note in lat.join_warnings) == (winglet == "4412" and wing is None)


def test_blended_winglet_keeps_the_mean_surface():
    """A smooth change of dihedral on one cambered surface needs no projection."""
    wing = _aircraft(80.).surfaces[0]
    wing.semi_span = 4.3
    stations = [(0., 1.5, 0.), (4., 0.6, 0.), (4.15, 0.55, 0.05), (4.23, 0.5, 0.2), (4.3, 0.3, 0.8)]
    wing.sections = [vt.WingSection(y / wing.semi_span, c, z_le=z, shape="4412", airfoil=vt.LinearAirfoil(alpha_L0=-0.07))
                     for y, c, z in stations]
    lat = lattice.build_lattice(vt.Aircraft(surfaces=[wing]), _settings(20), n_chord=4)
    assert "cp_factor" not in lat.camber_frames[0]
    assert not any("one-sided camber" in note for note in lat.join_warnings)
    assert np.max(np.abs(lat.b[-4:, 1] - wing.semi_span)) > 0.01


def _check_trust(result):
    trust = result.totals.trust
    assert trust.rating != "HIGH"
    assert any("one-sided camber" in note for note in trust.warnings)
    assert any("one-sided camber" in note for note in result.details["notes"])


def test_one_sided_camber_trust():
    """A small linear residual alone cannot establish mesh convergence at this joint."""
    _check_trust(vt.analyze(_aircraft(80.), _flow(5.), _settings(20)))


@pytest.mark.gpu
@pytest.mark.parametrize("winglet", [None, "2412", "2312"])
def test_one_sided_camber_gpu(winglet):
    """Check the loads and trust cap at two and three branches on the GPU."""
    if not gpu.available():
        pytest.skip("No CUDA GPU.")
    old, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_precision("float64")
        loads = []
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            ac = _three_surfaces(winglet) if winglet == "2312" else _aircraft(80., winglet=winglet)
            result = vt.analyze(ac, _flow(5.), _settings(20))
            assert result.details.get("device", "cpu") == device
            if winglet is None:
                _check_trust(result)
            else:
                assert result.totals.trust.rating == "MODERATE"
                assert any("unverified" in w and "camber" in w for w in result.totals.trust.warnings)
            t = result.totals
            loads.append([t.CL, t.CDi, t.CY, t.Cl, t.Cm, t.Cn])
        np.testing.assert_allclose(*loads, rtol=1e-12, atol=1e-14)
    finally:
        gpu.set_device(old)
        gpu.set_precision(precision)


@pytest.mark.slow
@pytest.mark.parametrize("n", [20, 40])
def test_different_camber_planform(n):
    """Check the moving blend length and section frame on the refined meshes."""
    from ventorum.sensitivity import check_gradients

    precision = gpu._precision
    try:
        gpu.set_precision("float64")
        report = check_gradients(_aircraft(80., winglet="2412"), _flow(5.), _settings(n),
                                 wrt=("planform",), outputs=("CL", "Cm", "Cn", "CDi"))
        assert report["pass"], report["reasons"]
        assert report["compared"] > 0
    finally:
        gpu.set_precision(precision)


@pytest.mark.slow
@pytest.mark.parametrize("angle", [0., 80.])
def test_larger_winglet_gradient(angle):
    """Check the adjoint when the larger profile has a nearby interior edge."""
    ac = _aircraft(angle, "2412", "4412")
    fc, st = _flow(5.), _settings(20)
    precision = gpu._precision
    try:
        gpu.set_precision("float64")
        result = vt.gradients(ac, fc, st, wrt=("planform",), outputs=("CDi",))
        # The strips at the joint have the small core of the narrow winglet
        # strip. The round-off of two legs on one line grows with 1 / rc^2.
        assert result.forward_mismatch <= 3.e-12
        grad = result.jacobian["CDi"]["planform"]["Winglet"]["incidence"]

        def drag(angle_rad):
            other = ac.clone()
            other.surfaces[1].incidence = angle_rad
            return vt.analyze(other, fc, st).totals.CDi

        def difference(step):
            return (drag(step) - drag(-step)) / (2. * step)

        reference = (4. * difference(5.e-6) - difference(1.e-5)) / 3.
        np.testing.assert_allclose(grad, reference, rtol=1.e-6, atol=1.e-14)
    finally:
        gpu.set_precision(precision)


@pytest.mark.slow
@pytest.mark.parametrize("n", [5, 8])
def test_one_sided_camber_gradients(n):
    """Check both geometric derivatives with a cambered surface at a fold."""
    from ventorum.core.datatypes import NodeDisplacements
    from ventorum.sensitivity import check_gradients

    ac = _aircraft(80.)
    flow, settings = _flow(5.), _settings(n)
    outputs = ("CL", "Cm", "Cn")
    # Use double precision for the small lift derivative with respect
    # to winglet incidence. The finer mesh resolves the height blend.
    precision = gpu._precision
    try:
        gpu.set_precision("float64")
        # A random perturbation can change the leg force rule when a
        # gap equals the join tolerance. CDi uses the Trefftz plane and
        # remains differentiable across such a switch.
        for wrt in (("nodes",), ("planform",)):
            report = check_gradients(ac, flow, settings, wrt=wrt, outputs=(*outputs, "CDi"), node_step=1.e-5)
            assert report["pass"], report.get("reasons")
            assert report["compared"] > 0
        # Check this component also when the difference error estimate
        # prevents an automatic comparison.
        entry = report["details"]["CL:planform.Winglet.incidence"]
        np.testing.assert_allclose(entry["grad"], entry["ref"], rtol=1e-6, atol=1e-14)

        # Move the next leading-edge node inboard of the joint. This
        # changes the local geometry and keeps the leg rules fixed.
        jac = vt.gradients(ac, flow, settings, outputs=outputs, wrt=("nodes",)).jacobian
        grad = [jac[o]["nodes"]["Wing"]["le"][-2, 2] for o in outputs]

        def loads(dz):
            perturbed = ac.clone()
            le = np.zeros((n + 1, 3))
            le[-2, 2] = dz
            perturbed.surfaces[0].node_displacements = NodeDisplacements(le, np.zeros_like(le))
            t = vt.analyze(perturbed, flow, settings).totals
            return np.array([getattr(t, o) for o in outputs])

        def difference(step):
            return (loads(step) - loads(-step)) / (2. * step)

        reference = (4. * difference(5.e-6) - difference(1.e-5)) / 3.
        np.testing.assert_allclose(grad, reference, rtol=1e-6, atol=1e-14)
    finally:
        gpu.set_precision(precision)


def test_joint_hinge_and_edge_derivative():
    """Check a hinge and a moving edge inside the transition to the chord plane."""
    torch = pytest.importorskip("torch")
    from ventorum.sensitivity.reference import _TorchOps

    ac = _aircraft(90.)
    ac.surfaces[0].controls = [vt.ControlSurface(name="flap", eta_start=0., eta_end=1.,
                                                hinge_x_c=0.75, deflection=0.)]
    lat = lattice.build_lattice(ac, _settings(20), n_chord=4)
    frame = lat.camber_frames[0]
    i = lat.surfaces[0].strips.stop - 1
    a, b = lat.geom_cache["flap_hinges"][i]
    assert b[2] == 0.
    assert 0. < frame["offset_chord"][i] < frame["chord"][i]
    expected = frame["offset_chord"][i] * frame["lines"][-1].at(np.array(0.75))
    np.testing.assert_allclose(a[2], expected, rtol=1e-12, atol=1e-14)

    le, te = frame["le"], frame["te"]
    frac = lat.cp_frac[lat.surfaces[0].strips]
    edge, _ = lattice._joint_camber_factors(_TorchOps, torch.tensor(le), torch.tensor(te),
                                            torch.tensor(frac), frame["folds"])
    np.testing.assert_allclose(edge.numpy() * frame["chord"], frame["offset_chord"], rtol=1e-12, atol=1e-14)
    x = torch.tensor(te, requires_grad=True)
    edge, _ = lattice._joint_camber_factors(_TorchOps, torch.tensor(le), x, torch.tensor(frac), frame["folds"])
    edge[i].backward()
    step = np.zeros_like(te)
    step[-1, 0] = 1.e-6
    values = [lattice._joint_camber_factors(lattice._NumpyOps, le, t, frac, frame["folds"])[0][i]
              for t in (te + step, te - step)]
    assert abs(x.grad[-1, 0].item()) > 0.
    np.testing.assert_allclose(x.grad[-1, 0].item(), (values[0] - values[1]) / 2.e-6, rtol=1e-8, atol=1e-14)
