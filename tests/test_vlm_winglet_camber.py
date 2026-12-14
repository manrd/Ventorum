"""Check the VLM at a wing and winglet joint with two section profiles."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.geometry import lattice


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


_LEG_RULE_TIE = (
    "The first interior edge is one strip width from the joint, and the leg join tolerance is the same width. "
    "Round-off then decides the leg force rule of that edge, so the loads can step at the flat limit."
)


@pytest.mark.parametrize("base, sign, n", [
    (0., 1., 10), (0.04, -1., 10), (0.04, 1., 10), (0.04, -1., 20),
    pytest.param(0., 1., 20, marks=pytest.mark.xfail(reason=_LEG_RULE_TIE)),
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
@pytest.mark.parametrize("winglet", [None, "2412"])
def test_one_sided_camber_gpu(winglet):
    """Check the loads and the trust cap on the GPU."""
    if not gpu.available():
        pytest.skip("No CUDA GPU.")
    old, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_precision("float64")
        loads = []
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            result = vt.analyze(_aircraft(80., winglet=winglet), _flow(5.), _settings(20))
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
        assert result.forward_mismatch <= 1.e-12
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
