"""Check a cambered wing with a flat winglet on each tip."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.geometry import lattice


def _aircraft(angle, wing="4412", winglet=None):
    """Make a tapered wing and mirrored winglets at the given dihedral [deg]."""
    def section(eta, chord, shape):
        polar = vt.LinearAirfoil(alpha_L0={"4412": -0.07, "2412": -0.035}.get(shape, 0.))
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
    if wing == "4412":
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
def test_one_sided_camber_gpu():
    """Check the loads and the trust cap on the GPU."""
    if not gpu.available():
        pytest.skip("No CUDA GPU.")
    old, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_precision("float64")
        loads = []
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            result = vt.analyze(_aircraft(80.), _flow(5.), _settings(20))
            assert result.details.get("device", "cpu") == device
            _check_trust(result)
            t = result.totals
            loads.append([t.CL, t.CDi, t.CY, t.Cl, t.Cm, t.Cn])
        np.testing.assert_allclose(*loads, rtol=1e-12, atol=1e-14)
    finally:
        gpu.set_device(old)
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
