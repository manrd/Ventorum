"""Check wake outflow at a curved trailing edge and core clearance."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.system import wake_direction
from ventorum.core.errors import ValidityError
from ventorum.geometry.lattice import build_lattice
from ventorum.solvers.vlm_settings import VLMSettings


def _wing(span=0.6, curved=True):
    """Make a rectangular wing with an optional elliptic end at each tip [m]."""
    stations = [0., 1.]
    if curved:
        stations = np.r_[0., 0.75 + 0.25 * np.sin(np.linspace(0, np.pi / 2, 13))]
    sections = []
    for eta in stations:
        chord = 1.0
        if curved:
            chord = np.sqrt(max(0., 1. - max(0., 4. * eta - 3.) ** 2)) * 0.98 + 0.02
        sections.append(vt.WingSection(eta, chord, x_le=0.4 * (1. - chord), shape="2412",
                                       airfoil=vt.LinearAirfoil(a0=6.5, alpha_L0=-0.035)))
    return vt.Aircraft(surfaces=[vt.LiftingSurface("Wing", semi_span=span, sections=sections)])


def _flow(beta=18., mach=None):
    return vt.FlightCondition(V_inf=32., alpha=np.radians(8.), beta=np.radians(beta), mach=mach)


def _settings(n, fixed=False, wake="freestream"):
    return VLMSettings(solver_type="vlm", n_panels=n, spacing="uniform", n_chord=4,
                       fixed_control_points=fixed, wake_alignment=wake)


@pytest.mark.parametrize("span", [0.6, 1.7])
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("beta, mach", [(18., None), (-18., 0.1)])
def test_inward_wake_at_a_rounded_tip(span, fixed, beta, mach):
    """The projected wake runs into the planform before it reaches the next edge."""
    ac, flow, settings = _wing(span), _flow(beta, mach), _settings(40, fixed)
    lat = build_lattice(ac, settings, n_chord=4)
    d = wake_direction(flow)
    delta = lat.te_right - lat.te_left
    outflow = d[0] * delta[:, 1] - d[1] * delta[:, 0]
    assert outflow[len(outflow) // 2] > 0
    assert outflow[-1 if beta > 0. else 0] < 0
    with pytest.raises(ValidityError, match="wake.*trailing edge.*body"):
        vt.analyze(ac, flow, settings)


def test_straight_tangent_edge_has_no_bend():
    """Round-off can give opposite signs to the widths of two tangent strips."""
    from ventorum.aero.vortex import _check_wake_outflow

    points = np.array([[0., 0., 0.], [1., 1., 0.], [2., np.nextafter(2., 3.), 0.]])
    _check_wake_outflow(points[:-1], points[1:], np.array([1., 1., 0.]) / np.sqrt(2.))


def test_ground_image_is_not_a_second_trailing_edge():
    """Check the physical trailing edge when the second half contains images."""
    flow = _flow()
    flow.h = 2.0
    with pytest.raises(ValidityError, match="wake.*trailing edge"):
        vt.analyze(_wing(), flow, _settings(24))


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("span", [0.6, 1.7])
def test_body_wake_refinement(span, fixed):
    """Check lift and pitch with a body wake on the same faired geometry."""
    ac, flow = _wing(span), _flow()
    pairs = []
    for n in (40, 48, 49, 60, 80):
        t = vt.analyze(ac, flow, _settings(n, fixed, "body")).totals
        pairs.append([t.CL, t.Cm])
    assert np.all(np.ptp(pairs, axis=0) < 0.02)


def _tapered_tip():
    """Make a cambered wing with a narrow elliptic tip [m]."""
    sections = []
    for eta in np.r_[0., 0.85 + 0.15 * np.sin(np.linspace(0., np.pi / 2, 17))]:
        radius = max(0., (eta - 0.85) / 0.15)
        chord = 0.005 + np.sqrt(max(0., 1. - radius**2))
        sections.append(vt.WingSection(eta, chord, x_le=0.3 * (1. - chord), shape="4412",
                                       airfoil=vt.LinearAirfoil(a0=6.7, alpha_L0=-0.07)))
    return vt.Aircraft(surfaces=[vt.LiftingSurface("Wing", semi_span=0.45, sections=sections)])


@pytest.mark.parametrize("fixed", [False, True])
def test_tapered_mean_line_tip_converges(fixed):
    """Refine a tip where the spanwise camber drop exceeds the strip width."""
    ac = _tapered_tip()
    loads = []
    for n in (40, 60, 78, 80):
        settings = _settings(n, fixed, "body")
        settings.report_condition = True
        r = vt.analyze(ac, _flow(), settings)
        assert r.converged
        assert r.details["condition_number"] < 1e4
        assert r.details["lattice"].n_strips == 2 * n
        assert any("chord plane" in note for note in r.totals.trust.warnings)
        loads.append([r.totals.CL, r.totals.Cm])
    assert np.all(np.ptp(loads, axis=0) < 0.02)


def test_tip_projection_keeps_camber_slope_and_section_moment_rule():
    """Check the reference plane, the spline slope and the moving-point derivatives."""
    ac = _tapered_tip()
    lat = build_lattice(ac, _settings(10), n_chord=4)
    assert lat.geometric_camber.all()
    for points in (lat.a, lat.b, lat.cp):
        np.testing.assert_array_equal(points[:, 2], 0.)
    xi = np.array([0.25, 0.75])
    line = lat.camber_frames[0]["lines"][0]
    np.testing.assert_array_equal(line._spline(xi, 1), 0.)
    step = 1.e-6
    slope_change = (line.at(xi + step, derivative=True) - line.at(xi - step, derivative=True)) / (2 * step)
    np.testing.assert_allclose(line._spline(xi, 2), slope_change, rtol=1e-8, atol=1e-10)
    assert lat.normal_bc[0, 0] < 0. < lat.normal_bc[3, 0]
    assert lat.leg_next is not None
    for points in (lat.a_kink, lat.b_kink):
        np.testing.assert_array_equal(points[:, 2], 0.)
    for section in ac.surfaces[0].sections:
        section.shape = "0012"
        section.airfoil = vt.LinearAirfoil()
    lat = build_lattice(ac, _settings(10), n_chord=4)
    assert lat.leg_next is None


def test_straight_trailing_edge_keeps_mean_surface():
    """Keep geometric camber when the same chords end at a straight trailing edge."""
    ac = _tapered_tip()
    for section in ac.surfaces[0].sections:
        section.x_le = 1. - section.chord
    lat = build_lattice(ac, _settings(10), n_chord=4)
    assert lat.cp[:, 2].max() > 0.
    assert lat.leg_next is not None


def test_tip_model_ignores_a_redundant_station():
    """A point on the last straight segment cannot turn off tip protection."""
    ac = _tapered_tip()
    sections = ac.surfaces[0].sections
    a, b = sections[-2:]
    sections.insert(-1, vt.WingSection(0.5 * (a.y_frac + b.y_frac), 0.5 * (a.chord + b.chord),
                                       x_le=0.5 * (a.x_le + b.x_le), shape=a.shape, airfoil=a.airfoil))
    lat = build_lattice(ac, _settings(10), n_chord=4)
    np.testing.assert_array_equal(lat.cp[:, 2], 0.)
    assert any("chord plane" in note for note in lat.join_warnings)


def test_tip_projection_keeps_physical_camber_clearance():
    """An inverted mean line below the ground must still cause a strike."""
    from ventorum.airfoil import airfoil
    from ventorum.airfoil.geometry import AirfoilShape
    from ventorum.core.errors import GroundStrikeError

    ac = _tapered_tip()
    xy = airfoil("4412").coords[::-1].copy()
    xy[:, 1] *= -1.
    shape = AirfoilShape("Inverted", xy)
    for section in ac.surfaces[0].sections:
        section.shape = shape
        section.airfoil = vt.LinearAirfoil(a0=6.7, alpha_L0=0.07)
    lat = build_lattice(ac, _settings(10), n_chord=4)
    np.testing.assert_array_equal(lat.cp[:, 2], 0.)
    assert lat.all_points()[:, 2].min() < -0.03
    with pytest.raises(GroundStrikeError):
        vt.analyze(ac, vt.FlightCondition(V_inf=30., h=0.02), _settings(10))


@pytest.mark.parametrize("curved, beta, wake", [(True, 0., "freestream"), (False, 18., "freestream"),
                                                (True, 18., "body"), (True, 0.1, "freestream")])
def test_outflow_preserves_the_original_solve(curved, beta, wake, monkeypatch):
    """The guard cannot change any circulation or load on a valid mesh."""
    from ventorum.aero import vortex

    ac, flow, settings = _wing(curved=curved), _flow(beta), _settings(16, wake=wake)
    checked = vt.analyze(ac, flow, settings)
    monkeypatch.setattr(vortex, "_check_wake_outflow", lambda *args: None)
    original = vt.analyze(ac, flow, settings)
    np.testing.assert_array_equal(checked.details["gamma"], original.details["gamma"])
    for name in ("CL", "Cm", "Cl", "Cn", "CDi", "CY"):
        assert getattr(checked.totals, name) == getattr(original.totals, name)


def test_core_clearance_uses_forward_ray_and_source_core():
    """Distinguish an upstream point, a core encounter and a miss [m]."""
    from ventorum.core.trust import _wake_core_warning

    ac = _wing(curved=False)
    lat = build_lattice(ac, _settings(8), n_chord=4)
    d = np.array([1., 0., 0.])
    assert _wake_core_warning(lat, d) is None
    origin, radius = lat.a_te[0], lat.rc[0]
    lat.cp[-1] = origin + [-1., 0., 0.]
    assert _wake_core_warning(lat, d) is None
    lat.cp[-1] = origin + [1., 0., 1.1 * radius]
    assert _wake_core_warning(lat, d) is None
    lat.cp[-1] = origin + [1., 0., 0.9 * radius]
    message = _wake_core_warning(lat, d)
    assert "wake ray" in message and "core radius" in message and "control point" in message
    assert _wake_core_warning(lat, wake_direction(_flow())) is None


def test_other_surface_uses_the_combined_core():
    """Include the target core when a wing wake passes close to a tail."""
    from ventorum.core.trust import _wake_core_warning, evaluate_aerodynamic_trust

    ac = _wing(curved=False)
    ac.surfaces.append(vt.LiftingSurface("Tail", semi_span=0.6, position=np.array([2., 0., 0.02]),
                                         sections=[vt.WingSection(0., 0.4), vt.WingSection(1., 0.4)]))
    lat = build_lattice(ac, _settings(8), n_chord=4)
    lat.cp[-1] = lat.b_te[0] + [1., 0., 0.02]
    assert lat.rc.max() < 0.02
    note = _wake_core_warning(lat, np.array([1., 0., 0.]))
    assert "core radius" in note
    trust = evaluate_aerodynamic_trust(AR=2., solver_type="vlm", n_chord=4, notes=[note])
    assert note in trust.warnings


@pytest.mark.gpu
@pytest.mark.parametrize("fixed", [False, True])
def test_gpu_projected_chain_float32(fixed):
    """Keep short leg segments in stretched coordinates on the chord plane."""
    if not gpu.available():
        pytest.skip("No CUDA GPU.")
    old, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_precision("float32")
        values = []
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            r = vt.analyze(_tapered_tip(), _flow(mach=0.1), _settings(40, fixed, "body"))
            assert r.details.get("device", "cpu") == device
            values.append([r.totals.CL, r.totals.Cm])
        np.testing.assert_allclose(*values, rtol=1e-5, atol=1e-14)
    finally:
        gpu.set_device(old)
        gpu.set_precision(precision)


@pytest.mark.gpu
@pytest.mark.parametrize("mach", [None, 0.1])
def test_gpu_tip_wake(mach):
    """Check the same rejection and the accepted body wake on both devices."""
    if not gpu.available():
        pytest.skip("No CUDA GPU.")
    old, precision = gpu.get_device(), gpu._precision
    ac, flow = _wing(), _flow(mach=mach)
    try:
        gpu.set_precision("float64")
        for fixed in (False, True):
            values = []
            for device in ("cpu", "gpu"):
                gpu.set_device(device)
                with pytest.raises(ValidityError, match="wake.*trailing edge.*body"):
                    vt.analyze(ac, flow, _settings(40, fixed))
                r = vt.analyze(ac, flow, _settings(40, fixed, "body"))
                if device == "gpu":
                    assert r.details["device"] == "gpu"
                values.append([r.totals.CL, r.totals.Cm])
            np.testing.assert_allclose(*values, rtol=1e-12, atol=1e-14)
    finally:
        gpu.set_device(old)
        gpu.set_precision(precision)
