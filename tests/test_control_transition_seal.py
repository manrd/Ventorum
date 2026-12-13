"""Check the lattice where two controls meet at different hinges."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.loads import leg_force_rules
from ventorum.aero.vortex_ring import ring_normal_influence
from ventorum.geometry.lattice import build_lattice
from ventorum.unsteady.harmonic import _HarmonicRingSystem
from ventorum.unsteady.rings import _steady_ring_influence, build_ring_lattice
from ventorum.unsteady.timedomain import _build_control_rig, _deform_body_geometry


def _aircraft(shape=None):
    wing = vt.LiftingSurface(
        name="Wing", semi_span=5.0,
        sections=[vt.WingSection(eta, 1.0, shape=shape) for eta in (0.0, 1.0)],
        controls=[
            vt.ControlSurface("flap", 0.0, 0.5, 0.60, np.radians(15.0)),
            vt.ControlSurface("aileron", 0.5, 1.0, 0.80, np.radians(15.0)),
        ],
    )
    return vt.Aircraft(surfaces=[wing])


def _settings(n_chord):
    return vt.SolverSettings(solver_type="vlm", n_panels=10, spacing="uniform", n_chord=n_chord)


@pytest.fixture
def seal():
    return build_lattice(_aircraft(), _settings(16), n_chord=16)


def test_control_point_and_normal_turn_together(seal):
    """The normal turns even if the hinge crosses the panel before the control point."""
    moved = np.abs(seal.cp[:, 2]) > 1e-12
    turned = np.abs(seal.normal_bc[:, 0]) > 1e-12
    assert moved.any() and not moved.all()
    np.testing.assert_array_equal(turned, moved)


def test_legs_share_the_same_hinge_and_trailing_edge(seal):
    """The common edge has one bend [m], even when the bound stations differ."""
    for s in (4, 14):
        inner = s * seal.n_chord + np.arange(seal.n_chord)
        outer = inner + seal.n_chord
        np.testing.assert_allclose(seal.b_kink[inner], seal.a_kink[outer], atol=1e-14, rtol=0)
        np.testing.assert_allclose(seal.b_te[inner], seal.a_te[outer], atol=1e-14, rtol=0)
        # A moved chordwise node changes a leg length. Its line must stay the same.
        v = seal.b[inner] - seal.b_kink[inner]
        w = seal.a[outer] - seal.a_kink[outer]
        np.testing.assert_allclose(np.cross(v, w), 0.0, atol=1e-14, rtol=0)


def test_leg_force_normals_follow_each_edge(seal):
    """On a straight strip, only the segment aft of the local hinge turns."""
    normal = leg_force_rules(seal)[0].reshape(4, seal.n_panels, 3)
    for s in (4, 5, 14, 15):
        p = s * seal.n_chord + np.arange(seal.n_chord)
        for side, points in enumerate((seal.a, seal.b)):
            aft = np.abs(points[p, 2]) > 1e-12
            np.testing.assert_array_equal(np.abs(normal[side, p, 0]) > 1e-12, aft)
            np.testing.assert_array_equal(np.abs(normal[2 + side, p, 0]) > 1e-12, ~aft)


def test_cambered_seal_uses_one_leg_chain():
    """At matching chord stations, the two chains have the same nodes [m]."""
    lat = build_lattice(_aircraft("2412"), _settings(20), n_chord=20)
    assert lat.leg_next is not None
    for s in (4, 14):
        p = s * lat.n_chord + np.arange(lat.n_chord)
        np.testing.assert_allclose(lat.b_kink[p], lat.a_kink[p + lat.n_chord], atol=1e-14, rtol=0)
        normal = leg_force_rules(lat)[0].reshape(4, lat.n_panels, 3)
        for row in (0, 2):
            np.testing.assert_allclose(normal[row + 1, p], normal[row, p + lat.n_chord], atol=1e-14, rtol=0)


@pytest.fixture
def cpu():
    device, precision = gpu.get_device(), gpu._precision
    gpu.set_device("cpu")
    gpu.set_precision("float64")
    yield
    gpu.set_device(device)
    gpu.set_precision(precision)


def test_flap_lift_derivative_converges(cpu):
    """Refine with both hinges and the strip-centre hinges on chordwise nodes."""
    ac = _aircraft()
    cond = vt.FlightCondition(V_inf=50.0, alpha=np.radians(5.0))
    values = [
        vt.control_derivatives(ac, cond, _settings(n), controls=["flap"], hinge_alpha=False).derivatives["flap"].CL
        for n in (20, 40, 80)
    ]
    coarse, fine = np.abs(np.diff(values))
    assert fine < coarse, values
    assert fine < 0.05 * abs(values[-1]), values


@pytest.mark.parametrize("shape", [None, "2412"])
def test_seal_control_gradients(cpu, shape):
    """Check the flap and aileron derivatives [1/rad] on both types of leg."""
    cond = vt.FlightCondition(V_inf=50.0, alpha=np.radians(5.0))
    check = vt.check_gradients(
        _aircraft(shape), cond, _settings(16), wrt=("controls",), outputs=("CL", "Cm"), n_directions=0,
    )
    assert check["groups"]["controls"]["compared"] == 4
    assert check["pass"], check["details"]


def _transition(n_chord, angle, shape=None):
    """Build a seal with a control point on the hinge or with a one-strip gap."""
    if n_chord == 19:
        # The strip next to the join has a control point on the blended hinge.
        chord, start, inner, outer = 1.2, 0.5, 9 / 19, 16 / 19
    else:
        # With two rows, one last bound point is ahead of its edge hinge.
        chord, start, inner, outer = 1.0, 2 / 3, 0.6875, 0.8125
    wing = vt.LiftingSurface(
        semi_span=3.0,
        sections=[vt.WingSection(eta, chord, shape=shape) for eta in (0.0, 1.0)],
        controls=[vt.ControlSurface("inner", 0.0, 0.5, inner),
                  vt.ControlSurface("outer", start, 1.0, outer, angle)],
    )
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    settings = vt.SolverSettings(n_panels=6, n_chord=n_chord, spacing="uniform", chord_spacing="uniform")
    return ac, build_lattice(ac, settings, n_chord=n_chord, chord_spacing="uniform")


@pytest.mark.parametrize("n_chord,shape", [(19, "2412"), (4, None), (4, "2412"), (2, None), (2, "2412")])
def test_transition_at_control_point_or_last_bound(n_chord, shape):
    """Check the points [m] and normals [-] on both sides of the join."""
    angle = 0.15  # rad
    _, lat = _transition(n_chord, 0.0, shape)
    _, target = _transition(n_chord, angle, shape)
    rings, expected = build_ring_lattice(lat), build_ring_lattice(target)
    rig, _, _ = _build_control_rig(lat, rings, leg_force_rules(lat)[0], {"outer": np.full(3, angle)},
                                   np.arange(3, dtype=float), 1.0)
    moved = _deform_body_geometry(rig, lat, rings, rig.dd_edges[0])
    for i, reference in ((2, target.cp), (3, target.normal_bc), (4, expected.corners),
                         (9, expected.side_nodes), (10, target.a_kink), (11, target.b_kink),
                         (12, leg_force_rules(target)[0])):
        np.testing.assert_allclose(moved[i], reference, rtol=1e-12, atol=1e-13)


def test_gap_closure_velocity(cpu):
    """Differentiate the extended ring corners [m/rad] across a one-strip gap."""
    ac, lat = _transition(4, 0.0)
    condition = vt.FlightCondition(V_inf=20.0, alpha=np.radians(3.0))
    system = _HarmonicRingSystem(lat, condition, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref,
                                 ref_point=ac.ref_point, controls=("outer",))
    mode = system._flap_modes["outer"]
    step = 1e-5  # rad
    minus, plus = [build_ring_lattice(_transition(4, d)[1]) for d in (-step, step)]
    for velocity, name in ((mode.u_L, "te_left"), (mode.u_R, "te_right")):
        expected = (getattr(plus, name) - getattr(minus, name)) / (2 * step)
        np.testing.assert_allclose(velocity, expected, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("extension", [0.0, 0.25])
def test_gap_return_core_includes_physical_trailing_edge(extension):
    """Check the return influence [1/m] when the last leg bends at the hinge."""
    # Four rows now fit both gap hinges. Two rows still need a bend
    # on the last leg and exercise the return path through that bend.
    _, lat = _transition(2, 0.15)
    rings = build_ring_lattice(lat, te_extension_fraction=extension)
    last = rings.te_indices[[2, 9]]  # The gap on each half of the wing.
    assert np.all(rings.side_counts[last].max(axis=1) == (2 if extension else 1))
    assert np.all(lat.rc[last - 1] != lat.rc[last])

    def return_columns(radius):
        return ring_normal_influence(rings.cp, rings.normal_bc, rings.corners[last], radius,
                                     side_nodes=rings.side_nodes[last], side_counts=rings.side_counts[last])

    # Each penultimate ring subtracts the last closed ring. Both copies
    # of that path must use the core of the last panel.
    radius = lat.rc[last[0] - 1]
    single = _steady_ring_influence(rings, rc=radius)[:, last - 1]
    expected = single + return_columns(radius) - return_columns(lat.rc[last])
    actual = _steady_ring_influence(rings)[:, last - 1]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def _turned_panels(aircraft, settings, n_chord):
    """Return the panels whose control point moves and whose normal turns."""
    lattice = build_lattice(aircraft, settings, n_chord=n_chord)
    neutral = aircraft.clone()
    for surf in neutral.surfaces:
        for control in surf.controls:
            control.deflection = 0.0
    base = build_lattice(neutral, settings, n_chord=n_chord)
    moved = np.linalg.norm(lattice.cp - base.cp, axis=1) > 1e-12
    turned = np.linalg.norm(lattice.normal_bc - base.normal_bc, axis=1) > 1e-12
    return lattice, moved, turned


def test_high_slope_control_point_on_the_flap():
    """A control point aft of the hinge uses the flap normal, also ahead of the hinge panel."""
    airfoil = vt.LinearAirfoil(a0=10.5)
    wing = vt.LiftingSurface(
        name="Wing", semi_span=5.0,
        sections=[vt.WingSection(eta, 1.0, airfoil=airfoil) for eta in (0.0, 1.0)],
        controls=[vt.ControlSurface("flap", 0.0, 1.0, 0.75, np.radians(10.0))],
    )
    settings = vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=4, spacing="uniform")
    lattice, moved, turned = _turned_panels(vt.Aircraft(surfaces=[wing]), settings, 4)
    np.testing.assert_array_equal(turned, moved)
    # The third panel starts ahead of the hinge, but its control point is aft of it.
    rows = moved.reshape(-1, lattice.n_chord)
    assert np.all(rows == [False, False, True, True])


def _side_edge_aircraft():
    wing = vt.LiftingSurface(
        name="Wing", semi_span=5.0, sweep_le=np.radians(20.0), incidence=np.radians(2.0),
        sections=[vt.WingSection(0.0, 2.0, twist=np.radians(1.0)),
                  vt.WingSection(0.6, 1.4, twist=np.radians(-1.0)),
                  vt.WingSection(1.0, 0.7, twist=np.radians(-3.0))],
        controls=[vt.ControlSurface("flap", 0.1, 0.5, 0.7, np.radians(10.0)),
                  vt.ControlSurface("aileron", 0.55, 0.95, 0.75, np.radians(8.0), symmetric=False)],
    )
    return vt.Aircraft(surfaces=[wing])


def test_side_edge_point_and_normal_turn_together():
    """At the side edges of a flap and an aileron the point and normal turn together."""
    settings = vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=4, spacing="cosine")
    lattice, moved, turned = _turned_panels(_side_edge_aircraft(), settings, 4)
    np.testing.assert_array_equal(turned, moved)
    # The side-edge strips have a moved last panel.
    assert moved.reshape(-1, lattice.n_chord)[:, -1].sum() > 0


@pytest.mark.slow
def test_side_edge_flap_derivative_converges(cpu):
    """The steady flap derivative converges monotonically with the chordwise rows."""
    cond = vt.FlightCondition(V_inf=50.0, alpha=np.radians(4.0))
    values = []
    for n in (10, 20, 40, 80):
        settings = vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=n, spacing="cosine",
                                     chord_spacing="uniform")
        values.append(vt.control_derivatives(_side_edge_aircraft(), cond, settings, controls=["flap"],
                                             step_deg=0.5, hinge_alpha=False).derivatives["flap"].CL)
    steps = np.diff(values)
    assert np.all(steps > 0.0), values
    assert np.all(np.diff(steps) < 0.0), values
