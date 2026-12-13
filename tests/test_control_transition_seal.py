"""Check the steady lattice where two controls meet at different hinges."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.loads import leg_force_rules
from ventorum.geometry.lattice import build_lattice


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
