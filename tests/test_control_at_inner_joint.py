# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""A control at a joint with an inner edge of another surface, for example the rudder of a T-tail.

The trailing edge of a deflected rudder left the root edge of the tailplane.
The tip vortex of the fin then lay on the tailplane next to its control
points, or on them. The tailplane got a false lift, and the induced drag could
be negative. The same happened to an elevator in sideslip.

Now the control holds this edge: its nodes go back to the undeflected edge over
0.1 chord, and the flow condition keeps the full deflection. The reference is an
independent vortex-ring lattice on the same strips. Its mesh lines follow the
deflected edges in the plane of the other surface (see ``ring_reference.py``).

The first tests are for the rating of an edge that nothing closes. They switch
the held edges off.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from ring_reference import tail as reference
from ring_reference import twin_tail as twin_reference
from ring_reference import wing_with_fins as wing_reference
import ventorum as vt
from ventorum import gpu
from ventorum.aero.system import freestream_direction, lift_direction
from ventorum.core import trust
from ventorum.geometry import lattice as L
from ventorum.geometry import lattice_cache
from ventorum.geometry.controls import ControlJoinField

RAD = math.pi / 180.0


@pytest.fixture(autouse=True)
def _cpu():
    before = gpu.get_device()
    gpu.set_device("cpu")
    yield
    gpu.set_device(before)


def _tail(rudder=0.0, elevator=0.0, *, strips=8, above=0, hinge=0.7, elevator_hinge=0.7, wing=None, split=False, two_fins=False, shape=None,
          spacing="uniform", swept=False):
    """Return the fin and the tailplane of the reference: chord 1 m, fin span 1.5 m below the tailplane, strips of equal width.

    *above* strips of the fin are above the tailplane, in the same surface or, with *two_fins*, in a second one.
    *split* makes the tailplane of two halves. *wing* is the semi-span [m] of a wing ahead of the tail.
    *swept* moves the tips of the tailplane aft by 0.5 m and gives it a dihedral of 10 deg.
    """
    def fin(name, start, count):
        span, joint = count * 1.5 / strips, 1.5 / (count * 1.5 / strips)
        stations = [0.0, joint, 1.0] if start == 0.0 and joint < 1.0 - 1e-9 else [0.0, 1.0]
        return vt.LiftingSurface(name, semi_span=span, is_symmetric=False, dihedral=0.5 * math.pi, position=np.array([0.0, 0.0, start]),
                                 sections=[vt.WingSection(at, 1.0, shape=shape) for at in stations], n_panels=count, spacing=spacing,
                                 controls=[vt.ControlSurface("rudder", 0.0, 1.0, hinge_x_c=hinge, deflection=rudder * RAD)])

    ends = [vt.WingSection(at, 1.0, x_le=0.5 * at if swept else None, shape=shape) for at in (0.0, 1.0)]
    plane = vt.LiftingSurface("tailplane", semi_span=1.5, position=np.array([0.0, 0.0, 1.5]), sections=ends, n_panels=strips, spacing=spacing,
                              dihedral=10.0 * RAD if swept else 0.0, is_symmetric=not split, controls=[vt.ControlSurface("elevator", 0.0, 1.0, hinge_x_c=elevator_hinge, deflection=elevator * RAD)])
    surfaces = [fin("fin", 0.0, strips if two_fins else strips + above), plane]
    if split:
        surfaces.append(plane.mirrored())
    if two_fins:
        surfaces.append(fin("upper fin", 1.5, above))
    if wing:
        surfaces.insert(0, vt.LiftingSurface("wing", semi_span=wing, position=np.array([-6.0, 0.0, 0.0]), sections=ends))
    return vt.Aircraft(surfaces=surfaces, S_ref=3.0, b_ref=3.0, c_ref=1.0)


def _twin_tail(rudder=0.0, elevator=0.0, *, pieces=1):
    """Return a tailplane with a fin at each tip, in one piece with a section at the tailplane, or above and below it."""
    ends = [vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)]

    def fin(name, start, span, strips, up, stations=(0.0, 1.0)):
        return vt.LiftingSurface(name, semi_span=span, is_symmetric=False, dihedral=up * 0.5 * math.pi, position=np.array([0.0, 1.5, start]),
                                 sections=[vt.WingSection(at, 1.0) for at in stations], n_panels=strips, spacing="uniform",
                                 controls=[vt.ControlSurface("rudder", 0.0, 1.0, hinge_x_c=0.7, deflection=up * rudder * RAD, symmetric=False)])

    plane = vt.LiftingSurface("tailplane", semi_span=1.5, sections=ends, n_panels=8, spacing="uniform",
                              controls=[vt.ControlSurface("elevator", 0.0, 1.0, hinge_x_c=0.7, deflection=elevator * RAD)])
    fins = [fin("fin", -0.75, 1.5, 8, 1.0, (0.0, 0.5, 1.0))] if pieces == 1 else [fin("upper fin", 0.0, 0.75, 4, 1.0), fin("lower fin", 0.0, 0.75, 4, -1.0)]
    return vt.Aircraft(surfaces=[plane, *fins, *(item.mirrored() for item in fins)], S_ref=3.0, b_ref=3.0, c_ref=1.0)


def _settings(rows=10):
    return vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=rows)


def _solve(aircraft, *, sideslip=0.0, incidence=0.0, rows=10, settings=None, **condition):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.analyze(aircraft, vt.FlightCondition(**{"V_inf": 1.0, "alpha": incidence * RAD, "beta": sideslip * RAD, **condition}),
                          settings or _settings(rows))


def _loads_of_the_circulation(result):
    """Return CL and CY [-] of the circulation of the strips (Kutta-Joukowski law with the free stream)."""
    lattice, condition = result.details["lattice"], result.condition
    wind, lift = freestream_direction(condition.alpha, condition.beta), lift_direction(condition.alpha)
    gamma = np.asarray(result.details["gamma"]).reshape(lattice.n_strips, -1).sum(axis=1)
    force = np.sum(np.cross(wind, lattice.te_right - lattice.te_left) * gamma[:, None], axis=0) / (0.5 * condition.V_inf * 3.0)
    return np.array([force @ lift, force @ np.cross(lift, wind)])


def _error(totals, exact):
    """Return the largest error of the loads over the resultant force [-], with half of the error of CDi."""
    force = math.hypot(exact["CL"], exact["CY"])
    return max(abs(totals.CL - exact["CL"]) / force, abs(totals.CY - exact["CY"]) / force, 0.5 * abs(totals.CDi / exact["CDi"] - 1.0))


#: Controls and flow angles [deg], strips on each part and strips of the fin above the tailplane.
OPEN = {
    "rudder 1": (dict(rudder=1.0), 0.0, 12, 0),
    "rudder 3": (dict(rudder=3.0), 0.0, 8, 0),
    "rudder -8": (dict(rudder=-8.0), 0.0, 8, 0),
    "rudder in sideslip": (dict(rudder=6.0), 4.0, 8, 0),
    "elevator in sideslip": (dict(elevator=10.0), 6.0, 8, 0),
    "elevator up in sideslip": (dict(elevator=-10.0), 6.0, 8, 0),
    "rudder on both sides": (dict(rudder=10.0), 0.0, 8, 4),
}


@pytest.mark.usefixtures("open_slit")
@pytest.mark.parametrize("name", OPEN)
def test_the_rating_of_an_open_edge(name):
    """The rating is not better than the band of the true error. A deflection of 1 deg gave 5 % of false lift with the rating HIGH."""
    controls, sideslip, strips, above = OPEN[name]
    result = _solve(_tail(**controls, strips=strips, above=above), sideslip=sideslip)
    order = trust.TRUST_RATING_ORDER
    true = trust.error_band(_error(result.totals, reference(**controls, sideslip=sideslip, strips=strips, above=above)))
    assert order.index(result.totals.trust.rating) <= order.index(true), true
    if true != "HIGH":
        assert result.totals.trust.factors["joint_slit"] > 0.0
        assert any("Open slit" in text for text in result.totals.trust.warnings)


@pytest.mark.usefixtures("open_slit")
def test_no_penalty_without_a_slit_or_without_a_load():
    """The undeflected tail, and an elevator with a fin that has no load."""
    for controls, sideslip in (({}, 5.0), ({"elevator": 10.0}, 0.0)):
        assert _solve(_tail(**controls), sideslip=sideslip).totals.trust.factors.get("joint_slit", 0.0) < 1e-9
    lattice = _solve(_tail(), sideslip=5.0).details["lattice"]
    assert not lattice.geom_cache["flap_field"]["slits"] and np.count_nonzero(lattice.strip_joint >= 0) == 3


@pytest.mark.usefixtures("open_slit")
def test_the_error_counts_less_on_a_large_aircraft():
    """The false loads belong to the tail, so their share of the loads falls with the load of a wing."""
    alone = _solve(_tail(rudder=1.0, strips=12), incidence=4.0).totals.trust.factors["joint_slit"]
    aircraft = _solve(_tail(rudder=1.0, strips=12, wing=8.0), incidence=4.0).totals.trust.factors.get("joint_slit", 0.0)
    assert aircraft < 0.5 * alone


@pytest.mark.usefixtures("open_slit")
def test_a_moving_rudder_has_the_penalty_of_its_largest_deflection():
    condition = vt.FlightCondition(V_inf=30.0, alpha=0.0, beta=4.0 * RAD)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        moved, still = (vt.unsteady.time_response(_tail(), condition, _settings(4), n_steps=3, controls=controls)
                        for controls in ({"rudder": lambda t: 8.0 * RAD * min(1.0, 50.0 * t)}, None))
    assert moved.trust.factors["joint_slit"] > 0.35 and moved.trust.rating in ("LOW", "UNRELIABLE")
    assert any("largest deflection of the history" in note for note in moved.trust_notes)
    assert "joint_slit" not in still.trust.factors


#: Controls, flow angles and strips as in OPEN, options of :func:`_tail`, and the largest error [-].
CLOSED = {
    "rudder 1": (dict(rudder=1.0), {}, {}, 0.002),
    "rudder 10": (dict(rudder=10.0), {}, {}, 0.012),
    "rudder -20": (dict(rudder=-20.0), {}, {}, 0.025),
    "rudder in sideslip": (dict(rudder=10.0), dict(sideslip=5.0), {}, 0.012),
    "elevator in sideslip": (dict(elevator=10.0), dict(sideslip=5.0), {}, 0.006),
    "elevator up in sideslip": (dict(elevator=-15.0), dict(sideslip=8.0), {}, 0.01),
    "both": (dict(rudder=10.0, elevator=10.0), dict(sideslip=3.0, incidence=2.0), {}, 0.01),
    "tailplane in the middle of the fin": (dict(rudder=10.0), dict(sideslip=4.0), dict(above=4), 0.003),
    "elevator in the middle of the fin": (dict(elevator=10.0), dict(sideslip=5.0), dict(above=4), 0.003),
    "two fins": (dict(rudder=10.0), {}, dict(above=4, two_fins=True), 0.003),
    "tailplane in two halves": (dict(rudder=10.0, elevator=10.0), dict(sideslip=3.0, incidence=2.0), dict(split=True), 0.01),
}


@pytest.mark.parametrize("name", CLOSED)
def test_the_loads_of_the_closed_tail(name):
    """The loads follow the reference. With the open edge the lift had an error of 32 % of the side force at 10 deg."""
    controls, flow, options, limit = CLOSED[name]
    result = _solve(_tail(**controls, **options), **flow)
    exact = reference(**controls, **flow, above=options.get("above", 0))
    assert _error(result.totals, exact) < limit
    assert result.totals.CDi_nearfield == pytest.approx(result.totals.CDi, rel=0.01)
    assert "joint_slit" not in result.totals.trust.factors


@pytest.mark.parametrize("pieces", [1, 2])
@pytest.mark.parametrize("controls, sideslip", [(dict(elevator=10.0), 5.0), (dict(rudder=10.0), 0.0), (dict(rudder=10.0, elevator=10.0), 0.0)])
def test_the_loads_of_a_tail_with_two_fins(controls, sideslip, pieces):
    """The elevator meets an inner edge of each fin, or the ends of two fins. CDi was 41 % too low at 10 deg of elevator."""
    totals = _solve(_twin_tail(**controls, pieces=pieces), sideslip=sideslip).totals
    assert _error(totals, twin_reference(**controls, sideslip=sideslip)) < 0.008


@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize("elevator_hinge", [0.7, 0.6])
def test_a_tailplane_in_two_halves_equals_one_piece(elevator_hinge, swept):
    """Three ends meet there. The two halves of the elevator have one hinge axis at the root, and the rudder has its own one.

    This does not depend on the hinge fractions. The sweep and the dihedral give the hinge line of each half its own direction.
    """
    one, two = (_solve(_tail(8.0, -6.0, elevator_hinge=elevator_hinge, split=split, swept=swept), sideslip=5.0, incidence=3.0).totals
                for split in (False, True))
    for key in ("CL", "CY", "CDi", "Cl", "Cm", "Cn"):
        assert getattr(two, key) == pytest.approx(getattr(one, key), rel=1e-10), key


@pytest.mark.parametrize("rudder, elevator", [(20.0, 0.0), (10.0, -10.0)])
def test_strips_that_are_much_narrower_than_the_displacement(rudder, elevator):
    """With cosine spacing the strips at the joint have a width of 4 mm. The edge of the rudder would move by up to 100 mm.

    The control point stays in the middle of its strip. With the full angle it would lie between other strips.
    """
    wide, narrow = (_solve(_tail(rudder, elevator, strips=n, spacing=spacing), sideslip=4.0, rows=6) for n, spacing in ((16, "uniform"), (32, "cosine")))
    lattice = narrow.details["lattice"]
    assert np.min(lattice.width[np.any(lattice.strip_joint >= 0, axis=1)]) < 0.005
    force = math.hypot(wide.totals.CL, wide.totals.CY)
    assert abs(narrow.totals.CL - wide.totals.CL) < 0.03 * force and abs(narrow.totals.CY - wide.totals.CY) < 0.03 * force
    assert narrow.totals.CDi_nearfield == pytest.approx(narrow.totals.CDi, rel=0.02)


def test_the_angles_next_to_a_held_edge():
    """The nodes go back over half of a join length, the flow condition does not, and the control point is in between."""
    control = vt.ControlSurface("rudder", 0.0, 1.0, hinge_x_c=0.7, deflection=0.1)
    field = ControlJoinField([control], "plain", lambda eta: 2.0, lambda eta: 4.0, held=[1.0])
    # Half of 0.2 times the chord of 2 m is 0.05 of the length of 4 m.
    assert [half for _, half, *_ in field.holds] == pytest.approx([0.05]) and not field.joins
    for eta, node in ((0.5, 1.0), (0.95, 1.0), (0.96, 0.8), (0.975, 0.5), (0.995, 0.1)):
        assert field.at(eta)[0][0][1] == pytest.approx(node) and field.at(eta)[1] is control
        assert field.at(eta, flow=True) == ([(control, 1.0)], control)
    assert field.at(1.0) == ([], None)
    # A strip with a section in it has parts. The mean over their area is the integral over the strip.
    sections = [vt.WingSection(0.0, 2.0), vt.WingSection(0.97, 2.0), vt.WingSection(1.0, 1.0)]
    eta = np.linspace(0.94, 1.0, 60001)
    chord = np.interp(eta, [0.97, 1.0], [2.0, 1.0])
    mean = np.trapezoid(chord * np.clip((1.0 - eta) / 0.05, 0.0, 1.0), eta) / np.trapezoid(chord, eta)
    for flow, factor in ((True, 1.0), (False, mean)):
        terms = L._strip_join_terms(field, np.array([0.0, 0.94, 1.0]), sections, flow=flow)[1]
        assert sum(weight for _, weight in terms) == pytest.approx(factor, rel=1e-6), flow
    lattice = _solve(_tail(10.0)).details["lattice"]
    data = lattice.geom_cache["flap_field"]
    last = lattice.surfaces[0].strips.stop - 1
    assert data["angle"][last, 0] == pytest.approx(10.0 * RAD) and data["angle"][last, 1] == 0.0
    # The strip has a width of 0.1875 m, and the angle falls to zero over 0.1 m.
    assert data["strip_angle"][last] == pytest.approx(10.0 * RAD)
    assert data["point"]["angle"][last] == pytest.approx(10.0 * RAD * (1.0 - 0.05 / 0.1875))


@pytest.mark.parametrize("rows", [6, 10])
@pytest.mark.parametrize("hinge, elevator_hinge", [(0.7, 0.75), (0.8, 0.65)])
@pytest.mark.parametrize("upper", [None, 0.75])
def test_two_hinge_fractions_on_cambered_surfaces(upper, hinge, elevator_hinge, rows):
    """The hinge rows of one control must not change the legs of another one.

    At rest the loads do not depend on the hinges, and the controls add the same loads on a cambered and on a flat tail.
    With *upper* the fin has a second rudder above the tailplane with this hinge fraction.
    """
    def solve(shape, share, **hinges):
        aircraft = _tail(8.0 * share, -6.0 * share, shape=shape, above=4 if upper else 0, **hinges)
        if upper:
            fin = aircraft.surfaces[0]
            fin.controls = [vt.ControlSurface("lower rudder", 0.0, 8.0 / 12.0, hinges["hinge"], 8.0 * share * RAD),
                            vt.ControlSurface("upper rudder", 8.0 / 12.0, 1.0, upper, 5.0 * share * RAD)]
        result = _solve(aircraft, sideslip=4.0, incidence=3.0, rows=rows)
        assert not any("coincide" in text for text in result.totals.trust.warnings)
        return np.array([result.totals.CL, result.totals.CY, *_loads_of_the_circulation(result)])

    own = dict(hinge=hinge, elevator_hinge=elevator_hinge)
    cambered, flat = (solve(shape, 1.0, **own) - solve(shape, 0.0, **own) for shape in ("2412", None))
    np.testing.assert_allclose(cambered, flat, atol=0.03 * np.max(np.abs(flat)))
    rest, equal = solve("2412", 0.0, **own), solve("2412", 0.0, hinge=0.75, elevator_hinge=0.75)
    np.testing.assert_allclose(rest, equal, atol=0.01 * np.max(np.abs(equal)))
    np.testing.assert_allclose(rest[:2], rest[2:], atol=0.02 * np.max(np.abs(rest)))


@pytest.mark.parametrize("part", ["below", "above"])
def test_a_control_that_ends_at_the_tailplane(part):
    """The rudder has its full angle up to a tailplane in the middle of the fin. The strips on the other side have no hinge."""
    aircraft, edge = _tail(10.0, above=4), 8.0 / 12.0
    control = aircraft.surfaces[0].controls[0]
    control.eta_start, control.eta_end = (0.0, edge) if part == "below" else (edge, 1.0)
    lattice = _solve(aircraft).details["lattice"]
    data, turned = lattice.geom_cache["flap_field"], (np.arange(12) < 8) == (part == "below")
    np.testing.assert_allclose(data["strip_angle"][:12], np.where(turned, 10.0 * RAD, 0.0), atol=1e-15)
    np.testing.assert_array_equal(np.isfinite(data["hinge"][:12]), turned)
    assert data["angle"][7, 1] == data["angle"][8, 0] == 0.0 and not data["slits"]
    # Two surfaces with a rudder on one of them are the same tail.
    parts = _tail(10.0, above=4, two_fins=True)
    parts.surfaces[-1 if part == "below" else 0].controls = []
    a, b = _solve(aircraft, sideslip=3.0).totals, _solve(parts, sideslip=3.0).totals
    for key in ("CL", "CY", "CDi", "Cn"):
        assert getattr(a, key) == pytest.approx(getattr(b, key), rel=1e-9), key


def _wing_with_fins(flap, fins=None, *, parts=2, width=0.2, below=False):
    """Return the wing of the reference as one surface or in parts that meet at 2 m. *fins* is the place [m] of a fin on each half.

    With *below*, a second fin hangs under each half.
    """
    ends, count = [vt.WingSection(0.0, 1.0, x_le=0.0), vt.WingSection(1.0, 1.0, x_le=0.0)], round(2.0 / width)

    def surface(name, span, strips, **options):
        return vt.LiftingSurface(name, semi_span=span, sections=ends, n_panels=strips, spacing="uniform", **options)

    control = vt.ControlSurface("flap", 0.0, 0.5 * parts, hinge_x_c=0.75, deflection=flap * RAD)
    surfaces = [surface("wing", 4.0 / parts, 2 * count // parts, controls=[control])]
    if parts == 2:
        outer = surface("outer", 2.0, count, position=np.array([0.0, 2.0, 0.0]), is_symmetric=False)
        surfaces += [outer, outer.mirrored()]
    if fins is not None:
        for name, up in (("fin", 1.0), ("lower fin", -1.0))[: 2 if below else 1]:
            fin = surface(name, 0.4, 4, dihedral=up * 0.5 * math.pi, position=np.array([0.0, fins, 0.0]), is_symmetric=False)
            surfaces += [fin, fin.mirrored()]
    return vt.Aircraft(surfaces=surfaces, S_ref=8.0, b_ref=8.0, c_ref=1.0)


@pytest.mark.parametrize("parts", [1, 2])
@pytest.mark.parametrize("flap, fins, lift, drag", [(8.0, None, 1e-3, 5e-3), (8.0, 3.0, 1e-3, 5e-3), (8.0, 2.0, 5e-3, 0.02), (-8.0, 2.0, 1e-3, 5e-3)])
def test_a_flap_that_ends_at_a_fin(flap, fins, lift, drag, parts):
    """The loads follow the reference with a fin at the end of the flap, with the fin moved away and without a fin.

    In a wing in two parts the edge at the fin was open by 35 mm. CL was 2 % too low, and CDi 10 % too high with the flap down.
    """
    totals, exact = _solve(_wing_with_fins(flap, fins, parts=parts), incidence=4.0, rows=8).totals, wing_reference(flap, fins)
    assert totals.CL == pytest.approx(exact["CL"], rel=lift) and totals.CDi == pytest.approx(exact["CDi"], rel=drag)
    assert "joint_slit" not in totals.trust.factors


@pytest.mark.parametrize("parts", [1, 2])
def test_a_flap_that_ends_at_fins_above_and_below(parts):
    """The flap holds its edge at a joint with fins above and below it, and the lift follows the closed reference.

    Before the control held this edge, the lift was 5 % too low with these strips.
    """
    totals = _solve(_wing_with_fins(8.0, 2.0, parts=parts, below=True), incidence=4.0, rows=8).totals
    assert totals.CL == pytest.approx(wing_reference(8.0, 2.0, below=True)["CL"], rel=1e-3)
    assert "joint_slit" not in totals.trust.factors


@pytest.mark.parametrize("parts", [1, 2])
@pytest.mark.parametrize("width, offset, angles", [(0.1, 0.0, (8.0, 0.0, 0.0)), (0.1, 0.07, (8.0, 4.0, 0.0)), (0.1, 0.13, (8.0, 4.0, 0.0)),
                                                   (0.05, 0.07, (8.0, 4.0, 0.0)), (0.05, 0.13, (6.0, 4.0, 2.0))])
def test_a_fin_beside_the_end_of_a_flap(width, offset, angles, parts):
    """The lattice joins the root of the fin with the nearest strip edge of the wing, and only this edge must stay in its place.

    The strip edge goes to the fin, except for a small part of the distance, because the edges of a joint are on one line. The fin stands *offset* [m] outboard of the end of the flap at 2 m. *angles* [deg] are those of this edge and of the edges
    one strip *width* [m] before and behind it. The join of the flap has a length of 0.1 m on each side. With strips of 0.05 m
    and an offset of 0.07 m it ends at the edge of the fin, after 0.05 m.
    """
    result = _solve(_wing_with_fins(8.0, 2.0 + offset, parts=parts, width=width), incidence=4.0, rows=8)
    lattice = result.details["lattice"]
    field, edges = lattice.geom_cache["flap_field"], np.stack([lattice.le_left, lattice.le_right], axis=1)
    for y, angle in zip((2.0 - width, 2.0, 2.0 + width), angles):
        gap = abs(y - 2.0 - offset)
        place, limit = (2.0 + offset, 0.2 * gap + 1e-6) if gap < 0.5 * width else (y, 1e-6)
        at = np.argwhere((np.abs(np.abs(edges[:, :, 1]) - place) < limit) & (np.abs(edges[:, :, 2]) < 1e-6))
        assert len(at) >= 4, y
        np.testing.assert_allclose(field["angle"][at[:, 0], at[:, 1]], angle * RAD, atol=1e-12, err_msg=str(y))
    assert not field["slits"] and "joint_slit" not in result.totals.trust.factors


@pytest.mark.parametrize("height, held", [(0.02, True), (0.09, True), (0.15, False)])
def test_a_third_edge_at_two_ends_that_meet(height, held):
    """The two halves of a tailplane meet, and the fin goes through them. The joint has three surfaces when the lattice joins the fin with them.

    *height* [m] is the distance of the tailplane to the nearest strip edge of the fin. The tolerance of the lattice is 0.1 chord,
    and the strips have a width of 0.375 m. So a third edge can be within half a strip width without a joint.
    """
    aircraft = _tail(6.0, -6.0, strips=4, above=2, split=True)
    for item in aircraft.surfaces[1:]:
        item.position = item.position + np.array([0.0, 0.0, height])
    lattice = _solve(aircraft).details["lattice"]
    field, roots = lattice.geom_cache["flap_field"], [lattice.surfaces[1].strips.start, lattice.surfaces[2].strips.stop - 1]
    angle = [field["angle"][s, side] / RAD for s, side in zip(roots, (0, 1))]
    assert angle == pytest.approx([0.0, 0.0] if held else [-6.0, -6.0]) and not field["slits"]


def test_two_rudders_keep_their_own_hinges_at_the_tailplane():
    """One fin with two rudders equals two fins. A held edge needs no mean hinge, so no extra row goes through the fin."""
    one, two = _tail(1.0, above=4), _tail(1.0, above=4, two_fins=True)
    edge, (low, high) = 8.0 / 12.0, (("lower rudder", 0.7, 8.0), ("upper rudder", 0.6, 5.0))

    def rudder(control, start, end):
        name, hinge, angle = control
        return [vt.ControlSurface(name, start, end, hinge_x_c=hinge, deflection=angle * RAD)]

    one.surfaces[0].controls = rudder(low, 0.0, edge) + rudder(high, edge, 1.0)
    two.surfaces[0].controls, two.surfaces[-1].controls = rudder(low, 0.0, 1.0), rudder(high, 0.0, 1.0)
    a, b = (_solve(aircraft, sideslip=4.0, incidence=3.0).totals for aircraft in (one, two))
    assert not any("transition strip" in text for text in a.trust.warnings)
    for key in ("CL", "CY", "CDi", "Cn"):
        assert getattr(a, key) == pytest.approx(getattr(b, key), rel=1e-9), key


@pytest.fixture
def without_holds(monkeypatch):
    """Return a solver that leaves the edges of the controls open."""
    def solve(aircraft, **options):
        with monkeypatch.context() as patch:
            patch.setattr(L, "_joins_across_joints", lambda surfaces, *args: ([(None, None)] * len(surfaces), {}, [[] for _ in surfaces]))
            lattice_cache.clear()
            result = _solve(aircraft, **options)
        lattice_cache.clear()
        return result
    return solve


@pytest.mark.parametrize("shape", [None, "2412"])
def test_an_undeflected_control_keeps_every_bit(shape, without_holds):
    for options in ({}, dict(above=4), dict(split=True)):
        aircraft = _tail(shape=shape, **options)
        held, free = _solve(aircraft, sideslip=5.0, incidence=2.0, rows=6), without_holds(aircraft, sideslip=5.0, incidence=2.0, rows=6)
        np.testing.assert_array_equal(held.details["loads"].strip_force, free.details["loads"].strip_force)


def test_the_power_of_a_small_deflection_does_not_change(without_holds):
    """To first order the full flow condition gives the loads of the full rudder. A join that lowers it too would lose 4 % here."""
    step = 1e-4
    held, free = (solve(_tail(step, step)).totals for solve in (_solve, without_holds))
    for key in ("CL", "CY", "Cl", "Cm", "Cn"):
        assert getattr(held, key) == pytest.approx(getattr(free, key), rel=1e-5), key


@pytest.fixture
def float64_gradients():
    pytest.importorskip("torch")
    before = gpu._precision
    gpu.set_precision("float64")
    yield
    gpu.set_precision(before)


def _gradients(aircraft, wrt, outputs=("CL", "CY", "CDi")):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = vt.gradients(aircraft, vt.FlightCondition(V_inf=1.0, alpha=2.0 * RAD, beta=4.0 * RAD), _settings(4), outputs=outputs, wrt=wrt)
    assert got.forward_mismatch < 1e-11
    return got.jacobian


@pytest.mark.parametrize("options", [{}, dict(above=3), dict(shape="2412"), dict(split=True)])
def test_the_control_gradients(options, float64_gradients):
    step = 2e-3
    jacobian = _gradients(_tail(6.0, -8.0, strips=6, **options), ("controls",))
    for name, shift in (("rudder", (step, 0.0)), ("elevator", (0.0, step))):
        up, down = (_solve(_tail(6.0 + s * shift[0], -8.0 + s * shift[1], strips=6, **options), sideslip=4.0, incidence=2.0, rows=4).totals for s in (1.0, -1.0))
        for key in ("CL", "CY", "CDi"):
            slope = (getattr(up, key) - getattr(down, key)) / (2.0 * step * RAD)
            assert float(np.ravel(jacobian[key]["controls"][name])[0]) == pytest.approx(slope, rel=1e-6, abs=1e-8), (name, key)


def test_the_node_gradients(float64_gradients):
    """The strips at the joint have one width, and this width is also the length of a panel. The adjoint splits such ties as a central difference."""
    aircraft, step = _tail(6.0, -8.0, strips=6), 1e-5
    jacobian = _gradients(aircraft, ("nodes",))
    # The last edge of the fin and the root edge of the tailplane are at the joint.
    for surface, edge, direction in (("fin", -1, (0.0, 0.6, 0.8)), ("fin", -2, (0.0, 1.0, 0.0)), ("tailplane", 0, (0.0, 0.0, 1.0)), ("tailplane", 1, (0.6, 0.0, 0.8))):
        totals = []
        for h in (step, -step):
            moved = aircraft.clone()
            item = next(item for item in moved.surfaces if item.name == surface)
            field = np.zeros_like(jacobian["CL"]["nodes"][surface]["le"])
            field[edge] = h * np.asarray(direction)
            item.node_displacements = vt.NodeDisplacements(le=field, te=field.copy())
            totals.append(_solve(moved, sideslip=4.0, incidence=2.0, rows=4).totals)
        for key in ("CL", "CY", "CDi"):
            adjoint = sum(float(np.dot(jacobian[key]["nodes"][surface][end][edge], direction)) for end in ("le", "te"))
            assert adjoint == pytest.approx((getattr(totals[0], key) - getattr(totals[1], key)) / (2.0 * step), rel=1e-5, abs=2e-8), (surface, edge, key)


def test_a_commanded_deflection_equals_a_built_one_in_the_march():
    condition, histories = vt.FlightCondition(V_inf=30.0, alpha=0.0, beta=4.0 * RAD), []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for built, controls in ((0.0, {"rudder": lambda t: 8.0 * RAD, "elevator": lambda t: 8.0 * RAD}), (8.0, None)):
            march = vt.unsteady.time_response(_tail(built, built, strips=6), condition, _settings(4), n_steps=5, controls=controls)
            assert "joint_slit" not in march.trust.factors
            histories.append(np.array([march.CL, march.CD, march.CY, march.Cn]))
    np.testing.assert_allclose(histories[0], histories[1], atol=1e-12 * np.max(np.abs(histories[1])))


def test_the_harmonic_solver_follows_the_steady_solver():
    """At zero frequency the wake has a finite length, so the values agree to 1 % of the side force only."""
    condition, step = vt.FlightCondition(V_inf=30.0, alpha=0.0, beta=4.0 * RAD), 1e-2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        derivatives = vt.dynamic_derivatives(_tail(6.0, -8.0, strips=6), condition, _settings(4), k=(0.0,), controls=("rudder", "elevator")).derivatives
    for name, shift in (("rudder", (step, 0.0)), ("elevator", (0.0, step))):
        up, down = (_solve(_tail(6.0 + s * shift[0], -8.0 + s * shift[1], strips=6), sideslip=4.0, rows=4, V_inf=30.0).totals for s in (1.0, -1.0))
        slopes = {key: (getattr(up, key) - getattr(down, key)) / (2.0 * step * RAD) for key in ("CL", "CY")}
        scale = math.hypot(*slopes.values())
        for key, slope in slopes.items():
            assert float(np.ravel(derivatives[f"{key}_delta_{name}"])[0]) == pytest.approx(slope, abs=0.01 * scale), (name, key)


def test_the_viscous_coupling():
    """A polar with the slope 2 pi gives the loads of the lattice, so the section angle keeps the full deflection."""
    from ventorum.viscous.alpha_correction import solve_viscous

    angle = np.radians(np.linspace(-14.0, 18.0, 33))
    polar = vt.TabulatedAirfoil(alpha=angle, Cl_data=2.0 * np.pi * angle, Cd_data=0.008 + 0.0 * angle)
    aircraft, condition = _tail(5.0, -5.0, strips=6), vt.FlightCondition(V_inf=30.0, alpha=0.0, beta=3.0 * RAD)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coupled = solve_viscous(aircraft, condition, _settings(4), polar, model="vlm").totals
    lattice = _solve(aircraft, sideslip=3.0, rows=4, V_inf=30.0).totals
    for key in ("CL", "CY", "CDi"):
        assert getattr(coupled, key) == pytest.approx(getattr(lattice, key), rel=1e-6), key


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
def test_the_gpu_gives_the_loads_of_the_cpu(backend):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    before = gpu.get_device(), gpu._precision, gpu._kernels
    condition, moves = vt.FlightCondition(V_inf=30.0, alpha=0.0, beta=4.0 * RAD), {"rudder": lambda t: 8.0 * RAD * math.sin(20.0 * t)}

    def loads(aircraft):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            march = vt.unsteady.time_response(_tail(0.0, 5.0, strips=6), condition, _settings(4), n_steps=5, controls=moves)
        return _solve(aircraft, sideslip=4.0).details["loads"].strip_force, np.array([march.CL, march.CY])

    try:
        gpu.set_kernel_backend(backend)
        gpu.set_device("cpu")
        aircraft = _tail(9.0, -7.0, above=4)
        force, history = loads(aircraft)
        gpu.set_device("gpu")
        for precision, tolerance in (("float64", 1e-10), ("float32", 2e-3)):
            gpu.set_precision(precision)
            got, moved = loads(aircraft)
            np.testing.assert_allclose(got, force, atol=tolerance * np.max(np.abs(force)))
            np.testing.assert_allclose(moved, history, atol=tolerance * np.max(np.abs(history)))
    finally:
        gpu.set_device(before[0])
        gpu.set_precision(before[1])
        gpu.set_kernel_backend(before[2])
