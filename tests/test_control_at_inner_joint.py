# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""A control at a joint with an inner edge of another surface, for example the rudder of a T-tail.

The trailing edge of a deflected rudder leaves the root edge of the tailplane.
The tip vortex of the fin then lies on the tailplane next to its control
points, or on them. The tailplane got a false lift, and the induced drag could
be negative. The same happens to an elevator in sideslip.

The reference is an independent vortex-ring lattice on the same strips. Its
mesh lines follow the deflected edges in the plane of the other surface (see
``ring_reference.py``).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from ring_reference import tail as reference
import ventorum as vt
from ventorum import gpu
from ventorum.core import trust

RAD = math.pi / 180.0


@pytest.fixture(autouse=True)
def _cpu():
    before = gpu.get_device()
    gpu.set_device("cpu")
    yield
    gpu.set_device(before)


def _tail(rudder=0.0, elevator=0.0, *, strips=8, above=0, hinge=0.7, wing=None, split=False, two_fins=False):
    """Return the fin and the tailplane of the reference: chord 1 m, fin span 1.5 m below the tailplane, strips of equal width.

    *above* strips of the fin are above the tailplane, in the same surface or, with *two_fins*, in a second one.
    *split* makes the tailplane of two halves. *wing* is the semi-span [m] of a wing ahead of the tail.
    """
    def fin(name, start, count):
        span, joint = count * 1.5 / strips, 1.5 / (count * 1.5 / strips)
        stations = [0.0, joint, 1.0] if start == 0.0 and joint < 1.0 - 1e-9 else [0.0, 1.0]
        return vt.LiftingSurface(name, semi_span=span, is_symmetric=False, dihedral=0.5 * math.pi, position=np.array([0.0, 0.0, start]),
                                 sections=[vt.WingSection(at, 1.0) for at in stations], n_panels=count, spacing="uniform",
                                 controls=[vt.ControlSurface("rudder", 0.0, 1.0, hinge_x_c=hinge, deflection=rudder * RAD)])

    ends = [vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)]
    plane = vt.LiftingSurface("tailplane", semi_span=1.5, position=np.array([0.0, 0.0, 1.5]), sections=ends, n_panels=strips, spacing="uniform",
                              is_symmetric=not split, controls=[vt.ControlSurface("elevator", 0.0, 1.0, hinge_x_c=hinge, deflection=elevator * RAD)])
    surfaces = [fin("fin", 0.0, strips if two_fins else strips + above), plane]
    if split:
        surfaces.append(plane.mirrored())
    if two_fins:
        surfaces.append(fin("upper fin", 1.5, above))
    if wing:
        surfaces.insert(0, vt.LiftingSurface("wing", semi_span=wing, position=np.array([-6.0, 0.0, 0.0]), sections=ends))
    return vt.Aircraft(surfaces=surfaces, S_ref=3.0, b_ref=3.0, c_ref=1.0)


def _settings(rows=10):
    return vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=rows)


def _solve(aircraft, *, sideslip=0.0, incidence=0.0, rows=10, settings=None, **condition):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.analyze(aircraft, vt.FlightCondition(**{"V_inf": 1.0, "alpha": incidence * RAD, "beta": sideslip * RAD, **condition}),
                          settings or _settings(rows))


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


def test_no_penalty_without_a_slit_or_without_a_load():
    """The undeflected tail, and an elevator with a fin that has no load."""
    for controls, sideslip in (({}, 5.0), ({"elevator": 10.0}, 0.0)):
        assert _solve(_tail(**controls), sideslip=sideslip).totals.trust.factors.get("joint_slit", 0.0) < 1e-9
    lattice = _solve(_tail(), sideslip=5.0).details["lattice"]
    assert not lattice.geom_cache["flap_field"]["slits"] and np.count_nonzero(lattice.strip_joint >= 0) == 3


def test_the_error_counts_less_on_a_large_aircraft():
    """The false loads belong to the tail, so their share of the loads falls with the load of a wing."""
    alone = _solve(_tail(rudder=1.0, strips=12), incidence=4.0).totals.trust.factors["joint_slit"]
    aircraft = _solve(_tail(rudder=1.0, strips=12, wing=8.0), incidence=4.0).totals.trust.factors.get("joint_slit", 0.0)
    assert aircraft < 0.5 * alone


def test_a_moving_rudder_has_the_penalty_of_its_largest_deflection():
    condition = vt.FlightCondition(V_inf=30.0, beta=4.0 * RAD)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        moved, still = (vt.unsteady.time_response(_tail(), condition, _settings(4), n_steps=3, controls=controls)
                        for controls in ({"rudder": lambda t: 8.0 * RAD * min(1.0, 50.0 * t)}, None))
    assert moved.trust.factors["joint_slit"] > 0.35 and moved.trust.rating in ("LOW", "UNRELIABLE")
    assert any("largest deflection of the history" in note for note in moved.trust_notes)
    assert "joint_slit" not in still.trust.factors
