# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The chordwise legs of neighbour strips whose chord rows differ (cambered vortex lattice).

At the other end of a control, two neighbour strips can have chord rows that
differ at two nodes. One set of leg nodes then cannot hold both rows. The legs
stayed apart, and their forces on each other did not cancel: the near-field
lift was up to 1.6 times the right one, rated HIGH. The rule of the legs at a
joint (``ventorum.aero.joint_legs``) now acts at these edges. A strip without
camber beside a cambered strip takes the leg chain too.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero import joint_legs
from ventorum.aero.system import freestream_direction, lift_direction

RAD = math.pi / 180.0
W = vt.WingSection


@pytest.fixture(autouse=True)
def _cpu():
    before = gpu.get_device()
    gpu.set_device("cpu")
    yield
    gpu.set_device(before)


def _control(name, start, end, hinge, deflection=0.0):
    return vt.ControlSurface(name, start, end, hinge, deflection=deflection * RAD)


def _wing(h1, h2, d1=0.0, d2=0.0, *, gap=0.0, parts=False):
    """Return a NACA 2412 wing, span 8 m, chord 1 m, strips of 0.1 m: a flap and an aileron that meet at 2 m.

    The flap runs from 0.2 to 2 m, the aileron from 2 m plus *gap* [m] to
    3.6 m on each half. *parts* makes two surfaces that join at 2 m.
    Deflections are in deg.
    """
    sections = [W(0.0, 1.0, shape="2412"), W(1.0, 1.0, shape="2412")]
    if not parts:
        controls = [_control("flap", 0.05, 0.5, h1, d1), _control("aileron", 0.5 + gap / 4.0, 0.9, h2, d2)]
        surfaces = [vt.LiftingSurface("wing", semi_span=4.0, sections=sections, controls=controls, n_panels=40, spacing="uniform")]
    else:
        inner = vt.LiftingSurface("inner", semi_span=2.0, sections=sections, controls=[_control("flap", 0.1, 1.0, h1, d1)],
                                  n_panels=20, spacing="uniform")
        outer = vt.LiftingSurface("outer", semi_span=2.0, position=np.array([0.0, 2.0, 0.0]), sections=list(sections),
                                  controls=[_control("aileron", gap / 2.0, 0.8, h2, d2)], is_symmetric=False, n_panels=20,
                                  spacing="uniform")
        surfaces = [inner, outer, outer.mirrored()]
    return vt.Aircraft(surfaces=surfaces, S_ref=8.0, b_ref=8.0, c_ref=1.0)


CONDITION = vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD)


def _solve(aircraft, n_chord):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.analyze(aircraft, CONDITION, vt.SolverSettings(solver_type="vlm", n_chord=n_chord))


def _lift_over_circulation(result):
    """Return the near-field lift over the Kutta-Joukowski lift of the strip circulations [-]."""
    lattice, condition = result.details["lattice"], result.condition
    wind, lift = freestream_direction(condition.alpha, condition.beta), lift_direction(condition.alpha)
    gamma = np.asarray(result.details["gamma"]).reshape(lattice.n_strips, -1).sum(axis=1)
    bound = condition.rho * condition.V_inf * np.cross(wind, lattice.te_right - lattice.te_left) * gamma[:, None]
    return float(np.sum(result.details["loads"].strip_force @ lift) / np.sum(bound @ lift))


@pytest.mark.parametrize("hinges, deflections, n_chord", [
    ((0.65, 0.75), (0.0, 0.0), 6), ((0.65, 0.75), (0.0, 0.0), 10), ((0.75, 0.60), (0.0, 0.0), 6), ((0.65, 0.80), (5.0, -4.0), 7)])
def test_two_hinge_lines_give_the_right_lift(hinges, deflections, n_chord):
    """The right lift is that of 16 rows, where one set of nodes holds both rows."""
    result, fine = (_solve(_wing(*hinges, *deflections), n) for n in (n_chord, 16))
    assert result.details["lattice"].geom_cache["leg_split"].shape[0] == 4
    assert "leg_split" not in fine.details["lattice"].geom_cache
    assert result.totals.CL == pytest.approx(fine.totals.CL, rel=3e-3)
    assert _lift_over_circulation(result) == pytest.approx(1.0, abs=3e-3)
    assert "near_field" not in result.totals.trust.factors
    assert any("do not coincide" in note for note in result.totals.trust.warnings)


@pytest.mark.parametrize("gap, n_chord", [(0.08, 6), (0.2, 10)])
def test_a_gap_with_two_hinge_lines_in_parts_and_as_one_surface(gap, n_chord):
    """One or two clean strips between the controls: the wing in two parts and as one surface give the right lift."""
    parts, one = (_solve(_wing(0.65, 0.75, gap=gap, parts=split), n_chord) for split in (True, False))
    fine = _solve(_wing(0.65, 0.75, gap=gap), 16)
    for result in (parts, one):
        assert result.totals.CL == pytest.approx(fine.totals.CL, rel=2e-3)
        assert _lift_over_circulation(result) == pytest.approx(1.0, abs=3e-3)
    assert parts.totals.CL == pytest.approx(one.totals.CL, rel=2e-3)


def _step(shapes, strips=40):
    """Return a wing of span 8 m whose section changes from shapes[0] to shapes[1] at half of the semi-span."""
    sections = [W(0.0, 1.0, shape=shapes[0]), W(0.5, 1.0, shape=shapes[0]), W(0.5 + 1e-7, 1.0, shape=shapes[1]),
                W(1.0, 1.0, shape=shapes[1])]
    return vt.Aircraft(surfaces=[vt.LiftingSurface("wing", semi_span=4.0, sections=sections, n_panels=2 * strips, spacing="uniform")],
                       S_ref=8.0, b_ref=8.0, c_ref=1.0)


@pytest.mark.parametrize("shapes", [("4412", "0012"), ("0012", "4412")])
def test_a_flat_strip_beside_a_cambered_strip_takes_the_leg_chain(shapes):
    """The two strips then divide their common leg line in the same way. Before, the lift was up to 0.7 % off."""
    result = _solve(_step(shapes), 6)
    lattice = result.details["lattice"]
    assert np.all(np.any(lattice.leg_next.reshape(lattice.n_strips, -1), axis=1))
    assert _lift_over_circulation(result) == pytest.approx(1.0, abs=2e-3)


def test_a_separate_flat_tail_keeps_its_legs():
    """Only surfaces that share edges divide their legs in one way. A flat joined winglet takes the chain."""
    wing = vt.LiftingSurface("wing", semi_span=4.0, sections=[W(0.0, 1.0, shape="2412"), W(1.0, 1.0, shape="2412")], n_panels=10)
    winglet = vt.LiftingSurface("winglet", semi_span=0.5, position=np.array([0.0, 4.0, 0.0]), dihedral=80.0 * RAD, is_symmetric=False,
                                sections=[W(0.0, 1.0), W(1.0, 0.6)], n_panels=4)
    tail = vt.LiftingSurface("tail", semi_span=1.5, position=np.array([4.0, 0.0, 0.4]), n_panels=6,
                             sections=[W(0.0, 0.6, shape="0012"), W(1.0, 0.6, shape="0012")])
    lattice = _solve(vt.Aircraft(surfaces=[wing, winglet, winglet.mirrored(), tail]), 6).details["lattice"]
    chain = np.any(lattice.leg_next.reshape(lattice.n_strips, -1), axis=1)
    for surface, expected in zip(lattice.surfaces, (True, True, True, False)):
        assert np.all(chain[surface.strips] == expected), surface.name


def test_the_rating_sees_the_fault_without_the_rule(monkeypatch):
    """Without the rule at the split edges, the false force is on the legs of the mixed edges, and the trust score rates it."""
    monkeypatch.setattr(joint_legs, "has_leg_rule", lambda lattice: lattice.strip_joint.max(initial=-1) >= 0)
    monkeypatch.setattr(joint_legs, "leg_rule_pairs", joint_legs.joint_edge_pairs)
    result = _solve(_wing(0.65, 0.75), 6)
    assert result.totals.CL > 1.3 * 0.497
    assert result.totals.trust.rating == "UNRELIABLE" and result.totals.trust.factors["near_field"] > 0.7
    assert any(note.startswith("The legs at strip edges") for note in result.totals.trust.warnings)


def test_the_gradients_of_split_edges():
    """The reference lattice of the gradients uses the same rule at the split edges."""
    def wing(flap):
        controls = [_control("flap", 0.05, 0.5, 0.65, flap), _control("aileron", 0.5, 0.95, 0.75, -3.0)]
        surface = vt.LiftingSurface("wing", semi_span=4.0, sections=[W(0.0, 1.0, shape="2412"), W(1.0, 1.0, shape="2412")], controls=controls)
        return vt.Aircraft(surfaces=[surface])

    settings = vt.SolverSettings(solver_type="vlm", n_chord=10, n_panels=20)
    before = gpu._precision
    gpu.set_precision("float64")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = vt.analyze(wing(5.0), CONDITION, settings)
            gradient = vt.gradients(wing(5.0), CONDITION, settings, outputs=("CL", "CDi"), wrt=("controls",))
            step = 1e-4
            values = [vt.analyze(wing(5.0 + sign * step / RAD), CONDITION, settings).totals for sign in (1.0, -1.0)]
    finally:
        gpu._precision = before
    assert "leg_split" in base.details["lattice"].geom_cache
    assert _lift_over_circulation(base) == pytest.approx(1.0, abs=3e-3)
    assert gradient.forward_mismatch < 1e-10
    for key in ("CL", "CDi"):
        slope = (getattr(values[0], key) - getattr(values[1], key)) / (2.0 * step)
        assert float(np.ravel(gradient.jacobian[key]["controls"]["flap"])[0]) == pytest.approx(slope, rel=1e-6), key


@pytest.mark.slow
def test_the_march_the_harmonic_solver_and_the_coupling_use_the_rule():
    """The march follows the wing with one hinge on the same rows. The others give the values of 16 rows."""
    from ventorum.viscous.alpha_correction import solve_viscous

    angle = np.radians(np.linspace(-14.0, 18.0, 33))
    polar = vt.TabulatedAirfoil(alpha=angle, Cl_data=2.0 * np.pi * angle, Cd_data=0.008 + 0.0 * angle)
    values = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        settings = vt.SolverSettings(solver_type="vlm", n_chord=6)
        marches = [vt.unsteady.time_response(_wing(*hinges), CONDITION, settings, n_steps=40).CL[-1] for hinges in ((0.65, 0.75), (0.75, 0.75))]
        for n_chord in (6, 16):
            settings = vt.SolverSettings(solver_type="vlm", n_chord=n_chord)
            slope = vt.dynamic_derivatives(_wing(0.65, 0.75), CONDITION, settings, k=(0.2,)).derivatives["CL_alpha"]
            coupled = solve_viscous(_wing(0.65, 0.75), CONDITION, settings, polar, model="vlm").totals
            values.append((float(np.ravel(slope)[0]), coupled.CL))
    assert marches[0] == pytest.approx(marches[1], rel=1e-2)
    np.testing.assert_allclose(values[0], values[1], rtol=1e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
def test_the_gpu_uses_the_rule_of_the_cpu(backend):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    before = gpu.get_device(), gpu._precision, gpu._kernels
    cpu = _solve(_wing(0.65, 0.75, 5.0, -3.0), 6)
    try:
        gpu.set_kernel_backend(backend)
        gpu.set_device("gpu")
        gpu.set_precision("float64")
        other = _solve(_wing(0.65, 0.75, 5.0, -3.0), 6)
    finally:
        gpu.set_device(before[0])
        gpu._precision, gpu._kernels = before[1], before[2]
    assert other.details["device"] == "gpu"
    np.testing.assert_allclose(other.details["loads"].strip_force, cpu.details["loads"].strip_force, rtol=0, atol=1e-9)
    assert _lift_over_circulation(other) == pytest.approx(1.0, abs=3e-3)
