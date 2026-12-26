# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The forces on the chordwise legs at a joint of two surfaces that is slightly off.

The legs of the strips at a joint are one vortex, so the forces between them
are internal and cancel. When the two edges are a fraction of a millimetre
apart (joint coordinates with three decimals), each leg is in the strong
velocity of the other one. The sum of the two forces was then not zero: with
different cores, with another chordwise distribution of the circulation, or
with other leg nodes on the two sides. Each of the two strips had a false
force of up to 200 times its lift.

The checks:

* the near-field lift follows the lift of the circulation for normal offsets
  of 0.03 mm to 1 mm, 1 to 16 chordwise panels, tapered wings, equal and
  uneven strips, dihedral and different sections,
* the other coefficients and the loads of the strips at the joint do too, in
  sideslip, near the ground, with body rates and with the Mach correction,
* a joint without an offset, a fold and a single surface keep every bit,
* the loads are continuous at a zero offset and at the 1 % limit of equal
  strips,
* the sweeps, the viscous coupling, the march in time, the harmonic solver,
  the GPU and the gradients use the rule,
* also with a chord step, a moved flap and a wing in roll,
* a lattice without a joint stores nothing for the rule.

The lattice puts the edges of a joint on one line before it makes the strips
(tests/test_joint_lines.py). The rule stays necessary where two legs part for
another reason. So these tests leave the edges where the wing has them.
"""

from __future__ import annotations

import copy
import functools
import math
import warnings
from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero import joint_legs, loads, vortex
from ventorum.aero.system import build_sources, make_unknown_map
from ventorum.geometry import lattice as lattice_module
from ventorum.geometry.lattice import build_lattice
from ventorum.solvers.factory import make_solver

COEFFICIENTS = ("CL", "CDi_nearfield", "Cm", "CY", "Cl", "Cn")


@pytest.fixture(autouse=True)
def _edges_apart(monkeypatch):
    """Do not put the edges of a joint on one line."""
    monkeypatch.setattr(lattice_module, "joint_lines", lambda surfaces: [])


#: Wings in parts: strips of the two parts, and the other arguments of :func:`_wing`.
WINGS = {
    "taper": dict(taper=0.5),
    "uneven": dict(strips=(8, 16)),
    "nearly equal": dict(span=2.016),
    "sections": dict(sections=("4412", "0012")),
    "taper and sections": dict(taper=0.6, sections=("4412", "2412"), dihedral=3.0),
}


def _wing(offset=(0.0, 0.0, 0.0), *, strips=(8, 8), span=2.0, taper=1.0, sweep=0.0, dihedral=0.0, fold=0.0,
          sections=(None, None), decimals=None, controls=(), step=1.0):
    """Return a wing in three parts: an inner part of 2 m on each side, and an outer part.

    The joint has an *offset* [m] along the chord, along the span and normal
    to the surface, or its coordinates are rounded to *decimals*. The
    angles are in degrees. *fold* is the additional dihedral of the outer
    part. *step* multiplies the chords of the outer part: a chord step at
    the joint.
    """
    slope, angle = math.tan(math.radians(sweep)), math.radians(dihedral)
    along, normal = np.array([0.0, math.cos(angle), math.sin(angle)]), np.array([0.0, -math.sin(angle), math.cos(angle)])
    joint = np.array([2.0 * slope, 0.0, 0.0]) + 2.0 * along
    joint = joint + offset[0] * np.array([1.0, 0.0, 0.0]) + offset[1] * along + offset[2] * normal
    if decimals is not None:
        joint = np.round(joint, decimals)
    middle = 1.0 + (taper - 1.0) * 2.0 / (2.0 + span)

    def part(name, semi_span, root, tip, shape, n_panels, **kw):
        ends = [vt.WingSection(0.0, root, x_le=0.0, shape=shape),
                vt.WingSection(1.0, tip, x_le=semi_span * slope, shape=shape)]
        return vt.LiftingSurface(name, semi_span=semi_span, sections=ends, n_panels=n_panels, spacing="uniform", **kw)

    inner = part("inner", 2.0, 1.0, middle, sections[0], strips[0], dihedral=angle, controls=list(controls))
    outer = part("outer", span, step * middle, step * taper, sections[1], strips[1], dihedral=angle + math.radians(fold),
                 is_symmetric=False, position=joint)
    return vt.Aircraft(surfaces=[inner, outer, outer.mirrored()], S_ref=8.0, b_ref=8.0, c_ref=1.0)


def _solve(aircraft, n_chord=4, **condition):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.analyze(aircraft, vt.FlightCondition(**{"V_inf": 30.0, "alpha": 0.08, **condition}),
                          vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=n_chord))


def _circulation_lift(result):
    """Return the lift coefficient of the bound vortices in the free stream [-]."""
    lattice = result.details["lattice"]
    force = np.cross(np.array([1.0, 0.0, 0.0]), lattice.b - lattice.a)[:, 2] @ np.asarray(result.details["gamma"])
    return 2.0 * force / (result.condition.V_inf * 8.0)


@functools.cache
def _exact(name, n_chord):
    result = _solve(_wing(**WINGS[name]), n_chord)
    return result.totals.CL, _circulation_lift(result)


# ---------------------------------------------------------------------------
# The loads
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_chord", [1, 4, 8, 16])
@pytest.mark.parametrize("offset", [3e-5, 1e-4, 3e-4, 1e-3])
@pytest.mark.parametrize("name", WINGS)
def test_the_lift_follows_the_circulation(name, offset, n_chord):
    """An offset normal to the surface changed the near-field lift by up to 20 %, and the circulation by less than 0.1 %."""
    result = _solve(_wing((0.0, 0.0, offset), **WINGS[name]), n_chord)
    lift, circulation = _exact(name, n_chord)
    assert result.totals.CL / lift - _circulation_lift(result) / circulation == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("strips, span", [((40, 20), 1.0), ((40, 20), 1.004), ((40, 20), 1.008), ((40, 10), 1.0)])
def test_joint_coordinates_with_three_decimals(strips, span):
    """Strips of 50 mm next to strips of 50, 50.2, 50.4 and 100 mm, dihedral 2 deg.

    With 50 and 50.4 mm the lift was 4 % too low.
    """
    exact, typed = (_solve(_wing(strips=strips, span=span, dihedral=2.0, decimals=d)) for d in (None, 3))
    change = typed.totals.CL / exact.totals.CL - _circulation_lift(typed) / _circulation_lift(exact)
    assert change == pytest.approx(0.0, abs=1e-4)
    assert typed.totals.CL == pytest.approx(exact.totals.CL, rel=5e-3)


@pytest.mark.parametrize("condition", [
    {}, {"beta": 0.1}, {"h": 0.7, "beta": 0.05}, {"p": 0.8, "q": 0.1, "r": 0.2}, {"mach": 0.28, "beta": 0.05}])
@pytest.mark.parametrize("name", ["taper", "sections", "taper and sections"])
def test_all_coefficients_and_the_strips_at_the_joint(name, condition):
    """The near-field drag was up to 80 % too large, and the strips at the joint had 10 to 100 times their lift."""
    exact, moved = (_solve(_wing((0.0, 0.0, z), **WINGS[name]), 8, **condition) for z in (0.0, 2e-4))
    for key in COEFFICIENTS:
        scale = exact.totals.CDi_nearfield if key == "CDi_nearfield" else exact.totals.CL
        assert abs(getattr(moved.totals, key) - getattr(exact.totals, key)) < 2e-3 * abs(scale), key
    force, expected = (result.details["loads"].strip_force for result in (moved, exact))
    np.testing.assert_allclose(force, expected, atol=2e-2 * np.max(np.abs(expected)))


@pytest.mark.parametrize("offset", [(0.0, 2e-4, 2e-4), (3e-4, 0.0, 2e-4), (0.0, 0.0, 0.05), (0.0, 0.0, 0.15)])
def test_offsets_in_other_directions_and_large_ones(offset):
    """A gap at the joint costs lift. The near-field lift shows the same loss as the circulation."""
    exact, moved = (_solve(_wing(at, **WINGS["taper"]), 8) for at in ((0.0, 0.0, 0.0), offset))
    change = moved.totals.CL / exact.totals.CL - _circulation_lift(moved) / _circulation_lift(exact)
    assert change == pytest.approx(0.0, abs=5e-4)


@pytest.mark.parametrize("sweep", [30.0, 45.0])
def test_a_swept_joint(sweep):
    """The bound vortices of a swept strip end at the joint too, and they induce a velocity across the legs."""
    exact, moved = (_solve(_wing((0.0, 0.0, z), sweep=sweep, taper=0.5), 16) for z in (0.0, 1e-4))
    change = moved.totals.CL / exact.totals.CL - _circulation_lift(moved) / _circulation_lift(exact)
    assert change == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("fold", [0.3, 0.9])
def test_a_small_fold(fold):
    """Below a fold of 1 deg the legs at the joint have a part of their force."""
    exact, moved = (_solve(_wing((0.0, 0.0, z), fold=fold, **WINGS["taper"]), 8) for z in (0.0, 2e-4))
    for key in COEFFICIENTS:
        assert getattr(moved.totals, key) == pytest.approx(getattr(exact.totals, key), abs=5e-4 * exact.totals.CL), key


# ---------------------------------------------------------------------------
# What does not change
# ---------------------------------------------------------------------------

def _without_an_offset():
    tail = vt.LiftingSurface("tail", semi_span=1.0, position=np.array([4.0, 0.0, 0.3]))
    aileron = vt.ControlSurface("aileron", 0.3, 0.8, hinge_x_c=0.7, deflection=0.1, symmetric=False)
    cases = {name: _wing(**kw) for name, kw in WINGS.items()}
    cases.update({
        "dihedral": _wing(dihedral=7.0, taper=0.5), "sweep": _wing(sweep=35.0, taper=0.4), "fold": _wing((0.0, 0.0, 2e-4), fold=20.0),
        "undeflected flap at the joint": _wing(controls=[vt.ControlSurface("flap", 0.4, 1.0, hinge_x_c=0.75)]),
        "aileron inside a part": _wing(controls=[aileron]),
        "one surface": vt.Aircraft(surfaces=[vt.LiftingSurface("wing", semi_span=4.0)]),
        "wing and tail": vt.Aircraft(surfaces=[vt.LiftingSurface("wing", semi_span=4.0), tail]),
    })
    return cases


@pytest.mark.parametrize("name", _without_an_offset())
def test_joints_without_an_offset_keep_every_bit(name, monkeypatch):
    """Also with different cores on the two sides: the legs lie on one line, so they induce no velocity on each other."""
    aircraft = _without_an_offset()[name]
    conditions = ({"beta": 0.07}, {"h": 1.4}, {"mach": 0.2})
    got = [_solve(aircraft, 3, **condition) for condition in conditions]
    assert joint_legs.joint_legs(got[0].details["lattice"]) is None
    monkeypatch.setattr(loads, "leave_out_joint_legs", lambda *args: None)
    for result, condition in zip(got, conditions):
        expected = _solve(aircraft, 3, **condition)
        assert result.details["loads"].strip_force.tobytes() == expected.details["loads"].strip_force.tobytes()
        for key in COEFFICIENTS:
            assert getattr(result.totals, key) == getattr(expected.totals, key), key


def test_a_lattice_without_a_joint_stores_nothing_for_the_rule():
    """Two empty arrays in the cache changed the arrays of every stored result."""
    lattice = _solve(vt.Aircraft(surfaces=[vt.LiftingSurface("wing", semi_span=4.0)])).details["lattice"]
    assert joint_legs.joint_legs(lattice) is None
    assert len(joint_legs.open_pairs(lattice, joint_legs.lattice_leg_lines(lattice))) == 0
    assert not [key for key in lattice.geom_cache if isinstance(key, tuple) and key[0] == "joint_legs"]


@pytest.mark.parametrize("name", WINGS)
def test_the_loads_are_continuous_at_a_zero_offset(name):
    exact, _ = _exact(name, 8)
    for offset in (1e-13, 1e-10, 1e-7):
        assert _solve(_wing((0.0, 0.0, offset), **WINGS[name]), 8).totals.CL == pytest.approx(exact, rel=1e-6)


def test_the_limit_of_equal_strips_makes_no_step():
    """Below 1 % the strips keep their own cores. With an offset of 0.6 mm the lift changed by 1.5 % at this limit."""
    below, above = (_solve(_wing((0.0, 0.0, 6e-4), strips=(10, 10), span=2.0 * ratio)) for ratio in (1.0099, 1.0101))
    for result, kept in ((below, True), (above, False)):
        lattice = result.details["lattice"]
        assert (lattice.core_width is lattice.width) is kept
    ratio = below.totals.CL / above.totals.CL
    assert ratio == pytest.approx(_circulation_lift(below) / _circulation_lift(above), rel=2e-5)


# ---------------------------------------------------------------------------
# The parts of the rule
# ---------------------------------------------------------------------------

def _build(aircraft, n_chord=4):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_lattice(aircraft, vt.SolverSettings(n_panels=8), collocation="vlm", n_chord=n_chord)


def test_the_pairs_of_edges_and_the_corresponding_points():
    lattice = _build(_wing((0.0, 0.0, 1e-3)))
    scale = loads.leg_force_rules(lattice)[1]
    pairs = joint_legs.joint_edge_pairs(lattice, scale)
    # The inner part has 8 strips on each side. The outer parts follow it: strip 16 on the right and strip 31 on the left.
    np.testing.assert_array_equal(pairs, [[0, 0, 31, 1], [15, 1, 16, 0], [16, 0, 15, 1], [31, 1, 0, 0]])
    points, others, holder = joint_legs.force_and_edge_points(np, joint_legs.lattice_leg_lines(lattice), pairs[1])
    np.testing.assert_allclose(others - points, np.tile([0.0, 0.0, 1e-3], (4, 1)), atol=1e-15)
    np.testing.assert_array_equal(holder, 16 * 4)
    folded = _build(_wing(fold=30.0))
    assert len(joint_legs.joint_edge_pairs(folded, loads.leg_force_rules(folded)[1])) == 0
    # Between two core groups the kernels use another core, so the rule does not act.
    lattice.strip_core_group = lattice.strip_surface.copy()
    assert len(joint_legs.joint_edge_pairs(lattice, scale)) == 0


@pytest.mark.parametrize("name", ["uneven", "sections"])
def test_the_velocity_is_the_one_of_the_kernels(name):
    """The strip without its leg and its wake leg at the other edge, at the force points and at its own edge."""
    lattice = _build(_wing((0.0, 0.0, 2e-4), **WINGS[name]), 5)
    legs, gamma = joint_legs.joint_legs(lattice), np.random.default_rng(1).normal(size=lattice.n_panels)
    direction = np.array([math.cos(0.1), 0.0, math.sin(0.1)])
    sources = build_sources(lattice, direction, make_unknown_map(lattice, False))
    lines = joint_legs.lattice_leg_lines(lattice)
    expected = np.zeros((legs.n_rows, 3))
    for (strip, side, other, other_side), points in zip(legs.pairs, legs.points):
        panels = lines.panels(other)
        velocity = vortex.horseshoe_velocity_tensor(points, sources)[:, panels]
        far = 1 - other_side
        whole = joint_legs.horseshoe_tensor(np, vortex.segment_velocity, lines, legs.aft, legs.rc, other, far, points)
        bound = vortex.segment_velocity(points, lattice.a[panels], lattice.b[panels], legs.rc[panels])
        wake = joint_legs.wake_tensor(vortex.ray_velocity, lines, legs.aft, legs.rc, other, far, points,
                                      np.tile(direction, (5, 1)))
        velocity = np.einsum("pjx,j->px", velocity - (whole - bound) - wake, gamma[panels])
        half = len(points) // 2
        expected[lines.rows(strip, side)] += velocity[:half] - velocity[half:]
    got = legs.velocity(gamma, direction)
    np.testing.assert_allclose(got, expected, atol=1e-11 * np.max(np.abs(expected)))
    assert np.max(np.abs(got)) > 1.0


def test_a_lattice_without_the_joint_array_finds_its_joints():
    """A copy without the array, or a lattice stored by an older version, does not go back to the old cores."""
    lattice = _build(_wing((0.0, 0.0, 2e-4), **WINGS["uneven"]))
    assert np.count_nonzero(lattice.strip_joint >= 0) == 4
    assert len(set(lattice.strip_joint[lattice.strip_joint >= 0])) == 2
    copied = replace(lattice, strip_joint=None)
    old = copy.copy(lattice)
    old.strip_joint = None
    for other in (copied, old):
        np.testing.assert_array_equal(other.rc, lattice.rc)
        np.testing.assert_array_equal(other.strip_joint, lattice.strip_joint)


# ---------------------------------------------------------------------------
# The other paths
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["taper", "sections"])
def test_a_sweep_gives_the_single_results(name, monkeypatch):
    """The batched kernel of the sweeps needs a machine profile. This test calls it without one."""
    calls = []
    kernel = loads._induced_velocity_batch
    monkeypatch.setattr(vortex, "_batch_kernel_ok", lambda *args: True)
    monkeypatch.setattr(loads, "_induced_velocity_batch", lambda *args, **kw: calls.append(1) or kernel(*args, **kw))
    aircraft = _wing((0.0, 0.0, 2e-4), **WINGS[name])
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=6)
    solver = make_solver("vlm")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lattice = solver.build(aircraft, settings, vt.FlightCondition(V_inf=30.0))
        # A symmetric sweep evaluates one half of the lattice.
        for beta in (0.0, 0.1):
            conditions = [vt.FlightCondition(V_inf=30.0, alpha=alpha, beta=beta) for alpha in (0.02, 0.05, 0.09)]
            calls.clear()
            batch = solver.solve_batch(lattice, conditions, settings, 8.0, 8.0, 1.0)
            assert calls
            for got, condition in zip(batch, conditions):
                single = solver.solve_lattice(lattice, condition, settings, 8.0, 8.0, 1.0)
                for key in COEFFICIENTS:
                    assert getattr(got.totals, key) == pytest.approx(getattr(single.totals, key), rel=1e-12, abs=1e-13), key


@pytest.mark.parametrize("backend", ["numba", "cython", "torch", "tenuon"])
def test_every_kernel_backend(backend):
    aircraft = _wing((0.0, 0.0, 2e-4), **WINGS["taper and sections"])
    before = vortex.get_kernel_backend()
    try:
        vortex.set_kernel_backend("numpy")
        expected = _solve(aircraft, 6, beta=0.05)
        try:
            vortex.set_kernel_backend(backend)
        except (ImportError, ValueError, RuntimeError) as reason:
            pytest.skip(str(reason))
        got = _solve(aircraft, 6, beta=0.05)
    finally:
        vortex.set_kernel_backend(before)
    force = expected.details["loads"].strip_force
    np.testing.assert_allclose(got.details["loads"].strip_force, force, atol=1e-10 * np.max(np.abs(force)))


def test_the_viscous_coupling():
    """The lift of the coupling was 4 % too large on the tapered wing."""
    from ventorum.viscous.alpha_correction import solve_viscous

    angle = np.radians(np.linspace(-12.0, 16.0, 29))
    polar = vt.TabulatedAirfoil(alpha=angle, Cl_data=5.9 * angle - 14.0 * angle**3, Cd_data=0.008 + 0.05 * angle**2)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exact, moved = (solve_viscous(_wing((0.0, 0.0, z), **WINGS["taper"]), vt.FlightCondition(V_inf=30.0, alpha=0.08),
                                      settings, polar, model="vlm").totals for z in (0.0, 2e-4))
    assert moved.CL == pytest.approx(exact.CL, rel=1e-3)
    assert moved.Cm == pytest.approx(exact.Cm, abs=1e-3 * exact.CL)


@pytest.mark.parametrize("height", [None, 0.9])
@pytest.mark.parametrize("name", ["taper", "sections"])
def test_the_march_in_time_and_the_harmonic_solver(name, height):
    """The lift slope of the harmonic solver was up to 8 % off, and the pitch damping up to 40 %."""
    condition = vt.FlightCondition(V_inf=30.0, alpha=0.08, h=height)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=5)
    march, slopes = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for z in (0.0, 3e-4):
            aircraft = _wing((0.0, 0.0, z), **WINGS[name])
            march.append(vt.unsteady.time_response(aircraft, condition, settings, n_steps=8))
            slopes.append(vt.unsteady.dynamic_derivatives(aircraft, condition, settings, k=(0.0, 0.3)).derivatives)
    # Without a wake the first step has another trailing-edge vortex.
    np.testing.assert_allclose(march[1].CL[1:], march[0].CL[1:], rtol=2e-3)
    np.testing.assert_allclose(march[1].CD[1:], march[0].CD[1:], atol=2e-3 * np.max(np.abs(march[0].CD)))
    for key in ("CL_alpha", "Cm_alpha", "CL_q", "Cm_q"):
        np.testing.assert_allclose(slopes[1][key], slopes[0][key], rtol=3e-3, err_msg=key)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch", "tenuon"])
@pytest.mark.parametrize("name", ["uneven", "taper and sections"])
def test_the_gpu_loads(name, backend):
    """In float32 the distance of a wide strip to its far edge has the round-off of its width (Warp kernels)."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    aircraft = _wing((0.0, 0.0, 2e-4), **WINGS[name])
    before = gpu.get_device(), gpu._precision, gpu._kernels
    try:
        try:
            gpu.set_kernel_backend(backend)
        except (ValueError, RuntimeError) as reason:
            pytest.skip(str(reason))
        for condition in ({}, {"beta": 0.05, "h": 0.9}, {"p": 0.4}, {"mach": 0.25, "beta": 0.05}):
            gpu.set_device("cpu")
            expected = _solve(aircraft, 6, **condition)
            force = expected.details["loads"].strip_force
            gpu.set_device("gpu")
            for precision, tolerance in (("float64", 1e-10), ("float32", 2e-3)):
                gpu.set_precision(precision)
                got = _solve(aircraft, 6, **condition)
                assert got.details["device"] == "gpu"
                np.testing.assert_allclose(got.details["loads"].strip_force, force, atol=tolerance * np.max(np.abs(force)))
                assert got.totals.CL == pytest.approx(expected.totals.CL, rel=0.1 * tolerance)
    finally:
        gpu.set_device(before[0])
        gpu.set_precision(before[1])
        gpu.set_kernel_backend(before[2])


@pytest.mark.gpu
def test_the_unsteady_solvers_on_the_gpu():
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    aircraft = _wing((0.0, 0.0, 3e-4), **WINGS["taper and sections"])
    settings, condition = vt.SolverSettings(n_panels=8, n_chord=4), vt.FlightCondition(V_inf=30.0, alpha=0.08)
    before, results = (gpu.get_device(), gpu._precision), []
    try:
        gpu.set_precision("float64")
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                march = vt.unsteady.time_response(aircraft, condition, settings, n_steps=6)
                harmonic = vt.unsteady.dynamic_derivatives(aircraft, condition, settings, k=(0.0, 0.3)).derivatives
            results.append(np.concatenate([march.CL, march.CD, march.Cm, *(np.ravel(harmonic[k]) for k in ("CL_alpha", "Cm_q", "CL_alpha_dot"))]))
    finally:
        gpu.set_device(before[0])
        gpu.set_precision(before[1])
    np.testing.assert_allclose(results[1], results[0], rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# A chord step, a moved flap and a wing in roll
# ---------------------------------------------------------------------------

def _joint_strip_lift_ratios(result):
    """Return the near-field lift of every strip at a joint over the lift of its circulation [-]."""
    lattice, condition = result.details["lattice"], result.condition
    gamma = np.asarray(result.details["gamma"]).reshape(lattice.n_strips, -1)
    bound = (lattice.b - lattice.a).reshape(lattice.n_strips, -1, 3)
    circulation = condition.rho * condition.V_inf * np.sum(np.cross([1.0, 0.0, 0.0], bound)[..., 2] * gamma, axis=1)
    normal = [-math.sin(condition.alpha), 0.0, math.cos(condition.alpha)]
    joint = (lattice.strip_joint >= 0).any(axis=1)
    return (np.asarray(result.details["loads"].strip_force) @ normal)[joint] / circulation[joint]


def test_a_chord_step_with_two_sections():
    """At a chord step the two leg lines differ in length, so the rule acts also without an offset.

    It takes the point at the same fraction of the other line. With the point at the same distance from the
    trailing edge, the strips of the part with the shorter chord had much less lift than their circulation gives.
    The reference is the joint without the step.
    """
    sections = ("6412", "0012")
    stepped = _solve(_wing((0.0, 0.0, 1e-3), step=0.92, sections=sections))
    plain = _solve(_wing(sections=sections))
    np.testing.assert_allclose(_joint_strip_lift_ratios(stepped), _joint_strip_lift_ratios(plain), atol=0.02)
    assert stepped.totals.CL / _circulation_lift(stepped) == pytest.approx(
        plain.totals.CL / _circulation_lift(plain), abs=3e-3)


def _flap_derivatives(aircraft):
    """Return the device, and CL and Cm per flap angle of the harmonic solver at k = 0 and 0.3 [1/rad]."""
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = vt.unsteady.dynamic_derivatives(aircraft, vt.FlightCondition(V_inf=30.0, alpha=0.07), settings,
                                              k=(0.0, 0.3), controls=("flap",))
    return got.device, np.array([got.derivatives["CL_delta_flap"], got.derivatives["Cm_delta_flap"]])


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_the_flap_derivative_of_the_harmonic_solver_at_a_joint(device):
    """The motion of a flap moves the legs of one side of the joint only.

    So the harmonic solver needs the rule for the moved flap too. Without it the lift per flap angle was many
    times the one of the same wing as one surface.
    """
    if device == "gpu" and not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    jointed = _wing(controls=[vt.ControlSurface("flap", 0.5, 1.0, hinge_x_c=0.75)])
    wing = vt.LiftingSurface(
        "wing", semi_span=4.0, sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)], n_panels=16,
        spacing="uniform", controls=[vt.ControlSurface("flap", 0.25, 0.5, hinge_x_c=0.75)])
    before = gpu.get_device(), gpu._precision
    try:
        gpu.set_device(device)
        gpu.set_precision("float64")
        used, expected = _flap_derivatives(vt.Aircraft(surfaces=[wing], S_ref=8.0, b_ref=8.0, c_ref=1.0))
        got = _flap_derivatives(jointed)[1]
    finally:
        gpu.set_device(before[0])
        gpu.set_precision(before[1])
    assert used == device
    np.testing.assert_allclose(got, expected, rtol=1e-2)


def _rolling_march(aircraft):
    """Return the march in time of a roll to 30 deg."""
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4)
    roll = {"roll": lambda t: math.radians(30.0) * min(1.0, t / 0.06)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.unsteady.time_response(aircraft, vt.FlightCondition(V_inf=30.0, alpha=0.07), settings, n_steps=8,
                                         dt=0.01, initial_wake="steady", motion=roll, store="loads")


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_a_swept_wing_in_roll(device):
    """The march turns the velocity of the legs with the wing, and the rule includes the rear segments of the rings.

    Without the turn the strips at the joint had several times their load. Without the rear segments the lift was
    some percent off.
    """
    if device == "gpu" and not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    before = gpu.get_device(), gpu._precision
    try:
        gpu.set_device(device)
        gpu.set_precision("float64")
        exact, moved = (_rolling_march(_wing((0.0, 0.0, z), sweep=30.0)) for z in (0.0, 5e-4))
    finally:
        gpu.set_device(before[0])
        gpu.set_precision(before[1])
    assert moved.device == device
    np.testing.assert_allclose(moved.CL, exact.CL, rtol=5e-3)
    np.testing.assert_allclose(moved.strip_cl, exact.strip_cl, atol=3e-2 * np.max(np.abs(exact.strip_cl)))


# ---------------------------------------------------------------------------
# The gradients
# ---------------------------------------------------------------------------

@pytest.fixture
def float64_gradients():
    pytest.importorskip("torch")
    before = gpu._precision
    gpu.set_precision("float64")
    yield
    gpu.set_precision(before)


def _node_differences(aircraft, settings, condition, name, edge, direction, outputs, step=1e-5):
    """Return the adjoint and the central differences for a motion of one node pair of a surface [1/m]."""
    from ventorum.core.datatypes import NodeDisplacements

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = vt.gradients(aircraft, condition, settings, outputs=outputs, wrt=("nodes",))
        assert got.forward_mismatch < 1e-11
        adjoint = [sum(float(np.dot(got.jacobian[k]["nodes"][name][side][edge], direction)) for side in ("le", "te"))
                   for k in outputs]
        totals = []
        for h in (step, -step):
            moved = aircraft.clone()
            for surface in moved.surfaces:
                if surface.name == name:
                    field = np.zeros_like(got.jacobian[outputs[0]]["nodes"][name]["le"])
                    field[edge] = h * np.asarray(direction)
                    surface.node_displacements = NodeDisplacements(le=field, te=field.copy())
            totals.append(vt.analyze(moved, condition, settings).totals)
    return adjoint, [(getattr(totals[0], k) - getattr(totals[1], k)) / (2.0 * step) for k in outputs]


@pytest.mark.parametrize("condition", [{"beta": 0.05}, {"h": 1.1}, {"mach": 0.2}])
@pytest.mark.parametrize("name, offset", [
    ("taper", 0.0), ("taper", 3e-4), ("uneven", 3e-4), ("sections", 0.0), ("sections", 3e-4), ("taper and sections", 3e-4)])
def test_the_node_gradients(name, offset, condition, float64_gradients):
    """At an exact joint of a tapered wing the slope of CL for a normal motion of the joint was -25 per metre."""
    aircraft = _wing((0.0, 0.0, offset), **{**WINGS[name], "strips": (6, 9) if name == "uneven" else (6, 6)})
    settings = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=4)
    condition = vt.FlightCondition(V_inf=30.0, alpha=0.08, **condition)
    outputs = ("CL", "CDi", "Cm", "Cl")
    for surface, edge, direction in (("inner", -1, (0.0, 0.0, 1.0)), ("outer", 0, (0.0, 0.6, 0.8))):
        adjoint, differences = _node_differences(aircraft, settings, condition, surface, edge, direction, outputs)
        np.testing.assert_allclose(adjoint, differences, rtol=1e-6, atol=2e-8)
        assert abs(adjoint[0]) < 2.0


def test_the_fast_kernels_and_the_reference_path_agree(float64_gradients):
    aircraft = _wing((0.0, 0.0, 3e-4), **WINGS["taper and sections"])
    settings, condition = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4), vt.FlightCondition(alpha=0.08, beta=0.04)
    results = []
    for method in ("reference", "kernels"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results.append(vt.gradients(aircraft, condition, settings, outputs=("CL", "Cm"), wrt=("alpha", "nodes"),
                                        method=method).jacobian)
    for key in ("CL", "Cm"):
        assert results[0][key]["alpha"] == pytest.approx(results[1][key]["alpha"], rel=1e-10)
        for surface, sides in results[0][key]["nodes"].items():
            for side, values in sides.items():
                np.testing.assert_allclose(results[1][key]["nodes"][surface][side], values, atol=1e-9 * np.max(np.abs(values)))


def test_the_float32_gradients(float64_gradients):
    """Both edges of a joint have one line id, so the kernels do not form terms of order 1/rc^2 that cancel.

    With two ids the largest error in float32 was 2e-5.
    """
    aircraft = _wing((0.0, 0.0, 3e-4), strips=(10, 10), **WINGS["taper"])
    settings, condition = vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=5), vt.FlightCondition(alpha=0.08, beta=0.05)
    results = []
    for precision in ("float64", "float32"):
        gpu.set_precision(precision)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nodes = vt.gradients(aircraft, condition, settings, outputs=("CL",), wrt=("nodes",), method="reference").jacobian["CL"]["nodes"]
        results.append(np.concatenate([np.ravel(values) for sides in nodes.values() for values in sides.values()]))
    assert np.max(np.abs(results[1] - results[0])) < 5e-6 * np.max(np.abs(results[0]))
