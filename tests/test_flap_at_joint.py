# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""A control that ends at a flat joint of two surfaces.

The strip of the control has a hinge node on its legs, and the strip of the
other surface has straight legs. So the force points of the two legs at the
joint are not at the same place, and the forces of the two legs on each other
did not cancel. With 0.5 deg of flap the lift was up to two times the right
value, with the rating HIGH. The legs now act on each other as one vortex
(:mod:`ventorum.aero.joint_legs`).

A deflected control can also open a slit between the trailing edges at a joint.
This is an error of the circulation. It grows with the gap over the strip
width. The trust score has a penalty for it. The join of the control closes the
edge at a joint of two surfaces (see test_join_across_joint.py). The tests of the
penalty switch this join off (the fixture ``open_slit``), so that they can use
the wing as one surface as the reference.

The checks:

* the near-field loads follow the circulation for deflections of 0.1 to
  20 deg up and down, several hinges, chordwise panel counts, uneven strips and
  joints that are slightly off,
* a wing in parts gives the loads and the derivatives of the wing as one
  surface at small deflections, also for ailerons, in sideslip, with a roll
  rate, near the ground, with section polars and in the unsteady solvers,
* the GPU gives the loads of the CPU,
* the penalty of the slit covers the difference to the wing as one surface,
  also for a flap that moves in a march.
"""

from __future__ import annotations

import functools
import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.core import trust
from ventorum.geometry.lattice import _joint_slits
from ventorum.unsteady import derivatives

RAD = math.pi / 180.0


def _flap(deflection, hinge=0.75, start=0.0, end=1.0, symmetric=True, name="flap"):
    return vt.ControlSurface(name, start, end, hinge_x_c=hinge, deflection=deflection * RAD, symmetric=symmetric)


def _wing(parts, deflection, *, hinge=0.75, symmetric=True, strips=None, offset=0.0, shape=None, taper=1.0):
    """Return a wing with a semi-span of 4 m and a control on its inner half.

    With *parts* = 2 the control ends at the joint with the outer half. With
    *parts* = 1 the wing is one surface. *offset* [m] moves the outer half
    normal to the wing.
    """
    middle = 0.5 * (1.0 + taper)

    def section(at, chord):
        return vt.WingSection(at, chord, x_le=0.0, shape=shape)

    if parts == 1:
        surfaces = [vt.LiftingSurface("wing", semi_span=4.0, sections=[section(0.0, 1.0), section(0.5, middle), section(1.0, taper)],
                                      controls=[_flap(deflection, hinge, 0.0, 0.5, symmetric)])]
    else:
        spacing = None if strips is None else "uniform"
        counts = strips or (None, None)
        outer = vt.LiftingSurface("outer", semi_span=2.0, is_symmetric=False, position=np.array([0.0, 2.0, offset]),
                                  sections=[section(0.0, middle), section(1.0, taper)], n_panels=counts[1], spacing=spacing)
        surfaces = [vt.LiftingSurface("inner", semi_span=2.0, sections=[section(0.0, 1.0), section(1.0, middle)],
                                      controls=[_flap(deflection, hinge, symmetric=symmetric)], n_panels=counts[0], spacing=spacing),
                    outer, outer.mirrored()]
    return vt.Aircraft(surfaces=surfaces, S_ref=8.0, b_ref=8.0, c_ref=1.0)


def _solve(aircraft, n_panels=12, n_chord=4, **condition):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.analyze(aircraft, vt.FlightCondition(**{"V_inf": 30.0, "alpha": 4.0 * RAD, **condition}),
                          vt.SolverSettings(solver_type="vlm", n_panels=n_panels, n_chord=n_chord))


def _both(deflection, n_panels=12, n_chord=4, condition=None, **options):
    """Return the results of the wing in two parts and as one surface."""
    one = {key: value for key, value in options.items() if key not in ("strips", "offset")}
    return (_solve(_wing(2, deflection, **options), n_panels, n_chord, **(condition or {})),
            _solve(_wing(1, deflection, **one), 2 * n_panels, n_chord, **(condition or {})))


def _circulation_lift(result):
    """Return the lift coefficient of the bound vortices in the free stream [-]."""
    lattice, alpha = result.details["lattice"], result.condition.alpha
    stream, lift = np.array([math.cos(alpha), 0.0, math.sin(alpha)]), np.array([-math.sin(alpha), 0.0, math.cos(alpha)])
    return float(np.asarray(result.details["gamma"]) @ (np.cross(stream, lattice.b - lattice.a) @ lift)) / (4.0 * result.condition.V_inf)


# ---------------------------------------------------------------------------
# The leg forces
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("options", [
    {}, {"n_chord": 2}, {"n_chord": 16}, {"n_panels": 40}, {"hinge": 0.6}, {"hinge": 0.713}, {"hinge": 0.9},
    {"strips": (8, 40)}, {"strips": (40, 8)}, {"offset": 1e-4}, {"offset": 1e-3}, {"shape": "4412"}, {"taper": 0.5}])
@pytest.mark.parametrize("deflection", [0.1, 0.5, 5.0, 20.0, -0.5, -5.0])
def test_the_lift_follows_the_circulation(deflection, options):
    """Compare the lift of the near field minus the lift of the circulation with that of one surface.

    The false lift was 2 % to 120 % of the lift at 0.1 deg and at 0.5 deg (0.1 % with a cambered section). Now it
    is at most 0.01 % there, 0.15 % at 5 deg and 0.6 % at 20 deg.
    """
    parts, one = _both(deflection, **options)
    difference = [r.totals.CL - _circulation_lift(r) for r in (parts, one, *_both(0.0, **options))]
    false_lift = (difference[0] - difference[1]) - (difference[2] - difference[3])
    limit = 2e-4 if abs(deflection) < 1.0 else 2e-3 if abs(deflection) < 10.0 else 8e-3
    assert abs(false_lift) < limit * abs(one.totals.CL)


@pytest.mark.parametrize("condition", [{}, {"beta": 0.08}, {"p": 0.6}, {"h": 1.0}, {"mach": 0.25}])
@pytest.mark.parametrize("symmetric", [True, False])
def test_a_small_deflection_gives_the_loads_of_one_surface(symmetric, condition):
    """A flap or an aileron of 0.5 deg. The rolling moment was 6e-2 off."""
    parts, one = _both(0.5, symmetric=symmetric, condition=condition)
    for key in ("CL", "CDi", "CDi_nearfield", "Cm", "CY", "Cl", "Cn"):
        assert getattr(parts.totals, key) == pytest.approx(getattr(one.totals, key), abs=3e-4), key


def test_the_strips_at_the_joint_have_no_false_load():
    """The two strips at the joint had 422 N and -23 N in place of 34 N and 33 N."""
    inner, outer = (_solve(_wing(2, 0.5)).details["loads"].strip_force[k, 2] for k in (23, 24))
    lift = _solve(_wing(2, 0.0)).details["loads"].strip_force[23, 2]
    assert inner == pytest.approx(lift, rel=0.05) and outer == pytest.approx(lift, rel=0.05)


def test_the_loads_are_continuous_at_zero_deflection():
    lift = [_solve(_wing(2, d)).totals.CL for d in (-1e-6, 0.0, 1e-6)]
    assert lift[1] == pytest.approx(0.5 * (lift[0] + lift[2]), rel=1e-10)


# ---------------------------------------------------------------------------
# Derivatives, viscous coupling, unsteady solvers, GPU
# ---------------------------------------------------------------------------

@pytest.fixture
def float64_gradients():
    pytest.importorskip("torch")
    before = gpu._precision
    gpu.set_precision("float64")
    yield
    gpu.set_precision(before)


@pytest.mark.parametrize("deflection", [0.0, 2.0])
def test_the_gradient_of_the_deflection(deflection, float64_gradients):
    """At zero deflection dCL/d(delta) was 44 per rad in place of 1.44.

    One surface spreads the edge of the flap over 0.2 chord, so its derivative differs by 0.3 % on this mesh.
    """
    settings, condition = vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=4), vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD)
    step = 1e-3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parts, one = (vt.gradients(_wing(k, deflection), condition, vt.SolverSettings(solver_type="vlm", n_panels=16 * (3 - k), n_chord=4),
                                   outputs=("CL", "CDi", "Cm"), wrt=("controls",)).jacobian for k in (2, 1))
        moved = [vt.analyze(_wing(2, deflection + s), condition, settings).totals for s in (step, -step)]
    for key in ("CL", "CDi", "Cm"):
        got = float(np.ravel(parts[key]["controls"]["flap"])[0])
        assert got == pytest.approx((getattr(moved[0], key) - getattr(moved[1], key)) / (2.0 * step * RAD), rel=1e-6, abs=1e-8), key
        if deflection == 0.0:
            assert got == pytest.approx(float(np.ravel(one[key]["controls"]["flap"])[0]), rel=5e-3), key


def test_the_control_derivatives():
    """The differences use steps of 1 deg. The effect of the slit is equal for both signs, so it cancels."""
    condition = vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parts, one = (vt.control_derivatives(_wing(k, 0.0), condition, vt.SolverSettings(solver_type="vlm", n_panels=10 * (3 - k), n_chord=4))
                      for k in (2, 1))
    for key in ("CL", "Cm"):
        assert getattr(parts.derivatives["flap"], key) == pytest.approx(getattr(one.derivatives["flap"], key), rel=0.01), key


def test_the_viscous_coupling():
    from ventorum.viscous.alpha_correction import solve_viscous

    angle = np.radians(np.linspace(-14.0, 18.0, 33))
    polar = vt.TabulatedAirfoil(alpha=angle, Cl_data=6.0 * angle - 12.0 * angle**3, Cd_data=0.008 + 0.05 * angle**2)
    condition = vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parts, one = (solve_viscous(_wing(k, 0.5), condition, vt.SolverSettings(solver_type="vlm", n_panels=12 * (3 - k), n_chord=4),
                                    polar, model="vlm").totals for k in (2, 1))
    assert parts.CL == pytest.approx(one.CL, rel=2e-3)
    assert parts.Cm == pytest.approx(one.Cm, abs=1e-3)


@functools.cache
def _histories():
    """Return the march with a moving flap and the harmonic derivatives of the wing in two parts and as one surface."""
    condition, out = vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD), []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in (2, 1):
            settings = vt.SolverSettings(solver_type="vlm", n_panels=8 * (3 - k), n_chord=4)
            march = vt.unsteady.time_response(_wing(k, 0.0), condition, settings, n_steps=10,
                                              controls={"flap": lambda t: RAD * np.sin(30.0 * t)})
            harmonic = vt.unsteady.dynamic_derivatives(_wing(k, 0.5), condition, settings, k=(0.0, 0.2)).derivatives
            out.append((march.CL, march.Cm, harmonic["CL_alpha"], harmonic["Cm_q"]))
    return out


@pytest.mark.parametrize("index, name", enumerate(["march CL", "march Cm", "CL_alpha", "Cm_q"]))
def test_the_unsteady_solvers(index, name):
    parts, one = (result[index] for result in _histories())
    np.testing.assert_allclose(parts, one, rtol=5e-3, atol=1e-4, err_msg=name)


@pytest.mark.gpu
@pytest.mark.usefixtures("open_slit")
@pytest.mark.parametrize("backend", ["warp", "torch"])
def test_the_gpu_gives_the_loads_of_the_cpu(backend):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    before = gpu.get_device(), gpu._precision, gpu._kernels
    try:
        gpu.set_kernel_backend(backend)
        for deflection, condition in ((0.5, {}), (5.0, {"beta": 0.05}), (-3.0, {"h": 1.0})):
            aircraft = _wing(2, deflection, symmetric=False, offset=2e-4)
            gpu.set_device("cpu")
            expected = _solve(aircraft, **condition)
            force = expected.details["loads"].strip_force
            gpu.set_device("gpu")
            for precision, tolerance in (("float64", 1e-10), ("float32", 2e-3)):
                gpu.set_precision(precision)
                got = _solve(aircraft, **condition)
                np.testing.assert_allclose(got.details["loads"].strip_force, force, atol=tolerance * np.max(np.abs(force)))
                assert got.totals.trust.factors["joint_slit"] == pytest.approx(expected.totals.trust.factors["joint_slit"], rel=1e-3)
    finally:
        gpu.set_device(before[0])
        gpu.set_precision(before[1])
        gpu.set_kernel_backend(before[2])


# ---------------------------------------------------------------------------
# The rating of the open slit
# ---------------------------------------------------------------------------

def _error(parts, one, parts_0, one_0):
    """Return the error measure of the trust score, without the difference of the two meshes [-]."""
    a, b, y, x = (result.totals for result in (parts, one, parts_0, one_0))
    return max(abs(a.CL / b.CL / (y.CL / x.CL) - 1.0), 0.5 * abs(a.CDi / b.CDi / (y.CDi / x.CDi) - 1.0),
               abs((a.Cm - y.Cm) - (b.Cm - x.Cm)) / abs(b.CL))


@pytest.mark.usefixtures("open_slit")
@pytest.mark.parametrize("options", [{}, {"n_panels": 30}, {"hinge": 0.6}, {"strips": (8, 20)}, {"taper": 0.5}, {"offset": 1e-4}])
def test_the_penalty_covers_the_error_of_the_slit(options):
    """At 5 deg the induced drag is 10 to 30 % too large. The results had the rating HIGH or MODERATE."""
    zero = _both(0.0, **options)
    assert all("joint_slit" not in result.totals.trust.factors for result in zero)
    for deflection in (1.0, 5.0, 15.0):
        parts, one = _both(deflection, **options)
        lattice = parts.details["lattice"]
        predicted = trust._joint_slit_error(lattice, parts.details["gamma"])
        true = _error(parts, one, *zero)
        assert 0.5 * true < predicted < 6.0 * true + 5e-3
        order = trust.TRUST_RATING_ORDER
        assert order.index(parts.totals.trust.rating) <= order.index(trust.error_band(predicted))
        assert parts.totals.trust.factors["joint_slit"] == pytest.approx(1.0 - trust.error_score(predicted))
        assert "joint_slit" not in one.totals.trust.factors


@pytest.mark.usefixtures("open_slit")
@pytest.mark.parametrize("cants", [(90.0, -90.0), (0.0, 180.0), (20.0, 160.0)])
def test_two_roots_with_one_control_across_the_joint(cants):
    """The strips of two surfaces whose roots meet run in opposite directions, so one control has opposite angles there.

    Its trailing edge does not open. Equal angles move the two edges in opposite directions, and they open a slit.
    """
    ends = [vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.7)]

    def solve(second):
        surfaces = [vt.LiftingSurface(f"part {k}", semi_span=1.5, sections=ends, is_symmetric=False, dihedral=cant * RAD,
                                      controls=[_flap(angle)]) for k, (cant, angle) in enumerate(zip(cants, (5.0, second)))]
        return _solve(vt.Aircraft(surfaces=surfaces, S_ref=2.0, b_ref=3.0, c_ref=1.0), 12)

    for second, opens in ((-5.0, False), (5.0, True)):
        result = solve(second)
        lattice = result.details["lattice"]
        slits = [slit for slit in lattice.geom_cache["flap_field"]["slits"] if lattice.strip_surface[slit.strip] != lattice.strip_surface[slit.other]]
        assert len(slits) == opens and all(slit.gap > 0.1 for slit in slits)
        assert any("open slit" in text for text in result.totals.trust.warnings) is opens
        assert ("joint_slit" in result.totals.trust.factors) is opens


def _with_winglets(deflection, angles, end=1.0):
    """Return a wing with a flap up to *end* of its semi-span and winglets at the tip with the dihedral *angles* [deg]."""
    ends = [vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)]
    wing = vt.LiftingSurface("wing", semi_span=3.0, sections=ends, controls=[_flap(deflection, start=0.5, end=end)])
    winglets = [vt.LiftingSurface(f"winglet {k}", semi_span=0.8, sections=ends, is_symmetric=False, dihedral=angle * RAD,
                                  position=np.array([0.0, 3.0, 0.0])) for k, angle in enumerate(angles)]
    return vt.Aircraft(surfaces=[wing, *winglets, *(w.mirrored() for w in winglets)], S_ref=6.0, b_ref=6.0, c_ref=1.0)


@pytest.mark.parametrize("angles, deflections, over", [
    ((80.0, -80.0), (3.0, 6.0, -6.0, 12.0), True),   # Each direction leads along one of the winglets.
    ((90.0, 0.0), (-6.0, -12.0), True),
    ((90.0, 0.0), (6.0, 12.0), False),               # Away from the winglet.
    ((45.0, -45.0), (6.0, 12.0), False),
])
@pytest.mark.usefixtures("open_slit")
@pytest.mark.parametrize("n_panels", [16, 24])
def test_an_edge_that_moves_over_another_surface(n_panels, angles, deflections, over):
    """The trailing vortex of the deflected edge then lies on the other surface, and the induced drag can be negative.

    The reference is the same flap with its edge sealed just before the joint. The rating is never better than the band
    of the true error.
    """
    end, rest = 1.0 - 0.05 / 3.0, []
    for stop in (1.0, end):
        rest.append(_solve(_with_winglets(0.0, angles, stop), n_panels))
    for deflection in deflections:
        slit, sealed = (_solve(_with_winglets(deflection, angles, stop), n_panels) for stop in (1.0, end))
        lattice = slit.details["lattice"]
        opened = [item for item in lattice.geom_cache["flap_field"]["slits"] if item.gap > 0.01]
        assert any(item.over for item in opened) is over
        change = [[getattr(a.totals, key) - getattr(b.totals, key) for a, b in zip((slit, sealed), rest)] for key in ("CL", "CDi", "Cm")]
        scale = abs(sealed.totals.CL), 2.0 * sealed.totals.CDi, abs(sealed.totals.CL)
        true = max(abs(a - b) / c for (a, b), c in zip(change, scale))
        order = trust.TRUST_RATING_ORDER
        assert order.index(slit.totals.trust.rating) <= order.index(trust.error_band(true)), (deflection, true)
        if over and max(item.gap for item in opened) > 0.26:
            assert slit.totals.trust.rating == "UNRELIABLE"


@pytest.mark.usefixtures("open_slit")
def test_the_warning_and_the_note():
    result = _solve(_wing(2, 5.0, offset=1e-4))
    texts = result.totals.trust.warnings
    assert any(text.startswith("Open slit at a joint of surfaces") for text in texts)
    assert sum("surface joint" in text and "open slit" in text for text in texts) == 2
    assert any("0.05 chord before the joint" in text for text in result.totals.trust.recommendations)
    small = _solve(_wing(2, 0.3)).totals.trust
    assert not any(text.startswith("Open slit at a joint of surfaces") for text in small.warnings)


@pytest.mark.parametrize("offset", [0.0, 1e-4, 1e-3])
def test_one_flap_across_the_joint_has_no_slit(offset):
    """At a joint that is slightly off the two edges turn about two lines. Their gap is a few micrometres."""
    aircraft = _wing(2, 10.0, offset=offset)
    for surface in aircraft.surfaces[1:]:
        surface.controls = [_flap(10.0)]
    result = _solve(aircraft)
    assert result.details["lattice"].geom_cache["flap_field"]["slits"] == []
    assert "joint_slit" not in result.totals.trust.factors
    assert not any("open slit" in text.lower() for text in result.totals.trust.warnings)


def test_a_control_that_ends_before_the_joint_has_no_slit():
    """This is the advice of the note. The change of the lift is 2 % to 4 % too small on each mesh."""
    for n_panels in (12, 24):
        lift = []
        for deflection in (8.0, 0.0):
            aircraft = _wing(2, deflection)
            aircraft.surfaces[0].controls = [_flap(deflection, end=0.975)]
            result = _solve(aircraft, n_panels)
            assert "joint_slit" not in result.totals.trust.factors
            assert not any("open slit" in text.lower() for text in result.totals.trust.warnings)
            lift += [result.totals.CL, _solve(_wing(1, deflection), 2 * n_panels).totals.CL]
        assert 0.95 < (lift[0] - lift[2]) / (lift[1] - lift[3]) < 0.98


@pytest.mark.usefixtures("open_slit")
def test_the_viscous_coupling_has_the_penalty():
    from ventorum.viscous.alpha_correction import solve_viscous

    angle = np.radians(np.linspace(-14.0, 18.0, 33))
    polar = vt.TabulatedAirfoil(alpha=angle, Cl_data=6.0 * angle, Cd_data=0.008 + 0.05 * angle**2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = solve_viscous(_wing(2, 6.0), vt.FlightCondition(V_inf=30.0, alpha=2.0 * RAD),
                               vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=4), polar, model="vlm")
    assert result.totals.trust.factors["joint_slit"] > 0.2


@pytest.mark.usefixtures("open_slit")
def test_a_sweep_has_the_penalty_of_each_case():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sweep = vt.analyze_sweep(_wing(2, 5.0), np.array([0.0, 4.0]), settings=vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=4))
    single = _solve(_wing(2, 5.0), V_inf=sweep[1].condition.V_inf)
    assert sweep[1].totals.trust.factors["joint_slit"] == pytest.approx(single.totals.trust.factors["joint_slit"], rel=1e-9)


@pytest.mark.usefixtures("open_slit")
def test_a_moving_flap_has_the_penalty_of_its_largest_deflection():
    """With a ramp to 10 deg the lift of the march is 3 % below that of one surface. The rating was HIGH."""
    condition, settings = vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD), vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runs = [vt.unsteady.time_response(_wing(2, 0.0), condition, settings, n_steps=6,
                                          controls={"flap": lambda t, a=a: a * RAD * min(1.0, 50.0 * t)}) for a in (0.2, 10.0)]
        still = vt.unsteady.time_response(_wing(2, 0.0), condition, settings, n_steps=6)
        one = vt.unsteady.time_response(_wing(1, 0.0), condition, settings, n_steps=6, controls={"flap": lambda t: 10.0 * RAD})
    small, large = (run.trust for run in runs)
    held = _solve(_wing(2, 10.0)).totals.trust.factors["joint_slit"]
    assert large.factors["joint_slit"] == pytest.approx(held, rel=1e-6) and large.rating == "LOW"
    assert any("largest deflection of the history" in note for note in runs[1].trust_notes)
    assert small.factors.get("joint_slit", 0.0) < 0.05 and small.rating == still.trust.rating == "HIGH"
    assert not any("Open slit" in note for note in runs[0].trust_notes)
    assert "joint_slit" not in still.trust.factors and "joint_slit" not in one.trust.factors


@pytest.mark.usefixtures("open_slit")
def test_the_slits_of_moved_trailing_edges():
    lattice = _solve(_wing(2, 5.0)).details["lattice"]
    slits = _joint_slits(lattice, lattice.te_left, lattice.te_right)
    stored = lattice.geom_cache["flap_field"]["slits"]
    assert not any(slit.over for slit in stored)
    assert [slit[:4] for slit in slits] == [slit[:4] for slit in stored] and len(slits) == 2
    for slit, other in zip(slits, stored):
        assert slit[4] == pytest.approx(other[4], rel=1e-12)
        # The flap has a chord of 0.25 m.
        assert slit[4] * min(lattice.width[slit[0]], lattice.width[slit[2]]) == pytest.approx(0.5 * math.sin(2.5 * RAD), rel=1e-9)
    assert _joint_slits(_solve(_wing(1, 5.0)).details["lattice"], lattice.te_left, lattice.te_right) == []


@pytest.mark.usefixtures("open_slit")
def test_the_history_check_leaves_out_the_strips_at_all_slits():
    lattice = _solve(_wing(2, 5.0, offset=1e-4)).details["lattice"]
    np.testing.assert_array_equal(derivatives._history_slit_strips(lattice), [0, 23, 24, 47])
