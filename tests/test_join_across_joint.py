# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The sealed edge of a control continues across a joint of two surfaces.

At a side edge of a control the deflection changes linearly over a join of
0.2 chord. At a joint of two surfaces the join stopped, so a control that ends
there opened a slit between the two trailing edges. The lift was too low and
the induced drag too high, and more strips made it worse. Now each surface has
its half of the join, as at an edge inside one surface.

The checks:

* with the same strips, a wing in parts has the lattice, the loads, the hinge
  moments, the derivatives and the time histories of the wing as one surface,
  to round-off: flaps, ailerons, two controls, sweep, taper, dihedral, camber,
  narrow and wide strips, a short part, gap strips beside the joint,
* two controls with different hinge fractions, meeting at the joint or one
  clean strip apart, give the near-field lift of the circulation and the loads
  of one surface,
* with other strips it agrees with one surface for 0.1 to 20 deg and does not
  drift with more strips, also at a joint that is slightly off,
* one control that goes on across a joint keeps every bit, and so do all
  lattices without a control at a joint,
* at a joint of three surfaces the control holds its edge,
* the GPU gives the loads of the CPU, and the gradients agree with differences.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.hinge import hinge_moments
from ventorum.aero.system import freestream_direction, lift_direction
from ventorum.geometry import lattice as L
from ventorum.geometry import lattice_cache
from ventorum.geometry.controls import ControlJoinField, JoinEnd

RAD = math.pi / 180.0


def _control(name, deflection, start=0.0, end=1.0, hinge=0.75, symmetric=True):
    return vt.ControlSurface(name, start, end, hinge_x_c=hinge, deflection=deflection * RAD, symmetric=symmetric)


def _wing(parts, inner=(), outer=(), *, inner_span=2.0, outer_span=2.0, strips=(10, 10), taper=1.0, sweep=0.0, dihedral=0.0,
          shape=None, outer_shape=None, offset=0.0, spacing="uniform"):
    """Return a wing with a root chord of 1 m, in parts that meet at *inner_span*, or as one surface.

    *inner* and *outer* give the controls of the two parts as the arguments
    of :func:`_control` with the span fractions of the part. The angles are
    in degrees. *offset* [m] moves the outer parts normal to the wing.
    *outer_shape* is another section for the outer parts of a wing in parts,
    or "none" for a section without a shape.
    """
    semi_span, slope, angle = inner_span + outer_span, math.tan(sweep * RAD), dihedral * RAD
    middle = 1.0 + (taper - 1.0) * inner_span / semi_span
    joint = inner_span / semi_span

    def section(at, chord, span, shape=shape):
        return vt.WingSection(at, chord, x_le=span * slope, shape=shape)

    def controls(items, start, stop):
        return [_control(name, deflection, start + (stop - start) * first, start + (stop - start) * last, *rest)
                for name, deflection, first, last, *rest in items]

    area = {"S_ref": semi_span * (1.0 + taper), "b_ref": 2.0 * semi_span, "c_ref": 1.0}
    second = None if outer_shape == "none" else outer_shape or shape
    if parts == 1:
        wing = vt.LiftingSurface("wing", semi_span=semi_span, dihedral=angle, spacing=spacing, n_panels=sum(strips),
                                 sections=[section(0.0, 1.0, 0.0), section(joint, middle, inner_span), section(1.0, taper, semi_span)],
                                 controls=controls(inner, 0.0, joint) + controls(outer, joint, 1.0))
        return vt.Aircraft(surfaces=[wing], **area)
    root = vt.LiftingSurface("inner", semi_span=inner_span, dihedral=angle, spacing=spacing, n_panels=strips[0],
                             sections=[section(0.0, 1.0, 0.0), section(1.0, middle, inner_span)], controls=controls(inner, 0.0, 1.0))
    at = np.array([inner_span * slope, inner_span * math.cos(angle) - offset * math.sin(angle),
                   inner_span * math.sin(angle) + offset * math.cos(angle)])
    tip = vt.LiftingSurface("outer", semi_span=outer_span, dihedral=angle, spacing=spacing, n_panels=strips[1], is_symmetric=False,
                            position=at, sections=[section(0.0, middle, 0.0, second), section(1.0, taper, outer_span, second)],
                            controls=controls(outer, 0.0, 1.0))
    return vt.Aircraft(surfaces=[root, tip, tip.mirrored()], **area)


FLAP = [("flap", 8.0, 0.0, 1.0)]
#: Arguments of :func:`_wing`: the wing in parts and as one surface have the same strips and the same chord grids.
SAME = {
    "flap": dict(inner=FLAP),
    "flap up": dict(inner=[("flap", -12.0, 0.0, 1.0)]),
    "aileron": dict(inner=[("aileron", 10.0, 0.3, 1.0, 0.7, False)]),
    "aileron on the outer part": dict(outer=[("aileron", 10.0, 0.0, 0.8, 0.7, False)]),
    "flap and aileron": dict(inner=[("flap", 15.0, 0.2, 1.0)], outer=[("aileron", -6.0, 0.0, 0.7, 0.75, False)]),
    "taper, sweep and dihedral": dict(inner=FLAP, taper=0.5, sweep=25.0, dihedral=4.0),
    "camber": dict(inner=FLAP, shape="2412"),
    "narrow strips": dict(inner=FLAP, strips=(40, 40)),
    "wide strips": dict(inner=FLAP, strips=(4, 4)),
    # The join has a length of 0.1 m on each side of the joint. A part of 0.08 m limits it.
    "short outer part": dict(inner=FLAP, inner_span=2.0, outer_span=0.08, strips=(100, 4)),
    "short inner part": dict(outer=FLAP, inner_span=0.08, outer_span=2.0, strips=(4, 100)),
    # The aileron starts 0.2 m behind the joint, and one or two strips between the controls are in the joins of both.
    "gap strip and two hinges": dict(inner=[("flap", 9.0, 0.0, 1.0, 0.75)], outer=[("aileron", -6.0, 0.1, 1.0, 0.6)]),
    "two gap strips and two hinges": dict(inner=[("flap", 9.0, 0.0, 1.0, 0.75)], outer=[("aileron", -6.0, 0.1, 1.0, 0.6)], strips=(20, 20)),
    # The aileron of 0.15 m limits its half of the join to 0.075 m, and then also the half on the other surface.
    "short outer part with an aileron": dict(inner=[("flap", 8.0, 0.4, 1.0)], outer=[("aileron", -7.0, 0.0, 1.0, 0.75, False)],
                                             inner_span=1.5, outer_span=0.15, strips=(50, 5)),
}


def _settings(n_chord=5):
    return vt.SolverSettings(solver_type="vlm", n_panels=20, n_chord=n_chord)


def _solve(aircraft, n_chord=5, settings=None, **condition):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.analyze(aircraft, vt.FlightCondition(**{"V_inf": 30.0, "alpha": 4.0 * RAD, **condition}), settings or _settings(n_chord))


def _by_span(result):
    """Return the strips from the left tip to the right tip, and the panels in this order."""
    lattice = result.details["lattice"]
    order = np.argsort(lattice.qc_mid[:, 1], kind="stable")
    return order, (order[:, None] * lattice.n_chord + np.arange(lattice.n_chord)).ravel()


@pytest.mark.parametrize("condition", [{}, {"beta": 0.08, "p": 0.3}, {"h": 1.0}])
@pytest.mark.parametrize("name", SAME)
def test_a_wing_in_parts_equals_one_surface(name, condition):
    """With the same strips all arrays agree to round-off. With the slit the lift was up to 15 % too low."""
    parts, one = (_solve(_wing(k, **SAME[name]), **condition) for k in (2, 1))
    (strips, panels), (strips_1, panels_1) = _by_span(parts), _by_span(one)
    a, b = parts.details["lattice"], one.details["lattice"]
    for field in ("a", "b", "cp", "normal_bc", "a_te", "b_te", "a_kink", "b_kink"):
        np.testing.assert_allclose(getattr(a, field)[panels], getattr(b, field)[panels_1], atol=1e-13, err_msg=field)
    force, expected = parts.details["loads"].strip_force[strips], one.details["loads"].strip_force[strips_1]
    np.testing.assert_allclose(force, expected, atol=1e-10 * np.max(np.abs(expected)))
    for key in ("CL", "CDi", "CDi_nearfield", "Cm", "CY", "Cl", "Cn"):
        assert getattr(parts.totals, key) == pytest.approx(getattr(one.totals, key), rel=1e-9, abs=1e-12), key
    assert "joint_slit" not in parts.totals.trust.factors
    assert not any("slit" in text for text in parts.totals.trust.warnings)
    for own, other in zip(hinge_moments(parts), hinge_moments(one)):
        assert own.H == pytest.approx(other.H, rel=1e-9, abs=1e-10)


def _assert_same_loads(parts, one, axis):
    """Compare the forces of the strips in their order along the axis *axis*."""
    force, expected = (r.details["loads"].strip_force[np.argsort(r.details["lattice"].qc_mid[:, axis])] for r in (parts, one))
    np.testing.assert_allclose(force, expected, atol=1e-10 * np.max(np.abs(expected)))
    assert parts.totals.CDi == pytest.approx(one.totals.CDi, rel=1e-9)
    assert "joint_slit" not in parts.totals.trust.factors


def test_a_short_part_between_two_controls():
    """The two joins share the length of the middle part, as in a gap of 0.16 m between two controls of one surface."""
    ends = [vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)]
    right = {"is_symmetric": False, "spacing": "uniform", "sections": ends}
    flap, aileron = ("flap", 12.0), ("aileron", -7.0)
    inner = vt.LiftingSurface("inner", semi_span=1.2, sections=ends, spacing="uniform", n_panels=30, controls=[_control(*flap)])
    middle = vt.LiftingSurface("middle", semi_span=0.16, n_panels=4, position=np.array([0.0, 1.2, 0.0]), **right)
    outer = vt.LiftingSurface("outer", semi_span=0.64, n_panels=16, position=np.array([0.0, 1.36, 0.0]), controls=[_control(*aileron)], **right)
    one = vt.LiftingSurface("one", semi_span=2.0, sections=ends, spacing="uniform", n_panels=50,
                            controls=[_control(*flap, 0.0, 0.6), _control(*aileron, 0.68, 1.0)])
    area = {"S_ref": 4.0, "b_ref": 4.0, "c_ref": 1.0}
    parts = vt.Aircraft(surfaces=[inner, middle, middle.mirrored(), outer, outer.mirrored()], **area)
    _assert_same_loads(_solve(parts, 3), _solve(vt.Aircraft(surfaces=[one], **area), 3), 1)


def test_two_halves_with_an_aileron_from_the_root():
    """The deflection goes from one sign to the other across the joint, as at the root of a symmetric surface."""
    aileron = _control("aileron", 9.0, 0.0, 0.6, 0.7, False)
    options = dict(semi_span=2.0, sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.6)], spacing="uniform", n_panels=16)
    half = vt.LiftingSurface("half", is_symmetric=False, controls=[aileron], **options)
    area = {"S_ref": 3.2, "b_ref": 4.0, "c_ref": 1.0}
    parts, one = (_solve(vt.Aircraft(surfaces=surfaces, **area)) for surfaces in (
        [half, half.mirrored()], [vt.LiftingSurface("one", controls=[aileron], **options)]))
    _assert_same_loads(parts, one, 1)
    assert abs(one.totals.Cl) > 0.01 and parts.totals.Cl == pytest.approx(one.totals.Cl, rel=1e-10)


@pytest.mark.parametrize("lower", [None, 6.0])
def test_two_roots_at_one_joint(lower):
    """An upper and a lower fin from one root. Their strips run in opposite directions, so the sign of a deflection changes."""
    ends = {"sections": [vt.WingSection(0.0, 1.0, x_le=0.0), vt.WingSection(1.0, 1.0, x_le=0.0)], "is_symmetric": False,
            "spacing": "uniform"}
    fins = [vt.LiftingSurface("up", semi_span=1.5, dihedral=0.5 * math.pi, n_panels=10, controls=[_control("rudder", 10.0)], **ends),
            vt.LiftingSurface("down", semi_span=1.5, dihedral=-0.5 * math.pi, n_panels=10,
                              controls=[] if lower is None else [_control("lower rudder", -lower, 0.0, 0.8)], **ends)]
    one = vt.LiftingSurface("one", semi_span=3.0, dihedral=0.5 * math.pi, n_panels=20, position=np.array([0.0, 0.0, -1.5]),
                            controls=([] if lower is None else [_control("lower rudder", lower, 0.1, 0.5)]) + [_control("rudder", 10.0, 0.5, 1.0)], **ends)
    area = {"S_ref": 3.0, "b_ref": 3.0, "c_ref": 1.0}
    parts, single = (_solve(vt.Aircraft(surfaces=surfaces, **area), alpha=0.0, beta=0.05) for surfaces in (fins, [one]))
    assert parts.details["lattice"].geom_cache["flap_field"]["slits"] == []
    _assert_same_loads(parts, single, 2)


@pytest.mark.parametrize("spacing, strips", [
    ("auto", (12, 12)), ("auto", (24, 24)), ("auto", (40, 40)), ("uniform", (8, 40)), ("uniform", (40, 8))])
def test_other_strips_give_the_loads_of_one_surface(spacing, strips):
    """Compare the change of the loads with the flap with that of one surface that has 40 even strips on each part.

    With the slit the change of the lift was 3 % to 22 % too small, and more so with more strips. A step of the
    strip width at the joint has an error of its own, 3 % here. It does not depend on the deflection.
    """
    ratios = []
    for deflection in (0.1, 5.0, 20.0, -5.0):
        loads = np.array([[(t := _solve(_wing(k, inner=[("flap", d, 0.0, 1.0)], spacing=sp, strips=n), 4).totals).CL, t.CDi]
                          for d in (deflection, 0.0) for k, sp, n in ((2, spacing, strips), (1, "uniform", (40, 40)))])
        ratios.append((loads[0] - loads[2]) / (loads[1] - loads[3]))
    np.testing.assert_allclose(ratios, 1.0, atol=0.005 if spacing == "auto" else 0.05)
    np.testing.assert_allclose(ratios, np.tile(ratios[0], (4, 1)), rtol=0.006)


@pytest.mark.parametrize("offset", [1e-6, 1e-4, 1e-3])
def test_a_joint_that_is_slightly_off(offset):
    exact, moved = (_solve(_wing(2, inner=FLAP, sweep=20.0, taper=0.6, dihedral=3.0, offset=z)) for z in (0.0, offset))
    for key in ("CL", "CDi", "CDi_nearfield", "Cm"):
        assert getattr(moved.totals, key) == pytest.approx(getattr(exact.totals, key), rel=2e-3), key
    assert "joint_slit" not in moved.totals.trust.factors
    assert not any("slit" in text for text in moved.totals.trust.warnings)


@pytest.mark.parametrize("offset, continues", [(0.03, True), (0.3, False)])
def test_the_join_continues_where_the_lattice_joins_the_edges(offset, continues):
    """Strips of 0.2 m join over a gap of 0.03 m. The rule does not depend on the other joints of the aircraft."""
    aircraft = _wing(2, inner=FLAP, offset=offset)
    lattice = _solve(aircraft).details["lattice"]
    assert np.count_nonzero(lattice.strip_joint >= 0) == (4 if continues else 0)
    angle = lattice.geom_cache["flap_field"]["angle"]
    assert angle[19, 1] == pytest.approx((4.0 if continues else 8.0) * RAD)
    assert np.any(angle[20:] != 0.0) == continues


@pytest.mark.parametrize("offset, move, continues", [(0.3, -0.3, True), (0.0, 0.3, False)])
def test_the_join_follows_the_node_displacements(offset, move, continues):
    """Node displacements can close a joint or open it. The lattice joins the moved edges, and so does the control."""
    aircraft, shift = _wing(2, inner=FLAP, offset=offset), np.tile([0.0, 0.0, move], (11, 1))
    for surface in aircraft.surfaces[1:]:
        surface.node_displacements = vt.NodeDisplacements(le=shift, te=shift.copy())
    result = _solve(aircraft)
    angle = result.details["lattice"].geom_cache["flap_field"]["angle"]
    assert angle[19, 1] == pytest.approx((4.0 if continues else 8.0) * RAD)
    assert np.any(angle[20:] != 0.0) == continues
    if continues:
        _assert_same_loads(result, _solve(_wing(2, inner=FLAP)), 1)


def test_two_hinges_at_a_joint():
    """The nodes of the join use the mean of the two hinge fractions, as at an edge between two controls of one surface."""
    options = dict(inner=[("flap", 10.0, 0.0, 1.0, 0.75)], outer=[("aileron", 10.0, 0.0, 1.0, 0.6)], strips=(20, 20))
    parts, one = (_solve(_wing(k, **options), 8) for k in (2, 1))
    field = parts.details["lattice"].geom_cache["flap_field"]
    assert field["slits"] == []
    np.testing.assert_allclose(field["edge_hinge"][[39, 40], [1, 0]], 0.675)
    assert sum("sealed by a transition strip" in text for text in parts.totals.trust.warnings) == 3
    # One surface has the two hinge rows on all its strips.
    assert parts.totals.CL == pytest.approx(one.totals.CL, rel=5e-3)
    assert parts.totals.CDi == pytest.approx(one.totals.CDi, rel=5e-3)


@pytest.mark.parametrize("deflections", [(0.0, 0.0), (10.0, -5.0)])
@pytest.mark.parametrize("n_chord", [6, 10, 16])
@pytest.mark.parametrize("hinges", [(0.70, 0.75), (0.75, 0.80), (0.65, 0.75)])
@pytest.mark.parametrize("shape", ["2412", "4412"])
def test_two_hinges_on_a_cambered_section(shape, hinges, n_chord, deflections):
    """Away from the joint each control keeps its chord rows, so its legs coincide with those of the clean strip.

    The mean hinge of the joint was a row of the whole control. It moved the rows at the other end of the control,
    and the near-field lift there was far off the lift of the circulation, also without a deflection.
    """
    flap, aileron = deflections
    options = dict(inner=[("flap", flap, 0.2, 1.0, hinges[0])], outer=[("aileron", aileron, 0.0, 0.8, hinges[1], False)], shape=shape)
    parts, one = (_solve(_wing(k, **options), n_chord) for k in (2, 1))
    assert _lift_over_circulation(parts) == pytest.approx(1.0, abs=3e-3)
    # On coarse chord grids one surface with the hinges 0.65 and 0.75 has an error of its own at these two hinge lines.
    if hinges[0] != 0.65 or n_chord == 16:
        _assert_same_loads(parts, one, 1)
        for key in ("CL", "Cm"):
            assert getattr(parts.totals, key) == pytest.approx(getattr(one.totals, key), rel=1e-9, abs=1e-12), key


@pytest.mark.parametrize("hinges, shape", [((0.70, 0.75), None), ((0.75, 0.60), "2412")])
@pytest.mark.parametrize("gap", [0.005, 0.01, 0.02, 0.03, 0.04])
@pytest.mark.parametrize("side", ["inner", "outer"])
def test_one_clean_strip_beside_the_joint(side, gap, hinges, shape):
    """Each edge of the strip takes the hinge of the control on its side, as for a gap strip inside one surface.

    The strip had one hinge at both edges, so one edge was an open slit. The lift was far off, with no penalty
    in most cases.
    """
    span = 20 * gap  # strips as wide as the gap: both models have the same strips
    ends = (1.0 - gap / span, 0.0) if side == "inner" else (1.0, gap / span)
    options = dict(inner=[("flap", 10.0, 0.2, ends[0], hinges[0])], outer=[("aileron", -5.0, ends[1], 0.8, hinges[1], False)],
                   inner_span=span, outer_span=span, strips=(20, 20), shape=shape)
    parts, one = (_solve(_wing(k, **options), 16) for k in (2, 1))
    field = parts.details["lattice"].geom_cache["flap_field"]
    assert field["slits"] == []
    assert "joint_slit" not in parts.totals.trust.factors
    assert not any("open slit" in text for text in parts.totals.trust.warnings)
    # The strip in the gap on each half: the hinge of the flap on the flap side, that of the aileron on the other.
    y = parts.details["lattice"].qc_mid[:, 1]
    low = span - gap if side == "inner" else span
    strips = np.flatnonzero((np.abs(y) > low) & (np.abs(y) < low + gap))
    assert strips.size == 2
    np.testing.assert_allclose(field["edge_hinge"][strips], np.where(y[strips, None] > 0.0, hinges, hinges[::-1]))
    # Round-off decides which control gives the gap strip its chord row, also inside one surface.
    for key, rel in (("CL", 5e-3), ("CDi", 5e-3), ("Cm", 1e-2)):
        assert getattr(parts.totals, key) == pytest.approx(getattr(one.totals, key), rel=rel), key
    assert _lift_over_circulation(parts) == pytest.approx(_lift_over_circulation(one), abs=5e-3)


def test_a_gap_that_closes_on_the_mesh_is_rated():
    """A gap below a quarter of the strip width closes. With two hinge fractions the deflected surfaces stay open there."""
    result = _solve(_wing(2, inner=[("flap", 10.0, 0.2, 1.0, 0.75)], outer=[("aileron", -5.0, 0.01, 0.8, 0.6, False)]), 8)
    assert result.details["lattice"].geom_cache["flap_field"]["slits"]
    assert result.totals.trust.factors["joint_slit"] > 0.0
    assert any("is an open slit" in text for text in result.totals.trust.warnings)


def test_one_gap_strip_gets_the_note_of_the_seal():
    """One clean strip between two controls with other hinge fractions is a transition strip, as inside one surface."""
    result = _solve(_wing(2, inner=[("flap", 10.0, 0.2, 1.0, 0.75)], outer=[("aileron", -5.0, 0.1, 0.8, 0.6, False)]), 8)
    assert not result.details["lattice"].geom_cache["flap_field"]["slits"]
    assert sum("is sealed by a transition strip" in text for text in result.totals.trust.warnings) == 2


# ---------------------------------------------------------------------------
# What does not change
# ---------------------------------------------------------------------------

@pytest.fixture
def without_joins(monkeypatch):
    """Return a function that solves a case without the joins across the joints."""
    def solve(aircraft, **options):
        with monkeypatch.context() as patch:
            patch.setattr(L, "_joins_across_joints", lambda surfaces, *args: ([(None, None)] * len(surfaces), {}, [[] for _ in surfaces]))
            lattice_cache.clear()
            result = _solve(aircraft, **options)
        lattice_cache.clear()
        return result

    return solve


def _keeps_its_bits():
    half = vt.LiftingSurface("half", semi_span=1.5, is_symmetric=False, dihedral=0.6, controls=[_control("ruddervator", 9.0, 0.0, 0.9)])
    return {
        "one control across the joint": _wing(2, inner=FLAP, outer=FLAP, sweep=20.0),
        "a control inside the inner part": _wing(2, inner=[("flap", 9.0, 0.1, 0.95)]),
        "two controls inside their parts": _wing(2, inner=[("flap", 9.0, 0.1, 0.9)], outer=[("aileron", 5.0, 0.2, 0.9, 0.7, False)]),
        "no control": _wing(2),
        "halves of a tail": vt.Aircraft(surfaces=[half, half.mirrored()]),
        "one surface": _wing(1, inner=[("flap", 9.0, 0.1, 1.0)]),
    }


@pytest.mark.parametrize("name", _keeps_its_bits())
def test_other_lattices_keep_every_bit(name, without_joins):
    aircraft = _keeps_its_bits()[name]
    got, expected = _solve(aircraft, beta=0.05), without_joins(aircraft, beta=0.05)
    assert got.details["loads"].strip_force.tobytes() == expected.details["loads"].strip_force.tobytes()
    for field in ("a", "b", "cp", "normal_bc", "a_te", "b_te"):
        assert getattr(got.details["lattice"], field).tobytes() == getattr(expected.details["lattice"], field).tobytes(), field


@pytest.mark.parametrize("shape, limit", [(None, 1e-5), ("2412", 1e-4)])
def test_a_flap_without_a_deflection_changes_the_loads_very_little(shape, limit, without_joins):
    """The strips of the other surface in the join get the hinge row and the hinge node, also at zero deflection."""
    aircraft = _wing(2, inner=[("flap", 0.0, 0.0, 1.0)], shape=shape)
    got, before = _solve(aircraft).totals, without_joins(aircraft).totals
    for key in ("CL", "CDi", "Cm"):
        assert getattr(got, key) == pytest.approx(getattr(before, key), rel=limit), key


def test_the_loads_are_continuous_at_zero_deflection():
    lift = [_solve(_wing(2, inner=[("flap", d, 0.0, 1.0)], shape="2412")).totals.CL for d in (-1e-6, 0.0, 1e-6)]
    assert lift[1] == pytest.approx(0.5 * (lift[0] + lift[2]), rel=1e-9)


def _with_two_winglets(deflection):
    """Return a wing with a flap up to its tip at 3 m and two winglets there, up and down."""
    wing = vt.LiftingSurface("wing", semi_span=3.0, controls=[_control("flap", deflection, 0.5, 1.0)])
    winglets = [vt.LiftingSurface(name, semi_span=0.8, is_symmetric=False, position=np.array([0.0, 3.0, 0.0]), dihedral=angle * RAD)
                for name, angle in (("up", 75.0), ("down", -75.0))]
    return vt.Aircraft(surfaces=[wing, *winglets, *(w.mirrored() for w in winglets)])


def test_a_joint_of_three_surfaces_holds_the_edge():
    """The flap goes back to the undeflected edge there, and the winglets do not turn (see also test_control_at_inner_joint.py)."""
    result = _solve(_with_two_winglets(10.0))
    lattice = result.details["lattice"]
    field, last = lattice.geom_cache["flap_field"], lattice.surfaces[0].strips.stop - 1
    assert field["angle"][last, 1] == 0.0 and not np.any(field["angle"][last + 1:])
    # The flow condition of the strip keeps the full angle.
    assert field["strip_angle"][last] == pytest.approx(10.0 * RAD) and 0.0 < field["point"]["angle"][last] < 9.0 * RAD
    assert not field["slits"] and "joint_slit" not in result.totals.trust.factors


@pytest.mark.parametrize("offset, continues", [(0.0, False), (0.3, False), (0.7, True)])
def test_a_third_edge_near_the_joint(offset, continues):
    """A third surface edge at the joint stops the join. One farther away does not.

    Two fins stand beside the joints of a wing in two parts. Their roots are *offset* strip widths outboard.
    A fin does not follow the flap. So the flap holds its edge there, and the three edges stay together. With the
    full angle of 8 deg the edge of the flap would be 35 mm below the two others.
    """
    aircraft = _wing(2, inner=FLAP)  # strips of 0.2 m
    fin = vt.LiftingSurface("fin", semi_span=0.4, dihedral=0.5 * math.pi, is_symmetric=False, n_panels=4, spacing="uniform",
                            position=np.array([0.0, 2.0 + 0.2 * offset, 0.0]),
                            sections=[vt.WingSection(0.0, 1.0, x_le=0.0), vt.WingSection(1.0, 1.0, x_le=0.0)])
    aircraft.surfaces += [fin, fin.mirrored()]
    lattice = _solve(aircraft).details["lattice"]
    angle = lattice.geom_cache["flap_field"]["angle"]
    inner, expected = lattice.surfaces[0].strips, (4.0 if continues else 0.0) * RAD
    assert angle[inner.start, 0] == pytest.approx(expected) and angle[inner.stop - 1, 1] == pytest.approx(expected)
    # The flow condition of the strip at the joint keeps the full angle, unless the join spreads it over both sides.
    flow = lattice.geom_cache["flap_field"]["strip_angle"][inner.stop - 1]
    assert flow == pytest.approx((7.0 if continues else 8.0) * RAD)


def test_a_moving_flap_at_a_joint_of_three_surfaces():
    condition, moves = vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD), {"flap": lambda t: 10.0 * RAD * min(1.0, 50.0 * t)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        moved = vt.unsteady.time_response(_with_two_winglets(0.0), condition, _panels(12), n_steps=3, controls=moves)
    assert "joint_slit" not in moved.trust.factors and not any("slit" in note for note in moved.trust_notes)


def _tip_at_a_fold(cant, deflection):
    """Return a wing with a flap up to its tip at 3 m and a tip part of 1 m, with a fold of *cant* [deg] between them."""
    ends = [vt.WingSection(0.0, 1.0, x_le=0.0), vt.WingSection(1.0, 1.0, x_le=0.0)]
    wing = vt.LiftingSurface("wing", semi_span=3.0, sections=ends, controls=[_control("flap", deflection, 0.5, 1.0)])
    tip = vt.LiftingSurface("tip", semi_span=1.0, sections=ends, is_symmetric=False, dihedral=cant * RAD, position=np.array([0.0, 3.0, 0.0]))
    return vt.Aircraft(surfaces=[wing, tip, tip.mirrored()], S_ref=8.0, b_ref=8.0, c_ref=1.0)


def _one_with_a_break(cant, deflection):
    """Return the wing of :func:`_tip_at_a_fold` as one surface."""
    span = 3.0 + math.cos(cant * RAD)
    sections = [vt.WingSection(at, 1.0, x_le=0.0, z_le=z) for at, z in ((0.0, 0.0), (3.0 / span, 0.0), (1.0, math.sin(cant * RAD)))]
    wing = vt.LiftingSurface("one", semi_span=span, sections=sections, controls=[_control("flap", deflection, 1.5 / span, 3.0 / span)])
    return vt.Aircraft(surfaces=[wing], S_ref=8.0, b_ref=8.0, c_ref=1.0)


def _panels(count):
    return vt.SolverSettings(solver_type="vlm", n_panels=count, n_chord=5)


@pytest.mark.parametrize("cant", [15.0, 50.0])
def test_a_flap_up_to_a_fold(cant, without_joins):
    """The join also continues at a fold, as at a break inside one surface. The strips of the two meshes are different."""
    drag = [[r.totals.CDi for r in (_solve(_tip_at_a_fold(cant, d)), without_joins(_tip_at_a_fold(cant, d)),
                                    _solve(_one_with_a_break(cant, d), settings=_panels(40)))] for d in (10.0, 0.0)]
    closed, slit, expected = np.subtract(*drag)
    assert closed == pytest.approx(expected, rel=0.01)
    assert slit > 1.1 * expected


def test_a_flap_up_to_a_winglet_converges(without_joins):
    """With the slit the change of the lift with the flap fell by 7 % from 16 to 32 strips, and the drag was too high."""
    change = np.array([[np.subtract(*([(t := solve(_tip_at_a_fold(80.0, d), settings=_panels(count)).totals).CL, t.CDi] for d in (6.0, 0.0)))
                        for count in (16, 32)] for solve in (_solve, without_joins)])
    np.testing.assert_allclose(change[0, 1], change[0, 0], rtol=0.01)
    assert change[1, 1, 0] < 0.95 * change[1, 0, 0]
    assert change[1, 1, 1] > 1.15 * change[0, 1, 1]
    assert _solve(_tip_at_a_fold(80.0, 6.0)).details["lattice"].geom_cache["flap_field"]["slits"] == []


# ---------------------------------------------------------------------------
# The deflection field
# ---------------------------------------------------------------------------

def test_the_two_halves_of_a_join_meet():
    """Both surfaces have the mean deflection at the joint and the same slope. The limits of the length are the same."""
    left, right = _control("left", 10.0, 0.5, 1.0), _control("right", -4.0, 0.0, 0.3)

    def field(control, span, ends=(None, None)):
        return ControlJoinField([control], "plain", lambda eta: 1.0, lambda eta: span, ends=ends)

    room = field(left, 2.0).end_room(1, False), field(right, 1.0).end_room(0, False)
    inner = field(left, 2.0, (None, JoinEnd(right, 1.0, room[1])))
    outer = field(right, 1.0, (JoinEnd(left, 1.0, room[0]), None))

    def angle(surface, eta):
        return sum(f * c.deflection for c, f in surface.at(eta)[0]) / RAD

    assert angle(inner, 1.0) == pytest.approx(3.0) and angle(outer, 0.0) == pytest.approx(3.0)
    # The join has the length of 0.2 m: half of it on each surface.
    assert angle(inner, 1.0 - 0.05 / 2.0) == pytest.approx(3.0 + 3.5) and angle(outer, 0.05) == pytest.approx(3.0 - 3.5)
    assert angle(inner, 1.0 - 0.11 / 2.0) == 10.0 and angle(outer, 0.11) == -4.0
    # A control of 0.1 m limits the join to half of its length on each side.
    right.eta_end = 0.1
    assert field(right, 1.0).end_room(0, False) == pytest.approx(0.05)


@pytest.mark.parametrize("side", [1, -1])
def test_a_neighbour_on_one_side_only(side):
    """A symmetric surface with another surface at one tip has no mirror symmetry when a control ends there."""
    ends = [vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)]
    inner = vt.LiftingSurface("inner", semi_span=2.0, sections=ends, spacing="uniform", n_panels=10)
    outer = vt.LiftingSurface("outer", semi_span=2.0, sections=ends, spacing="uniform", n_panels=10, is_symmetric=False,
                              position=np.array([0.0, 2.0, 0.0]), controls=[_control("flap", 10.0)])
    aircraft = vt.Aircraft(surfaces=[inner, outer if side > 0 else outer.mirrored()], S_ref=6.0, b_ref=6.0, c_ref=1.0)
    folded, full = (_solve(aircraft, settings=vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=4, use_symmetry=flag)) for flag in (True, False))
    assert np.all(folded.details["lattice"].panel_mirror == -1)
    assert folded.totals.CL == pytest.approx(full.totals.CL, rel=1e-12)
    assert np.sign(folded.totals.Cl) == -side
    angle = folded.details["lattice"].geom_cache["flap_field"]["angle"]
    tip = (19, 1) if side > 0 else (0, 0)
    assert angle[tip] == pytest.approx(5.0 * RAD) and np.count_nonzero(angle[:20]) == 1


# ---------------------------------------------------------------------------
# Other paths
# ---------------------------------------------------------------------------

def _lift_over_circulation(result):
    """Return the near-field lift over the lift of the circulation of the strips [-]."""
    lattice, condition = result.details["lattice"], result.condition
    wind, lift = freestream_direction(condition.alpha, condition.beta), lift_direction(condition.alpha)
    gamma = np.asarray(result.details["gamma"]).reshape(lattice.n_strips, -1).sum(axis=1)
    bound = condition.rho * condition.V_inf * np.cross(wind, lattice.te_right - lattice.te_left) * gamma[:, None]
    return float(np.sum(result.details["loads"].strip_force @ lift) / np.sum(bound @ lift))


@pytest.mark.parametrize("deflection", [0.0, 8.0])
@pytest.mark.parametrize("hinge, n_chord", [(0.6, 4), (0.7, 6), (0.75, 6), (0.8, 14)])
@pytest.mark.parametrize("shapes", [("4412", "0012"), ("0012", "4412"), ("4412", "none"), (None, "4412")])
@pytest.mark.parametrize("offset", [0.0, 2e-4])
def test_a_cambered_and_a_flat_strip_in_a_join(shapes, hinge, n_chord, deflection, offset):
    """Both strips divide their common leg line in the same way, so the forces between them cancel.

    With one straight leg per row on the flat strip, the middle of a leg can be close to the end of an inclined bound
    vortex of the cambered strip. The lift then had an error of -0.7 to +3.3 %.
    """
    inner = [("flap", deflection, 0.0, 1.0, hinge)]
    result = _solve(_wing(2, inner=inner, shape=shapes[0], outer_shape=shapes[1], offset=offset), n_chord)
    assert _lift_over_circulation(result) == pytest.approx(1.0, abs=2e-3)


@pytest.fixture
def float64_gradients():
    pytest.importorskip("torch")
    before = gpu._precision
    gpu.set_precision("float64")
    yield
    gpu.set_precision(before)


def _gradients(aircraft, wrt, outputs=("CL", "CDi", "Cm")):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = vt.gradients(aircraft, vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD), _settings(4), outputs=outputs, wrt=wrt)
    assert got.forward_mismatch < 1e-11
    return got.jacobian


@pytest.mark.parametrize("deflection", [0.0, 8.0])
def test_the_control_gradients_of_one_surface(deflection, float64_gradients):
    options = dict(inner=[("flap", deflection, 0.0, 1.0)], outer=[("aileron", 0.5 * deflection, 0.0, 0.6)], taper=0.6, sweep=20.0)
    parts, one = (_gradients(_wing(k, **options), ("controls",)) for k in (2, 1))
    for key in parts:
        for name in ("flap", "aileron"):
            np.testing.assert_allclose(parts[key]["controls"][name], one[key]["controls"][name], rtol=1e-8, atol=1e-10, err_msg=f"{key} {name}")


@pytest.mark.parametrize("deflection", [0.0, 6.0])
def test_the_control_gradients_with_two_hinges(deflection, float64_gradients):
    """Compare with central differences. At zero deflection the loads have a slope and no step."""
    step = 1e-3

    def wing(flap, aileron):
        return _wing(2, inner=[("flap", flap, 0.0, 1.0, 0.75)], outer=[("aileron", aileron, 0.0, 1.0, 0.6)], sweep=10.0, strips=(6, 6))

    jacobian = _gradients(wing(deflection, -0.5 * deflection), ("controls",))
    for name, shift in (("flap", (step, 0.0)), ("aileron", (0.0, step))):
        totals = [_solve(wing(deflection + s * shift[0], -0.5 * deflection + s * shift[1]), 4).totals for s in (1.0, -1.0)]
        for key in ("CL", "CDi", "Cm"):
            slope = (getattr(totals[0], key) - getattr(totals[1], key)) / (2.0 * step * RAD)
            assert float(np.ravel(jacobian[key]["controls"][name])[0]) == pytest.approx(slope, rel=1e-6, abs=1e-8), (name, key)


@pytest.mark.parametrize("options", [{}, {"offset": 2e-4}, {"shape": "4412", "outer_shape": "0012"}, {"shape": "0012", "outer_shape": "4412"},
                                     {"shape": "4412", "outer_shape": "none"}])
def test_the_node_gradients(options, float64_gradients):
    from ventorum.core.datatypes import NodeDisplacements

    aircraft = _wing(2, inner=FLAP, outer=[("aileron", -5.0, 0.0, 0.6)], strips=(5, 5), sweep=15.0, **options)
    jacobian, step = _gradients(aircraft, ("nodes",)), 1e-5
    for surface, edge, direction in (("inner", -1, (0.0, 0.0, 1.0)), ("outer", 0, (0.6, 0.0, 0.8)), ("outer", 1, (0.0, 0.0, 1.0))):
        totals = []
        for h in (step, -step):
            moved = aircraft.clone()
            for item in moved.surfaces:
                if item.name == surface:
                    field = np.zeros_like(jacobian["CL"]["nodes"][surface]["le"])
                    field[edge] = h * np.asarray(direction)
                    item.node_displacements = NodeDisplacements(le=field, te=field.copy())
            totals.append(_solve(moved, 4).totals)
        for key in ("CL", "CDi", "Cm"):
            adjoint = sum(float(np.dot(jacobian[key]["nodes"][surface][end][edge], direction)) for end in ("le", "te"))
            assert adjoint == pytest.approx((getattr(totals[0], key) - getattr(totals[1], key)) / (2.0 * step), rel=1e-5, abs=1e-7), (surface, key)


def test_the_unsteady_solvers_equal_one_surface():
    condition, results = vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD), []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in (2, 1):
            aircraft = _wing(k, inner=[("flap", 4.0, 0.0, 1.0)], taper=0.7, strips=(5, 5))
            march = vt.unsteady.time_response(aircraft, condition, _settings(4), n_steps=6, controls={"flap": lambda t: 8.0 * RAD * np.sin(20.0 * t)})
            harmonic = vt.unsteady.dynamic_derivatives(aircraft, condition, _settings(4), k=(0.2,)).derivatives
            results.append(np.concatenate([march.CL, march.CD, march.Cm, *(np.ravel(harmonic[key]) for key in ("CL_alpha", "Cm_alpha", "CL_q", "Cm_q"))]))
            if k == 2:
                assert march.trust.factors.get("joint_slit", 0.0) == 0.0
    np.testing.assert_allclose(results[0], results[1], rtol=1e-8, atol=1e-10)


def _polar():
    """Return a section polar with a soft stall for the viscous coupling."""
    angle = np.radians(np.linspace(-14.0, 18.0, 33))
    return vt.TabulatedAirfoil(alpha=angle, Cl_data=6.0 * angle - 12.0 * angle**3, Cd_data=0.008 + 0.05 * angle**2)


def test_the_viscous_coupling_equals_one_surface():
    from ventorum.viscous.alpha_correction import solve_viscous

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parts, one = (solve_viscous(_wing(k, inner=FLAP), vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD), _settings(4), _polar(), model="vlm").totals
                      for k in (2, 1))
    for key in ("CL", "CD_total", "Cm"):
        assert getattr(parts, key) == pytest.approx(getattr(one, key), rel=1e-7), key


#: Two controls with different hinge fractions, meeting at the joint or one strip apart: the arguments of _wing and the
#: chordwise count. The sections are cambered, so the legs run through the mean line.
TWO_HINGES = {
    "at the joint": (dict(inner=[("flap", 6.0, 0.2, 1.0, 0.70)], outer=[("aileron", -4.0, 0.0, 0.8, 0.75, False)],
                          shape="2412", strips=(5, 5)), 10),
    "one strip apart": (dict(inner=[("flap", 6.0, 0.2, 0.8, 0.75)], outer=[("aileron", -4.0, 0.0, 0.8, 0.60, False)],
                             inner_span=0.2, outer_span=0.2, shape="2412", strips=(5, 5)), 8),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", TWO_HINGES)
def test_two_hinges_in_the_other_solvers(name):
    """The march, the harmonic solver and the viscous coupling give the values of one surface."""
    from ventorum.viscous.alpha_correction import solve_viscous

    options, n_chord = TWO_HINGES[name]
    condition, results = vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD), []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in (2, 1):
            aircraft, settings = _wing(k, **options), _settings(n_chord)
            march = vt.unsteady.time_response(aircraft, condition, settings, n_steps=4,
                                              controls={"flap": lambda t: 8.0 * RAD * np.sin(20.0 * t)})
            harmonic = vt.unsteady.dynamic_derivatives(aircraft, condition, settings, k=(0.2,)).derivatives
            viscous = solve_viscous(aircraft, condition, settings, _polar(), model="vlm").totals
            results.append(np.concatenate([march.CL, march.CD, march.Cm, [viscous.CL, viscous.CD_total, viscous.Cm],
                                           *(np.ravel(harmonic[key]) for key in ("CL_alpha", "Cm_alpha", "CL_q", "Cm_q"))]))
    np.testing.assert_allclose(results[0], results[1], rtol=1e-8, atol=1e-10)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
def test_two_hinges_on_the_gpu(backend):
    """The GPU pipelines give the strip forces of one surface."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    before = gpu.get_device(), gpu._precision, gpu._kernels
    try:
        gpu.set_kernel_backend(backend)
        gpu.set_device("gpu")
        for options, n_chord in TWO_HINGES.values():
            for precision, tolerance in (("float64", 1e-10), ("float32", 2e-3)):
                gpu.set_precision(precision)
                parts, one = (_solve(_wing(k, **options), n_chord, beta=0.05) for k in (2, 1))
                force, expected = (r.details["loads"].strip_force[_by_span(r)[0]] for r in (parts, one))
                np.testing.assert_allclose(force, expected, atol=tolerance * np.max(np.abs(expected)))
    finally:
        gpu.set_device(before[0])
        gpu.set_precision(before[1])
        gpu.set_kernel_backend(before[2])


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
def test_the_gpu_gives_the_loads_of_the_cpu(backend):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    before = gpu.get_device(), gpu._precision, gpu._kernels
    try:
        gpu.set_kernel_backend(backend)
        cases = [SAME[name] for name in ("flap and aileron", "taper, sweep and dihedral", "camber")]
        for options in (*cases, dict(inner=FLAP, shape="4412", outer_shape="0012")):
            aircraft = _wing(2, **options)
            gpu.set_device("cpu")
            force = _solve(aircraft, beta=0.05).details["loads"].strip_force
            gpu.set_device("gpu")
            for precision, tolerance in (("float64", 1e-10), ("float32", 2e-3)):
                gpu.set_precision(precision)
                got = _solve(aircraft, beta=0.05).details["loads"].strip_force
                np.testing.assert_allclose(got, force, atol=tolerance * np.max(np.abs(force)))
    finally:
        gpu.set_device(before[0])
        gpu.set_precision(before[1])
        gpu.set_kernel_backend(before[2])
