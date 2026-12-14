# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Exact-input memo tests for the viscous strip polars."""

from __future__ import annotations

import weakref

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.polar_table import PolarTable
from ventorum.geometry.lattice import build_lattice
from ventorum.viscous import alpha_correction as coupling


def _table(ground=False):
    alpha = np.linspace(-10.0, 15.0, 26)
    shape = (2, 2, 2, len(alpha)) if ground else (2, 2, len(alpha))
    cl = np.broadcast_to(2.0 * np.pi * np.radians(alpha), shape).copy()
    return PolarTable(Re=np.array([1e5, 1e7]), flap_deg=np.array([0.0, 10.0]),
                      alpha_deg=alpha, Cl=cl, Cd=np.full(shape, 0.01), Cm=np.zeros(shape),
                      h_over_c=np.array([0.5, 2.0]) if ground else None)


def _geometry(flap=False):
    wing = vt.LiftingSurface(
        name="Wing", semi_span=3.0,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0),
                  vt.WingSection(y_frac=1.0, chord=1.0)],
        controls=[vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0,
                                    hinge_x_c=0.75, deflection=np.radians(5.0))] if flap else [],
    )
    ac = vt.Aircraft(surfaces=[wing])
    lat = build_lattice(ac, vt.SolverSettings(n_panels=8), collocation="llt", n_chord=1)
    return ac, lat, np.arange(lat.n_strips)


@pytest.mark.parametrize("ground", [False, True])
def test_equal_table_inputs_share_one_read_and_keep_diagnostics(monkeypatch, ground):
    from ventorum.aero.system import GroundPlane

    ac, lat, strips = _geometry()
    table = _table(ground)
    table.Cl[..., 4] = np.nan
    original = coupling._StripPolars._from_table
    calls = []

    def counted(*args):
        calls.append(args[1:])
        return original(*args)

    monkeypatch.setattr(coupling._StripPolars, "_from_table", staticmethod(counted))
    resolver = coupling._StripPolars(table, ac)
    cond = vt.FlightCondition(V_inf=30.0)
    plane = GroundPlane(np.array([0.0, 0.0, 1.0]), -1.0) if ground else None
    first, flags, heights = resolver.resolve(lat, strips, cond, plane)
    note = resolver.gap_note(np.zeros(len(strips)))
    reference = coupling._StripPolars(table, ac)
    separate = [original(table, calls[0][0], 0.0, None, heights[i], plane)[0]
                for i in range(len(strips))]
    reference.last_components = [[p] for p in separate]
    reference._last_dropped = {id(p): 1 for p in separate}
    assert note == reference.gap_note(np.zeros(len(strips)))
    table.last_dropped = 0
    cond.alpha = np.radians(5.0)
    second, flags2, heights2 = resolver.resolve(lat, strips, cond, plane)
    assert len(calls) == 1
    assert all(p is first[0] for p in first + second)
    np.testing.assert_array_equal(flags2, flags)
    np.testing.assert_array_equal(heights2, heights)
    assert table.last_dropped == 1
    assert resolver._last_dropped[id(second[0])] == 1
    assert resolver.gap_note(np.zeros(len(strips))) == note


def test_reynolds_key_is_exact_and_memo_is_per_resolver():
    ac, lat, strips = _geometry()
    table = _table()
    resolver = coupling._StripPolars(table, ac)
    cond = vt.FlightCondition(V_inf=30.0)
    first = resolver.resolve(lat, strips, cond, None)[0]
    cond.V_inf = np.nextafter(cond.V_inf, np.inf)
    second = resolver.resolve(lat, strips, cond, None)[0]
    assert first[0] is not second[0]
    fresh = coupling._StripPolars(table, ac).resolve(lat, strips, cond, None)[0]
    assert fresh[0] is not second[0]
    np.testing.assert_array_equal(fresh[0].Cl_data, second[0].Cl_data)


def test_height_flap_hinge_and_table_identity_are_in_the_key():
    from ventorum.aero.system import GroundPlane

    ac, lat, strips = _geometry(flap=True)
    table = _table(ground=True)
    resolver = coupling._StripPolars(table, ac)
    cond = vt.FlightCondition(V_inf=30.0)
    plane = GroundPlane(np.array([0.0, 0.0, 1.0]), -1.0)
    first = resolver.resolve(lat, strips, cond, plane)[0]
    moved = GroundPlane(np.array([0.0, 0.0, 1.0]), -1.1)
    assert resolver.resolve(lat, strips, cond, moved)[0][0] is not first[0]
    ac.surfaces[0].controls[0].deflection = np.radians(6.0)
    assert resolver.resolve(lat, strips, cond, plane)[0][0] is not first[0]
    resolver.polars = _table(ground=True)
    assert resolver.resolve(lat, strips, cond, plane)[0][0] is not first[0]
    resolver.polars = table
    ac.surfaces[0].controls[0].deflection = np.radians(5.0)
    table.source_info["options"] = {"x_hinge": 0.75}
    ac.surfaces[0].controls[0].hinge_x_c = 0.7
    with pytest.raises(ValueError, match="hinge"):
        resolver.resolve(lat, strips, cond, plane)


@pytest.mark.parametrize("tabulated", [False, True])
def test_deflected_single_airfoil_is_shared(monkeypatch, tabulated):
    ac, lat, strips = _geometry(flap=True)
    polar = _table().at(Re=1e6, flap_deg=0.0) if tabulated else vt.LinearAirfoil()
    original = coupling.deflected_airfoil
    calls = []

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(coupling, "deflected_airfoil", counted)
    resolver = coupling._StripPolars(polar, ac)
    cond = vt.FlightCondition(V_inf=30.0)
    first = resolver.resolve(lat, strips, cond, None)[0]
    second = resolver.resolve(lat, strips, cond, None)[0]
    assert len(calls) == 1
    assert all(p is first[0] for p in first + second)
    ac.surfaces[0].controls[0].hinge_x_c = 0.7
    assert resolver.resolve(lat, strips, cond, None)[0][0] is not first[0]
    ac.surfaces[0].controls[0].deflection = 0.0
    assert all(p is polar for p in resolver.resolve(lat, strips, cond, None)[0])


def test_memo_keeps_temporary_section_inputs_alive(monkeypatch):
    """A blended section can be temporary. Its identity must not be reused."""
    class TemporarySection(vt.LinearAirfoil):
        pass

    ac, lat, strips = _geometry(flap=True)
    resolver = coupling._StripPolars({}, ac)
    refs = []

    def entry(lattice, strip):
        polar = TemporarySection(a0=2.0 * np.pi + 0.01 * strip)
        refs.append(weakref.ref(polar))
        return polar, True

    monkeypatch.setattr(resolver, "check_keys", lambda lattice: None)
    monkeypatch.setattr(resolver, "_entry", entry)
    polars = resolver.resolve(lat, strips, vt.FlightCondition(V_inf=30.0), None)[0]
    np.testing.assert_array_equal([p.a0 for p in polars], 2.0 * np.pi + 0.01 * strips)
    assert all(ref() is not None for ref in refs)
