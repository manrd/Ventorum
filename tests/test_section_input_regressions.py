"""Regressions for section geometry and polar inputs."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from ventorum.aero.polar_cache import PolarCache
from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource
from ventorum.aero.polar_table import PolarTable, build_polar_table
from ventorum.aero.xfoil_runner import _geometry_commands
from ventorum.airfoil import AirfoilShape, flap_hinge_point, parse_airfoil
from ventorum.airfoil.geometry import AirfoilGeometryError
from ventorum.core.datatypes import TabulatedAirfoil
from ventorum.core.errors import InputError
from ventorum.geometry.controls import deflected_airfoil, flap_effectiveness
from ventorum.utils.validation import validate_airfoil


class _Source:
    def __init__(self, angles):
        self.angles = np.asarray(angles)

    def polar(self, section, Re, alphas_deg, **kwargs):
        return TabulatedAirfoil(
            name="source", alpha=np.radians(self.angles), Cl_data=self.angles / 10,
            Cd_data=np.full(self.angles.size, 0.01),
            Cl_circulation_data=self.angles / 9,
        )


def test_source_neighbour_angle_is_a_gap():
    table = build_polar_table(
        _Source([0, 1, 2, 3]), "unused", [1e6], [0, 1.1, 2, 3], workers=1,
    )
    assert np.isnan(table.Cl[0, 0, 1])
    assert np.isnan(table.Cd[0, 0, 1])
    assert np.isnan(table.Cm[0, 0, 1])
    assert np.isnan(table.Cl_circulation[0, 0, 1])
    np.testing.assert_allclose(table.Cl[0, 0, [0, 2, 3]], [0, 0.2, 0.3])


def test_empty_source_polar_is_a_nan_slice():
    table = build_polar_table(_Source([]), "unused", [1e6], [0, 2], workers=1)
    for values in (table.Cl, table.Cd, table.Cm, table.Cl_circulation):
        assert np.isnan(values).all()


@pytest.mark.parametrize("header", ["", "section\n"])
def test_bad_lednicer_counts_are_refused(header):
    text = header + "3 3\n0 0\n0.5 0.1\n1 0\n0 0\n0.5 -0.1\n"
    with pytest.raises(AirfoilGeometryError, match="Lednicer counts"):
        parse_airfoil(text)


@pytest.mark.parametrize("as_coord_file", [False, True])
def test_external_geometry_uses_absolute_file_path(tmp_path, monkeypatch, as_coord_file):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "section.dat"
    path.write_text("section\n1 0\n0 0.1\n1 0\n", encoding="utf-8")
    commands = _geometry_commands(
        "naca 0012" if as_coord_file else "section.dat",
        "section.dat" if as_coord_file else None, None, None,
    )
    assert commands[0] == f"load {path}"


@pytest.mark.parametrize("first", [0, -8])
def test_flap_shift_preserves_fitted_slope(first):
    angles = np.arange(first, 15.0)
    polar = TabulatedAirfoil(
        name="partial curve", alpha=np.radians(angles),
        Cl_data=0.4 + 0.11 * angles - 0.01 * np.maximum(angles - 8, 0)**2,
        Cd_data=np.full(angles.size, 0.01),
    )
    delta = np.radians(10)
    shifted = deflected_airfoil(polar, delta, 0.75)
    assert shifted.a0 == pytest.approx(polar.a0, abs=1e-12)
    assert shifted.alpha_L0 == pytest.approx(
        polar.alpha_L0 - flap_effectiveness(0.75) * delta, abs=1e-12,
    )


def test_flap_shift_keeps_circulation_lift():
    polar = _Source([0, 1, 2]).polar(None, 1e6, None)
    shifted = deflected_airfoil(polar, np.radians(3), 0.75)
    assert shifted.has_circulation_lift
    np.testing.assert_array_equal(shifted.Cl_circulation_data, polar.Cl_circulation_data)
    assert not np.shares_memory(shifted.Cl_circulation_data, polar.Cl_circulation_data)


def test_cache_replace_failure_keeps_solved_polar(tmp_path, monkeypatch):
    import ventorum.aero.polar_cache as module

    cache = PolarCache(tmp_path)
    polar = _Source([0, 1, 2]).polar(None, 1e6, None)
    path = cache.put({"key": 1}, polar)
    before = path.read_bytes()

    def locked(*args):
        raise PermissionError("entry is open")

    monkeypatch.setattr(module.os, "replace", locked)
    with pytest.warns(UserWarning, match="cache"):
        cache.put({"key": 1}, polar)
    assert path.read_bytes() == before
    assert list(tmp_path.glob("*.tmp")) == []


def test_naca_source_accepts_odd_panel_count(monkeypatch):
    import ventorum.aero.polar_source_v2d as module

    def solve(bodies, alpha_deg, Re, **kwargs):
        assert len(bodies.coords) == 42
        a = np.asarray(alpha_deg)
        return SimpleNamespace(
            alpha=a, Cl=a / 10, Cl_circulation=a / 10, Cd=np.full(a.size, 0.01),
            Cm=np.zeros(a.size), converged=np.ones(a.size, dtype=bool),
        )

    monkeypatch.setattr(module, "solve_viscous", solve)
    polar = Ventorum2DPolarSource(cache=False, n_panels=41).polar("naca 0012", 1e6, [0, 2])
    assert len(polar.alpha) == 2


def test_one_angle_polar_is_refused():
    polar = _Source([2]).polar(None, 1e6, None)
    with pytest.raises(InputError, match="source.*at least 2"):
        validate_airfoil(polar, "section")


def test_table_query_refuses_one_finite_angle():
    values = np.full((1, 1, 3), np.nan)
    values[0, 0, :1] = 0
    table = PolarTable(
        Re=[1e6], flap_deg=[0], alpha_deg=[0, 2, 4],
        Cl=values, Cd=values, Cm=values,
    )
    with pytest.raises(ValueError, match="table.*at least 2"):
        table.at(1e6, 0)


@pytest.mark.parametrize("treatment", ["none", "merge", "repanel"])
def test_flap_hinge_is_a_fraction_of_the_section_chord(treatment):
    unit = AirfoilShape.naca("0012", n_points=41)
    offset = np.array([3.0, -0.4])
    scaled = AirfoilShape(name="scaled", coords=2 * unit.coords + offset)
    np.testing.assert_allclose(
        flap_hinge_point(scaled.coords, 0.75),
        2 * flap_hinge_point(unit.coords, 0.75) + offset, atol=1e-12,
    )
    expected = unit.with_flap(0.75, 10, hinge_treatment=treatment)
    actual = scaled.with_flap(0.75, 10, hinge_treatment=treatment)
    np.testing.assert_allclose(actual.coords, 2 * expected.coords + offset, atol=1e-11)
    assert actual.reference.hinge_x_c == pytest.approx(expected.reference.hinge_x_c, abs=1e-12)
    assert dataclasses.replace(actual.reference, hinge_x_c=None) == scaled.reference_geometry()
