# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for the unified airfoil interface (shape methods and factory)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from ventorum.airfoil import AirfoilGeometryError, AirfoilShape, SectionReference, airfoil
from ventorum.airfoil.flap import deflect_plain_flap, flap_hinge_point
from ventorum.airfoil.io import read_airfoil
from ventorum.airfoil.naca import naca
from ventorum.airfoil.paneling import repanel, repanel_cosine

NAMES_4 = ["0012", "2412"]
NAMES_5 = ["23012"]
ALL_NAMES = NAMES_4 + NAMES_5
DELTAS = [10.0, 25.0]


def test_factory_naca_string():
    for designation in ("2412", "NACA 2412", "naca2412", "NACA2412"):
        shape = airfoil(designation)
        assert isinstance(shape, AirfoilShape)
        assert np.array_equal(shape.coords, naca(designation))
        assert shape.area() > 0.0


def test_factory_naca_int():
    shape = airfoil(2412)
    assert isinstance(shape, AirfoilShape)
    assert np.array_equal(shape.coords, naca("2412"))


def test_factory_five_digit():
    shape = airfoil("23012")
    assert isinstance(shape, AirfoilShape)
    assert np.array_equal(shape.coords, naca("23012"))


def test_factory_array():
    coords = naca("2412", n_points=61)
    shape = airfoil(coords)
    assert isinstance(shape, AirfoilShape)
    assert np.array_equal(shape.coords, coords)
    assert shape.coords is not coords


def test_factory_shape_returns_copy():
    first = AirfoilShape.naca("2412", n_points=61)
    second = airfoil(first)
    assert isinstance(second, AirfoilShape)
    assert second is not first
    assert np.array_equal(second.coords, first.coords)
    assert second.name == first.name


def test_factory_file_path(tmp_path):
    shape = AirfoilShape.naca("2412", n_points=61)
    path = tmp_path / "naca2412.dat"
    shape.to_file(path, fmt="selig")
    from_str = airfoil(str(path))
    from_path = airfoil(Path(path))
    assert np.allclose(from_str.coords, shape.coords, atol=1e-6, rtol=0.0)
    assert np.allclose(from_path.coords, shape.coords, atol=1e-6, rtol=0.0)


def test_factory_invalid_raises():
    with pytest.raises(ValueError):
        airfoil("not an airfoil designation 999")


def test_shape_naca_matches_array_function():
    for designation in ALL_NAMES:
        shape = AirfoilShape.naca(designation, n_points=61)
        assert np.array_equal(shape.coords, naca(designation, n_points=61))
    shape = AirfoilShape.naca("2412", n_points=51, spacing="uniform", closed_te=True)
    assert np.array_equal(
        shape.coords, naca("2412", n_points=51, spacing="uniform", closed_te=True)
    )


def test_naca_2412_file_roundtrip(tmp_path):
    shape = AirfoilShape.naca("2412")
    selig_path = tmp_path / "naca2412_selig.dat"
    lednicer_path = tmp_path / "naca2412_led.dat"
    shape.to_file(selig_path, fmt="selig")
    shape.to_file(lednicer_path, fmt="lednicer")
    from_selig = read_airfoil(selig_path)
    from_lednicer = read_airfoil(lednicer_path)
    assert from_selig.coords.shape == shape.coords.shape
    assert from_lednicer.coords.shape == shape.coords.shape
    assert np.allclose(from_selig.coords, shape.coords, atol=1e-6, rtol=0.0)
    assert np.allclose(from_lednicer.coords, shape.coords, atol=1e-6, rtol=0.0)
    assert np.allclose(from_selig.coords, from_lednicer.coords, atol=1e-6, rtol=0.0)


def test_from_file_matches_read_airfoil(tmp_path):
    shape = AirfoilShape.naca("0012", n_points=61)
    path = tmp_path / "naca0012.dat"
    shape.to_file(path)
    back = AirfoilShape.from_file(path)
    direct = read_airfoil(path)
    assert np.array_equal(back.coords, direct.coords)
    assert back.name == direct.name


@pytest.mark.parametrize("designation", ALL_NAMES)
@pytest.mark.parametrize("delta", DELTAS)
def test_repanel_then_flap_then_validate(designation, delta):
    shape = AirfoilShape.naca(designation)
    repaneled = shape.repanel()
    assert repaneled.coords.shape == (161, 2)
    deflected = repaneled.with_flap(0.7, delta)
    deflected.validate()
    assert deflected.area() > 0.0


def test_shape_repanel_matches_array_function():
    shape = AirfoilShape.naca("2412", n_points=61)
    assert np.array_equal(shape.repanel(n_panels=40).coords, repanel(shape.coords, n_panels=40))


def test_shape_repanel_cosine_matches_array_function():
    shape = AirfoilShape.naca("2412", n_points=61)
    assert np.array_equal(
        shape.repanel_cosine(20).coords, repanel_cosine(shape.coords, 20)
    )


def test_shape_with_flap_matches_array_function():
    shape = AirfoilShape.naca("2412", n_points=61).repanel(n_panels=40)
    assert np.array_equal(
        shape.with_flap(0.7, 10.0).coords,
        deflect_plain_flap(shape.coords, 0.7, 10.0),
    )
    assert np.array_equal(
        shape.with_flap(0.7, 10.0, 0.5).coords,
        shape.with_flap(0.7, 10.0).coords,
    )


@pytest.mark.parametrize("treatment", ["none", "repanel", "merge"])
def test_shape_with_flap_passes_the_hinge_treatment(treatment):
    shape = AirfoilShape.naca("2412", n_points=61).repanel(n_panels=80)
    assert np.array_equal(
        shape.with_flap(0.75, 5.0, hinge_treatment=treatment).coords,
        deflect_plain_flap(shape.coords, 0.75, 5.0, hinge_treatment=treatment),
    )
    assert np.array_equal(
        shape.with_flap(0.75, 5.0, hinge_treatment="repanel").coords,
        shape.with_flap(0.75, 5.0).coords,
    )


def test_shape_with_flap_repanel_count():
    shape = AirfoilShape.naca("2412", n_points=61).repanel(n_panels=80)
    out = shape.with_flap(0.75, 5.0, hinge_treatment="repanel", n_panels=100)
    assert out.coords.shape == (101, 2)
    assert np.array_equal(
        out.coords,
        deflect_plain_flap(shape.coords, 0.75, 5.0, hinge_treatment="repanel", n_panels=100),
    )
    out.validate()
    with pytest.raises(ValueError, match="n_panels"):
        shape.with_flap(0.75, 5.0, hinge_treatment="none", n_panels=100)


def test_to_file_matches_writers(tmp_path):
    from ventorum.airfoil.io import write_lednicer, write_selig

    shape = AirfoilShape.naca("2412", n_points=61)
    selig_a = tmp_path / "a.dat"
    selig_b = tmp_path / "b.dat"
    shape.to_file(selig_a, fmt="selig")
    write_selig(shape, selig_b)
    assert selig_a.read_text(encoding="utf-8") == selig_b.read_text(encoding="utf-8")
    led_a = tmp_path / "c.dat"
    led_b = tmp_path / "d.dat"
    shape.to_file(led_a, fmt="lednicer")
    write_lednicer(shape, led_b)
    assert led_a.read_text(encoding="utf-8") == led_b.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        shape.to_file(tmp_path / "e.dat", fmt="plain")


def test_leading_edge_definitions_agree_on_clean_shapes():
    for designation in ALL_NAMES:
        shape = AirfoilShape.naca(designation).repanel()
        farthest = shape.leading_edge_index
        min_x = int(np.argmin(shape.coords[:, 0]))
        assert farthest == min_x


def test_factory_naca_designation_wins_over_a_file_of_that_name(tmp_path, monkeypatch):
    """A file named "2412" in the current folder does not shadow NACA 2412.

    Before the fix, airfoil("2412") read the file first.
    """
    monkeypatch.chdir(tmp_path)
    other = AirfoilShape.naca("0012", n_points=31)
    other.to_file(tmp_path / "2412")
    other.to_file(tmp_path / "NACA 2412")
    for spec in ("2412", "NACA 2412"):
        shape = airfoil(spec)
        assert np.array_equal(shape.coords, naca("2412"))
    # A Path object always names a file, also without an extension.
    from_path = airfoil(Path("2412"))
    assert np.allclose(from_path.coords, other.coords, atol=1e-6, rtol=0.0)


def test_factory_string_file_needs_an_extension(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shape = AirfoilShape.naca("2412", n_points=61)
    shape.to_file(tmp_path / "section")
    shape.to_file(tmp_path / "section.dat")
    with pytest.raises(ValueError, match="extension"):
        airfoil("section")
    assert np.allclose(airfoil("section.dat").coords, shape.coords, atol=1e-6, rtol=0.0)
    with pytest.raises(ValueError, match="extension"):
        airfoil("missing.dat")
    with pytest.raises(ValueError, match="not found"):
        airfoil(Path("missing.dat"))


@pytest.mark.parametrize("keyword", [{"n_points": 61}, {"spacing": "cosine"}, {"closed_te": True}])
def test_factory_rejects_naca_keywords_for_other_inputs(tmp_path, keyword):
    """Generator keywords do not apply to arrays, files and shapes.

    Before the fix, the factory ignored them without a signal.
    """
    shape = AirfoilShape.naca("2412", n_points=61)
    path = tmp_path / "naca2412.dat"
    shape.to_file(path)
    for spec in (shape.coords, shape, path, str(path)):
        with pytest.raises(TypeError, match="do not apply"):
            airfoil(spec, **keyword)


def test_factory_rejects_unknown_keywords_and_keeps_name():
    with pytest.raises(TypeError, match="do not apply"):
        airfoil("2412", n_panels=40)
    shape = AirfoilShape.naca("2412", n_points=61)
    assert airfoil(shape, name="copy").name == "copy"
    assert airfoil(shape.coords, name="points").name == "points"
    assert airfoil("2412", n_points=61, name="wing root").name == "wing root"
    assert np.array_equal(airfoil("2412", n_points=61, spacing="uniform").coords,
                          naca("2412", n_points=61, spacing="uniform"))


def test_flap_stores_the_reference_geometry_of_the_undeflected_section():
    """with_flap stores the leading edge, trailing edge and chord of the section before the deflection.

    A plain shape holds no reference geometry; its derived one is the leading edge of the package
    definition, the trailing-edge midpoint and their distance. A second flap keeps the first reference.
    """
    clean = AirfoilShape.naca("2412", n_points=121)
    assert clean.reference is None
    derived = clean.reference_geometry()
    assert derived == SectionReference.from_coords(clean.coords)
    # Computed values: exact to one unit in the last place, depending on the platform.
    assert np.allclose(derived.leading_edge, (0.0, 0.0), rtol=0.0, atol=1e-15)
    assert np.allclose(derived.trailing_edge, (1.0, 0.0), rtol=0.0, atol=1e-15)
    assert derived.chord_ref == clean.chord and abs(derived.chord_ref - 1.0) < 1e-15
    assert np.allclose(derived.quarter_chord, (0.25, 0.0), rtol=0.0, atol=1e-15)
    flapped = clean.with_flap(x_hinge=0.7, deflection=15.0)
    assert dataclasses.replace(flapped.reference, hinge_x_c=None) == derived
    # The flap stores its hinge station, a fraction of the reference chord.
    assert derived.hinge_x_c is None and abs(flapped.reference.hinge_x_c - 0.7) < 1e-12
    # The deflected outline is shorter than the undeflected chord and its chord line is tilted.
    own = SectionReference.from_coords(flapped.coords)
    assert own.chord_ref < 0.99 * derived.chord_ref and own.trailing_edge[1] < -0.05
    twice = flapped.with_flap(x_hinge=0.5, deflection=-5.0)
    assert dataclasses.replace(twice.reference, hinge_x_c=None) == derived
    assert twice.reference.hinge_x_c != flapped.reference.hinge_x_c


def test_shape_methods_keep_or_map_the_reference_geometry(tmp_path):
    """repanel, repanel_cosine and the factory copy keep it; normalized maps it with the points; files drop it."""
    flapped = AirfoilShape.naca("0012", n_points=101).with_flap(x_hinge=0.75, deflection=10.0)
    ref = flapped.reference
    assert flapped.repanel(n_panels=80).reference == ref
    assert flapped.repanel_cosine(40).reference == ref
    assert airfoil(flapped).reference == ref
    # Scale by 2, rotate by 30 deg and move: normalized gives back the unit reference geometry.
    a = np.radians(30.0)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    moved_ref = SectionReference(leading_edge=rot @ np.array([0.0, 0.0]) * 2.0 + [3.0, 1.0],
                                 trailing_edge=rot @ np.array([1.0, 0.0]) * 2.0 + [3.0, 1.0], chord_ref=2.0)
    moved = AirfoilShape(name="moved", coords=flapped.coords @ rot.T * 2.0 + [3.0, 1.0], reference=moved_ref)
    back = moved.normalized()
    expected = flapped.normalized()
    assert np.allclose(back.coords, expected.coords, atol=1e-12)
    assert np.allclose(back.reference.leading_edge, expected.reference.leading_edge, atol=1e-12)
    assert np.allclose(back.reference.trailing_edge, expected.reference.trailing_edge, atol=1e-12)
    assert abs(back.reference.chord_ref - expected.reference.chord_ref) < 1e-12
    path = tmp_path / "flapped.dat"
    flapped.to_file(path)
    assert AirfoilShape.from_file(path).reference is None


def test_flap_hinge_station_survives_copies_json_and_pickle():
    """with_flap stores the hinge. Old JSON and old pickles without it still load."""
    import json
    import pickle

    from ventorum.core.datatypes import (
        Aircraft, LiftingSurface, WingSection, aircraft_from_json, aircraft_to_json,
    )

    clean = AirfoilShape.naca("4412", n_points=81)
    flapped = clean.with_flap(x_hinge=0.75, deflection=10.0)
    ref = flapped.reference
    # The projection of the hinge point on the clean chord line, in reference chords.
    hinge = flap_hinge_point(clean.coords, 0.75) - np.asarray(ref.leading_edge)
    chord = np.asarray(ref.trailing_edge) - np.asarray(ref.leading_edge)
    assert ref.hinge_x_c == pytest.approx(hinge @ chord / np.hypot(*chord) / ref.chord_ref, abs=1e-15)
    assert abs(ref.hinge_x_c - 0.75) < 1e-4
    for copy in (flapped.repanel(n_panels=60), flapped.normalized(), flapped.to_unit_chord(), airfoil(flapped)):
        assert copy.reference.hinge_x_c == ref.hinge_x_c
    assert flapped.to_unit_chord().reference.hinge_station() == pytest.approx(ref.hinge_x_c, abs=1e-12)
    ac = Aircraft(surfaces=[LiftingSurface(sections=[WingSection(y, 1.0, shape=flapped) for y in (0.0, 1.0)])])
    text = aircraft_to_json(ac)
    loaded = aircraft_from_json(text).surfaces[0].sections[0].shape
    assert loaded.reference == ref
    # A file written before the field existed has no hinge key.
    data = json.loads(text)
    for section in data["surfaces"][0]["sections"]:
        del section["shape"]["reference"]["hinge_x_c"]
    old = aircraft_from_json(json.dumps(data)).surfaces[0].sections[0].shape
    assert old.reference == dataclasses.replace(ref, hinge_x_c=None)
    # A pickle written before the field existed has no hinge in its state.
    state = SectionReference(leading_edge=(0.0, 0.0), trailing_edge=(1.0, 0.0))
    vars(state).pop("hinge_x_c")
    assert pickle.loads(pickle.dumps(state)).hinge_x_c is None
    assert pickle.loads(pickle.dumps(ref)) == ref
    for bad in (0.0, 1.0, float("nan")):
        with pytest.raises(AirfoilGeometryError, match="hinge_x_c"):
            SectionReference(leading_edge=(0.0, 0.0), trailing_edge=(1.0, 0.0), hinge_x_c=bad)


def test_section_reference_checks_its_inputs():
    """The reference chord must be positive and finite; the points two finite numbers."""
    ref = SectionReference(leading_edge=(0.5, 0.2), trailing_edge=(1.7, 0.2))
    assert ref.chord_ref == pytest.approx(1.2, abs=1e-15)
    assert ref.quarter_chord == pytest.approx((0.8, 0.2), abs=1e-15)
    assert SectionReference((0.0, 0.0), (1.0, 0.0), chord_ref=2.5).chord_ref == 2.5
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(AirfoilGeometryError, match="chord_ref"):
            SectionReference((0.0, 0.0), (1.0, 0.0), chord_ref=bad)
    with pytest.raises(AirfoilGeometryError, match="coincide"):
        SectionReference((0.3, 0.0), (0.3, 0.0))
    with pytest.raises(AirfoilGeometryError, match="leading_edge"):
        SectionReference((0.0, float("nan")), (1.0, 0.0))
    with pytest.raises(AirfoilGeometryError, match="trailing_edge"):
        SectionReference((0.0, 0.0), (1.0, 0.0, 0.0))
    with pytest.raises(AirfoilGeometryError, match="reference"):
        AirfoilShape(coords=np.zeros((3, 2)) + [[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]], reference=(0.0, 1.0))


def test_reference_of_a_section_without_chord_raises():
    """A section of zero size or with points that are not finite has no reference chord: ValueError."""
    for pts in (np.zeros((5, 2)), np.full((5, 2), 0.3), np.array([[1.0, 0.0], [np.nan, 0.1], [1.0, 0.0]])):
        with pytest.raises(ValueError, match="no chord"):
            SectionReference.from_coords(pts)
    assert SectionReference.from_coords(np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]])).chord_ref == 1.0
