"""Check the script that compares the load of a body in the field of a wing with a panel model."""

import math
import re
from pathlib import Path

import numpy as np
import pytest

import ventorum as vt
from ventorum.bodies import SlenderBody
from ventorum.core import trust
from ventorum.solvers.factory import make_solver
from validation import body_field

COUNTS = [10, 16, 24]


@pytest.fixture(scope="module")
def layouts():
    return body_field.load_layouts()


def _in_free_air(layouts):
    return [layout for layout in layouts if layout["ground_distance_m"] is None]


@pytest.mark.parametrize("order", [1.0, 1.4, 2.0])
def test_extrapolation_finds_the_limit(order):
    values = [0.3 - 2.0 * count**-order for count in COUNTS]
    assert body_field.extrapolate(values, COUNTS) == pytest.approx(0.3, abs=1e-12)


def test_extrapolation_limits_the_order():
    """A steeper trend uses the order 2, a flatter trend the order 1. Without a trend the finest mesh counts."""
    for order, used in ((3.0, 2.0), (0.5, 1.0)):
        values = [0.3 - count**-order for count in COUNTS]
        size = [count**-used for count in COUNTS]
        expected = values[2] + (values[2] - values[1]) * size[2] / (size[1] - size[2])
        assert body_field.extrapolate(values, COUNTS) == pytest.approx(expected, abs=1e-12)
    assert body_field.extrapolate([0.1, 0.3, 0.2], COUNTS) == 0.2
    assert body_field.extrapolate([0.1, 0.3, None], COUNTS) == 0.3


def test_data_file_names_only_files_of_the_repository():
    """A reader can find each program that the description of the panel values names."""
    root, text = Path(__file__).resolve().parents[1], body_field.DATA.read_text(encoding="utf-8")
    assert [name for name in re.findall(r"[\w./-]+\.py\b", text) if not (root / name).is_file()] == []


def test_layouts_cover_the_limits_of_the_trust_notes(layouts):
    """Each limit that the trust note states is inside the range of the panel layouts."""
    limits, free = trust._BODY_FIELD_RANGES, _in_free_air(layouts)
    fineness = [(row["tail_m"] - row["nose_m"]) / 2 / math.sqrt(row["half_width_m"] * row["half_height_m"])
                for row in free]
    section = [row["half_height_m"] / row["half_width_m"] for row in free]
    radius = [row["half_width_m"] / row["semi_span_m"] for row in free]
    aspect = [4.0 * row["semi_span_m"] / (row["root_chord_m"] * (1.0 + row["taper"])) for row in free]
    for values, (low, high) in ((fineness, limits["fineness"]), (section, limits["section"]),
                                (radius, (0.1, limits["radius"])), (aspect, limits["aspect"])):
        assert min(values) <= low * (1 + 1e-12) and max(values) >= high * (1 - 1e-12)
    assert max(row["wing_height_m"] / row["half_height_m"] for row in free) >= limits["height"] * (1 - 1e-12)
    clearance = [(row["ground_distance_m"] - row["half_height_m"]) / row["root_chord_m"]
                 for row in layouts if row["ground_distance_m"] is not None]
    assert min(clearance) <= limits["clearance"] * (1 + 1e-12)


def test_one_layout_of_each_set_is_inside_the_limit(layouts):
    first = {row["set"]: row for row in reversed(layouts)}
    rows = body_field.compare(list(first.values()))
    assert len(rows) == 11 and all(map(body_field.inside, rows)), body_field.case_table(rows)
    table = body_field.summary_table(rows)
    assert all(f"| {name} | 1 | 1 |" in table for name in first)


@pytest.mark.slow
def test_all_layouts_are_inside_the_limit_or_have_a_warning(layouts):
    """In free air all errors are accepted. Near the ground the trust note covers each larger error."""
    rows = body_field.compare(layouts)
    assert all(body_field.inside(row) for row in rows if row["ground_distance_m"] is None), body_field.case_table(rows)
    outside = [row for row in rows if not body_field.inside(row)]
    assert outside and all(map(body_field.ahead_of_wing, outside)), body_field.case_table(outside)
    # The note says that the moment can be about 40 % too small.
    assert 0.55 < min(row["Cm"] / row["reference"] for row in outside) < 0.65


def test_clear_surfaces_match_the_panel_solver():
    """The 3D panel solver gives the lift and the moment of a body below a wing and below a tail."""
    cases = [(*case[:-1], (height,)) for case, height in zip(body_field.CLEAR, (2.0, 1.3, 1.4), strict=True)]
    rows = body_field.compare_clear(cases)
    assert [row["set"] for row in rows] == ["wing", "wing", "tail"]
    for row in rows:
        assert body_field.inside(row) and row["CL"] < 0.0, body_field.clear_table(rows)
        assert row["CL"] == pytest.approx(row["CL_panel"], rel=0.16), body_field.clear_table(rows)


def test_covered_loads_match_the_cut_of_the_solver(layouts):
    """The covered part from points inside the body gives the moment that the solver subtracts."""
    layout = next(row for row in _in_free_air(layouts) if row["set"] == "fineness")
    aircraft = body_field.aircraft_of(layout)
    settings = vt.SolverSettings(solver_type="vlm", **body_field.MESH)
    lattice = make_solver("vlm").build(aircraft, settings, vt.FlightCondition(alpha=0.02))
    gamma = np.random.default_rng(3).uniform(0.5, 1.0, lattice.n_panels)
    lift, moment = body_field.covered_loads(layout, lattice, gamma, 0.25)
    outer, = lattice.geom_cache["body_model"].field.outer
    assert moment == pytest.approx(outer.carried @ gamma, rel=2e-3)
    # The wing covers the width of the body in each chordwise row.
    assert lift == pytest.approx(gamma.mean() * 8 * 2 * layout["half_width_m"], rel=0.1)


_CASE = """# {name}

```toml
[identity]
id = "{name}"
title = "{name}"
entry_version = 1

[source]
citation = "Made for this test"
location = "none"
type = "experiment"
grade = "C"
synthetic = true

[geometry]
[[geometry.surfaces]]
name = "Wing"
span_m = 6.0
root_chord_m = 1.0
tip_chord_m = 1.0
position_m = [{x}, 0.0, 0.0]
{body}
[conditions]
mach = 0.1
reynolds = 1000000.0
beta_deg = 0.0
corrections = "none stated"

[[results]]
quantity = "Cm"
slope_of = "CL"
CL_range = [0.0, 0.4]
values = [{value}]
moment_point = [{point}, 0.0, 0.0]
extraction = "table"
```
"""
_BODY = """
[[geometry.bodies]]
name = "Fuselage"
x_m = [-3.75, 0.25, 4.25]
width_m = [0.0, 1.0, 0.0]
height_m = [0.0, 1.0, 0.0]
profile = "spheroid"
"""


def test_reference_folder_gives_the_aerodynamic_centre(tmp_path, capsys):
    """The script finds the wing without a body at another position, and it gives the trend with the body position."""
    def write(name, x, value, body=_BODY, point=None):
        text = _CASE.format(name=name, x=x, value=value, body=body, point=x + 0.25 if point is None else point)
        (tmp_path / f"{name}.md").write_text(text, encoding="utf-8")

    write("wing", 0.0, 0.01, body="")
    write("middle", 0.0, 0.05)
    write("forward", -1.0, 0.02)
    write("other_point", 0.0, 0.02, point=0.5)
    (tmp_path / "broken.md").write_text("no block", encoding="utf-8")
    rows = body_field.measured_cases(tmp_path)
    text = capsys.readouterr().out
    assert "Not read: broken.md" in text and "No case without a body for other_point." in text
    assert [row["case"] for row in rows] == ["middle", "forward"]
    assert [row["position"] for row in rows] == pytest.approx([0.0, 1.0])
    assert [row["measured"] for row in rows] == pytest.approx([0.04, 0.01])
    # The value of the lattice comes from the moment and the lift of two solves.
    wing = vt.LiftingSurface(name="Wing", semi_span=3.0, sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])
    size = [0.0, 1.0, 0.0]
    body = SlenderBody([-3.75, 0.25, 4.25], size, size, profile="spheroid")
    aircraft = vt.Aircraft(surfaces=[wing], bodies=[body], ref_point=np.array([0.25, 0.0, 0.0]))
    settings = vt.SolverSettings(solver_type="vlm", **body_field.MESH)
    condition = vt.FlightCondition(alpha=body_field.ALPHA)
    total = vt.analyze(aircraft, condition, settings).totals
    aircraft.bodies = []
    clean = vt.analyze(aircraft, condition, settings).totals
    assert rows[0]["lattice"] == pytest.approx(total.Cm / total.CL - clean.Cm / clean.CL, rel=1e-6)
    table = body_field.measured_table(rows)
    slope = rows[1]["lattice"] - rows[0]["lattice"]
    assert f"Trend with the position of the body: -0.0300 in the source, {slope:+.4f} in the lattice" in table
