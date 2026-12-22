"""Checks for the script that compares the ground lift gain of the 3D panel method and the lattice."""

import math

import pytest

import ventorum as vt
from validation import panel3d_ground_spread as spread


def _fake(values, lift=(0.1, 0.3, 0.6), alphas=(2.0, 4.0, 8.0)):
    """Return measured data with one difference [%] and one free-air CL [-] per angle [deg]."""
    return {
        alpha: {name: {"vlm": {4.0: {"cl_free": cl}}, "panel3d": {4.0: {"cl_free": cl + 0.01}},
                       "relative": {4.0: {0.3: value - shift}}}
                for name, shift in (("min_clearance", 0.0), ("chord_line", 10.0))}
        for alpha, cl, value in zip(alphas, lift, values)
    }


def test_measure_level_reports_both_height_definitions():
    """Check the same-clearance and same-chord-line targets on a small mesh."""
    level = (4, 4)
    gaps = (0.3, 0.12)
    data = spread.measure_level(level, ar_values=(4.0,), gaps=gaps)
    assert set(data) == {"min_clearance", "chord_line"}
    for definition in ("min_clearance", "chord_line"):
        assert set(data[definition]) == {"panel3d", "vlm", "relative"}
        panel = data[definition]["panel3d"][4.0]
        lattice = data[definition]["vlm"][4.0]
        for gap in gaps:
            p = panel["gaps"][gap]
            v = lattice["gaps"][gap]
            assert p["increment"] == pytest.approx(p["CL"] - panel["cl_free"], rel=0, abs=1e-15)
            assert math.isfinite(data[definition]["relative"][4.0][gap])
            if definition == "min_clearance":
                assert p["h_min_over_c"] == pytest.approx(gap, rel=0, abs=1e-12)
                assert v["h_min_over_c"] == pytest.approx(gap, rel=0, abs=1e-12)
            else:
                assert p["h_m"] == pytest.approx(v["h_m"], rel=0, abs=1e-14)
                assert v["h_min_over_c"] == pytest.approx(gap, rel=0, abs=1e-12)
                offset = panel["h_offset"] - lattice["h_offset"]
                assert p["h_min_over_c"] == pytest.approx(gap - offset / spread.CHORD,
                                                          rel=0, abs=1e-12)
                assert p["h_min_over_c"] < gap
        # The height definition of each result is recorded.
        assert panel["height_definition"] == definition
        assert lattice["height_definition"] == definition


@pytest.mark.parametrize("increment, expected", [
    (0.05, -50.0), (0.10, 0.0), (0.15, 50.0), (0.0, -100.0), (-0.02, -120.0)])
def test_relative_difference_has_the_sign_and_the_size_of_the_gain(increment, expected):
    """The difference is relative to the lattice gain; a loss of lift is below -100 %."""
    panel, lattice = ({"gaps": {0.3: {"increment": value}}} for value in (increment, 0.10))
    assert spread.relative_difference(panel, lattice, 0.3) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_thickness_effect_decreases_with_the_lift():
    """Sign and size on a small mesh: a large effect at low lift, a small one at higher lift or without thickness."""
    level, gaps = (8, 8), (0.3, 0.12)
    thick = spread.measure(level, gaps, ar_values=(8.0,))
    spread.check_trend(thick)
    for name in spread.HEIGHT_DEFINITIONS:
        low, middle, high = (level_data[name]["relative"][8.0] for level_data in thick.values())
        # At 2 deg the thick wing gains almost no lift at h/c 0.3 and loses lift at 0.12.
        assert -100.0 < low[0.3] < -75.0 and -210.0 < low[0.12] < -130.0
        assert -40.0 < middle[0.3] < -25.0 and -75.0 < middle[0.12] < -55.0
        assert max(map(abs, high.values())) < 15.0
    thin = spread.measure(level, gaps, ar_values=(8.0,), shape=spread.THIN_SHAPE)
    assert max(map(abs, spread.differences(thin))) < 10.0


@pytest.mark.parametrize("solver", spread.SOLVERS)
def test_measure_solver_runs_on_the_cpu(monkeypatch, solver):
    """A direct call solves on the CPU in float64 and restores the device setting."""
    seen = []
    solve = spread._solve

    def record(*args, **kwargs):
        setting = vt.gpu.get_device()
        result = solve(*args, **kwargs)
        dispatch = result.details["dispatch"]
        seen.append((setting, dispatch["device"], dispatch["precision"]))
        return result

    monkeypatch.setattr(spread, "_solve", record)
    previous = vt.gpu.get_device()
    vt.gpu.set_device("auto")
    try:
        spread.measure_solver(4.0, solver, (4, 4), gaps=(0.3,))
        assert vt.gpu.get_device() == "auto"
    finally:
        vt.gpu.set_device(previous)
    assert seen
    assert set(seen) == {("cpu", "cpu", "float64")}


def test_invalid_height_definition_is_refused():
    """Refuse a height definition that has no implementation."""
    with pytest.raises(ValueError, match="height_definition"):
        spread.measure_solver(4.0, "vlm", (4, 4), gaps=(0.3,), height_definition="other")


def test_tables_give_the_height_definition_and_the_free_air_lift(capsys):
    """Each printed table names its height definition and gives the free-air CL of each angle."""
    level = (4, 4)
    data = spread.measure(level, gaps=(0.3,), ar_values=(4.0,))
    assert tuple(data) == spread.ALPHA_VALUES_DEG == (2.0, 4.0, 8.0)
    for name, label in spread.HEIGHT_DEFINITIONS.items():
        spread.print_table(level, data, name)
        text = capsys.readouterr().out
        assert text.count(f"Height definition: {label}") == 1
        rows = [line for line in text.splitlines() if line.startswith("| 4 |")]
        assert len(rows) == 3
        for row, measured in zip(rows, data.values()):
            entry = measured[name]
            assert f"| {entry['vlm'][4.0]['cl_free']:.4f} | {entry['panel3d'][4.0]['cl_free']:.4f} |" in row
            assert row.endswith(f"| {entry['relative'][4.0][0.3]:+.1f} |")
    with pytest.raises(ValueError, match="height_definition"):
        spread.print_table(level, data, "other")


def test_summary_table_keeps_the_definitions_apart():
    """Each row of the documentation table takes the values of its own definition and angle."""
    rows = [[cell.strip() for cell in line.strip("|").split("|")]
            for line in spread.summary_table(_fake((-80.0, -30.0, 5.0))).splitlines()[2:]]
    assert rows == [
        ["chord line", "4", "2", "0.100", "0.110", "-90 %"],
        ["chord line", "4", "4", "0.300", "0.310", "-40 %"],
        ["chord line", "4", "8", "0.600", "0.610", "-5 %"],
        ["minimum clearance", "4", "2", "0.100", "0.110", "-80 %"],
        ["minimum clearance", "4", "4", "0.300", "0.310", "-30 %"],
        ["minimum clearance", "4", "8", "0.600", "0.610", "+5 %"],
    ]


def test_trend_check_guards_the_statement_of_the_manual():
    """The effect must decrease when the free-air CL increases."""
    spread.check_trend(_fake((-80.0, -30.0, 5.0)))
    with pytest.raises(RuntimeError, match="does not increase with the free-air CL"):
        spread.check_trend(_fake((-80.0, -90.0, 5.0)))
    with pytest.raises(RuntimeError, match="does not increase with the free-air CL"):
        spread.check_trend(_fake((-80.0, -30.0, 5.0), lift=(0.3, 0.1, 0.6)))


def test_manual_text_uses_the_values_of_each_case():
    """The sentences below the table take the lowest angle, the highest angle and the control case."""
    from validation import document_numbers as numbers

    text = numbers.ground_spread_text(spread, _fake((-80.0, -30.0, 5.0)), _fake((-6.0, 1.0, 2.0)))
    assert spread.summary_table(_fake((-80.0, -30.0, 5.0))) in text
    assert "At 2 deg the difference is between -90 % and -80 %." in text
    assert "At 8 deg it is between -5 % and +5 %." in text
    # The control case includes both height definitions: -6 % - 10 % is its largest difference.
    assert "largest difference in the same cases is 16 %" in text
    with pytest.raises(RuntimeError, match="free-air CL"):
        numbers.ground_spread_text(spread, _fake((-80.0, -90.0, 5.0)), _fake((-6.0, 1.0, 2.0)))
