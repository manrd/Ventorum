"""Checks for the panel3d ground-spread measurement script."""

import math

import pytest

import ventorum as vt
from validation import panel3d_ground_spread as spread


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


def test_tables_name_their_height_definition(capsys):
    """Each printed table says which height definition it uses."""
    level = (4, 4)
    gaps = (0.3,)
    data = spread.measure_level(level, ar_values=(4.0,), gaps=gaps)
    spread._print_table(level, data["min_clearance"], gaps, "min_clearance")
    spread._print_table(level, data["chord_line"], gaps, "chord_line")
    text = capsys.readouterr().out
    assert "(a) same minimum clearance" in text
    assert "(b) same chord-line height" in text
    assert text.count("Height definition") >= 2
