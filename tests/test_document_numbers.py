"""Check the generated examples and the references in the manuals."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


@pytest.mark.parametrize("page,section", [
    ("user/how_to_time_response", "time-response"),
    ("user/how_to_free_flight", "start-load"),
    ("user/how_to_free_flight", "free-flight"),
    ("theory/ventorum_3dp", "yaw-damping"),
    ("theory/panel3d", "span-convergence"),
])
def test_page_includes_the_measured_section(page, section):
    text = (DOCS / f"{page}.md").read_text(encoding="utf-8")
    directive = (f":::{{include}} ../_measured.inc\n:start-after: <!-- {section}:start -->\n"
                 f":end-before: <!-- {section}:end -->\n:::")
    assert text.replace("\n  ", "\n").count(directive) == 1
    values = (DOCS / "_measured.inc").read_text(encoding="utf-8")
    assert values.count(f"<!-- {section}:start -->") == values.count(f"<!-- {section}:end -->") == 1
    block = values.split(f"<!-- {section}:start -->")[1].split(f"<!-- {section}:end -->")[0]
    assert re.search(r"\d+\.\d+", block)


def test_quick_start_matches_the_cpu_solve():
    from validation import document_numbers as numbers

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert numbers.update_readme(readme, numbers.quick_start()) == readme
    with pytest.raises(ValueError, match="quickstart-output"):
        numbers.update_readme(readme.replace("quickstart-output:end", "missing"), "example")


def test_swept_wing_keeps_its_leading_edge_sweep(monkeypatch):
    """Explicit section offsets would override the sweep in the convergence table."""
    from validation import document_numbers as numbers

    sweeps = []

    def solve(aircraft, condition, settings):
        wing = aircraft.surfaces[0]
        if wing.sweep_le:
            sweeps.append(wing.sweep_le)
            assert all(section.x_le is None for section in wing.sections)
        return SimpleNamespace(totals=SimpleNamespace(CDi=1.0 / settings.n_panels))

    monkeypatch.setattr(numbers, "make_solver", lambda name: SimpleNamespace(solve=solve))
    assert "1.00, 1.00" in numbers._span_convergence()
    assert len(sweeps) == 4


def test_check_detects_stale_results_without_writing(tmp_path, monkeypatch):
    from validation import document_numbers as numbers

    docs = tmp_path / "docs"
    docs.mkdir()
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- quickstart-output:start -->\nold\n<!-- quickstart-output:end -->\nend\n")
    measured = docs / "_measured.inc"
    monkeypatch.setattr(numbers, "ROOT", tmp_path)
    monkeypatch.setattr(numbers, "quick_start", lambda: "result")
    monkeypatch.setattr(numbers, "measurements", lambda: {"example": "CL = 1.234"})
    assert numbers.main(["--check"]) == 1
    assert not measured.exists() and "old" in readme.read_text()
    assert numbers.main([]) == 0
    assert "CL = 1.234" in measured.read_text()
    assert readme.read_text().startswith("intro\n") and readme.read_text().endswith("end\n")
    assert "result" in readme.read_text()
    assert numbers.main(["--check"]) == 0
    measured.write_text("old")
    assert numbers.main(["--check"]) == 1
    assert measured.read_text() == "old"


@pytest.mark.parametrize("page,phrase", [
    ("user/performance_limits", "finite-filament core"),
    ("user/performance_limits", "ground cases used more Newton work"),
    ("theory/ventorum_3dp", "0.95 times the Cn floor"),
    ("theory/panel2d_viscous", "12 strongly flapped sections"),
    ("theory/panel2d_viscous", "152 ground-effect angles"),
    ("theory/ventorum_2d", "study of 72 angles"),
])
def test_private_measurements_have_a_date(page, phrase):
    text = (DOCS / f"{page}.md").read_text(encoding="utf-8")
    record = text.split(phrase, 1)[1].split("\n## ", 1)[0]
    assert re.search(r"measured on \d{4}-\d{2}-\d{2}", record)


@pytest.mark.slow
def test_regenerate_the_document_numbers():
    """Recompute the large panel meshes and both flight examples."""
    from validation import document_numbers as numbers

    assert numbers.main(["--check"]) == 0
