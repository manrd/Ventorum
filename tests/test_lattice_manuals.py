"""Check the notation and solver scope in the lattice manuals."""

from pathlib import Path

_DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_flap_effectiveness_symbol_in_panel_count_rule():
    manual = (_DOCS / "theory/control_surfaces.md").read_text(encoding="utf-8")
    rule = manual.split("Chordwise panel count.", 1)[1].split("\n\n", 1)[0]
    assert "\tau" not in rule
    assert rule.count(r"$\tau$") == 2


def test_input_error_bars_adjoint_scope():
    manual = (_DOCS / "user/results.md").read_text(encoding="utf-8")
    section = manual.split("## Input-uncertainty bars", 1)[1].split("\n## ", 1)[0]
    scope = " ".join(section.split())
    assert "linear and nonlinear lifting lines" in scope
    assert "linear or tabulated airfoils, control deflections and body rates" in scope
    assert "Fourier solver" in scope and "central differences" in scope
    assert "section inputs" in scope.lower() and "on tabulated airfoils" in scope
