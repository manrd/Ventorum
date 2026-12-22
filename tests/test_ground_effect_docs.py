"""Checks for the thin-solver ground-effect limit in the documentation."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_ground_effect_docs_name_both_definitions_and_sources():
    """The user ground-effect page and the trust page state the limit and its source."""
    pages = (ROOT / "docs" / "user" / "ground_effect.md",
             ROOT / "docs" / "theory" / "trust_score.md")
    for page in pages:
        text = " ".join(page.read_text(encoding="utf-8").split())
        assert "over-predict" in text or "over-predicts" in text
        assert "Tomotika" in text and "Coulliette" in text
        assert "validation/panel3d_ground_spread.py" in text
        assert "chord-line height" in text
        assert "same minimum clearance" in text
        assert "mid-surface sits higher" in text


def test_panel3d_ground_pages_have_no_thin_solver_caveat():
    """The 3D panel ground pages do not get the thin-solver caveat."""
    pages = (ROOT / "docs" / "user" / "how_to_panel3d.md",
             ROOT / "docs" / "theory" / "panel3d.md",
             ROOT / "docs" / "theory" / "ventorum_3dp.md")
    for page in pages:
        text = page.read_text(encoding="utf-8")
        assert "a real thick section gains less lift here" not in text
