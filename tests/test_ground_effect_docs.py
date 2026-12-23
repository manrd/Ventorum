"""Checks of the text about section thickness near the ground in the documentation."""

import re
from pathlib import Path

from ventorum.core import trust

DOCS = Path(__file__).resolve().parents[1] / "docs"
HEADING = "## Section thickness near the ground"


def _read(page):
    """Return the text of one page of the manual."""
    return (DOCS / page).read_text(encoding="utf-8")


def _section(page, heading):
    """Return one section of a page with single spaces."""
    return " ".join(_read(page).split(f"{heading}\n", 1)[1].split("\n## ", 1)[0].split())


def test_user_page_limits_the_thickness_statement():
    """The statement is about the vortex lattice at small clearance and low lift."""
    text = _section("user/ground_effect.md", HEADING)
    assert text.startswith("The vortex lattice models the wing as a sheet without thickness.")
    assert "At small clearance and low lift coefficient, the vortex lattice" in text
    assert "The effect decreases when the lift coefficient increases." in text
    # The lifting lines never give a result at these heights.
    assert "The lifting lines do not reach this clearance" in text
    assert "at all heights" not in text and "lattice and lifting line" not in text
    # The warning of the code, word for word.
    sentence = trust._THIN_WING_GROUND_LIMIT.split("in the gap. ", 1)[1]
    assert f'"{sentence}"' in text
    for source in ("Tomotika", "Coulliette", "validation/panel3d_ground_spread.py"):
        assert source in text


def test_measured_lift_loss_has_its_source():
    """The lift loss of a real wing cites the wind-tunnel report, also in the script and the module text."""
    from ventorum.ground_effect import solver
    from validation import panel3d_ground_spread as spread

    text = _section("user/ground_effect.md", HEADING)
    assert "A real wing can then have less lift than in free air (Paulson and Kjelgaard, 1982)." in text
    references = _section("user/ground_effect.md", "## References")
    assert "(https://ntrs.nasa.gov/citations/19830001746), NASA TP-2068, 1982" in references
    for doc in (spread.__doc__, solver.__doc__):
        assert "Kjelgaard" in doc and "NASA TP-2068" in " ".join(doc.split())


def test_no_solver_is_the_truth_near_the_ground():
    """The measured lift of a thick wing is between the two inviscid solvers. The page says this in words."""
    text = _section("user/ground_effect.md", HEADING)
    measured = text.split("Both solvers are inviscid.", 1)[1].split("To add the 2D thickness", 1)[0]
    assert "Neither solver gives the true lift near the ground." in measured
    assert "the measured lift is between the results of the two solvers" in measured
    assert "The vortex lattice misses the lift loss. The inviscid 3D panel method overstates it." in measured
    assert "Neither solver models the viscous flow in the gap." in measured
    assert "(Kjelgaard and Paulson, 1981; Paulson and Kjelgaard, 1982)" in measured
    # A measured number would need a script and reference data.
    assert not re.search(r"\d\.\d|\d %|\d deg", measured)
    references = _section("user/ground_effect.md", "## References")
    assert "(https://ntrs.nasa.gov/citations/19810023576), NASA TM-80199, 1981" in references


def test_user_page_defines_both_heights():
    """The page says what the same chord line and the same minimum clearance mean."""
    text = _section("user/ground_effect.md", HEADING)
    assert "the trailing edges of the two chord lines have the same height" in text
    assert "the lowest points of the thick wing and of the sheet have the same height" in text
    # The height definition is not a cause of the difference.
    assert "comes from the height definition" not in text


def test_trust_page_links_to_the_user_page():
    """One page has the text and the numbers. The trust page gives the rule and a link."""
    page = _read("theory/trust_score.md")
    assert page.count("../user/ground_effect.md#section-thickness-near-the-ground") == 1
    assert "ground-spread" not in page
    assert "Tomotika" not in page
    # The heading must not capture the list of the checks without a penalty.
    before, after = page.split("The following checks add a warning without a penalty.")
    assert "### Ground proximity text" not in before
    assert after.index("### Ground proximity text") < after.index("## Sideslip")


def test_panel3d_ground_pages_have_no_thin_solver_caveat():
    """The 3D panel ground pages do not get the text of the vortex lattice."""
    for page in ("user/how_to_panel3d.md", "theory/panel3d.md", "theory/ventorum_3dp.md"):
        assert "a real thick section gains less lift here" not in _read(page)
