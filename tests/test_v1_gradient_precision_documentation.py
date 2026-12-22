"""The gradient pages say why the V1 gradient step runs in float64."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

PAGES = ("docs/user/how_to_gradients.md", "docs/theory/gradients.md")


def _text(path: str) -> str:
    """Return the page text with single spaces and without backticks."""
    return " ".join((ROOT / path).read_text(encoding="utf-8").split()).replace("`", "")


@pytest.mark.parametrize("path", PAGES)
def test_pages_state_why_the_v1_gradient_step_runs_in_float64(path):
    """Both pages give the two reasons and keep the precision of the production solve."""
    text = _text(path)
    assert "The production coupling solve keeps its precision, and the" in text
    assert "gradient step runs in float64 for two reasons" in text
    # Reason 1: an optimizer needs consistent derivatives.
    assert "An optimizer needs derivatives that agree with the function that it computes." in text
    assert "amplified by the condition of the lattice and coupling matrices" in text
    # Reason 2: the float64 check is tight enough to find small defects.
    assert "reaches 1e-8" in text
    assert "small defects of the adjoint" in text


@pytest.mark.parametrize("path", PAGES)
def test_pages_say_that_the_section_differences_run_in_float64_on_the_host(path):
    """The section differences run in NumPy float64 on the host, so no float32 error is given for them.

    ``_SectionDifference.evaluate`` evaluates the section relation and the
    correction column with NumPy on the host for every device and precision
    of the production solve. An earlier text gave them a float32 error of
    about 1e-4 to 1e-3 as a reason for the float64 gradient step.
    """
    text = _text(path)
    assert "always run in NumPy float64 on the host" in text
    assert "also when the production solve runs in float32 on the GPU" in text
    assert "about 1e-4 to 1e-3" not in text
    assert "three reasons" not in text


@pytest.mark.parametrize("path", PAGES)
def test_pages_name_the_cost_script_that_exists(path):
    """The pages name the script that measures the cost of the float64 step; it is in the tree."""
    assert "validation/v1_gradient_cost.py" in _text(path)
    assert (ROOT / "validation" / "v1_gradient_cost.py").is_file()
