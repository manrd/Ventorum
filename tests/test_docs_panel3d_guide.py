# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for the 3D panel method user guide.

This module verifies that the user guide page exists, contains no forbidden
tokens, is registered in the user documentation toctree, and that every code
example runs and produces expected results.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from ventorum import gpu
from ventorum.core.datatypes import SolverResult
from ventorum.panel3d import cache

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs" / "user"
GUIDE_PATH = DOCS_DIR / "how_to_panel3d.md"
INDEX_PATH = DOCS_DIR / "index.md"


@pytest.fixture(autouse=True)
def _clear_panel_cache():
    """Ensure the panel cache is cleared before and after each test."""
    cache.clear_cache()
    yield
    cache.clear_cache()


def test_panel3d_guide_file_exists() -> None:
    """Verify that the user guide file exists and is non-empty."""
    assert GUIDE_PATH.is_file(), f"Missing user guide at {GUIDE_PATH}"
    content = GUIDE_PATH.read_text(encoding="utf-8")
    assert len(content.strip()) > 0, "Guide file is empty"


def test_panel3d_guide_no_em_dash_or_private_ids() -> None:
    """Verify that the guide contains no em dashes or private planning IDs."""
    text = GUIDE_PATH.read_text(encoding="utf-8")
    assert "\u2014" not in text, "The user guide contains an em dash character"

    private_pattern = re.compile(r"(?<!TN )\b(T-\d{4}|D-\d{2}|P[1-3]-\d{2})\b")
    hits = private_pattern.findall(text)
    assert not hits, f"Private planning IDs found in user guide: {hits}"


def test_panel3d_guide_in_toctree() -> None:
    """Verify that how_to_panel3d is listed in the user index toctree."""
    text = INDEX_PATH.read_text(encoding="utf-8")
    assert "how_to_panel3d" in text, "how_to_panel3d is not in docs/user/index.md"


def test_panel3d_guide_contact_and_wake_rules() -> None:
    """Check the contact limit and the two wake directions in the guide."""
    from ventorum.panel3d.mesh import CONTACT_GAP_FRACTION

    text = GUIDE_PATH.read_text(encoding="utf-8")
    section = text.split("## Geometries the 3D panel method refuses")[1].split("## ")[0]
    section = " ".join(section.lower().split())
    assert all(term in section for term in ("winglet", "endplate", "fin", "centroid", "wake", "validityerror"))
    assert f"{CONTACT_GAP_FRACTION:g} times the local panel size" in section
    assert all(term in text.lower() for term in ("body-fixed", "+x", "incidence", "twist", "parallel to the ground"))


def _extract_python_blocks() -> list[str]:
    """Extract all python code blocks from the user guide."""
    text = GUIDE_PATH.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    return [b.strip() for b in blocks if b.strip()]


def _run_guide_blocks() -> dict:
    """Run all code blocks in sequence and return the execution namespace."""
    blocks = _extract_python_blocks()
    assert len(blocks) >= 5, f"Expected at least 5 code blocks, got {len(blocks)}"

    namespace: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, block in enumerate(blocks):
            code = compile(block, f"how_to_panel3d.md[block_{i}]", "exec")
            exec(code, namespace)  # noqa: S102
    return namespace


def test_panel3d_guide_code_blocks_run() -> None:
    """Execute every code block in the user guide in sequence."""
    namespace = _run_guide_blocks()

    # Verify free-air solve
    res_free = namespace.get("res_free")
    assert isinstance(res_free, SolverResult)
    assert res_free.converged
    assert res_free.solver_type == "panel3d"
    assert res_free.totals.CL > 0.0
    assert res_free.totals.CDi >= 0.0
    assert "cp" in res_free.details
    assert isinstance(res_free.details["cp"], np.ndarray)
    assert len(res_free.details["cp"]) > 0

    # Verify ground-effect solve
    res_ground = namespace.get("res_ground")
    assert isinstance(res_ground, SolverResult)
    assert res_ground.converged
    assert res_ground.details["h_min"] is not None

    # Verify custom settings solve
    res_custom = namespace.get("res_custom")
    assert isinstance(res_custom, SolverResult)
    assert res_custom.converged
    assert res_custom.details["panel"]["kutta"] == "pressure"

    # Verify CPU backend selection
    res_cpu = namespace.get("res_cpu")
    assert isinstance(res_cpu, SolverResult)
    assert res_cpu.details["dispatch"]["backend"] == "numpy"
    assert res_cpu.details["dispatch"]["device"] == "cpu"

    # Verify flapped wing solve
    res_flap = namespace.get("res_flap")
    assert isinstance(res_flap, SolverResult)
    assert res_flap.converged
    assert res_flap.totals.CL > 0.0


def test_panel3d_guide_runs_when_gpu_reported_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that the code blocks run when ``gpu.available()`` reports no GPU (the GPU branch is skipped)."""
    monkeypatch.setattr(gpu, "available", lambda: False)
    namespace = _run_guide_blocks()

    res_free = namespace.get("res_free")
    assert isinstance(res_free, SolverResult)
    assert res_free.converged
    assert not gpu.available()


def test_panel3d_guide_numbers_match_the_code() -> None:
    """The numbers that the guide states are the values in the code."""
    from ventorum.core.datatypes import SolverSettings
    from ventorum.panel3d import mesh, solver, wake
    from ventorum.solvers import panel3d

    text = GUIDE_PATH.read_text(encoding="utf-8")
    assert f"{solver._FACTOR_BUDGET_HOST_FRACTION * 100:.0f} % of physical system memory" in text
    assert f"{solver._FACTOR_BUDGET_DEVICE_FRACTION * 100:.0f} % of free GPU memory" in text
    assert f"at most {solver._MAX_CONFIGURATIONS} configurations" in text
    assert f"CONTROL_TRANSITION = {mesh.CONTROL_TRANSITION}" in text
    assert f"default: {wake.DEFAULT_WAKE_CHORDS:.0f} times the largest streamwise chord" in text
    assert f"default: {panel3d._DEFAULT_N_CHORD} when None" in text
    assert f"default: {SolverSettings().n_panels})" in text


def test_panel3d_guide_states_the_nominal_gap_and_true_skin_distance() -> None:
    """The gap paragraph calls the threshold a nominal offset and gives the true skin distance."""
    text = GUIDE_PATH.read_text(encoding="utf-8")
    section = text.split("* **Joined surfaces.**")[1].split("* **A surface in another")[0]
    flat = " ".join(section.lower().split())
    assert "skin gap" not in flat
    assert "nominal vertical offset" in flat
    assert "8.75 mm" in flat
    assert "13.1 mm" in flat
    assert "true smallest skin-to-skin distance" in flat


def test_body_gap_threshold_docs_do_not_name_the_private_constant() -> None:
    """The public body pages describe the small-gap threshold without its private name."""
    docs = DOCS_DIR.parent
    for rel in ("user/how_to_panel3d.md", "theory/panel3d.md", "theory/trust_score.md"):
        text = (docs / rel).read_text(encoding="utf-8")
        assert "_PANEL3D_BODY_GAP_RATIO" not in text, rel


def test_body_alone_far_field_note_limit_is_documented() -> None:
    """The pages state that the far-field kernel note applies to lifting-surface results only."""
    docs = DOCS_DIR.parent
    for rel in ("user/how_to_panel3d.md", "user/results.md", "theory/panel3d.md"):
        text = (docs / rel).read_text(encoding="utf-8")
        assert "body-alone result does not get" in text, rel


def test_body_mesh_docs_state_the_checked_fineness_and_the_measured_range() -> None:
    """The pages state the fineness that the tests check and include the measured range."""
    docs = DOCS_DIR.parent
    for rel in ("user/how_to_panel3d.md", "theory/panel3d.md", "theory/trust_score.md"):
        text = (docs / rel).read_text(encoding="utf-8")
        assert "fineness 4 to 16" not in text, rel
        assert "fineness 8" in text, rel


def test_chordwise_bias_matches_the_trust_rule() -> None:
    """The two pages give the lift bias of the default mesh in percent."""
    from ventorum.core.trust import PANEL3D_CHORD_BIAS_COEFFICIENTS
    from ventorum.solvers.panel3d import _DEFAULT_N_CHORD

    lo, hi = (c / _DEFAULT_N_CHORD for c in PANEL3D_CHORD_BIAS_COEFFICIENTS)
    for path in (GUIDE_PATH, DOCS_DIR.parent / "theory" / "ventorum_3dp.md"):
        assert f"{lo:.1f} to {hi:.1f} % low" in path.read_text(encoding="utf-8")


def _flat_text(text: str) -> str:
    """Return the text with each run of white space as one space."""
    return " ".join(text.split())


_BODY_RULE_PHRASES = (
    "until a base-separation model exists",
    "body_blunt_end",
    "at most MODERATE",
    "Allen and Perkins 1951",
    "body-trust-rules",
    "Body mesh error",
    "no base drag and no base lift",
    "without the cap",
)


def test_body_trust_rule_docs_state_the_owner_rules() -> None:
    """The pages state the graded mesh, blunt end, ground and incidence rules of bodies."""
    docs = DOCS_DIR.parent
    for rel in ("user/how_to_panel3d.md", "theory/panel3d.md", "theory/trust_score.md"):
        text = _flat_text((docs / rel).read_text(encoding="utf-8"))
        for phrase in _BODY_RULE_PHRASES:
            assert phrase in text, (rel, phrase)
