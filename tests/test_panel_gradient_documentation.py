"""Check corrections to panel and gradient documentation."""

from pathlib import Path

import pytest


@pytest.mark.parametrize("path,stale", [
    ("ventorum/solvers/panel3d.py", "has no cost model of its own yet"),
    ("ventorum/panel3d/solver.py", "opt-in Krylov"),
    ("ventorum/panel3d/cache.py", "results of a cached solve are bit-identical"),
    ("docs/theory/ventorum_3dp.md", "and the thresholds of the vortex lattice"),
    ("docs/theory/panel3d_controls.md", "forward of x = 1 for any deflection"),
    ("docs/theory/gradients.md", "factor of `A` gives `G` and every adjoint"),
    ("docs/user/how_to_gradients.md", "n_solves == 1"),
])
def test_panel_and_gradient_docs_remove_stale_claims(path, stale):
    root = Path(__file__).resolve().parents[1]
    text = " ".join((root / path).read_text(encoding="utf-8").split())
    assert stale not in text
