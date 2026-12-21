# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Follow-up tests of the 3D panel far-field notes, kernel docstring and adjoint diagnostics."""

from __future__ import annotations

import inspect


def test_influence_matrices_backend_docstring_quotes_the_solver_default() -> None:
    """The kernel docstring names the far_ratio default of the 3D panel solver."""
    from ventorum.panel3d.kernels import influence_matrices_backend
    from ventorum.panel3d.solver import PanelSolver

    default = inspect.signature(PanelSolver.__init__).parameters["far_ratio"].default
    doc = " ".join(inspect.getdoc(influence_matrices_backend).split())
    assert f"The 3D panel solver defaults to {default} and passes its value explicitly" in doc
    assert "defaults to 8.0" not in doc
