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


def test_ground_far_field_note_summary_matches_its_recorded_values() -> None:
    """The ground note summary quotes the largest moment error of its detailed values."""
    import re

    from ventorum.core.trust import PANEL3D_FAR_FIELD_GROUND_NOTE

    text = PANEL3D_FAR_FIELD_GROUND_NOTE
    summary = re.search(
        r"within about ([\d.]+) % in lift and induced drag and about ([\d.]+) % in the moment "
        r"in the tested ground cases", text)
    assert summary, text
    lift_summary, moment_summary = (float(v) for v in summary.groups())
    h02 = re.search(r"h/c 0\.2: ([\d.]+) % in lift, ([\d.]+) % in the moment and ([\d.]+) % in "
                    r"induced drag", text)
    h01 = re.search(r"h/c 0\.1: ([\d.]+) %, ([\d.]+) % and ([\d.]+) %", text)
    assert h02 and h01, text
    a02 = [float(v) for v in h02.groups()]
    a01 = [float(v) for v in h01.groups()]
    lift_max = max(a02[0], a01[0])
    moment_max = max(a02[1], a01[1])
    drag_max = max(a02[2], a01[2])
    # Each summary value rounds its largest detailed value to the quoted decimals.
    assert abs(lift_summary - lift_max) <= 0.005
    assert abs(lift_summary - drag_max) <= 0.005
    assert abs(moment_summary - moment_max) <= 0.005
