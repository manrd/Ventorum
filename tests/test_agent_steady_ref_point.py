# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The steady derivative agent tools keep the lateral moment reference coordinate.

With ``aircraft.ref_point_m = [x, y, z]`` and ``y != 0`` the tools
``ventorum_stability_derivatives`` and ``ventorum_derivative_matrix`` must
use ``[x_cg_m, y, z]``, as the library and the unsteady tools do. They used
``[x_cg_m, 0, z]``, so the rolling moment of the offset reference was lost.
"""

from __future__ import annotations

import pytest

from ventorum.agent import call_tool

_SETT = {"n_panels": 4, "n_chord": 4}
_FC = {"V_inf_m_s": 25.0, "alpha_deg": 4.0, "beta_deg": 2.0}
_B_REF = 6.0


def _aircraft(y_ref: float) -> dict:
    return {"surfaces": [{"name": "wing", "span_m": _B_REF, "chord_m": 1.0}], "ref_point_m": [0.25, y_ref, 0.0]}


def _run(tool: str, y_ref: float) -> dict:
    out = call_tool(tool, {"aircraft": _aircraft(y_ref), "flight_condition": _FC, "settings": _SETT})
    assert out["status"] == "success", out.get("error")
    return out


def test_derivative_matrix_keeps_y_ref():
    """An offset y_ref moves Cl_alpha by CL_alpha * y_ref / b_ref (lift acts left of the reference)."""
    centred = _run("ventorum_derivative_matrix", 0.0)["matrix"]
    offset = _run("ventorum_derivative_matrix", 0.5)["matrix"]
    d_cl_alpha = offset["Cl"]["alpha_per_rad"] - centred["Cl"]["alpha_per_rad"]
    expected = centred["CL"]["alpha_per_rad"] * 0.5 / _B_REF
    # The drag and side force add a small part; the lift part dominates.
    assert d_cl_alpha == pytest.approx(expected, rel=0.02)
    assert offset["CL"]["alpha_per_rad"] == pytest.approx(centred["CL"]["alpha_per_rad"], rel=1e-9)


def test_stability_derivatives_keep_y_ref():
    """The stability tool uses the same reference as the derivative matrix tool."""
    centred = _run("ventorum_stability_derivatives", 0.0)["stability_derivatives"]
    offset = _run("ventorum_stability_derivatives", 0.5)["stability_derivatives"]
    matrix = _run("ventorum_derivative_matrix", 0.5)["matrix"]
    assert offset["Cl_beta_per_rad"] != pytest.approx(centred["Cl_beta_per_rad"], abs=1e-4)
    assert offset["Cl_beta_per_rad"] == pytest.approx(matrix["Cl"]["beta_per_rad"], abs=2e-6)
    # Pitch quantities do not depend on y_ref.
    assert offset["static_margin_fraction"] == pytest.approx(centred["static_margin_fraction"], abs=1e-9)
