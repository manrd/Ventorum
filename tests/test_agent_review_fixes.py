# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Agent tool defects found by a review of the tool interface.

* The airfoil polar tool dropped the validity warnings of the 2D viscous
  solver: a converged false branch with too little circulation came back
  with an empty warning list, and a tool client does not see the warning
  stream of the server.
* The batch tool ranked candidates by rounded display values, so a near tie
  went to the input order instead of the better candidate.
* The Gemini text of a JSON-text control map said that every key of a
  waveform is optional, but ``kind`` is required.
"""

from __future__ import annotations

import json
import warnings

import pytest

import ventorum as vt
from ventorum.agent import call_tool, get_tool_schemas
from ventorum.agent.schemas import build_aircraft_from_spec, build_flight_condition_from_spec, parse_settings


@pytest.mark.slow
def test_airfoil_polar_keeps_the_false_branch_warning(former_sharp_edge):
    """A converged angle on a probable false branch keeps the solver warning in the payload.

    The current sharp-edge equations give the correct solution for this
    input (tests/test_panel2d_sharp.py, NACA 0012, 200 panels, 2 deg). The
    fixture puts back the former equations, which give the false branch.
    The full path from the solver to the payload of the tool stays real.
    """
    from ventorum.airfoil import airfoil

    shape = airfoil("0012", closed_te=True)
    section = "closed NACA 0012\n" + "\n".join(f"{x:.17g} {y:.17g}" for x, y in shape.coords)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = call_tool("ventorum_airfoil_polar",
                        {"section": section, "Re": 1e6, "alphas_deg": [2.0], "n_panels": 200})
    assert res["status"] == "success"
    assert res["converged"] == [True]
    assert any("false numerical branch" in w for w in res["warnings"]), res["warnings"]
    json.dumps(res, allow_nan=False)


def test_batch_ranking_uses_unrounded_objective():
    """Two candidates whose CL differ below the display rounding rank by the true CL."""
    wing = {"span_m": 6.0, "chord_m": 1.0}
    settings = {"n_panels": 8, "n_chord": 2}
    candidates = [{"wing": {**wing, "name": "first", "incidence_deg": 0.0}},
                  {"wing": {**wing, "name": "better", "incidence_deg": 0.000001}}]
    res = call_tool("ventorum_batch_evaluate",
                    {"candidates": candidates, "settings": settings, "objective": "max_CL", "n_jobs": 1})
    raw = [vt.analyze(build_aircraft_from_spec(**c), build_flight_condition_from_spec(None),
                      parse_settings(settings)).totals.CL for c in candidates]
    assert raw[1] > raw[0]
    assert res["rankings"][0]["name"] == "better"
    assert all("_objective" not in row for row in res["rankings"])


def test_gemini_control_map_names_the_required_kind():
    """The Gemini description of a waveform map says that ``kind`` is required."""
    tools = {t["name"]: t for t in get_tool_schemas(format="gemini")}
    text = json.dumps(tools["ventorum_time_response"])
    assert "(kind required" in text
    assert "kind (required):" in text
