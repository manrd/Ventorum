# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Regression tests of two agent-tool defects.

1. The airfoil polar tool matched each requested angle to the first solved
   angle within 1e-4 deg, so two close requested angles got the same row.
2. The stability tool checked the work budget on the mesh of the base
   case, before the shared chordwise count of the perturbed cases was
   known, so a call above the budget could start its solves.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from ventorum.agent import call_tool, tools
from ventorum.agent.schemas import build_aircraft_from_spec, make_flight_condition, parse_condition, parse_settings
from ventorum.agent.tools import _match_angles


def test_match_angles_takes_the_closest_row_and_never_reuses_a_row():
    solved = np.array([0.0, 9e-5, 2.0])
    assert _match_angles([0.0, 9e-5, 2.0], solved) == [0, 1, 2]
    assert _match_angles([9e-5, 0.0], solved) == [1, 0]
    # Two requested angles that match one solved row: the closer one keeps it.
    assert _match_angles([2.0, 2.00005], np.array([2.0])) == [0, None]
    assert _match_angles([3.0], solved) == [None]


def test_stability_tool_refuses_when_the_shared_mesh_is_above_the_budget():
    args = {
        "wing": {"span_m": 6.0, "chord_m": 1.0},
        "flight_condition": {"V_inf_m_s": 25.0, "alpha_deg": 0.0, "h_m": 0.1},
        "settings": {"n_panels": 180},
    }
    ac = build_aircraft_from_spec(wing=args["wing"])
    c = parse_condition(args["flight_condition"])
    sett = parse_settings(args["settings"])
    cases = [(0, 0), (0.5, 0), (-0.5, 0), (0, 1), (0, -1)]
    shared, _ = tools._common_settings(
        ac, sett, tools._strip_count(ac, sett),
        [make_flight_condition(c, alpha_deg=a, beta_deg=b) for a, b in cases],
    )
    fc = make_flight_condition(c)
    n_solves = 5 + tools.HEIGHT_DERIVATIVE_SOLVES
    # The case of the defect: the base mesh passes the budget, the shared mesh does not.
    assert n_solves * tools._planned_panels(ac, sett, fc) ** 2 <= tools.MAX_CALL_WORK
    assert n_solves * tools._planned_panels(ac, shared, fc) ** 2 > tools.MAX_CALL_WORK
    solves = []

    def no_solve(*a, **k):
        solves.append(1)
        raise RuntimeError("a solve started")

    with patch.object(tools.vt, "analyze", no_solve):
        out = call_tool("stability_derivatives", args)
    assert not solves
    assert out["error"]["type"] == "invalid_input"
