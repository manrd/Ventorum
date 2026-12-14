# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Check the trust of the Irodov cases in the ground-effect tool."""

import json
from dataclasses import replace

import pytest

from ventorum.agent import call_tool
import ventorum.agent.tools as tools


_AIRCRAFT = {
    "surfaces": [{"name": "wing", "span_m": 6.0, "chord_m": 1.0, "n_panels": 12}],
    "ref_point_m": [1.0, 0.0, 0.0],
}
_SETTINGS = {"solver": "vlm", "n_panels": 12, "n_chord": 8}


@pytest.mark.parametrize("detail_level", ["summary", "standard", "full"])
@pytest.mark.parametrize("height", [0.102, 1.0])
def test_ground_effect_reports_irodov_step_trust(monkeypatch, detail_level, height):
    """Compare the payload with the real height-derivative trust record."""
    solved = []
    original = tools._irodov_state

    def capture(*args):
        hd, err = original(*args)
        solved.append(hd)
        return hd, err

    monkeypatch.setattr(tools, "_irodov_state", capture)
    payload = call_tool("ventorum_ground_effect", {
        "aircraft": _AIRCRAFT, "heights_m": [height], "alpha_deg": 4.0,
        "settings": _SETTINGS, "detail_level": detail_level,
    })
    payload = json.loads(json.dumps(payload, allow_nan=False))
    assert payload["status"] == "success", payload
    hd = solved[0]
    assert hd is not None
    info = hd.stepped_trust_min
    row = payload["irodov"]["rows"][0]
    assert row["stepped_trust_min"] == info
    if height == 0.102:
        assert info is not None
        assert info["score"] < info["base_score"]
        assert any("lower trust" in note and info["case"] in note for note in payload["irodov"]["notes"])
    else:
        assert info is None
        assert not any("lower trust" in note for note in payload["irodov"]["notes"])
    trust = info if info is not None else {"rating": hd.base.totals.trust.rating,
                                          "score": hd.base.totals.trust.score}
    assert row["trust_rating"] == trust["rating"]
    assert row["trust_score"] == round(trust["score"], 3)
    summary = payload["summary"]
    assert summary["trust_rating_lowest"] == row["trust_rating"]
    assert summary["trust_score_min"] == row["trust_score"]
    assert summary["trust_h_m_at_lowest"] == height
    assert f"Lowest trust {row['trust_rating']} ({row['trust_score']})" in payload["executive_summary"]


def test_ground_effect_irodov_failure_has_no_trust(monkeypatch):
    monkeypatch.setattr(tools, "_irodov_state", lambda *args: (None, "stepped case refused"))
    payload = call_tool("ventorum_ground_effect", {
        "aircraft": _AIRCRAFT, "heights_m": [1.0], "settings": _SETTINGS,
    })
    assert payload["status"] == "success", payload
    row = payload["irodov"]["rows"][0]
    assert row["stepped_trust_min"] is None
    assert row["trust_score"] is None and row["trust_rating"] is None
    assert "stepped case refused" in row["verdict"]
    assert payload["summary"]["trust_score_min"] == payload["rows"][0]["trust_score"]


@pytest.mark.parametrize("only_lowest", [False, True])
def test_ground_effect_summary_uses_only_computed_irodov_trust(monkeypatch, only_lowest):
    """A lower trust at a higher height must enter the summary when computed."""
    original = tools._irodov_state

    def stepped(ac, condition, settings):
        hd, err = original(ac, condition, settings)
        assert hd is not None, err
        info = {"case": "h -", "rating": "UNRELIABLE", "score": 0.2 / condition.h,
                "base_rating": hd.base.totals.trust.rating, "base_score": hd.base.totals.trust.score}
        return replace(hd, stepped_trust_min=info), err

    monkeypatch.setattr(tools, "_irodov_state", stepped)
    if only_lowest:
        n = tools._planned_panels(tools.build_aircraft_from_spec(aircraft=_AIRCRAFT),
                                 tools.parse_settings(_SETTINGS))
        monkeypatch.setattr(tools, "MAX_CALL_WORK", (3 + tools.HEIGHT_DERIVATIVE_SOLVES + 1) * n * n)
    payload = call_tool("ventorum_ground_effect", {
        "aircraft": _AIRCRAFT, "heights_m": [1.0, 2.0], "settings": _SETTINGS,
    })
    assert payload["status"] == "success", payload
    assert payload["summary"]["trust_rating_lowest"] == "UNRELIABLE"
    assert payload["summary"]["trust_score_min"] == (0.2 if only_lowest else 0.1)
    assert payload["summary"]["trust_h_m_at_lowest"] == (1.0 if only_lowest else 2.0)
    rows = payload["irodov"]["rows"]
    assert rows[0]["stepped_trust_min"]["case"] == "h -"
    if only_lowest:
        assert rows[1]["stepped_trust_min"] is None
        assert rows[1]["trust_score"] is None and rows[1]["trust_rating"] is None
    else:
        assert rows[1]["stepped_trust_min"]["case"] == "h -"
        assert any("h=2 m" in note and "lower trust" in note for note in payload["irodov"]["notes"])
