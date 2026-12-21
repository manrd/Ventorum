"""F9 regression: the opened-edge solve cannot reuse a closed-section sweep seed."""

from types import SimpleNamespace

import numpy as np

from ventorum.airfoil import airfoil
from ventorum.panel2d import viscous


def _sharp(code, panels):
    return airfoil(code, n_points=panels + 1, closed_te=True).repanel(n_panels=panels)


def test_opened_edge_solve_drops_the_closed_section_seed(monkeypatch):
    shape = _sharp("4412", 60)
    setup = SimpleNamespace(sys=SimpleNamespace(nodes_ref=shape.coords, alpha=4.0,
                                                layout=SimpleNamespace(sharp=[True])))
    lost = SimpleNamespace(converged=False, reason="the test stops the opened solve", state=None)
    seen = {}

    def cold(body, alpha, re, tol, max_iter, kw, bk=None, ctl=None, cache=None):
        seen["cache"] = dict(cache) if cache is not None else None
        seen["body"] = np.asarray(body)
        return setup, lost

    monkeypatch.setattr(viscous, "_cold_path", cold)
    row = {"alpha": 4.0, "Cl": 0.89, "Cd": 0.008, "Cm": -0.09, "reason": "converged",
           "details": {"two_solutions": {"note": "two converged solutions.", "check_work": {
               "route": "cold start at the angle", "newton_iterations": 0, "linear_solves": 0,
               "newton_solves": 0}}}}
    other = {"Cl": 0.90, "Cd": 0.008, "Cm": -0.09}
    cache = {"detect_two_solutions": True, "zero_lift": 0.12, "smoothed": False,
             (0.12, "length"): ("closed_setup", "closed_state")}
    viscous._opened_edge_solve(setup, row, other, None, 1e6, 1e-6, 50, {}, None,
                               viscous.StopRules(), cache)
    assert seen["cache"] is not None
    assert "zero_lift" not in seen["cache"]
    assert (0.12, "length") not in seen["cache"]
    assert seen["cache"]["detect_two_solutions"] is True
