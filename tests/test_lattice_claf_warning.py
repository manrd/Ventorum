"""Check the lift slope warning on a fresh and a cached lattice."""

import numpy as np
import pytest

import ventorum as vt


def test_claf_warning_survives_cache_hit():
    """Each solve emits the clamp warning and keeps it in the trust report."""
    wing = vt.LiftingSurface(
        name="Wing", semi_span=5.0,
        sections=[vt.WingSection(eta, 1.0, airfoil=vt.LinearAirfoil(a0=15.0)) for eta in (0.0, 1.0)],
    )
    flow = vt.FlightCondition(V_inf=50.0, alpha=np.radians(5.0))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=1)
    calls = []
    for _ in range(2):
        with pytest.warns(RuntimeWarning, match="Section lift slope a0 outside") as caught:
            result = vt.analyze(wing, flow, settings)
        messages = [str(w.message) for w in caught if "Section lift slope a0 outside" in str(w.message)]
        assert len(messages) == 1
        calls.append((result, messages[0]))
    assert calls[0][1] == calls[1][1]
    for result, message in calls:
        assert message in result.details["lattice"].mesh_warnings
        assert message in result.totals.trust.warnings
