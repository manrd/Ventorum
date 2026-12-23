# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Follow-up tests of the 3D panel far-field notes, kernel docstring and adjoint diagnostics."""

from __future__ import annotations

import inspect

import pytest


def test_influence_matrices_backend_docstring_quotes_the_solver_default() -> None:
    """The kernel docstring names the far_ratio default of the 3D panel solver."""
    from ventorum.panel3d.kernels import influence_matrices_backend
    from ventorum.panel3d.solver import PanelSolver

    default = inspect.signature(PanelSolver.__init__).parameters["far_ratio"].default
    doc = " ".join(inspect.getdoc(influence_matrices_backend).split())
    assert f"The 3D panel solver defaults to {default} and passes its value explicitly" in doc
    assert "defaults to 8.0" not in doc


def test_ground_far_field_note_summary_matches_its_recorded_values() -> None:
    """The ground note figures equal the recorded maxima and its summary rounds them.

    The recorded data are the far-field accuracy tables at ratio 6 against
    exact integration (ground cases). The tables are not in the repository, so
    the test quotes their largest relative errors [%] below. It checks the
    detailed figures of the note against these recorded values and checks that
    the summary rounds the largest detailed value.
    """
    import re

    from ventorum.core.trust import PANEL3D_FAR_FIELD_GROUND_NOTE

    # Largest relative error [%] of the recorded ground cases: lift, moment,
    # induced drag at h/c 0.2 and at h/c 0.1.
    recorded_h02 = (0.004440, 0.034699, 0.007263)
    recorded_h01 = (0.029092, 0.022053, 0.030761)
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
    # The detailed figures round the recorded maxima to their quoted decimals.
    for got, want, half_unit in zip(a02, recorded_h02, (5e-5, 5e-4, 5e-5)):
        assert abs(got - want) <= half_unit, (got, want)
    for got, want in zip(a01, recorded_h01):
        assert abs(got - want) <= 5e-4, (got, want)
    lift_max = max(a02[0], a01[0])
    moment_max = max(a02[1], a01[1])
    drag_max = max(a02[2], a01[2])
    # Each summary value rounds its largest detailed value to the quoted decimals.
    assert abs(lift_summary - lift_max) <= 0.005
    assert abs(lift_summary - drag_max) <= 0.005
    assert abs(moment_summary - moment_max) <= 0.0005


def test_free_air_gradient_has_no_far_field_switch_warning(monkeypatch) -> None:
    """The far-field switch warning appears only in ground effect, where a pair can cross it."""
    import numpy as np

    import ventorum as vt
    from ventorum.sensitivity import panel3d_adjoint as adj

    wing = vt.LiftingSurface(
        name="Wing", semi_span=3.0, is_symmetric=True,
        sections=[vt.WingSection(y_frac=e, chord=1.0, shape="2412") for e in (0.0, 1.0)])
    ac = vt.Aircraft(surfaces=[wing])
    st = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=3)
    monkeypatch.setattr(adj, "_far_margin", lambda unit, cfg=None: 1e-6)
    free = vt.gradients(ac, vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0)), st,
                        outputs=("CL", "Cm"), wrt=("alpha",))
    assert not any("cross the switch" in note for note in free.notes)
    assert any("closest pair is 1e-06" in note for note in free.notes)
    ground = vt.gradients(ac, vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=1.0), st,
                          outputs=("CL", "Cm"), wrt=("alpha",))
    assert any("cross the switch" in note for note in ground.notes)


def _solver_with_far_ratio(monkeypatch, ratio) -> None:
    """Replace the panel solver of the solver module by a subclass with another far_ratio."""
    import ventorum.solvers.panel3d as p3

    class RatioPanelSolver(p3.PanelSolver):
        def __init__(self, *args, **kwargs):
            kwargs["far_ratio"] = ratio
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(p3, "PanelSolver", RatioPanelSolver)


@pytest.mark.parametrize("ground", [True, False])
def test_far_field_note_names_the_active_ratio_when_not_default(monkeypatch, ground) -> None:
    """A non-default finite far_ratio gets a note that names the active ratio, not the default figures."""
    import warnings

    import numpy as np

    import ventorum as vt
    from ventorum.core.datatypes import FlightCondition, LiftingSurface, SolverSettings, WingSection
    from ventorum.core.trust import PANEL3D_FAR_FIELD_FREE_AIR_NOTE, PANEL3D_FAR_FIELD_GROUND_NOTE

    wing = LiftingSurface(
        name="Wing", semi_span=4.0, is_symmetric=True,
        sections=[WingSection(y_frac=g, chord=1.0, shape="0012") for g in (0.0, 1.0)])
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(3.0), h=0.20 if ground else None)
    settings = SolverSettings(solver_type="panel3d", n_panels=8 if ground else 82,
                              n_chord=6 if ground else 4)
    _solver_with_far_ratio(monkeypatch, 5.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = vt.analyze(wing, condition=cond, settings=settings)
    notes = list(res.details["notes"])
    assert PANEL3D_FAR_FIELD_GROUND_NOTE not in notes
    assert PANEL3D_FAR_FIELD_FREE_AIR_NOTE not in notes
    active = [n for n in notes if "far_ratio=5" in n and "default ratio 6" in n]
    assert len(active) == 1, notes
    assert "0.1 %" not in active[0] and "0.035 %" not in active[0]
    assert any(active[0] == w for w in res.totals.trust.warnings)
    assert not any(issubclass(w.category, RuntimeWarning) and "far-field" in str(w.message).lower()
                   for w in caught)


@pytest.mark.parametrize("use_symmetry", [True, False])
def test_panel_forward_mismatch_uses_the_vector_scale_rule(use_symmetry) -> None:
    """Symmetry-zero outputs give a small panel forward_mismatch with the vector scale."""
    import numpy as np

    import ventorum as vt

    wing = vt.LiftingSurface(
        name="Wing", semi_span=3.0, is_symmetric=True,
        sections=[vt.WingSection(y_frac=e, chord=1.0, shape="2412") for e in (0.0, 1.0)])
    ac = vt.Aircraft(surfaces=[wing])
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    st = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=3, use_symmetry=use_symmetry)
    grad = vt.gradients(
        ac, cond, st, outputs=("CL", "CY", "CDi", "Cl", "Cm", "Cn"), wrt=("alpha",))
    assert np.isfinite(grad.forward_mismatch)
    assert grad.forward_mismatch <= 1e-10, grad.forward_mismatch
