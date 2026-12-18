"""Trust notes of an explicit coarse chordwise VLM grid on cambered surfaces.

An explicit grid with fewer than 16 chordwise panels per side can change the
sign of the pitching moment on a cambered main surface (chordwise mesh study on
NACA 23012 at aspect ratio 40 with 4 uniform rows). The note adds no penalty.
A cambered non-main surface keeps the parent mean-line note. The automatic
grid uses at least 16 rows on a surface with a mean line, and a flat mean line
has no camber to resolve.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.core.trust import (
    _VLM_CAMBER_MIN_N_CHORD,
    _camber_chord_note,
    evaluate_aerodynamic_trust,
)
from ventorum.solvers.lattice_base import DEFAULT_N_CHORD

_KEY = "Explicit chordwise grid"
_PARENT_KEY = "resolve the camber moment"


def _wing(shape: str | None, semi_span: float = 4.0) -> vt.Aircraft:
    """Return a rectangular wing with the given section shape."""
    return vt.Aircraft(surfaces=[vt.LiftingSurface(
        name="wing", semi_span=semi_span,
        sections=[vt.WingSection(y_frac=e, chord=1.0, shape=shape) for e in (0.0, 1.0)],
    )], ref_point=np.array([0.25, 0.0, 0.0]))


def _wing_with_tail(main_shape: str | None, tail_shape: str | None) -> vt.Aircraft:
    """Return a rectangular main wing and a smaller tail behind it."""
    return vt.Aircraft(surfaces=[
        vt.LiftingSurface(
            name="wing", semi_span=4.0,
            sections=[vt.WingSection(y_frac=e, chord=1.0, shape=main_shape) for e in (0.0, 1.0)],
        ),
        vt.LiftingSurface(
            name="tail", semi_span=1.0, position=np.array([3.0, 0.0, 0.0]),
            sections=[vt.WingSection(y_frac=e, chord=0.4, shape=tail_shape) for e in (0.0, 1.0)],
        ),
    ], ref_point=np.array([0.25, 0.0, 0.0]))


def _solve(ac: vt.Aircraft, n_chord: int | None) -> vt.SolverResult:
    """Solve at 2 deg on the CPU with the explicit chordwise count (None: auto)."""
    settings = vt.SolverSettings(n_panels=4, n_chord=n_chord, spacing="uniform")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return vt.VortexLatticeSolver().solve(
            ac, vt.FlightCondition(V_inf=30.0, alpha=np.radians(2.0)), settings,
        )


def _coarse_notes(result: vt.SolverResult) -> list[str]:
    return [w for w in result.totals.trust.warnings if _KEY in w]


def _parent_notes(result: vt.SolverResult) -> list[str]:
    return [w for w in result.totals.trust.warnings if _PARENT_KEY in w]


def test_threshold_constant():
    assert _VLM_CAMBER_MIN_N_CHORD == 16


@pytest.mark.parametrize("shape", ["23012", "2412"])
def test_cambered_explicit_4_row_gets_note(shape):
    result = _solve(_wing(shape), n_chord=4)
    assert result.details["lattice"].n_chord == 4
    note = _camber_chord_note(4, "wing")
    assert _coarse_notes(result) == [note]
    assert note.startswith("[wing] ")
    assert "Repeat the case with at least 16 chord rows." in note
    assert note in result.details["notes"]


@pytest.mark.parametrize("shape", ["23012", "2412"])
def test_coarse_note_names_the_surface(shape):
    ac = _wing(shape)
    ac.surfaces[0].name = "Main"
    result = _solve(ac, n_chord=4)
    notes = _coarse_notes(result)
    assert len(notes) == 1
    assert notes[0].startswith("[Main] ")
    assert "[Main]" in notes[0]
    assert notes[0] in result.details["notes"]


@pytest.mark.parametrize("shape", ["23012", "2412"])
def test_explicit_15_row_gets_note(shape):
    result = _solve(_wing(shape), n_chord=15)
    assert result.details["lattice"].n_chord == 15
    assert _coarse_notes(result) == [_camber_chord_note(15, "wing")]


@pytest.mark.parametrize("shape", ["23012", "2412"])
@pytest.mark.parametrize("n_chord", [16, 32, None])
def test_explicit_16_or_more_and_default_do_not_warn(shape, n_chord):
    result = _solve(_wing(shape), n_chord=n_chord)
    expected = _VLM_CAMBER_MIN_N_CHORD if n_chord is None else n_chord
    assert result.details["lattice"].n_chord == expected
    assert not _coarse_notes(result)


@pytest.mark.parametrize("shape", [None, "0012"])
def test_uncambered_explicit_4_row_does_not_warn(shape):
    result = _solve(_wing(shape), n_chord=4)
    assert result.details["lattice"].n_chord == 4
    assert not _coarse_notes(result)


@pytest.mark.parametrize("main_shape", [None, "0012", "23012"])
def test_cambered_tail_keeps_parent_mean_line_note(main_shape):
    result = _solve(_wing_with_tail(main_shape, "23012"), n_chord=4)
    tail_notes = _parent_notes(result)
    assert len(tail_notes) == 1
    note = tail_notes[0]
    assert note.startswith("[tail] ")
    assert "The mean line has 4 chordwise panels." in note
    assert "Use at least 16 to resolve the camber moment." in note
    assert "replaces the polar Cm0 with the moment of the panel loads" in note
    assert note in result.details["notes"]
    main_notes = _coarse_notes(result)
    if main_shape == "23012":
        assert main_notes == [_camber_chord_note(4, "wing")]
    else:
        assert not main_notes


@pytest.mark.parametrize("main_shape", [None, "23012"])
@pytest.mark.parametrize("tail_shape", [None, "0012"])
def test_uncambered_tail_does_not_warn(main_shape, tail_shape):
    result = _solve(_wing_with_tail(main_shape, tail_shape), n_chord=4)
    assert not _parent_notes(result)
    assert not any(w.startswith("[tail] ") and "camber moment" in w for w in result.totals.trust.warnings)
    main_notes = _coarse_notes(result)
    if main_shape == "23012":
        assert main_notes == [_camber_chord_note(4, "wing")]
    else:
        assert not main_notes


def test_explicit_16_row_cambered_tail_does_not_warn():
    result = _solve(_wing_with_tail(None, "23012"), n_chord=16)
    assert result.details["lattice"].n_chord == 16
    assert not _parent_notes(result)
    assert not _coarse_notes(result)


def test_default_uncambered_grid_does_not_warn():
    result = _solve(_wing(None), n_chord=None)
    assert result.details["lattice"].n_chord == DEFAULT_N_CHORD
    assert not _coarse_notes(result)


def test_note_does_not_change_the_score_or_factors():
    base = dict(AR=8.0, CL=0.3, CDi=0.002, n_panels=4, max_sweep_rad=0.0, solver_type="vlm", n_chord=4)
    without = evaluate_aerodynamic_trust(**base)
    with_note = evaluate_aerodynamic_trust(**base, notes=[_camber_chord_note(4, "wing")])
    assert without.score == with_note.score
    assert without.rating == with_note.rating
    assert without.factors == with_note.factors
    # The note is a warning only: it does not add a penalty factor.
    assert all(value == 0.0 for key, value in without.factors.items() if key != "error_model")


def test_note_in_serialized_and_agent_trust_text():
    from ventorum.agent.tools import wing_analysis

    result = _solve(_wing("23012"), n_chord=4)
    note = _camber_chord_note(4, "wing")
    payload = result.to_dict()
    assert note in payload["totals"]["trust"]["warnings"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = wing_analysis(
            wing={"span_m": 8.0, "chord_m": 1.0, "shape": "23012"},
            flight_condition={"alpha_deg": 2.0},
            settings={"solver": "vlm", "n_panels": 4, "n_chord": 4, "spacing": "uniform"},
            detail_level="summary",
        )
    assert out["status"] == "success"
    assert any(_KEY in warning and "at least 16 chord rows" in warning
               for warning in out["trust"]["warnings"])


@pytest.mark.gpu
def test_gpu_parity_carries_the_note():
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    ac = _wing("23012")
    note = _camber_chord_note(4, "wing")
    old_device, old_precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("cpu")
        gpu.set_precision("float64")
        cpu = _solve(ac, n_chord=4)
        gpu.set_device("gpu")
        gpu.set_precision("float64")
        result = _solve(ac, n_chord=4)
    finally:
        gpu.set_device(old_device)
        gpu.set_precision(old_precision)
    assert result.details.get("device") == "gpu"
    assert note in cpu.totals.trust.warnings
    assert note in result.totals.trust.warnings
    assert result.totals.trust.score == pytest.approx(cpu.totals.trust.score)
    assert result.totals.trust.rating == cpu.totals.trust.rating
