"""Regression tests: round-off control gaps and hinges, history trust bands, wake core cache bound."""

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.core.errors import InputError
from ventorum.core.trust import uncertainty_bands
from ventorum.geometry.lattice import build_lattice
from ventorum.unsteady import timedomain

pytestmark = pytest.mark.filterwarnings("ignore")


def _wing(controls, sections=None):
    """Build a wing of semi-span 4 m with the given controls."""
    sections = sections or [vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)]
    return vt.Aircraft(surfaces=[vt.LiftingSurface(name="W", semi_span=4.0, sections=sections, controls=controls)])


def test_round_off_control_gap_is_touching():
    """A gap of round-off size between two controls does not hang the lattice build."""
    ac = _wing([vt.ControlSurface("a", 0.0, 0.1 + 0.2, hinge_x_c=0.75),
                vt.ControlSurface("b", 0.3, 1.0, hinge_x_c=0.75)])
    settings = vt.SolverSettings(solver_type="vlm", n_panels=10, spacing="uniform")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build_lattice(ac, settings, n_chord=4)
    assert not any("control gap" in str(w.message) for w in caught)


def test_round_off_hinges_are_one_hinge_on_a_shared_strip():
    """Hinges that differ by round-off on a shared strip are one hinge, not a refusal or a hang."""
    sections = [vt.WingSection(0.0, 1.0), vt.WingSection(3.0 / 7.0, 1.0), vt.WingSection(4.0 / 7.0, 0.9),
                vt.WingSection(1.0, 0.7)]
    ac = _wing([vt.ControlSurface("a", 0.0, 0.5, hinge_x_c=0.7),
                vt.ControlSurface("b", 0.5, 1.0, hinge_x_c=0.1 * 7)], sections)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=7, spacing="uniform")
    lattice = build_lattice(ac, settings, n_chord=10, chord_spacing="uniform")
    assert lattice.n_chord == 10


def test_close_shared_hinges_are_refused():
    """Two close hinges on one strip are refused with both names and a count."""
    sections = [vt.WingSection(0.0, 1.0), vt.WingSection(3.0 / 7.0, 1.0), vt.WingSection(4.0 / 7.0, 0.9),
                vt.WingSection(1.0, 0.7)]
    settings = vt.SolverSettings(solver_type="vlm", n_panels=7, spacing="uniform")
    ac = _wing([vt.ControlSurface("a", 0.0, 0.5, hinge_x_c=0.7),
                vt.ControlSurface("b", 0.5, 1.0, hinge_x_c=0.7001)], sections)
    with pytest.raises(InputError, match=r"x/c = 0.7 \('a'\) and x/c = 0.7001 \('b'\).*n_chord = 4\. "
                                         r"Use n_chord = 2501 or more"):
        build_lattice(ac, settings, n_chord=4, chord_spacing="uniform")
    # A larger gap resolves at the count of the message.
    ac = _wing([vt.ControlSurface("a", 0.0, 0.5, hinge_x_c=0.7),
                vt.ControlSurface("b", 0.5, 1.0, hinge_x_c=0.75)], sections)
    with pytest.raises(InputError, match="Use n_chord = 5 or more"):
        build_lattice(ac, settings, n_chord=4, chord_spacing="uniform")
    lat = build_lattice(ac, settings, n_chord=5, chord_spacing="uniform")
    nodes = np.cumsum(lat.panel_length.reshape(-1, 5), axis=1) / lat.chord[:, None]
    shared = nodes[np.isclose(abs(lat.eta), 0.5)]
    assert len(shared) == 2
    for h in (0.7, 0.75):
        assert np.all(np.min(abs(shared - h), axis=1) < 1e-14)


def test_history_trust_bands_follow_the_lowered_score():
    """When the history check lowers the score, the bands are those of the new score."""
    w = vt.LiftingSurface(name="W", semi_span=3.0, sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])
    ac = vt.Aircraft(surfaces=[w])
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(6.0))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4)
    from ventorum.unsteady.gusts import one_minus_cosine

    gust = one_minus_cosine(amplitude=12.0, length=6.0, direction="vertical", x_front=-1.0, V_inf=30.0)
    res = vt.time_response(ac, cond, settings, n_steps=40, gust=gust, initial_wake="steady")
    base = res.base.totals
    assert res.trust.score < base.trust.score
    expected = uncertainty_bands(base.CL, base.CDi, getattr(base, "CD_total", None), res.trust.score)
    assert (res.trust.uncertainty_CL, res.trust.uncertainty_CDi, res.trust.uncertainty_LD) == expected


def test_wake_core_cache_keeps_only_full_chunks_under_the_cap(monkeypatch):
    """The wake core cache stores only full wake chunks and stays under the byte cap."""
    monkeypatch.setattr(timedomain, "_MAX_CACHE_BYTES", 2_000_000)
    cache = timedomain._WakeCoreCache(n_strips=5, backend="numpy")
    rc = np.full((300, 5), 0.01)
    for n_chunk in list(range(1, timedomain._WAKE_ROW_CHUNK)) + [timedomain._WAKE_ROW_CHUNK]:
        for i0 in range(0, 300, 100):
            cache.get(rc, n_chunk, i0, min(300, i0 + 100))
    widths = {key[1] for key in cache._blocks}
    # Full chunks and the partial width of the current step only.
    # The last partial width before the full chunks was _WAKE_ROW_CHUNK - 1.
    assert widths == {timedomain._WAKE_ROW_CHUNK - 1, timedomain._WAKE_ROW_CHUNK}
    assert cache._bytes <= 2_000_000
