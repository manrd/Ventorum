"""History stall checks at unresolved open control slits."""

from __future__ import annotations

import numpy as np
import pytest

import ventorum as vt
from ventorum.geometry.lattice import build_lattice
from ventorum.unsteady import derivatives, flight, response

pytestmark = pytest.mark.usefixtures("open_slit")


def _aircraft(*, slit=True):
    controls = [vt.ControlSurface(
        name="flap", eta_start=0.05, eta_end=0.45, hinge_x_c=0.72,
        deflection=np.radians(8.0),
    )]
    if slit:
        controls.append(vt.ControlSurface(
            name="ail", eta_start=0.5, eta_end=0.95, hinge_x_c=0.76,
            deflection=np.radians(4.0), symmetric=False,
        ))
    wing = vt.LiftingSurface(name="wing", semi_span=4.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.2, x_le=0.0, z_le=0.0, twist=np.radians(2.0)),
        vt.WingSection(y_frac=0.45, chord=1.1, x_le=0.1, z_le=0.05),
        vt.WingSection(y_frac=1.0, chord=0.6, x_le=0.6, z_le=0.3, twist=np.radians(-1.0)),
    ], controls=controls)
    return vt.Aircraft(surfaces=[wing])


def _surface_joint_aircraft():
    """Return two surfaces with an open slit at their shared edge."""
    def surface(y, controls):
        return vt.LiftingSurface(
            name="wing", semi_span=2.0, is_symmetric=False, position=np.array([0.0, y, 0.0]),
            sections=[vt.WingSection(y_frac=e, chord=1.0) for e in (0.0, 1.0)], controls=controls,
        )

    flap = vt.ControlSurface("flap", 0.5, 1.0, 0.75, np.radians(8.0))
    return vt.Aircraft(surfaces=[surface(0.0, [flap]), surface(2.0, [])])


def _run(*, n_chord=3, kind="time_response", slit=True, gust=None, surface_joint=False, n_steps=4):
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=n_chord,
                                 chord_spacing="uniform")
    aircraft = _aircraft(slit=slit)
    if surface_joint:
        aircraft = _surface_joint_aircraft()
        settings = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=n_chord,
                                     spacing="uniform", chord_spacing="uniform")
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    kwargs = dict(n_steps=n_steps, dt=0.01, initial_wake="steady", store="loads", gust=gust)
    if kind == "free_flight":
        kwargs.update(mass=1000.0, inertia=np.eye(3) * 1000.0, gravity=0.0, dofs=())
    return getattr(vt, kind)(aircraft, condition, settings, **kwargs)


def _slit_note(result):
    notes = [note for note in result.trust_notes if "excluded" in note and "open slit" in note]
    assert len(notes) == 1
    assert notes[0] in result.trust.warnings
    assert "wing" in notes[0]
    assert "strip" in notes[0]
    return notes[0]


@pytest.mark.parametrize("n_chord", [3, 8])
@pytest.mark.parametrize("kind", ["time_response", "free_flight"])
def test_held_slit_state_keeps_steady_trust(n_chord, kind):
    """A held sealed edge keeps steady trust without a false stall penalty."""
    result = _run(n_chord=n_chord, kind=kind)
    lattice = result.base.details["lattice"]
    assert derivatives._history_slit_strips(lattice).size == 0
    assert not any("open slit" in note for note in lattice.mesh_warnings)
    assert any("sealed by a transition strip" in note for note in lattice.mesh_warnings)
    assert result.trust.score == result.base.totals.trust.score
    assert result.trust.rating == result.base.totals.trust.rating
    assert result.trust.factors == result.base.totals.trust.factors
    assert result.trust.factors["stall_proximity"] == 0.0
    assert not any("excluded" in note for note in result.trust_notes)
    assert not any("Severe stall risk" in note for note in result.trust_notes)


def test_strong_gust_on_slit_wing_still_lowers_trust():
    held = _run(surface_joint=True)
    # The short gust approaches stall. The existing mesh penalty already
    # limits the score more than this pressure peak does.
    field = vt.one_minus_cosine(18.0, length=2.0)
    short = _run(surface_joint=True, gust=field, n_steps=12)
    assert 0.0 < short.trust.factors["stall_proximity"] < 0.5
    assert short.trust.score == held.trust.score
    _slit_note(short)
    # A longer gust gives the pressure time to reach the stall limit.
    field = vt.one_minus_cosine(18.0, length=4.0)
    early = _run(surface_joint=True, gust=field)
    # The two strips at the joint (3 and 4) have loads between those of their
    # neighbours, or a little above. A false force of their legs gave the
    # strip 3 a coefficient of 2.2 here, in place of 1.4.
    np.testing.assert_allclose(early.strip_cl[:, 3], early.strip_cl[:, 2], rtol=0.05)
    assert np.all((early.strip_cl[:, 5] < early.strip_cl[:, 4]) & (early.strip_cl[:, 4] < early.strip_cl[:, 3]))
    assert early.trust.factors["stall_proximity"] == held.trust.factors["stall_proximity"]
    _slit_note(early)
    gust = _run(surface_joint=True, gust=field, n_steps=12)
    np.testing.assert_array_equal(gust.strip_cl[:early.time.size], early.strip_cl)
    assert gust.trust.score < held.trust.score
    assert gust.trust.factors["stall_proximity"] > held.trust.factors["stall_proximity"]
    assert any("stall" in note and "History peak at t =" in note for note in gust.trust_notes)
    _slit_note(gust)


def test_plain_flap_and_all_loads_keep_original_values(monkeypatch):
    slit = _run(surface_joint=True)
    plain = _run(slit=False)
    _slit_note(slit)
    assert not any("excluded" in note for note in plain.trust_notes)
    builder = derivatives._build_unsteady_trust

    def original_history(base_trust, **kwargs):
        kwargs.pop("lattice", None)
        return builder(base_trust, **kwargs)

    monkeypatch.setattr(response, "_build_unsteady_trust", original_history)
    monkeypatch.setattr(flight, "_build_unsteady_trust", original_history)
    original_slit = _run(surface_joint=True)
    original_plain = _run(slit=False)
    assert plain.trust == original_plain.trust
    assert plain.trust_notes == original_plain.trust_notes
    for actual, original in ((slit, original_slit), (plain, original_plain)):
        assert actual.base.totals == original.base.totals
        for name in ("CL", "CD", "CY", "Cl", "Cm", "Cn", "strip_cl"):
            assert getattr(actual, name).tobytes() == getattr(original, name).tobytes()


@pytest.mark.parametrize("peak", [0.2, -2.0, 2.0])
def test_slit_mask_keeps_polar_limits_aligned_and_checks_other_strips(peak):
    settings = vt.SolverSettings(n_panels=4, n_chord=8, spacing="uniform")
    lattice = build_lattice(_surface_joint_aircraft(), settings, n_chord=8)
    excluded = np.array([3, 4])
    np.testing.assert_array_equal(derivatives._history_slit_strips(lattice), excluded)
    keep = np.ones(lattice.n_strips, dtype=bool)
    keep[excluded] = False
    polar = vt.TabulatedAirfoil(
        alpha=np.radians([-20.0, -10.0, 0.0, 10.0, 20.0]),
        Cl_data=np.array([-0.5, -1.0, 0.0, 1.0, 0.5]), Cd_data=np.full(5, 0.01),
    )
    # Different polars across the excluded boundary expose an index shift.
    airfoils = [vt.LinearAirfoil() for _ in range(lattice.n_strips)]
    airfoils[6] = polar
    cl = np.full((2, lattice.n_strips), 0.2)
    cl[:, excluded] = 20.0
    cl[1, 6] = peak
    angles = cl / (2 * np.pi)
    cl_before, angles_before = cl.copy(), angles.copy()
    base = vt.TrustScore()
    kwargs = dict(n_chord=8, dx_te_ratio=np.ones(lattice.n_strips), k_values=np.zeros(1),
                  wake_chords=5.0, history_time=np.array([0.0, 0.1]))
    actual, notes = derivatives._build_unsteady_trust(
        base, strip_cl=cl, alpha_eff=angles, airfoils=airfoils, lattice=lattice, **kwargs,
    )
    expected, expected_notes = derivatives._build_unsteady_trust(
        base, strip_cl=cl[:, keep], alpha_eff=angles[:, keep],
        airfoils=[af for af, retained in zip(airfoils, keep, strict=True) if retained], **kwargs,
    )
    assert actual.factors == expected.factors
    assert actual.score == expected.score
    assert [note for note in notes if "excluded" not in note] == expected_notes
    assert len([note for note in notes if "excluded" in note]) == 1
    assert base.warnings == []
    np.testing.assert_array_equal(cl, cl_before)
    np.testing.assert_array_equal(angles, angles_before)


def test_surface_joint_mask_uses_surface_indices_and_keeps_sealed_edges():
    ac = _surface_joint_aircraft()
    settings = vt.SolverSettings(n_panels=4, n_chord=8, spacing="uniform")
    lattice = build_lattice(ac, settings, n_chord=8)
    assert any("surface joint" in note and "open slit" in note for note in lattice.mesh_warnings)
    np.testing.assert_array_equal(derivatives._history_slit_strips(lattice), [3, 4])
    ac.surfaces[0].controls[0].deflection = 0.0
    sealed = build_lattice(ac, settings, n_chord=8)
    assert derivatives._history_slit_strips(sealed).size == 0
