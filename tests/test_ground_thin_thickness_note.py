"""The ground proximity text of each solver: section thickness and viscous flow in the gap."""

import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.polar_table import PolarTable
from ventorum.core.errors import ValidityError
from ventorum.core.trust import evaluate_aerodynamic_trust
from ventorum.solvers.factory import make_solver
from ventorum.viscous import alpha_correction

# The solvers that can give a result below h/c 0.3. The lifting lines refuse
# these heights (see test_lifting_lines_refuse_these_heights).
LATTICE_SOLVERS = ("vlm", "viscous_vlm")
PANEL_SOLVERS = ("panel3d", "3dp", "viscous_panel3d")
GAPS = (0.05, 0.2, 0.29, 0.31, 0.5)
THICK_SENTENCE = "At low lift, a real thick section gains less lift here, or loses lift."
THIN_LIMIT = "The ground model uses thin-wing theory without thickness or viscous effects in the gap."
GROUND_POLAR_LIMIT = ("The section polars include 2D thickness and viscous effects at the strip height. "
                      "Three-dimensional viscous flow in the gap is not modelled.")
MIXED_POLAR_LIMIT = ("Some strips read their section polar at the strip height, with 2D thickness and viscous "
                     "effects. The other strips do not include these effects in the gap. At low lift, a real "
                     "thick section gains less lift there, or loses lift. Three-dimensional viscous flow in "
                     "the gap is not modelled.")


def _trust(solver, gap):
    """Return the trust score of one solver at one clearance ratio."""
    return evaluate_aerodynamic_trust(
        AR=8.0, CL=0.5, CDi=0.012, solver_type=solver, h_over_c=gap, n_chord=64)


def _proximity_notes(trust):
    """Return the ground proximity warnings of a trust score."""
    return [w for w in trust.warnings
            if w.startswith("Extreme ground proximity") or w.startswith("Strong ground effect")]


def _lattice_note(gap):
    """Return the expected proximity warning of the vortex lattice at one gap ratio."""
    if gap < 0.1:
        head = f"Extreme ground proximity (h_min/c_max={gap:.3f} < 0.1)."
    else:
        head = f"Strong ground effect (h_min/c_max={gap:.3f} < 0.3)."
    return f"{head} {THIN_LIMIT} {THICK_SENTENCE}"


def _panel_note(gap):
    """Return the expected unchanged 3D panel proximity warning at one gap ratio."""
    if gap < 0.1:
        head = f"Extreme ground proximity (h_min/c_max={gap:.3f} < 0.1)."
        tail = (" Viscous effects in the gap, which this method does not model, "
                "can change the loads here.")
    else:
        head = f"Strong ground effect (h_min/c_max={gap:.3f} < 0.3)."
        tail = ""
    return (f"{head} The 3D panel method includes section thickness. It does not model viscous flow "
            f"in the gap. Check the loads with a finer mesh near the ground.{tail}")


@pytest.mark.parametrize("solver", LATTICE_SOLVERS)
@pytest.mark.parametrize("gap", GAPS)
def test_lattice_thickness_note_per_gap(solver, gap):
    """Below h/c 0.3 the vortex lattice says what a thick section does at low lift."""
    assert _proximity_notes(_trust(solver, gap)) == ([_lattice_note(gap)] if gap < 0.3 else [])


def _condition(gap, alpha_deg=4.0):
    """Return the condition [m, m/s, rad] with the trailing edge of a 1 m chord at the height *gap*."""
    alpha = math.radians(alpha_deg)
    return vt.FlightCondition(V_inf=30.0, alpha=alpha, h=gap + math.sin(alpha))


def _wing(shape="0012"):
    """Return a rectangular wing of aspect ratio 8 with a chord of 1 m and a NACA section."""
    aircraft = vt.Aircraft(surfaces=[vt.LiftingSurface(
        semi_span=4.0, sections=[vt.WingSection(y, 1.0, shape=shape) for y in (0.0, 1.0)])])
    aircraft.compute_reference_values()
    return aircraft


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_solved_lattice_carries_the_sentence(device):
    """A single solve and a batch of heights give the sentence below h/c 0.3 only.

    The wing is thin. A thick wing at this lift gets the note of
    tests/test_thick_wing_ground_trust.py instead of the sentence.
    """
    if device == "gpu" and not vt.gpu.available():
        pytest.skip(vt.gpu.unavailable_reason())
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=16)
    gaps = (0.08, 0.2, 0.29, 0.31)
    conditions = [_condition(gap) for gap in gaps]
    aircraft, solver = _wing("0004"), make_solver("vlm")
    previous = vt.gpu.get_device()
    vt.gpu.set_device(device)
    try:
        single = vt.analyze(aircraft, _condition(0.2), settings)
        lattice = solver.build(aircraft, settings, conditions[0])
        batch = solver.solve_batch(lattice, conditions, settings, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref)
    finally:
        vt.gpu.set_device(previous)
    for gap, result in zip((0.2, *gaps), (single, *batch), strict=True):
        assert result.details["dispatch"]["device"] == device
        assert result.details["h_min"] == pytest.approx(gap, abs=1e-6)
        assert _proximity_notes(result.totals.trust) == ([_lattice_note(gap)] if gap < 0.3 else [])


@pytest.mark.parametrize("solver", ["linear", "nonlinear", "fourier", "viscous_llt"])
def test_lifting_lines_refuse_these_heights(solver):
    """No lifting line gives a result below h/c 0.3, so the manual names the vortex lattice only."""
    with pytest.raises(ValidityError, match="ground effect"):
        if solver == "viscous_llt":
            alpha_correction.solve_viscous(_wing(), _condition(0.29), vt.SolverSettings(n_panels=8),
                                           vt.LinearAirfoil(), model="llt")
        else:
            vt.analyze(_wing(), _condition(0.29), vt.SolverSettings(solver_type=solver, n_panels=8))


@pytest.mark.parametrize("solver", PANEL_SOLVERS)
@pytest.mark.parametrize("gap", GAPS)
def test_panel_solver_text_is_unchanged(solver, gap):
    """The 3D panel solvers do not get the thickness sentence of the vortex lattice."""
    trust = _trust(solver, gap)
    notes = _proximity_notes(trust)
    if gap < 0.3:
        assert notes == [_panel_note(gap)]
        assert "loses lift" not in notes[0]
        assert THICK_SENTENCE not in notes[0]
    else:
        assert notes == []


@pytest.mark.parametrize("solver", (*LATTICE_SOLVERS, *PANEL_SOLVERS))
@pytest.mark.parametrize("gap, penalty", [(0.05, 0.45), (0.2, 0.20), (0.29, 0.20),
                                          (0.3, 0.0), (0.31, 0.0), (0.5, 0.0)])
def test_ground_proximity_penalty_does_not_change(solver, gap, penalty):
    """The warning sentence does not change the ground proximity penalty."""
    trust = _trust(solver, gap)
    assert trust.factors["ground_proximity"] == penalty
    assert bool(_proximity_notes(trust)) == (gap < 0.3)


def _polar_table(heights=None):
    """Return a section polar table [-]; with *heights* [-] it has a ground height axis."""
    alpha_deg = np.linspace(-10.0, 20.0, 31)
    base = 5.9 * np.radians(alpha_deg)
    if heights is None:
        cl = np.stack([base, base])[:, None, :]
    else:
        cl = np.stack([np.stack([base * (1.0 + 0.02 / h) for h in heights])] * 2)[:, None]
    return PolarTable(
        Re=np.array([1e5, 1e8]), flap_deg=np.array([0.0]), alpha_deg=alpha_deg, Cl=cl,
        Cd=np.full(cl.shape, 0.01), Cm=np.zeros(cl.shape), Cl_circulation=cl.copy(),
        h_over_c=None if heights is None else np.asarray(heights),
        source_info={"section": "synthetic"},
    )


def _coupled(polars, gap):
    """Solve a wing and a tail at one height with the lattice coupling; the smallest gap is *gap* [-]."""
    alpha = math.radians(3.0)
    surfaces = [
        vt.LiftingSurface(name=name, semi_span=span, position=np.array([x, 0.0, 0.0]),
                          sections=[vt.WingSection(y, 1.0) for y in (0.0, 1.0)])
        for name, span, x in (("Wing", 3.0, 0.0), ("Tail", 1.0, 3.0))
    ]
    aircraft = vt.Aircraft(surfaces=surfaces)
    aircraft.compute_reference_values()
    # The trailing edge of the tail is the lowest point.
    condition = vt.FlightCondition(V_inf=40.0, alpha=alpha, h=gap + 4.0 * math.sin(alpha))
    settings = vt.SolverSettings(n_panels=6, n_chord=8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = alpha_correction.solve_viscous(aircraft, condition, settings, polars, model="vlm")
    assert result.converged
    assert result.details["h_min"] == pytest.approx(gap, abs=1e-12)
    return result


HEIGHTS = (0.05, 0.1, 0.2, 0.4, 0.8, 2.0)


@pytest.mark.parametrize("gap", (0.08, 0.2, 0.29, 0.31))
@pytest.mark.parametrize("case, limit", [
    ("free air", f"{THIN_LIMIT} {THICK_SENTENCE}"),
    ("ground", GROUND_POLAR_LIMIT),
    ("ground on the wing only", MIXED_POLAR_LIMIT),
], ids=["free_air", "ground", "mixed"])
def test_coupling_text_follows_the_height_of_the_polars(case, limit, gap):
    """A polar at the strip height includes thickness and viscous effects; a free-air polar does not."""
    free, ground = _polar_table(), _polar_table(HEIGHTS)
    polars = {"free air": free, "ground": ground,
              "ground on the wing only": {"Wing": ground, "Tail": free}}[case]
    notes = _proximity_notes(_coupled(polars, gap).totals.trust)
    if gap >= 0.3:
        assert notes == []
        return
    head = "Extreme ground proximity" if gap < 0.1 else "Strong ground effect"
    note, = notes
    assert note.startswith(f"{head} (h_min/c_max={gap:.3f} < ")
    assert note.endswith(f"). {limit}")


def test_ground_polars_change_only_the_text(monkeypatch):
    """The flag of the polar height leaves the score, the rating, the factors and the bands unchanged."""
    calls = []
    case = alpha_correction._evaluate_aerodynamic_trust_case

    def record(**kwargs):
        calls.append(kwargs)
        return case(**kwargs)

    monkeypatch.setattr(alpha_correction, "_evaluate_aerodynamic_trust_case", record)
    trust = _coupled(_polar_table(HEIGHTS), 0.2).totals.trust
    inputs, = calls
    assert np.all(inputs.pop("uses_height"))
    plain = evaluate_aerodynamic_trust(**inputs)
    for name in ("score", "rating", "factors", "recommendations", "uncertainty_CL", "uncertainty_CDi",
                 "uncertainty_LD", "drag_rating"):
        assert getattr(trust, name) == getattr(plain, name), name
    changed = [(a, b) for a, b in zip(trust.warnings, plain.warnings, strict=True) if a != b]
    (new, old), = changed
    assert new.replace(GROUND_POLAR_LIMIT, f"{THIN_LIMIT} {THICK_SENTENCE}") == old


PANEL_FREE_LIMIT = ("The 3D panel method includes section thickness. It does not model viscous flow in the gap. "
                    "Check the loads with a finer mesh near the ground.")
PANEL_COUPLED_LIMIT = ("The 3D panel method includes section thickness. The viscous coupling adds 2D viscous effects "
                       "at the strip height. Three-dimensional viscous flow in the gap is not modelled. Check the "
                       "loads with a finer mesh near the ground.")
PANEL_MIXED_LIMIT = ("The 3D panel method includes section thickness. Some strips read their section polar at the "
                     "strip height, with 2D viscous effects. The other strips do not include these effects in the "
                     "gap. Three-dimensional viscous flow in the gap is not modelled. Check the loads with a finer "
                     "mesh near the ground.")
EXTREME_TAIL = " Viscous effects in the gap, which this method does not model, can change the loads here."


def _coupled_panels(polars, gap, shape, tail=True, **options):
    """Solve a wing, or a wing and a higher tail, with the 3D panel coupling at one chord-line height [-]."""
    alpha = math.radians(3.0)
    parts = (("Wing", 3.0, 1.0, (0.0, 0.0, 0.0)), ("Tail", 1.0, 0.5, (3.0, 0.0, 0.5)))
    aircraft = vt.Aircraft(surfaces=[
        vt.LiftingSurface(name=name, semi_span=span, position=np.array(place),
                          sections=[vt.WingSection(y, chord, shape=shape) for y in (0.0, 1.0)])
        for name, span, chord, place in parts[: 2 if tail else 1]])
    aircraft.compute_reference_values()
    condition = vt.FlightCondition(V_inf=30.0, alpha=alpha, h=gap + math.sin(alpha))
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=16, panel_backend="numba")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = alpha_correction.solve_viscous(aircraft, condition, settings, polars, model="panel3d", **options)
    assert result.converged
    return result


@pytest.mark.parametrize("gap, head", [(0.09, "Extreme ground proximity"), (0.2, "Strong ground effect")])
@pytest.mark.parametrize("case, limit, tail", [
    ("free air", PANEL_FREE_LIMIT, EXTREME_TAIL),
    ("ground", PANEL_COUPLED_LIMIT, ""),
    ("ground on the wing only", PANEL_MIXED_LIMIT, ""),
], ids=["free_air", "ground", "mixed"])
def test_panel_coupling_text_follows_the_height_of_the_polars(case, limit, tail, gap, head):
    """Polars at the strip height add the 2D viscous effects of the gap. The text must not deny them."""
    free, ground = _polar_table(), _polar_table(HEIGHTS)
    polars = {"free air": free, "ground": ground,
              "ground on the wing only": {"Wing": ground, "Tail": free}}[case]
    result = _coupled_panels(polars, gap, "0004")
    note, = _proximity_notes(result.totals.trust)
    assert note.startswith(f"{head} (h_min/c_max={result.details['h_min']:.3f} < ")
    assert note.endswith(f"). {limit}{tail if head.startswith('Extreme') else ''}")
    assert ("does not model viscous flow in the gap" in note) == (case == "free air")


def test_strip_layers_on_the_panels_have_the_coupled_text():
    """The strip boundary layers see the edge velocity of the ground solution."""
    shape = vt.airfoil.airfoil("0012", closed_te=True)
    result = _coupled_panels(None, 0.25, shape, tail=False, coupling="v2_strip_ibl")
    note, = _proximity_notes(result.totals.trust)
    assert note.endswith(f"). {PANEL_COUPLED_LIMIT}")


def test_panel_ground_polars_change_only_the_text(monkeypatch):
    """The flags of the polar height leave the score and the other parts of the trust unchanged."""
    calls = []
    case = alpha_correction._evaluate_aerodynamic_trust_case

    def record(**kwargs):
        calls.append(kwargs)
        return case(**kwargs)

    monkeypatch.setattr(alpha_correction, "_evaluate_aerodynamic_trust_case", record)
    trust = _coupled_panels(_polar_table(HEIGHTS), 0.2, "0004").totals.trust
    inputs, = calls
    assert np.all(inputs.pop("uses_height"))
    plain = evaluate_aerodynamic_trust(**inputs)
    changed = [(a, b) for a, b in zip(trust.warnings, plain.warnings, strict=True) if a != b]
    (new, old), = changed
    assert new.replace(PANEL_COUPLED_LIMIT, PANEL_FREE_LIMIT) == old
    assert {**trust.to_dict(), "warnings": None} == {**plain.to_dict(), "warnings": None}
