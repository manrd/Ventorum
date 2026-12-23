# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The lift limit of the thick-wing ground rule against the two solvers, and the text of the manual."""

import math
import re
from pathlib import Path

import numpy as np
import pytest

import ventorum as vt
from validation import thick_wing_ground as study
from ventorum.core import _thick_wing as rule
from ventorum.solvers.factory import make_solver

DOCS = Path(__file__).resolve().parents[1] / "docs"
GAPS = (0.15, 0.28, 0.44, 0.65)
ALPHAS_DEG = (-5.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.5, 9.0)


@pytest.mark.parametrize("name", ["AR 2", "AR 6, NACA 0006", "AR 6, NACA 0018", "sweep 30 deg, AR 4",
                                  "sweep 45 deg, AR 2, NACA 0015", "taper 0.5", "dihedral 5 deg", "NACA 4412",
                                  "flap 10 deg"])
def test_the_rule_describes_the_measured_effect(name):
    """A result without the rule has a small thickness effect, and one with the rule has not a negligible one."""
    wing = {"AR 2": dict(ar=2.0), "AR 6, NACA 0006": dict(shape="0006"), "AR 6, NACA 0018": dict(shape="0018"),
            **study.OTHER_WINGS}[name]
    data = {name: study.measure_wing(GAPS, ALPHAS_DEG, **wing)}
    study.check(data)
    flat = study.cases(data)
    # The effect is the largest possible error of a solver: a measured lift is between the two results.
    assert flat["share"][~flat["on"]].max() < 0.07
    # The band is not smaller than the effect, and it is not much larger either.
    assert np.mean(flat["beyond"][flat["on"]]) <= 1.0 - study.COVERAGE
    assert 1.1 < np.median(flat["ratio"][flat["on"]]) < 3.0
    positive = flat["on"] & (flat["CL"] > 0.0)
    assert flat["share"][positive].min() > 0.015
    # Above the height limit of the lattice, only the panel method has the rule. The effect is smaller there.
    negative, high = flat["CL"] < 0.0, flat["high"]
    assert flat["share"][negative & ~high].min() > 0.045
    assert high.any() and flat["share"][negative & high].min(initial=1.0) > 0.02
    for solver in study.SOLVERS:
        # The effect of the thickness falls when the lift rises, so one limit describes a height.
        limits = study.measured_limit(data[name], solver)
        assert np.all(np.diff(limits) < 0.0) and np.all(limits > 0.05)


def _heights(solver, alpha_deg, gaps, **wing):
    """Return the trust scores of one attitude [deg] at the clearances *gaps* [m], from low to high."""
    aircraft = study.make_wing(**wing)
    alpha = math.radians(alpha_deg)
    n_panels, n_chord = study.MESHES[solver]
    settings = vt.SolverSettings(solver_type=solver, n_panels=n_panels, n_chord=n_chord, panel_backend="numba")
    high = vt.analyze(aircraft, vt.FlightCondition(V_inf=30.0, alpha=alpha, h=9.0), settings)
    conditions = [vt.FlightCondition(V_inf=30.0, alpha=alpha, h=gap + 9.0 - high.details["h_min"]) for gap in gaps]
    if solver == "panel3d":
        results = make_solver(solver).solve(aircraft, conditions, settings)
    else:
        results = [vt.analyze(aircraft, condition, settings) for condition in conditions]
    return results


@pytest.mark.parametrize("solver", study.SOLVERS)
@pytest.mark.parametrize("wing", [dict(), dict(shape="0006", ar=10.0), dict(shape="0018", sweep_deg=30.0, ar=4.0),
                                  dict(shape="4415", flap_deg=8.0)], ids=["0012", "AR 10", "swept", "flap"])
def test_the_rule_does_not_stop_when_the_wing_goes_down(solver, wing):
    """At one attitude the lift changes with the height. The ground penalties must not fall on the way down."""
    gaps = np.array([0.06, 0.099, 0.101, 0.15, 0.2, 0.25, 0.299, 0.301, 0.36, 0.449, 0.451, 0.6, 0.699, 0.701, 0.85])
    started = 0
    for alpha in (-2.0, 1.0, 3.0, 4.5, 6.0):
        trusts = [result.totals.trust for result in _heights(solver, alpha, gaps, **wing)]
        penalty = [t.factors["ground_proximity"] + t.factors.get("thick_wing_ground", 0.0) for t in trusts]
        assert np.all(np.diff(penalty) <= 1e-12), (alpha, penalty)
        # The rule is on from the lowest height up to one height.
        on = np.array(["thick_wing_ground" in t.factors for t in trusts])
        assert np.all(np.diff(on.astype(int)) <= 0), (alpha, on)
        if solver == "vlm":
            # The other rules of the panel mesh (drag difference) also change with the height.
            assert np.all(np.diff([t.score for t in trusts]) >= -1e-12), alpha
        started += int(on.any())
    assert started >= 3


@pytest.mark.parametrize("coupling, transition, shape, h_over_c, alpha_deg, panel_lift, change", [
    ("v1", 1.0, "0012", 0.35, -1.0, -1, 1),
    ("v1", 1.0, "0012", 0.35, 4.0, 1, -1),
    ("v2_strip_ibl", 1.0, "0012", 0.35, -1.0, -1, 1),
    ("v2_strip_ibl", 1.0, "0012", 0.35, 4.0, 1, -1),
    # A boundary layer that is turbulent from the leading edge on: a small positive lift rises.
    ("v2_strip_ibl", 0.05, "0018", 0.45, 0.8, 1, 1),
    ("v2_strip_ibl", 0.05, "0012", 0.35, 0.8, 1, 1),
    ("v2_strip_ibl", 0.05, "0018", 0.45, 4.0, 1, -1),
])
def test_change_of_the_panel_lift_by_a_viscous_coupling(coupling, transition, shape, h_over_c, alpha_deg, panel_lift,
                                                        change):
    """The sign of the change depends on the case, so the note gives no direction at a positive lift.

    The boundary layer lowers the lift from the angle of attack, and it
    weakens the suction of the thickness in the gap. At a negative angle both
    effects raise the lift. At a small positive lift the second effect can be
    the larger one. *transition* is the fixed transition point x/c [-] of both
    sides: 1.0 is a free transition.
    """
    from ventorum.viscous.alpha_correction import solve_viscous

    aircraft = study.make_wing(ar=4.0, shape=vt.airfoil.airfoil(shape, closed_te=True))
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=16, panel_backend="numba")
    # The slope [1/rad] is that of a viscous section, below the slope of the inviscid thick section.
    polar = vt.LinearAirfoil(a0=6.0, Cd0=0.008) if coupling == "v1" else None
    alpha = math.radians(alpha_deg)
    condition = vt.FlightCondition(V_inf=30.0, alpha=alpha, h=h_over_c + max(0.0, math.sin(alpha)))
    with study._cpu_device():
        panel = vt.analyze(aircraft, condition, settings).totals.CL
        lattice = vt.analyze(aircraft, condition, vt.SolverSettings(n_panels=8, n_chord=8)).totals.CL
        result = solve_viscous(aircraft, condition, settings, polar, model="panel3d", coupling=coupling,
                               xtr=(transition, transition))
    coupled = result.totals.CL
    assert result.converged and np.sign(panel) == panel_lift
    assert np.sign(coupled - panel) == change and abs(coupled - panel) > 0.002
    if change > 0:
        # Towards the lattice result. The error does not go away.
        assert panel < coupled < lattice
    note, = [text for text in result.totals.trust.warnings if text.startswith(rule.LABEL)] or [None]
    if note is not None:
        assert note.endswith(rule.COUPLED_TEXTS[int(coupled > 0.0)])


# --- the script -----------------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("wing", [dict(ar=2.0, shape="0006"), dict(ar=6.0, shape="0018")], ids=["AR 2", "AR 6"])
def test_the_mesh_of_the_script_is_fine_enough(wing, monkeypatch):
    """On a fine mesh the measured limits change by less than 0.025, and the rule still describes the effect."""
    gaps, alphas = (0.12, 0.3), (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0)
    limits = []
    for meshes in (study.MESHES, {"vlm": (24, 48), "panel3d": (24, 48)}):
        monkeypatch.setattr(study, "MESHES", meshes)
        data = study.measure_wing(gaps, alphas, **wing)
        study.check({"wing": data})
        limits.append([study.measured_limit(data, solver) for solver in study.SOLVERS])
    change = np.abs(np.subtract(*limits))
    assert np.all(change < 0.025), change


def _data(effect, lift, on, h_over_c=(0.2, 0.44), band=0.03):
    """Return measured data of one wing with one row per height."""
    lift, effect = np.array(lift, dtype=float), np.array(effect, dtype=float)
    entry = {"CL": lift, "h_over_c": np.repeat(np.array(h_over_c)[:, None], lift.shape[1], axis=1), "on": np.array(on),
             "band": np.full(lift.shape, band)}
    return {"wing": rule.main_wing(study.make_wing()), "effect": effect, "vlm": entry,
            "panel3d": {**entry, "CL": lift - 0.5 * effect}}


def test_measured_limit_interpolates_between_two_angles():
    """The limit is the largest lift with an effect of 5 % of the lift, or NaN without such a lift."""
    lift = [[0.1, 0.3, 0.5], [0.1, 0.3, 0.5], [0.1, 0.3, 0.5]]
    # The excess over 5 % of the lift is +0.010 and -0.010 at the second and the third angle.
    effect = [[0.05, 0.025, 0.015], [0.0, 0.0, 0.0], [0.05, 0.05, 0.05]]
    data = _data(effect, lift, np.ones((3, 3), dtype=bool), (0.2, 0.3, 0.4))
    first, second, third = study.measured_limit(data, "vlm")
    assert first == pytest.approx(0.4, abs=1e-12)
    assert math.isnan(second) and math.isnan(third)


def test_check_finds_a_rule_that_misses_the_effect():
    """The script stops when a result without the rule has a large effect, or a negative lift has no rule."""
    lift = [[-0.2, 0.3, 0.8], [-0.2, 0.3, 0.8]]
    effect = [[0.10, 0.06, 0.02], [0.04, 0.02, 0.01]]
    on = [[True, True, False], [True, True, False]]
    study.check({"wing": _data(effect, lift, on, band=0.1)})
    with pytest.raises(RuntimeError, match="without the rule"):
        study.check({"wing": _data(effect, lift, [[True, False, False], [True, True, False]], band=0.1)})
    with pytest.raises(RuntimeError, match="negative lift"):
        study.check({"wing": _data([[0.10, 0.06, 0.02], [0.01, 0.02, 0.01]], lift,
                                   [[True, True, False]] + [[False, True, False]], band=0.1)})


def test_check_finds_a_band_that_does_not_cover_the_effect():
    """The script stops when the band is smaller than the effect in more than 5 % of the cases with the rule."""
    lift = np.full((1, 20), 0.3)
    effect, on = np.full((1, 20), 0.04), np.ones((1, 20), dtype=bool)
    effect[0, 0] = 0.05
    # One of 20 lattice cases and one of 20 panel cases: exactly 5 %.
    study.check({"wing": _data(effect, lift, on, (0.2,), band=0.04)})
    effect[0, 1] = 0.05
    with pytest.raises(RuntimeError, match="uncertainty_CL is smaller than the thickness effect in 10.0 %"):
        study.check({"wing": _data(effect, lift, on, (0.2,), band=0.04)})


def test_cases_leave_out_the_heights_above_the_rule():
    """The numbers of the manual describe the cases below the height limit of each solver."""
    lift, effect = [[0.2, 0.4]] * 3, [[0.1, 0.1]] * 3
    data = {"wing": _data(effect, lift, [[True, True], [True, True], [False, False]], (0.2, 0.6, 0.8))}
    flat = study.cases(data)
    # Two lattice cases at h/c 0.2, and four panel cases at 0.2 and 0.6.
    assert study.summary(data)["n"] == 6 and flat["on"].all()
    assert flat["high"].tolist() == [False] * 4 + [True] * 2
    # A result without the rule: an effect of 0.1 at a panel lift of 0.35.
    data["wing"]["panel3d"]["on"] = np.array([[True, True], [True, False], [False, False]])
    assert study.summary(data)["missed_high"] == pytest.approx(100.0 * 0.1 / 0.35)


def test_table_gives_the_limit_of_the_solver_that_has_the_rule():
    """Above the height limit of the lattice, the table gives the limit of the 3D panel method."""
    assert study._columns() == [(gap, "vlm") for gap in (0.12, 0.2, 0.3, 0.44)] + [(0.6, "panel3d"), (0.69, "panel3d")]


def test_summary_compares_the_effect_with_the_band_of_the_trust_score():
    """The part of the cases with the rule whose effect is larger than the band."""
    lift, effect = [[0.2, 0.4, 0.9]], [[0.10, 0.02, 0.05]]
    data = {"wing": _data(effect, lift, [[True, True, False]], (0.2,), band=0.03)}
    assert study.summary(data)["beyond"] == pytest.approx(50.0)
    # The band is 0.3 and 1.5 times the effect. The case without the rule does not count.
    assert study.summary(data)["ratio"] == pytest.approx(0.9)
    data = {"wing": _data([[-0.01, 0.02, 0.05]], lift, [[True, True, False]], (0.2,), band=0.03)}
    assert study.summary(data)["beyond"] == 0.0 and study.summary(data)["ratio"] == math.inf


def test_measurement_runs_on_the_cpu_and_restores_the_device(monkeypatch):
    """The script measures in float64 on the CPU."""
    seen, solve = set(), study._solve

    def record(*args):
        results = solve(*args)
        seen.update((r.details["dispatch"]["device"], r.details["dispatch"]["precision"]) for r in results)
        return results

    monkeypatch.setattr(study, "_solve", record)
    previous = vt.gpu.get_device()
    vt.gpu.set_device("auto")
    try:
        data = study.measure_wing((0.2,), (0.0, 2.0))
        assert vt.gpu.get_device() == "auto"
    finally:
        vt.gpu.set_device(previous)
    assert seen == {("cpu", "float64")}
    assert data["vlm"]["h_over_c"] == pytest.approx(0.2, abs=1e-12)
    # The skin of the thick wing is lower than the sheet.
    assert np.all(data["panel3d"]["h_over_c"] < 0.2)
    # The band of the trust score holds the effect at these two angles.
    assert np.all(data["effect"] < np.minimum(data["vlm"]["band"], data["panel3d"]["band"]))
    assert data["vlm"]["CL"][0, 0] == pytest.approx(0.0, abs=1e-12) and data["panel3d"]["CL"][0, 0] < -0.1


# --- the manual -----------------------------------------------------------------------------------

def _page(name):
    """Return the text of one page with single spaces."""
    return " ".join((DOCS / name).read_text(encoding="utf-8").split())


def test_manual_takes_the_rule_from_the_constants():
    """The include file has the current constants. The slow test of the document numbers checks the measured text."""
    from validation import document_numbers as numbers

    included = (DOCS / "_measured.inc").read_text(encoding="utf-8")
    block = included.split("<!-- thick-wing-rule:start -->\n")[1].split("\n<!-- thick-wing-rule:end -->")[0]
    assert block == numbers._thick_wing_rule()
    for value in (*rule.HEIGHTS["vlm"], *rule.HEIGHTS["panel3d"], rule.MIN_THICKNESS, rule.LIFT_FACTOR):
        assert f"{value:g}" in block
    lattice, panels = [line for line in block.splitlines() if line.strip().startswith(("- Vortex", "- 3D panel"))]
    assert "at most MODERATE (penalty 0.20)" in lattice and "at most LOW (penalty 0.40)" in lattice
    assert "at most MODERATE (penalty 0.20)" in panels and "UNRELIABLE (penalty 0.65)" in panels
    limits = included.split("<!-- thick-wing-limits:start -->\n")[1].split("\n<!-- thick-wing-limits:end -->")[0]
    # The limits of the rule in the table follow the constants too.
    data = study.make_wing(ar=6.0, shape="0012")
    limit = rule.main_wing(data)["lift"] * math.log(1.0 / 0.2)
    row, = [line for line in limits.splitlines() if line.startswith("| 6 | 0.12 |")]
    assert f"({limit:.2f})" in row.split("|")[4]
    missed = float(re.search(r"the thickness effect is at most (\d+\.\d) % of the lift", limits).group(1))
    assert missed < 150.0 * study.LEVEL
    covered = float(re.search(r"covers the effect in (\d+\.\d) % of the cases with the rule", limits).group(1))
    assert covered >= 100.0 * study.COVERAGE


def test_pages_give_the_estimate_of_the_band():
    """The formula of the two pages is the one of the code."""
    formula = (r"$$\Delta C_L = 0.05\,C_{L,\mathrm{lim}} + r\,(C_{L,\mathrm{lim}} - C_L), "
               r"\qquad r = \frac{t/2}{\bar h - t/2}$$")
    for page in ("user/ground_effect.md", "theory/trust_score.md"):
        assert formula in _page(page), page
    lift, limit, half = 0.1, 0.6, 0.06 / 0.3
    wing = {"CL": lift, "CL_limit": limit, "half_thickness": half, "area_ratio": 1.0}
    slope = 0.06 / (0.3 - 0.06)
    assert rule.thickness_effect("vlm", wing) == pytest.approx(0.05 * limit + slope * (limit - lift))
    # The clearance of the skin is h - t/2, and the slope of the panel method is r / (1 + r).
    wing["half_thickness"] = 0.06 / (0.3 - 0.06)
    assert rule.thickness_effect("panel3d", wing) == pytest.approx(0.05 * limit + slope / (1 + slope) * (limit - lift))


def test_pages_name_the_note_and_the_advice():
    """The user finds the note of the result on the page, with the steps to take."""
    user, trust = _page("user/ground_effect.md"), _page("theory/trust_score.md")
    assert f'"{rule.LABEL}"' in user
    assert "Solve the case with the other solver too." in user and "Take the lift between the two results." in user
    assert "The rule is a cap. It is not calibrated against measurements" in user
    assert "`thick_wing_ground`" in trust and "### Thick wing near the ground" in trust
    for page in ("user/results.md", "user/how_to_panel3d.md", "user/how_to_ground_effect.md",
                 "user/how_to_height_derivatives.md"):
        assert "ground_effect.md#rating-of-a-thick-wing-at-low-lift" in _page(page), page
