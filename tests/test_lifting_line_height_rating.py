"""The height stability of the lifting lines near the ground has the rating UNRELIABLE.

A numerical lifting line keeps the lift of each section at its quarter chord.
Near the ground, the lift of a wing moves aft. The height centre, the Irodov
margin and Cm_h of a lifting line do not include this shift. Each result that
gives them says so and names the vortex lattice. The values and the ratings of
the loads stay the same.
"""

import dataclasses
import json
import math
import warnings

import numpy as np
import pytest

import ventorum as vt

pytestmark = pytest.mark.filterwarnings("ignore:Lifting line in ground effect:RuntimeWarning")

LINES = ("linear", "nonlinear")
ALPHA = math.radians(4.0)
#: Heights [m] of the quarter chord: h_min/c is about 1.4 and 3.0, below and above the clearance note.
HEIGHTS = (1.45, 3.05)


def _surface(name="wing", x_qc=0.0, chord=1.0, semi_span=3.0):
    """Return a rectangular surface with its quarter chord at x_qc [m]."""
    return vt.LiftingSurface(name=name, semi_span=semi_span, sections=[
        vt.WingSection(eta, chord, x_le=x_qc - 0.25 * chord) for eta in (0.0, 1.0)])


def _aircraft(tail=False):
    """Return the wing alone, or the wing with a tail 4 m behind it."""
    surfaces = [_surface()] + ([_surface("tail", 4.0, 0.6, 1.2)] if tail else [])
    return vt.Aircraft(surfaces=surfaces)


def _condition(h=HEIGHTS[0], **kwargs):
    return vt.FlightCondition(V_inf=30.0, alpha=ALPHA, h=h, **kwargs)


def _settings(solver, n_panels=8):
    return vt.SolverSettings(solver_type=solver, n_panels=n_panels, n_chord=4 if solver == "vlm" else None)


def _ratings(texts):
    """Return the texts that rate a quantity of the height stability."""
    return [text for text in texts if text.startswith("Trust rating UNRELIABLE for ")]


def _check(note, *quantities):
    """Check that the note names the quantities, the reason and the vortex lattice."""
    head = note.split(":")[0]
    for name in quantities:
        assert name in head, note
    assert "lifting line keeps the lift of each section at its quarter chord" in note
    assert "moves aft" in note
    assert "vortex lattice ('vlm')" in note


# Height derivatives and derivative matrix ----------------------------------------------------


@pytest.mark.parametrize("h", HEIGHTS)
@pytest.mark.parametrize("solver", LINES)
def test_height_derivatives_have_the_rating_at_every_height(solver, h):
    """The note is given below and above h_min/c = 2; the trust of the loads does not change."""
    result = vt.height_derivatives(_aircraft(), _condition(h), _settings(solver))
    note, = _ratings(result.notes)
    _check(note, "x_h", "Irodov margin", "Cm_h", "Cl_h")
    assert note in result.to_dict()["notes"]
    # The values stay in the result.
    assert result.irodov["x_h_m"] == pytest.approx(0.0, abs=1e-6)
    assert result.irodov["verdict"] in ("stable", "unstable")
    loads = vt.analyze(_aircraft(), _condition(h), _settings(solver)).totals.trust
    trust = result.base.totals.trust
    assert (trust.rating, trust.score, trust.warnings) == (loads.rating, loads.score, loads.warnings)
    assert trust.rating != "UNRELIABLE"
    assert _ratings(trust.warnings) == []


@pytest.mark.parametrize("h", HEIGHTS)
def test_the_lattice_has_no_height_rating(h):
    """The vortex lattice moves the lift aft near the ground, so it gets no note."""
    aircraft = _aircraft()
    result = vt.height_derivatives(aircraft, _condition(h), _settings("vlm"))
    assert _ratings(result.notes) == []
    assert result.irodov["x_h_m"] > 0.02
    assert _ratings(vt.derivative_matrix(aircraft, _condition(h), _settings("vlm")).notes) == []


@pytest.mark.parametrize("solver", ("vlm", *LINES))
def test_irodov_dictionary_has_the_rating_of_the_margin(solver):
    """The margin of the lattice has the lowest rating of the cases, and that of a lifting line is UNRELIABLE."""
    aircraft, condition, settings = _aircraft(tail=True), _condition(), _settings(solver)
    result = vt.height_derivatives(aircraft, condition, settings)
    expected = "UNRELIABLE"
    if solver == "vlm":
        stepped = result.stepped_trust_min
        expected = result.base.totals.trust.rating if stepped is None else stepped["rating"]
        assert expected != "UNRELIABLE"
    assert result.irodov["margin"] is not None and result.irodov["trust_rating"] == expected
    assert json.loads(json.dumps(result.to_dict()))["irodov"]["trust_rating"] == expected
    matrix = vt.derivative_matrix(aircraft, condition, settings)
    assert matrix.diagnostics["irodov"]["trust_rating"] == expected
    assert json.loads(json.dumps(matrix.to_dict()))["diagnostics"]["irodov"]["trust_rating"] == expected


def test_rating_of_the_margin_follows_the_cases():
    """A stepped case with a lower trust sets the rating, and a result without a margin has none."""
    from ventorum.solvers.height_derivatives import _margin_rating

    base = vt.analyze(_aircraft(), _condition(), _settings("vlm"))
    rating = base.totals.trust.rating
    assert _margin_rating(0.1, base, None, False) == rating != "UNRELIABLE"
    assert _margin_rating(0.1, base, {"rating": "UNRELIABLE"}, False) == "UNRELIABLE"
    assert _margin_rating(0.1, base, None, True) == "UNRELIABLE"
    assert _margin_rating(None, base, None, True) is None
    # Far from the ground the height slope is at the round-off level, so there is no margin.
    far = vt.height_derivatives(_aircraft(), _condition(5000.0), _settings("vlm"))
    assert far.irodov["margin"] is None and far.irodov["trust_rating"] is None


@pytest.mark.parametrize("solver", LINES)
def test_derivative_matrix_has_the_rating_with_the_height_group(solver):
    """The matrix takes the note with the height column, in every axis system."""
    aircraft, condition, settings = _aircraft(), _condition(HEIGHTS[1]), _settings(solver)
    full = vt.derivative_matrix(aircraft, condition, settings, axes="all")
    assert "h_over_c" in full.columns
    note, = _ratings(full.notes)
    _check(note, "x_h", "Irodov margin", "Cm_h")
    for result in full.results.values():
        assert _ratings(result.notes) == [note]
    static = vt.derivative_matrix(aircraft, condition, settings, groups=("static",))
    assert "h_over_c" not in static.columns
    assert _ratings(static.notes) == []


def _without_notes(result):
    """Return a copy of the result without its notes: its table holds the numbers only."""
    return dataclasses.replace(result, notes=[])


@pytest.mark.parametrize("solver", LINES)
def test_printed_matrix_gives_the_rating(solver):
    """A user can keep only the table, so the rating follows the last row of each table."""
    aircraft, condition, settings = _aircraft(tail=True), _condition(HEIGHTS[1]), _settings(solver)
    full = vt.derivative_matrix(aircraft, condition, settings, axes="all")
    note, = _ratings(full.notes)
    tables = [full.results[axes].as_table() for axes in ("body", "stability", "wind")]
    for result, table in zip(full.results.values(), tables, strict=True):
        assert table == f"{_without_notes(result).as_table()}\n\n{note}"
    assert full.as_table() == "\n\n".join(tables)
    one = vt.derivative_matrix(aircraft, condition, settings)
    assert one.as_table() == tables[0]
    # Without the height column there is no rating, and the table ends with its last row.
    static = vt.derivative_matrix(aircraft, condition, settings, groups=("static",))
    assert static.notes and static.as_table() == _without_notes(static).as_table()
    assert static.as_table().splitlines()[-1].startswith("| Cn |")


@pytest.mark.parametrize("axes", ("body", "all"))
def test_printed_matrix_of_the_lattice_does_not_change(axes):
    """The notes of the vortex lattice stay out of its table."""
    matrix = vt.derivative_matrix(_aircraft(tail=True), _condition(), _settings("vlm"), axes=axes)
    assert "h_over_c" in matrix.columns and matrix.notes
    results = [matrix] if axes == "body" else list(matrix.results.values())
    tables = [_without_notes(result).as_table() for result in results]
    assert matrix.as_table() == "\n\n".join(tables)
    for table in tables:
        # The caption, an empty line, the header, the separator and six rows.
        assert len(table.splitlines()) == 10 and table.splitlines()[-1].startswith("| Cn |")


@pytest.mark.parametrize("solver", LINES)
def test_a_tail_does_not_remove_the_rating(solver):
    """A tail moves the height centre, but the margin is still larger than that of the vortex lattice."""
    condition = _condition()
    line, lattice = (vt.height_derivatives(_aircraft(tail=True), condition, _settings(name)) for name in (solver, "vlm"))
    assert line.irodov["x_h_m"] > 0.2
    assert line.irodov["margin"] > lattice.irodov["margin"] + 0.02
    note, = _ratings(line.notes)
    assert "A tail moves the height centre, but the shift on each surface is still missing." in note
    grid_note, = _ratings(_grid(solver, tail=True).compute_stability_derivatives()["warnings"])
    assert "A tail moves the height centre" in grid_note


def test_numbers_of_the_result_are_not_changed_by_the_rating():
    """The derivative is the central difference of the solver loads: the rating is only a text."""
    aircraft, settings, h = _aircraft(), _settings("linear"), HEIGHTS[0]
    aircraft.ref_point = np.array([0.4, 0.0, 0.0])
    result = vt.height_derivatives(aircraft, _condition(h), settings)
    step = result.steps["h_m"]
    high, low = (vt.analyze(aircraft, _condition(h + sign * step), settings).totals.Cm for sign in (1.0, -1.0))
    assert result.derivatives["Cm_h"] == pytest.approx((high - low) / (2.0 * step / result.c_ref), rel=1e-9)


# Grids and plots -----------------------------------------------------------------------------


def _grid(solver, heights=(1.45, 1.6, 3.05), tail=False, **kwargs):
    """Return the grid of three angles of attack about 4 deg at the given heights [m]."""
    from ventorum.ground_effect import GroundEffectSweep

    sweep = GroundEffectSweep(_aircraft(tail), n_jobs=1, settings=_settings(solver))
    return sweep.run_sweep(heights=list(heights), alphas_deg=[3.0, 4.0, 5.0], phis_deg=[0.0], **kwargs)


@pytest.mark.parametrize("heights", ((1.45, 1.6, 3.05), (2.5, 3.05, 6.0)), ids=("low", "above the note"))
@pytest.mark.parametrize("solver", LINES)
def test_grid_derivatives_have_the_rating(solver, heights):
    """The warnings of the grid derivatives rate each quantity that uses the height derivative of Cm."""
    grid = _grid(solver, heights)
    derivatives = grid.compute_stability_derivatives()
    note, = _ratings(derivatives["warnings"])
    _check(note, "Cm_h", "x_h", "irodov_margin", "J and F")
    assert "x_alpha" not in note.split(":")[0]
    assert np.isfinite(derivatives["irodov_margin"]).all()
    assert note in grid.to_dict()["derivatives"]["warnings"]
    # With another height reference, the pitch centre uses Cm_h in the chain rule.
    moved = _grid(solver, heights, height_ref="qc", ref_point=[0.4, 0.0, 0.0]).compute_stability_derivatives()
    note, = _ratings(moved["warnings"])
    _check(note, "Cm_h", "x_h", "irodov_margin", "x_alpha", "J and F")


def test_grid_has_no_rating_without_a_height_derivative_or_a_lifting_line():
    """One height, a grid without solver records and the vortex lattice get no rating."""
    grid = _grid("linear")
    assert _ratings(dataclasses.replace(grid, results=[]).compute_stability_derivatives()["warnings"]) == []
    one = _grid("linear", heights=(1.45,)).compute_stability_derivatives()
    assert "Cm_h" not in one and _ratings(one["warnings"]) == []
    lattice = _grid("vlm").compute_stability_derivatives()
    assert "Cm_h" in lattice and _ratings(lattice["warnings"]) == []


def test_grid_with_one_angle_rates_the_height_centre_only():
    """Without an angle grid there is no margin, but the height centre has the rating."""
    from ventorum.ground_effect import GroundEffectSweep

    sweep = GroundEffectSweep(_aircraft(), n_jobs=1, settings=_settings("linear"))
    grid = sweep.run_sweep(heights=[1.45, 1.6], alphas_deg=[4.0], phis_deg=[0.0])
    derivatives = grid.compute_stability_derivatives()
    note, = _ratings(derivatives["warnings"])
    assert "irodov_margin" not in derivatives and "irodov_margin" not in note.split(":")[0]
    _check(note, "Cm_h", "x_h")


@pytest.mark.parametrize("solver", ("vlm", *LINES))
def test_pitch_plot_shows_the_rating(solver):
    """The curve of x_h and the panel of the margin say UNRELIABLE for a lifting line."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ventorum.ground_effect.plotting import plot_pitch_stability

    figure = plot_pitch_stability(_grid(solver))
    try:
        pitch, height = (text.get_text() for text in figure.axes[1].get_legend().get_texts())
        title = figure.axes[2].get_title()
        assert "UNRELIABLE" not in pitch
        for text in (height, title):
            assert ("UNRELIABLE" in text) == (solver != "vlm"), text
        assert solver == "vlm" or "VLM" in title
    finally:
        plt.close(figure)


@pytest.mark.gpu
@pytest.mark.parametrize("solver", LINES)
def test_rating_of_the_gpu_solves(solver):
    """The height derivatives and the grid of the GPU have the rating."""
    from ventorum import gpu

    if not gpu.available():
        pytest.skip(f"GPU pipeline unavailable: {gpu.unavailable_reason()}")
    device = gpu.get_device()
    try:
        gpu.set_device("gpu")
        state = vt.height_derivatives(_aircraft(), _condition(HEIGHTS[1]), _settings(solver))
        grid = _grid(solver).compute_stability_derivatives()
    finally:
        gpu.set_device(device)
    assert state.device == "gpu"
    assert len(_ratings(state.notes)) == 1
    assert len(_ratings(grid["warnings"])) == 1


# Error bars and gradients --------------------------------------------------------------------


@pytest.mark.parametrize("solver", LINES)
def test_error_bar_of_the_height_has_the_rating(solver):
    """The share of the height in the Cm bar uses the height derivative of Cm."""
    aircraft, settings = _aircraft(), _settings(solver)
    bars = vt.input_error_bars(aircraft, _condition(HEIGHTS[1]), settings, uncertainties={"alpha": 0.002, "h": 0.05})
    note, = _ratings(bars.notes)
    _check(note, "h", "Cm bar")
    assert {name for name, bar in bars.bars.items() if _ratings(bar.notes)} == {"Cm"}
    assert _ratings(bars.bars["Cm"].notes) == [note]
    no_height = vt.input_error_bars(aircraft, _condition(), settings, uncertainties={"alpha": 0.002})
    assert _ratings(no_height.notes) == [] and _ratings(no_height.bars["Cm"].notes) == []


def test_error_bar_in_the_wind_axes_with_sideslip():
    """In the wind axes with sideslip, Cl holds a part of the body-axis Cm."""
    condition = _condition(beta=math.radians(5.0))
    bars = {axes: vt.input_error_bars(_aircraft(), condition, _settings("linear"), uncertainties={"h": 0.05}, axes=axes)
            for axes in ("body", "wind")}
    rated = {axes: {name for name, bar in result.bars.items() if _ratings(bar.notes)} for axes, result in bars.items()}
    assert rated == {"body": {"Cm"}, "wind": {"Cl", "Cm"}}


def test_error_bar_of_the_lattice_has_no_rating():
    """The vortex lattice gets no rating."""
    bars = vt.input_error_bars(_aircraft(), _condition(), _settings("vlm"), uncertainties={"h": 0.05})
    assert _ratings(bars.notes) == [] and _ratings(bars.bars["Cm"].notes) == []


@pytest.mark.parametrize("solver", ("vlm", *LINES))
def test_printed_error_bars_give_the_rating(solver):
    """The summary of a lifting line gives the rating below its last row; the text of the lattice does not change."""
    aircraft, condition, settings = _aircraft(), _condition(HEIGHTS[1]), _settings(solver)
    bars = vt.input_error_bars(aircraft, condition, settings, uncertainties={"alpha": 0.002, "h": 0.05})
    numerical = vt.numerical_error_bars(aircraft, condition=condition, settings=_settings(solver, n_panels=16))
    ratings = _ratings(bars.notes)
    assert len(ratings) == (solver != "vlm")
    for result in (bars, vt.combine_error_bars(numerical, bars)):
        assert len(result.notes) > len(ratings)
        assert result.summary() == "\n\n".join([_without_notes(result).summary(), *ratings])
    # Without an uncertainty of the height there is no rating.
    no_height = vt.input_error_bars(aircraft, condition, settings, uncertainties={"alpha": 0.002})
    for result in (no_height, numerical):
        assert result.notes and result.summary() == _without_notes(result).summary()
        assert result.summary().splitlines()[-1].startswith("| Cn |")


def _polar():
    """Return the polar of the thin flat plate for the viscous coupling."""
    alpha = np.radians(np.arange(-10.0, 15.0))
    return vt.TabulatedAirfoil(alpha=alpha, Cl_data=2.0 * math.pi * np.sin(alpha), Cd_data=np.full(alpha.shape, 0.01),
                               Cm_data=np.zeros(alpha.shape))


@pytest.mark.parametrize("coupling", (None, "v1"))
@pytest.mark.parametrize("solver", LINES)
def test_gradient_of_the_moment_has_the_rating(solver, coupling):
    """The derivative of Cm with respect to the height has the rating, also under the viscous coupling."""
    pytest.importorskip("torch")
    options = {} if coupling is None else {"coupling": coupling, "polars": _polar()}

    def ratings(**kwargs):
        return _ratings(vt.gradients(_aircraft(), _condition(HEIGHTS[1]), _settings(solver), **kwargs, **options).notes)

    note, = ratings(outputs=("CL", "Cm"), wrt=("alpha", "h"))
    _check(note, "Cm", "with respect to h")
    assert ratings(outputs=("CL", "CD"), wrt=("h",)) == []
    assert ratings(outputs=("Cm",), wrt=("alpha",)) == []


def test_gradient_of_the_lattice_has_no_rating():
    """The vortex lattice gets no rating."""
    pytest.importorskip("torch")
    for options in ({}, {"coupling": "v1", "polars": _polar()}):
        result = vt.gradients(_aircraft(), _condition(), _settings("vlm"), outputs=("Cm",), wrt=("h",), **options)
        assert _ratings(result.notes) == []


def test_vector_jacobian_product_warns():
    """The product returns only arrays, so the rating is a warning."""
    pytest.importorskip("torch")
    aircraft, condition = _aircraft(), _condition(HEIGHTS[1])
    with pytest.warns(RuntimeWarning, match="^Trust rating UNRELIABLE for .*with respect to h"):
        vt.gradient_vjp(aircraft, condition, _settings("linear"), seeds={"Cm": 1.0}, wrt=("h",))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Trust rating UNRELIABLE for")
        vt.gradient_vjp(aircraft, condition, _settings("linear"), seeds={"CL": 1.0}, wrt=("h",))
        vt.gradient_vjp(aircraft, condition, _settings("linear"), seeds={"CL": 1.0, "Cm": 0.0}, wrt=("h",))
        vt.gradient_vjp(aircraft, condition, _settings("linear"), seeds={"Cm": 1.0}, wrt=("alpha",))
        vt.gradient_vjp(aircraft, condition, _settings("vlm"), seeds={"Cm": 1.0}, wrt=("h",))


def test_vector_jacobian_product_gives_the_kernel_warning_and_the_rating(monkeypatch):
    """One call can give two warnings: other kernels than the forced ones ran, and the rating."""
    pytest.importorskip("torch")
    from ventorum.sensitivity import kernels

    resolve = kernels._resolve
    monkeypatch.setattr(kernels, "_resolve", lambda *args: (*resolve(*args)[:2], "Other kernels ran."))
    monkeypatch.setattr(kernels, "_forced", "tenuon")
    with pytest.warns(RuntimeWarning) as recorded:
        vt.gradient_vjp(_aircraft(), _condition(HEIGHTS[1]), _settings("linear"), seeds={"Cm": 1.0}, wrt=("h",))
    texts = [str(item.message) for item in recorded]
    assert texts.count("Other kernels ran.") == 1
    assert len(_ratings(texts)) == 1


# Agent tools ---------------------------------------------------------------------------------

_SPEC = {"surfaces": [{"name": "wing", "span_m": 6.0, "chord_m": 1.0}], "ref_point_m": [0.25, 0.0, 0.0]}


def _call(tool, solver, **kwargs):
    from ventorum.agent import call_tool

    settings = {"solver": solver, "n_panels": 16, **({"n_chord": 4} if solver == "vlm" else {})}
    payload = call_tool(tool, {"aircraft": _SPEC, "settings": settings, **kwargs})
    assert payload["status"] == "success", payload
    return json.loads(json.dumps(payload, allow_nan=False))


@pytest.mark.parametrize("detail", ("summary", "standard", "full"))
@pytest.mark.parametrize("solver", LINES)
def test_ground_effect_tool_rates_the_margin(solver, detail):
    """The Irodov rows are UNRELIABLE; the load rows and the lowest rating of the solved cases stay."""
    payload = _call("ventorum_ground_effect", solver, heights_m=[1.45, 3.05], alpha_deg=4.0, detail_level=detail)
    rows = payload["irodov"]["rows"]
    assert [(row["trust_rating"], row["trust_score"]) for row in rows] == [("UNRELIABLE", 0.0)] * 2
    assert all(row["irodov_margin"] is not None for row in rows)
    assert payload["irodov"]["trust_rating"] == "UNRELIABLE"
    note, = _ratings(payload["irodov"]["notes"])
    _check(note, "x_h", "irodov_margin", "Cm_h")
    loads = [(row["trust_score"], row["trust_rating"]) for row in payload["rows"]]
    summary = payload["summary"]
    assert all(rating != "UNRELIABLE" for _, rating in loads)
    assert (summary["trust_score_min"], summary["trust_rating_lowest"]) == min(loads)
    text = payload["executive_summary"]
    assert f"Lowest trust {summary['trust_rating_lowest']} ({summary['trust_score_min']})" in text
    margin = text.split("Irodov margin at h=")[1].split("Computed on")[0]
    assert "UNRELIABLE" in margin and "solver 'vlm'" in margin


@pytest.mark.parametrize("solver", LINES)
def test_stability_tool_rates_the_margin(solver):
    """Each text of the pitch assessment that gives the margin also gives the rating."""
    condition = {"alpha_deg": 4.0, "h_m": 3.05}
    payload = _call("ventorum_stability_derivatives", solver, flight_condition=condition)
    note, = _ratings(payload["notes"])
    _check(note, "x_h", "irodov_margin")
    assert "UNRELIABLE" in payload["irodov"]["note"]
    assert payload["irodov"]["trust_rating"] == "UNRELIABLE"
    assessment = payload["stability_assessment"]
    assert assessment["pitch"].startswith("statically")
    for text in (assessment["pitch"], assessment["height_pitch_irodov"], payload["executive_summary"]):
        assert "UNRELIABLE" in text and "solver 'vlm'" in text
    assert payload["trust"]["rating"] != "UNRELIABLE"
    free = _call("ventorum_stability_derivatives", solver, flight_condition={"alpha_deg": 4.0})
    assert "UNRELIABLE" not in json.dumps(free)


@pytest.mark.parametrize("solver", LINES)
def test_matrix_and_error_bar_tools_have_the_rating(solver):
    """The two tools give the notes of the library functions."""
    condition = {"alpha_deg": 4.0, "h_m": 3.05}
    matrix = _call("ventorum_derivative_matrix", solver, flight_condition=condition)
    assert len(_ratings(matrix["notes"])) == 1 and matrix["trust"]["rating"] != "UNRELIABLE"
    assert matrix["diagnostics"]["irodov"]["trust_rating"] == "UNRELIABLE"
    bars = _call("ventorum_error_bars", solver, flight_condition=condition, input_uncertainties={"h_m": 0.05})
    assert len(_ratings(bars["notes"])) == 1


def test_tools_have_no_rating_for_the_lattice():
    """No text of the vortex lattice says UNRELIABLE."""
    condition = {"alpha_deg": 4.0, "h_m": 1.45}
    calls = (("ventorum_ground_effect", {"heights_m": [1.45, 3.05], "alpha_deg": 4.0}),
             ("ventorum_stability_derivatives", {"flight_condition": condition}),
             ("ventorum_derivative_matrix", {"flight_condition": condition}),
             ("ventorum_error_bars", {"flight_condition": condition, "input_uncertainties": {"h_m": 0.05}}))
    for tool, arguments in calls:
        payload = _call(tool, "vlm", **arguments)
        assert "UNRELIABLE" not in json.dumps(payload), tool
        # The irodov dictionary has the rating of its cases.
        irodov = payload.get("diagnostics", payload).get("irodov")
        assert (irodov is None) == (tool == "ventorum_error_bars")
        if irodov is not None:
            assert irodov["trust_rating"] in ("HIGH", "MODERATE", "LOW")
            assert irodov["trust_rating"] == irodov.get("rows", [irodov])[0]["trust_rating"]


@pytest.mark.parametrize("name", ("ventorum_ground_effect", "ventorum_stability_derivatives",
                                  "ventorum_derivative_matrix"))
def test_tool_description_names_the_rating_key(name):
    """An agent reads in the description where the rating of the margin is."""
    from ventorum.agent.schemas import AGENT_TOOL_DEFINITIONS

    description, = (tool["description"] for tool in AGENT_TOOL_DEFINITIONS if tool["name"] == name)
    assert "irodov" in description and "trust_rating" in description


@pytest.mark.parametrize("name", ("ventorum_ground_effect", "ventorum_stability_derivatives"))
def test_tool_description_states_the_rating(name):
    """An agent reads in the description that a lifting line does not give a usable margin."""
    from ventorum.agent.schemas import AGENT_TOOL_DEFINITIONS

    description, = (tool["description"] for tool in AGENT_TOOL_DEFINITIONS if tool["name"] == name)
    assert "UNRELIABLE" in description
    assert "'linear' and 'nonlinear'" in description
    assert "'vlm'" in description
