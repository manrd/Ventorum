"""Check the generated examples and the references in the manuals."""

import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


@pytest.mark.parametrize("page,section", [
    ("user/how_to_time_response", "time-response"),
    ("user/how_to_free_flight", "start-load"),
    ("user/how_to_free_flight", "free-flight"),
    ("theory/ventorum_3dp", "tip-lift"),
    ("theory/ventorum_3dp", "row-speed"),
    ("theory/ventorum_3dp", "yaw-damping"),
    ("theory/panel3d", "span-convergence"),
    ("theory/vortex_lattice", "joint-widths"),
    ("theory/vortex_lattice", "inflow-wake"),
    ("theory/vortex_lattice", "joint-ratios"),
    ("theory/vortex_lattice", "joint-lines"),
    ("theory/vortex_lattice", "joint-chords"),
    ("theory/forces_and_moments", "fold-loads"),
    ("theory/control_surfaces", "joint-slits"),
    ("theory/control_surfaces", "held-edges"),
    ("theory/ventorum_2d", "panel2d-reynolds"),
    ("user/how_to_panel3d", "body-gap-threshold"),
    ("theory/panel3d", "body-gap-threshold"),
    ("theory/trust_score", "body-gap-threshold"),
    ("user/how_to_panel3d", "body-mesh-default"),
    ("theory/panel3d", "body-mesh-default"),
    ("theory/trust_score", "body-mesh-default"),
    ("user/how_to_panel3d", "body-mesh-penalty"),
    ("theory/panel3d", "body-mesh-penalty"),
    ("theory/trust_score", "body-mesh-penalty"),
    ("user/how_to_panel3d", "body-trust-rules"),
    ("theory/panel3d", "body-trust-rules"),
    ("theory/trust_score", "body-trust-rules"),
    ("theory/bodies", "body-length-factor"),
    ("theory/bodies", "body-section-factor"),
    ("theory/bodies", "body-open-end"),
    ("theory/bodies", "body-field"),
    ("theory/bodies", "body-field-ground"),
    ("theory/bodies", "body-field-clear"),
    ("theory/trust_score", "body-field-ground"),
    ("user/how_to_bodies", "wing-body-example"),
    ("user/how_to_gpu", "tenuon-mixed-solve"),
    ("user/how_to_gpu", "float32-difference"),
    ("user/how_to_panel3d", "tenuon-mixed-solve"),
    ("theory/viscous_alpha_correction", "v1-line-ground-polar"),
    ("theory/viscous_alpha_correction", "v1-panel-short-table"),
    ("theory/viscous_alpha_correction", "v1-lattice-short-table"),
    ("theory/viscous_alpha_correction", "v1-ground-short-table"),
    ("user/ground_effect", "ground-spread"),
    ("user/ground_effect", "thick-wing-rule"),
    ("user/ground_effect", "thick-wing-limits"),
    ("theory/trust_score", "thick-wing-rule"),
    ("theory/numerical_lifting_line", "lifting-line-long-wing"),
    ("theory/numerical_lifting_line", "lifting-line-section-angle"),
    ("theory/numerical_lifting_line", "lifting-line-round-tips"),
    ("theory/numerical_lifting_line", "lifting-line-ground"),
    ("theory/numerical_lifting_line", "lifting-line-ground-polar"),
    ("theory/ground_effect", "lifting-line-irodov"),
])
def test_page_includes_the_measured_section(page, section):
    text = (DOCS / f"{page}.md").read_text(encoding="utf-8")
    directive = (f":::{{include}} ../_measured.inc\n:start-after: <!-- {section}:start -->\n"
                 f":end-before: <!-- {section}:end -->\n:::")
    assert text.replace("\n  ", "\n").count(directive) == 1
    values = (DOCS / "_measured.inc").read_text(encoding="utf-8")
    assert values.count(f"<!-- {section}:start -->") == values.count(f"<!-- {section}:end -->") == 1
    block = values.split(f"<!-- {section}:start -->")[1].split(f"<!-- {section}:end -->")[0]
    assert re.search(r"\d+\.\d+", block)


def test_quick_start_matches_the_cpu_solve():
    from validation import document_numbers as numbers

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert numbers.update_readme(readme, numbers.quick_start()) == readme
    with pytest.raises(ValueError, match="quickstart-output"):
        numbers.update_readme(readme.replace("quickstart-output:end", "missing"), "example")


def test_tip_lift_difference_uses_the_tapered_strip_area():
    """Check the lift ratio [-] from the cosine stations of the last strip."""
    from validation import document_numbers as numbers

    # The last strip extends from theta = pi - step to pi.
    step = np.pi / 16

    def chord(angle):
        return 1.0 - 0.6 * (1.0 - np.cos(angle)) / 2.0

    mean = (chord(np.pi - step) + chord(np.pi)) / 2.0
    middle = chord(np.pi - step / 2.0)
    ratio = mean / middle
    assert numbers._tip_lift_ratio() == pytest.approx(ratio, rel=1e-12, abs=1e-14)
    difference = 100.0 * (ratio - 1.0)
    text = numbers._tip_lift()
    assert "positive strip lift" in text
    assert f"`Cl_freestream` exceeds `Cl` by {difference:.2f} %" in text


@pytest.mark.parametrize("cl", [0.0, -1.0])
def test_tip_lift_requires_positive_strip_lift(monkeypatch, cl):
    """Reject zero or negative tip lift before division."""
    from validation import document_numbers as numbers

    strips = SimpleNamespace(y=[0.5, 1.0], Cl=[1.0, cl], Cl_freestream=[1.0, cl])
    monkeypatch.setattr(numbers.vt, "analyze", lambda *args, **kwargs: SimpleNamespace(spanwise=[strips]))
    with pytest.raises(ValueError, match="positive strip lift"):
        numbers._tip_lift()


def test_panel_manual_uses_the_formal_order_for_the_grid_convergence_index():
    """The upper limit of the GCI range differs from the extrapolation limit."""
    from ventorum.core.error_bars import ORDER_LOWER, ORDER_UPPER

    manual = (DOCS / "theory/ventorum_3dp.md").read_text(encoding="utf-8")
    section = manual.split("## Mesh convergence and Richardson extrapolation")[1].split("\n## ")[0]
    assert rf"asymptotic range $p \in [{ORDER_LOWER}, {ORDER_UPPER}]$" in section
    assert "largest adjacent difference" in section
    assert "Oscillatory and divergent sequences give no estimate" in section


def test_panel_manual_states_the_error_bar_factors_of_the_code():
    """Get the order limit and the safety factors [-] from the error bar of the code."""
    from ventorum.core.error_bars import _EXTRAPOLATION_ORDER_MAX, ORDER_LOWER, coefficient_error_bar

    def layer(order):
        # Three levels with a refinement ratio of 2 and the given observed order.
        changes = [0.01, 0.01 * 2.0**order]
        bar = coefficient_error_bar("CL", [1.0, 1.0 + changes[0], 1.0 + sum(changes)], [32, 16, 8])
        return bar.layers["numerical"], max(changes)

    (inside, _), (below, _), (above, spread) = layer(1.0), layer(0.3), layer(3.0)
    assert inside.state == below.state == above.state == "monotonic"
    high = round(above.half_width / spread, 12)
    manual = (DOCS / "theory/ventorum_3dp.md").read_text(encoding="utf-8")
    section = manual.split("## Mesh convergence and Richardson extrapolation")[1].split("\n## ")[0]
    assert rf"$p_{{\text{{used}}}}$ in this formula to $[{ORDER_LOWER}, {_EXTRAPOLATION_ORDER_MAX}]$" in section
    assert rf"safety factor $F_s = {inside.safety_factor}$" in section
    assert rf"$p_{{\text{{used}}}} = {ORDER_LOWER}$ and $F_s = {below.safety_factor}$" in section
    assert f"half-width of {high:g} times the largest adjacent difference" in section


def test_compressibility_manual_includes_the_mach_limit():
    """The penalty applies to the rated Mach number strictly above the limit."""
    from ventorum.core.constants import MACH_LIMIT_INCOMPRESSIBLE, MACH_LIMIT_REFUSED

    manual = (DOCS / "theory/compressibility.md").read_text(encoding="utf-8")
    envelope = manual.split("## Envelope")[1].split("\n## ")[0]
    limit = MACH_LIMIT_INCOMPRESSIBLE
    assert f"rated Mach number of {limit} or less" in envelope
    assert f"Above {limit} and below {MACH_LIMIT_REFUSED}" in envelope
    assert f"below Mach {limit}" not in envelope
    panel = (DOCS / "theory/ventorum_3dp.md").read_text(encoding="utf-8")
    assert f"speed of Mach {limit} or less" in panel


@pytest.mark.parametrize("method,fold", [("vlm", True), ("panel3d", True), ("panel3d", False)])
def test_yaw_damping_shares_one_mesh_and_matches_single_solves(method, fold, monkeypatch):
    """Compare stability yaw derivatives [-] with separate body-rate steps [rad/s]."""
    from validation import document_numbers as numbers
    from ventorum.panel3d.solver import PanelSolver
    from ventorum.solvers import core

    vt = numbers.vt
    wing = vt.LiftingSurface(semi_span=4.0, sections=[
        vt.WingSection(eta, 1.0, x_le=-0.25, shape="0012") for eta in (0.0, 1.0)
    ])
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    settings = vt.SolverSettings(solver_type=method, n_panels=6, n_chord=6, panel_backend="numba",
                                 use_symmetry=fold)
    step = 0.01
    rate = step * 2 * cond.V_inf / ac.b_ref
    s, c = np.sin(cond.alpha), np.cos(cond.alpha)

    def solve(p, r):
        return vt.analyze(ac, replace(cond, p=p * rate, r=r * rate), settings).totals

    def yaw_moment(totals):
        return c * totals.Cn - s * totals.Cl

    roll = yaw_moment(solve(1, 0)) - yaw_moment(solve(-1, 0))
    yaw = yaw_moment(solve(0, 1)) - yaw_moment(solve(0, -1))
    far = solve(-s, c).Cn_trefftz - solve(s, -c).Cn_trefftz
    expected = np.array([c * yaw - s * roll, far]) / (2 * step)

    calls = []
    assemble = core.assemble_vlm
    solve_conditions = PanelSolver.solve_conditions

    def count_matrix(*args, **kwargs):
        calls.append("vlm")
        return assemble(*args, **kwargs)

    def count_batch(solver, conditions, **kwargs):
        assert solver.mesh.half == fold
        assert len(conditions) == 6
        calls.append("panel3d")
        return solve_conditions(solver, conditions, **kwargs)

    monkeypatch.setattr(core, "assemble_vlm", count_matrix)
    monkeypatch.setattr(PanelSolver, "solve_conditions", count_batch)
    actual = numbers._yaw_rates(ac, cond, settings)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
    assert calls == [method]


@pytest.mark.parametrize("span,sweep,taper", [(8.0, 0.0, 1.0), (5.0, 30.0, 1.0), (1.0, 0.0, 0.5)])
def test_span_table_uses_the_same_trefftz_drag_as_the_factory(span, sweep, taper):
    """Check the induced drag [-] before the table rounds it."""
    from validation import document_numbers as numbers

    vt = numbers.vt
    root = 1.0 if taper == 1 else 2 * span / (8 * (1 + taper))
    wing = vt.LiftingSurface(semi_span=span / 2, sweep_le=np.radians(sweep), sections=[
        vt.WingSection(eta, chord, x_le=-0.25 * chord if taper != 1 else None, shape="0012")
        for eta, chord in ((0.0, root), (1.0, root * taper))
    ])
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    condition = vt.FlightCondition(alpha=np.radians(4.0))
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=8, n_chord=16, panel_backend="numba")
    expected = vt.analyze(aircraft, condition, settings).totals.CDi
    panel = numbers._panel_solver(aircraft, settings)
    assert panel.mesh.half
    assert panel.solve(condition).CDi_trefftz == expected


def test_swept_wing_keeps_its_leading_edge_sweep(monkeypatch):
    """Explicit section offsets would override the sweep in the convergence table."""
    from validation import document_numbers as numbers

    sweeps = []

    def panel_solver(aircraft, settings):
        wing = aircraft.surfaces[0]
        if wing.sweep_le:
            sweeps.append(wing.sweep_le)
            assert all(section.x_le is None for section in wing.sections)
        return SimpleNamespace(solve=lambda condition: SimpleNamespace(CDi_trefftz=1.0 / settings.n_panels))

    monkeypatch.setattr(numbers, "_panel_solver", panel_solver)
    assert "1.00, 1.00" in numbers._span_convergence()
    assert len(sweeps) == 4


def test_check_detects_stale_results_without_writing(tmp_path, monkeypatch):
    from validation import document_numbers as numbers

    docs = tmp_path / "docs"
    docs.mkdir()
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- quickstart-output:start -->\nold\n<!-- quickstart-output:end -->\nend\n")
    measured = docs / "_measured.inc"
    monkeypatch.setattr(numbers, "ROOT", tmp_path)
    monkeypatch.setattr(numbers, "quick_start", lambda: "result")
    monkeypatch.setattr(numbers, "measurements", lambda: {"example": "CL = 1.234"})
    assert numbers.main(["--check"]) == 1
    assert not measured.exists() and "old" in readme.read_text()
    assert numbers.main([]) == 0
    assert "CL = 1.234" in measured.read_text()
    assert readme.read_text().startswith("intro\n") and readme.read_text().endswith("end\n")
    assert "result" in readme.read_text()
    assert numbers.main(["--check"]) == 0
    measured.write_text("old")
    assert numbers.main(["--check"]) == 1
    assert measured.read_text() == "old"


def test_the_tenuon_section_keeps_the_stored_text_without_a_cuda_tenuon_build(monkeypatch):
    """The CPU run of the script cannot measure this section: it keeps the stored text and never writes a guess."""
    from validation import document_numbers as numbers
    from validation import panel3d_tenuon_solve as measurement

    stored = (DOCS / "_measured.inc").read_text(encoding="utf-8")
    monkeypatch.setattr(measurement, "unavailable_reason", lambda: "no CUDA build")
    monkeypatch.setattr(measurement, "measure", lambda: pytest.fail("measured without a CUDA Tenuon build"))
    text = numbers._tenuon_mixed_solve(stored)
    assert f"<!-- tenuon-mixed-solve:start -->\n{text}\n<!-- tenuon-mixed-solve:end -->" in stored
    with pytest.raises(ValueError, match="CUDA"):
        numbers._tenuon_mixed_solve("no such section")


def test_the_tenuon_section_gives_a_power_of_ten_above_the_measured_difference(monkeypatch):
    """The section states a bound that the run-to-run changes of the GPU sums do not move."""
    from validation import document_numbers as numbers
    from validation import panel3d_tenuon_solve as measurement

    def rows(free, ground, fallback=False):
        return [{"height_m": h, "unknowns": 396, "solver": "tenuon_mixed", "refinement_steps": 2,
                 "refinement_fallback": fallback, "CL": 0.1 * value, "CDi": 0.5 * value, "Cm": value}
                for h, value in ((None, free), (0.5, ground))]

    monkeypatch.setattr(measurement, "unavailable_reason", lambda: None)
    monkeypatch.setattr(measurement, "measure", lambda: rows(1.1e-13, 4.2e-12))
    text = numbers._tenuon_mixed_solve("")
    assert "396" in text and "1e-12 relative in free air" in text and "1e-11 relative in ground effect" in text
    assert "2 refinement steps" in text and "validation/panel3d_tenuon_solve.py" in text
    monkeypatch.setattr(measurement, "measure", lambda: rows(1.0e-13, 4.0e-12))
    assert numbers._tenuon_mixed_solve("") == text
    # A solve that fell back to the float64 LU does not measure the mixed mode.
    monkeypatch.setattr(measurement, "measure", lambda: rows(1.0e-13, 4.0e-12, fallback=True))
    with pytest.raises(ValueError, match="fallback"):
        numbers._tenuon_mixed_solve("")


def test_the_float32_section_keeps_the_stored_text_without_a_gpu(monkeypatch):
    """The CPU run of the script cannot measure this section: it keeps the stored text and never writes a guess."""
    from validation import document_numbers as numbers
    from validation import gpu_float32_difference as measurement

    stored = (DOCS / "_measured.inc").read_text(encoding="utf-8")
    monkeypatch.setattr(measurement, "unavailable_reason", lambda: "no GPU")
    monkeypatch.setattr(measurement, "measure", lambda: pytest.fail("measured without a GPU"))
    text = numbers._float32_difference(stored)
    assert f"<!-- float32-difference:start -->\n{text}\n<!-- float32-difference:end -->" in stored
    with pytest.raises(ValueError, match="no GPU"):
        numbers._float32_difference("no such section")


def test_the_float32_section_gives_the_cases_and_a_bound_per_group(monkeypatch):
    """The text names the meshes and the angles, and gives a power of ten above the largest difference of each group."""
    from validation import document_numbers as numbers
    from validation import gpu_float32_difference as measurement

    def rows(small, large):
        out = []
        for group, value, panels, strips in (("small", small, 128, 32), ("large", large, 1280, 160)):
            for solver, count in (("vlm", panels), ("linear", strips), ("nonlinear", strips)):
                out.append({"group": group, "solver": solver, "height_m": None, "angles": 1, "panels": count,
                            "CL": 0.1 * value, "CDi": 0.5 * value, "Cm": value if solver == "nonlinear" else 0.0})
        return out

    monkeypatch.setattr(measurement, "unavailable_reason", lambda: None)
    monkeypatch.setattr(measurement, "measure", lambda: rows(3.0e-8, 7.0e-7))
    text = numbers._float32_difference("")
    assert "less than 1e-7 relative on small lattices" in text and "less than 1e-5 relative on larger lattices" in text
    for words in ("128 panels", "32 strips", "1280 panels", "160 strips", "4 deg", "8 angles from -2 to 12 deg"):
        assert words in text, words
    monkeypatch.setattr(measurement, "measure", lambda: rows(2.6e-8, 6.0e-7))
    assert numbers._float32_difference("") == text


@pytest.mark.gpu
def test_the_float32_script_runs_and_supports_the_stored_statement():
    """The measurement runs here, keeps the settings of the user and agrees with the stored bounds."""
    from validation import gpu_float32_difference as measurement
    from ventorum import gpu

    reason = measurement.unavailable_reason()
    if reason is not None:
        pytest.skip(f"The GPU pipelines cannot run: {reason}")
    old = gpu.get_device(), gpu._precision, gpu.get_kernel_backend()
    rows = measurement.measure()
    assert (gpu.get_device(), gpu._precision, gpu.get_kernel_backend()) == old
    assert {(row["group"], row["solver"], row["height_m"]) for row in rows} == {
        (group, solver, height) for group in ("small", "large") for solver in ("vlm", "linear", "nonlinear")
        for height in (None, measurement.HEIGHT_M)}
    stored = (DOCS / "_measured.inc").read_text(encoding="utf-8")
    block = stored.split("<!-- float32-difference:start -->")[1].split("<!-- float32-difference:end -->")[0]
    for group, place in (("small", "small lattices"), ("large", "larger lattices")):
        worst = max(row[key] for row in rows if row["group"] == group for key in measurement.COEFFICIENTS)
        # A float64 run in the place of the float32 run would give round-off.
        assert 1.0e-10 < worst < float(re.search(rf"less than (\S+) relative on {place}", block).group(1))
        assert worst < measurement.TEST_TOLERANCE


@pytest.mark.parametrize("page,phrase", [
    ("theory/ventorum_3dp", "0.95 times the Cn floor"),
    ("theory/panel2d_viscous", "12 strongly flapped sections"),
    ("theory/panel2d_viscous", "152 ground-effect angles"),
    ("theory/panel2d_viscous", "The first table holds the float64 results"),
    ("theory/panel2d_viscous", "The branch that a solve takes near a fold can depend on the platform"),
    ("theory/panel2d_viscous", "The same entries in float32"),
    ("theory/panel2d_viscous", "The two float32 limits come from the routes of this matrix"),
    ("theory/panel2d_viscous", "In float32 the platform has more effect than in float64"),
    ("user/how_to_check_airfoil", "can also depend on the platform"),
    ("theory/ventorum_2d", "study of 72 angles"),
])
def test_private_measurements_have_a_date(page, phrase):
    text = (DOCS / f"{page}.md").read_text(encoding="utf-8")
    record = text.split(phrase, 1)[1].split("\n## ", 1)[0]
    assert re.search(r"measured on \d{4}-\d{2}-\d{2}", record)


#: Text patterns of measured times, speed ratios, memory peaks and round-off
#: values typed by hand (owner rule: numbers in documents come from a script).
_TYPED_MEASUREMENT = (
    r"measured on \d{4}-\d{2}-\d{2}",
    r"median of \d",
    r"\d+(\.\d+)? ms\b",
    r"\d+(\.\d+)? s (with|instead|against|and)\b",
    r"about \d+(\.\d+)? s\b",
    r"[Vv]alues are (about )?\d(\.\d+)?e-\d+",
    r"\d+(\.\d+)? (to \d+(\.\d+)? )?times (in wall time|slower|faster|longer|on a)",
    r"\d+ % (to \d+ % )?(longer|faster|slower)",
    r"\d+(\.\d+)? MiB (with|without|per process|peak)",
    r"(measured|host|tracked) (host )?(peak|slope) (is )?(about )?\d",
    r"\d\.\d+e-\d+ relative",
)


@pytest.mark.parametrize("page", ["user/performance_limits", "user/solvers", "user/how_to_gpu", "user/how_to_panel3d",
                                  "user/how_to_backends", "user/how_to_tune", "user/installation"])
def test_user_pages_type_no_measured_numbers(page):
    """These user pages give no measured number typed by hand.

    The owner decided that a measured time, speed ratio, memory peak or
    round-off value on these pages is produced by a script or removed. The
    pages describe the cost from the code and name the script that measures
    it (for example ``validation/bench_kernels.py`` and
    ``validation/bench_nonlinear_low_memory.py``). Numbers that come from the
    code (constants, array sizes, test tolerances) stay.
    """
    text = " ".join((DOCS / f"{page}.md").read_text(encoding="utf-8").split())
    for pattern in _TYPED_MEASUREMENT:
        match = re.search(pattern, text)
        assert match is None, (pattern, text[max(0, match.start() - 80):match.end() + 40])


@pytest.mark.slow
def test_regenerate_the_document_numbers():
    """Recompute the large panel meshes and both flight examples."""
    from validation import document_numbers as numbers

    assert numbers.main(["--check"]) == 0
