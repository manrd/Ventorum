# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Check the front-page assets without tools, a GPU, or network access."""

import inspect
import json
import re
import runpy
import socket
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit

import matplotlib.pyplot as plt
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "_static" / "readme"


def test_readme_relative_links_and_images_exist():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    targets = re.findall(r"\]\(([^\s)]+)(?:\s+[^)]*)?\)", text)
    targets += re.findall(r'(?:src|href)=["\']([^"\']+)["\']', text)
    targets += re.findall(r"^\[[^\]]+\]:\s*(\S+)", text, flags=re.M)
    local = []
    for target in targets:
        url = urlsplit(target.strip("<>"))
        if url.scheme or url.netloc:
            continue
        path = ROOT / unquote(url.path)
        assert path.exists(), target
        local.append(path)
        if url.fragment and path.suffix == ".md":
            headings = re.findall(r"^#+\s+(.+)$", path.read_text(encoding="utf-8"), re.M)
            anchors = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}
            assert url.fragment in anchors, target
    assert any(path.suffix == ".png" for path in local)


@pytest.mark.slow
def test_figure_script_offline_and_time_axes_linear(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("The figure script must work offline.")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(sys, "argv", ["make_readme_figures.py", "--out", str(tmp_path)])
    namespace = runpy.run_path(str(ROOT / "validation/readme/make_readme_figures.py"), run_name="__main__")
    expected = {"comparison.png", "benchmarks.png", "verification.png", "hero.png",
                "throughput.png", "airfoils.png"}
    assert {p.name for p in tmp_path.glob("*.png")} == expected
    for name in expected:
        assert (ASSETS / name).is_file()
        pixels = plt.imread(tmp_path / name)
        assert pixels.shape[1] == 1600
        assert (tmp_path / name).stat().st_size <= 300_000

    figures = namespace["build_figures"](ASSETS / "data")
    time_axes = []
    try:
        for fig in figures.values():
            for ax in fig.axes:
                # All axes are linear, including any time axis added later.
                assert ax.get_xscale() == "linear"
                assert ax.get_yscale() == "linear"
                if "time" in ax.get_xlabel().lower() or "time" in ax.get_ylabel().lower():
                    time_axes.append(ax)
        assert time_axes, "The benchmark figure must contain a labelled time axis."
    finally:
        for fig in figures.values():
            plt.close(fig)


def test_public_data_has_provenance_and_no_identifiers():
    assert {p.name for p in (ASSETS / "data").glob("*.json")} == {
        "accuracy.json", "benchmarks.json", "verification.json", "hero.json", "airfoils.json", "wake.json"}
    for path in (ASSETS / "data").glob("*.json"):
        text = path.read_text(encoding="utf-8")
        data = json.loads(text, parse_constant=lambda value: pytest.fail(f"Non-finite JSON: {value}"))
        assert data["schema_version"] == 1
        assert data["generator"] == "validation/readme/run_readme_benchmarks.py"
        assert isinstance(data["provisional"], bool)
        assert not re.search(r"\b(?:T-\d{4}|D-\d{2}|P[123]-\d{2})\b", text)
        assert not re.search(r"[A-Za-z]:[\\/]|/home/|/Users/|\\\\", text)
        forbidden = {"hostname", "username", "serial", "fingerprint", "path"}

        def check_keys(obj, forbidden=forbidden):
            if isinstance(obj, dict):
                assert forbidden.isdisjoint(obj)
                for value in obj.values():
                    check_keys(value)
            elif isinstance(obj, list):
                for value in obj:
                    check_keys(value)

        check_keys(data)


def test_only_converged_successful_tools_are_ranked():
    from validation.readme.make_readme_figures import ranked_tools

    entries = {
        "good": {"ok": True, "converged": True, "median_s": 2.0, "version": "1.0"},
        "coarse": {"ok": True, "converged": False, "median_s": 0.1, "version": "1.0"},
        "failed": {"ok": False, "converged": True, "median_s": 0.01, "version": "1.0"},
        "untimed": {"ok": True, "converged": True, "median_s": None, "version": "1.0"},
    }
    assert [name for name, _ in ranked_tools(entries)] == ["good"]


def test_public_record_drops_raw_errors_and_paths():
    from validation.readme.run_readme_benchmarks import public_record

    raw = {"tool": "avl", "ok": False, "skipped": False, "reason": "private error",
           "mesh": 20, "mesh_label": "private location", "converged": None,
           "angles_deg": [4.0], "CL": [None], "CDi": [None], "samples_s": [], "median_s": None}
    result = public_record(raw, version=None)
    assert "private" not in json.dumps(result)
    assert result["status"] == "failed; see external run log"
    raw.update(ok=False, skipped=True)
    assert public_record(raw, version=None)["status"] == "unavailable; see harness requirements"


@pytest.mark.parametrize("fail_warmup", [True, False])
def test_failed_timing_does_not_publish_a_sample(fail_warmup):
    from validation.readme.run_readme_benchmarks import checked_samples
    from validation.speed.base import SweepResult

    calls = 0

    def failed_run(*args):
        nonlocal calls
        calls += 1
        if not fail_warmup and calls == 1:
            return SweepResult(tool="test", case_id="rect", mesh_label="20", mesh=20,
                               angles_deg=[4.0], CL=[0.3], CDi=[0.004], ok=True, elapsed_s=0.1)
        return SweepResult(tool="test", case_id="rect", mesh_label="20", mesh=20,
                           angles_deg=[4.0], CL=[None], CDi=[None], ok=False, elapsed_s=0.1)

    with pytest.raises(RuntimeError, match="failed"):
        checked_samples(failed_run, (), repeats=1)


def test_readme_distinguishes_stored_and_current_glauert_references():
    """Check the V2 reference in the figure separately from the current default."""
    from ventorum.reference import glauert_monoplane

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    caption = text.split("](docs/_static/readme/verification.png)", 1)[1].split("## ", 1)[0]
    terms = re.search(r"stored V2 reference uses (\d+) odd terms", caption)
    assert terms
    current = inspect.signature(glauert_monoplane).parameters["n_terms"].default
    assert f"current default of {current} odd terms" in caption
    data = json.loads((ASSETS / "data/verification.json").read_text(encoding="utf-8"))
    rows = [row for row in data["rows"] if row["reference"] == "glauert"]
    assert rows
    for row in rows:
        reference = glauert_monoplane(row["AR"], row["taper"], n_terms=int(terms[1]))
        np.testing.assert_allclose(reference, [row["slope_reference_per_rad"], row["e_reference"]],
                                   rtol=1e-12, atol=1e-14)


@pytest.mark.slow
def test_verification_collector_uses_the_classical_lifting_line():
    """Check the lift slope [1/rad] and efficiency [-] against the verification cases."""
    from validation import run_verification as verification
    from validation.readme.run_readme_benchmarks import verification_data
    from ventorum.reference import glauert_monoplane

    rows = verification_data()
    # Require one row for each case in the V1 and V2 verification grids.
    expected = Counter(product(("elliptic",), (4.0, 8.0, 16.0), (1.0, 0.9), ("fourier", "linear", "nonlinear")))
    expected.update(product(("glauert",), (4.0, 6.0, 8.0, 10.0), (1.0, 0.5, 0.25), ("fourier", "linear")))
    cases = Counter()
    for row in rows:
        parameter = row["a0_fraction"] if row["reference"] == "elliptic" else row["taper"]
        cases[row["reference"], row["AR"], parameter, row["solver"]] += 1
    assert cases == expected

    for row in rows:
        if row["reference"] == "elliptic":
            a0 = row["a0_fraction"] * 2 * np.pi
            wing = verification.elliptic(row["AR"], a0=a0)
            count = 40
            slope = a0 / (1.0 + a0 / (np.pi * verification.ar_of(wing)))
            np.testing.assert_allclose(
                [row["slope_reference_per_rad"], row["e_reference"]],
                [slope, 1.0], rtol=1e-12, atol=1e-14,
            )
        else:
            assert row["reference"] == "glauert"
            wing = verification.tapered(row["AR"], row["taper"], straight_qc=True)
            count = 60 if row["solver"] == "fourier" else 40
            np.testing.assert_allclose(
                [row["slope_reference_per_rad"], row["e_reference"]],
                glauert_monoplane(row["AR"], row["taper"]), rtol=1e-12, atol=1e-14,
            )
        totals = verification.run(wing, row["solver"], n=count, section_point="quarter_chord")
        np.testing.assert_allclose(
            [row["slope_per_rad"], row["e"]],
            [verification.lift_slope(totals, row["solver"]), totals.e], rtol=1e-12, atol=1e-14,
        )
    assert {row["reference"] for row in rows} == {"elliptic", "glauert"}


def test_public_measurements_are_complete_and_consistent():
    for name in ("accuracy.json", "benchmarks.json"):
        data = json.loads((ASSETS / "data" / name).read_text(encoding="utf-8"))
        assert data["cases"]
        for case in data["cases"]:
            assert set(case["tools"]) == {"avl", "vspaero", "flow5", "aerosandbox", "machupx", "ventorum"}
            for entry in case["tools"].values():
                if not entry["ok"]:
                    assert entry["median_s"] is None
                    continue
                assert entry["version"]
                assert len(entry["CL"]) == len(entry["CDi"]) == len(entry["angles_deg"])
                assert np.all(np.isfinite(entry["CL"] + entry["CDi"]))
                if entry["median_s"] is not None:
                    assert entry["converged"]
                    assert len(entry["samples_s"]) == entry["repeats"]
                    assert np.median(entry["samples_s"]) == entry["median_s"]
                if entry["converged"]:
                    assert entry["cl_change"] < data["convergence_tolerance"]
                    assert entry["cdi_change"] < data["convergence_tolerance"]
    for case in data["devices"]:
        if case["gpu"] is not None:
            assert case["gpu_status"] == "measured"
            reference = np.array(case["cpu_coefficients"])
            actual = np.array(case["gpu_coefficients"])
            bounds = 1e-5 * np.maximum(np.max(np.abs(reference), axis=0), 1e-9) + 1e-14
            assert np.all(np.abs(actual - reference) < bounds)


@pytest.mark.parametrize("flags", [
    ["--quick"], ["--accuracy-only"], ["--tools", "ventorum"],
    ["--families", "vlm"], ["--no-airfoils"], ["--sections", "hero"], ["--repeats", "1"],
    ["--airfoil-tools", "xfoil"],
])
def test_final_run_refuses_partial_measurements(flags, capsys):
    from validation.readme.run_readme_benchmarks import main

    with pytest.raises(SystemExit) as exc:
        main(["--out", str(ROOT.parent / "unused-readme-output"), "--final", *flags])
    assert exc.value.code == 2
    assert "final run" in capsys.readouterr().err


def test_raw_diagnostic_stays_outside_public_data(tmp_path, monkeypatch):
    from validation.readme import run_readme_benchmarks as collect

    raw = {"tool": "avl", "ok": False, "skipped": False, "reason": "test failure detail",
           "mesh": 20, "mesh_label": "20", "converged": None, "angles_deg": [4.0],
           "CL": [None], "CDi": [None], "samples_s": [], "median_s": None}
    monkeypatch.setattr(collect.runner, "converge_tool", lambda *args, **kwargs: raw)
    records = collect.cross_tool_data(tmp_path, True, 1, 1.0, ["avl"], True)
    saved = json.loads((tmp_path / "runs/rect_avl/convergence_record.json").read_text(encoding="utf-8"))
    assert saved["reason"] == raw["reason"]
    assert raw["reason"] not in json.dumps(records)


def test_large_device_defaults_and_family_options():
    from validation.readme.run_readme_benchmarks import argument_parser, device_cases

    args = argument_parser().parse_args(["--out", "unused", "--full"])
    records = device_cases(args)
    assert {r["case"] for r in records} == {"small solve", "batch sweep", "large solve"}
    batch = next(r for r in records if r["case"] == "batch sweep")
    large = next(r for r in records if r["case"] == "large solve")
    assert batch["cases"] >= 256
    assert batch["total_panels"] == 2048
    assert large["total_panels"] == 8192
    assert args.families == "llt,vlm,3dp"
    assert args.airfoils
    override = argument_parser().parse_args([
        "--out", "unused", "--batch-span", "12", "--batch-chord", "8",
        "--batch-cases", "17", "--single-span", "20", "--single-chord", "10"])
    changed = device_cases(override)
    assert changed[1]["cases"] == 17
    assert changed[1]["total_panels"] == 192
    assert changed[2]["total_panels"] == 400


def test_readme_status_follows_data_without_manual_edit(tmp_path):
    from validation.readme.make_readme_figures import update_readme_status

    path = tmp_path / "README.md"
    path.write_text("before\n<!-- benchmark-status:start -->\nold\n"
                    "<!-- benchmark-status:end -->\nafter", encoding="utf-8")
    data = json.loads((ASSETS / "data/benchmarks.json").read_text(encoding="utf-8"))
    for provisional in (True, False, True):
        data["provisional"] = provisional
        update_readme_status(path, data)
        text = path.read_text(encoding="utf-8")
        assert ("provisional" in text.lower()) is provisional
        assert text.startswith("before\n") and text.endswith("\nafter")


def test_throughput_and_avl_difference_are_numeric():
    from validation.readme.make_readme_figures import difference_percent, throughput

    assert throughput({"median_s": 2.0, "angles_deg": [0, 1, 2, 3]}) == 2.0
    assert throughput({"median_s": None, "angles_deg": [0]}) is None
    # Peak normalization avoids a zero-lift singularity.
    np.testing.assert_allclose(difference_percent([0.1, 2.2], [0, 2]), [5, 10])


def test_airfoil_missing_points_are_not_interpolated():
    from validation.readme.airfoil_data import align_polar, valid_point_count

    result = align_polar([-4, 0, 4], [-4, 4], [0.1, 0.3], [0.01, 0.02], [-0.1, -0.2])
    assert result["converged"] == [True, False, True]
    assert result["CL"] == [0.1, None, 0.3]
    assert valid_point_count(result) == 2
    result["CD"][2] = None
    assert valid_point_count(result) == 1


def test_airfoil_panel_count_includes_blunt_trailing_edge():
    from ventorum.airfoil.geometry import AirfoilShape
    from validation.readme.airfoil_data import airfoil_mesh_counts

    shape = AirfoilShape.naca("0012", n_points=161)
    assert airfoil_mesh_counts(shape) == {"nodes": 161, "panels": 161, "te_closure_panels": 1}


def test_xfoil_short_temporary_names_stay_in_configured_root(tmp_path, monkeypatch):
    import tempfile
    from validation.readme.airfoil_data import xfoil_temporary_paths
    from ventorum.aero import xfoil_runner

    # The temporary root can be long in CI; check shortening without a tool run.
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    original = xfoil_runner.tempfile
    with xfoil_temporary_paths():
        with xfoil_runner.tempfile.TemporaryDirectory(prefix="long_tool_prefix_") as folder:
            path = Path(folder)
            assert path.parent == tmp_path.resolve()
            assert len(path.name) == 4
            assert path.is_dir()
        assert not path.exists()
    assert xfoil_runner.tempfile is original


def test_family_data_and_hero_have_explicit_methods():
    data = json.loads((ASSETS / "data/benchmarks.json").read_text(encoding="utf-8"))
    assert {row["family"] for row in data["families"]} == {"llt", "vlm", "3dp"}
    for row in data["families"]:
        for case in row["cases"]:
            for name, entry in case["tools"].items():
                assert entry["family"] == row["family"]
                if name.endswith("_gpu") and entry["median_s"] is not None:
                    assert entry["device"] == "gpu"
                    assert entry["parity_passed"]
    hero = json.loads((ASSETS / "data/hero.json").read_text(encoding="utf-8"))
    assert hero["source"] == "validation/readme/example_data.py:hero_aircraft"
    assert hero["solver"] == "Ventorum-VLM"
    assert len(hero["surfaces"]) == 2
    assert any(c["deflection_deg"] != 0 for c in hero["controls"])
    for surface in hero["surfaces"]:
        assert len(surface["vertices_m"]) == len(surface["section_cl"])
        assert np.all(np.isfinite(surface["vertices_m"]))


def test_airfoil_records_keep_every_requested_angle():
    data = json.loads((ASSETS / "data/airfoils.json").read_text(encoding="utf-8"))
    assert {case["airfoil"] for case in data["cases"]} == {"NACA 2412", "NACA 0012"}
    for case in data["cases"]:
        assert case["Re"] == 1e6 and case["mach"] == 0 and case["ncrit"] == 9
        assert case["angles_deg"] == list(range(-4, 13))
        for entry in case["tools"].values():
            assert entry["panels"] > 0
            for key in ("CL", "CD", "CM", "converged"):
                assert len(entry[key]) == len(case["angles_deg"])
            for i, converged in enumerate(entry["converged"]):
                if not converged:
                    assert all(entry[key][i] is None for key in ("CL", "CD", "CM"))


def test_output_directory_is_absolute_before_external_calls(monkeypatch, tmp_path):
    from validation.readme.run_readme_benchmarks import output_directory

    monkeypatch.chdir(tmp_path)
    result = output_directory(Path("raw"))
    assert result.is_absolute()
    assert result == (tmp_path / "raw").resolve()


def test_thick_surface_inputs_and_lifting_line_helper_are_scoped():
    from validation.readme.family_data import family_adapter, thick_script
    from validation.speed import adapter_aerosandbox, adapter_vspaero

    original = adapter_vspaero.analysis_script_text
    text = thick_script("model.vsp3", [0.0, 4.0], 8.0, 8.0, 1.0, 2)
    assert text.count('"GeomSet", allSet') == 2
    assert text.count('"ThinGeomSet", noSet') == 2
    with family_adapter("3dp", "vspaero"):
        assert adapter_vspaero.analysis_script_text is thick_script
    assert adapter_vspaero.analysis_script_text is original
    helper = adapter_aerosandbox.HELPER
    describe = adapter_aerosandbox.describe_mesh
    with family_adapter("llt", "aerosandbox"):
        assert adapter_aerosandbox.HELPER.name == "run_lifting_line.py"
        assert adapter_aerosandbox.describe_mesh(20) == "span 20, NonlinearLiftingLine"
    assert adapter_aerosandbox.HELPER == helper
    assert adapter_aerosandbox.describe_mesh is describe


def test_device_context_restores_settings_after_failure():
    from ventorum import gpu
    from validation.readme.family_data import selected_device

    old = gpu.get_device(), gpu.get_precision()
    with pytest.raises(RuntimeError, match="test failure"):
        with selected_device("cpu", "float32"):
            assert gpu.get_device() == "cpu"
            assert gpu.get_precision() == "float32"
            raise RuntimeError("test failure")
    assert (gpu.get_device(), gpu.get_precision()) == old


def test_partial_vlm_selection_keeps_a_reference_and_gpu_skip(tmp_path, monkeypatch):
    from validation.readme import family_data as families

    raw = {"tool": "ventorum", "ok": True, "skipped": False, "mesh": 40,
           "converged": True, "cl_change": 0.001, "cdi_change": 0.001,
           "angles_deg": [-4.0, 4.0, 10.0], "CL": [-0.3, 0.3, 0.8],
           "CDi": [0.01, 0.01, 0.02], "median_s": None, "samples_s": [], "repeats": 0}
    monkeypatch.setattr(families.runner, "converge_tool", lambda *args: dict(raw))
    monkeypatch.setattr(families.gpu, "available", lambda: False)
    records = families.family_data(tmp_path, True, 1, 1.0, ["vlm"],
                                   [{"id": "rect", "tools": {}}], accuracy_only=True)
    entries = records[0]["cases"][0]["tools"]
    assert entries["ventorum"]["label"] == "Ventorum-VLM CPU"
    assert entries["ventorum_gpu"]["median_s"] is None
    assert entries["ventorum_gpu"]["skipped"]


def test_bad_device_parity_retains_cpu_without_a_gpu_bar(tmp_path, monkeypatch):
    from validation.readme import run_readme_benchmarks as collect

    def result(*args, **kwargs):
        execution = collect.gpu.get_device()
        return SimpleNamespace(converged=True,
                               totals=SimpleNamespace(CL=2.0 if execution == "gpu" else 0.3,
                                                      CDi=0.01, Cm=-0.05),
                               details={"dispatch": {"device": execution}})

    monkeypatch.setattr(collect.vt, "analyze", result)
    monkeypatch.setattr(collect.vt, "analyze_sweep", lambda *a, **k: [result()])
    monkeypatch.setattr(collect.gpu, "available", lambda: True)
    monkeypatch.setattr(collect, "measure", lambda call, repeats, use_gpu=False:
                        ({"median_s": 1.0, "samples_s": [1.0]}, call()))
    args = collect.argument_parser().parse_args(["--out", str(tmp_path), "--batch-cases", "1"])
    rows = collect.device_benchmarks(args, 1)
    assert all(row["cpu"]["median_s"] == 1.0 for row in rows)
    assert all(row["gpu"] is None for row in rows)
    assert all("parity failed" in row["gpu_status"] for row in rows)
    assert len(list((tmp_path / "devices").glob("*_gpu_error.json"))) == 3


def test_benchmark_figures_follow_final_flag():
    from validation.readme.make_readme_figures import benchmark_figure, throughput_figure

    data = json.loads((ASSETS / "data/benchmarks.json").read_text(encoding="utf-8"))
    data["provisional"] = False
    for build in (benchmark_figure, throughput_figure):
        fig = build(data)
        try:
            assert not any("provisional" in t.get_text().lower() for t in fig.texts)
            assert any("quiet machine" in t.get_text().lower() for t in fig.texts)
        finally:
            plt.close(fig)


def test_hero_shows_both_solved_meshes_without_load_inset():
    from validation.readme.make_readme_figures import hero_figure

    data = json.loads((ASSETS / "data/hero.json").read_text(encoding="utf-8"))
    assert data["panel3d"]["solver"] == "Ventorum-3DP"
    assert data["section_shape"] == "NACA 0012"
    assert {s["name"] for s in data["panel3d"]["surfaces"]} == {"wing", "v_tail"}
    controls = {c["name"]: c for c in data["controls"]}
    assert set(controls) == {"aileron", "flap", "ruddervator"}
    assert not controls["aileron"]["symmetric"]
    assert all(c["deflection_deg"] != 0 for c in controls.values())
    for model, key in ((data, "panel_dcp"), (data["panel3d"], "panel_cp")):
        assert model["converged"]
        for surface in model["surfaces"]:
            assert len(surface["vertices_m"]) == len(surface[key])
            assert np.all(np.isfinite(surface["vertices_m"]))
            assert np.all(np.isfinite(surface[key]))
    fig = hero_figure(data)
    try:
        assert sum(ax.name == "3d" for ax in fig.axes) == 2
        labels = " ".join(t.get_text() for t in fig.findobj(plt.Text))
        assert "Ventorum-VLM" in labels and "Ventorum-3DP" in labels
        assert "CL" not in labels and "CDi" not in labels
        assert not any(ax.get_ylabel() == "Lift per span [N/m]" for ax in fig.axes)
        views = [ax for ax in fig.axes if ax.name == "3d"]
        assert views[0].elev == views[1].elev and views[0].azim == views[1].azim
        np.testing.assert_array_equal(views[0].get_w_lims(), views[1].get_w_lims())
    finally:
        plt.close(fig)


@pytest.mark.slow
def test_hero_collector_keeps_panel_solution_and_control_geometry(monkeypatch):
    from validation.readme import example_data as collect

    analyze = collect.vt.analyze
    solved = {}
    inputs = []

    def capture(aircraft, **kwargs):
        inputs.append(aircraft)
        result = analyze(aircraft, **kwargs)
        solved[kwargs["settings"].solver_type] = result
        return result

    monkeypatch.setattr(collect.vt, "analyze", capture)
    data = collect.hero_data(n_chord=8, n_panels=4)
    assert inputs[0] is inputs[1]
    panel = solved["panel3d"]
    mesh = panel.details["mesh"]
    assert not mesh.half
    assert len(mesh.panels) < 2000
    for component, surface in enumerate(data["panel3d"]["surfaces"]):
        mask = mesh.component == component
        np.testing.assert_allclose(surface["vertices_m"], mesh.nodes[mesh.panels[mask]], atol=5e-7, rtol=0)
        np.testing.assert_allclose(surface["panel_cp"], panel.details["cp"][mask], atol=5e-7, rtol=0)
    lattice = solved["vlm"].details["lattice"]
    gamma = solved["vlm"].details["gamma"]
    for index, surface in enumerate(data["surfaces"]):
        mask = lattice.strip_surface[lattice.panel_strip] == index
        quad = np.array(surface["vertices_m"])
        area = 0.5 * np.linalg.norm(np.cross(quad[:, 2] - quad[:, 0], quad[:, 3] - quad[:, 1]), axis=1)
        bound = np.linalg.norm(quad[:, 1] - quad[:, 0], axis=1)
        expected = 2 * gamma[mask] * bound / (data["V_inf_m_s"] * area)
        np.testing.assert_allclose(surface["panel_dcp"], expected, atol=1e-5, rtol=1e-5)
    # Remove dihedral from the height before checking both aileron tips.
    angle = inputs[0].surfaces[0].dihedral
    for model in (data, data["panel3d"]):
        wing = model["surfaces"][0]
        vertices = np.asarray(wing["vertices_m"]).reshape(-1, 3)
        normal = vertices[:, 2] * np.cos(angle) - np.abs(vertices[:, 1]) * np.sin(angle)
        # Taper sweeps the hinge axis, so rotation also moves the tip spanwise.
        # The last five percent contains only tip nodes on this small mesh.
        right = np.flatnonzero(vertices[:, 1] > 0.95 * 6.0 * np.cos(angle))
        left = np.flatnonzero(vertices[:, 1] < -0.95 * 6.0 * np.cos(angle))
        assert normal[right[np.argmax(vertices[right, 0])]] < 0
        assert normal[left[np.argmax(vertices[left, 0])]] > 0
        assert abs(normal[right[np.argmax(vertices[right, 0])]]) > 0.02
        assert abs(normal[left[np.argmax(vertices[left, 0])]]) > 0.02


def test_hero_aircraft_is_a_dihedral_wing_and_mirrored_v_tail():
    from validation.readme.example_data import hero_aircraft

    aircraft = hero_aircraft()
    assert [s.name for s in aircraft.surfaces] == ["wing", "v_tail"]
    wing, tail = aircraft.surfaces
    assert 0 < wing.dihedral < np.radians(10)
    assert np.radians(30) <= tail.dihedral <= np.radians(40)
    assert wing.is_symmetric and tail.is_symmetric
    assert tail.position[0] > max(s.chord for s in wing.sections)
    assert tail.position[2] > wing.position[2]
    assert all(s.shape == "0012" for surface in aircraft.surfaces for s in surface.sections)
    controls = {c.name: c for surface in aircraft.surfaces for c in surface.controls}
    assert set(controls) == {"aileron", "flap", "ruddervator"}
    assert not controls["aileron"].symmetric
    assert controls["flap"].symmetric and controls["ruddervator"].symmetric
    assert all(np.radians(10) <= c.deflection <= np.radians(15) for c in controls.values())


def test_wake_collector_uses_public_strength_snapshots(monkeypatch):
    from validation.readme import example_data as collect

    respond = collect.vt.time_response
    snapshots = []

    def capture(*args, **kwargs):
        assert kwargs["store"] == "strengths"
        result = respond(*args, **kwargs)
        snapshots.append(result)
        return result

    monkeypatch.setattr(collect.vt, "time_response", capture)
    data = collect.wake_data(frame_steps=[1, 3])
    assert data["source"] == "validation/readme/example_data.py"
    for frame in data["frames"]:
        assert len(frame["gust_w_m_s"]) == len(data["gust_line_m"])
        assert frame["rows"] * data["n_strips"] == len(frame["gamma_m2_s"])
    assert len(data["frames"]) == len(snapshots) == 2
    for frame, result in zip(data["frames"], snapshots):
        corners = np.asarray(frame["nodes_m"])[frame["rings"]]
        np.testing.assert_allclose(corners, result.wake_corners.reshape(-1, 4, 3), atol=5e-6, rtol=0)
        np.testing.assert_allclose(frame["gamma_m2_s"], result.gamma_wake.ravel(), atol=5e-6, rtol=0)
        assert frame["time_s"] == result.time[-1]
        assert frame["CL"] == result.CL[-1]


@pytest.mark.slow
def test_wake_gif_rebuilds_offline_from_compact_data(tmp_path, monkeypatch):
    from PIL import Image
    from validation.readme.make_readme_figures import main, wake_animation
    import ventorum as vt

    def refused(*args, **kwargs):
        raise AssertionError("The renderer must not solve or use the network.")

    monkeypatch.setattr(socket, "socket", refused)
    monkeypatch.setattr(socket, "create_connection", refused)
    monkeypatch.setattr(vt, "analyze", refused)
    monkeypatch.setattr(vt, "time_response", refused)
    data_file = ASSETS / "data/wake.json"
    data = json.loads(data_file.read_text(encoding="utf-8"))
    assert 40 <= len(data["frames"]) <= 60
    assert data_file.stat().st_size < 2_000_000
    assert "docs/_static/readme/wake.gif" in (ROOT / "README.md").read_text(encoding="utf-8")
    main(["--out", str(tmp_path), "--only", "wake"])
    for path in (ASSETS / "wake.gif", tmp_path / "wake.gif"):
        assert path.is_file()
        assert path.stat().st_size < 4_000_000
        with Image.open(path) as gif:
            assert gif.n_frames == len(data["frames"])
            assert gif.info["loop"] == 0
    fig, animation = wake_animation(data)
    try:
        assert animation is not None
        fig.canvas.draw()
        for ax in fig.axes:
            assert ax.get_xscale() == ax.get_yscale() == "linear"
    finally:
        plt.close(fig)


def test_illustration_collection_does_not_measure_or_touch_benchmarks(tmp_path, monkeypatch):
    from validation.readme import example_data, run_readme_benchmarks as collect

    def no_timing(*args, **kwargs):
        raise AssertionError("Illustration collection must not measure time.")

    monkeypatch.setattr(collect, "measure", no_timing)
    monkeypatch.setattr(collect, "cross_tool_data", no_timing)
    monkeypatch.setattr(collect, "machine_description", lambda: {})
    monkeypatch.setattr(collect, "output_directory", lambda path: path)
    monkeypatch.setattr(example_data, "hero_data", lambda: {"solver": "Ventorum-VLM"})
    monkeypatch.setattr(example_data, "wake_data", lambda: {"frames": []})
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    sentinel = '{"provisional":false,"kept":true}\n'
    (data_dir / "benchmarks.json").write_text(sentinel, encoding="utf-8")
    collect.main(["--out", str(tmp_path / "raw"), "--data-dir", str(data_dir), "--sections", "hero,wake"])
    assert (data_dir / "hero.json").is_file()
    assert (data_dir / "wake.json").is_file()
    assert (data_dir / "benchmarks.json").read_text(encoding="utf-8") == sentinel


def test_intersecting_hero_keeps_refusal_without_pressure_values(monkeypatch):
    from validation.readme import example_data as collect
    from validation.readme.make_readme_figures import hero_figure

    analyze = collect.vt.analyze

    def refused_panel(aircraft, **kwargs):
        if kwargs["settings"].solver_type == "panel3d":
            raise ValueError("3D panel surfaces touch. The 3D panel method does not support joined closed surfaces.")
        return analyze(aircraft, **kwargs)

    monkeypatch.setattr(collect.vt, "analyze", refused_panel)
    data = collect.hero_data(n_chord=20, n_panels=4)
    panel = data["panel3d"]
    assert not panel["converged"]
    assert panel["surfaces"] == []
    assert "intersecting" in panel["status"]
    assert "does not support joined closed surfaces" in panel["notes"][0]
    fig = hero_figure(data)
    try:
        assert sum(ax.name == "3d" for ax in fig.axes) == 1
        labels = " ".join(t.get_text() for t in fig.findobj(plt.Text))
        assert "CL" not in labels and "CDi" not in labels
        assert not any(ax.get_ylabel() == "Lift per span [N/m]" for ax in fig.axes)
    finally:
        plt.close(fig)


@pytest.mark.slow
def test_dual_mesh_export_on_separated_test_surfaces(monkeypatch):
    from validation.readme import example_data as collect
    from validation.readme.make_readme_figures import hero_figure

    aircraft = collect.hero_aircraft()
    # This synthetic fixture tests the exporter only. It is never published.
    aircraft.surfaces[1].position[0] += 2.0
    aircraft.surfaces[1].position[2] += 1.5
    monkeypatch.setattr(collect, "hero_aircraft", lambda: aircraft)
    data = collect.hero_data(n_chord=10, n_panels=4)
    assert data["panel3d"]["converged"]
    assert data["panel3d"]["panels"] < 2000
    assert all(len(s["vertices_m"]) == len(s["panel_cp"]) for s in data["panel3d"]["surfaces"])
    fig = hero_figure(data)
    try:
        assert sum(ax.name == "3d" for ax in fig.axes) == 2
        labels = " ".join(t.get_text() for t in fig.findobj(plt.Text))
        assert "Ventorum-VLM" in labels and "Ventorum-3DP" in labels
    finally:
        plt.close(fig)


def test_illustration_captions_follow_data_and_preserve_readme(tmp_path):
    from validation.readme.make_readme_figures import update_illustration_captions

    path = tmp_path / "README.md"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for name in ("hero", "wake"):
        data = json.loads((ASSETS / f"data/{name}.json").read_text(encoding="utf-8"))
        if name == "hero":
            data["panel3d"]["converged"] = False
        (data_dir / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    path.write_text("before\n<!-- hero-caption:start --><!-- hero-caption:end -->\n"
                    "<!-- wake-caption:start --><!-- wake-caption:end -->\nafter", encoding="utf-8")
    update_illustration_captions(path, data_dir, ["hero"])
    text = path.read_text(encoding="utf-8")
    assert "no 3DP pressure result is shown" in text
    assert "<!-- wake-caption:start --><!-- wake-caption:end -->" in text
    update_illustration_captions(path, data_dir, None)
    text = path.read_text(encoding="utf-8")
    assert "stored solver snapshots" in text
    assert text.startswith("before\n") and text.endswith("\nafter")
    hero_path = data_dir / "hero.json"
    data = json.loads(hero_path.read_text(encoding="utf-8"))
    data["panel3d"]["converged"] = True
    hero_path.write_text(json.dumps(data), encoding="utf-8")
    update_illustration_captions(path, data_dir, ["hero"])
    text = path.read_text(encoding="utf-8")
    assert "Ventorum-VLM and Ventorum-3DP" in text
    assert "3DP view is unavailable" not in text
