"""Regression checks for file handling, polar sources, drag and plot data."""

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest

import ventorum as vt
import ventorum.aero.polar_source as polar_source
import ventorum.aero.xfoil_runner as xfoil_runner
from ventorum.aero.drag_speed import result_speed
from ventorum.aero.parasite import DragComponent, flat_plate_cf, parasite_drag
from ventorum.aero.polar_cache import PolarCache
from ventorum.aero.polar_table import PolarTable
from ventorum.airfoil import airfoil
from ventorum.core.config import load_aircraft_from_json, save_aircraft_to_json
from ventorum.core.errors import ValidityError
from ventorum.geometry.processing import discretize_surface
from ventorum.panel2d.solver import solve_inviscid
from ventorum.visualization.airfoil2d import plot_ground_effect_cp


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _wing(name="Wing", semi_span=5.0, chord=1.5, **kwargs):
    return vt.LiftingSurface(
        name=name, semi_span=semi_span,
        sections=[vt.WingSection(0.0, chord), vt.WingSection(1.0, chord)],
        **kwargs,
    )


def _solve(aircraft, **kwargs):
    return vt.analyze(
        aircraft, settings=vt.SolverSettings(n_panels=4, spacing="uniform"),
        **kwargs,
    )


def test_shape_reference_json_round_trip(tmp_path):
    shape = airfoil("2412", n_points=41).with_flap(x_hinge=0.75, deflection=20.0)
    wing = _wing()
    for section in wing.sections:
        section.shape = shape
    path = tmp_path / "aircraft.json"
    save_aircraft_to_json(vt.Aircraft(surfaces=[wing]), path)
    loaded = load_aircraft_from_json(path).surfaces[0].sections[0].shape
    assert loaded.reference == shape.reference
    np.testing.assert_array_equal(loaded.coords, shape.coords)
    before, after = solve_inviscid(shape, 4.0), solve_inviscid(loaded, 4.0)
    np.testing.assert_array_equal(after.Cl, before.Cl)
    np.testing.assert_array_equal(after.Cm, before.Cm)
    old = json.loads(path.read_text(encoding="utf-8"))
    for section in old["surfaces"][0]["sections"]:
        section["shape"].pop("reference", None)
    legacy = vt.aircraft_from_json(json.dumps(old))
    assert legacy.surfaces[0].sections[0].shape.reference is None


def test_xfoil_cache_separates_executable_paths(tmp_path, monkeypatch):
    calls = []

    def run(name, Re, lo, hi, step, **kwargs):
        calls.append(kwargs["executable"])
        return vt.TabulatedAirfoil(
            alpha=np.radians([lo, hi]), Cl_data=np.full(2, len(calls)),
            Cd_data=np.full(2, 0.01), Re=Re,
        )

    monkeypatch.setattr(polar_source, "run_xfoil", run)
    monkeypatch.setattr(polar_source, "xfoil_version", lambda exe: "XFOIL 6.99")
    cache = PolarCache(tmp_path / "cache")
    a = polar_source.XfoilPolarSource(cache=cache, executable=str(tmp_path / "single" / "xfoil"))
    b = polar_source.XfoilPolarSource(cache=cache, executable=str(tmp_path / "double" / "xfoil"))
    first = a.polar("naca 2412", 1e6, [0.0, 2.0, 4.0])
    second = b.polar("naca 2412", 1e6, [0.0, 2.0, 4.0])
    assert len(calls) == 2
    assert first.Cl(0.0) != second.Cl(0.0)
    a.polar("naca 2412", 1e6, [0.0, 2.0, 4.0])
    assert len(calls) == 2


@pytest.mark.parametrize("angles", [[1.0, 3.0, 5.0], [-5.0, -3.0, -1.0], [-3.0, 1.0, 5.0], [0.3], [0.0, 1.5, 4.0],
                                   [-2 / 3, 0.0, 2 / 3], [-1.5, -0.5, 0.5, 1.5]])
def test_xfoil_from_zero_includes_end_angles(angles, monkeypatch):
    def start(exe, commands, timeout, check):
        polar_path = Path(commands[commands.index("pacc") + 1])
        points = []
        for command in commands:
            if command.startswith("aseq "):
                lo, hi, step = map(float, command.split()[1:])
                # XFOIL 6.99 can pass the end angle on an incomplete step.
                count = int(np.ceil((hi - lo) / step - 1e-9)) + 1
                points.extend(lo + np.arange(count) * step)
            elif command.startswith("alfa "):
                points.append(float(command.split()[1]))
        lines = [
            " XFOIL Version 6.99",
            " Mach = 0.000  Re = 1.000 e 6  Ncrit = 9.000",
            " alpha CL CD CDp CM Top_Xtr Bot_Xtr",
            " ------ -------- --------- --------- -------- -------- --------",
        ]
        lines.extend(f" {a:.3f} {0.11*a:.6f} 0.006 0.001 -0.05 0.5 0.5" for a in points)
        polar_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="XFOIL Version 6.99\n G raphics-enable flag: F\n", stderr="")

    monkeypatch.setattr(xfoil_runner, "_start_xfoil", start)
    source = polar_source.XfoilPolarSource(cache=False, executable="mock_xfoil")
    polar = source.polar("naca 0012", 1e6, angles)
    np.testing.assert_allclose(np.degrees(polar.alpha)[[0, -1]], [min(angles), max(angles)], atol=1e-6)
    np.testing.assert_array_equal(polar.alpha, np.radians(angles))
    np.testing.assert_allclose(polar.Cl_data, 0.11 * np.array(angles), rtol=0, atol=5e-7)


@pytest.mark.parametrize("re,kwargs", [(1.0, {}), (0.5, {}), (1e6, {"roughness": 0.5, "length": 0.01})])
def test_flat_plate_refuses_undefined_evaluation(re, kwargs):
    with pytest.raises(ValueError, match="Reynolds"):
        flat_plate_cf(re, **kwargs)


def test_parasite_drag_checks_mach_scope():
    component = DragComponent(name="wing", wetted_area=20.0, reference_length=1.5, form_factor=1.2)
    with pytest.raises(ValidityError, match="mach"):
        parasite_drag([component], vt.FlightCondition(V_inf=272.0, mach=0.8), s_ref=10.0)


def test_convergence_initial_index_and_residual_units():
    result = vt.SolverResult(residual_history=[0.01, 1e-5], iterations=1)
    ax = vt.plot_convergence(result).axes[0]
    np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0, 1])
    assert "residual" in ax.get_ylabel().lower()
    assert "[-]" in ax.get_ylabel()


def test_component_profile_drag_on_negative_lift_surface():
    wing = _wing()
    tail = _wing("Tail", 2.0, 0.8, incidence=np.radians(-8.0), position=np.array([4.5, 0.0, 0.0]))
    for surf in (wing, tail):
        for section in surf.sections:
            section.airfoil = vt.LinearAirfoil(Cd0=0.01)
    result = _solve(vt.Aircraft(surfaces=[wing, tail]), alpha_deg=2.0, V_inf=30.0)
    ax = vt.plot_component_breakdown(result).axes[0]
    sw = result.spanwise[1]
    assert np.all(sw.gamma < 0.0)
    lattice = result.details["lattice"]
    widths = lattice.width[lattice.surfaces[1].strips]
    # The profile drag of a strip has the dynamic pressure of its local speed |W|.
    q = 0.5 * result.condition.rho * result_speed(result)[lattice.surfaces[1].strips] ** 2
    expected = np.sum((sw.local_lift * sw.alpha_i + q * sw.chord * sw.Cd_profile) * widths)
    assert ax.patches[3].get_height() == pytest.approx(expected)


def test_span_loading_uses_mirrored_root():
    right = _wing("Right", 3.0, 1.0, is_symmetric=False, position=np.array([0.0, 1.5, 0.0]))
    aircraft = vt.Aircraft(surfaces=[right, right.mirrored("Left")])
    result = _solve(aircraft, alpha_deg=5.0, V_inf=30.0)
    ax = vt.plot_span_loading(aircraft, result).axes[0]
    moments = [line.split(": ")[1] for line in ax.texts[0].get_text().splitlines() if "Bending" in line]
    assert moments[0] == moments[1]


@pytest.mark.parametrize("banked", [True, False])
def test_span_loading_matches_solved_stability_lift(banked):
    wing = _wing(dihedral=0.0 if banked else np.radians(35.0))
    aircraft = vt.Aircraft(surfaces=[wing])
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(5.0), h=1.5 if banked else None,
                                   phi=np.radians(10.0) if banked else 0.0)
    result = _solve(aircraft, condition=condition)
    expected = result.totals.CL * 0.5 * condition.rho * condition.V_inf**2 * aircraft.S_ref
    ax = vt.plot_span_loading(aircraft, result).axes[0]
    assert ax.texts[0].get_text().splitlines()[0].endswith(f"{expected:.1f} N")
    loads = result.details["loads"]
    lift_axis = np.array([-np.sin(condition.alpha), 0.0, np.cos(condition.alpha)])
    expected_loading = loads.strip_force @ lift_axis / result.details["lattice"].width
    np.testing.assert_allclose(ax.lines[0].get_ydata(), expected_loading)
    dashboard = vt.plot_aircraft_dashboard(aircraft, result)
    panel = next(a for a in dashboard.axes if a.get_title().startswith("3."))
    assert panel.texts[0].get_text().splitlines()[0].endswith(f"{expected:.1f} N")
    np.testing.assert_allclose(panel.lines[0].get_ydata(), expected_loading)


@pytest.mark.parametrize("plot,lines_per_surface", [(vt.plot_lift_distribution, 1), (vt.plot_cl_distribution, 1),
                                                    (vt.plot_alpha_distribution, 2), (vt.plot_induced_drag_distribution, 1)])
def test_distributions_use_common_reference_span(plot, lines_per_surface):
    aircraft = vt.Aircraft(surfaces=[_wing(), _wing("Tail", 1.5, 0.7, position=np.array([4.5, 0.0, 0.0]))])
    result = _solve(aircraft, alpha_deg=4.0, V_inf=30.0)
    ax = plot(result).axes[0]
    for index, sw in enumerate(result.spanwise):
        for line in ax.lines[index * lines_per_surface:(index + 1) * lines_per_surface]:
            np.testing.assert_allclose(line.get_xdata(), sw.y / (result.b_ref / 2.0))


def test_geometry_plots_draw_solver_edges():
    wing = vt.LiftingSurface(semi_span=5.0, n_panels=4, spacing="uniform", sweep_le=np.radians(25.0),
                             sections=[vt.WingSection(0.0, 4.0), vt.WingSection(1.0, 1.0, twist=np.radians(15.0))])
    ds = discretize_surface(wing, 4, "uniform", 0)
    fig = vt.plot_geometry(vt.Aircraft(surfaces=[wing]), settings=vt.SolverSettings(n_panels=4, spacing="uniform"))
    for line, expected in zip(fig.axes[0].lines[1:3], [ds.nodes_le, ds.nodes_te]):
        np.testing.assert_allclose(np.array(line.get_data_3d()).T, expected)
    polygon = vt.plot_planform_2d(wing).axes[0].patches[0].get_xy()
    boundary = np.vstack([ds.nodes_le[:, [1, 0]], ds.nodes_te[::-1, [1, 0]], ds.nodes_le[:1, [1, 0]]])
    np.testing.assert_allclose(polygon, boundary)


@pytest.mark.parametrize("name", ["polar", "polar.data", "polar.npz"])
def test_polar_table_returns_written_path(tmp_path, name):
    values = np.array([[[-0.1, 0.1]]])
    table = PolarTable([1e6], [0.0], [-1.0, 1.0], values, values**2, values * 0.0)
    written = table.to_npz(tmp_path / name)
    assert written.is_file()
    np.testing.assert_array_equal(PolarTable.from_npz(written).Cl, table.Cl)


def test_ground_effect_cp_axis_matches_dimensional_coordinates():
    coords = airfoil("0012", n_points=41).coords * 2.0
    result = solve_inviscid(coords, 6.0, height=1.0)
    ax = plot_ground_effect_cp({1.0: result})
    assert ax.get_xlabel() == "x [m], body frame, from the leading edge"
    assert np.max(ax.lines[0].get_xdata()) > 1.0
