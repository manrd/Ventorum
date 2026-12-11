"""Check public input boundaries and preserve valid calculations."""

import inspect

import matplotlib.pyplot as plt
import numpy as np
import pytest

import ventorum as vt
from ventorum.core.datatypes import aircraft_from_json, aircraft_to_json
from ventorum.utils import validation as V
from ventorum.viscous.alpha_correction import solve_viscous


def aircraft():
    return vt.Aircraft(surfaces=[vt.LiftingSurface()])


def settings(**kwargs):
    return vt.SolverSettings(n_panels=4, n_chord=1, **kwargs)


def polar(offset=0.0):
    alpha = np.array([-0.1, 0.0, 0.1])
    return vt.TabulatedAirfoil(alpha=alpha, Cl_data=6 * alpha + offset,
                               Cd_data=np.full(3, 0.01), Cm_data=np.zeros(3))


@pytest.mark.parametrize("field", ["b_ref", "c_ref"])
def test_reference_length_limit(field):
    ac = aircraft()
    setattr(ac, field, 2 * V.LENGTH_LIMIT_M)
    with pytest.raises(ValueError, match=field + ".*m"):
        V.validate_aircraft(ac)


@pytest.mark.parametrize("builder", ["build_lattice", "discretize_surface", "discretize_aircraft_surfaces"])
@pytest.mark.parametrize("field,bad", [("semi_span", 0), ("semi_span", -1),
                                      ("semi_span", np.nan), ("n_panels", True),
                                      ("n_panels", 1.5), ("n_panels", 0)])
def test_geometry_builders(builder, field, bad):
    ac = aircraft()
    st = settings()
    if field == "semi_span":
        ac.surfaces[0].semi_span = bad
    else:
        st.n_panels = bad
    with pytest.raises(ValueError, match=field):
        if builder == "discretize_surface":
            vt.discretize_surface(ac.surfaces[0], n_panels=st.n_panels)
        else:
            getattr(vt, builder)(ac, st)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, np.nan])
def test_geometry_chord_count(bad):
    with pytest.raises(ValueError, match="n_chord"):
        vt.build_lattice(aircraft(), settings(), n_chord=bad)


@pytest.mark.parametrize("fn", [vt.uniform_spacing, vt.cosine_spacing,
                                vt.half_cosine_spacing, vt.root_cosine_spacing])
@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_spacing_counts(fn, bad):
    with pytest.raises(ValueError, match="n_panels"):
        fn(bad)


@pytest.mark.parametrize("kwargs,field", [({"power": np.nan}, "power"),
    ({"power": np.inf}, "power"), ({"power": 0.5}, "power"),
    ({"power": 1e5}, "power"), ({"clustering": "typo"}, "clustering")])
def test_power_options(kwargs, field):
    with pytest.raises(ValueError, match=field):
        vt.power_spacing(4, **kwargs)


@pytest.mark.parametrize("kwargs,field", [({"max_panels": -1}, "max_panels"),
    ({"min_panels": 12, "max_panels": 8}, "max_panels"),
    ({"reference_semi_span": -1}, "reference_semi_span"),
    ({"base_n_panels": True}, "base_n_panels")])
def test_panel_count_bounds(kwargs, field):
    with pytest.raises(ValueError, match=field):
        vt.compute_surface_n_panels(vt.LiftingSurface(), **kwargs)


@pytest.mark.parametrize("field", ["V_inf", "rho", "S_ref", "b_ref", "c_ref"])
@pytest.mark.parametrize("bad", [0, -1, np.nan])
def test_load_inputs(field, bad):
    lat = vt.build_lattice(aircraft(), settings())
    fc = vt.FlightCondition()
    refs = dict(S_ref=10.0, b_ref=10.0, c_ref=1.0)
    if field in refs:
        refs[field] = bad
    else:
        setattr(fc, field, bad)
    with pytest.raises(ValueError, match=field):
        vt.compute_loads(lat, np.ones(lat.n_panels), fc, **refs)


@pytest.mark.parametrize("bad", [0, -1, np.nan])
def test_trefftz_density(bad):
    lat = vt.build_lattice(aircraft(), settings())
    with pytest.raises(ValueError, match="rho"):
        vt.trefftz_induced_drag(lat, np.ones(lat.n_strips), np.array([1., 0., 0.]), bad)


@pytest.mark.parametrize("field,bad", [("gamma_panel", 1.), ("gamma_panel", [np.nan]),
                                      ("strip_gamma", 1.), ("wake_dir", 1.)])
def test_load_array_shapes(field, bad):
    lat = vt.build_lattice(aircraft(), settings())
    with pytest.raises(ValueError, match=field):
        if field == "gamma_panel":
            vt.compute_loads(lat, bad, vt.FlightCondition(), 10., 10., 1.)
        else:
            args = dict(strip_gamma=np.ones(lat.n_strips), wake_dir=np.array([1., 0., 0.]))
            args[field] = bad
            vt.trefftz_induced_drag(lat, rho=1.225, **args)


@pytest.mark.parametrize("field", ["b_ref", "c_ref", "matrix_body", "rotation"])
def test_axes_inputs(field):
    args = dict(matrix_body=np.eye(6, 3), rotation=np.eye(3), b_ref=10., c_ref=1.)
    args[field] = 0. if field.endswith("ref") else np.full((3, 3), np.nan)
    with pytest.raises(ValueError, match=field):
        vt.rate_axes_transform(**args)


@pytest.mark.parametrize("fn,args,field", [(vt.freestream_direction, (np.nan,), "alpha"),
    (vt.freestream_direction, (0., np.inf), "beta"),
    (vt.ground_normal, (0., 0., np.nan), "phi")])
def test_direction_inputs(fn, args, field):
    with pytest.raises(ValueError, match=field):
        fn(*args)


@pytest.mark.parametrize("bad", [np.nan, np.inf, "5"])
def test_ground_height(bad):
    lat = vt.build_lattice(aircraft(), settings())
    with pytest.raises(ValueError, match="h.*m"):
        vt.make_ground_plane(lat, bad, 0.)


@pytest.mark.parametrize("bad", [np.nan, np.inf, "2"])
def test_ground_offset(bad):
    with pytest.raises(ValueError, match="offset.*m"):
        vt.GroundPlane(normal=np.array([0., 0., 1.]), offset=bad)


@pytest.mark.parametrize("field", ["alpha", "Cl_data", "Cd_data", "Cm_data"])
def test_polar_array_rank(field):
    af = polar()
    setattr(af, field, np.zeros((3, 1)))
    with pytest.raises(ValueError, match=field):
        V.validate_airfoil(af, "section")


@pytest.mark.parametrize("field,unit", [("alpha", "rad"), ("beta", "rad"),
                                      ("phi", "rad"), ("p", "rad/s")])
def test_physical_error_units(field, unit):
    fc = vt.FlightCondition()
    setattr(fc, field, np.nan)
    with pytest.raises(ValueError, match=field + ".*" + unit):
        V.check_flight_condition_values(fc)


@pytest.mark.parametrize("factory", [vt.sharp_edged, vt.one_minus_cosine])
@pytest.mark.parametrize("field,bad", [("V_inf", 0), ("V_inf", -1),
    ("V_inf", np.nan), ("V_inf", "bad"), ("V_inf", "5"),
    ("alpha", np.nan), ("points", np.nan)])
def test_gust_evaluation(factory, field, bad):
    fc = vt.FlightCondition()
    pts = np.zeros((2, 3))
    if field == "points":
        pts[0, 0] = bad
    else:
        setattr(fc, field, bad)
    extra = {"length": 10.} if factory is vt.one_minus_cosine else {}
    with pytest.raises(ValueError, match=field):
        factory(1., condition=fc, **extra)(pts, 0.1)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1., 2., True])
def test_blend_weight(bad):
    with pytest.raises(ValueError, match="weight"):
        vt.blend_tabulated(polar(), polar(1.), bad)


@pytest.mark.parametrize("reader", ["csv", "xfoil"])
@pytest.mark.parametrize("rows", [[],
    ["0 0 -.01 0 0", "5 .5 -.01 0 0"],
    ["0 0 .01 0 0", "5 nan .01 0 0"],
    ["0 0 .01 0 0", "5 BAD .01 0 0", "10 1 .01 0 0"]])
def test_polar_readers(tmp_path, reader, rows):
    path = tmp_path / "polar.txt"
    if reader == "csv":
        text = "alpha,Cl,Cd,Cm\n" + "\n".join(
            ",".join([r.split()[i] for i in (0, 1, 2, 4)]) for r in rows)
        fn = vt.load_csv_polar
    else:
        text = "-----\n" + "\n".join(rows)
        fn = vt.load_xfoil_polar
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="alpha|Cl|Cd|line|data"):
        fn(path)


@pytest.mark.parametrize("reader", [vt.load_csv_polar, vt.load_xfoil_polar])
def test_single_point_polar_reader(tmp_path, reader):
    path = tmp_path / "polar.txt"
    path.write_text("alpha,Cl,Cd,Cm\n0,.2,.01,0\n" if reader is vt.load_csv_polar
                    else "-----\n0 .2 .01 0 0\n", encoding="utf-8")
    af = reader(path)
    with pytest.raises(vt.InputError, match="at least 2"):
        V.validate_airfoil(af, "polar data")
    np.testing.assert_array_equal(af.alpha, [0.])
    np.testing.assert_array_equal(af.Cl_data, [.2])


@pytest.mark.parametrize("n_panels", [1, 2, 3])
def test_geometry_only_accepts_small_mesh_and_partial_section_heights(n_panels):
    from ventorum.geometry.lattice import _build_lattice

    ac = aircraft()
    ac.surfaces[0].n_panels = n_panels
    ac.surfaces[0].sections[-1].z_le = .5
    st = vt.SolverSettings(n_panels=n_panels, n_chord=1)
    expected = _build_lattice(ac, st)
    actual = vt.build_lattice(ac, st)
    for field in ("a", "b", "cp", "normal_bc", "panel_length", "area"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
    assert vt.compute_surface_n_panels(ac.surfaces[0], min_panels=1) == n_panels
    assert vt.determine_optimal_spacing(ac.surfaces[0]) in ("cosine", "half-cosine")


@pytest.mark.parametrize("kind", ["number", "spacing", "airfoil", "geometry", "polar_rank",
                                  "json_list", "json_empty", "json_null", "json_string", "json_write",
                                  "static_step", "rate_step", "height_step", "control_step", "error_bars"])
def test_named_malformed_inputs(kind):
    ac, fc, st = aircraft(), vt.FlightCondition(), settings()
    if kind == "number":
        fc.V_inf = "5"
        call, field = lambda: V.check_flight_condition_values(fc), "V_inf"
    elif kind == "spacing":
        ac.surfaces[0].spacing = False
        call, field = lambda: V.validate_aircraft(ac), "spacing"
    elif kind == "airfoil":
        ac.surfaces[0].sections[0].airfoil = None
        call, field = lambda: V.validate_aircraft(ac), "airfoil"
    elif kind == "geometry":
        call, field = lambda: vt.analyze("wing", fc, st), "geometry|Aircraft"
    elif kind == "polar_rank":
        af = polar()
        af.Cl_data = np.zeros((3, 1))
        call, field = lambda: V.validate_airfoil(af, "section"), "Cl_data"
    elif kind.startswith("json_"):
        texts = dict(json_list="[]", json_empty="{}", json_null="null", json_string='"bad"')
        call = (lambda: aircraft_to_json("wing")) if kind == "json_write" else lambda: aircraft_from_json(texts[kind])
        field = "Aircraft|aircraft|surfaces"
    elif kind == "error_bars":
        call, field = lambda: vt.combine_error_bars({}, {}), "numerical"
    else:
        ac.surfaces[0].controls = [vt.ControlSurface(name="flap")]
        fc.h = 2.
        fn, kw, field = {
            "static_step": (vt.static_derivatives, "alpha_step_deg", "alpha_step_deg"),
            "rate_step": (vt.rate_derivatives, "step", "step"),
            "height_step": (vt.height_derivatives, "h_step", "h_step"),
            "control_step": (vt.control_derivatives, "step_deg", "step_deg"),
        }[kind]
        def call():
            return fn(ac, fc, st, **{kw: "bad"})
    with pytest.raises(ValueError, match=field):
        call()


PLOTS = ["aircraft_dashboard", "airfoil_polar", "all_distributions", "alpha_distribution",
    "asymmetric_distributions", "cl_distribution", "clearance_envelope", "component_breakdown",
    "convergence", "drag_polar", "efficiency_curves", "fourier_spectrum", "geometry",
    "ground_effect_matrix", "height_sweep", "induced_drag_distribution", "lift_distribution",
    "mesh_convergence", "panel_results", "pitch_stability", "planform_2d", "roll_effect",
    "span_loading", "surface_results", "sweep_summary"]


@pytest.mark.parametrize("name", PLOTS)
def test_named_plot_inputs(name):
    fn = getattr(vt, "plot_" + name)
    sig = inspect.signature(fn)
    kwargs = {n: None for n, p in sig.parameters.items() if p.default is inspect.Parameter.empty}
    first = next(iter(sig.parameters))
    kwargs[first] = []
    try:
        with pytest.raises(ValueError, match=first):
            fn(**kwargs)
    finally:
        plt.close("all")


@pytest.mark.parametrize("fn", [vt.plot_drag_polar, vt.plot_efficiency_curves, vt.plot_sweep_summary])
def test_valid_result_arrays_match_lists(fn):
    result = vt.analyze(aircraft(), vt.FlightCondition(alpha=0.05), settings())
    results = [result, result]
    extra = {"alpha_range": np.full(2, result.condition.alpha)} if fn is vt.plot_sweep_summary else {}
    try:
        expected = fn(results, **extra)
        actual = fn(np.array(results, dtype=object), **extra)
        assert len(actual.axes) == len(expected.axes)
        for ax, ref in zip(actual.axes, expected.axes):
            assert len(ax.lines) == len(ref.lines)
            for line, ref_line in zip(ax.lines, ref.lines):
                np.testing.assert_array_equal(line.get_xdata(), ref_line.get_xdata())
                np.testing.assert_array_equal(line.get_ydata(), ref_line.get_ydata())
    finally:
        plt.close("all")


@pytest.mark.parametrize("field", ["use_symmetry", "proportional_panels", "panel_estimate_mesh_error",
    "panel_scale_root_thickness", "panel_cache", "report_condition"])
@pytest.mark.parametrize("bad", ["False", 0, None])
def test_settings_booleans(field, bad):
    st = settings()
    setattr(st, field, bad)
    with pytest.raises(ValueError, match=field):
        V.validate_solver_settings(st)


@pytest.mark.parametrize("fn", [vt.analyze, vt.analyze_sweep])
def test_symmetry_keyword(fn):
    kwargs = {"alpha_deg_range": np.array([5.])} if fn is vt.analyze_sweep else {"condition": vt.FlightCondition()}
    with pytest.raises(ValueError, match="use_symmetry"):
        fn(aircraft(), settings=settings(), use_symmetry="False", **kwargs)


@pytest.mark.parametrize("model", ["vlm", "llt"])
@pytest.mark.parametrize("field,bad", [("n_panels", True), ("max_iterations", 0),
                                      ("tolerance", -1.), ("use_symmetry", "False")])
def test_viscous_settings(model, field, bad):
    st = settings()
    setattr(st, field, bad)
    with pytest.raises(ValueError, match=field):
        solve_viscous(aircraft(), vt.FlightCondition(), st, polar(), model=model, max_iter=0)


def test_valid_formulas_unchanged(tmp_path):
    V.check_flight_condition_values(vt.FlightCondition(V_inf=np.array(50.)))
    n = 4
    for fn, transform in [(vt.uniform_spacing, lambda t: t),
        (vt.cosine_spacing, lambda t: (1. - np.cos(np.pi * t)) / 2.),
        (vt.half_cosine_spacing, lambda t: np.sin(np.pi * t / 2.)),
        (vt.root_cosine_spacing, lambda t: 1. - np.cos(np.pi * t / 2.)),
        (vt.power_spacing, lambda t: 1. - (1. - t) ** 1.4)]:
        edges, mids = fn(n)
        np.testing.assert_array_equal(edges, transform(np.linspace(0., 1., n + 1)))
        # Uniform spacing uses the mean of edges.
        expected = (edges[:-1] + edges[1:]) / 2. if fn is vt.uniform_spacing else transform((np.arange(n) + .5) / n)
        np.testing.assert_array_equal(mids, expected)
    a, b, w = polar(), polar(1.), .25
    blend = vt.blend_tabulated(a, b, w)
    np.testing.assert_array_equal(blend.Cl_data, (1. - w) * a.Cl(blend.alpha) + w * b.Cl(blend.alpha))
    matrix = np.arange(18.).reshape(6, 3)
    np.testing.assert_array_equal(vt.rate_axes_transform(matrix, np.eye(3), 8., 2.), matrix)
    ac = aircraft()
    assert aircraft_to_json(aircraft_from_json(aircraft_to_json(ac))) == aircraft_to_json(ac)
    for name in ("csv", "xfoil"):
        path = tmp_path / name
        path.write_text("alpha,Cl,Cd,Cm\n0,0,.01,0\n5,.5,.02,0\n" if name == "csv"
                        else "-----\n0 0 .01 0 0\n5 .5 .02 0 0\n", encoding="utf-8")
        af = (vt.load_csv_polar if name == "csv" else vt.load_xfoil_polar)(path)
        np.testing.assert_array_equal(af.alpha, np.radians([0., 5.]))
        np.testing.assert_array_equal(af.Cl_data, [0., .5])
