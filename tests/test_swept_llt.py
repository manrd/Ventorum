"""Mesh refinement and trust of the numerical lifting lines."""

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.core import trust as trust_module
from ventorum.core.trust import (
    LLT_MESH_SWEEP_DEG,
    evaluate_aerodynamic_trust,
    lattice_max_quarter_chord_sweep_deg,
)
from ventorum.geometry.lattice import build_lattice
from ventorum.reference import elliptic_wing_cl_alpha, wing_sections_elliptic
from ventorum.solvers.factory import make_solver
from ventorum.solvers.lattice_base import quarter_chord_sweep_deg
from ventorum.solvers.linear import LLTSettings
from ventorum.viscous.alpha_correction import solve_viscous

PATHS = ("linear", "nonlinear", "viscous_llt")


def _wing(case):
    """Build flat wings from quarter-chord stations [m] and chords [m]."""
    if case == "weber":
        # Küchemann, Weber and Brebner, ARC R&M 2882, part II. Scale the chord to 1 m.
        return vt.LiftingSurface(semi_span=1.5, sweep_le=np.pi / 4,
                                 sections=[vt.WingSection(y, 1.0) for y in (0, 1)])
    stations = [(0.0, 0.0, 1.2), (6.0, 6.0, 0.6)]
    if case == "cranked":
        stations = [(0.0, 0.0, 1.2), (3.0, 3.0, 0.9), (6.0, 3.0, 0.6)]
    if case == "crank_small":
        # A straight inner wing and one outer segment with 5 deg of sweep:
        # the area-weighted mean sweep is below the limit.
        tip_x = 2.0 * np.tan(np.radians(5.0))
        stations = [(0.0, 0.0, 1.0), (18.0, 0.0, 1.0), (20.0, tip_x, 1.0)]
    semi_span = stations[-1][0]
    sections = [vt.WingSection(y / semi_span, c, x_le=x - 0.25 * c) for y, x, c in stations]
    return vt.LiftingSurface(semi_span=semi_span, sections=sections)


def _rect(sweep_deg, semi_span=20.0, **kw):
    """Return a rectangular wing of chord 1 m with a quarter-chord sweep [deg]."""
    return vt.LiftingSurface(semi_span=semi_span, sweep_le=np.radians(sweep_deg),
                             sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)], **kw)


def _mesh_note(result):
    return [w for w in result.totals.trust.warnings if w.startswith("Lifting-line mesh")]


def _check_limit(result):
    trust = result.totals.trust
    assert result.converged
    assert trust.rating in ("LOW", "UNRELIABLE")
    assert trust.factors["numerical"] > 0
    note, = _mesh_note(result)
    assert "not mesh convergent with sweep" in note
    assert "vortex-lattice" in note and "solver='vlm'" in note
    assert "%" not in note


def _check_free(result):
    assert not _mesh_note(result)
    assert result.totals.trust.factors["numerical"] == 0


def _solve(geometry, path, n_panels=24, alpha_deg=2.0, section_point="auto"):
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(alpha_deg))
    settings = LLTSettings(n_panels=n_panels, solver_type="nonlinear" if path == "nonlinear" else "linear",
                           section_point=section_point)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if path == "viscous_llt":
            return solve_viscous(geometry, condition, settings, vt.LinearAirfoil(), model="llt")
        return vt.analyze(geometry, condition, settings)


def test_section_point_settings():
    """Keep the default and reject an unknown rule, also after an edit."""
    settings = LLTSettings(solver_type="linear")
    assert settings.section_point == "weissinger"
    with pytest.raises(ValueError, match="section_point"):
        LLTSettings(section_point="mid_chord")
    settings.section_point = "mid_chord"
    with pytest.raises(ValueError, match="section_point"):
        vt.analyze(_rect(0.0), settings=settings)
    assert vt.LLTSettings is LLTSettings


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_plain_settings_use_weissinger_points(solver):
    """Plain SolverSettings and the analyze shorthand use Weissinger points on a straight wing."""
    wing = _rect(0.0, 6.0)
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(3.0))
    plain = vt.analyze(wing, condition, vt.SolverSettings(solver_type=solver, n_panels=16))
    shorthand = vt.analyze(wing, alpha_deg=3.0, V_inf=30.0, solver=solver, n_panels=16)
    rules = {point: vt.analyze(wing, condition, LLTSettings(solver_type=solver, n_panels=16, section_point=point))
             for point in ("weissinger", "quarter_chord")}
    assert np.all(trust_module._llt_weissinger_mask(plain.details["lattice"]))
    for result in (plain, shorthand):
        np.testing.assert_array_equal(result.spanwise[0].gamma, rules["weissinger"].spanwise[0].gamma)
        assert result.totals.CL == rules["weissinger"].totals.CL
        assert result.totals.trust.factors == rules["weissinger"].totals.trust.factors
    assert abs(plain.totals.CL - rules["quarter_chord"].totals.CL) > 1e-3 * abs(plain.totals.CL)


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_lattice_without_section_rule(solver):
    """A lattice built without a recorded rule uses the default Weissinger points."""
    aircraft = _no_sweep_cases()["swept_tail"]
    aircraft.compute_reference_values()
    settings = vt.SolverSettings(solver_type=solver, n_panels=12)
    lattice = build_lattice(aircraft, settings, collocation="llt")
    assert "llt_section_point" not in lattice.geom_cache
    # The tail is swept and the wing is straight: "auto" would differ.
    assert np.all(trust_module._llt_weissinger_mask(lattice))
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(3.0))
    refs = aircraft.S_ref, aircraft.b_ref, aircraft.c_ref
    method = make_solver(solver)
    bare = method.solve_lattice(lattice, cond, settings, *refs)
    rules = {point: method.solve(aircraft, cond, LLTSettings(solver_type=solver, n_panels=12, section_point=point))
             for point in ("weissinger", "auto")}
    np.testing.assert_allclose(bare.details["gamma"], rules["weissinger"].details["gamma"], rtol=1e-12, atol=1e-14)
    assert np.max(np.abs(bare.details["gamma"] - rules["auto"].details["gamma"])) > 1e-6


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("angle", [0.0, 0.99, 1.0, 1.01, 35.0, 50.0])
def test_section_point_choice(path, angle):
    """Alternate rules on one geometry. Check the main-surface model and the switch."""
    wing = _rect(angle, 6.0)
    auto = _solve(wing, path)
    aft = _solve(wing, path, section_point="weissinger")
    bound = _solve(wing, path, section_point="quarter_chord")
    repeated = _solve(wing, path)
    assert np.all(trust_module._llt_weissinger_mask(aft.details["lattice"]))
    assert not np.any(trust_module._llt_weissinger_mask(bound.details["lattice"]))
    expected = aft if angle > 1.0 else bound
    for result in (auto, repeated):
        np.testing.assert_array_equal(result.spanwise[0].gamma, expected.spanwise[0].gamma)
        assert result.totals.trust.factors == expected.totals.trust.factors
    assert abs(aft.totals.CL - bound.totals.CL) > 1e-4
    if angle > 1.0:
        _check_limit(bound)
    error = trust_module.lifting_line_error(aft.totals.AR, 0.0, 1.0)
    assert aft.totals.trust.factors["error_model"] == pytest.approx(1 - trust_module.error_score(1.3 * error))
    assert not any("grows with the sweep" in w or "sweep angle" in w for w in aft.totals.trust.warnings)
    assert sum("Weissinger" in w for w in aft.totals.trust.warnings) == 1


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_section_point_on_prebuilt_lattice(solver, device, monkeypatch):
    """Reuse one lattice across single cases and batches without reusing the wrong points."""
    if device == "gpu" and not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    monkeypatch.setattr(gpu, "_device", device)
    monkeypatch.setattr(gpu, "_precision", "float64")
    aircraft = _no_sweep_cases()["swept_tail"]
    aircraft.compute_reference_values()
    refs = aircraft.S_ref, aircraft.b_ref, aircraft.c_ref
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(3.0))
    method = make_solver(solver)
    st = LLTSettings(solver_type=solver, n_panels=12)
    lattice = method.build(aircraft, st, cond)
    for point in ("auto", "weissinger", "quarter_chord", "auto"):
        st.section_point = point
        direct = method.solve(aircraft, cond, st)
        actual = method.solve_lattice(lattice, cond, st, *refs)
        batch, = method.solve_batch(lattice, [cond], st, *refs)
        results = [actual, batch]
        if device == "gpu":
            from ventorum.gpu import pipeline

            # A caller can pass a prebuilt lattice directly to the pipeline.
            results.extend(pipeline.solve_batch(method, lattice, [cond], st, *refs,
                                                aircraft.moment_reference(), 0, False, 0.0))
        mask = trust_module._llt_weissinger_mask(direct.details["lattice"])
        expected = lattice.strip_surface == 1 if point == "auto" else np.full(mask.shape, point == "weissinger")
        np.testing.assert_array_equal(mask, expected)
        for result in results:
            assert result.details["dispatch"]["device"] == device
            np.testing.assert_allclose(result.details["gamma"], direct.details["gamma"], rtol=1e-12, atol=1e-14)
            assert result.totals.trust.warnings == direct.totals.trust.warnings


def _refine(wing, solver, height):
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.1), h=height)
    results = []
    for n in (18, 36, 72):
        settings = LLTSettings(solver_type=solver, n_panels=n, n_chord=8, section_point="quarter_chord")
        result = vt.analyze(wing, condition, settings)
        if solver == "vlm":
            assert not _mesh_note(result)
        else:
            _check_limit(result)
        t = result.totals
        results.append((t.CL, t.CDi / t.CL**2))
    return np.array(results)


@pytest.mark.parametrize(("case", "height"), [
    ("weber", None), ("tapered", None), ("cranked", None), ("tapered", 0.2 * 12),
])
@pytest.mark.filterwarnings("ignore:Lifting line with .*:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:Lifting line in ground effect .*:RuntimeWarning")
def test_swept_refinement(case, height):
    """Compare lift and drag at equal lift as the strip count increases."""
    wing = _wing(case)
    vlm = _refine(wing, "vlm", height)
    np.testing.assert_allclose(vlm[-1], vlm[-2], rtol=0.02)
    for solver in ("linear", "nonlinear"):
        line = _refine(wing, solver, height)
        # A small equation residual does not imply mesh convergence.
        assert np.all(line > 0)
        assert np.all(np.abs(line[-1] - line[-2]) > np.abs(vlm[-1] - vlm[-2]))
        assert line[-1, 1] > vlm[-1, 1]
        # Lift falls and the induced drag factor increases with each refinement.
        assert np.all(np.diff(line[:, 0]) < 0) and np.all(np.diff(line[:, 1]) > 0)


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_straight_ellipse(solver):
    """Keep the Lanchester–Prandtl result for a straight quarter chord."""
    wing = vt.LiftingSurface(semi_span=4.0, sections=wing_sections_elliptic(4 / np.pi))
    for n in (20, 40, 80):
        settings = LLTSettings(solver_type=solver, n_panels=n, section_point="quarter_chord")
        result = vt.analyze(wing, alpha_deg=2.0, settings=settings)
        assert not _mesh_note(result)
        assert result.totals.trust.factors["numerical"] == 0
        assert abs(result.totals.e - 1.0) < 5e-5
        slope = result.totals.CL / np.radians(2.0)
        assert slope == pytest.approx(elliptic_wing_cl_alpha(result.totals.AR), rel=1.5e-3)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_sweep_threshold(path, sign):
    """Apply the limit just above the threshold, aft or forward, and not just below it."""
    # The threshold is a documented value: keep it fixed in the test.
    assert LLT_MESH_SWEEP_DEG == 1.0
    below = _solve(_rect(sign * 0.9), path, section_point="quarter_chord")
    _check_free(below)
    above = _solve(_rect(sign * 1.1), path, section_point="quarter_chord")
    # The error model alone keeps this wing at MODERATE or better.
    assert 1 - above.totals.trust.factors["error_model"] >= 0.65
    assert 1 - below.totals.trust.factors["error_model"] >= 0.65
    _check_limit(above)


@pytest.mark.parametrize("path", PATHS)
def test_crank_with_small_mean_sweep(path):
    """Use the largest segment sweep of the main surface, not the mean."""
    wing = _wing("crank_small")
    lattice = build_lattice(vt.Aircraft(surfaces=[wing]), vt.SolverSettings(n_panels=24), collocation="llt")
    assert quarter_chord_sweep_deg(lattice, 0) < LLT_MESH_SWEEP_DEG
    assert lattice_max_quarter_chord_sweep_deg(lattice, 0) > LLT_MESH_SWEEP_DEG
    _check_limit(_solve(wing, path, section_point="quarter_chord"))


def _no_sweep_cases():
    """Return geometries with dihedral or tail folds and a straight main quarter chord."""
    tail = dict(semi_span=1.5, position=np.array([6.0, 0.0, 0.0]),
                sections=[vt.WingSection(0.0, 0.6), vt.WingSection(1.0, 0.6)])
    return {
        "dihedral": _rect(0.0, 4.0, dihedral=np.radians(5.0)),
        "gull": vt.LiftingSurface(semi_span=4.0, sections=[
            vt.WingSection(0.0, 1.0, z_le=0.0), vt.WingSection(0.5, 1.0, z_le=0.0),
            vt.WingSection(1.0, 1.0, z_le=0.3)]),
        "v_tail": vt.Aircraft(surfaces=[_rect(0.0, 4.0), vt.LiftingSurface(
            name="tail", dihedral=np.radians(35.0), **tail)]),
        "swept_tail": vt.Aircraft(surfaces=[_rect(0.0, 4.0), vt.LiftingSurface(
            name="tail", sweep_le=np.radians(30.0), **tail)]),
    }


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("case", ["dihedral", "gull", "v_tail", "swept_tail"])
def test_no_limit_without_main_sweep(path, case):
    """Do not limit the rating for dihedral, a gull break or tail folds."""
    result = _solve(_no_sweep_cases()[case], path)
    _check_free(result)
    if case == "dihedral" and path != "viscous_llt":
        # Root dihedral keeps its note without a penalty, as for the vortex lattice.
        assert any(w.startswith("Root dihedral") for w in result.totals.trust.warnings)


def test_threshold_drift_is_small():
    """Keep the drift at the threshold small compared with the straight-wing model difference."""
    def factor(sweep_deg, solver, n):
        wing = _rect(sweep_deg, 4.0)
        settings = vt.SolverSettings(solver_type=solver, n_panels=n, n_chord=8)
        t = vt.analyze(wing, vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0)), settings).totals
        return t.CDi / t.CL**2

    drift = abs(factor(1.0, "linear", 144) / factor(1.0, "linear", 18) - 1)
    model = abs(factor(0.0, "linear", 144) / factor(0.0, "vlm", 144) - 1)
    assert drift < 0.25 * model


def test_direct_call_uses_main_quarter_chord():
    """Take the sweep of a direct call from the quarter chord of the main surface."""
    root, tip, semi_span = 1.2, 0.4, 4.0
    # A leading-edge sweep that keeps the quarter chord straight.
    straight_qc = vt.LiftingSurface(semi_span=semi_span, sweep_le=np.arctan(0.25 * (root - tip) / semi_span),
                                    sections=[vt.WingSection(0.0, root), vt.WingSection(1.0, tip)])
    cases = {k: v.surfaces for k, v in _no_sweep_cases().items() if isinstance(v, vt.Aircraft)}
    cases["straight_qc"] = [straight_qc]
    for name, surfaces in cases.items():
        trust = evaluate_aerodynamic_trust(AR=8.0, surfaces=surfaces, solver_type="linear")
        assert trust.factors["numerical"] == 0, name
    for surfaces in ([_wing("crank_small")], [_rect(0.0, 1.0), _wing("crank_small")]):
        trust = evaluate_aerodynamic_trust(AR=8.0, surfaces=surfaces, solver_type="linear")
        assert trust.factors["numerical"] == 0.55
        assert trust.rating in ("LOW", "UNRELIABLE")
    # The vortex lattice and the Fourier solver keep their rules.
    for solver in ("vlm", "fourier"):
        trust = evaluate_aerodynamic_trust(AR=8.0, surfaces=[_wing("crank_small")], solver_type=solver)
        assert trust.factors["numerical"] == 0


def test_convergence_penalty_applies_once():
    """Keep both warnings if the nonlinear solve also fails on a swept wing."""
    kw = dict(AR=40.0, solver_type="nonlinear", max_sweep_rad=np.radians(2.0))
    solved = evaluate_aerodynamic_trust(**kw)
    failed = evaluate_aerodynamic_trust(**kw, converged=False)
    assert solved.rating == failed.rating == "LOW"
    assert solved.factors["numerical"] == failed.factors["numerical"] == 0.55
    assert any("Solver did not converge" in w for w in failed.warnings)
    assert any("Lifting-line mesh" in w for w in failed.warnings)
    assert not any("Solver did not converge" in w for w in solved.warnings)
    below = evaluate_aerodynamic_trust(**{**kw, "max_sweep_rad": np.radians(0.9)})
    assert below.factors["numerical"] == 0


@pytest.mark.gpu
@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("case", ["tapered", "crank_small", "dihedral"])
def test_swept_gpu_batch(solver, precision, case):
    """Check the same warning, rating and loads on both devices."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    wing = _no_sweep_cases()["dihedral"] if case == "dihedral" else _wing(case)
    aircraft = vt.Aircraft(surfaces=[wing])
    settings = LLTSettings(solver_type=solver, n_panels=18, section_point="quarter_chord")
    old_device, old_precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_precision(precision)
        runs = []
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                runs.append(make_solver(solver).solve_sweep(
                    aircraft, vt.FlightCondition(V_inf=30.0), settings, np.radians([2.0, 4.0])))
        for cpu, cuda in zip(*runs):
            assert cuda.details["dispatch"]["device"] == "gpu"
            if case == "dihedral":
                _check_free(cuda)
            else:
                _check_limit(cuda)
            assert _mesh_note(cuda) == _mesh_note(cpu)
            assert cuda.totals.trust.rating == cpu.totals.trust.rating
            np.testing.assert_allclose([cuda.totals.CL, cuda.totals.CDi], [cpu.totals.CL, cpu.totals.CDi],
                                       rtol=1e-5 if precision == "float32" else 1e-12, atol=1e-14)
    finally:
        gpu.set_device(old_device)
        gpu.set_precision(old_precision)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_corrected_sweep_limit(path, sign):
    """Use the verified range and the straight-wing error model on a corrected line."""
    for wing in (_rect(sign * 1.1), _wing("crank_small"), _rect(sign * 45.0, 4.0)):
        result = _solve(wing, path)
        _check_free(result)
        assert any("Weissinger" in w for w in result.totals.trust.warnings)
    assert result.totals.trust.factors["error_model"] > 0.5
    extreme = _solve(_rect(sign * 50.0, 4.0), path)
    assert extreme.totals.trust.factors["numerical"] == 0.55
    assert any("Weissinger" in w and "LOW" in w for w in _mesh_note(extreme))
    for angle in (0.0, 0.9, 1.0):
        straight = _solve(_rect(sign * angle), path)
        _check_free(straight)
        assert not any("Weissinger" in w for w in straight.totals.trust.warnings)


@pytest.mark.parametrize(("case", "height"), [
    ("weber", None), ("tapered", None), ("cranked", None), ("tapered", 0.2 * 12),
    ("forward", None),
])
@pytest.mark.filterwarnings("ignore:Lifting line with .*:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:Lifting line in ground effect .*:RuntimeWarning")
def test_corrected_refinement(case, height):
    """Bound the change of lift and Trefftz drag factor on refined swept lines."""
    wing = _rect(-45.0, 4.0) if case == "forward" else _wing(case)
    vlm = _refine(wing, "vlm", height)
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.1), h=height)
    for path in PATHS:
        values = []
        for n in (18, 36, 72, 144):
            settings = vt.SolverSettings(n_panels=n, solver_type="nonlinear" if path == "nonlinear" else "linear")
            if path == "viscous_llt":
                result = solve_viscous(wing, condition, settings, vt.LinearAirfoil(), model="llt")
            else:
                result = vt.analyze(wing, condition, settings)
            assert result.converged
            _check_free(result)
            t = result.totals
            values.append([t.CL, t.CDi / t.CL**2])
        assert np.all(np.array(values) > 0)
        np.testing.assert_allclose(values[-1], values[-2], rtol=0.001)
        np.testing.assert_allclose(values[-1], vlm[-1], rtol=0.025)


@pytest.mark.parametrize("symmetric", [True, False])
def test_weissinger_rows_and_loads(symmetric):
    """Separate the infinite streamwise section vortex from the physical force velocity."""
    from ventorum.aero.system import build_sources, freestream_direction, make_unknown_map, panel_targets
    from ventorum.aero.vortex import velocity_tensor_unknowns
    from ventorum.solvers.core import (
        assemble_llt_linear,
        llt_velocity_tensors,
        solve_llt_linear,
        solve_llt_nonlinear,
    )

    wing = _wing("cranked")
    lat = build_lattice(vt.Aircraft(surfaces=[wing]), vt.SolverSettings(n_panels=14), collocation="llt")
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(3.0))
    umap = make_unknown_map(lat, symmetric)
    up = umap.unknown_panels
    d = freestream_direction(cond.alpha, cond.beta)
    src = build_sources(lat, d, umap, None)
    targets = panel_targets(lat, up)
    force = velocity_tensor_unknowns(lat.cp[up], src, umap.n, targets)
    p34 = lat.cp[up] + 0.5 * lat.chord[up, None] * lat.chord_dir[up]
    raw = velocity_tensor_unknowns(p34, src, umap.n, targets)
    idx = np.arange(umap.n)
    expected = raw.copy()
    expected[idx, idx] += lat.normal[up] / (np.pi * lat.chord[up, None])
    tensor, = llt_velocity_tensors(lat, umap, d[None, :], [None])
    np.testing.assert_allclose(tensor, expected, rtol=1e-12, atol=1e-14)
    matrix, rhs, _ = assemble_llt_linear(lat, cond, use_symmetry=symmetric)
    for solve in (solve_llt_linear, solve_llt_nonlinear):
        gamma, *angles, info = solve(lat, cond, use_symmetry=symmetric)
        assert info.converged
        if angles:
            reused, alpha_reused, reused_info = solve_llt_nonlinear(lat, cond, use_symmetry=symmetric, Vt=tensor)
            np.testing.assert_array_equal(reused, gamma)
            np.testing.assert_array_equal(alpha_reused, angles[0])
            np.testing.assert_array_equal(reused_info.v_control, info.v_control)
            w = cond.V_inf * d + np.einsum("ijk,j->ik", expected, gamma[up])
            # The chord axis of the section relation is normal to the bound vortex.
            axis = np.cross(lat.dl[up], lat.normal[up])
            axis /= (axis * lat.chord_dir[up]).sum(1)[:, None]
            alpha = np.arctan2((w * lat.normal[up]).sum(1), (w * axis).sum(1))
            np.testing.assert_allclose(angles[0][up], alpha, rtol=1e-12, atol=1e-14)
        else:
            np.testing.assert_allclose(matrix @ gamma[up], rhs, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(info.v_control[up], np.einsum("ijk,j->ik", force, gamma[up]),
                                   rtol=1e-12, atol=1e-14)
    lat.kernel_cache = {}
    for _ in range(2):
        cached, _, _ = assemble_llt_linear(lat, cond, use_symmetry=symmetric)
        np.testing.assert_allclose(cached, matrix, rtol=1e-12, atol=1e-14)
        g, info = solve_llt_linear(lat, cond, use_symmetry=symmetric)
        np.testing.assert_allclose(info.v_control[up], np.einsum("ijk,j->ik", force, g[up]),
                                   rtol=1e-12, atol=1e-14)


@pytest.mark.gpu
@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.filterwarnings("ignore:Lifting line with .*:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:Lifting line in ground effect .*:RuntimeWarning")
def test_corrected_gpu_batch(solver, precision, backend):
    """Compare physical forces, moments, drag, and section reads with ground images and pitch rate."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    if backend == "warp" and not gpu.warp_available():
        pytest.skip("NVIDIA Warp is unavailable.")
    aircraft = vt.Aircraft(surfaces=[_wing("cranked")])
    settings = vt.SolverSettings(solver_type=solver, n_panels=18)
    cond = vt.FlightCondition(V_inf=30.0, h=2.4, q=0.1)
    old_device, old_precision = gpu.get_device(), gpu._precision
    old_backend = gpu.get_kernel_backend()

    def array(result, field):
        loads = result.details["loads"]
        return loads.extras[field] if field == "trefftz_normalwash" else getattr(loads, field)

    try:
        gpu.set_kernel_backend(backend)
        gpu.set_precision(precision)
        runs = []
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            runs.append(make_solver(solver).solve_sweep(aircraft, cond, settings, np.radians([2.0, 4.0])))
        for cpu, cuda in zip(*runs):
            assert cuda.details["dispatch"]["device"] == "gpu"
            assert cpu.converged and cuda.converged
            _check_free(cuda)
            assert cpu.totals.trust.warnings == cuda.totals.trust.warnings
            straight_error = trust_module.lifting_line_error(cpu.totals.AR, 0.0, 0.5)
            assert cuda.totals.trust.factors["error_model"] == pytest.approx(
                1.0 - trust_module.error_score(1.3 * straight_error))
            for field in ("CL", "CDi", "Cm"):
                assert getattr(cuda.totals, field) == pytest.approx(
                    getattr(cpu.totals, field), rel=1e-5 if precision == "float32" else 1e-12, abs=1e-14)
            for field in ("strip_force", "alpha_eff", "strip_gamma", "trefftz_normalwash"):
                ref = array(cpu, field)
                scale = np.max(np.abs(ref))
                tol = 1e-5 if precision == "float32" else 1e-12
                np.testing.assert_allclose(array(cuda, field), ref,
                                           rtol=0.0, atol=max(1e-14, tol * scale))
    finally:
        gpu.set_device(old_device)
        gpu.set_precision(old_precision)
        gpu.set_kernel_backend(old_backend)
