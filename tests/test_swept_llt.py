"""Mesh refinement and trust of the numerical lifting lines."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.core.trust import evaluate_aerodynamic_trust, lattice_error_inputs, predicted_error
from ventorum.reference import elliptic_wing_cl_alpha, wing_sections_elliptic
from ventorum.solvers.factory import make_solver
from ventorum.viscous.alpha_correction import solve_viscous


def _wing(case):
    """Build flat wings from quarter-chord stations [m] and chords [m]."""
    if case == "weber":
        # Küchemann, Weber and Brebner, ARC R&M 2882, part II. Scale the chord to 1 m.
        return vt.LiftingSurface(semi_span=1.5, sweep_le=np.pi / 4,
                                 sections=[vt.WingSection(y, 1.0) for y in (0, 1)])
    stations = [(0.0, 0.0, 1.2), (6.0, 6.0, 0.6)]
    if case == "cranked":
        stations = [(0.0, 0.0, 1.2), (3.0, 3.0, 0.9), (6.0, 3.0, 0.6)]
    sections = [vt.WingSection(y / 6, c, x_le=x - 0.25 * c) for y, x, c in stations]
    return vt.LiftingSurface(semi_span=6.0, sections=sections)


def _mesh_note(result):
    return [w for w in result.totals.trust.warnings if w.startswith("Lifting-line mesh")]


def _check_limit(result):
    trust = result.totals.trust
    assert result.converged
    assert trust.rating in ("LOW", "UNRELIABLE")
    assert trust.factors["numerical"] > 0
    note, = _mesh_note(result)
    assert "CDi/CL^2" in note and "32 %" in note and "74 to 208 %" in note
    assert "vortex-lattice" in note and "solver='vlm'" in note


def _refine(wing, solver, height):
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.1), h=height)
    results = []
    for n in (18, 36, 72):
        settings = vt.SolverSettings(solver_type=solver, n_panels=n, n_chord=8)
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


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_straight_ellipse(solver):
    """Keep the Lanchester–Prandtl result for a straight quarter chord."""
    wing = vt.LiftingSurface(semi_span=4.0, sections=wing_sections_elliptic(4 / np.pi))
    for n in (20, 40, 80):
        result = vt.analyze(wing, alpha_deg=2.0, solver=solver, n_panels=n)
        assert not _mesh_note(result)
        assert result.totals.trust.factors["numerical"] == 0
        assert abs(result.totals.e - 1.0) < 5e-5
        slope = result.totals.CL / np.radians(2.0)
        assert slope == pytest.approx(elliptic_wing_cl_alpha(result.totals.AR), rel=1.5e-3)


@pytest.mark.parametrize("solver", ["linear", "nonlinear", "viscous_llt"])
@pytest.mark.parametrize("kink", [False, True])
def test_cap_without_large_predicted_error(solver, kink):
    """A slight forward sweep or a pure dihedral break can escape the error model."""
    sections = [vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)]
    if kink:
        sections = [vt.WingSection(0.0, 1.0, z_le=0.0), vt.WingSection(0.9, 1.0, z_le=0.0),
                    vt.WingSection(1.0, 1.0, z_le=2.0)]
    wing = vt.LiftingSurface(semi_span=20.0, sweep_le=0.0 if kink else np.radians(-1.0),
                             sections=sections)
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(2.0))
    settings = vt.SolverSettings(n_panels=24, solver_type="nonlinear" if solver == "nonlinear" else "linear")
    if solver == "viscous_llt":
        result = solve_viscous(wing, condition, settings, vt.LinearAirfoil(), model="llt")
    elif kink:
        with pytest.warns(RuntimeWarning, match="winglet kink"):
            result = vt.analyze(wing, condition, settings)
    else:
        result = vt.analyze(wing, condition, settings)
    assert 1 - result.totals.trust.factors["error_model"] >= 0.65
    _check_limit(result)
    assert ("kink" if kink else "sweep") in _mesh_note(result)[0]
    if kink:
        # Keep the model inputs usable independently of the mesh warning.
        inputs = lattice_error_inputs(result.details["lattice"])
        model = predicted_error("linear", result.totals.AR, **inputs)
        assert model == predicted_error("linear", result.totals.AR, taper=inputs["taper"])
        assert result.details["notes"].count(_mesh_note(result)[0]) == 1


def test_convergence_penalty_applies_once():
    """Keep both warnings if the nonlinear solve also fails on a swept wing."""
    kw = dict(AR=40.0, solver_type="nonlinear", max_sweep_rad=np.radians(1.0))
    solved = evaluate_aerodynamic_trust(**kw)
    failed = evaluate_aerodynamic_trust(**kw, converged=False)
    assert solved.rating == failed.rating == "LOW"
    assert solved.factors["numerical"] == failed.factors["numerical"] == 0.55
    assert any("Solver did not converge" in w for w in failed.warnings)
    assert any("Lifting-line mesh" in w for w in failed.warnings)
    assert not any("Solver did not converge" in w for w in solved.warnings)


@pytest.mark.gpu
@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_swept_gpu_batch(solver, precision):
    """Check the same warning, rating and loads on both devices."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    aircraft = vt.Aircraft(surfaces=[_wing("tapered")])
    settings = vt.SolverSettings(solver_type=solver, n_panels=18)
    old_device, old_precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_precision(precision)
        runs = []
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            with pytest.warns(RuntimeWarning, match="not grid convergent"):
                runs.append(make_solver(solver).solve_sweep(
                    aircraft, vt.FlightCondition(V_inf=30.0), settings, np.radians([2.0, 4.0])))
        for cpu, cuda in zip(*runs):
            assert cuda.details["dispatch"]["device"] == "gpu"
            _check_limit(cuda)
            assert _mesh_note(cuda) == _mesh_note(cpu)
            assert cuda.totals.trust.rating == cpu.totals.trust.rating
            np.testing.assert_allclose([cuda.totals.CL, cuda.totals.CDi], [cpu.totals.CL, cpu.totals.CDi],
                                       rtol=1e-5 if precision == "float32" else 1e-12, atol=1e-14)
    finally:
        gpu.set_device(old_device)
        gpu.set_precision(old_precision)
