"""The nonlinear lifting line takes the section lift at the local speed and angle in the section plane."""

import math

import numpy as np
import pytest

import ventorum as vt
from validation import nonlinear_line_speed as measurement
from ventorum import gpu
from ventorum.aero import section_speed
from ventorum.aero.system import freestream_direction, ground_plane_from_condition
from ventorum.solvers import core
from ventorum.solvers.factory import make_solver


def _stall_polar():
    """Return a cambered polar with a maximum lift near 12 deg and a negative slope after it."""
    alpha = np.radians(np.linspace(-20.0, 40.0, 121))
    attached = 2.0 * math.pi * np.sin(alpha + math.radians(3.0))
    weight = 1.0 / (1.0 + np.exp((np.degrees(alpha) - 14.0) / 1.5))
    lift = weight * attached + (1.0 - weight) * 1.1 * np.sin(2.0 * alpha)
    return vt.TabulatedAirfoil(name="stall", alpha=alpha, Cl_data=lift, Cd_data=0.01 + 0.0 * alpha)


def _case(airfoil, *, sweep=30.0, dihedral=8.0, taper=0.6, incidence=2.0, alpha=5.0, beta=6.0, h=None, rates=(),
          n_panels=10, fold=False):
    """Return the lattice, the condition, the ground plane, the unknown map and the velocity tensor of one wing."""
    aircraft = measurement.straight_wing(7.0, sweep, dihedral, incidence, airfoil, taper)
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(alpha), beta=math.radians(beta), h=h,
                                   **dict(zip("pqr", rates)))
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=n_panels, use_symmetry=fold)
    ref_point = aircraft.moment_reference()
    lattice = make_solver("nonlinear").build(aircraft, settings, condition, None, ref_point)
    ground = None if h is None else ground_plane_from_condition(lattice, condition, ref_point)
    umap = core._unknown_map(lattice, condition, ground, fold)
    wake = freestream_direction(condition.alpha, condition.beta)
    tensor = core.llt_velocity_tensors(lattice, umap, wake[None, :], [ground])[0]
    return lattice, condition, ground, umap, tensor, ref_point


# ----------------------------------------------------------------------------------------------- definition
def test_axis_is_normal_to_the_bound_vortex_in_the_plane_of_the_strip():
    """The axis is ``a - e (dl . a) / (dl . e)`` with ``e = n x a``; its length is 1 over the cosine of the sweep."""
    lattice, *_ = _case(vt.LinearAirfoil())
    a, n, dl = lattice.chord_dir, lattice.normal, lattice.dl
    axis = section_speed.section_axis(a, dl)
    e = np.cross(n, a)
    expected = a - e * (np.sum(dl * a, axis=1) / np.sum(dl * e, axis=1))[:, None]
    np.testing.assert_allclose(axis, expected, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(np.sum(axis * dl, axis=1), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.sum(axis * n, axis=1), 0.0, atol=1e-14)
    cosine = np.sum(dl * e, axis=1) / np.linalg.norm(dl, axis=1)
    np.testing.assert_allclose(np.linalg.norm(axis, axis=1), 1.0 / cosine, rtol=1e-14)


def test_axis_of_a_strip_without_sweep_is_the_chord_direction():
    """Without sweep the axis has the bits of the chord direction."""
    lattice, *_ = _case(vt.LinearAirfoil(), sweep=0.0, dihedral=0.0, taper=1.0, incidence=0.0)
    np.testing.assert_array_equal(section_speed.section_axis(lattice.chord_dir, lattice.dl), lattice.chord_dir)


def test_residual_direction_is_the_derivative_of_the_residual():
    """``dR = 2 dG - t . dW``, also past the maximum lift, against central differences."""
    polar = _stall_polar()
    rng = np.random.default_rng(3)
    lattice, *_ = _case(polar)
    n, axis, chord = lattice.normal, section_speed.section_axis(lattice.chord_dir, lattice.dl), lattice.chord
    # Local angles from -10 to 30 deg.
    angle = np.radians(np.linspace(-10.0, 30.0, lattice.n_strips))
    W = 30.0 * (np.cos(angle)[:, None] * lattice.chord_dir + np.sin(angle)[:, None] * n) + rng.normal(size=n.shape)
    gamma = rng.normal(size=lattice.n_strips)

    def residual(W):
        flow = section_speed.section_flow(W, n, axis, np)
        return section_speed.section_residual(gamma, chord, flow[2], np.asarray(polar.Cl(flow[3])))

    flow = section_speed.section_flow(W, n, axis, np)
    slope = np.asarray(polar.Cl_slope(flow[3]))
    assert slope.min() < -1.0 and slope.max() > 5.0
    t = section_speed.residual_direction(chord, flow, np.asarray(polar.Cl(flow[3])), slope, n, axis, np)
    step = 1e-4
    for k in range(3):
        dW = np.zeros(3)
        dW[k] = step
        numerical = -(residual(W + dW) - residual(W - dW)) / (2.0 * step)
        np.testing.assert_allclose(t[:, k], numerical, rtol=1e-6, atol=1e-7)


# ----------------------------------------------------------------------------------------------- exact results
@pytest.mark.parametrize("case", measurement.LONG_CASES, ids=str)
def test_long_wing_has_the_exact_circulation(case):
    """The middle of each half of a very long wing has the circulation of the infinite swept wing."""
    errors = measurement.long_wing_errors(case)
    assert max(map(abs, errors)) < measurement.LONG_LIMIT
    # The finite span lowers the lift. A too large lift is an error of the relation.
    assert max(errors) < 0.0


@pytest.mark.parametrize("low_memory", [False, True])
@pytest.mark.parametrize("case", ["free", "ground", "rates"])
def test_a_sine_section_gives_a_linear_system(case, low_memory, monkeypatch):
    """With ``Cl = a0 sin(alpha - alpha_L0)`` the relation is linear in the circulation.

    ``2 G / (a0 c) = W . (n cos(alpha_L0) - a_s sin(alpha_L0))``. The wing has
    camber, sweep, dihedral, taper, incidence and sideslip. One Newton step
    with the exact Jacobian gives the solution of the linear system.
    """
    a0, alpha_L0 = 5.9, math.radians(-4.0)
    monkeypatch.setattr(core, "section_cl", lambda af, alpha: a0 * np.sin(alpha - alpha_L0))
    monkeypatch.setattr(core, "section_cl_slope", lambda af, alpha: a0 * np.cos(alpha - alpha_L0))
    more = {"free": {}, "ground": {"h": 2.5}, "rates": {"rates": (0.4, 0.2, -0.3)}}[case]
    lattice, condition, ground, umap, tensor, ref_point = _case(vt.LinearAirfoil(a0=a0, alpha_L0=alpha_L0), **more)
    axis = section_speed.section_axis(lattice.chord_dir, lattice.dl)
    direction = lattice.normal * math.cos(alpha_L0) - axis * math.sin(alpha_L0)
    onset = core.llt_onset(lattice, umap, condition, ref_point)
    if onset is None:
        onset = condition.V_inf * freestream_direction(condition.alpha, condition.beta)[None, :]
    matrix = np.diag(2.0 / (a0 * lattice.chord)) - np.einsum("ijk,ik->ij", tensor, direction)
    expected = np.linalg.solve(matrix, np.sum(onset * direction, axis=1))
    gamma, _, info = core.solve_llt_nonlinear(
        lattice, condition, ground, use_symmetry=False, tolerance=1e-12, ref_point=ref_point, low_memory=low_memory)
    assert info.converged and info.iterations == 1
    np.testing.assert_allclose(gamma, expected, rtol=1e-12)


# ----------------------------------------------------------------------------------------------- solver paths
@pytest.mark.parametrize("alpha", [5.0, 17.0])
@pytest.mark.parametrize("case", ["free", "ground", "rates"])
def test_low_memory_solve_has_the_same_bits(case, alpha, monkeypatch):
    """The blockwise solve gives the bits of the full-tensor solve with sweep, dihedral, camber and sideslip."""
    monkeypatch.setattr(core, "_LLT_BLOCK_ROWS", 7)
    more = {"free": {}, "ground": {"h": 3.5}, "rates": {"rates": (0.4, 0.2, -0.3)}}[case]
    lattice, condition, ground, _, tensor, ref_point = _case(_stall_polar(), alpha=alpha, **more)
    full, blocks = (core.solve_llt_nonlinear(lattice, condition, ground, use_symmetry=False, ref_point=ref_point, **kw)
                    for kw in ({"Vt": tensor}, {"low_memory": True}))
    for x, y in zip(full[:2], blocks[:2]):
        np.testing.assert_array_equal(x, y)
    assert full[2].residual_history == blocks[2].residual_history
    np.testing.assert_array_equal(full[2].v_control, blocks[2].v_control)


def test_result_satisfies_the_relation():
    """The solution has ``2 G = c |W_s| Cl(alpha_s)``, and the solver returns ``alpha_s``."""
    polar = _stall_polar()
    lattice, condition, _, _, tensor, _ = _case(polar, alpha=9.0)
    gamma, alpha, info = core.solve_llt_nonlinear(lattice, condition, None, use_symmetry=False, tolerance=1e-12, Vt=tensor)
    assert info.converged
    W = condition.V_inf * freestream_direction(condition.alpha, condition.beta) + np.einsum("ijk,j->ik", tensor, gamma)
    e = np.cross(lattice.normal, lattice.chord_dir)
    axis = lattice.chord_dir - e * (np.sum(lattice.dl * lattice.chord_dir, axis=1) / np.sum(lattice.dl * e, axis=1))[:, None]
    wn, ws = np.sum(W * lattice.normal, axis=1), np.sum(W * axis, axis=1)
    np.testing.assert_allclose(alpha, np.arctan2(wn, ws), rtol=1e-13)
    np.testing.assert_allclose(gamma, 0.5 * lattice.chord * np.hypot(wn, ws) * np.asarray(polar.Cl(alpha)), rtol=1e-10)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("rates", [{}, {"p": 0.4, "r": -0.3}])
def test_induced_angle_is_zero_without_circulation(rates):
    """The geometric angle and the effective angle of the output use the same chord axis.

    A section with almost no lift slope makes almost no circulation, so the
    onset is the local velocity and the induced angle is zero, also with
    sweep and sideslip together.
    """
    aircraft = measurement.straight_wing(7.0, 40.0, 8.0, 2.0, vt.LinearAirfoil(a0=1e-6), 0.6)
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=8)
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(5.0), beta=math.radians(10.0), **rates)
    single = vt.analyze(aircraft, condition, settings)
    batch = make_solver("nonlinear").solve_batch(
        single.details["lattice"], [condition] * 2, settings, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref,
        ref_point=aircraft.moment_reference())
    for result in (single, *batch):
        strips, = result.spanwise
        assert np.ptp(np.degrees(strips.alpha_eff)) > 1.0
        # The onset of the loads and of the solve is at the same chord point. With body rates the two span
        # positions inside a strip differ a little.
        assert np.max(np.abs(np.degrees(strips.alpha_i))) < (0.05 if rates else 1e-4)


def test_attached_flow_converges_in_two_steps():
    """The linear start is close to the solution, and Newton's method converges quadratically."""
    lattice, condition, *_ = _case(_stall_polar(), alpha=4.0)
    _, _, info = core.solve_llt_nonlinear(lattice, condition, None, use_symmetry=False, tolerance=1e-8)
    assert info.converged and info.iterations <= 2
    assert info.residual_history[0] < 0.05


# ----------------------------------------------------------------------------------------------- GPU
@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("case", ["free", "ground", "rates"])
def test_gpu_batch_has_the_section_relation_of_the_cpu(case, precision, backend):
    """Loads, circulation and section angles with sweep, dihedral, camber and sideslip on both devices."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    if backend == "warp" and not gpu.warp_available():
        pytest.skip("NVIDIA Warp is unavailable.")
    more = {"free": {}, "ground": {"h": 3.5}, "rates": {"p": 0.4, "q": 0.2, "r": -0.3}}[case]
    aircraft = measurement.straight_wing(7.0, 30.0, 8.0, 2.0, _stall_polar(), 0.6)
    condition = vt.FlightCondition(V_inf=30.0, beta=math.radians(6.0), **more)
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=14, tolerance=1e-10)
    alphas = np.radians([2.0, 5.0, 8.0])
    old = gpu.get_device(), gpu._precision, gpu.get_kernel_backend()
    try:
        gpu.set_kernel_backend(backend)
        gpu.set_precision(precision)
        runs = []
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            runs.append(make_solver("nonlinear").solve_sweep(aircraft, condition, settings, alphas))
    finally:
        gpu.set_device(old[0])
        gpu.set_precision(old[1])
        gpu.set_kernel_backend(old[2])
    tol = 2e-5 if precision == "float32" else 1e-11
    for cpu, cuda in zip(*runs):
        assert cuda.details["dispatch"]["device"] == "gpu"
        assert cpu.converged and cuda.converged
        scale = abs(cpu.totals.CL)
        for name in ("CL", "CDi", "Cl", "Cm", "Cn", "CY"):
            assert getattr(cuda.totals, name) == pytest.approx(getattr(cpu.totals, name), abs=tol * scale), name
        for host, device in zip(cpu.spanwise, cuda.spanwise):
            for name in ("gamma", "alpha_eff", "alpha_i", "Cl"):
                ref = getattr(host, name)
                np.testing.assert_allclose(getattr(device, name), ref, rtol=0.0, atol=5 * tol * np.max(np.abs(ref)))


@pytest.mark.slow
@pytest.mark.parametrize("name", measurement.CHECKS)
def test_every_check_of_the_acceptance_script_passes(name):
    """Each row of ``python -m validation.nonlinear_line_speed`` stays inside its limit."""
    rows = measurement.run((name,))
    assert rows and not [row for row in rows if row.passed is False], rows
