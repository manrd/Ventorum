"""The linear lifting line takes the section lift at the local velocity in the section plane."""

import math

import numpy as np
import pytest

import ventorum as vt
from validation import nonlinear_line_speed as measurement
from ventorum import gpu
from ventorum.aero import vortex
from ventorum.aero.system import freestream_direction, ground_plane_from_condition
from ventorum.solvers import core
from ventorum.solvers.factory import make_solver
from ventorum.viscous import alpha_correction

pytestmark = pytest.mark.filterwarnings("ignore:Lifting line :RuntimeWarning")

CAMBER = vt.LinearAirfoil(a0=5.9, alpha_L0=math.radians(-4.0))
CASES = {"free": {}, "ground": {"h": 2.5}, "rates": {"rates": (0.4, 0.2, -0.3)}}


def _case(*, h=None, rates=(), section_point="weissinger", fold=False, beta=6.0, n_panels=10):
    """Return the lattice, the condition, the ground plane and the reference point [m] of a general cambered wing.

    The wing has sweep, dihedral, taper and incidence.
    """
    aircraft = measurement.straight_wing(7.0, 30.0, 8.0, 2.0, CAMBER, 0.6)
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(5.0), beta=math.radians(beta), h=h,
                                   **dict(zip("pqr", rates)))
    settings = vt.LLTSettings(solver_type="linear", n_panels=n_panels, use_symmetry=fold, section_point=section_point)
    ref_point = aircraft.moment_reference()
    lattice = make_solver("linear").build(aircraft, settings, condition, None, ref_point)
    ground = None if h is None else ground_plane_from_condition(lattice, condition, ref_point)
    return lattice, condition, ground, ref_point


def _direction(lattice):
    """Return ``n - alpha_L0 a_s`` of each strip, with the axis from its definition."""
    n, a, dl = lattice.normal, lattice.chord_dir, lattice.dl
    e = np.cross(n, a)
    axis = a - e * (np.sum(dl * a, axis=1) / np.sum(dl * e, axis=1))[:, None]
    return n - lattice.alpha_L0[:, None] * axis


# ----------------------------------------------------------------------------------------------- exact results
@pytest.mark.parametrize("case", measurement.LONG_CASES, ids=str)
def test_long_wing_has_the_exact_circulation(case):
    """The middle of each half of a very long wing has the circulation of the infinite swept wing.

    The former relation had errors up to 27 % in sideslip.
    """
    (left, right), (exact_left, exact_right) = measurement.long_wing_circulation(case, "linear")
    errors = [100.0 * (value / exact - 1.0) for value, exact in ((left, exact_left), (right, exact_right))]
    assert max(map(abs, errors)) < measurement.LONG_LIMIT
    # The finite span lowers the lift. A too large lift is an error of the relation.
    assert max(errors) < 0.0
    assert 100.0 * abs(right / left * exact_left / exact_right - 1.0) < measurement.HALVES_LIMIT


@pytest.mark.parametrize("beta", [0.0, 10.0])
@pytest.mark.parametrize("alpha_L0", [0.0, -4.0])
def test_the_two_solvers_agree_at_a_small_angle(alpha_L0, beta):
    """For a linear section, the two lifting lines have the same lift at 2 deg, with and without sideslip."""
    for name, aircraft in measurement.free_air_wings(vt.LinearAirfoil(alpha_L0=math.radians(alpha_L0))).items():
        linear, nonlinear = (measurement._solve(aircraft, 2.0, beta, solver=solver, n_panels=16).totals
                             for solver in ("linear", "nonlinear"))
        assert linear.CL == pytest.approx(nonlinear.CL, rel=1e-3), name
        assert linear.Cl == pytest.approx(nonlinear.Cl, abs=2e-5), name


# ----------------------------------------------------------------------------------------------- system
@pytest.mark.parametrize("section_point", ["weissinger", "quarter_chord"])
@pytest.mark.parametrize("name", CASES)
def test_matrix_and_right_hand_side(name, section_point):
    """``2 G / (a0 c) = W . (n - alpha_L0 a_s)`` in free air, near the ground and with body rates."""
    lattice, condition, ground, ref_point = _case(section_point=section_point, **CASES[name])
    direction = _direction(lattice)
    matrix, rhs, umap = core.assemble_llt_linear(lattice, condition, ground, False, ref_point=ref_point)
    wake = freestream_direction(condition.alpha, condition.beta)
    tensor = core.llt_velocity_tensors(lattice, umap, wake[None, :], [ground])[0]
    onset = core.llt_onset(lattice, umap, condition, ref_point)
    onset = condition.V_inf * wake[None, :] if onset is None else onset
    expected = np.diag(2.0 / (5.9 * lattice.chord)) - np.einsum("ijk,ik->ij", tensor, direction)
    np.testing.assert_allclose(matrix, expected, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(rhs, np.sum(onset * direction, axis=1), rtol=1e-13)
    gamma, info = core.solve_llt_linear(lattice, condition, ground, False, ref_point=ref_point)
    assert info.converged
    # The nonlinear solver starts from the solution of this system.
    start = core.linear_llt_from_tensor(lattice, condition, umap, tensor, ref_point)
    np.testing.assert_allclose(gamma, start, rtol=1e-12)
    if ground is None:
        lattice.kernel_cache = {}
        for _ in range(2):
            cached = core.assemble_llt_linear(lattice, condition, None, False, ref_point=ref_point)
            np.testing.assert_allclose(cached[0], matrix, rtol=1e-12, atol=1e-13)
            np.testing.assert_array_equal(cached[1], rhs)


@pytest.mark.parametrize("section_point", ["weissinger", "quarter_chord"])
def test_a_batch_gives_the_single_solves(section_point):
    """A batch with other angles, sideslip, body rates and heights has the bits of the single solves."""
    lattice, _, _, ref_point = _case(section_point=section_point)
    conditions = [vt.FlightCondition(V_inf=20.0 + 5.0 * k, alpha=math.radians(alpha), beta=math.radians(beta), q=q)
                  for k, (alpha, beta, q) in enumerate(((2.0, 0.0, 0.0), (6.0, 9.0, 0.0), (4.0, -5.0, 0.3)))]
    wakes = np.array([freestream_direction(c.alpha, c.beta) for c in conditions])
    batch = core.solve_llt_linear_batch(lattice, conditions, [None] * 3, False, wakes, ref_point)
    for condition, (gamma, info) in zip(conditions, batch, strict=True):
        single, single_info = core.solve_llt_linear(lattice, condition, None, False, ref_point=ref_point)
        np.testing.assert_array_equal(gamma, single)
        np.testing.assert_array_equal(info.v_control, single_info.v_control)


@pytest.mark.parametrize("name", ["free", "ground"])
@pytest.mark.parametrize("backend", ["numba", "cython", "torch", "tenuon"])
def test_each_kernel_backend_takes_the_zero_lift_direction(backend, name):
    """The influence kernels get a direction that is not a unit vector. All agree with the numpy reference."""
    old = vortex._kernel_backend   # the setting ("auto" stays "auto")
    lattice, condition, ground, ref_point = _case(**CASES[name])
    # In free air, a cache selects the kernels of the normal influence. They add no velocity tensor.
    cache = {} if ground is None else None
    results = []
    try:
        for kernels in ("numpy", backend):
            try:
                vortex.set_kernel_backend(kernels)
            except ValueError as error:
                pytest.skip(str(error))
            lattice.kernel_cache = None if cache is None else {}
            matrix, _, _ = core.assemble_llt_linear(lattice, condition, ground, False, ref_point=ref_point)
            results.append((matrix, core.solve_llt_linear(lattice, condition, ground, False, ref_point=ref_point)[0]))
    finally:
        vortex.set_kernel_backend(old)
    (reference, expected), (matrix, gamma) = results
    np.testing.assert_allclose(matrix, reference, rtol=0.0, atol=1e-12 * np.max(np.abs(reference)))
    np.testing.assert_allclose(gamma, expected, rtol=1e-11)


@pytest.mark.parametrize("rates", [(), (0.4, 0.2, -0.3)])
def test_a_correction_of_the_coupling_turns_the_onset(rates):
    """The column of the viscous coupling is the change of the right-hand side when the strip onset turns."""
    lattice, condition, _, ref_point = _case(rates=rates)
    _, _, umap = core.assemble_llt_linear(lattice, condition, None, False, ref_point=ref_point)
    strips = np.arange(lattice.n_strips)
    axes = alpha_correction._strip_span_axes(lattice, strips)
    onset = condition.V_inf * freestream_direction(condition.alpha, condition.beta)[None, :]
    if rates:
        onset = onset + alpha_correction.rotation_velocity(condition, lattice.qc_mid, ref_point)
    onset = np.broadcast_to(onset, axes.shape)
    speed = np.linalg.norm(onset, axis=1)
    turn = alpha_correction._section_onset_derivative(onset / speed[:, None], axes)
    column = np.diag(alpha_correction._rhs_derivative(lattice, "llt", umap, speed, turn, strips))
    step = 1e-5
    direction = _direction(lattice)

    def rhs(angle):
        """Return the right-hand side with the onset turned by *angle* [rad] about the span axis (Rodrigues)."""
        along = np.sum(onset * axes, axis=1)[:, None] * axes
        turned = along + math.cos(angle) * (onset - along) + math.sin(angle) * np.cross(onset, axes)
        return np.sum(turned * direction, axis=1)

    # A correction lowers the section angle.
    np.testing.assert_allclose(column, -(rhs(step) - rhs(-step)) / (2.0 * step), rtol=1e-9)


@pytest.mark.parametrize("sweep, beta", [(0.0, 20.0), (30.0, 10.0), (30.0, 20.0)])
def test_the_coupling_agrees_with_the_nonlinear_solver_in_sideslip(sweep, beta):
    """With one polar, the viscous coupling of the linear line and the nonlinear line have the same loads.

    With the former relation, the lift differed by up to 7 %, and the rolling
    moment of the swept wing had a third of the value of the nonlinear line.
    """
    polar = measurement.stall_section()
    section = vt.LinearAirfoil(a0=float(polar.a0), alpha_L0=float(polar.alpha_L0))
    nonlinear = measurement._solve(measurement.straight_wing(8.0, sweep, airfoil=polar), 4.0, beta, n_panels=14)
    condition = nonlinear.condition
    coupled = alpha_correction.solve_viscous(
        measurement.straight_wing(8.0, sweep, airfoil=section), condition,
        vt.SolverSettings(solver_type="linear", n_panels=14), polar, model="llt", tol=1e-9)
    assert coupled.converged and nonlinear.converged
    assert coupled.totals.CL == pytest.approx(nonlinear.totals.CL, rel=1e-3)
    assert coupled.totals.Cl == pytest.approx(nonlinear.totals.Cl, abs=5e-5)
    assert coupled.totals.CDp == pytest.approx(nonlinear.totals.CDp, rel=2e-2)


# ----------------------------------------------------------------------------------------------- gradients
@pytest.mark.parametrize("inputs", [("alpha", "beta", "h", "sections"), ("nodes",), ("planform",)], ids=str)
def test_gradients_agree_with_differences(inputs):
    """The adjoint has the terms of the zero-lift direction: camber, sweep, dihedral, taper, sideslip and ground."""
    aircraft = measurement.straight_wing(7.0, 30.0, 8.0, 2.0, CAMBER, 0.6)
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(4.0), beta=math.radians(8.0), h=3.0)
    previous = gpu.get_precision()
    gpu.set_precision("float64")
    try:
        report = vt.check_gradients(aircraft, condition, vt.SolverSettings(solver_type="linear", n_panels=6),
                                    wrt=inputs, rtol=1e-6, outputs=("CL", "CDi", "Cl", "Cm", "Cn"))
    finally:
        gpu.set_precision(previous)
    assert report["pass"], report["reasons"]
    assert any(item["compared"] for item in report["details"].values())


# ----------------------------------------------------------------------------------------------- GPU
@pytest.fixture
def _device():
    """Skip without a usable GPU, and restore the device, the precision and the kernels."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    old = gpu.get_device(), gpu._precision, gpu.get_kernel_backend()
    yield
    gpu.set_device(old[0])
    gpu.set_precision(old[1])
    gpu.set_kernel_backend(old[2])


def _assert_same(host, device, precision):
    """Compare the loads and the span arrays of one case of both devices."""
    tol = 2e-5 if precision == "float32" else 1e-11
    assert device.details["dispatch"]["device"] == "gpu"
    for name in ("CL", "CDi", "Cl", "Cm", "Cn", "CY"):
        assert getattr(device.totals, name) == pytest.approx(getattr(host.totals, name), abs=tol * abs(host.totals.CL)), name
    for cpu, cuda in zip(host.spanwise, device.spanwise, strict=True):
        for name in ("gamma", "alpha_eff", "alpha_i", "Cl"):
            ref = getattr(cpu, name)
            np.testing.assert_allclose(getattr(cuda, name), ref, rtol=0.0, atol=5 * tol * np.max(np.abs(ref)))


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("name", CASES)
def test_gpu_batch_has_the_section_relation_of_the_cpu(_device, name, precision, backend):
    """Loads, circulation and section angles with sweep, dihedral, camber and sideslip on both devices."""
    if backend == "warp" and not gpu.warp_available():
        pytest.skip("NVIDIA Warp is unavailable.")
    more = dict(CASES[name])
    aircraft = measurement.straight_wing(7.0, 30.0, 8.0, 2.0, CAMBER, 0.6)
    condition = vt.FlightCondition(V_inf=30.0, beta=math.radians(6.0), h=more.get("h"),
                                   **dict(zip("pqr", more.get("rates", ()))))
    settings = vt.SolverSettings(solver_type="linear", n_panels=14)
    gpu.set_kernel_backend(backend)
    gpu.set_precision(precision)
    runs = []
    for device in ("cpu", "gpu"):
        gpu.set_device(device)
        runs.append(make_solver("linear").solve_sweep(aircraft, condition, settings, np.radians([2.0, 5.0, 8.0])))
    for host, device in zip(*runs, strict=True):
        _assert_same(host, device, precision)


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("name", CASES)
def test_gpu_coupling_has_the_section_relation_of_the_cpu(_device, name, precision):
    """The viscous coupling of the linear line with a polar that has another slope than the section of the wing."""
    alpha = np.radians(np.linspace(-15.0, 25.0, 41))
    polar = vt.TabulatedAirfoil(name="polar", alpha=alpha, Cl_data=5.2 * (alpha + math.radians(3.0)),
                                Cd_data=0.01 + 0.02 * alpha**2)
    more = dict(CASES[name])
    aircraft = measurement.straight_wing(7.0, 30.0, 8.0, 2.0, CAMBER, 0.6)
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(5.0), beta=math.radians(6.0), h=more.get("h"),
                                   **dict(zip("pqr", more.get("rates", ()))))
    settings = vt.SolverSettings(solver_type="linear", n_panels=14)
    gpu.set_precision(precision)
    runs = []
    for device in ("cpu", "gpu"):
        gpu.set_device(device)
        runs.append(alpha_correction.solve_viscous(aircraft, condition, settings, polar, model="llt", tol=1e-11))
    assert np.max(np.abs(runs[0].details["delta"])) > 1e-3
    _assert_same(*runs, precision)
