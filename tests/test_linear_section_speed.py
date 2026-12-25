"""The linear lifting line takes the section lift at the local velocity in the section plane."""

import math
from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from validation import nonlinear_line_speed as measurement
from ventorum import gpu
from ventorum.aero import section_speed, vortex
from ventorum.aero.loads import compute_loads_batch
from ventorum.aero.system import freestream_direction, ground_plane_from_condition, rotation_velocity
from ventorum.bodies import SlenderBody
from ventorum.solvers import core
from ventorum.solvers.factory import make_solver
from ventorum.solvers.relaxed_wake import relax_wake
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
    loads = compute_loads_batch(lattice, np.array([gamma for gamma, _ in batch]), conditions, 7.0, 7.0, 1.0,
                                ref_point=ref_point)
    for condition, (gamma, info), load in zip(conditions, batch, loads, strict=True):
        single, single_info = core.solve_llt_linear(lattice, condition, None, False, ref_point=ref_point)
        np.testing.assert_array_equal(gamma, single)
        np.testing.assert_array_equal(info.v_control, single_info.v_control)
        alone = vt.compute_loads(lattice, single, condition, 7.0, 7.0, 1.0, ref_point=ref_point)
        for name in ("alpha_eff", "alpha_i"):
            np.testing.assert_array_equal(getattr(load.spanwise[0], name), getattr(alone.spanwise[0], name))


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


# ----------------------------------------------------------------------------------------------- section angle
def _plane_speed(lattice, onset):
    """Return the speed [m/s] of the onset in the section plane of each strip.

    An onset is a flow in the plane of the chord and the normal of the strip
    plus a flow along its bound vortex. The flow along the vortex makes no lift.
    """
    frame = np.stack((lattice.chord_dir, lattice.normal, lattice.dl), axis=2)
    parts = np.linalg.solve(frame, np.broadcast_to(onset, lattice.dl.shape)[..., None])[..., 0]
    return np.hypot(parts[:, 0], parts[:, 1])


def _onset(result, points=None):
    """Return the onset [m/s] of each strip, by default at its quarter chord: free stream and body rates."""
    condition, points = result.condition, result.details["lattice"].qc_mid if points is None else points
    onset = np.tile(condition.V_inf * freestream_direction(condition.alpha, condition.beta), (len(points), 1))
    rotation = rotation_velocity(condition, points, result.details["ref_point"])
    return onset if rotation is None else onset + rotation


def _strips(result, name):
    return np.concatenate([getattr(surface, name) for surface in result.spanwise])


def _general_wing(airfoil=CAMBER):
    return measurement.straight_wing(7.0, 30.0, 8.0, 2.0, airfoil, 0.6)


def _general_condition(name, alpha=5.0, beta=6.0):
    more = CASES[name]
    return vt.FlightCondition(V_inf=30.0, alpha=math.radians(alpha), beta=math.radians(beta), h=more.get("h"),
                              **dict(zip("pqr", more.get("rates", ()))))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("model", ["linear", "coupling"])
@pytest.mark.parametrize("name", CASES)
def test_the_reported_angle_is_the_angle_of_the_relation(name, model):
    """``alpha_eff - alpha_L0 = 2 G / (a0 c |U_s|)`` with the onset in the section plane, not with the free stream."""
    settings = vt.SolverSettings(solver_type="linear", n_panels=10)
    condition = _general_condition(name)
    if model == "linear":
        result = vt.analyze(_general_wing(), condition, settings)
    else:
        # A polar equal to the section of the wing: the coupling has the solution of the linear line.
        result = alpha_correction.solve_viscous(_general_wing(), condition, settings, CAMBER, model="llt", tol=1e-12)
    lattice, onset = result.details["lattice"], _onset(result)
    speed = _plane_speed(lattice, onset)
    assert np.max(np.abs(speed / np.linalg.norm(onset, axis=1) - 1.0)) > 0.05
    expected = lattice.alpha_L0 + 2.0 * result.details["gamma"] / (lattice.a0 * lattice.chord * speed)
    np.testing.assert_allclose(_strips(result, "alpha_eff"), expected, rtol=0.0, atol=1e-11)
    # The induced angle is measured from the onset at three quarters of the chord, on the same chord axis.
    aft = _onset(result, lattice.qc_mid + 0.5 * lattice.chord[:, None] * lattice.chord_dir)
    axis = section_speed.section_axis(lattice.chord_dir, lattice.dl)
    geometric = np.arctan2(np.sum(aft * lattice.normal, axis=1), np.sum(aft * axis, axis=1))
    np.testing.assert_allclose(_strips(result, "alpha_i"), geometric - expected, rtol=0.0, atol=1e-11)
    # The strip lift coefficient stays on the speed of the whole onset.
    lift = 2.0 * result.details["gamma"] / (lattice.chord * np.linalg.norm(onset, axis=1))
    np.testing.assert_allclose(_strips(result, "Cl"), lift, rtol=1e-12)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("sweep, incidence", [(0.0, 3.0), (30.0, 0.0)])
def test_without_flow_along_the_span_each_bit_stays(sweep, incidence):
    """A strip without flow along its span axis has the free-stream speed in its section plane, to the last bit."""
    aircraft = measurement.straight_wing(8.0, sweep, 0.0, incidence, CAMBER, 0.7)
    for alpha in (-3.0, 0.0, 4.7, 11.3):
        result = measurement._solve(aircraft, alpha, solver="linear", n_panels=12)
        lattice = result.details["lattice"]
        lift = 2.0 * result.details["gamma"] / (30.0 * lattice.chord)
        np.testing.assert_array_equal(_strips(result, "alpha_eff"), lattice.alpha_L0 + lift / lattice.a0)
        state = {}
        alpha_correction.solve_viscous(aircraft, result.condition, vt.SolverSettings(solver_type="linear", n_panels=12),
                                       measurement.stall_section(), model="llt", _state=state)
        strips = state["strips"]
        np.testing.assert_array_equal(state["scale"], 2.0 / (30.0 * lattice.chord))
        direction = freestream_direction(result.condition.alpha, 0.0)
        turn = np.cross(direction, [0.0, 1.0, 0.0])
        column = -30.0 * (_direction(lattice)[strips] @ turn)
        np.testing.assert_allclose(np.diag(state["B"]), column, rtol=1e-15)


@pytest.mark.parametrize("beta", [10.0, 15.0])
def test_the_stall_rating_of_a_swept_wing_in_sideslip(beta):
    """The linear line gets the rating of the nonlinear line, and its angles are those of a section without a stall.

    With the free-stream speed in the angle, no strip was past the stall and
    the rating was LOW.
    """
    polar = measurement.peak_section(-3.0)
    line = vt.LinearAirfoil(a0=float(polar.a0), alpha_L0=float(polar.alpha_L0))
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(9.5), beta=math.radians(beta))
    linear, nonlinear, attached = (
        vt.analyze(measurement.straight_wing(8.0, 20.0, airfoil=section), condition, vt.LLTSettings(solver_type=solver))
        for solver, section in (("linear", polar), ("nonlinear", polar), ("nonlinear", line)))
    assert linear.totals.trust.rating == nonlinear.totals.trust.rating == "UNRELIABLE"
    past, expected = (int(np.sum(_strips(result, "alpha_eff") > math.radians(7.0))) for result in (linear, attached))
    assert expected >= 30
    assert past == pytest.approx(expected, abs=6)


@pytest.mark.parametrize("model", ["linear", "coupling"])
@pytest.mark.parametrize("beta", [0.0, 5.0, 10.0, 15.0, 20.0])
def test_the_first_stall_warning_in_sideslip(beta, model):
    """The stall warning of a swept wing comes at the angle of attack of the nonlinear line, within 0.25 deg.

    With the free-stream speed in the angle, the warning came up to 4 deg late.
    """
    polar = measurement.peak_section()
    first = measurement.first_stall_angle("nonlinear", 30.0, beta, polar)
    assert first == {0.0: 13.75, 5.0: 13.0, 10.0: 12.25, 15.0: 11.5, 20.0: 10.75}[beta]
    limit = measurement.STALL_ANGLE_LIMIT
    assert measurement.past_stall(measurement.section_solve(model, 30.0, first + limit, beta, polar))
    assert not measurement.past_stall(measurement.section_solve(model, 30.0, first - 2.0 * limit, beta, polar))


@pytest.mark.parametrize("model", ["linear", "coupling"])
@pytest.mark.parametrize("sweep", [0.0, 30.0])
def test_attached_flow_in_sideslip(sweep, model):
    """Profile drag, lift and section angle are as near to the nonlinear line in sideslip as without it.

    With the free-stream speed in the angle, the profile drag had an error of
    4 to 7 % at 20 deg, and the lift of the coupling one of 1.7 % on the swept wing.
    """
    polar = measurement.peak_section(-3.0)
    straight, *slipped = (measurement.attached_differences(model, sweep, beta, polar) for beta in (0.0, 10.0, 20.0))
    for key, limit in measurement.ATTACHED_LIMITS.items():
        assert abs(straight[key]) < limit
    for value in slipped:
        assert value["drag"] == pytest.approx(straight["drag"], abs=0.1)
        assert value["lift"] == pytest.approx(straight["lift"], abs=0.02)
        assert value["angle"] == pytest.approx(straight["angle"], abs=0.02)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("sweep, beta", [(0.0, 20.0), (30.0, 15.0), (45.0, -12.0)])
def test_the_coupling_moves_the_section_to_its_polar(sweep, beta):
    """The coupling with a linear polar has the circulation of the linear line with the section of this polar.

    The residual needs the lift coefficient on the speed in the section plane,
    and the correction turns the flow in this plane. The former residual gave
    up to 20 % of the change of the circulation too much or too little.
    """
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(3.0), beta=math.radians(beta))
    settings = vt.SolverSettings(solver_type="linear", n_panels=12)
    plain = vt.LinearAirfoil(a0=6.0)
    polar = vt.LinearAirfoil(a0=5.4, alpha_L0=math.radians(-3.0))
    gamma = {name: make_solver("linear").solve(measurement.straight_wing(8.0, sweep, airfoil=section), condition,
                                               settings).details["gamma"]
             for name, section in (("plain", plain), ("polar", polar))}
    coupled = alpha_correction.solve_viscous(measurement.straight_wing(8.0, sweep, airfoil=plain), condition, settings,
                                             polar, model="llt", tol=1e-11).details["gamma"]
    change = gamma["polar"] - gamma["plain"]
    np.testing.assert_allclose(coupled - gamma["plain"], change, rtol=0.0, atol=0.01 * np.max(np.abs(change)))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_polar_of_the_ground_height_needs_the_onset_speed():
    """With such a polar, the angle at mid-span of a very long wing near the ground is the angle of attack.

    The polar holds the velocity of the image, and its coefficients are on
    the onset speed. The local speed would give an angle 4 % above it.
    """
    alpha = math.radians(4.0)
    height = 1.01 + 0.75 * math.sin(alpha)
    polar = measurement.plate_script.plate_polar((0.95 * height, height, 1.05 * height))
    result = alpha_correction.solve_viscous(
        measurement.ground_script.make_aircraft(200.0, 1.0, vt.LinearAirfoil()),
        vt.FlightCondition(V_inf=30.0, alpha=alpha, h=height),
        vt.SolverSettings(solver_type="linear", n_panels=40, spacing="uniform"), polar, model="llt", tol=1e-10)
    strips = result.spanwise[0]
    assert strips.alpha_eff[np.argmin(np.abs(strips.y))] == pytest.approx(alpha, rel=1e-3)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_moment_at_fixed_lift_reads_the_angle_of_the_coupling():
    """In attached flow the polar has the strip lift at the angle of the coupling, also in sideslip."""
    alpha = np.radians(np.linspace(-15.0, 25.0, 41))
    polar = vt.TabulatedAirfoil(name="polar", alpha=alpha, Cl_data=5.2 * (alpha + math.radians(3.0)),
                                Cd_data=0.01 + 0.02 * alpha**2, Cm_data=-0.05 + 0.1 * alpha)
    settings = vt.SolverSettings(solver_type="linear", n_panels=10)
    result = alpha_correction.solve_viscous(_general_wing(), _general_condition("free", beta=12.0), settings, polar,
                                            model="llt", decambering="fixed_lift", tol=1e-12)
    assert np.all(result.details["moment_applied"])
    np.testing.assert_allclose(result.details["alpha_polar"], result.details["alpha_eff"], rtol=0.0, atol=1e-10)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_relaxed_wake_has_the_angle_of_the_relation():
    """The profile drag of the solve with a relaxed wake reads the polar at the angle of the section relation."""
    wing = measurement.straight_wing(8.0, 30.0, airfoil=measurement.peak_section(-3.0))
    drag = {}
    for solver in ("linear", "nonlinear"):
        rigid = measurement._solve(wing, 4.0, 20.0, solver=solver, n_panels=6)
        drag[solver] = relax_wake(rigid, length=0.5).totals.CDp
    assert drag["linear"] == pytest.approx(drag["nonlinear"], rel=2e-3)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_the_wash_of_a_body_is_in_the_onset(device):
    """The tail strips use the onset with the wash of the body."""
    tail = measurement.wing(((0.0, 0.0, 0.0, 0.6), (0.5, 1.5, 0.3, 0.4)), CAMBER, name="Tail", position=(5.0, 0.0, 0.7))
    aircraft = vt.Aircraft(
        surfaces=[*measurement.straight_wing(6.0, 25.0, airfoil=CAMBER).surfaces, tail],
        bodies=[SlenderBody(x=[-3.0, 1.0, 7.0], width=[0.0, 0.8, 0.0], height=[0.0, 0.8, 0.0], name="Hull")])
    aircraft.compute_reference_values()
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(4.0), beta=math.radians(8.0), r=0.3)
    settings = vt.SolverSettings(solver_type="linear", n_panels=8)
    old = gpu.get_device()
    if device == "gpu" and not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    gpu.set_device(device)
    try:
        result = make_solver("linear").solve_sweep(aircraft, condition, settings, np.radians([4.0]))[0]
    finally:
        gpu.set_device(old)
    lattice = result.details["lattice"]
    wash = lattice.geom_cache["body_model"].for_lattice(lattice).wash(
        lattice.qc_mid, slice(None), result.condition, result.details["ref_point"])
    assert np.max(np.abs(wash)) > 0.1
    speed = _plane_speed(lattice, _onset(result) + wash)
    expected = lattice.alpha_L0 + 2.0 * result.details["gamma"] / (lattice.a0 * lattice.chord * speed)
    tol = 1e-10 if result.details["dispatch"]["precision"] == "float64" else 1e-6
    np.testing.assert_allclose(_strips(result, "alpha_eff"), expected, rtol=0.0, atol=tol)


# ----------------------------------------------------------------------------------------------- gradients
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("inputs", [("alpha", "beta", "h"), ("nodes",)], ids=str)
def test_gradients_of_the_profile_drag_agree_with_differences(inputs):
    """The adjoint of CDp has the derivative of the speed in the section plane with the flow and with the geometry."""
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(4.0), beta=math.radians(8.0), h=3.0)
    previous = gpu.get_precision()
    gpu.set_precision("float64")
    try:
        report = vt.check_gradients(_general_wing(measurement.peak_section(-3.0)), condition,
                                    vt.SolverSettings(solver_type="linear", n_panels=6), wrt=inputs, rtol=1e-6,
                                    outputs=("CDp", "Cm"))
    finally:
        gpu.set_precision(previous)
    assert report["pass"], report["reasons"]
    assert any(item["compared"] for item in report["details"].values())


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_gradients_of_the_coupling_agree_with_differences():
    """The adjoint of the coupling has the speed in the section plane in its residual and in its correction column."""
    alpha = np.radians(np.linspace(-15.0, 25.0, 41))
    polar = vt.TabulatedAirfoil(name="polar", alpha=alpha, Cl_data=5.2 * (alpha + math.radians(3.0)),
                                Cd_data=0.01 + 0.02 * alpha**2, Cm_data=-0.05 + 0.1 * alpha)
    settings = vt.SolverSettings(solver_type="linear", n_panels=8)
    condition = _general_condition("free", beta=8.0)
    outputs = ("CL", "CDi", "CDp", "Cl", "Cm", "Cn")

    def totals(**change):
        case = replace(condition, **{name: getattr(condition, name) + step for name, step in change.items()})
        result = alpha_correction.solve_viscous(_general_wing(), case, settings, polar, model="llt", tol=1e-13)
        return np.array([getattr(result.totals, name) for name in outputs])

    gradient = vt.gradients(_general_wing(), condition, settings, wrt=("alpha", "beta"), outputs=outputs, coupling="v1",
                            polars=polar, tol=1e-13)
    for name in ("alpha", "beta"):
        # Small steps: the curvature of the polar has a jump at each of its angles.
        wide, narrow = ((totals(**{name: step}) - totals(**{name: -step})) / (2.0 * step) for step in (4e-5, 2e-5))
        actual = [gradient.jacobian[output][name] for output in outputs]
        np.testing.assert_allclose(actual, (4.0 * narrow - wide) / 3.0, rtol=1e-6)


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
