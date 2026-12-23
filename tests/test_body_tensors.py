"""Check the free-air GPU and adjoint equations against the CPU lattice solves."""

import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.bodies import SlenderBody
from ventorum.geometry import lattice_cache
from ventorum.solvers.factory import make_solver

_METHODS = ("linear", "nonlinear", "vlm")
_OUTPUTS = ("CL", "CY", "Cl", "Cm", "Cn", "CDi")
_TOTAL_KEYS = (*_OUTPUTS, "CDp", "CD_total", "e", "CDi_nearfield")
# Absolute floors of the scalar totals. In float32 a lateral coefficient
# (CY, Cl, Cn) can be a near cancellation of large panel loads, so its
# round-off has the lift coefficient scale and not its small value. These
# totals therefore have the floor of one float32 unit round-off (2**-24)
# times |CL|. The float64 totals and the other float32 totals use 1e-14.
_FLOAT32_LATERAL = ("CY", "Cl", "Cn")
_FLOAT32_UNIT_ROUNDOFF = 2.0**-24


def _case(method):
    tail = vt.LiftingSurface(
        name="Tail", semi_span=1.7, position=np.array([4., 0., 0.64]), dihedral=0.1,
        sections=[vt.WingSection(y_frac=y, chord=0.7, airfoil=vt.LinearAirfoil(Cd0=0.01, Cm0=-0.02))
                  for y in (0, 1)],
    )
    body = SlenderBody(
        [-3, -1, 5, 7], [0, 0.55, 0.48, 0.25], [0, 0.4, 0.32, 0.2],
        centerline_z=[0., 0., 0.08, 0.04], position=[0., 0.25, 0.02],
        roll=0.07, pitch=0.012, yaw=0.018, mirror_y=True, separation_x=6.5,
    )
    pod = SlenderBody([-2, 1, 4], [0, 0.3, 0], [0, 0.3, 0], profile="spheroid", position=[0., 1., 0.])
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(), tail], bodies=[body, pod], ref_point=[0.3, 0., -0.2])
    fc = vt.FlightCondition(V_inf=35., alpha=0.06, beta=0.035, p=0.12, q=-0.08, r=0.13)
    st = vt.SolverSettings(solver_type=method, n_panels=5, n_chord=2 if method == "vlm" else 1,
                           tolerance=1e-13, wake_alignment="body")
    return ac, fc, st


@pytest.fixture
def settings():
    """Restore the requested precision, device and kernel backend."""
    device, precision, backend = gpu.get_device(), gpu._precision, gpu.get_kernel_backend()
    try:
        gpu.set_precision("float64")
        yield
    finally:
        gpu.set_device(device)
        gpu.set_precision(precision)
        gpu.set_kernel_backend(backend)


def _close(actual, expected, tol):
    scale = max(1e-14, tol * np.max(np.abs(expected)))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=scale)


def _close_induced(actual, expected, tol):
    """Check the loads of the bodies in the field of the surfaces: all of them on one scale per kind."""
    records = [result.details["body_induced_loads"] for result in (actual, expected)]
    assert len(records[0]) == len(records[1]) == len(actual.details["body_loads"])
    for key in ("force", "moment", *_OUTPUTS[:-1]):
        a, b = (np.array([getattr(load, key) for load in loads]) for loads in records)
        _close(a, b, tol)
    for load in records[0]:
        assert load.CY == load.Cl == load.Cn == 0.0 and load.force[1] == 0.0 and not load.moment[[0, 2]].any()


def _close_totals(actual, expected, precision, tol):
    """Check each scalar total with its own relative tolerance and floor."""
    lateral = max(1e-14, _FLOAT32_UNIT_ROUNDOFF * abs(expected.CL))
    for key in _TOTAL_KEYS:
        floor = lateral if precision == "float32" and key in _FLOAT32_LATERAL else 1e-14
        np.testing.assert_allclose(getattr(actual, key), getattr(expected, key), rtol=tol, atol=floor,
                                   err_msg=f"Total {key} ({precision})")


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("precision,tol", [("float64", 1e-12), ("float32", 1e-5)])
def test_body_gpu_batch(settings, method, backend, precision, tol):
    if not gpu.available() or (backend == "warp" and not gpu.warp_available()):
        pytest.skip("This CUDA backend is unavailable.")
    ac, fc, st = _case(method)
    solver = make_solver(method)
    ac.compute_reference_values()
    lattice = solver.build(ac, st, fc)
    conditions = [fc, replace(fc, alpha=0.04, beta=0.02, p=0., q=0., r=0.),
                  vt.FlightCondition(alpha=0.05)]

    def solve(device):
        gpu.set_device(device)
        return solver.solve_batch(lattice, conditions, st, ac.S_ref, ac.b_ref, ac.c_ref,
                                  ref_point=ac.moment_reference(), continuation=False)

    gpu.set_kernel_backend(backend)
    gpu.set_precision(precision)
    cpu = solve("cpu")
    for actual, ref in zip(solve("gpu"), cpu, strict=True):
        assert actual.details["device"] == "gpu" and actual.details["precision"] == precision
        assert actual.converged and not actual.symmetry_used
        assert "Body wash on Tail." in actual.details["notes"]
        _close(actual.details["gamma"], ref.details["gamma"], tol)
        for key in ("strip_force", "alpha_eff"):
            _close(getattr(actual.details["loads"], key), getattr(ref.details["loads"], key), tol)
        for key in ("force_total_body", "moment_total_geometry_axes"):
            _close(actual.details["loads"].extras[key], ref.details["loads"].extras[key], tol)
        for a, b in zip(actual.spanwise, ref.spanwise, strict=True):
            for key in ("local_lift", "Cl", "alpha_i", "Cm_section"):
                _close(getattr(a, key), getattr(b, key), tol)
        _close_totals(actual.totals, ref.totals, precision, tol)
        _close_induced(actual, ref, tol)
        for a, b in zip(actual.details["body_loads"], ref.details["body_loads"], strict=True):
            _close(a.force, b.force, 1e-12)
            _close(a.moment, b.moment, 1e-12)
            for key in _OUTPUTS[:-1]:
                _close(getattr(a, key), getattr(b, key), 1e-12)


def _ground_case(method, h=2.5):
    """Return the body case above flat ground, with the same bodies and surfaces."""
    ac, fc, st = _case(method)
    return ac, replace(fc, h=h), replace(st, wake_alignment="freestream")


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("method", ("linear", "vlm"))
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("precision,tol", [("float64", 1e-12), ("float32", 1e-5)])
def test_body_ground_gpu_batch(settings, method, backend, precision, tol):
    """The GPU path of a body case in ground effect agrees with the CPU path."""
    if not gpu.available() or (backend == "warp" and not gpu.warp_available()):
        pytest.skip("This CUDA backend is unavailable.")
    ac, fc, st = _ground_case(method)
    solver = make_solver(method)
    ac.compute_reference_values()
    lattice = solver.build(ac, st, fc)
    conditions = [fc, replace(fc, alpha=0.05, h=3.2)]

    def solve(device):
        gpu.set_device(device)
        return solver.solve_batch(lattice, conditions, st, ac.S_ref, ac.b_ref, ac.c_ref,
                                  ref_point=ac.moment_reference(), continuation=False)

    gpu.set_kernel_backend(backend)
    gpu.set_precision(precision)
    cpu = solve("cpu")
    for actual, ref in zip(solve("gpu"), cpu, strict=True):
        assert actual.details["device"] == "gpu" and actual.details["precision"] == precision
        assert actual.converged
        _close(actual.details["gamma"], ref.details["gamma"], tol)
        for key in ("force_total_body", "moment_total_geometry_axes"):
            _close(actual.details["loads"].extras[key], ref.details["loads"].extras[key], tol)
        _close_induced(actual, ref, tol)
        for a, b in zip(actual.details["body_loads"], ref.details["body_loads"], strict=True):
            _close(a.force, b.force, 1e-12)
            _close(a.moment, b.moment, 1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("precision,tol", [("float64", 1e-12), ("float32", 1e-5)])
def test_body_ground_nonlinear_gpu_converged_matches_cpu(settings, backend, precision, tol):
    """A converged nonlinear body case in ground effect agrees with the CPU path."""
    if not gpu.available() or (backend == "warp" and not gpu.warp_available()):
        pytest.skip("This CUDA backend is unavailable.")
    ac, fc, st = _ground_case("nonlinear")
    solver = make_solver("nonlinear")
    ac.compute_reference_values()
    lattice = solver.build(ac, st, fc)
    conditions = [fc, replace(fc, alpha=0.05, h=3.2)]

    def solve(device):
        gpu.set_device(device)
        return solver.solve_batch(lattice, conditions, st, ac.S_ref, ac.b_ref, ac.c_ref,
                                  ref_point=ac.moment_reference(), continuation=False)

    gpu.set_kernel_backend(backend)
    gpu.set_precision(precision)
    cpu = solve("cpu")
    gpu_results = solve("gpu")
    for actual, ref in zip(gpu_results, cpu, strict=True):
        assert actual.converged and ref.converged
        assert actual.details["device"] == "gpu" and actual.details["precision"] == precision
        _close(actual.details["gamma"], ref.details["gamma"], tol)
        _close_totals(actual.totals, ref.totals, precision, tol)
        _close_induced(actual, ref, tol)
        for a, b in zip(actual.details["body_loads"], ref.details["body_loads"], strict=True):
            _close(a.force, b.force, 1e-12)
            _close(a.moment, b.moment, 1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("precision,tol", [("float64", 1e-12), ("float32", 1e-5)])
def test_body_ground_nonlinear_gpu_redo_matches_cpu(settings, backend, precision, tol):
    """A nonlinear body case in ground effect that the CPU solves again agrees with the CPU path.

    With one Newton iteration the GPU case does not converge, so the CPU
    redo path runs for a body with a ground plane. Before the fix it raised
    ``ValidityError`` from ``solve_circulation``.
    """
    if not gpu.available() or (backend == "warp" and not gpu.warp_available()):
        pytest.skip("This CUDA backend is unavailable.")
    ac, fc, st = _ground_case("nonlinear")
    st = replace(st, max_iterations=1)
    solver = make_solver("nonlinear")
    ac.compute_reference_values()
    lattice = solver.build(ac, st, fc)
    conditions = [fc, replace(fc, alpha=0.05, h=3.2)]

    def solve(device):
        gpu.set_device(device)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return solver.solve_batch(lattice, conditions, st, ac.S_ref, ac.b_ref, ac.c_ref,
                                      ref_point=ac.moment_reference(), continuation=False)

    gpu.set_kernel_backend(backend)
    gpu.set_precision(precision)
    cpu = solve("cpu")
    gpu_results = solve("gpu")
    for actual, ref in zip(gpu_results, cpu, strict=True):
        assert not ref.converged
        assert "solved again on the cpu" in actual.details["dispatch"]["reason"]
        _close(actual.details["gamma"], ref.details["gamma"], tol)
        _close_totals(actual.totals, ref.totals, precision, tol)
        _close_induced(actual, ref, tol)
        for a, b in zip(actual.details["body_loads"], ref.details["body_loads"], strict=True):
            _close(a.force, b.force, 1e-12)
            _close(a.moment, b.moment, 1e-12)


def test_body_ground_field_matches_cpu():
    """The body image wash and loads on the device match the CPU line model."""
    torch = pytest.importorskip("torch")
    from ventorum.aero.system import freestream_direction, ground_plane_from_condition, rotation_vector
    from ventorum.bodies import isolated_loads
    from ventorum.bodies.ground import image_loads
    from ventorum.gpu.bodies import BodyFlow

    ac, fc, st = _ground_case("linear")
    ac.compute_reference_values()
    lattice = make_solver("linear").build(ac, st, fc)
    ref_point = ac.moment_reference()
    ground = ground_plane_from_condition(lattice, fc, ref_point)
    model = lattice.geom_cache["body_model"].for_ground(ground)
    flow = BodyFlow(model, torch.tensor(freestream_direction(fc.alpha, fc.beta))[None],
                    torch.tensor([fc.V_inf], dtype=torch.float64), torch.tensor(rotation_vector(fc))[None],
                    torch.tensor(ref_point), normal=torch.tensor(ground.normal, dtype=torch.float64)[None],
                    offset=torch.tensor([ground.offset], dtype=torch.float64))
    points = np.stack((ac.bodies[0].centers()[1], ac.bodies[1].centers()[1]))
    tail = lattice.surfaces[1].strips.start
    for strips in ([tail, tail],):
        _close(flow.wash(points, strips)[0].numpy(), model.wash(points, strips, fc, ref_point), 1e-12)
    force, moment = flow.loads(torch.tensor([fc.rho], dtype=torch.float64))
    for i, body in enumerate(ac.bodies):
        free = isolated_loads(body, fc, ac.S_ref, ac.b_ref, ac.c_ref, ref_point)
        img_f, img_m = image_loads(body, fc, ref_point, ground)
        _close(force[0, i].numpy(), free.force + img_f, 1e-12)
        _close(moment[0, i].numpy(), free.moment + img_m, 1e-12)


def _front_face_case(method, h=None):
    """Return the body case with a solid front face on the first body."""
    ac, fc, st = _case(method) if h is None else _ground_case(method, h)
    ac.bodies[0].width[0], ac.bodies[0].height[0] = 0.35, 0.25
    return ac, fc, st


@pytest.mark.parametrize("h", [None, 2.5])
def test_front_face_loads_match_the_cpu(h):
    """The tensor form of the isolated load has no momentum ahead of a front face, as the CPU."""
    torch = pytest.importorskip("torch")
    from ventorum.aero.system import freestream_direction, ground_plane_from_condition, rotation_vector
    from ventorum.bodies import isolated_loads
    from ventorum.bodies.ground import image_loads
    from ventorum.gpu.bodies import BodyFlow

    ac, fc, st = _front_face_case("linear", h)
    ac.compute_reference_values()
    lattice, ref_point = make_solver("linear").build(ac, st, fc), ac.moment_reference()
    ground = None if h is None else ground_plane_from_condition(lattice, fc, ref_point)
    model = lattice.geom_cache["body_model"].for_ground(ground)
    flow = BodyFlow(model, torch.tensor(freestream_direction(fc.alpha, fc.beta))[None],
                    torch.tensor([fc.V_inf], dtype=torch.float64), torch.tensor(rotation_vector(fc))[None],
                    torch.tensor(ref_point))
    force, moment = flow.loads(torch.tensor([fc.rho], dtype=torch.float64))
    pointed = _case("linear")[0].bodies[0]
    for i, body in enumerate(ac.bodies):
        load = isolated_loads(body, fc, ac.S_ref, ac.b_ref, ac.c_ref, ref_point)
        if i == 0:
            # The front face changes the couple and not the force.
            other = isolated_loads(pointed, fc, ac.S_ref, ac.b_ref, ac.c_ref, ref_point)
            np.testing.assert_allclose(load.force, other.force, rtol=1e-12)
            assert np.linalg.norm(load.moment - other.moment) > 0.02 * np.linalg.norm(other.moment)
        parts = (load.force, load.moment) if ground is None else (
            free + image for free, image in zip((load.force, load.moment), image_loads(body, fc, ref_point, ground)))
        for actual, expected in zip((force[0, i], moment[0, i]), parts):
            _close(actual.numpy(), expected, 1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("h", [None, 2.5])
def test_front_face_gradients(settings, h):
    """The adjoint gradients of a case with a front face match central differences."""
    pytest.importorskip("torch")
    ac, fc, st = _front_face_case("vlm", h)
    wrt = ("alpha", "beta", "q", "r") if h is None else ("alpha", "beta", "h", "q", "r")
    check = vt.check_gradients(ac, fc, st, outputs=_OUTPUTS, wrt=wrt, rtol=1e-6)
    assert check["pass"], check["reasons"]
    assert all(check["groups"][key]["compared"] > 0 for key in wrt), check["groups"]


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("precision, tol", [("float64", 1e-12), ("float32", 1e-5)])
@pytest.mark.parametrize("h", [None, 2.5])
def test_front_face_gpu(settings, h, backend, precision, tol):
    """The GPU pipelines give the loads of the CPU for a body with a front face."""
    if not gpu.available() or (backend == "warp" and not gpu.warp_available()):
        pytest.skip("This CUDA backend is unavailable.")
    ac, fc, st = _front_face_case("vlm", h)
    gpu.set_kernel_backend(backend)
    gpu.set_precision(precision)
    gpu.set_device("cpu")
    expected = vt.analyze(ac, fc, st)
    gpu.set_device("gpu")
    actual = vt.analyze(ac, fc, st)
    assert actual.details["device"] == "gpu" and actual.details["precision"] == precision
    _close_totals(actual.totals, expected.totals, precision, tol)
    _close_induced(actual, expected, tol)
    for a, b in zip(actual.details["body_loads"], expected.details["body_loads"], strict=True):
        _close(a.force, b.force, 1e-12)
        _close(a.moment, b.moment, 1e-12)


def _fin_case(method, h=None):
    """Return a wing, a body and two canted fins with their roots in the body beside its axis."""
    ac, fc, st = _case(method)
    fin = vt.LiftingSurface(name="Fin", semi_span=1.1, dihedral=np.radians(70.), is_symmetric=False,
                            position=np.array([4.2, 0.15, 0.]),
                            sections=[vt.WingSection(y_frac=y, chord=0.7, airfoil=vt.LinearAirfoil(Cd0=0.01, Cm0=-0.02))
                                      for y in (0, 1)])
    ac.surfaces = [ac.surfaces[0], fin, fin.mirrored()]
    ac.bodies = [SlenderBody([-3, -1, 5, 7], [0, 0.8, 0.7, 0.2], [0, 0.7, 0.6, 0.2])]
    return ac, *((fc, st) if h is None else (replace(fc, h=h), replace(st, wake_alignment="freestream")))


def _end_case(method, h=None):
    """Return a wing, a body and a tail plane with the end of the body inside its chord."""
    ac, fc, st = _fin_case(method, h)
    ac.surfaces[1:] = [vt.LiftingSurface(
        name="Tail", semi_span=1.5, sweep_le=0.3, incidence=0.06, position=np.array([6.8, 0., 0.02]),
        sections=[vt.WingSection(y_frac=y, chord=0.7, airfoil=vt.LinearAirfoil(Cd0=0.01, Cm0=-0.02)) for y in (0, 1)])]
    return ac, fc, st


@pytest.mark.parametrize("h", [None, 2.5])
@pytest.mark.parametrize("case, upright", [(_fin_case, [False, True, True]), (_end_case, [False, False])])
def test_force_of_fins_matches_the_host(case, upright, h):
    """The tensor form of the ground images gives the force of two fins and of a tail plane at the end of the body."""
    torch = pytest.importorskip("torch")
    from ventorum.aero.system import freestream_direction, ground_plane_from_condition, rotation_vector
    from ventorum.gpu.bodies import BodyFlow

    ac, fc, st = case("vlm", h)
    ac.compute_reference_values()
    lattice, ref_point = make_solver("vlm").build(ac, st, fc), ac.moment_reference()
    model = lattice.geom_cache["body_model"].for_ground(
        None if h is None else ground_plane_from_condition(lattice, fc, ref_point))
    outer, = model.field.outer
    np.testing.assert_array_equal(outer.upright, upright)
    assert not outer.clears.any() and np.count_nonzero(outer.lift) > 0
    gamma = np.random.default_rng(7).normal(size=lattice.n_panels)
    expected, = model.induced_loads(gamma, fc, ac.S_ref, ac.c_ref, ref_point)
    lift = np.array([-np.sin(fc.alpha), 0.0, np.cos(fc.alpha)])
    flow = BodyFlow(model, torch.tensor(freestream_direction(fc.alpha, fc.beta))[None],
                    torch.tensor([fc.V_inf], dtype=torch.float64), torch.tensor(rotation_vector(fc))[None],
                    torch.tensor(ref_point))
    force, moment = flow.induced_loads(torch.tensor(gamma)[None], torch.tensor([fc.rho], dtype=torch.float64),
                                       torch.tensor(lift)[None])
    assert flow.has_force and expected.CL != 0.0
    assert float(force[0, 0]) == pytest.approx(expected.force @ lift, rel=1e-11)
    assert float(moment[0, 0]) == pytest.approx(expected.moment[1], rel=1e-11)


@pytest.mark.slow
@pytest.mark.parametrize("h", [None, 2.5])
@pytest.mark.parametrize("case", [_fin_case, _end_case])
def test_gradients_with_fins_beside_the_axis(settings, case, h):
    """The flight inputs include the force of the surface. The nodes refuse the lift, because the force is a part of it."""
    pytest.importorskip("torch")
    ac, fc, st = case("vlm", h)
    wrt = ("alpha", "beta", "q") if h is None else ("alpha", "beta", "h", "q")
    check = vt.check_gradients(ac, fc, st, outputs=("CL", "Cm"), wrt=wrt, rtol=1e-6)
    assert check["pass"], check["reasons"]
    assert all(check["groups"][key]["compared"] == 2 for key in wrt), check["groups"]
    with pytest.raises(vt.GradientScopeError, match="'CL', 'Cm'"):
        vt.gradients(ac, fc, st, outputs=("CL", "CDi", "Cm"), wrt=("nodes",))


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("precision, tol", [("float64", 1e-12), ("float32", 1e-5)])
@pytest.mark.parametrize("h", [None, 2.5])
@pytest.mark.parametrize("case", [_fin_case, _end_case])
def test_fins_beside_the_axis_gpu(settings, case, h, backend, precision, tol):
    """The GPU pipelines give the force of the surface on the body in the totals, as the CPU."""
    if not gpu.available() or (backend == "warp" and not gpu.warp_available()):
        pytest.skip("This CUDA backend is unavailable.")
    ac, fc, st = case("vlm", h)
    gpu.set_kernel_backend(backend)
    gpu.set_precision(precision)
    gpu.set_device("cpu")
    expected = vt.analyze(ac, fc, st)
    gpu.set_device("gpu")
    actual = vt.analyze(ac, fc, st)
    assert actual.details["device"] == "gpu" and actual.details["precision"] == precision
    assert expected.details["body_induced_loads"][0].CL != 0.0
    _close_totals(actual.totals, expected.totals, precision, tol)
    _close_induced(actual, expected, tol)
    for key in ("force_total_body", "moment_total_geometry_axes"):
        _close(actual.details["loads"].extras[key], expected.details["loads"].extras[key], tol)


@pytest.mark.parametrize("ground", [False, True])
def test_induced_loads_match_the_host(ground):
    """The tensor form of the load in the field of the surfaces matches the CPU model.

    The coefficients come from the host, or from the tensors of the ground
    plane (the path of the adjoint). The case has a surface that crosses each
    body and a tail that clears both, with leg chains and hinge nodes.
    """
    torch = pytest.importorskip("torch")
    from ventorum.aero.system import freestream_direction, ground_plane_from_condition, rotation_vector
    from ventorum.core.datatypes import ControlSurface
    from ventorum.gpu.bodies import BodyFlow

    ac, fc, st = _ground_case("vlm")
    for section in ac.surfaces[0].sections:
        section.shape = "2412"
    ac.surfaces[1].controls = [ControlSurface(name="flap", eta_start=0.2, eta_end=0.7, hinge_x_c=0.7, deflection=0.1)]
    ac.compute_reference_values()
    lattice = make_solver("vlm").build(ac, replace(st, n_chord=3), fc)
    assert lattice.leg_next.any()
    ref_point = ac.moment_reference()
    plane = ground_plane_from_condition(lattice, fc, ref_point) if ground else None
    model = lattice.geom_cache["body_model"].for_ground(plane)
    assert model.field.crosses[:, 0].all() and not model.field.crosses[:, 1].any()
    gamma = np.random.default_rng(5).normal(size=lattice.n_panels)
    expected = model.induced_loads(gamma, fc, ac.S_ref, ac.c_ref, ref_point)
    lift = [-np.sin(fc.alpha), 0.0, np.cos(fc.alpha)]
    for planes in (None, [plane]) if ground else (None,):
        flow = BodyFlow(model, torch.tensor(freestream_direction(fc.alpha, fc.beta))[None],
                        torch.tensor([fc.V_inf], dtype=torch.float64), torch.tensor(rotation_vector(fc))[None],
                        torch.tensor(ref_point), planes=planes)
        force, moment = flow.induced_loads(torch.tensor(gamma)[None], torch.tensor([fc.rho], dtype=torch.float64),
                                           torch.tensor(lift, dtype=torch.float64)[None])
        assert flow.has_force
        for k, load in enumerate(expected):
            assert load.CL != 0.0 and load.Cm != 0.0
            assert float(force[0, k]) == pytest.approx(load.force @ lift, rel=1e-11)
            assert float(moment[0, k]) == pytest.approx(load.moment[1], rel=1e-11)


def test_image_field_chunks_with_the_pair_budget(monkeypatch):
    """A forced small pair budget keeps the image field bit-identical."""
    torch = pytest.importorskip("torch")
    from ventorum.gpu import bodies as gpu_bodies

    generator = torch.Generator().manual_seed(4)
    targets = torch.randn(9, 3, generator=generator, dtype=torch.float64)
    directions = torch.randn(9, 3, generator=generator, dtype=torch.float64)
    images = torch.randn(11, 3, generator=generator, dtype=torch.float64)
    sources = torch.randn(11, generator=generator, dtype=torch.float64)
    doublets = torch.randn(11, 3, generator=generator, dtype=torch.float64)
    expected = gpu_bodies._image_field(targets, directions, images, sources, doublets)
    # Two pairs per block: 11 image points give one target per block.
    monkeypatch.setattr(gpu_bodies, "PAIR_BYTES", gpu_bodies.BLOCK_BYTES // 2)
    actual = gpu_bodies._image_field(targets, directions, images, sources, doublets)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


def test_body_ground_loads_chunk_with_the_pair_budget(monkeypatch):
    """A forced small pair budget keeps the body image loads bit-identical."""
    torch = pytest.importorskip("torch")
    from ventorum.aero.system import freestream_direction, ground_plane_from_condition, rotation_vector
    from ventorum.gpu import bodies as gpu_bodies
    from ventorum.gpu.bodies import BodyFlow

    ac, fc, st = _ground_case("linear")
    ac.compute_reference_values()
    lattice = make_solver("linear").build(ac, st, fc)
    ref_point = ac.moment_reference()
    ground = ground_plane_from_condition(lattice, fc, ref_point)
    model = lattice.geom_cache["body_model"].for_ground(ground)
    flow = BodyFlow(model, torch.tensor(freestream_direction(fc.alpha, fc.beta))[None],
                    torch.tensor([fc.V_inf], dtype=torch.float64), torch.tensor(rotation_vector(fc))[None],
                    torch.tensor(ref_point), normal=torch.tensor(ground.normal, dtype=torch.float64)[None],
                    offset=torch.tensor([ground.offset], dtype=torch.float64))
    rho = torch.tensor([fc.rho], dtype=torch.float64)
    expected = flow.loads(rho)
    monkeypatch.setattr(gpu_bodies, "PAIR_BYTES", gpu_bodies.BLOCK_BYTES // 2)
    actual = flow.loads(rho)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


#: Outputs without the load of the bodies in the field of the surfaces, for a
#: case with a surface that clears a body. The other outputs refuse the nodes.
_NODE_OUTPUTS = ("CY", "Cl", "Cn", "CDi")


def _check_both_groups(ac, fc, st, flight):
    """Check the flight inputs of all outputs and the nodes of the outputs that allow them."""
    for outputs, wrt in ((_OUTPUTS, flight), (_NODE_OUTPUTS, ("nodes",))):
        check = vt.check_gradients(ac, fc, st, outputs=outputs, wrt=wrt, rtol=1e-6, n_directions=2)
        assert check["pass"], check["reasons"]
        assert all(check["groups"][key]["compared"] > 0 for key in wrt), check["groups"]


@pytest.mark.slow
@pytest.mark.parametrize("h,beta", [(1.6, 0.0), (2.5, 0.035)])
def test_body_ground_gradients(settings, h, beta):
    """The adjoint gradients of a wing-body case in ground effect match central differences."""
    pytest.importorskip("torch")
    ac, fc, st = _ground_case("vlm")
    fc = replace(fc, h=h, beta=beta)
    _check_both_groups(ac, fc, st, ("alpha", "beta", "h", "V_inf", "rho", "p", "q", "r"))


def test_body_flow_normal_without_offset_raises():
    """A ground normal without its offset is refused with a clear error."""
    torch = pytest.importorskip("torch")
    from ventorum.aero.system import freestream_direction, rotation_vector
    from ventorum.gpu.bodies import BodyFlow

    ac, fc, st = _ground_case("linear")
    ac.compute_reference_values()
    lattice = make_solver("linear").build(ac, st, fc)
    model = lattice.geom_cache["body_model"]
    direction = torch.tensor(freestream_direction(fc.alpha, fc.beta))[None]
    with pytest.raises(ValueError, match="offset"):
        BodyFlow(model, direction, torch.tensor([fc.V_inf], dtype=torch.float64),
                 torch.tensor(rotation_vector(fc))[None], torch.tensor(ac.moment_reference()),
                 normal=torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)[None])


def _same_body_results(actual, expected):
    """Check that two body solves give bit-identical results."""
    assert actual.totals == expected.totals
    assert np.array_equal(actual.details["gamma"], expected.details["gamma"])
    for a, b in zip(actual.spanwise, expected.spanwise, strict=True):
        for key in ("local_lift", "Cl", "alpha_i", "Cm_section"):
            assert np.array_equal(getattr(a, key), getattr(b, key)), key
    for name in ("body_loads", "body_induced_loads"):
        loads = (actual.details.get(name), expected.details.get(name))
        assert (loads[0] is None) == (loads[1] is None)
        for a, b in zip(*(load or () for load in loads), strict=True):
            assert np.array_equal(a.force, b.force) and np.array_equal(a.moment, b.moment)
            for key in _OUTPUTS[:-1]:
                assert getattr(a, key) == getattr(b, key), key


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_body_gpu_cache_history(settings, method, backend, precision):
    """Cold and warm caches and both solve orders give the same GPU bits."""
    if not gpu.available() or (backend == "warp" and not gpu.warp_available()):
        pytest.skip("This CUDA backend is unavailable.")
    ac, fc, st = _case(method)
    bare = replace(ac, bodies=[])
    gpu.set_device("gpu")
    gpu.set_kernel_backend(backend)
    gpu.set_precision(precision)

    lattice_cache.clear()
    body_cold = vt.analyze(ac, fc, st)
    bare_after = vt.analyze(bare, fc, st)
    body_again = vt.analyze(ac, fc, st)
    lattice_cache.clear()
    bare_cold = vt.analyze(bare, fc, st)
    body_warm = vt.analyze(ac, fc, st)
    lattice_cache.clear()
    for result in (body_cold, bare_after, body_again, bare_cold, body_warm):
        assert result.details["dispatch"]["device"] == "gpu", result.details["dispatch"]
        assert result.details["precision"] == precision
    assert "body_loads" in body_cold.details and "body_loads" not in bare_cold.details
    _same_body_results(body_warm, body_cold)
    _same_body_results(body_again, body_cold)
    _same_body_results(bare_after, bare_cold)


def test_body_total_checks_are_per_quantity():
    """A small total keeps its own tolerance and does not use the largest coefficient."""
    base = {key: 0.1 for key in _TOTAL_KEYS}
    base.update(CL=0.2, CDi=0.003, Cl=4e-6)
    reference = SimpleNamespace(**base)
    shifted = SimpleNamespace(**{**base, "CDi": 0.003 + 1e-13})
    with pytest.raises(AssertionError):
        _close_totals(shifted, reference, "float64", 1e-12)
    roll = SimpleNamespace(**{**base, "Cl": 4e-6 + 2e-9})
    _close_totals(roll, reference, "float32", 1e-5)
    too_far = SimpleNamespace(**{**base, "Cl": 4e-6 + 2e-8})
    with pytest.raises(AssertionError):
        _close_totals(too_far, reference, "float32", 1e-5)
    # Small side force and yaw moment: float32 round-off on the lift scale.
    small = {**base, "CY": 1.37e-5, "Cn": 3.2e-6}
    reference = SimpleNamespace(**small)
    _close_totals(SimpleNamespace(**{**small, "CY": 1.37e-5 + 9.6e-10, "Cn": 3.2e-6 + 1.4e-10}),
                  reference, "float32", 1e-5)
    for key in ("CY", "Cn"):
        with pytest.raises(AssertionError):
            _close_totals(SimpleNamespace(**{**small, key: small[key] + 2e-8}), reference, "float32", 1e-5)
        with pytest.raises(AssertionError):
            _close_totals(SimpleNamespace(**{**small, key: small[key] + 1e-12}), reference, "float64", 1e-12)
    # The floor follows the lift scale.
    low = SimpleNamespace(**{**small, "CL": 1e-3})
    with pytest.raises(AssertionError):
        _close_totals(SimpleNamespace(**{**small, "CL": 1e-3, "CY": 1.37e-5 + 9.6e-10}), low, "float32", 1e-5)


@pytest.mark.slow
@pytest.mark.parametrize("method", _METHODS)
def test_body_gradients(settings, method):
    pytest.importorskip("torch")
    ac, fc, st = _case(method)
    _check_both_groups(ac, fc, st, ("alpha", "beta", "V_inf", "rho", "p", "q", "r"))


@pytest.mark.slow
@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("height", [None, 3.0])
def test_crossing_surfaces_keep_the_lift_node_gradients(settings, method, height):
    """The couple of a surface that crosses a body is in Cm only, so CL keeps its node gradients."""
    pytest.importorskip("torch")
    ac, fc, st = _case(method)
    ac.surfaces[1] = replace(ac.surfaces[1], position=np.array([4., 0., 0.05]), dihedral=0.)
    ac.bodies = ac.bodies[:1]
    if height is not None:
        fc, st = replace(fc, h=height, phi=0.03), replace(st, wake_alignment="freestream")
    check = vt.check_gradients(ac, fc, st, outputs=("CL", *_NODE_OUTPUTS), wrt=("nodes",), rtol=1e-6, n_directions=2)
    assert check["pass"], check["reasons"]
    assert all(check["details"][f"{key}:nodes.dir{i}"]["compared"] for key in ("CL", "CDi") for i in range(2))
    flight = ("alpha", "beta", "q") if height is None else ("alpha", "beta", "q", "h", "phi")
    check = vt.check_gradients(ac, fc, st, outputs=("CL", "Cm"), wrt=flight, rtol=1e-6)
    assert check["pass"], check["reasons"]
    assert all(check["groups"][key]["compared"] == 2 for key in flight), check["groups"]


def test_node_gradients_of_the_new_load_are_refused(settings):
    """The error names the outputs and the inputs that work. The vector-Jacobian product has the same limit."""
    pytest.importorskip("torch")
    clear, fc, st = _case("vlm")
    crossing = clear.clone()
    crossing.surfaces[1] = replace(clear.surfaces[1], position=np.array([4., 0., 0.05]), dihedral=0.)
    crossing.bodies = crossing.bodies[:1]
    for ac, outputs, refused, allowed in (
            (clear, ("CL", "CDi", "Cm"), "['CL', 'Cm']", "['CY', 'CDi', 'CDp', 'CD', 'Cl', 'Cn', "),
            (crossing, ("CL", "CDi", "Cm"), "['Cm']", "['CL', 'CY', 'CDi', 'CDp', 'CD', 'Cl', 'Cn', ")):
        with pytest.raises(vt.GradientScopeError) as error:
            vt.gradients(ac, fc, st, outputs=outputs, wrt=("alpha", "nodes"))
        text = str(error.value)
        assert f"The gradients of {refused} with respect to the surface nodes" in text
        assert f"'nodes' works for the outputs {allowed}'strip_force', 'section_cl']" in text
        assert "flight-condition inputs work for all outputs" in text
        with pytest.raises(vt.GradientScopeError, match="not available with slender bodies"):
            vt.gradient_vjp(ac, fc, st, seeds={"Cm": 1.}, wrt=("nodes",))
    # In wind axes with sideslip, the rolling moment contains the pitching moment.
    vt.gradients(crossing, fc, st, outputs=("Cl",), wrt=("nodes",))
    vt.gradients(crossing, replace(fc, beta=0.), st, outputs=("Cl",), wrt=("nodes",), axes="wind")
    with pytest.raises(vt.GradientScopeError, match="Cl"):
        vt.gradients(crossing, fc, st, outputs=("Cl",), wrt=("nodes",), axes="wind")
    vt.gradients(crossing, fc, st, outputs=("Cm", "Cl"), wrt=("alpha",), axes="wind")


def test_body_reference_and_vjp(settings):
    pytest.importorskip("torch")
    ac, fc, st = _case("vlm")
    fc = replace(fc, p=0., q=0., r=0., beta=0.)
    wrt = ("alpha", "beta", "q")
    grad = vt.gradients(ac, fc, st, outputs=("CY", "Cm"), wrt=wrt, method="reference")
    vjp = vt.gradient_vjp(ac, fc, st, seeds={"CY": 0.5, "Cm": -1.}, wrt=wrt)
    for key in wrt:
        expected = 0.5 * grad.jacobian["CY"][key] - grad.jacobian["Cm"][key]
        _close(vjp[key], expected, 1e-12)


def test_body_free_gradients(settings):
    pytest.importorskip("torch")
    ac, fc, st = _case("linear")
    inputs = dict(outputs=("CL", "Cm"), wrt=("alpha", "nodes"))
    first = vt.gradients(vt.Aircraft(surfaces=ac.surfaces), fc, st, **inputs)
    # With bodies, the nodes are not an input of CL and Cm in this case.
    vt.gradients(ac, fc, st, **{**inputs, "outputs": _NODE_OUTPUTS})
    second = vt.gradients(vt.Aircraft(surfaces=ac.surfaces, bodies=[]), fc, st, **inputs)
    assert first.to_dict() == second.to_dict()


def test_body_gradients_after_surface_solve(settings):
    """Use the wake cores of the production case when the surface cache is warm."""
    pytest.importorskip("torch")
    ac, fc, st = _case("vlm")
    st = replace(st, n_panels=7)
    vt.analyze(replace(ac, bodies=[]), fc, st)
    check = vt.check_gradients(ac, fc, st, outputs=("CDi", "Cm"), wrt=("alpha",), rtol=1e-6)
    assert check["pass"] and check["groups"]["alpha"]["compared"] == 2, check["reasons"]


@pytest.mark.slow
@pytest.mark.parametrize("warm", [False, True])
def test_body_drag_node_gradients(settings, warm):
    """Check the flight and mesh derivatives together after either cache history."""
    pytest.importorskip("torch")
    ac, fc, st = _case("vlm")
    lattice_cache.clear()
    if warm:
        vt.analyze(replace(ac, bodies=[]), fc, st)
    result = vt.analyze(ac, fc, st)
    # Cm has no node gradient with bodies, so the second output is Cn.
    inputs = dict(outputs=("CDi", "Cn"), wrt=("alpha", "nodes"))
    grad = vt.gradients(ac, fc, st, **inputs)
    assert grad.values["CDi"] == result.totals.CDi
    vjp = vt.gradient_vjp(ac, fc, st, seeds={"CD": 1., "CDp": -1.}, wrt=inputs["wrt"], method="reference")
    _close(vjp["alpha"], grad.jacobian["CDi"]["alpha"], 1e-12)
    for surface in ac.surfaces:
        for edge in ("le", "te"):
            _close(vjp["nodes"][surface.name][edge], grad.jacobian["CDi"]["nodes"][surface.name][edge], 1e-12)
    check = vt.check_gradients(ac, fc, st, **inputs, rtol=1e-6, n_directions=2)
    assert check["pass"], check["reasons"]
    assert check["groups"]["alpha"]["compared"] == 2
    for i in range(2):
        assert check["details"][f"CDi:nodes.dir{i}"]["compared"], check["details"]


@pytest.mark.slow
def test_body_warm_displaced_node_gradients(settings):
    """Match a central difference when the base and both displaced meshes are warm."""
    pytest.importorskip("torch")
    from ventorum.core.datatypes import NodeDisplacements
    from ventorum.geometry.deformation import undeformed_nodes

    ac, fc, st = _case("vlm")

    def displaced(dx):
        moved = ac.clone()
        surface = moved.surfaces[1]
        eta = undeformed_nodes(moved, st, solver="vlm")[surface.name]["eta"].copy()
        le = np.zeros((len(eta), 3))
        le[2, 1] = dx
        surface.node_displacements = NodeDisplacements(le=le, te=np.zeros_like(le), eta=eta)
        return moved

    def drag(aircraft):
        lattice_cache.clear()
        vt.analyze(replace(aircraft, bodies=[]), fc, st)
        return vt.analyze(aircraft, fc, st).totals.CDi

    lattice_cache.clear()
    vt.analyze(replace(ac, bodies=[]), fc, st)
    result = vt.analyze(ac, fc, st)
    grad = vt.gradients(ac, fc, st, outputs=("CDi",), wrt=("nodes", "alpha"), method="reference")
    assert grad.values["CDi"] == result.totals.CDi
    derivative = float(grad.jacobian["CDi"]["nodes"]["Tail"]["le"][2, 1])
    middles = []
    for h in (1e-4, 1e-5):
        plus, minus = drag(displaced(h)), drag(displaced(-h))
        central = (plus - minus) / (2 * h)
        assert abs(derivative - central) <= 1e-6 * abs(central), (h, derivative, central)
        middles.append(0.5 * (plus + minus) - result.totals.CDi)
    assert abs(middles[0]) <= 1e-8 * abs(result.totals.CDi), middles
    assert abs(middles[1]) <= 0.1 * abs(middles[0]), middles


@pytest.mark.slow
@pytest.mark.parametrize("warm", [False, True])
def test_body_uniform_shared_wake_gradients(settings, warm):
    """A closed body without a tail leaves the shared-core drag derivative unchanged."""
    pytest.importorskip("torch")
    wing = vt.LiftingSurface(name="Wing", semi_span=4.,
                             sections=[vt.WingSection(y, 1.) for y in (0., 1.)])
    body = SlenderBody([-3., 0., 3.], [0., 0.2, 0.], [0., 0.2, 0.])
    ac = vt.Aircraft(surfaces=[wing], bodies=[body])
    fc = vt.FlightCondition(V_inf=30., alpha=0.093, beta=0.03)
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=2, spacing="uniform")
    inputs = dict(outputs=("CDi",), wrt=("nodes",))
    lattice_cache.clear()
    bare = vt.gradients(replace(ac, bodies=[]), fc, st, **inputs)
    if not warm:
        lattice_cache.clear()
    actual = vt.gradients(ac, fc, st, **inputs)
    for edge in ("le", "te"):
        _close(actual.jacobian["CDi"]["nodes"]["Wing"][edge],
               bare.jacobian["CDi"]["nodes"]["Wing"][edge], 1e-12)
    check = vt.check_gradients(ac, fc, st, **inputs, rtol=1e-6, n_directions=2)
    assert check["pass"], check["reasons"]
    assert check["groups"]["nodes"]["compared"] > 0


def test_body_gradient_scope(settings):
    pytest.importorskip("torch")
    ac, fc, st = _case("linear")
    with pytest.raises(vt.GradientScopeError, match="bodies"):
        vt.gradients(ac, fc, st, outputs=("Cm",), wrt=("planform",))


def test_body_field_with_interior_targets(settings):
    torch = pytest.importorskip("torch")
    from ventorum.aero.system import freestream_direction, rotation_vector
    from ventorum.gpu.bodies import BodyFlow

    ac, fc, st = _case("linear")
    lattice = make_solver("linear").build(ac, st, fc)
    model = lattice.geom_cache["body_model"]
    flow = BodyFlow(model, torch.tensor(freestream_direction(fc.alpha, fc.beta))[None],
                    torch.tensor([fc.V_inf], dtype=torch.float64), torch.tensor(rotation_vector(fc))[None],
                    torch.tensor(ac.moment_reference()))
    points = np.stack((ac.bodies[0].centers()[1], ac.bodies[1].centers()[1]))
    tail = lattice.surfaces[1].strips.start
    for strips in ([0, 0], [tail, tail], [0, tail]):
        _close(flow.wash(points, strips)[0].numpy(), model.wash(points, strips, fc, ac.moment_reference()), 1e-12)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("warm", [False, True])
def test_body_cuda_adjoint(settings, warm):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    ac, fc, st = _case("vlm")

    def solve(device):
        gpu.set_device(device)
        lattice_cache.clear()
        if warm:
            vt.analyze(replace(ac, bodies=[]), fc, st)
        return [vt.gradients(ac, fc, st, outputs=outputs, wrt=wrt)
                for outputs, wrt in ((_OUTPUTS, ("alpha", "beta")), (_NODE_OUTPUTS, ("nodes",)))]

    cpu, actual = solve("cpu"), solve("gpu")
    assert all(result.device == "cuda" for result in actual)
    for out in _OUTPUTS:
        for key in ("alpha", "beta"):
            _close(actual[0].jacobian[out][key], cpu[0].jacobian[out][key], 1e-12)
    for out in _NODE_OUTPUTS:
        for surface in ac.surfaces:
            for edge in ("le", "te"):
                _close(actual[1].jacobian[out]["nodes"][surface.name][edge],
                       cpu[1].jacobian[out]["nodes"][surface.name][edge], 1e-12)
