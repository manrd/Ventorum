"""Check free-air body loads, carry-over and tail onset in the lattice solvers."""

from dataclasses import fields, replace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.system import lift_direction
from ventorum.bodies import SlenderBody, interference_factors, isolated_loads
from ventorum.core.errors import InputError, ValidityError
from ventorum.reference.analytic3d import prolate_spheroid_coefficients
from ventorum.solvers.factory import make_solver

METHODS = ("vlm", "linear", "nonlinear")
COEFFICIENTS = ("CL", "CY", "Cl", "Cm", "Cn", "CDi")


def _settings(method):
    return vt.SolverSettings(solver_type=method, n_panels=10, n_chord=2 if method == "vlm" else 1,
                             tolerance=1e-13, wake_alignment="body")


def _body(radius=0.2, **changes):
    sizes = [0, 2 * radius, 2 * radius, 0]
    return SlenderBody(**(dict(x=[-4, -1, 6, 9], width=sizes, height=sizes) | changes))


def _tail(vertical=False):
    return vt.LiftingSurface(name="Aft", semi_span=2, position=np.array([4., 0., 0.]),
                             is_symmetric=not vertical, dihedral=np.pi / 2 if vertical else 0,
                             sections=[vt.WingSection(y_frac=y, chord=0.6) for y in (0, 1)])


def _values(result):
    return [getattr(result.totals, key) for key in COEFFICIENTS]


def _batch(ac, st, conditions, **kwargs):
    ac.compute_reference_values()
    solver = make_solver(st.solver_type)
    lattice = solver.build(ac, st, conditions[0])
    return solver.solve_batch(lattice, conditions, st, ac.S_ref, ac.b_ref, ac.c_ref,
                              ref_point=ac.moment_reference(), main_surface=ac.main_surface_index(), **kwargs)


def _paths(ac, st):
    conditions = [vt.FlightCondition(alpha=a) for a in np.radians([2., 4.])]
    return [vt.analyze(ac, conditions[0], st),
            *vt.analyze_sweep(ac, [2., 4.], settings=st),
            *_batch(ac, st, conditions)]


def _check_empty(method, device):
    st = _settings(method)
    legacy = vt.aircraft_from_json(vt.aircraft_to_json(vt.Aircraft(surfaces=[vt.LiftingSurface(), _tail()])))
    explicit = vt.Aircraft(surfaces=[vt.LiftingSurface(), _tail()], bodies=[])
    first = _paths(legacy, st)
    # A solve on the same lifting surfaces must not change the cached clean lattice.
    with_body = _paths(vt.Aircraft(surfaces=legacy.surfaces, bodies=[_body()]), st)
    for case in with_body:
        if device == "gpu":
            assert case.details["dispatch"]["device"] == "gpu"
            assert "bodies" not in case.details["dispatch"]["reason"]
        else:
            assert case.details["dispatch"]["device"] == "cpu"
        assert len(case.details["body_loads"]) == 1
    for a, b in zip(first, _paths(explicit, st), strict=True):
        assert a.details["dispatch"]["device"] == b.details["dispatch"]["device"] == device
        assert "body_loads" not in a.details and "body_loads" not in b.details
        assert a.totals == b.totals
        assert np.array_equal(a.details["gamma"], b.details["gamma"])
        for left, right in zip(a.spanwise, b.spanwise, strict=True):
            for field in fields(left):
                assert np.array_equal(getattr(left, field.name), getattr(right, field.name))


@pytest.mark.parametrize("method", METHODS)
def test_empty_bodies_cpu(method):
    _check_empty(method, "cpu")


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("method", METHODS)
def test_empty_bodies_gpu_and_body_dispatch(method):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    device, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        gpu.set_precision("float64")
        _check_empty(method, "gpu")
    finally:
        gpu.set_device(device)
        gpu.set_precision(precision)


@pytest.mark.parametrize("method", METHODS)
def test_loads_and_reference_point(method):
    st = _settings(method)
    fc = vt.FlightCondition(alpha=0.045, beta=0.03, q=0.07, r=0.04)
    ref = np.array([1., 0., -0.2])
    # Same labels. The first body has an elliptic base. The second is closed.
    bodies = [SlenderBody([0, 5], [0, 0.7], [0, 0.4]), _body()]
    ac = vt.Aircraft(bodies=bodies, S_ref=15, c_ref=1.25, b_ref=11, ref_point=ref)
    clean = vt.analyze(replace(ac, bodies=[]), fc, st)
    result = vt.analyze(ac, fc, st)
    loads = result.details["body_loads"]
    assert len(loads) == len(bodies)
    for body, load in zip(bodies, loads, strict=True):
        isolated = isolated_loads(body, fc, ac.S_ref, ac.b_ref, ac.c_ref, ref)
        np.testing.assert_array_equal(load.force, isolated.force)
        np.testing.assert_array_equal(load.moment, isolated.moment)
    assert loads[0].CL > 0 and loads[0].CY < 0
    # The wing crosses both bodies. Its field gives each body a pitching
    # couple and nothing else, so the totals have this part too.
    induced = result.details["body_induced_loads"]
    assert len(induced) == len(bodies) and all(load.Cm != 0 for load in induced)
    assert all(load.CL == load.CY == load.Cl == load.Cn == 0 and not load.force.any() for load in induced)
    parts = [*loads, *induced]
    for key in ("CL", "CY", "Cm", "Cn"):
        delta = getattr(result.totals, key) - getattr(clean.totals, key)
        assert delta == pytest.approx(sum(getattr(b, key) for b in parts), rel=1e-12, abs=1e-14)
    for key, attr in (("force_total_body", "force"), ("moment_total_geometry_axes", "moment")):
        expected = clean.details["loads"].extras[key] + sum(getattr(b, attr) for b in parts)
        np.testing.assert_allclose(result.details["loads"].extras[key], expected, rtol=1e-12, atol=1e-14)
    assert np.array_equal(result.details["gamma"], clean.details["gamma"])
    assert result.totals.CDi == clean.totals.CDi
    assert result.totals.CDp == clean.totals.CDp
    assert result.totals.CD_total == clean.totals.CD_total
    assert result.totals.e == clean.totals.e
    surface_cl = result.totals.CL - sum(load.CL for load in loads)
    assert result.totals.e == pytest.approx(surface_cl**2 / (np.pi * result.totals.AR * result.totals.CDi))
    # With only the closed body, the total lift is the surface lift.
    result = vt.analyze(replace(ac, bodies=bodies[1:]), fc, st)
    assert result.totals.CL == clean.totals.CL
    assert result.totals.e == pytest.approx(result.totals.CL**2 / (np.pi * result.totals.AR * result.totals.CDi))


@pytest.mark.parametrize("method", METHODS)
def test_munk_spheroid(method):
    st = _settings(method)
    a, r = 3., 0.4
    body = SlenderBody([-a, 0, a], [0, 2*r, 0], [0, 2*r, 0], profile="spheroid")
    fc = vt.FlightCondition(alpha=0.05, beta=0.03)
    ac = vt.Aircraft(bodies=[body])
    clean = vt.analyze(vt.Aircraft(), fc, st).totals
    result = vt.analyze(ac, fc, st)
    totals = result.totals
    # Subtract the couple of the body in the field of the wing: the Munk
    # moment is the load of the isolated body.
    induced, = result.details["body_induced_loads"]
    axial, transverse, _ = prolate_spheroid_coefficients(a, r)
    factor = transverse / (2 - transverse) - axial / (2 - axial)
    slope = 2 * factor * (4 * np.pi * a * r**2 / 3) / ac.S_ref
    assert totals.Cm - induced.Cm - clean.Cm == pytest.approx(slope * fc.alpha / ac.c_ref, rel=1e-12, abs=1e-14)
    assert totals.Cn - clean.Cn == pytest.approx(-slope * fc.beta / ac.b_ref, rel=1e-12, abs=1e-14)
    assert totals.CL == clean.CL and totals.CY == clean.CY


@pytest.mark.parametrize("method", METHODS)
def test_tail_wash_and_limits(method):
    st = _settings(method)
    fc = vt.FlightCondition(alpha=0.06)
    right = replace(_tail(), is_symmetric=False, position=np.array([4., 0.3, 0.]))
    ac = vt.Aircraft(surfaces=[right, vt.LiftingSurface(), right.mirrored()])
    clean = vt.analyze(ac, fc, st)
    ac.bodies = [_body()]
    result = vt.analyze(ac, fc, st)
    assert "Body wash on Aft, Aft (mirror)." in result.details["notes"]
    assert result.spanwise[0].local_lift.sum() > clean.spanwise[0].local_lift.sum()
    assert result.spanwise[0].gamma.sum() > clean.spanwise[0].gamma.sum()
    assert result.totals.CL > clean.totals.CL
    np.testing.assert_allclose([result.totals.CY, result.totals.Cl, result.totals.Cn], 0, rtol=0, atol=1e-14)
    ac.bodies = [_body(1e-10)]
    tiny = vt.analyze(ac, fc, st)
    np.testing.assert_allclose(_values(tiny), _values(clean), rtol=1e-12, atol=1e-14)
    ac.bodies = [_body(position=[-1e5, 0, 0])]
    far = vt.analyze(ac, fc, st)
    np.testing.assert_allclose(far.details["gamma"], clean.details["gamma"], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_fin_sidewash_and_sideslip_symmetry(method):
    st = _settings(method)
    fin = replace(_tail(vertical=True), position=np.array([4., 0., 0.2]))
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(), fin])
    fc = vt.FlightCondition(alpha=0.04, beta=0.025)
    clean = vt.analyze(ac, fc, st)
    ac.bodies = [_body(), SlenderBody([-3, 0], [0, 0.25], [0, 0.35])]
    plus, zero, minus = _batch(ac, st, [fc, replace(fc, beta=0.), replace(fc, beta=-fc.beta)],
                                continuation=False)
    assert all("Body wash on Aft." in case.details["notes"] for case in (plus, zero, minus))
    assert abs(plus.spanwise[1].gamma.sum()) > abs(clean.spanwise[1].gamma.sum())
    for key in ("CY", "Cl", "Cn"):
        assert abs(getattr(zero.totals, key)) < 1e-14
        assert getattr(plus.totals, key) == pytest.approx(-getattr(minus.totals, key), rel=1e-12, abs=1e-14)
    for key in ("CL", "Cm", "CDi"):
        assert getattr(plus.totals, key) == pytest.approx(getattr(minus.totals, key), rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_sweep_and_batch_match_single(method):
    st = _settings(method)
    body = _body(height=[0, 0.25, 0.25, 0], centerline_z=[0, 0, 0.02, 0.05],
                 position=[0, 0.65, 0.35], pitch=0.01, roll=0.02)
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(), _tail()], bodies=[body], ref_point=[1, 0, 0])
    fc = vt.FlightCondition(alpha=0.04, q=0.08)
    cases = [fc, replace(fc, alpha=0.07)]
    singles = [vt.analyze(ac, c, st, use_symmetry=False) for c in cases]
    sweep = make_solver(method).solve_sweep(ac, fc, st, np.array([c.alpha for c in cases]))
    for results in (sweep, _batch(ac, st, cases)):
        for actual, expected in zip(results, singles, strict=True):
            assert actual.converged and not actual.symmetry_used
            assert "Body wash on Aft." in actual.details["notes"]
            np.testing.assert_allclose(actual.details["gamma"], expected.details["gamma"], rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(_values(actual), _values(expected), rtol=1e-12, atol=1e-14)
            assert actual.details["body_loads"][0].Cm == expected.details["body_loads"][0].Cm


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("shape", [dict(x=[-4, -1, 6, 7.5], width=[0, 0.4, 0.4, 0.2], height=[0, 0.6, 0.6, 0.3]),
                                   dict(x=[-4, -1, 6, 7.5], width=[0.3, 0.4, 0.4, 0.2], height=[0.5, 0.6, 0.6, 0.3]),
                                   dict(x=[-4, -1, 6, 9], width=[0, 0.4, 0.4, 0], height=[0, 0.6, 0.6, 0], separation_x=7.5)])
def test_open_end_has_the_slender_lift_in_every_solve(method, shape):
    """An open end and a separation station give the slender lift of the section there, with body rates too.

    The wing passes through the body, so its field gives the body a couple
    and no force. The fineness of the body and a blunt front face have no
    effect on the lift.
    """
    st, body = _settings(method), SlenderBody(**shape)
    ac = vt.Aircraft(bodies=[body], S_ref=15, c_ref=1.25, b_ref=11, ref_point=[1., 0., 0.])
    clean = replace(ac, bodies=[])
    rates = vt.FlightCondition(alpha=0.05, beta=0.02, q=0.3, r=0.2)
    cases = [(*_paths(ac, st), vt.analyze(ac, rates, st), *_batch(ac, st, [rates])),
             (*_paths(clean, st), vt.analyze(clean, rates, st), *_batch(clean, st, [rates]))]
    for result, bare in zip(*cases, strict=True):
        fc = result.condition
        flow = np.array([-fc.beta + fc.r * 6.5 / fc.V_inf, fc.alpha + fc.q * 6.5 / fc.V_inf])
        side, up = 2 * np.pi * np.array([0.15**2, 0.1**2]) * flow / 15
        load, = result.details["body_loads"]
        scale = 0.5 * fc.rho * fc.V_inf**2 * 15
        np.testing.assert_allclose(load.force / scale, [0., side, up], rtol=1e-12, atol=1e-16)
        assert result.totals.CL - bare.totals.CL == pytest.approx(up * np.cos(fc.alpha), rel=1e-10)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("span, band", [(4., 0.06), (2., 0.10)])
def test_carry_over(method, span, band):
    # Semi-span [m], chord 2 m. Compare both wings on the same reference area.
    # See the theory manual for the two bands and NACA Reports 962 and 1307.
    st = vt.SolverSettings(solver_type=method, n_panels=20, n_chord=4 if method == "vlm" else 1)
    fc = vt.FlightCondition(alpha=0.04)
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(semi_span=span)])
    clean = vt.analyze(ac, fc, st)
    for tau in np.arange(1, 7) / 20:
        r = span * tau
        ac.bodies = [_body(r)]
        result = vt.analyze(ac, fc, st)
        assert result.totals.CL == clean.totals.CL
        assert np.array_equal(result.details["gamma"], clean.details["gamma"])
        joined = vt.Aircraft(surfaces=[vt.LiftingSurface(semi_span=span - r)], S_ref=ac.S_ref)
        reference = sum(interference_factors(tau)) * vt.analyze(joined, fc, st).totals.CL
        assert abs(result.totals.CL / reference - 1) < band


def _tail_lift(result):
    """Return the lift [N] of the second surface in wind axes."""
    strips = result.details["lattice"].surfaces[1].strips
    return result.details["loads"].strip_force[strips].sum(axis=0) @ lift_direction(result.condition.alpha)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("span, band", [(4., 0.06), (2., 0.10)])
def test_tail_carry_over(method, span, band):
    # Isolate the tail from the main wing wake. Use the same chord [m],
    # bands and joined exposed span as in the wing check (NACA 962 and 1307).
    st = vt.SolverSettings(solver_type=method, n_panels=20, n_chord=4 if method == "vlm" else 1)
    fc = vt.FlightCondition(alpha=0.04)
    wing = vt.LiftingSurface(position=np.array([0., 0., 50.]))
    tail = vt.LiftingSurface(name="Tail", semi_span=span, position=np.array([4., 0., 0.]))
    clean = vt.analyze(vt.Aircraft(surfaces=[wing, tail]), fc, st)
    for tau in np.arange(1, 7) / 20:
        radius = tau * span
        ac = vt.Aircraft(surfaces=[wing, tail], bodies=[_body(radius)])
        result = vt.analyze(ac, fc, st)
        # The far wing clears the body and gives it a small force. The tail
        # crosses the body and gives it no force.
        induced, = result.details["body_induced_loads"]
        assert 0 < abs(induced.CL) < 1e-4 * clean.totals.CL
        assert result.totals.CL == clean.totals.CL + induced.CL
        np.testing.assert_array_equal(result.details["gamma"], clean.details["gamma"])
        assert "Body wash on no surfaces." in result.details["notes"]
        joined = vt.Aircraft(surfaces=[wing, replace(tail, semi_span=span - radius)])
        reference = sum(interference_factors(tau)) * _tail_lift(vt.analyze(joined, fc, st))
        assert abs(_tail_lift(result) / reference - 1) < band


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("height", [0.4, 0.21])
def test_t_tail_wash_convergence(method, height):
    # Check both a high tail and a tail only 0.01 m above the cylinder.
    tail = replace(_tail(), position=np.array([4., 0., height]))
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(), tail])
    fc = vt.FlightCondition(alpha=0.06)
    increments = []
    for count in (10, 20, 30, 40, 50, 60):
        settings = replace(_settings(method), n_panels=count)
        clean = vt.analyze(ac, fc, settings)
        washed = vt.analyze(replace(ac, bodies=[_body()]), fc, settings)
        assert "Body wash on Aft." in washed.details["notes"]
        increments.append(_tail_lift(washed) - _tail_lift(clean))
    if height == 0.4:
        assert all(value < 0 for value in increments)
    else:
        # The coarsest mesh misses the downwash above the centre line.
        assert increments[0] > 0
        assert all(value < 0 for value in increments[1:])
    changes = np.abs(np.diff(increments))
    assert changes[-1] < changes[0]
    assert changes[-1] < 0.001 * abs(increments[-1])
    assert abs(increments[-1] - increments[-3]) < 0.001 * abs(increments[-1])


@pytest.mark.parametrize("profile", ["linear", "spheroid"])
def test_crossing_between_lattice_nodes(profile):
    # Even a small body can enter a strip between the edge nodes.
    tail = _tail()
    wing = vt.LiftingSurface()
    fc = vt.FlightCondition(alpha=0.04)
    st = replace(_settings("linear"), n_panels=4, spacing="uniform")
    size = [0., 0.06, 0.]
    body = SlenderBody([4.1, 4.3, 4.5], size, size, position=[0., 0.25, 0.], profile=profile)
    clean = vt.analyze(vt.Aircraft(surfaces=[wing, tail]), fc, st)
    result = vt.analyze(vt.Aircraft(surfaces=[wing, tail], bodies=[body]), fc, st)
    np.testing.assert_array_equal(result.details["gamma"], clean.details["gamma"])
    assert "Body wash on no surfaces." in result.details["notes"]


def test_body_wash_selection():
    # Check the local frame, the elliptic height and the centre offset.
    body = _body(width=[0., 0.8, 0.8, 0.], centerline_z=[0., 0.1, 0.1, 0.], roll=np.pi/2)
    high = replace(_tail(), name="High", position=np.array([4., 0., 0.41]))
    mid = replace(_tail(), name="Mid", position=np.array([4., 0., 0.3]))
    close = replace(_tail(), name="Short", position=np.array([1.9, 0., 1.]))
    forward = replace(_tail(), name="Canard", position=np.array([-3., 0., 1.]))
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(), high, mid, close, forward], bodies=[body])
    result = vt.analyze(ac, vt.FlightCondition(alpha=0.04), _settings("vlm"))
    assert "Body wash on High." in result.details["notes"]
    assert all("Body wash" not in msg for msg in result.totals.trust.warnings)


def test_cross_section_inside_strip():
    from types import SimpleNamespace

    from ventorum.bodies.lattice import _crosses_body

    # A strip normal to the body axis encloses a complete section.
    face = SimpleNamespace(edge_le=np.array([[4., -1., -1.], [4., 1., -1.]]),
                           edge_te=np.array([[4., -1., 1.], [4., 1., 1.]]))
    assert _crosses_body(face, _body(position=[0., 0.5, -0.5]))
    # The corner lies inside the bounding box but outside the ellipse.
    assert not _crosses_body(face, _body(position=[0., 1.15, 1.15]))


def test_tail_with_several_bodies():
    tail = replace(_tail(), position=np.array([4., 0., 0.3]), dihedral=0.1)
    surfaces = [vt.LiftingSurface(), tail]
    clear = _body()
    crossing = _body(position=[0., 0., 0.3])
    st = _settings("linear")
    fc = vt.FlightCondition(alpha=0.04)
    clean = vt.analyze(vt.Aircraft(surfaces=surfaces), fc, st)
    for bodies in ([clear, crossing], [crossing, clear]):
        result = vt.analyze(vt.Aircraft(surfaces=surfaces, bodies=bodies), fc, st)
        np.testing.assert_array_equal(result.details["gamma"], clean.details["gamma"])
        assert "Body wash on no surfaces." in result.details["notes"]


@pytest.mark.parametrize("method", METHODS)
def test_body_ground_single_and_mixed_batch(method):
    ac = vt.Aircraft(bodies=[_body()])
    st = _settings(method)
    fc = vt.FlightCondition(alpha=0.04)
    plane = vt.GroundPlane([0, 0, 1], -6.)
    tilted = vt.analyze(ac, replace(fc, h=6.), st)
    assert tilted.converged
    np.testing.assert_allclose(tilted.details["ground"].normal, lift_direction(fc.alpha), rtol=1e-12, atol=1e-14)
    assert tilted.details["ground"].offset == plane.offset
    assert tilted.details["body_loads"][0].CL < 0.

    free, level = _batch(ac, st, [fc, fc], grounds=[None, plane])
    assert free.details["ground"] is None
    assert free.details["body_loads"][0].CL == 0.
    np.testing.assert_array_equal(level.details["ground"].normal, plane.normal)
    assert level.details["ground"].offset == plane.offset
    assert level.details["body_loads"][0].CL < 0.
    assert level.details["body_loads"][0].CL != tilted.details["body_loads"][0].CL
    for result, ground in ((free, None), (level, plane)):
        single = make_solver(method).solve(ac, fc, st, ground=ground)
        assert single.converged and result.converged
        np.testing.assert_allclose(result.details["gamma"], single.details["gamma"], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(_values(result), _values(single), rtol=1e-12, atol=1e-14)
        assert result.details["body_loads"][0].CL == single.details["body_loads"][0].CL


def test_validity_and_trust():
    ac = vt.Aircraft(bodies=[_body()])
    st = _settings("vlm")
    fc = vt.FlightCondition(alpha=0.04)
    ac.bodies[0].width[1] = -1
    with pytest.raises(InputError, match="width"):
        vt.analyze(ac, fc, st)
    for label, body in [("fineness", SlenderBody([0, 1], [0, 1], [0, 1])), ("tau", _body(1.6))]:
        ac.bodies = [body]
        with pytest.warns(RuntimeWarning, match=label):
            result = vt.analyze(ac, fc, st)
        assert any(label in note for note in result.totals.trust.warnings)


def test_body_gradients_in_ground_effect():
    """A body in ground effect has adjoint gradients that match differences.

    The behaviour changed with the GPU and adjoint support of bodies in
    ground effect (this test: the adjoint): the adjoint supports a body in
    ground effect now, where it raised GradientScopeError before.
    """
    pytest.importorskip("torch")
    ac = vt.Aircraft(bodies=[_body()])
    fc = vt.FlightCondition(alpha=0.05, h=6.)
    st = _settings("vlm")
    grad = vt.gradients(ac, fc, st, wrt=("alpha",), outputs=("CL",))
    value = grad.jacobian["CL"]["alpha"]
    assert np.isfinite(value) and value > 0.
    step = np.radians(0.05)
    plus = vt.analyze(ac, replace(fc, alpha=fc.alpha + step), st)
    minus = vt.analyze(ac, replace(fc, alpha=fc.alpha - step), st)
    expected = (plus.totals.CL - minus.totals.CL) / (2 * step)
    # The adjoint gradient is float32. Central differences of the production
    # solve at a step of 0.05 deg agree with it to 1.16e-7 relative (2.5e-8 at
    # 0.02 deg; the truncation error falls with the square of the step). The
    # tolerance rel=1e-5 is about 86 times that measured difference.
    assert value == pytest.approx(expected, rel=1e-5)
    checked = vt.check_gradients(ac, fc, st, outputs=("CL",), wrt=("alpha",))
    assert checked["pass"] and checked["compared"] >= 1
    vjp = vt.gradient_vjp(ac, fc, st, wrt=("alpha",), seeds={"CL": 1.})
    # The reverse-mode VJP must also match the independent central difference,
    # not only the forward adjoint value.
    assert vjp["alpha"] == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("method", METHODS)
def test_body_cpu_fallback(method):
    if gpu.available():
        pytest.skip("Run with CUDA hidden to check the CPU fallback.")
    device = gpu.get_device()
    try:
        ac = vt.Aircraft(surfaces=[vt.LiftingSurface(), replace(_tail(), position=[4., 0., 0.5])],
                         bodies=[_body()])
        fc = vt.FlightCondition(alpha=0.05)
        expected = vt.analyze(ac, fc, _settings(method))
        gpu.set_device("auto")
        case = vt.analyze(ac, fc, _settings(method))
        assert case.details["dispatch"]["device"] == "cpu"
        assert "bodies" in case.details["dispatch"]["reason"]
        assert "GPU is not available" in case.details["dispatch"]["reason"]
        np.testing.assert_array_equal(case.details["gamma"], expected.details["gamma"])
        np.testing.assert_array_equal(_values(case), _values(expected))
        assert case.details["body_loads"][0].Cm == expected.details["body_loads"][0].Cm
    finally:
        gpu.set_device(device)


def test_elliptic_line_field():
    from ventorum.bodies.lattice import _transverse_velocity

    # Integrate the uniform line analytically on the two transverse axes.
    length, a, b = 80., 0.3, 0.15
    body = SlenderBody([-length, length], [2*a]*2, [2*b]*2)
    fc = vt.FlightCondition(V_inf=31, alpha=0.04, beta=0.06)
    d = np.array([0.35, 0.6, 1.3])
    y = np.column_stack((np.zeros_like(d), d, np.zeros_like(d)))
    z = y[:, [0, 2, 1]]
    factor = fc.V_inf * length / (2 * d**2 * np.hypot(length, d))
    up = _transverse_velocity(body, y, fc, None)
    side = _transverse_velocity(body, z, fc, None)
    np.testing.assert_allclose(up[:, 2], factor * (a+b) * a * fc.alpha, rtol=1e-12)
    np.testing.assert_allclose(side[:, 1], -factor * (a+b) * b * fc.beta, rtol=1e-12)
    assert np.all(up[:, 0] == 0)
    assert np.all(_transverse_velocity(body, np.zeros((1, 3)), fc, None) == 0)


def test_spheroid_source_and_doublet_field():
    from scipy.integrate import quad

    from ventorum.bodies.lattice import _transverse_velocity

    body = SlenderBody([-3, 0, 3], [0, 1, 0], [0, 1, 0], profile="spheroid")
    fc = vt.FlightCondition(alpha=0.06)
    y = 0.8
    actual = _transverse_velocity(body, np.array([[1., y, 0.]]), fc, None)[0]

    def kernel(x):
        return fc.V_inf / (4 * np.pi * ((1-x)**2 + y**2)**1.5)

    side = quad(lambda x: kernel(x) * y * (-np.pi * x / 18), -3, 3)[0]
    up = quad(lambda x: kernel(x) * fc.alpha * np.pi / 2 * (1-x**2/9), -3, 3)[0]
    np.testing.assert_allclose(actual, [0, side, up], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("warm", [False, True])
def test_body_lattice_keeps_the_geometry_cache_type(method, warm):
    """Keep the side-car attributes of the cache on a body lattice, cold or warm."""
    from ventorum.geometry import lattice_cache
    from ventorum.geometry.lattice import _GeomCache

    st = _settings(method)
    fc = vt.FlightCondition(alpha=0.05)
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(), _tail()], bodies=[_body()])
    ac.compute_reference_values()
    lattice_cache.clear()
    if warm:
        vt.analyze(replace(ac, bodies=[]), fc, st)
    solver = make_solver(method)
    lattice = solver.build(ac, st, fc)
    assert type(lattice.geom_cache) is _GeomCache
    assert "body_model" in lattice.geom_cache
    # A side-car value of the body lattice must not reach the surface lattice.
    lattice.geom_cache._probe = True
    clean = solver.build(replace(ac, bodies=[]), st, fc)
    assert type(clean.geom_cache) is _GeomCache
    assert "body_model" not in clean.geom_cache and not hasattr(clean.geom_cache, "_probe")


def test_forward_surface_and_prebuilt_body_snapshot():
    st = _settings("linear")
    fc = vt.FlightCondition(alpha=0.06)
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(), replace(_tail(), position=np.array([-2., 0., 0.]))])
    clean = vt.analyze(ac, fc, st)
    ac.bodies = [_body()]
    solver = make_solver("linear")
    lattice = solver.build(ac, st, fc)
    expected = vt.analyze(ac, fc, st)
    ac.bodies[0].height *= 2
    ac.bodies[0].width *= 2
    result = solver.solve_lattice(lattice, fc, st, ac.S_ref, ac.b_ref, ac.c_ref)
    np.testing.assert_array_equal(clean.details["gamma"], result.details["gamma"])
    assert result.totals.Cm == expected.totals.Cm != vt.analyze(ac, fc, st).totals.Cm


def test_matrix_and_strip_onset():
    from ventorum.aero.loads import strip_onset_speed
    from ventorum.solvers.core import assemble_llt_linear

    tail = replace(_tail(), position=np.array([4., 0., 0.4]))
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface(), tail], bodies=[_body()], ref_point=[1.5, 0, 0])
    st = _settings("linear")
    fc = vt.FlightCondition(alpha=0.04, q=0.12)
    result = vt.analyze(ac, fc, st)
    lattice = result.details["lattice"]
    rp = ac.moment_reference()
    speed = strip_onset_speed(lattice, fc, rp)
    for surface, span in zip(lattice.surfaces, result.spanwise, strict=True):
        np.testing.assert_allclose(span.local_lift, fc.rho * speed[surface.strips] * span.gamma, rtol=1e-12)
    expected, _, _ = assemble_llt_linear(lattice, fc, wake_dir=result.details["wake_dir"], ref_point=rp)
    np.testing.assert_array_equal(vt.assemble_system_matrix(ac, fc, st), expected)
    with pytest.raises(ValidityError, match="free air"):
        assemble_llt_linear(lattice, replace(fc, h=8.))
    # The Fourier solver refuses every body. The 3D panel solver accepts a
    # body clear of the surfaces, and refuses this one because the wing
    # touches the body (the wing-body junction is not modelled yet).
    for method, message in (("fourier", "bodies"), ("panel3d", "junction")):
        with pytest.raises(ValidityError, match=message):
            vt.assemble_system_matrix(ac, fc, vt.SolverSettings(solver_type=method))
