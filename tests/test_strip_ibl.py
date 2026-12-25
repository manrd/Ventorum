"""Interaction of the strip boundary layers and the steady Morino wing."""

from dataclasses import replace

import numpy as np
import pytest

from parity_platform import on_recording_platform

from ventorum.airfoil import airfoil
from ventorum.core.constants import MU_SL
from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings, WingSection
from ventorum.panel2d import viscous
from ventorum.panel2d.solver import solve_inviscid
from ventorum.solvers.factory import make_solver
from ventorum.viscous.alpha_correction import solve_viscous

SHARP = airfoil("0012", closed_te=True)
FLOW = FlightCondition(V_inf=1e6 * MU_SL, rho=1.0, alpha=np.radians(2.0))
GRID = SolverSettings(n_panels=3, n_chord=40, spacing="uniform", panel_backend="numba")

#: Platform key of the pinned values (see ``tests/parity_platform.py``).
_RECORDED_PLATFORM = {
    "platform": "win32", "machine": "amd64", "python": "3.12",
    "numpy": "2.5", "scipy": "1.18", "numba": "0.68",
    "blas": "scipy-openblas 0.3.34.0.0", "isa": "avx2",
}


def _pin_tolerance(exact, portable):
    """Return the tolerance of a pinned value: *exact* on the recording platform, *portable* elsewhere."""
    return exact if on_recording_platform(_RECORDED_PLATFORM) else portable


#: Relative tolerance of the pinned free-air V2 values [-] on another platform.
#: The threaded BLAS reductions can differ by a few units of round-off between
#: processes, so the pins use this tolerance instead of bit equality there. A
#: reordered operation stays far below it and a changed model is far above it.
PIN_RTOL = 1e-13

#: Relative tolerance of the pinned free-air V2 values [-] on the recording
#: platform. The BLAS thread count changes the order of the threaded
#: reductions, so the last bits change with it: across 1, 2, 4 and 12 threads
#: the largest measured change is 3.9e-15 relative (a few ulp). The bound is
#: five times that, so a reordered operation of the model still fails it.
PIN_RTOL_RECORDED = 2e-14

#: Relative tolerance of the pinned ground response entries [-] on the
#: recording platform. Across 1, 2, 4 and 12 BLAS threads the entries are
#: exact at 1, 2 and 4 threads, and the largest measured change is 2.55e-13
#: relative at 12 threads (entries (120, 120) and (159, 159)). The bound
#: 1e-12 has a margin of 3.9 over that change.
PIN_RTOL_GROUND_RECORDED = 1e-12

#: Relative tolerance of the pinned rate derivatives [s/rad] on the recording
#: platform. Across 1, 2, 4 and 12 BLAS threads the largest measured change
#: is 7.8e-14 relative (at 1 and 2 threads; exact at 4 threads). The bound
#: 4e-13 is five times that measured change.
PIN_RTOL_RATE_RECORDED = 4e-13

# Free-air result of the code before the ground, blunt-edge and rate work, with
# the far-field default ratio 6 (recorded by a script): AR 4 wing, 2 spanwise
# panels, 20 chordwise panels, NACA 0012 with a
# closed trailing edge, alpha 2 deg, Re 1e6. The free-air path must keep the
# same operation order. Recorded in the test environment (no machine profile),
# as tests/conftest.py runs it; a run with the tuner profile of the machine
# differs in the last bits. Cm was recorded again when the unrated path took
# the moment of the strip profile-drag force (the rule of the rate path and of
# V1). The change is -5.338e-5: the hand value -0.25 m sin(2 deg) CDp / c_ref
# of a drag force along the free stream at the strip quarter chords, 0.25 m aft
# of the moment reference point. All other values stay bit for bit.
_V2_PIN = {
    "CL": 0.132806758895451,
    "CDi": 0.0012241410672767193,
    "CDp": 0.00611818748819923,
    "CD_total": 0.0073423285554759495,
    "Cm": -0.028841269824159504,
    "CD_friction": 0.004978230270452027,
    "cp_sum": -8.155700459951214,
    "Cl": [0.12216343737583879, 0.14345008041506324, 0.14345008041506324, 0.12216343737583879],
    "Cd_profile": [0.006044993725981249, 0.00619138125041721,
                   0.00619138125041721, 0.006044993725981249],
    "x_transition": [[0.4940991764041096, 0.7818783683954906],
                     [0.4790281551231196, 0.7798545335680107],
                     [0.4790281551231196, 0.7798545335680107],
                     [0.4940991764041096, 0.7818783683954906]],
}


def test_free_air_result_is_pinned():
    """Pin the free-air V2 result of the base commit."""
    r = _solve(_wing(ar=4), settings=replace(GRID, n_panels=2, n_chord=20))
    assert r.converged, r.details["notes"]
    exact = on_recording_platform(_RECORDED_PLATFORM)

    def check(got, want):
        if exact:
            # A few ulp on the recording platform: the BLAS thread count changes
            # the last bits (see PIN_RTOL_RECORDED).
            assert got == pytest.approx(want, rel=PIN_RTOL_RECORDED, abs=1e-17), (got, want)
        else:
            # Round-off of another platform (see tests/parity_platform.py).
            assert got == pytest.approx(want, rel=PIN_RTOL, abs=1e-15), (got, want)

    for key in ("CL", "CDi", "CDp", "CD_total", "Cm"):
        check(float(getattr(r.totals, key)), _V2_PIN[key])
    check(float(r.details["CD_friction"]), _V2_PIN["CD_friction"])
    check(float(np.sum(r.details["cp"])), _V2_PIN["cp_sum"])
    for key in ("Cl", "Cd_profile"):
        for got, want in zip(getattr(r.spanwise[0], key), _V2_PIN[key]):
            check(float(got), want)
    for got, want in zip(r.details["x_transition"].ravel(), np.ravel(_V2_PIN["x_transition"])):
        check(float(got), want)


def _wing(ar=8, shape=SHARP, chord=1.0):
    return LiftingSurface(name="Wing", semi_span=ar * chord / 2,
                          sections=[WingSection(y_frac=y, chord=chord, shape=shape) for y in (0, 1)])


def _solve(wing=None, flow=FLOW, settings=GRID, **kw):
    return solve_viscous(wing or _wing(), flow, settings, None, model="panel3d", coupling="v2_strip_ibl", **kw)


def test_experimental_warning():
    for _ in range(2):
        with pytest.warns(RuntimeWarning, match="experimental"):
            assert _solve(flow=[]) == []
    with pytest.warns(RuntimeWarning, match="experimental"), pytest.raises(ValueError, match="relaxation"):
        _solve(relaxation=0.)


@pytest.mark.parametrize("sweep", [-5.01, 20.01, 45.0])
def test_sweep_refusal(sweep):
    with pytest.warns(RuntimeWarning, match="experimental"), pytest.raises(ValueError, match="quarter-chord sweep"):
        _solve(replace(_wing(), sweep_le=np.radians(sweep)))


def test_sweep_limits_and_crank():
    """Check each segment, including explicit offsets and chord changes."""
    from ventorum.viscous import strip_ibl

    for angle in (-5., 20.):
        strip_ibl._check_sweep(replace(_wing(), sweep_le=np.radians(angle)))
    wing = _wing()
    root, tip = wing.sections
    # The first quarter chord moves forward despite a straight leading edge.
    crank = replace(root, y_frac=0.1, chord=0.5)
    with pytest.raises(ValueError, match="quarter-chord sweep"):
        _solve(replace(wing, sections=[root, crank, tip]))
    crank = replace(root, y_frac=0.1, x_le=0.2)
    with pytest.raises(ValueError, match="quarter-chord sweep"):
        _solve(replace(wing, sections=[root, crank, tip]))


def _captured_operator(monkeypatch, flow, settings, wing):
    """Return the result and the last (operator, tangent) of a V2 solve."""
    from ventorum.viscous import strip_ibl

    seen = []
    original = strip_ibl._StripCoupling.evaluate

    def capture(self, solver, cfg, condition):
        out = original(self, solver, cfg, condition)
        seen.append((self.operator, self.tangent))
        return out

    monkeypatch.setattr(strip_ibl._StripCoupling, "evaluate", capture)
    return _solve(wing, flow=flow, settings=settings), seen[-1]


def test_ground_inviscid_limit(monkeypatch):
    """Zero transpiration gives the steady ground solution bit for bit."""
    wing = _wing(ar=4)
    grid = replace(GRID, n_panels=2, n_chord=20)
    flow = replace(FLOW, h=0.5)
    r, (operator, tangent) = _captured_operator(monkeypatch, flow, grid, wing)
    assert r.converged, r.details["notes"]
    inv = make_solver("panel3d").solve(wing, flow, grid)
    panel = inv.details["panel_result"]
    n = len(panel.mu)
    # The strip baseline is the edge velocity of the ground solution.
    np.testing.assert_array_equal(operator.baseline(flow)[:n], np.sum(panel.velocity * tangent, axis=1))
    # The wall and wake response at zero source is the inviscid result. The
    # doublets are bit-identical; the cp of two independently built solvers
    # can differ by one unit of round-off.
    res = operator.result(flow, np.zeros(operator.response.shape[0]))
    np.testing.assert_array_equal(res.mu, panel.mu)
    np.testing.assert_allclose(res.cp, panel.cp, rtol=1e-13, atol=1e-14)
    assert res.CL == pytest.approx(inv.totals.CL, rel=1e-13, abs=1e-15)
    assert res.CDi_trefftz == pytest.approx(inv.totals.CDi, rel=1e-13, abs=1e-15)


#: Response entries [-] of the ground case (AR 4 wing, h = 0.5 m, 2 spanwise and
#: 20 chordwise panels). The wall rows come first, then the wake rows of each
#: strip in strip order. Removing the ground images of the source matrix
#: changes these entries by more than 20 %.
_GROUND_RESPONSE = {
    (0, 0): -0.040046387166310704,
    (0, 40): -0.011091561728606588,
    (40, 0): 0.0049179652257317075,
    (120, 0): 0.0012634416489993555,
    (40, 40): 0.09835115054772811,
    (120, 120): -0.00020203792919204917,
    (159, 159): -8.61329724651865e-05,
}


def test_ground_source_response_has_the_images(monkeypatch):
    """Pin response entries of a ground solve.

    The source matrix of the strip operator must carry the ground images.
    Without them the response changes by more than 20 % (measured), while
    the pinned entries repeat to round-off: exact at 1, 2 and 4 BLAS
    threads, and at most 2.55e-13 relative change at 12 threads against
    the 1e-12 bound (see PIN_RTOL_GROUND_RECORDED, margin 3.9).
    """
    grid = replace(GRID, n_panels=2, n_chord=20)
    r, (operator, _) = _captured_operator(monkeypatch, replace(FLOW, h=0.5), grid, _wing(ar=4))
    assert r.converged, r.details["notes"]
    for (i, j), want in _GROUND_RESPONSE.items():
        got = float(operator.response[i, j])
        assert got == pytest.approx(want, rel=_pin_tolerance(PIN_RTOL_GROUND_RECORDED, 1e-9), abs=0.0), (i, j)


@pytest.mark.parametrize("twist_deg", [0.0, 8.0])
def test_swept_start_passes_the_geometric_clearance(monkeypatch, twist_deg):
    """The swept start passes the ground height in metres, not in chord units.

    The strip section plane holds the chord direction and the section normal.
    The ground line offset is stored in chord units, so it needs the chord
    factor before it becomes a height [m]. With chord 2 m, a section tilted
    8 deg and h = 0.5 m the quarter-chord clearance is 0.430413 m; the old
    expression passes 0.180413 m.
    """
    from ventorum.panel2d import coupling
    from ventorum.viscous import strip_ibl

    captured = {}
    original = coupling.build_coupling_system

    def capture(*args, **kwargs):
        captured.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(coupling, "build_coupling_system", capture)
    chord, height = 2.0, 0.5
    angle = np.radians(twist_deg)
    axes = np.array([[np.cos(angle), 0.0, -np.sin(angle)], [np.sin(angle), 0.0, np.cos(angle)]])
    section = SHARP.coords * chord
    length = np.linalg.norm(np.diff(section, axis=0), axis=1)
    ids = np.arange(len(length) + 3)
    row = strip_ibl._Strip(ids, section, axes, chord, length,
                          np.array([0.0, 0.1, 0.5, 1.0]), np.ones(len(ids)),
                          sweep_axis=np.array([0.0, 1.0, 0.0]), origin=np.zeros(3))
    ground = (np.array([0.0, 0.0, 1.0]), -height)
    row.set_ground(ground)
    assert row.normal_section(FLOW, 9.0, (1.0, 1.0)) is not None
    # Perpendicular distance in the section plane from the quarter-chord point
    # to the line where the ground plane cuts the plane.
    normal, offset = ground
    plane = np.cross(axes[0], axes[1])
    direction = np.cross(plane, normal)
    direction /= np.linalg.norm(direction)
    projected = normal - (normal @ direction) * direction
    # The pivot is the quarter-chord point (x = 0.25 chord, y = 0) of the section frame.
    pivot = 0.25 * chord * axes[0]
    expected = abs(normal @ pivot - offset) / np.linalg.norm(projected)
    assert captured["height"] == pytest.approx(expected, rel=1e-12, abs=1e-15)
    assert expected == pytest.approx((0.5, 0.4304134495199673)[twist_deg > 0], rel=1e-12)


@pytest.mark.parametrize("extra", [{"beta": np.radians(5.0)}, {"phi": np.radians(5.0)}])
def test_ground_inviscid_limit_asymmetric(monkeypatch, extra):
    """Zero transpiration gives the steady ground solution to round-off.

    An asymmetric condition uses a full mesh. There V2 adds the image
    matrix (B + B_image) while the steady path uses the pair system, so the
    summation order differs. Measured for 5 deg of sideslip: body speed
    1.2e-12 m/s (6.7e-14 relative), doublets 2.5e-13, cp 8.5e-14 and CL/CDi
    1e-13 relative. The tolerances below keep a margin over that.
    """
    wing = _wing(ar=4)
    grid = replace(GRID, n_panels=2, n_chord=20)
    flow = replace(FLOW, h=0.5, **extra)
    r, (operator, tangent) = _captured_operator(monkeypatch, flow, grid, wing)
    assert r.converged, r.details["notes"]
    inv = make_solver("panel3d").solve(wing, flow, grid)
    panel = inv.details["panel_result"]
    n = len(panel.mu)
    np.testing.assert_allclose(operator.baseline(flow)[:n], np.sum(panel.velocity * tangent, axis=1),
                               rtol=1e-10, atol=1e-9)
    res = operator.result(flow, np.zeros(operator.response.shape[0]))
    np.testing.assert_allclose(res.mu, panel.mu, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(res.cp, panel.cp, rtol=1e-10, atol=1e-12)
    assert res.CL == pytest.approx(inv.totals.CL, rel=1e-10, abs=1e-12)
    assert res.CDi_trefftz == pytest.approx(inv.totals.CDi, rel=1e-10, abs=1e-12)


def test_ground_strike_refused():
    """Ground contact is refused as the steady solver refuses it."""
    with pytest.raises(ValueError, match="ground"):
        _solve(flow=replace(FLOW, h=0.001), settings=replace(GRID, n_panels=2, n_chord=20))


def test_base_drag_option_is_internal():
    """The base-drag option is on the internal V2 path only."""
    from ventorum.viscous.strip_ibl import solve_strip_ibl

    # The public solve_viscous does not expose it: the public mesh closes the edge.
    with pytest.raises(TypeError, match="base_drag"):
        _solve(base_drag=True)
    args = (_wing(), FLOW, GRID, 9.0, (1.0, 1.0), 50, 1e-6, 1.0)
    with pytest.raises(TypeError, match="base_drag"):
        solve_strip_ibl(*args, base_drag=1)


@pytest.mark.parametrize("beta_deg", [0.0, 10.0])
def test_blunt_base_drag_is_opt_in(monkeypatch, beta_deg):
    """A base mesh accepts a blunt edge; base_drag adds the base loss only.

    The base relation of Hoerner (1965) is a relation of the local stream. A
    planar strip in sideslip beta sees the in-plane speed ratio s = cos(beta),
    so its base drag on the free-stream dynamic pressure is s^2 times the
    relation of its local wake drag (the wake drag on q_inf divided by s^2).
    The old rule fed the drag on q_inf to the relation: a base part 4 % too
    large at 10 deg.
    """
    import ventorum.solvers.panel3d as panel_solver
    from ventorum.panel2d import vii

    original = panel_solver.mesh_lifting_surface

    def open_base(*args, **kwargs):
        kwargs["trailing_edge"] = "base"
        return original(*args, **kwargs)

    monkeypatch.setattr(panel_solver, "mesh_lifting_surface", open_base)
    section = airfoil("0012", closed_te=False)
    wing = _wing(ar=4, shape=section)
    grid = replace(GRID, n_panels=2, n_chord=40)
    flow = replace(FLOW, beta=np.radians(beta_deg))
    # The option is internal: call the V2 entry point directly.
    from ventorum.viscous.strip_ibl import solve_strip_ibl

    args = (wing, flow, grid, 9.0, (1.0, 1.0), 50, 1e-6, 1.0)
    off = solve_strip_ibl(*args)
    on = solve_strip_ibl(*args, base_drag=True)
    assert off.converged and on.converged
    assert all(row["wake_join"] for row in on.details["strip_ibl"])
    # The base loss changes the reported drag and the moment of the
    # profile-drag force only: that force acts along the free stream at the
    # strip quarter chords, 0.25 m aft of the moment reference point.
    assert on.totals.CL == off.totals.CL
    assert on.totals.CDi == off.totals.CDi
    assert on.totals.Cm - off.totals.Cm == pytest.approx(
        -0.25 * np.sin(flow.alpha) * np.cos(flow.beta) * (on.totals.CDp - off.totals.CDp), rel=1e-9)
    np.testing.assert_array_equal(on.details["cp"], off.details["cp"])
    assert on.details["CD_friction"] == off.details["CD_friction"]
    assert on.totals.CDp > off.totals.CDp
    gap = float(np.hypot(*(section.coords[0] - section.coords[-1])))
    q = np.cos(flow.beta) ** 2
    for cd_off, cd_on in zip(off.spanwise[0].Cd_profile, on.spanwise[0].Cd_profile):
        assert cd_on - cd_off == pytest.approx(q * vii._base_drag(gap, 1.0, cd_off / q), rel=1e-10)


def test_ground_height_increment():
    """Ground raises lift and lowers induced drag, with the steady ground notes."""
    wing = _wing(ar=4)
    grid = replace(GRID, n_panels=2, n_chord=20)
    free = _solve(wing, settings=grid)
    near = _solve(wing, flow=replace(FLOW, h=0.5), settings=grid)
    assert free.converged and near.converged
    assert near.totals.CL > free.totals.CL
    assert near.totals.CDi < free.totals.CDi
    assert near.totals.CDp > 0
    assert 0 < near.details["h_min"] < 0.5
    assert any("ground" in note.lower() for note in near.details["notes"])
    assert not any("ground" in note.lower() for note in free.details["notes"])


def test_ground_operator_follows_the_configuration():
    """A sweep at two heights does not reuse the response of the first one."""
    wing = _wing(ar=4)
    grid = replace(GRID, n_panels=2, n_chord=20)
    low = replace(FLOW, h=0.5)
    high = replace(FLOW, h=1.0)
    sweep = _solve(wing, flow=[high, low], settings=grid)
    single_high = _solve(wing, flow=high, settings=grid)
    single_low = _solve(wing, flow=low, settings=grid)
    for got, want in ((sweep[0], single_high), (sweep[1], single_low)):
        assert got.totals.CL == pytest.approx(want.totals.CL, rel=1e-13, abs=1e-15)
        assert got.totals.CDp == pytest.approx(want.totals.CDp, rel=1e-13, abs=1e-15)


@pytest.mark.parametrize("kind", ["alpha", pytest.param("bank", marks=pytest.mark.slow),
                                  pytest.param("return", marks=pytest.mark.slow)])
def test_ground_conditions_at_one_height_match_single_solves(kind):
    """Several conditions at one ground height do not share a Krylov anchor state.

    Every condition must equal its single solve. The 'return' list goes from
    one height to another and back, so the last condition matches an earlier
    height.
    """
    wing = _wing(ar=4)
    grid = replace(GRID, n_panels=2, n_chord=20)
    if kind == "alpha":
        flows = [replace(FLOW, h=0.5, alpha=a) for a in (np.radians(2.0), np.radians(4.0))]
    elif kind == "bank":
        flows = [replace(FLOW, h=0.5, phi=np.radians(a)) for a in (5.0, 10.0)]
    else:
        # Back to the first height with another incidence: a new configuration.
        flows = [replace(FLOW, h=h, alpha=a)
                 for h, a in ((0.5, np.radians(2.0)), (1.0, np.radians(4.0)), (0.5, np.radians(3.0)))]
    sweep = _solve(wing, flow=flows, settings=grid)
    for got, flow in zip(sweep, flows):
        want = _solve(wing, flow=flow, settings=grid)
        assert got.converged and want.converged
        for name in ("CL", "CDi", "CDp", "Cm"):
            assert getattr(got.totals, name) == getattr(want.totals, name), (kind, name)
        np.testing.assert_array_equal(got.details["cp"], want.details["cp"])


def test_zero_rates_keep_the_result():
    """Explicit zero rates take the unrated path bit for bit."""
    grid = replace(GRID, n_panels=2, n_chord=20)
    plain = _solve(_wing(ar=4), settings=grid)
    zero = _solve(_wing(ar=4), flow=replace(FLOW, p=0.0, q=0.0, r=0.0), settings=grid)
    for name in ("CL", "CDi", "CDp", "CD_total", "Cm"):
        assert getattr(zero.totals, name) == getattr(plain.totals, name)
    np.testing.assert_array_equal(zero.details["cp"], plain.details["cp"])
    np.testing.assert_array_equal(zero.spanwise[0].Cl, plain.spanwise[0].Cl)


#: Section incidence [deg] and Reynolds number [-] of each strip at a rate of
#: 0.01 rad/s. The rotation onset adds a small incidence and a small speed
#: ratio. Without it every strip has the free-stream 2 deg. The Reynolds
#: number is the chord Reynolds number of V_inf (1e6) with and without rates.
_ONSET_ALPHA = {
    "q": [2.007999971625292] * 4,
    "p": [1.9519985428337407, 1.9839998230183484, 2.015999864925851, 2.0479986486658035],
}
_ONSET_RE = {
    "q": [1000000.0] * 4,
    "p": [1000000.0] * 4,
}


@pytest.mark.parametrize("key", ["q", "p"])
def test_rate_onset_reaches_the_strip(key):
    """Pin the section incidence and Reynolds number of a rate solve.

    The rotation onset sets the incidence. Disabling the onset gives 2 deg
    on every strip, 0.4 % away from the pinned values. The strip Reynolds
    number stays the chord Reynolds number of V_inf (1e6): the local onset
    speed enters through the edge speeds, not through the Reynolds number.
    The pinned values are bit-identical at 1, 2, 4 and 12 BLAS threads, so
    the recording platform uses the round-off bound PIN_RTOL_RECORDED and
    another platform uses 1e-9.
    """
    grid = replace(GRID, n_panels=2, n_chord=20)
    r = _solve(_wing(ar=4), flow=replace(FLOW, **{key: 0.01}), settings=grid)
    assert r.converged, r.details["notes"]
    rows = r.details["strip_ibl"]
    tol = _pin_tolerance(PIN_RTOL_RECORDED, 1e-9)
    np.testing.assert_allclose([row["alpha"] for row in rows], _ONSET_ALPHA[key], rtol=tol, atol=tol)
    np.testing.assert_allclose([row["Re"] for row in rows], _ONSET_RE[key], rtol=tol)


#: Rate derivatives [s/rad] (per rad/s) of the viscous solve at step 0.01 rad/s,
#: from central differences of converged results: (rate, output) -> value. The
#: values changed when the solve got the moments of the strip profile-drag force
#: and the wake drag in the local stream of each strip (before: 0.16237,
#: -0.055897 and -0.044378).
_RATE_DERIVATIVES = {
    ("q", "CL"): 0.162447642108296,
    ("q", "Cm"): -0.055916970534281886,
    ("p", "Cl"): -0.044479962743562855,
}


@pytest.mark.parametrize("key,field", list(_RATE_DERIVATIVES))
def test_rate_derivative_is_pinned(key, field):
    """Pin the viscous rate derivative.

    The central difference is stable to about 1e-5 relative across steps of
    0.005 to 0.02 rad/s. On the recording platform the largest measured
    change across 1, 2, 4 and 12 BLAS threads is 7.8e-14 relative; the
    bound is PIN_RTOL_RATE_RECORDED (4e-13, five times that change).
    Another platform gets 1e-4 for its BLAS round-off.
    """
    grid = replace(GRID, n_panels=2, n_chord=20)
    step = 0.01
    plus, minus = replace(FLOW, **{key: step}), replace(FLOW, **{key: -step})
    inv = make_solver("panel3d")
    inviscid = (getattr(inv.solve(_wing(ar=4), plus, grid).totals, field)
                - getattr(inv.solve(_wing(ar=4), minus, grid).totals, field)) / (2 * step)
    a = _solve(_wing(ar=4), flow=plus, settings=grid)
    b = _solve(_wing(ar=4), flow=minus, settings=grid)
    assert a.converged and b.converged
    viscous = (getattr(a.totals, field) - getattr(b.totals, field)) / (2 * step)
    # The viscous derivative keeps the sign of the inviscid one.
    assert np.sign(viscous) == np.sign(inviscid)
    assert viscous == pytest.approx(_RATE_DERIVATIVES[(key, field)],
                                   rel=_pin_tolerance(PIN_RTOL_RATE_RECORDED, 1e-4), abs=0.0)
    # The profile drag changes little at a small rate.
    assert abs(a.totals.CDp - b.totals.CDp) < 5e-5


def test_squire_young_drag_uses_the_local_stream_speed():
    """The strip wake drag matches the unscaled layer when edge speeds scale by s.

    Squire and Young (1938, eq. 18). A section with edge speeds scaled by s
    and the Reynolds number of the local stream (Re_loc / s, the consistent
    layer) has the same layer as the unscaled section; its profile drag
    relative to the free-stream dynamic pressure is s^2 times the unscaled
    drag. The strip helper uses the local edge speed u / s, not u.
    """
    from ventorum.panel2d import coupling, vii
    from ventorum.viscous import strip_ibl

    coords = airfoil("0012", n_points=121, closed_te=True).repanel(n_panels=120).coords
    re_loc = 1e6
    base_sys = coupling.build_coupling_system(coords, 2.0)

    def run(sys_s, re, base_drag=False):
        setup = vii.CaseSetup(sys_s, re, 9.0, (1.0, 1.0), base_drag=base_drag)
        res = vii.newton_solve([setup], [vii.initial_state(setup)], tol=1e-10, max_iter=80)[0]
        assert res.converged
        out = vii.case_outputs(setup, res.state, res.ue)
        n = setup.n
        thw = res.state.x[n:, 0]
        uew = res.ue[n:]
        hw = res.state.x[n:, 1] / (uew * thw)
        return out, float(thw[-1]), float(hw[-1]), float(uew[-1]), float(sys_s.chord_ref)

    out0, _, _, _, _ = run(base_sys, re_loc)
    for s in (1.1, 0.9):
        sys_s = replace(base_sys, gamma_inv=base_sys.gamma_inv * s, q_inv=base_sys.q_inv * s)
        out, theta, H, ue, chord = run(sys_s, re_loc / s)
        np.testing.assert_allclose(out["xtr"], out0["xtr"], rtol=0.0, atol=1e-12)
        drag = strip_ibl._local_wake_drag(theta, H, ue, chord, s)
        assert drag == pytest.approx(s * s * out0["Cd"], rel=1e-12, abs=1e-15)

    # A blunt edge with the base drag of Hoerner (1965). The base relation is
    # local too, so the strip drag with its base part is s^2 times the 2D drag
    # of the unscaled layer (wake and base). The old rule fed the wake drag on
    # q_inf to the relation and was 0.86 % low at s = 1.1 and 1.24 % high at
    # s = 0.9.
    blunt_sys = coupling.build_coupling_system(airfoil("0012", n_points=121).repanel(n_panels=120).coords, 2.0)
    assert blunt_sys.te_gap > 0.0
    blunt0, theta0, H0, ue0, chord0 = run(blunt_sys, re_loc, base_drag=True)
    # The base part (2.5e-4 here) is not small against the wake drag.
    assert blunt0["Cd"] - strip_ibl._local_wake_drag(theta0, H0, ue0, chord0, 1.0) > 1e-4
    for s in (1.1, 0.9):
        sys_s = replace(blunt_sys, gamma_inv=blunt_sys.gamma_inv * s, q_inv=blunt_sys.q_inv * s)
        out, theta, H, ue, chord = run(sys_s, re_loc / s, base_drag=True)
        np.testing.assert_allclose(out["xtr"], blunt0["xtr"], rtol=0.0, atol=1e-12)
        drag = strip_ibl._strip_profile_drag(theta, H, ue, chord, s, sys_s.te_gap)
        assert drag == pytest.approx(s * s * blunt0["Cd"], rel=1e-12, abs=1e-15)
        assert strip_ibl._strip_profile_drag(theta, H, ue, chord, s, 0.0) == strip_ibl._local_wake_drag(
            theta, H, ue, chord, s)


#: Bound of the second difference C(+e) - 2 C(0) + C(-e) [-] of the V2 totals
#: at the body rate e = 1e-6 rad/s. A jump J of a coefficient at zero rate adds
#: 2 J to it. Measured on the AR 4 wing at 4 deg: at most 6e-14 with one rule;
#: with the old unrated rule 2.3e-4 (Cm), 5.2e-5 (CDp), 7.1e-5 (Cn) and 1.3e-7
#: (Cl) at 5 deg of sideslip.
_CONTINUITY_BOUND = 1e-10


@pytest.mark.parametrize("key,beta_deg", [("q", 0.0), ("r", 5.0)])
def test_profile_drag_rule_is_continuous_at_zero_rate(key, beta_deg):
    """V2 uses one profile-drag rule with and without body rates.

    The profile-drag force of each strip acts at its quarter chord along the
    local onset (the free stream without rates), and its moment about the
    reference point enters Cl, Cm and Cn. The Squire-Young wake of each strip
    recovers to its in-plane onset speed in both paths. A tiny rate thus
    moves each total by its smooth rate effect only: the second difference
    about zero rate is round-off. The old unrated path had no profile moment
    (a Cm jump of -1.17e-4 at 4 deg) and recovered the wake to V_inf (a CDp
    jump of +0.39 % and a Cn jump of +3.5e-5 at 5 deg of sideslip). The
    pitch rate keeps the half mesh and the yaw rate in sideslip keeps the
    full mesh on all three solves.
    """
    grid = replace(GRID, n_panels=2, n_chord=20)
    flow = replace(FLOW, alpha=np.radians(4.0), beta=np.radians(beta_deg))
    tiny = 1e-6
    zero, plus, minus = (_solve(_wing(ar=4), flow=replace(flow, **{key: rate}), settings=grid)
                         for rate in (0.0, tiny, -tiny))
    assert zero.converged and plus.converged and minus.converged
    for name in ("CL", "CDp", "Cl", "Cm", "Cn", "CY"):
        values = [getattr(r.totals, name) for r in (plus, zero, minus)]
        second = values[0] - 2.0 * values[1] + values[2]
        assert abs(second) < _CONTINUITY_BOUND, (name, values)


def test_lateral_profile_moment_notes_the_form_drag_double_count():
    """A V2 result with rates or a lateral profile moment states the possible double count.

    The pressure moments hold part of the profile drag as form drag, and the
    added profile-drag force holds all of it. The note goes to the notes and
    to the trust warnings of a result with body rates or in sideslip. A
    symmetric case has no note, also on a full mesh.
    """
    grid = replace(GRID, n_panels=2, n_chord=10)
    rated = _solve(_wing(ar=4), flow=replace(FLOW, r=0.01), settings=grid)
    slip = _solve(_wing(ar=4), flow=replace(FLOW, beta=np.radians(3.0)), settings=grid)
    plain = _solve(_wing(ar=4), settings=grid)
    full = _solve(_wing(ar=4), settings=replace(grid, use_symmetry=False))
    assert rated.converged and slip.converged and plain.converged and full.converged

    def double_count(texts):
        return [t for t in texts if "form drag" in t and "twice" in t and "Cn_r" in t]

    assert len(double_count(rated.details["notes"])) == 1
    assert double_count(rated.totals.trust.warnings) == double_count(rated.details["notes"])
    assert len(double_count(slip.details["notes"])) == 1
    assert double_count(slip.totals.trust.warnings) == double_count(slip.details["notes"])
    for result in (plain, full):
        assert not double_count(result.details["notes"])
        assert not double_count(result.totals.trust.warnings)


def test_rate_profile_drag_gives_v1_yaw_damping():
    """V2 includes the strip profile-drag force and moment with body rates.

    On the AR 4 closed NACA 0012 wing at 4 deg the yaw damping dCn/dr must
    have the sign of the V1 panel coupling (negative), not the opposite
    sign that the pressure moments alone give.
    """
    sharp = airfoil("0012", closed_te=True)
    wing = LiftingSurface(name="Wing", semi_span=2.0,
                          sections=[WingSection(y_frac=y, chord=1.0, shape=sharp) for y in (0, 1)])
    flow = FlightCondition(V_inf=1e6 * MU_SL, rho=1.0, alpha=np.radians(4.0))
    grid = SolverSettings(n_panels=2, n_chord=20, spacing="uniform", panel_backend="numba")
    step = 0.01
    plus, minus = replace(flow, r=step), replace(flow, r=-step)
    v1 = [solve_viscous(wing, f, grid, LinearAirfoil(a0=2 * np.pi, Cd0=0.0067), model="panel3d")
          for f in (plus, minus)]
    v2 = [_solve(wing, flow=f, settings=grid) for f in (plus, minus)]
    assert all(r.converged for r in (*v1, *v2))
    cnr_v1 = (v1[0].totals.Cn - v1[1].totals.Cn) / (2 * step)
    cnr_v2 = (v2[0].totals.Cn - v2[1].totals.Cn) / (2 * step)
    assert cnr_v1 < 0.0
    assert cnr_v2 < 0.0
    # V1 uses a constant Cd0; the V2 strip drag follows the local Reynolds
    # number, which moves its value by about 15 % on this wing.
    assert cnr_v2 == pytest.approx(cnr_v1, rel=0.20)


def test_v2_trust_sees_a_reverse_flow_strip(monkeypatch):
    """V2 passes the pressure Kutta reverse-flow cap to the trust evaluation."""
    from ventorum.panel3d import solver as psolver

    sharp = airfoil("0012", closed_te=True)
    wing = LiftingSurface(name="Wing", semi_span=2.0,
                          sections=[WingSection(y_frac=y, chord=1.0, shape=sharp) for y in (0, 1)])
    flow = FlightCondition(V_inf=1e6 * MU_SL, rho=1.0, alpha=np.radians(2.0))
    grid = SolverSettings(n_panels=2, n_chord=20, spacing="uniform", panel_backend="numba",
                          panel_kutta="pressure")
    plain = _solve(wing, flow=flow, settings=grid)
    assert plain.converged, plain.details["notes"]
    assert plain.totals.trust.rating == "LOW"
    assert plain.details["panel_result"].reverse_flow_strips == ()
    original = psolver._pressure_diagnostics

    def forced(edge, panel_cp, velocity):
        out = original(edge, panel_cp, velocity)
        out["reverse_flow_strips"] = (0,)
        out["trust_note"] = ("Pressure Kutta found reverse flow or stagnation on full-wake strips 0 "
                             "(zero-based). " + out["trust_note"])
        return out

    monkeypatch.setattr(psolver, "_pressure_diagnostics", forced)
    result = _solve(wing, flow=flow, settings=grid)
    assert result.converged, result.details["notes"]
    assert result.details["panel_result"].reverse_flow_strips == (0,)
    trust = result.totals.trust
    assert trust.rating == "UNRELIABLE"
    # One band lower than LOW, on the scale of the limits of LOW and MODERATE.
    assert trust.score == pytest.approx(plain.totals.trust.score * 0.40 / 0.65)
    assert trust.factors["pressure_kutta_reverse_flow"] == pytest.approx(plain.totals.trust.score - trust.score)
    assert any("reverse flow" in warning for warning in trust.warnings)


def test_v2_trust_receives_ground_clearance_and_local_speed(monkeypatch):
    """V2 passes the trailing-edge clearance and the largest onset speed to trust."""
    from ventorum.viscous import strip_ibl

    captured = {}
    original = strip_ibl.trust._evaluate_aerodynamic_trust_case

    def capture(**kwargs):
        captured.update(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(strip_ibl.trust, "_evaluate_aerodynamic_trust_case", capture)
    flow = replace(FLOW, h=0.5, q=0.01)
    grid = replace(GRID, n_panels=2, n_chord=10)
    result = _solve(_wing(ar=4), flow=flow, settings=grid)
    assert result.converged, result.details["notes"]
    assert "reverse_flow_strips" in captured
    assert captured["te_clearance"] is not None
    assert captured["local_speed_max"] > flow.V_inf


def test_ground_effect_accepts_a_vertical_fin_at_zero_pitch():
    """A section plane parallel to the ground has no ground line and is not refused.

    A wing with a vertical fin in ground effect at 0 deg incidence (a sweep
    through zero) must converge. The strip layer receives the ground
    through the 3D response. The ground line sets only the section wake
    direction (reported wake coordinates) and the swept-start clearance; a
    fin strip at 0 deg keeps the free-air wake direction.
    """
    sharp = airfoil("0012", closed_te=True)
    wing = LiftingSurface(name="Wing", semi_span=2.0,
                          sections=[WingSection(y_frac=y, chord=1.0, shape=sharp) for y in (0, 1)])
    fin = LiftingSurface(name="Fin", semi_span=0.8, position=np.array([0.0, 3.0, 0.0]),
                         dihedral=np.radians(90.0), is_symmetric=False,
                         sections=[WingSection(y_frac=y, chord=0.8, shape=sharp) for y in (0, 1)])
    aircraft = Aircraft(surfaces=[wing, fin])
    grid = SolverSettings(n_panels=2, n_chord=16, spacing="uniform", panel_backend="numba")
    free = _solve(aircraft, flow=FLOW, settings=grid)
    ground_two = _solve(aircraft, flow=replace(FLOW, h=1.0), settings=grid)
    ground_zero = _solve(aircraft, flow=replace(FLOW, h=1.0, alpha=0.0), settings=grid)
    assert free.converged and ground_two.converged and ground_zero.converged


def test_scope_and_inputs():
    assert _solve(flow=[]) == []
    with pytest.raises(ValueError, match="shape"):
        _solve(_wing(shape=None))
    with pytest.raises(ValueError, match="incompressible"):
        _solve(flow=replace(FLOW, mach=0.2))
    with pytest.raises(ValueError, match="panel_estimate_mesh_error"):
        _solve(settings=replace(GRID, panel_estimate_mesh_error=True))
    with pytest.raises(ValueError, match="decambering"):
        _solve(decambering="moment_only")
    with pytest.raises(ValueError, match="xtr"):
        _solve(xtr=(-0.1, 1))
    with pytest.raises(ValueError, match="ncrit"):
        _solve(ncrit=0)
    with pytest.raises(ValueError, match="panel3d"):
        solve_viscous(_wing(), FLOW, GRID, None, model="vlm", coupling="v2_strip_ibl")
    with pytest.raises(ValueError, match="coupling"):
        solve_viscous(_wing(), FLOW, GRID, None, model="panel3d", coupling="fixed")


def test_pressure_kutta_option_is_accepted():
    """The pressure Kutta condition now runs with the strip layers."""
    r = _solve(settings=replace(GRID, n_panels=2, n_chord=20, panel_kutta="pressure"))
    assert r.converged, r.details["notes"]
    assert r.details["panel_result"].kutta == "pressure"
    assert r.details["panel_result"].kutta_residual < 1e-8


def test_cpu_dispatch_reason_states_the_host_work():
    """The CPU choice names the host strip work, not a missing GPU coupling."""
    r = _solve(settings=replace(GRID, n_panels=2, n_chord=20))
    assert r.converged, r.details["notes"]
    reason = r.details["dispatch"]["reason"]
    assert "host" in reason and "strip layers" in reason
    assert "unavailable" not in reason


def test_auto_backend_reason_states_auto():
    """With panel_backend auto, V2 keeps the CPU and the reason names auto."""
    r = _solve(settings=replace(GRID, n_panels=2, n_chord=20, panel_backend="auto"))
    assert r.converged, r.details["notes"]
    dispatch = r.details["dispatch"]
    assert dispatch["device"] == "cpu"
    assert "panel_backend setting is auto" in dispatch["reason"]
    assert "panel_backend setting is numba" not in dispatch["reason"]


def test_strip_solver_markers_do_not_leak(monkeypatch):
    """The V2 markers on the panel solver are cleared when the solve ends."""
    from ventorum.viscous import strip_ibl

    seen = []
    original = strip_ibl._StripCoupling.prepare

    def capture(self, solver, *args, **kwargs):
        out = original(self, solver, *args, **kwargs)
        seen.append(solver)
        return out

    monkeypatch.setattr(strip_ibl._StripCoupling, "prepare", capture)
    r = _solve(_wing(ar=4), settings=replace(GRID, n_panels=2, n_chord=20))
    assert r.converged, r.details["notes"]
    assert seen
    solver = seen[-1]
    assert not solver._v2_strip_layers


@pytest.mark.parametrize("height", [None, 0.5])
def test_pressure_kutta_inviscid_limit(monkeypatch, height):
    """Zero transpiration gives the steady pressure Kutta solution to round-off.

    The strip operator uses the same wake response, edge fit and Kutta
    iteration as the steady 3D panel solver, so the doublets, the wake
    strengths and the pressure agree at the round-off level. The ground
    case adds the image panels of the body and the wake.
    """
    wing = _wing(ar=4)
    grid = replace(GRID, n_panels=2, n_chord=20, panel_kutta="pressure")
    flow = replace(FLOW, h=height)
    r, (operator, _) = _captured_operator(monkeypatch, flow, grid, wing)
    assert r.converged, r.details["notes"]
    inv = make_solver("panel3d").solve(wing, flow, grid)
    panel = inv.details["panel_result"]
    res = operator.result(flow, np.zeros(operator.response.shape[0]))
    assert res.kutta == "pressure" and panel.kutta == "pressure"
    np.testing.assert_allclose(res.cp, panel.cp, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(res.mu_w, panel.mu_w, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(res.mu, panel.mu, rtol=1e-13, atol=1e-14)
    assert res.CL == pytest.approx(inv.totals.CL, rel=1e-13, abs=1e-15)
    assert res.Cm == pytest.approx(inv.totals.Cm, rel=1e-13, abs=1e-15)
    assert res.CDi_trefftz == pytest.approx(inv.totals.CDi, rel=1e-13, abs=1e-15)


@pytest.mark.parametrize("deg", [0.0, 4.0, 8.0])
def test_pressure_kutta_cambered_wing(deg):
    """The pressure Kutta gives a small load change on a cambered wing.

    Measured with the default grid (AR 4, 2 spanwise and 20 chordwise
    panels, NACA 2412): the pressure condition removes the trailing-edge
    pressure jump of the Morino condition (3.1e-3 to 1.9e-2) and changes
    CL by up to 5.3e-3, Cm by up to 2.9e-3 and CDp by up to 2.8e-5. The
    bounds below keep a margin of at least 3 over those measured changes.
    """
    flow = replace(FLOW, alpha=np.radians(deg))
    wing = _wing(ar=4, shape=airfoil("2412", closed_te=True))
    grid = replace(GRID, n_panels=2, n_chord=20)
    morino = _solve(wing, flow=flow, settings=grid)
    pressure = _solve(wing, flow=flow, settings=replace(grid, panel_kutta="pressure"))
    assert morino.converged and pressure.converged
    assert abs(pressure.totals.CL - morino.totals.CL) < 0.02
    assert abs(pressure.totals.CDp - morino.totals.CDp) < 4e-4
    assert abs(pressure.totals.Cm - morino.totals.Cm) < 0.01
    assert abs(pressure.details["panel_result"].kutta_residual) < 1e-8
    assert abs(morino.details["panel_result"].kutta_residual) > 1e-6


def test_outer_test_counts_the_kutta_residual(monkeypatch):
    """The outer convergence test includes the pressure Kutta residual.

    Report a Kutta residual above the outer tolerance after every exact
    Kutta solve. The strip residuals alone fall below the tolerance, so the
    iteration must not declare convergence. Without the Kutta term in the
    convergence test it does.
    """
    from ventorum.viscous import strip_panel

    original = strip_panel.solve_pressure_kutta

    def reported(*args, **kwargs):
        return replace(original(*args, **kwargs), residual=1e-3)

    monkeypatch.setattr(strip_panel, "solve_pressure_kutta", reported)
    grid = replace(GRID, n_panels=2, n_chord=20, panel_kutta="pressure")
    r = _solve(_wing(ar=4), settings=grid, max_iter=15)
    assert not r.converged
    assert r.residual_history[-1] >= 1e-3
    assert r.details["panel_result"].kutta_residual >= 1e-3


@pytest.mark.parametrize("extra", [{"h": 0.5}, {"q": 0.01}, {"p": 0.01}, {"beta": np.radians(5.0)}])
def test_pressure_kutta_converges_with_layers(extra):
    """The coupled strip and Kutta iteration closes in the stage 1 and 2 cases."""
    grid = GRID if "beta" not in extra else replace(GRID, use_symmetry=False)
    r = _solve(_wing(ar=4), flow=replace(FLOW, **extra), settings=replace(grid, n_panels=2, n_chord=20,
                                                                        panel_kutta="pressure"))
    assert r.converged, r.details["notes"]
    assert r.details["panel_result"].kutta_residual < 1e-8
    for row in r.details["strip_ibl"]:
        assert row["converged"] and row["wake_join"]


def test_v1_is_default():
    grid = replace(GRID, n_chord=10)
    args = _wing(), FLOW, grid, LinearAirfoil()
    a = solve_viscous(*args, model="panel3d")
    b = solve_viscous(*args, model="panel3d", coupling="v1")
    assert a.converged and b.converged
    assert a.totals.CD_total == b.totals.CD_total
    np.testing.assert_array_equal(a.details["cp"], b.details["cp"])


@pytest.mark.slow
@pytest.mark.parametrize("xtr", [(1.0, 1.0), (0.05, 0.10)])
def test_rectangular_limit(xtr):
    """Compare the first strip off the centreline with an independent 2D solve."""
    ref = viscous.solve_viscous(SHARP, FLOW.alpha_deg, 1e6, xtr=xtr)
    assert ref.converged, ref.reason
    wing = _wing(ar=40)
    grid = replace(GRID, n_panels=8, n_chord=80)
    r = _solve(wing, settings=grid, xtr=xtr)
    assert r.converged, r.details["notes"]
    sw = r.spanwise[0]
    k = len(sw.y) // 2
    assert abs(sw.Cl[k] - ref.Cl) < 0.01
    inv = make_solver("panel3d").solve(wing, FLOW, grid)
    delta = sw.Cl[k] - inv.spanwise[0].Cl[k]
    delta_ref = ref.Cl - solve_inviscid(SHARP, FLOW.alpha_deg).Cl_pressure
    assert delta_ref < 0
    assert delta == pytest.approx(delta_ref, rel=0.15, abs=1e-14)
    assert abs(sw.Cm_section[k] - ref.Cm) < 0.0075
    assert abs(sw.Cd_profile[k] - ref.Cd) < 0.0015
    np.testing.assert_allclose(r.details["x_transition"][k], ref.x_transition, rtol=0, atol=0.08)


def test_feedback_and_loads():
    wing = _wing()
    r = _solve(wing, ncrit=8.0)
    assert r.converged, r.details["notes"]
    inv = make_solver("panel3d").solve(wing, FLOW, GRID)
    d, t = r.details, r.totals
    assert r.residual_history[-1] < 1e-6
    assert r.iterations > 1
    assert d["coupling"] == "v2_strip_ibl"
    panel = d["panel_result"]
    assert np.max(abs(d["cp"] - inv.details["cp"])) > 1e-4
    assert np.max(abs(panel.sigma - inv.details["panel_result"].sigma)) > 1e-5
    assert (t.CL, t.CDi) == (panel.CL, panel.CDi_trefftz)
    # The strip profile-drag force acts along the free stream at the strip
    # quarter chords, 0.25 m aft of the moment reference point (the origin),
    # and adds its moment to the pressure moment: -0.25 sin(alpha) CDp / c_ref.
    assert t.Cm - panel.Cm == pytest.approx(-0.25 * np.sin(FLOW.alpha) * t.CDp, rel=1e-12)
    assert abs(t.CDi - inv.totals.CDi) > 1e-7
    assert t.CD_total == t.CDi + t.CDp
    assert 0 < d["CD_friction"] < t.CDp
    assert t.CDp == pytest.approx(d["strip_area"] @ r.spanwise[0].Cd_profile / 8.0)
    assert d["separated"].shape == (6, 2)
    assert d["x_transition"].shape == (6, 2)
    np.testing.assert_array_equal(d["x_transition"], d["x_transition"][::-1])
    assert len(d["strip_ibl"]) == 6
    for i, row in enumerate(d["strip_ibl"]):
        assert row["residual"] < 1e-6
        assert row["wake_join"] and row["converged"]
        assert row["Cl"] == r.spanwise[0].Cl[i]
        assert row["Cm"] == r.spanwise[0].Cm_section[i]
        assert abs(row["flux_error"]) < 1e-6
        assert np.nanmax(row["Cf"]) > 0
        wake = row["wake"]
        cd = 2 * wake["theta"][-1] * wake["ue"][-1] ** ((wake["H"][-1] + 5) / 2)
        assert cd == pytest.approx(r.spanwise[0].Cd_profile[i], rel=1e-12)
    assert any("spanwise" in note for note in d["notes"])


def test_panel_option_spelling_and_section_inputs():
    """The panel factory accepts either case for a backend and Kutta rule."""
    r = _solve(settings=replace(GRID, panel_backend="Numba", panel_kutta="Morino"), xtr=(0.1, 0.1))
    assert r.converged and r.details["device"] == "cpu"
    for row in r.details["strip_ibl"]:
        assert row["Re"] == pytest.approx(1e6)
        assert row["wake"]["ue"][0] == pytest.approx(row["ue"][0], rel=1e-12, abs=1e-14)
        assert row["wake"]["ue"][0] == pytest.approx(row["ue"][-1], rel=1e-12, abs=1e-14)
        assert row["wake"]["theta"][0] == pytest.approx(row["theta"][0] + row["theta"][-1], rel=1e-6)
        assert abs(row["momentum_error"]) < 1e-6


def test_ambiguous_strip_map():
    from ventorum.viscous import strip_ibl
    from ventorum.panel3d.mesh import mesh_lifting_surface
    from ventorum.panel3d.solver import PanelSolver

    mesh = mesh_lifting_surface(_wing(), SHARP.coords, n_chord=6, n_span=2, half=True)
    with pytest.raises(ValueError, match="one skin row"):
        strip_ibl._sections(PanelSolver(mesh), [], None, [], [])


def test_blunt_section_cut():
    """Check the actual polygon even when the input profiles were sharp."""
    from ventorum.viscous import strip_ibl

    nodes = airfoil("0012", closed_te=False).coords
    lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    ids = np.arange(len(lengths) + 3)
    row = strip_ibl._Strip(ids, nodes, np.eye(3)[[0, 2]], 1., lengths,
                           np.array([0., 0.1, 0.5, 1.]), np.ones(len(ids)))
    row.bind(np.zeros((len(ids), len(ids))))
    assert not row.layout.sharp[0]
    assert row.te_gap == pytest.approx(np.hypot(*(nodes[0] - nodes[-1])), rel=1e-12)
    # The layer source order is the layout order: skin, gap, wake.
    assert row.gamma_src.shape[1] == row.layout.n_panels + len(row.wake_s) - 1
    assert row.q_src.shape == (len(row.wake_s) - 1, row.gamma_src.shape[1])
    sigma = np.arange(row.gamma_src.shape[1], dtype=float)
    assert row.without_gap(sigma).shape == (len(ids),)
    # A sharp section has no gap column.
    sharp = airfoil("0012", closed_te=True).coords
    lengths = np.linalg.norm(np.diff(sharp, axis=0), axis=1)
    ids = np.arange(len(lengths) + 3)
    row = strip_ibl._Strip(ids, sharp, np.eye(3)[[0, 2]], 1., lengths,
                           np.array([0., 0.1, 0.5, 1.]), np.ones(len(ids)))
    row.bind(np.zeros((len(ids), len(ids))))
    assert row.layout.sharp[0] and row.te_gap == 0.0
    np.testing.assert_array_equal(row.without_gap(sigma), sigma)


def test_sharp_layout_has_no_te_gap():
    """A section that the layout calls sharp has no base, even with a tiny gap."""
    from ventorum.viscous import strip_ibl

    nodes = SHARP.coords.copy()
    nodes[0] = nodes[-1] + np.array([1e-5, 1e-5])
    lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    ids = np.arange(len(lengths) + 3)
    row = strip_ibl._Strip(ids, nodes, np.eye(3)[[0, 2]], 1., lengths,
                          np.array([0., 0.1, 0.5, 1.]), np.ones(len(ids)))
    row.bind(np.zeros((len(ids), len(ids))))
    assert row.layout.sharp[0]
    # The 2D coupling forces zero for a sharp layout (see panel_layout).
    assert row.te_gap == 0.0
    assert strip_ibl._te_gap(row.section) > 0.0


@pytest.mark.parametrize("ground", [False, True])
def test_section_wake_ignores_the_rates(ground):
    """The section wake follows the body x axis in free air and the free stream in ground effect.

    The panel solver puts the wake sources there with and without body rates.
    Regression: in free air the smallest rate turned the reported wake to the
    local onset.
    """
    from ventorum.aero.system import freestream_direction
    from ventorum.viscous import strip_ibl

    section = SHARP.coords
    lengths = np.linalg.norm(np.diff(section, axis=0), axis=1)
    ids = np.arange(len(lengths) + 3)
    row = strip_ibl._Strip(ids, section, np.eye(3)[[0, 2]], 1., lengths,
                          np.array([0., 0.1, 0.5, 1.]), np.ones(len(ids)), origin=np.zeros(3))
    row.bind(np.zeros((len(ids), len(ids))))
    if ground:
        row.set_ground((np.array([0., 0., 1.]), -0.5))
    # A rotated onset, as a rate gives it: it must not turn the steady wake.
    row.onset_ratio = np.array([1.0, 0.0, 0.3])
    flow = replace(FLOW, p=0.5)
    setup = row.setup(np.zeros(len(ids)), np.zeros(len(ids)), flow, 9., (1., 1.))
    step = setup.sys.wake_nodes[1] - setup.sys.wake_nodes[0]
    step /= np.linalg.norm(step)
    want = row.axes @ freestream_direction(flow.alpha, flow.beta) if ground else row.axes[:, 0]
    np.testing.assert_allclose(step, want / np.linalg.norm(want), atol=1e-14)


def test_twisted_wake_flux(monkeypatch):
    """The streamwise wake carries the same strip width as the skin sources."""
    from ventorum.viscous import strip_ibl

    sections = strip_ibl._sections
    ratios = []

    def inspect(solver, maps, lattice, strips, widths):
        rows, tangent, distance = sections(solver, maps, lattice, strips, widths)
        wake = solver.wake
        for row, width in zip(rows, widths):
            k = np.flatnonzero(wake.wake_up == row.ids[0]).item()
            edge = wake.p_right[k] - wake.p_left[k]
            area = np.diff(distance[k]) * np.linalg.norm(edge[1:])
            ratios.extend(area * row.scale[len(row.length):] / (width * np.diff(distance[k])))
        right = wake.p_right[0].copy()
        try:
            wake.p_right[0] = wake.p_left[0]
            with pytest.raises(ValueError, match="wake width"):
                sections(solver, maps, lattice, strips, widths)
        finally:
            wake.p_right[0] = right
        return rows, tangent, distance

    monkeypatch.setattr(strip_ibl, "_sections", inspect)
    wing = _wing()
    wing = replace(wing, sections=[wing.sections[0], replace(wing.sections[1], twist=0.05)])
    _solve(wing, max_iter=1)
    assert ratios
    np.testing.assert_allclose(ratios, 1.0, rtol=1e-12, atol=1e-14)


def test_release_response_after_solve(monkeypatch):
    """Release the dense interaction even if a strip fails to converge."""
    from ventorum.viscous import strip_ibl

    solver = make_solver("panel3d")
    monkeypatch.setattr(strip_ibl, "make_solver", lambda name: solver)
    _solve(max_iter=1)
    assert solver._viscous_coupling.operator is None


@pytest.mark.slow
def test_full_span_and_sweep():
    trip = (0.1, 0.1)
    a, b = _solve(flow=[FLOW, replace(FLOW, alpha=-FLOW.alpha)], xtr=trip, settings=replace(GRID, panel_backend="numba"))
    assert a.converged and b.converged
    assert a.totals.CL == pytest.approx(-b.totals.CL, abs=1e-5)
    assert a.totals.CDp == pytest.approx(b.totals.CDp, abs=1e-6)
    assert a.details["device"] == "cpu" and a.details["precision"] == "float64"
    assert "numba" in a.details["dispatch"]["reason"]
    assert a.details["dispatch"]["factorization_count"] == 1
    np.testing.assert_allclose(a.details["x_transition"], 0.1, atol=1e-6)
    full = _solve(settings=replace(GRID, use_symmetry=False, panel_backend="numpy"), xtr=trip)
    assert full.converged and not full.symmetry_used
    np.testing.assert_allclose(full.spanwise[0].Cl, a.spanwise[0].Cl, rtol=0, atol=1e-5)
    np.testing.assert_allclose(full.spanwise[0].Cd_profile, a.spanwise[0].Cd_profile, rtol=0, atol=1e-6)


@pytest.mark.slow
def test_refinement_and_scale():
    """Change the chord and span counts independently at fixed aspect ratio."""
    kw = dict(flow=replace(FLOW, alpha=np.radians(4.0)), xtr=(0.05, 0.05))
    a, b, c = [_solve(settings=replace(GRID, n_panels=n, n_chord=m), **kw)
               for n, m in ((6, 40), (6, 64), (12, 64))]
    for r in (a, b, c):
        assert r.converged, r.details["notes"]
    for r, s in ((a, b), (b, c)):
        assert abs(r.totals.CL - s.totals.CL) < 0.04
        assert abs(r.totals.CDp - s.totals.CDp) < 0.002
        assert abs(r.totals.Cm - s.totals.Cm) < 0.01
    scaled = _solve(_wing(chord=2), replace(kw["flow"], rho=0.5), replace(GRID, n_panels=6), xtr=kw["xtr"])
    assert scaled.converged
    assert a.totals.CDp == pytest.approx(scaled.totals.CDp, abs=1e-7)


def test_iteration_limit():
    r = _solve(max_iter=1, relaxation=0.5)
    assert not r.converged
    assert r.totals.trust.rating == "UNRELIABLE"
    assert not np.isfinite(r.totals.CD_total)
    assert np.isnan([r.totals.CL, r.totals.Cm, r.totals.e]).all()
    assert np.isfinite(r.details["panel_result"].CL)
    assert any("converge" in note for note in r.details["notes"])


def test_rejected_source_step(monkeypatch):
    """An invalid trial must not overwrite the accepted section states."""
    from ventorum.viscous import strip_ibl

    solve = strip_ibl._solve_layer
    trials = []

    def reject_once(setup, previous, tol, max_iter):
        if previous is not None and not trials:
            trials.append(previous[1])
            return strip_ibl.vii.NewtonResult(None, None, False, 0, np.inf, "Rejected trial")
        if len(trials) == 1 and previous is not None and previous[1] is trials[0]:
            trials.append(previous[1])
        return solve(setup, previous, tol, max_iter)

    monkeypatch.setattr(strip_ibl, "_solve_layer", reject_once)
    r = _solve(ncrit=8.0)
    assert r.converged and len(trials) == 2
    assert r.residual_history[-1] < 1e-6
    assert r.details["source_backtracks"] == 1


def test_failed_join(monkeypatch):
    from ventorum.viscous import strip_ibl

    original = strip_ibl._wake_join
    failed = []

    def fail_first(setup, result):
        if not failed:
            failed.append(setup)
        return setup is not failed[0] and original(setup, result)

    monkeypatch.setattr(strip_ibl, "_wake_join", fail_first)
    r = _solve()
    assert not r.converged
    assert r.totals.trust.rating == "UNRELIABLE"
    assert not np.isfinite(r.totals.CDp)
    assert np.isnan([r.totals.CL, r.totals.Cm]).all()
    assert sum(not row["wake_join"] for row in r.details["strip_ibl"]) == 2
    assert any("wake join" in note for note in r.details["notes"])


def test_fixed_outer_field_and_source_balance():
    """Verify the strip law before the first wing update, including stagnation."""
    from ventorum.panel2d import vii
    from ventorum.viscous import strip_ibl

    nodes = SHARP.coords[::4]
    lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    n = len(lengths)
    ids = np.arange(n + 3)
    wake = np.array([0., 0.01, 0.1, 1.])
    row = strip_ibl._Strip(ids, nodes, np.eye(3)[[0, 2]], 1., lengths, wake, np.ones(len(ids)))
    row.bind(np.zeros((len(ids), len(ids))))
    s = np.r_[0., np.cumsum(lengths)]
    mid = 0.5 * (s[1:] + s[:-1])
    k = n // 2
    field = np.r_[mid[k] - mid, np.ones(3)]
    setup = row.setup(field, np.ones_like(field), FLOW, 9., (1., 1.))
    np.testing.assert_allclose(setup.sys.gamma_inv[1:-1], mid[k] - s[1:-1], atol=1e-14)
    state = vii.CaseState(np.zeros((setup.n_st, 3)), k)
    defects = np.abs(s - mid[k])
    combined = defects[0] + defects[-1]
    mass = np.r_[defects, combined + wake]
    sources = vii._source_matrix(setup, state) @ mass
    np.testing.assert_allclose(sources, 1., atol=1e-12, rtol=1e-12)
    assert np.r_[lengths, np.diff(wake)] @ sources == pytest.approx(mass[-1], abs=1e-12)
    # The signed projection needs one crossing. A second reversal fails.
    setup.sys.gamma_inv[2] = -1
    assert not strip_ibl._solve_layer(setup, None, 1e-6, 50).converged


@pytest.mark.slow
def test_coarse_free_transition():
    """Resolve the lower layer before transition at 4 deg on a coarse wing."""
    r = _solve(flow=replace(FLOW, alpha=np.radians(4.0)), settings=replace(GRID, n_panels=6, n_chord=48))
    assert r.converged, r.details["notes"]
    assert r.residual_history[-1] < 1e-6
    assert all(row["wake_join"] for row in r.details["strip_ibl"])


@pytest.mark.slow
def test_swept_convergence():
    wing = replace(_wing(), sweep_le=np.radians(15.0))
    r = _solve(wing, settings=replace(GRID, n_panels=6, n_chord=48))
    assert r.converged, r.details["notes"]
    assert r.residual_history[-1] < 1e-6
    assert np.isfinite([r.totals.CL, r.totals.Cm, r.totals.CDp]).all()
    assert all(row["wake_join"] for row in r.details["strip_ibl"])


@pytest.mark.parametrize("upper, lower, closed, open_tail", [
    ([1, 0, 1], [1, 1, 1], False, False),
    ([1, -1, 0, 1], [1, 1], True, False),
    ([1, 1], [1, -1, 1, 0], True, False),
    ([1, 1, -1], [1, 1], False, True),
    ([1, 1], [-1, -1, 0], False, True),
    ([1, -1, 1, -1, 0], [1, 1], True, True),
    ([1, -1, 1], [1, -1], True, True),
])
def test_strip_separation(upper, lower, closed, open_tail):
    """Check recovery in flow order on each side. Ignore the dropped node."""
    from types import SimpleNamespace

    from ventorum.viscous import strip_ibl

    cf = np.r_[upper[::-1], -1., lower]
    setup = SimpleNamespace(n=len(cf))
    state = strip_ibl.vii.CaseState(np.zeros((len(cf), 3)), i_s=len(upper), drop=len(upper))
    assert strip_ibl._strip_separation(setup, state, cf) == (closed, open_tail)


def test_separation_cap():
    """Apply one viscous penalty even when both sides have open separation."""
    from ventorum.core import trust
    from ventorum.core.datatypes import IntegratedResult, TrustScore
    from ventorum.viscous import strip_ibl

    score = TrustScore(score=1.0, rating="HIGH", factors={"error_model": 0.0})
    totals = IntegratedResult(CL=0.3, CDi=0.01, CD_total=0.02, trust=score)
    strip_ibl._separation_trust(totals, np.array([[False, False]]))
    assert totals.trust.score == 1.0
    strip_ibl._separation_trust(totals, np.array([[True, True], [False, True]]))
    assert totals.trust.score == 1.0 - trust.POST_STALL_BRANCH_PENALTY
    assert totals.trust.rating == "MODERATE"
    assert totals.trust.factors["strip_separation"] == trust.POST_STALL_BRANCH_PENALTY
    assert totals.trust.uncertainty_CL == trust.uncertainty_bands(0.3, 0.01, 0.02, totals.trust.score)[0]
    totals.trust = replace(score, score=0.25, rating="UNRELIABLE")
    strip_ibl._separation_trust(totals, np.array([[True, False]]))
    assert totals.trust.score <= 0.25
    assert totals.trust.rating == "UNRELIABLE"


@pytest.mark.slow
def test_separation_reaches_wing_trust(monkeypatch):
    """Open separation changes trust and keeps the converged loads."""
    from ventorum.core import trust
    from ventorum.viscous import strip_ibl

    reference = _solve(ncrit=8.)
    assert reference.converged
    assert "strip_separation" not in reference.totals.trust.factors
    report = strip_ibl._diagnostics

    def separated(*args):
        row = report(*args)
        # The first node is the upper trailing edge. Change only the report.
        row["Cf"] = np.abs(row["Cf"])
        row["Cf"][0] = -0.001
        row["separation_flags"] = (True, False)
        return row

    monkeypatch.setattr(strip_ibl, "_diagnostics", separated)
    r = _solve(ncrit=8.)
    assert r.converged
    assert r.totals.trust.factors["strip_separation"] == trust.POST_STALL_BRANCH_PENALTY
    assert r.totals.trust.factors["post_stall_branch"] == 0
    assert any("negative skin friction" in note for note in r.totals.trust.warnings)
    assert any("open separation" in note for note in r.details["notes"])
    assert not any("closed separation bubble" in note for note in r.details["notes"])
    assert replace(r.totals, trust=None) == replace(reference.totals, trust=None)
    for key in ("cp", "cd_profile", "x_transition", "CD_friction"):
        np.testing.assert_array_equal(r.details[key], reference.details[key])
    for key in ("Cl", "Cm_section", "Cd_profile"):
        np.testing.assert_array_equal(getattr(r.spanwise[0], key), getattr(reference.spanwise[0], key))


def test_wake_source_and_aitken(monkeypatch):
    """A wake-only defect split between the local and outer response needs Aitken."""
    from types import SimpleNamespace

    from ventorum.viscous import strip_ibl

    # Only the last wake interval has a defect change. Couple its
    # induced speed back to the layer with a known linear response.
    # The local Newton block holds half of the unit self-influence.
    # The outer iteration must supply the other half.
    nodes = SHARP.coords[::4]
    lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    ids = np.arange(len(lengths) + 3)
    row = strip_ibl._Strip(ids, nodes, np.eye(3)[[0, 2]], 1., lengths, np.array([0., 0.1, 0.5, 1.]), np.ones(len(ids)))
    row.bind(0.5 * np.eye(len(ids)))
    panel = SimpleNamespace(baseline=lambda condition: np.zeros(len(ids)), response=np.eye(len(ids)))
    fields = []

    def layer(setup, previous, tol, max_iter):
        # Solve q = q_inv + k sigma with the local law sigma = 1 - 2 q.
        fields.append(setup.sys.q_inv[-1])
        k = setup.sys.q_src[-1, -1]
        sigma = (1 - 2 * fields[-1]) / (1 + 2 * k)
        state = strip_ibl.vii.CaseState(np.zeros((setup.n_st, 3)), setup.n // 2)
        state.x[-1, 1] = sigma * setup.sys.wake_len[-1]
        return strip_ibl.vii.NewtonResult(state, np.ones(setup.n_st), True, 1, 0., "")

    monkeypatch.setattr(strip_ibl, "_solve_layer", layer)
    monkeypatch.setattr(strip_ibl.vii, "host_edge", lambda setup, state: (None, None, state.x[:, 1]))
    monkeypatch.setattr(strip_ibl.vii, "_residual_at_one", lambda setup, state: 0.)
    monkeypatch.setattr(strip_ibl.vii, "_update_structure", lambda setup, state: False)
    source, _, _, history, _ = strip_ibl._iterate([row], panel, FLOW, 9., (1., 1.), 1e-6, 3, 0.75)
    # The outer map has slope -1/2. Aitken gives the exact step 2/3
    # on the second update, so the third sweep reaches 1/3.
    np.testing.assert_allclose(fields, [0., 0.1875, 1 / 6], rtol=1e-12, atol=1e-14)
    assert history[-1] < 1e-6
    assert source[-1] == pytest.approx(1 / 3)


def test_signed_velocity_filter():
    """Check linear precision and decay of the smoothing error in arc length."""
    from ventorum.viscous import strip_ibl

    errors = []
    for n in (32, 64, 128):
        length = np.diff(np.linspace(0., 1., n + 1)**1.5)
        s = np.cumsum(length) - 0.5 * length
        f = strip_ibl._smooth_centres(length)
        np.testing.assert_allclose(f @ (s - 0.4), s - 0.4, rtol=1e-12, atol=1e-14)
        error = f @ s**2 - s**2
        np.testing.assert_allclose(error[1:-1], np.diff(s)[1:] * np.diff(s)[:-1] / 2, rtol=1e-12, atol=1e-14)
        errors.append(max(abs(error)))
    assert errors[2] < 0.27 * errors[1] < 0.27**2 * errors[0]
    f = strip_ibl._smooth_centres(np.ones(10))
    np.testing.assert_allclose((f @ (-1.)**np.arange(10))[1:-1], 0., atol=1e-14)


def test_subpanel_sources_and_wall_jump():
    """Integrate the interval sources and check the mean at each source jump."""
    from ventorum.viscous import strip_ibl

    nodes = SHARP.coords[::8]
    length = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    ids = np.arange(len(length) + 3)
    row = strip_ibl._Strip(ids, nodes, np.eye(3)[[0, 2]], 1., length, np.array([0., 0.1, 0.5, 1.]), np.ones(len(ids)))
    row.bind(np.zeros((len(ids), len(ids))), subdivisions=4)
    np.testing.assert_allclose(row.section[::4], nodes, rtol=1e-12, atol=1e-14)
    sigma = np.arange(len(row.length) + 3, dtype=float) / 10
    applied = row.sources(sigma)
    expected = np.r_[sigma[:-3].reshape(-1, 4).mean(axis=1), sigma[-3:]]
    np.testing.assert_allclose(applied, expected, rtol=1e-12, atol=1e-14)
    assert length @ applied[:-3] == pytest.approx(row.length @ sigma[:-3], rel=1e-12)
    gamma = row.gamma_src @ sigma
    np.testing.assert_allclose(gamma[1:-1], np.diff(sigma[:-3]) / (2 * np.pi), rtol=1e-12, atol=1e-14)
    assert gamma[0] == gamma[-1] == 0
    # The local Newton law and the complete panel update must use the
    # same area factors and the same coarse source on each panel.
    response = np.sin(np.outer(ids, ids))
    scale = np.linspace(0.5, 1.5, len(ids))
    other = strip_ibl._Strip(ids, nodes, row.axes, 1., length, row.wake_s, scale)
    other.bind(response, subdivisions=4)
    panel_field = response @ (scale * expected)
    np.testing.assert_allclose(other.gamma_src @ sigma, row.nodes @ panel_field[:-3] + gamma, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(other.q_src @ sigma, panel_field[-3:], rtol=1e-12, atol=1e-13)


@pytest.mark.slow
def test_coarse_nose_and_wake_balance():
    """Check the coarse skin grid at the speed of 30 m/s."""
    r = _solve(flow=FlightCondition(V_inf=30., rho=1.225, alpha=np.radians(4.0)),
               settings=replace(GRID, n_panels=6, n_chord=12))
    assert r.converged, r.details["notes"]
    for row in r.details["strip_ibl"]:
        assert len(row["coordinates"]) > 2 * 12 + 1
        assert row["wake_join"] and abs(row["flux_error"]) < 1e-6
