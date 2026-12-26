# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Strips of one width where the ends of surfaces meet.

The automatic spacing makes narrow strips at a free tip. Where another
surface starts at that tip there is no free edge, so the surface gets no
narrow strips there, and all the ends at one joint get the same strip width.
The checks:

* the spacing family contains the named rules, and the width of its end
  strip follows its angle,
* at each joint the strips have one width: straight, swept, tapered and
  dihedral wings in parts, winglets, a T-tail and twin fins,
* an explicit spacing, a single surface, surfaces that do not meet and the
  closed surfaces of the 3D panel method keep their strips bit for bit,
* a wing in parts converges to the wing in one surface,
* the planform gradients follow the strips of a joint.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.geometry import discretization as D
from ventorum.geometry import lattice as L
from ventorum.geometry.deformation import undeformed_nodes
from ventorum.geometry.lattice import build_lattice
from ventorum.geometry.mesh_convergence import _level_key

HALF_PI = 0.5 * math.pi


def _surface(name, semi_span, position=(0.0, 0.0, 0.0), symmetric=True, root=1.0, tip=1.0, **kw):
    return vt.LiftingSurface(name=name, semi_span=semi_span, position=np.array(position, dtype=float),
                             is_symmetric=symmetric, sections=[vt.WingSection(0.0, root), vt.WingSection(1.0, tip)], **kw)


def _pair(surface):
    return [surface, surface.mirrored()]


def _aircraft(surfaces):
    return vt.Aircraft(surfaces=surfaces, S_ref=6.0, b_ref=6.0, c_ref=1.0, ref_point=np.array([0.3, 0.0, 0.0]))


def _wing_in_parts(sweep=0.0, dihedral=0.0, root=1.0, tip=1.0, inner=1.5, **kw):
    """Return a wing of semi-span 3 m in three parts. The outer parts can have dihedral [deg]."""
    slope, middle = math.radians(sweep), root + inner / 3.0 * (tip - root)
    outer = _surface("outer", 3.0 - inner, (inner * math.tan(slope), inner, 0.0), False, middle, tip,
                     sweep_le=slope, dihedral=math.radians(dihedral))
    return _aircraft([_surface("inner", inner, root=root, tip=middle, sweep_le=slope, **kw), *_pair(outer)])


def _winglets(height=0.45, **kw):
    winglet = _surface("winglet", height, (0.0, 3.0, 0.0), False, 1.0, 0.6, dihedral=HALF_PI, **kw)
    return _aircraft([_surface("wing", 3.0), *_pair(winglet)])


def _projected_winglets():
    """Return winglets with section heights: the semi-span is then the y extent."""
    winglet = vt.LiftingSurface(name="winglet", semi_span=0.3, position=np.array([0.0, 3.0, 0.0]), is_symmetric=False,
                                sections=[vt.WingSection(0.0, 1.0, z_le=0.0), vt.WingSection(1.0, 0.6, z_le=0.5)])
    return _aircraft([_surface("wing", 3.0), *_pair(winglet)])


def _t_tail(sweep=0.0):
    fin = _surface("fin", 1.5, symmetric=False, tip=0.8, sweep_le=math.radians(20.0), dihedral=HALF_PI)
    top = (1.5 * math.tan(math.radians(20.0)), 0.0, 1.5)
    return _aircraft([fin, _surface("tail", 1.6, top, root=0.8, tip=0.6, sweep_le=math.radians(sweep))])


def _five_parts(**middle):
    """Return a wing whose middle parts have a joint at both ends."""
    return _aircraft([_surface("inner", 1.0), *_pair(_surface("middle", 1.2, (0.0, 1.0, 0.0), False, **middle)),
                      *_pair(_surface("outer", 0.8, (0.0, 2.2, 0.0), False, tip=0.6))])


CASES = {
    "straight": _wing_in_parts(), "short outer part": _wing_in_parts(inner=2.4), "long outer part": _wing_in_parts(inner=0.6),
    "swept": _wing_in_parts(sweep=30.0), "swept and tapered": _wing_in_parts(sweep=25.0, root=1.4, tip=0.6),
    "dihedral": _wing_in_parts(dihedral=15.0), "winglets": _winglets(), "winglets with section heights": _projected_winglets(),
    "t-tail": _t_tail(), "swept t-tail": _t_tail(35.0), "five parts": _five_parts(), "own counts": _five_parts(n_panels=9),
    "fin on a swept tail root": _aircraft([_surface("tail", 1.5, root=0.9, tip=0.5, sweep_le=0.5),
                                           _surface("fin", 1.2, symmetric=False, root=0.9, tip=0.5, sweep_le=0.6,
                                                    dihedral=HALF_PI)]),
    "twin fins": _aircraft([_surface("tail", 1.6), *_pair(_surface("fin", 0.9, (0.0, 1.6, 0.0), False, dihedral=HALF_PI))]),
}


def _build(aircraft, n_panels=20, collocation="vlm", **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_lattice(aircraft, vt.SolverSettings(n_panels=n_panels, **kw), collocation=collocation)


def _joint_ratios(lattice):
    """Return the ratio of the strip widths of each pair of joined end edges, and of a root edge inside a surface."""
    out = []
    for i, a in enumerate(lattice.surfaces):
        for b in lattice.surfaces[i + 1:]:
            _, _, info = L._relate_surfaces(a, b)
            for ei, ej in info["edges"]:
                if all(e in (0, s.strips.stop - s.strips.start) or not L._interior_edge(s, e) for s, e in ((a, ei), (b, ej))):
                    w = [lattice.width[s.strips][min(e, s.strips.stop - s.strips.start - 1)] for s, e in ((a, ei), (b, ej))]
                    out.append(max(w) / min(w))
    return out


def _own_spacing(monkeypatch):
    """Give each surface the spacing that it has without other surfaces."""
    monkeypatch.setattr(L, "_joined_ends", lambda surfaces, paired: [])


def _solve(aircraft, solver, n_panels, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        settings = vt.SolverSettings(solver_type=solver, n_panels=n_panels, n_chord=4 if solver == "vlm" else None)
        return vt.analyze(aircraft, vt.FlightCondition(alpha=0.07, **kw), settings)


@pytest.mark.parametrize("n", [4, 9, 80])
def test_the_spacing_family_contains_the_named_rules(n):
    for name, angles in (("half-cosine", (0.0, HALF_PI)), ("cosine", (-HALF_PI, HALF_PI)), ("root-cosine", (-HALF_PI, 0.0))):
        for got, expected in zip(D.get_spacing(D._arc_name(*angles), n), D.get_spacing(name, n)):
            np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-15)
    even = D._arc_spacing(n, -1e-5, 1e-5)
    np.testing.assert_allclose(even[0], D.uniform_spacing(n)[0], rtol=0.0, atol=1e-10)
    assert D._arc_name(0.0, 0.0) == "uniform"


@pytest.mark.parametrize("n", [4, 20, 160])
@pytest.mark.parametrize("far", [0.0, 0.4, HALF_PI])
def test_the_angle_sets_the_width_of_the_end_strip(n, far):
    """The width falls with the angle. The inverse gives each width in the range, and the limits outside it."""
    angles = np.linspace(0.0, HALF_PI, 60)
    widths = np.array([D._end_strip_fraction(n, a, far) for a in angles])
    assert np.all(np.diff(widths) < 0.0)
    for width in np.linspace(widths[-1], widths[0], 6)[1:-1]:
        angle = D._end_strip_angle(n, width, far)
        for (edges, mids), strip in ((D._arc_spacing(n, -angle, far), 0), (D._arc_spacing(n, -far, angle), -1)):
            assert np.diff(edges)[strip] == pytest.approx(width, rel=1e-12)
            assert np.all((edges[:-1] < mids) & (mids < edges[1:]))
    assert D._end_strip_angle(n, 1.01 * widths[0], far) == 0.0
    assert D._end_strip_angle(n, 0.99 * widths[-1], far) == HALF_PI
    h = 1e-6
    for near in (0.3, 1.2):
        slopes = [(D._end_strip_fraction(n, near + h, far) - D._end_strip_fraction(n, near - h, far)) / (2 * h),
                  (D._end_strip_fraction(n, near, far + h) - D._end_strip_fraction(n, near, far - h)) / (2 * h)]
        np.testing.assert_allclose(D._end_strip_slopes(n, near, far), slopes, rtol=1e-6)


@pytest.mark.parametrize("collocation", ["vlm", "llt"])
@pytest.mark.parametrize("case", CASES)
def test_strips_at_a_joint_have_one_width(case, collocation):
    # Other counts of these two cases need narrower strips than the cosine rule gives (see the next test).
    for n_panels in {"long outer part": (20, 80), "own counts": (8,)}.get(case, (8, 80)):
        lattice = _build(CASES[case], n_panels, collocation)
        ratios = _joint_ratios(lattice)
        assert ratios
        np.testing.assert_allclose(ratios, 1.0, rtol=1e-9)
        assert not lattice.mesh_warnings


def test_proportional_counts_also_give_one_width():
    lattice = _build(_winglets(), 40, proportional_panels=True)
    np.testing.assert_allclose(_joint_ratios(lattice), 1.0, rtol=1e-9)


def test_free_ends_keep_their_narrow_strips():
    """The tip of the outer part and the root of a swept wing keep the clustering of the automatic rule."""
    lattice = _build(CASES["swept"], 20)
    inner, outer = (lattice.width[sf.strips] for sf in lattice.surfaces[:2])
    root = inner[20:]
    assert root[0] < 0.1 * root[10] and np.all(np.diff(root) > 0.0)
    assert outer[-1] < 0.1 * outer[0] and np.all(np.diff(outer) < 0.0)


def test_an_explicit_spacing_never_changes():
    """All surfaces explicit: bit for bit. One explicit surface keeps its strips and the others take its width."""
    for spacing in ("half-cosine", "cosine", "uniform", "root"):
        aircraft = _wing_in_parts()
        got = _build(aircraft, 12, spacing=spacing)
        edges, _ = L._surface_eta(aircraft.surfaces[1], 12, spacing)
        np.testing.assert_array_equal(got.surfaces[1].edge_le[:, 1], 1.5 + 1.5 * edges)
    aircraft = _wing_in_parts(spacing="cosine")
    lattice = _build(aircraft, 12)
    edges, _ = D.cosine_spacing(12)
    np.testing.assert_array_equal(lattice.surfaces[0].edge_le[12:, 1], 1.5 * edges)
    np.testing.assert_allclose(_joint_ratios(lattice), 1.0, rtol=1e-9)


def test_surfaces_without_a_joint_keep_their_strips_bit_for_bit(monkeypatch):
    half = _surface("half", 3.0, symmetric=False, sweep_le=0.4)
    gap = _wing_in_parts()
    for surface in gap.surfaces[1:]:
        surface.position = surface.position + np.array([0.0, 0.2, 0.0])
    one_side = _wing_in_parts()
    del one_side.surfaces[2]
    cases = [_aircraft([_surface("wing", 3.0, sweep_le=0.5)]), _aircraft(_pair(half)), gap, one_side,
             _aircraft([_surface("wing", 3.0), _surface("tail", 1.0, (5.0, 0.0, 0.5))])]
    got = [_build(aircraft) for aircraft in cases]
    _own_spacing(monkeypatch)
    for lattice, aircraft in zip(got, cases):
        expected = _build(aircraft)
        for name in ("a", "b", "cp", "width", "cp_frac"):
            np.testing.assert_array_equal(getattr(lattice, name), getattr(expected, name))


@pytest.mark.parametrize("gap, joined", [(0.0, True), (0.02, True), (0.09, False)])
def test_the_rule_needs_ends_that_join_on_the_mesh(gap, joined):
    """The strips at the joint are 0.075 m wide, and each of them closes a half of the gap. A larger gap leaves two free tips with narrow strips."""
    aircraft = _wing_in_parts()
    for surface in aircraft.surfaces[1:]:
        surface.position = surface.position + np.array([0.0, gap, 0.0])
    lattice = _build(aircraft)
    inner = lattice.width[lattice.surfaces[0].strips]
    assert bool(lattice.surfaces[0].edge_joined[-1]) is joined
    assert (inner[-1] == pytest.approx(0.075 + 0.5 * gap)) if joined else (inner[-1] < 0.01)


def test_a_joint_outside_the_range_of_the_strips_uses_the_cosine_rule():
    """The end with the wide strips gets the narrowest strip of the family when the other end is narrower still."""
    lattice = _build(_winglets(0.05), 8)
    np.testing.assert_allclose(lattice.surfaces[0].edge_le[8:, 1], 3.0 * D.half_cosine_spacing(8)[0], rtol=1e-15)
    lattice = _build(CASES["own counts"], 80)
    np.testing.assert_allclose(lattice.surfaces[1].edge_le[:, 1], 1.0 + 1.2 * D.cosine_spacing(9)[0], rtol=1e-15)


def test_the_node_query_and_the_controls_use_the_same_stations():
    flap = vt.ControlSurface(name="flap", eta_start=0.25, eta_end=0.8, hinge_x_c=0.7)
    aircraft = _wing_in_parts(controls=[flap])
    lattice = _build(aircraft, 12, n_chord=4)
    nodes = undeformed_nodes(aircraft, vt.SolverSettings(n_panels=12, n_chord=1))
    np.testing.assert_array_equal(nodes["inner"]["le"], lattice.surfaces[0].edge_le[12:])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        smooth = build_lattice(aircraft, vt.SolverSettings(n_panels=12), n_chord=4)
    y = smooth.surfaces[0].edge_le[12:, 1] / 1.5
    assert np.min(np.abs(y - 0.25)) < 1e-15 and np.min(np.abs(y - 0.8)) < 1e-15
    width = np.diff(y)
    assert np.max(np.maximum(width[1:] / width[:-1], width[:-1] / width[1:])) < 1.3
    assert max(_joint_ratios(smooth)) < 1.3


def test_a_mesh_study_does_not_mix_the_rule_with_a_named_spacing():
    aircraft = _wing_in_parts()
    keys = {_level_key(aircraft, vt.SolverSettings(n_panels=10, spacing=s), 10) for s in ("auto", "half-cosine", "uniform")}
    assert len(keys) == 3


@pytest.mark.slow
def test_the_panel_method_keeps_the_strips_of_each_closed_surface():
    """Two closed surfaces with a small gap do not join: the strip metadata follow the panel mesh."""
    from ventorum.viscous.alpha_correction import _PanelCoupling

    aircraft = _wing_in_parts()
    for surface in aircraft.surfaces[1:]:
        surface.position = surface.position + np.array([0.0, 0.03, 0.0])
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=10, n_chord=8)
    metadata = _PanelCoupling._metadata_lattice(aircraft, settings)
    edges, _ = D.half_cosine_spacing(10)
    np.testing.assert_allclose(metadata.width[metadata.surfaces[0].strips][10:], 1.5 * np.diff(edges), rtol=1e-12)


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_a_wing_in_parts_converges_to_the_wing_in_one_surface(solver):
    """The error falls about with the square of the strip width. Before the rule the lift was 2 to 5 % low."""
    one = _solve(_aircraft([_surface("wing", 3.0)]), solver, 128).totals
    errors = []
    for count in (8, 16, 32):
        got = _solve(_wing_in_parts(), solver, count).totals
        errors.append((got.CL / one.CL - 1.0, got.CDi / one.CDi - 1.0))
    errors = np.abs(errors)
    assert np.all(errors[0] < 1e-3)
    assert np.all(errors[2] < 0.15 * errors[0])


@pytest.mark.parametrize("case", ["swept", "swept and tapered"])
def test_swept_parts_agree_with_one_surface(case):
    sweep, root, tip = (30.0, 1.0, 1.0) if case == "swept" else (25.0, 1.4, 0.6)
    one = _aircraft([_surface("wing", 3.0, root=root, tip=tip, sweep_le=math.radians(sweep))])
    reference, got = _solve(one, "vlm", 64).totals, _solve(CASES[case], "vlm", 16).totals
    for name in ("CL", "CDi", "Cm"):
        assert getattr(got, name) == pytest.approx(getattr(reference, name), rel=1e-3)


@pytest.mark.parametrize("case", ["winglets", "t-tail", "twin fins", "fin on a swept tail root"])
def test_loads_of_folded_joints_converge(case):
    """In sideslip all totals approach the values of a fine mesh when the count increases.

    The lateral values of the near field converge slowly at a fold.
    """
    limits = {"CL": 2e-3, "CDi": 2e-3, "CY_farfield": 5e-3, "CY": 0.025, "Cl": 0.025, "Cn": 0.025}
    fine, middle, coarse = (_solve(CASES[case], "vlm", n, beta=0.05).totals for n in (80, 40, 20))
    for name, limit in limits.items():
        size = max(abs(getattr(fine, name)), 1e-3)
        errors = [abs(getattr(t, name) - getattr(fine, name)) / size for t in (middle, coarse)]
        assert errors[0] < limit, name
        assert errors[0] < 0.75 * errors[1] + 1e-3, name


@pytest.fixture
def float64_precision():
    before = gpu._precision
    gpu.set_precision("float64")
    yield
    gpu.set_precision(before)


@pytest.mark.slow
@pytest.mark.parametrize("solver", ["vlm", "linear"])
@pytest.mark.parametrize("case", ["straight", "winglets with section heights", "five parts"])
def test_the_span_gradients_follow_the_strips_of_the_joint(case, solver, float64_precision):
    """A change of one span moves the strips of its neighbours. The adjoint includes that motion.

    The joint stays closed, so this slope is small against the other slopes of the lift. It needs the precision float64.
    """
    pytest.importorskip("torch")
    aircraft = CASES[case].clone()
    if case == "five parts":
        aircraft.surfaces[0].semi_span, shift = 0.9, np.array([0.0, -0.1, 0.0])
        for surface in aircraft.surfaces[1:]:
            surface.position = surface.position + shift
    settings = vt.SolverSettings(solver_type=solver, n_panels=6, n_chord=2 if solver == "vlm" else None)
    condition = vt.FlightCondition(alpha=0.07)

    def lift(change):
        moved = aircraft.clone()
        moved.surfaces[0].semi_span += change
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return vt.analyze(moved, condition, settings).totals.CL

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = vt.gradients(aircraft, condition, settings, outputs=("CL",), wrt=("planform",))
    h = 1e-5
    reference = (8.0 * (lift(h) - lift(-h)) - (lift(2 * h) - lift(-2 * h))) / (12.0 * h)
    name = aircraft.surfaces[0].name
    assert got.jacobian["CL"]["planform"][name]["semi_span"] == pytest.approx(reference, rel=1e-5)


@pytest.mark.gpu
def test_gpu_parity_of_a_wing_in_parts():
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    cpu = _solve_device("cpu")
    got = _solve_device("gpu")
    assert got.details["device"] == "gpu"
    for name in ("CL", "CDi", "Cm"):
        assert getattr(got.totals, name) == pytest.approx(getattr(cpu.totals, name), rel=1e-10)


def _solve_device(device):
    old = gpu.get_device(), gpu._precision
    gpu.set_device(device)
    gpu.set_precision("float64")
    try:
        return _solve(CASES["swept"], "vlm", 24)
    finally:
        gpu.set_device(old[0])
        gpu.set_precision(old[1])
