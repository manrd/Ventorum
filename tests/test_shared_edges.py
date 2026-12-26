"""Shared-edge join of surfaces for the cross-surface vortex core.

Surfaces that meet along an edge are one vortex sheet. They must be in one
core group also when their edges match only approximately. The reference of
each test is the same geometry with the join forced (one core group for all
surfaces), or the one-piece surface where one exists. Edges that are near
but not joined give a warning.
"""

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.geometry import lattice as lattice_module
from ventorum.geometry.lattice import build_lattice

COND = vt.FlightCondition(V_inf=20.0, alpha=np.radians(5.0))
N = 40


def _surface(name, semi_span, n, chord=1.0, tip_chord=None, **kw):
    tip_chord = chord if tip_chord is None else tip_chord
    return vt.LiftingSurface(
        name=name, semi_span=semi_span, n_panels=n, spacing="uniform",
        sections=[vt.WingSection(y_frac=0.0, chord=chord), vt.WingSection(y_frac=1.0, chord=tip_chord)], **kw,
    )


def _aircraft(surfaces, S_ref=8.0, b_ref=8.0):
    return vt.Aircraft(surfaces=surfaces, S_ref=S_ref, b_ref=b_ref, c_ref=1.0)


def _totals(ac):
    return vt.analyze(ac, condition=COND, settings=vt.SolverSettings(n_panels=N)).totals


def _groups(ac):
    lat = build_lattice(ac, vt.SolverSettings(n_panels=N), collocation="vlm")
    return {s.name: int(lat.strip_core_group[s.strips][0]) for s in lat.surfaces}, lat


def _force_join(monkeypatch):
    """Put all surfaces of the next analysis into one core group."""
    monkeypatch.setattr(lattice_module, "core_groups", lambda surfaces: np.zeros(len(surfaces), dtype=int))


def test_split_wing_with_small_gap():
    """A 0.05 mm gap on a 4 m wing must not change the lift (4th review: -6.6 %)."""
    one = _aircraft([_surface("one", 4.0, N)])
    inner = _surface("inner", 2.0, N // 2)
    outer = _surface("outer", 2.0, N // 2, is_symmetric=False, position=np.array([0.0, 2.0 + 5e-5, 0.0]))
    split = _aircraft([inner, outer, outer.mirrored()])
    groups, _ = _groups(split)
    assert len(set(groups.values())) == 1
    assert _totals(split).CL == pytest.approx(_totals(one).CL, rel=5e-3)


def test_dihedral_break_with_incidence(monkeypatch):
    """3 deg of incidence at a dihedral break (4th review: CL 4.5 % low).

    Reference: the same geometry with the join forced.
    """
    dih = np.radians(8.0)
    inner = _surface("inner", 2.0, N // 2)
    tip = np.array([0.0, 2.0, 0.0])
    outer = vt.LiftingSurface(
        name="outer", semi_span=2.0, n_panels=N // 2, spacing="uniform", dihedral=dih, is_symmetric=False,
        position=tip, incidence=np.radians(3.0),
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)],
    )
    ac = _aircraft([inner, outer, outer.mirrored()])
    groups, _ = _groups(ac)
    assert len(set(groups.values())) == 1
    got = _totals(ac).CL
    _force_join(monkeypatch)
    assert got == pytest.approx(_totals(ac).CL, rel=5e-3)


def test_winglet_with_smaller_chord(monkeypatch):
    """A winglet root with 95 % of the wing-tip chord (4th review: CDi 14 % off).

    Reference: the same geometry with the join forced.
    """
    wing = _surface("wing", 4.0, N)
    winglet = _surface("winglet", 0.6, 6, chord=0.95, tip_chord=0.6, is_symmetric=False,
                       dihedral=np.radians(80.0), position=np.array([0.0, 4.0, 0.0]))
    ac = _aircraft([wing, winglet, winglet.mirrored()])
    groups, _ = _groups(ac)
    assert len(set(groups.values())) == 1
    got = _totals(ac).CDi
    _force_join(monkeypatch)
    assert got == pytest.approx(_totals(ac).CDi, rel=1e-2)


@pytest.mark.parametrize("dihedral_deg", [30.0, 45.0])
def test_v_tail_from_two_halves(dihedral_deg):
    """A V-tail made of two mirrored halves equals the one mirrored V-tail."""
    dih = np.radians(dihedral_deg)
    wing = _surface("wing", 4.0, N)
    pos = np.array([5.0, 0.0, 0.4])
    one = _surface("vtail", 1.2, 12, dihedral=dih, position=pos)
    half = _surface("half", 1.2, 12, dihedral=dih, position=pos, is_symmetric=False)
    halves = [half, half.mirrored()]
    r1 = _totals(_aircraft([wing, one]))
    r2 = _totals(_aircraft([wing, *halves]))
    assert r2.CL == pytest.approx(r1.CL, rel=1e-9)
    assert r2.CDi == pytest.approx(r1.CDi, rel=1e-9)
    assert r2.Cm == pytest.approx(r1.Cm, rel=1e-9, abs=1e-12)


def test_separate_surfaces_are_not_joined():
    """A wing and a horizontal tail are two groups and give no join warning."""
    wing = _surface("wing", 4.0, N)
    tail = _surface("tail", 1.5, 12, position=np.array([5.0, 0.0, 0.3]))
    ac = _aircraft([wing, tail])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        groups, lat = _groups(ac)
    assert groups["wing"] != groups["tail"]
    assert not lat.join_warnings


def test_tail_close_behind_wing_gives_no_warning():
    """Edges on one line but apart along it (a tail 0.5 chord behind the wing tip) are no near miss."""
    wing = _surface("wing", 4.0, N)
    tail = _surface("tail", 4.0, N, position=np.array([1.5, 0.0, 0.0]))
    _, lat = _groups(_aircraft([wing, tail]))
    assert not lat.join_warnings


def test_gap_above_the_tolerance_is_not_joined():
    """A gap of 1.5 strip widths is outside the join tolerance."""
    inner = _surface("inner", 2.0, N // 2)
    outer = _surface("outer", 2.0, N // 2, is_symmetric=False, position=np.array([0.0, 2.15, 0.0]))
    groups, _ = _groups(_aircraft([inner, outer, outer.mirrored()]))
    assert groups["inner"] != groups["outer"]


@pytest.mark.parametrize("fraction, joined", [(0.998, True), (0.9995, False), (1., False)])
def test_join_margin_below_one_strip(fraction, joined):
    """Keep a margin below one width on both sides of a split wing."""
    inner = _surface("inner", 2., N // 2)
    gap = fraction * 2. / (N // 2)
    outer = _surface("outer", 2., N // 2, is_symmetric=False, position=np.array([0., 2. + gap, 0.]))
    groups, lat = _groups(_aircraft([inner, outer, outer.mirrored()]))
    for sf in lat.surfaces[1:]:
        assert (groups["inner"] == groups[sf.name]) == joined


@pytest.mark.parametrize("start, joined", [(0.7, True), (0.94, True), (0.99, True), (0.996, False), (1.0, False), (-0.2, True), (-0.297, False)])
def test_edges_join_over_their_common_part(start, joined):
    """A stub with a chord of 0.3 at the tip of a wing with a chord of 1 joins when 2 % of its edge is on the tip edge."""
    wing = _surface("wing", 4.0, N)
    stub = _surface("stub", 0.5, 4, chord=0.3, is_symmetric=False, position=np.array([start, 4.0, 0.0]))
    groups, lat = _groups(_aircraft([wing, stub, stub.mirrored()]))
    assert (groups["wing"] == groups["stub"]) == joined
    assert not lat.join_warnings


def test_a_flap_close_below_a_wing_is_not_joined():
    """Many edges of a separate flap are near edges of the wing, but the two surfaces lie side by side."""
    wing = _surface("wing", 2.0, 8)
    flap = _surface("flap", 2.0, 8, chord=0.3, position=np.array([0.8, 0.0, -0.02]))
    groups, lat = _groups(_aircraft([wing, flap]))
    assert groups["wing"] != groups["flap"]
    assert any("side by side" in w and "flap" in w for w in lat.join_warnings)


@pytest.mark.parametrize("overlap", [0.005, 0.02, 0.06])
def test_a_slotted_flap_has_no_note(overlap):
    """The trailing edge of a wing over the nose of its flap is not a joint, also with a slot narrower than a strip."""
    wing = _surface("wing", 4.0, 20, chord=0.72)
    flap = _surface("flap", 4.0, 20, chord=0.3, position=np.array([0.72 - overlap, 0.0, -0.01]), incidence=np.radians(-10.0))
    groups, lat = _groups(_aircraft([wing, flap]))
    assert groups["wing"] != groups["flap"] and not lat.join_warnings


@pytest.mark.parametrize("offset, joined", [(0.0, True), (0.02, True), (0.04, False), (0.12, False)])
def test_edges_with_different_chords_join_only_close_to_each_other(offset, joined):
    """A fin on a wing without a strip edge at its root keeps the cross-surface core and a note. The strips are 0.25 m wide."""
    wing = _surface("wing", 4.0, 16)
    fin = _surface("fin", 1.0, 4, chord=0.5, is_symmetric=False, dihedral=np.radians(90.0), position=np.array([0.3, 2.0 + offset, 0.0]))
    groups, lat = _groups(_aircraft([wing, fin]))
    assert (groups["wing"] == groups["fin"]) == joined
    if joined:
        assert not any("not joined" in w for w in lat.join_warnings)
    else:
        note = "split the surface" if offset < 0.05 else "nearly parallel"  # beyond a tenth of the chord they are a near miss
        assert any(f"{1e3 * offset:.1f} mm apart" in w and "not joined" in w and note in w for w in lat.join_warnings)


def test_near_miss_warns():
    """A gap of 0.3 chord between two parallel edges warns, in the warning and in the result."""
    inner = _surface("inner", 2.0, N // 2)
    outer = _surface("outer", 2.0, N // 2, is_symmetric=False, position=np.array([0.0, 2.3, 0.0]))
    ac = _aircraft([inner, outer, outer.mirrored()])
    with pytest.warns(RuntimeWarning, match=r"inner.*outer|outer.*inner") as rec:
        res = vt.analyze(ac, condition=COND, settings=vt.SolverSettings(n_panels=N))
    text = " ".join(str(w.message) for w in rec)
    assert "300" in text and "mm" in text            # gap of 0.3 m = 300 mm
    assert any("outer" in n and "mm" in n for n in res.details["notes"])


@pytest.mark.parametrize("incidence", [0.0, 1.0, -2.0])
def test_the_incidence_of_a_tailplane_keeps_the_join(incidence):
    """The root of a tailplane with an incidence leaves the line of the fin normal to its own plane, not along its span."""
    fin = _surface("fin", 1.5, 8, dihedral=np.radians(90.0), is_symmetric=False)
    tail = _surface("tail", 1.5, 8, chord=0.7, position=np.array([0.2, 0.0, 1.5]), incidence=np.radians(incidence))
    groups, lat = _groups(_aircraft([fin, tail]))
    assert groups["fin"] == groups["tail"] and len(lat.join_warnings) == (incidence != 0.0)
    assert all("The lattice closes this gap" in note for note in lat.join_warnings)


def _away(surface, k):
    """Return the unit directions from edge *k* into the strips next to it, at right angles to the edge."""
    qc = surface.edge_le + 0.25 * (surface.edge_te - surface.edge_le)
    unit = (surface.edge_te[k] - surface.edge_le[k]) / np.linalg.norm(surface.edge_te[k] - surface.edge_le[k])
    steps = [qc[j] - qc[k] for j in (k - 1, k + 1) if 0 <= j < len(qc)]
    steps = [step - (step @ unit) * unit for step in steps]
    return [step / np.linalg.norm(step) for step in steps]


def _relate_reference(si, sj):
    """Double-loop form of the edge relation, kept as the reference of the vectorised one."""
    wi, wj = lattice_module._edge_strip_widths(si), lattice_module._edge_strip_widths(sj)
    best = None
    partial = False
    for e in range(si.edge_le.shape[0]):
        a0, a1 = si.edge_le[e], si.edge_te[e]
        la = float(np.linalg.norm(a1 - a0))
        if la < 1e-12:
            continue
        ua = (a1 - a0) / la
        for f in range(sj.edge_le.shape[0]):
            b0, b1 = sj.edge_le[f], sj.edge_te[f]
            lb = float(np.linalg.norm(b1 - b0))
            if lb < 1e-12:
                continue
            ub = (b1 - b0) / lb
            gap = max(
                float(np.max(lattice_module._perpendicular_distance(np.vstack([b0, b1]), a0, ua))),
                float(np.max(lattice_module._perpendicular_distance(np.vstack([a0, a1]), b0, ub))),
            )
            t0, t1 = float((b0 - a0) @ ua), float((b1 - a0) @ ua)
            start, stop = max(0.0, min(t0, t1)), min(la, max(t0, t1))
            overlap = max(0.0, stop - start) / min(la, lb)
            tol = float(np.clip(
                lattice_module.JOIN_TOL_STRIP_FRACTION * min(wi[e], wj[f]),
                lattice_module.JOIN_TOL_CHORD_FRACTION * max(la, lb),
                lattice_module.JOIN_TOL_CHORD_MAX_FRACTION * min(la, lb),
            ))
            # The chordwise grids match: the end nodes of one edge are, along
            # the edge line, at the end nodes of the other.
            grid = (abs(t0) <= tol and abs(t1 - la) <= tol) or (abs(t1) <= tol and abs(t0 - la) <= tol)
            if overlap >= lattice_module.JOIN_MIN_OVERLAP and gap <= tol and grid:
                return True, None
            # Edges with different chords: the lines are close over the common part, and the strips leave them apart.
            if t1 > t0 and overlap >= lattice_module.JOIN_MIN_COMMON:
                ends = [b0 if t0 >= 0.0 else a0, b1 if t1 <= la else a1]
                lines = [(a0, ua) if t0 >= 0.0 else (b0, ub), (a0, ua) if t1 <= la else (b0, ub)]
                common = max(float(lattice_module._perpendicular_distance(p[None], *line)[0]) for p, line in zip(ends, lines))
                closest = max(float(u @ v) for u in _away(si, e) for v in _away(sj, f))
                limit = max(lattice_module.JOIN_TOL_INSIDE_FRACTION * min(wi[e], wj[f]), lattice_module.JOIN_TOL_CHORD_FRACTION * la)
                aside = [a0 + t * ua - b0 - ((a0 + t * ua - b0) @ ub) * ub for t in (start, stop)]
                inside = all(abs(float(d @ u)) <= limit for steps in (_away(si, e), _away(sj, f)) if len(steps) == 2 for u in steps for d in aside)
                partial |= common <= tol and inside and closest < np.cos(np.radians(lattice_module.JOIN_MIN_ANGLE_DEG))
            if overlap < lattice_module.JOIN_MIN_OVERLAP or gap <= tol:
                continue
            angle = np.degrees(np.arccos(min(1.0, abs(float(ua @ ub)))))
            chord = min(la, lb)
            if angle < lattice_module.NEAR_MISS_MAX_ANGLE_DEG and gap <= lattice_module.NEAR_MISS_MAX_GAP_CHORDS * chord:
                if best is None or gap < best[0]:
                    best = (gap, chord)
    return (True, None) if partial else (False, best)


def _random_edges(rng, n, y0, dy, gap_z=0.0, tilt=0.0):
    from types import SimpleNamespace

    y = y0 + dy * np.sort(rng.random(n))
    le = np.column_stack([0.1 * rng.random(n), y, gap_z + tilt * y])
    te = le + np.column_stack([0.5 + rng.random(n), 0.01 * rng.standard_normal(n), 0.01 * rng.standard_normal(n)])
    return SimpleNamespace(edge_le=le, edge_te=te, edge_le_given=None, edge_te_given=None)


def test_vectorised_edge_relation_equals_the_double_loop():
    """The vectorised edge relation gives the same join and near miss as the double loop."""
    rng = np.random.default_rng(7)
    seen = {"joined": 0, "near": 0, "none": 0}
    for k in range(300):
        n_i, n_j = int(rng.integers(3, 12)), int(rng.integers(3, 12))
        si = _random_edges(rng, n_i, 0.0, 2.0)
        sj = _random_edges(rng, n_j, rng.uniform(-0.5, 2.5), rng.uniform(0.5, 2.0),
                           gap_z=rng.choice([0.0, 1e-4, 0.05, 0.3, 5.0]), tilt=rng.choice([0.0, 0.05, 0.5]))
        if k % 10 == 0:
            sj.edge_te[0] = sj.edge_le[0]  # a zero-length edge is skipped
        if k % 7 == 0:
            sj.edge_le[1:3] = si.edge_le[0:2]  # shared edges
            sj.edge_te[1:3] = si.edge_te[0:2]
        ref = _relate_reference(si, sj)
        new = lattice_module._relate_surfaces(si, sj)
        assert new[0] == ref[0]
        if ref[1] is None:
            assert new[1] is None
        else:
            assert new[1] is not None
            assert np.allclose(new[1], ref[1], rtol=1e-12, atol=0.0)
        seen["joined" if ref[0] else ("near" if ref[1] else "none")] += 1
    assert min(seen.values()) > 0, seen  # every outcome is tested


def test_dihedral_break_with_incidence_legs_are_shared_for_every_mesh():
    """The junction legs of a dihedral break with an incidence step are never free, and CY is smooth in n.

    The incidence step opens a gap between the trailing-edge nodes of the
    two edges, and the lattice puts them on one line. The junction is a kink
    edge for every mesh. With a stricter leg tolerance some meshes had free
    junction legs, and CY jumped with n. With each edge on its own line, CY
    changed by 2 % from mesh to mesh.
    """
    from ventorum.aero import loads as L

    cy = []
    for n in (72, 76, 80, 88):
        inner = _surface("inner", 2.0, n // 2)
        outer = vt.LiftingSurface(
            name="outer", semi_span=2.0, n_panels=n // 2, spacing="uniform", dihedral=np.radians(8.0),
            is_symmetric=False, position=np.array([0.0, 2.0, 0.0]), incidence=np.radians(3.0),
            sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)])
        ac = _aircraft([inner, outer, outer.mirrored()])
        cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(5.0), beta=np.radians(4.0))
        res = vt.analyze(ac, condition=cond, settings=vt.SolverSettings(n_panels=n))
        lat = res.details["lattice"]
        _, _, kind = L.leg_force_rules(lat)
        mid = 0.5 * (np.vstack([lat.a_te, lat.b]) + np.vstack([lat.a, lat.b_te]))
        junction = np.abs(np.abs(mid[:, 1]) - 2.0) < 0.5 * float(np.min(lat.width))
        assert junction.sum() == 4 * lat.n_chord
        assert np.all(kind[junction] == L.LEG_KINK)
        cy.append(res.totals.CY)
    assert np.max(np.abs(np.diff(cy))) < 2e-3 * abs(cy[0])


def test_unmatched_legs_on_a_joined_edge_keep_the_tangential_rule(monkeypatch, open_slit):
    """Joined edges whose legs do not lie on each other: tangential rule (not free, not kink) and a warning.

    With the join of the flap across the joint both strips have the hinge row, and their legs match.
    """
    from ventorum.aero import loads as L

    inner = _surface("inner", 2.0, 8)
    outer = _surface("outer", 2.0, 8, is_symmetric=False, position=np.array([0.0, 2.0, 0.0]),
                     controls=[vt.ControlSurface("f", 0.0, 1.0, 0.3, np.radians(5.0))])
    ac = _aircraft([inner, outer, outer.mirrored()])
    lat = build_lattice(ac, vt.SolverSettings(n_panels=16), collocation="vlm", n_chord=4)
    assert not lat.join_warnings
    # The hinge moves the chordwise panels of the outer strips. With a small
    # leg tolerance the junction legs behind the hinge no longer match.
    monkeypatch.setattr(lattice_module, "JOIN_TOL_CHORD_MAX_FRACTION", 1e-3)
    lat.geom_cache.pop("leg_force_rules")
    _, scale, kind = L.leg_force_rules(lat)
    start, end = L.leg_segments(lat)
    mid = 0.5 * (start + end)
    junction = (np.abs(np.abs(mid[:, 1]) - 2.0) < 1e-9) & np.any(end != start, axis=1)
    assert np.all(kind[junction] == L.LEG_SHARED) and np.all(scale[junction] == 1.0)
    assert any("do not lie on the legs of the other surface" in w for w in lat.join_warnings)
