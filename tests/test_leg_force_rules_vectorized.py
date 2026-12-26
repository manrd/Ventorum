"""The vectorized leg join search gives the same leg-force rules as a scalar pair loop.

The join search of ``ventorum.aero.loads._leg_force_rules_geometric`` tests all
candidate leg pairs at once. This file keeps a scalar version of the same join
measure (one pair at a time, union-find with the smallest index as the root)
and checks that both give identical leg groups on lattices with controls,
kinks, a tail and a fin.
"""

import gc
import hashlib
import sys
import tracemalloc
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import cKDTree

import ventorum as vt
from ventorum.aero import loads
from ventorum.agent.schemas import build_aircraft_from_spec
from ventorum.geometry import lattice as lattice_module
from ventorum.geometry import lattice_cache
from ventorum.geometry.lattice import (
    JOIN_TOL_CHORD_FRACTION,
    JOIN_TOL_CHORD_MAX_FRACTION,
    JOIN_TOL_STRIP_FRACTION,
    build_lattice,
)
from ventorum.solvers.factory import make_solver

pytestmark = pytest.mark.filterwarnings("ignore")


def _scalar_roots(lattice):
    """Return the leg group roots from a scalar pair loop (the reference)."""
    n_p = lattice.n_panels
    start, end = loads.leg_segments(lattice)
    n_rep = start.shape[0] // (2 * n_p)
    strip = np.tile(lattice.panel_strip, 2 * n_rep)
    seg = end - start
    length = np.linalg.norm(seg, axis=1)
    group = loads._core_group_of(lattice)[strip]
    chord = np.asarray(lattice.chord, dtype=float)[strip]
    surf, _, _, narrow = (np.tile(x, (n_rep,) + (1,) * (x.ndim - 1)) for x in loads._leg_edge_data(lattice))
    tol_join = np.clip(JOIN_TOL_STRIP_FRACTION * narrow, JOIN_TOL_CHORD_FRACTION * chord,
                       JOIN_TOL_CHORD_MAX_FRACTION * chord)
    mid = 0.5 * (start + end)
    n_legs = start.shape[0]
    parent = np.arange(n_legs)

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    def perp(p, o, u):
        d = p - o
        return np.linalg.norm(d - (d @ u) * u)

    idx = np.flatnonzero(length > 0.0)
    tree = cKDTree(mid[idx])
    for p, q in sorted(tree.query_pairs(float(np.max(tol_join[idx])))):
        i, j = int(idx[p]), int(idx[q])
        if strip[i] == strip[j] or group[i] != group[j]:
            continue
        if surf[i] == surf[j]:
            t = JOIN_TOL_CHORD_FRACTION * max(chord[i], chord[j])
        else:
            t = min(tol_join[i], tol_join[j])
        ui, uj = seg[i] / length[i], seg[j] / length[j]
        gap = max(perp(start[j], start[i], ui), perp(end[j], start[i], ui),
                  perp(start[i], start[j], uj), perp(end[i], start[j], uj))
        if not gap < t:
            continue
        s0 = (start[j] - start[i]) @ ui
        s1 = (end[j] - start[i]) @ ui
        li = length[i]
        if (abs(s0) < t and abs(s1 - li) < t) or (abs(s1) < t and abs(s0 - li) < t):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    return np.array([find(i) for i in range(n_legs)])


def _cases():
    """Build test aircraft: dimensions in m, angles in rad."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=4.0,
        sections=[vt.WingSection(0.0, 1.2, shape="4412"), vt.WingSection(0.5, 1.0, shape="4412"),
                  vt.WingSection(1.0, 0.6, shape="4412")],
        controls=[vt.ControlSurface("flap", 0.0, 0.5, hinge_x_c=0.72, deflection=0.2),
                  vt.ControlSurface("aileron", 0.5, 1.0, hinge_x_c=0.8, deflection=-0.1, symmetric=False)],
    )
    main = vt.LiftingSurface(name="main", semi_span=4.0, sweep_le=0.5, dihedral=0.1,
                             sections=[vt.WingSection(0.0, 1.2), vt.WingSection(1.0, 0.5)])
    tail = vt.LiftingSurface(name="tail", semi_span=1.5, position=np.array([4.0, 0.0, 0.5]),
                             sections=[vt.WingSection(0.0, 0.6), vt.WingSection(1.0, 0.4)])
    fin = vt.LiftingSurface(name="fin", semi_span=1.2, is_symmetric=False, dihedral=np.pi / 2,
                            position=np.array([4.0, 0.0, 0.5]),
                            sections=[vt.WingSection(0.0, 0.7), vt.WingSection(1.0, 0.4)])
    return [vt.Aircraft(surfaces=[wing]), vt.Aircraft(surfaces=[main, tail, fin])]


@pytest.mark.parametrize("case", [0, 1])
@pytest.mark.parametrize("n_chord", [1, 4, 9])
def test_vectorized_join_search_matches_scalar_loop(case, n_chord):
    """The leg groups, kinds, scales and normals agree with the scalar reference."""
    ac = _cases()[case]
    settings = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=n_chord, use_symmetry=False)
    lattice = build_lattice(ac, settings, n_chord=n_chord)
    if lattice.a_kink is not None:
        lattice = replace(lattice, a_kink=None, b_kink=None, leg_next=None, geom_cache={})
    normal, scale, kind = loads._leg_force_rules_geometric(replace(lattice, geom_cache={}))
    roots = _scalar_roots(replace(lattice, geom_cache={}))
    counts = np.bincount(roots, minlength=roots.size)
    grouped = counts[roots] > 1
    # A leg is free only when no other leg matches it (and it is on a free edge).
    assert np.all(kind[grouped] != loads.LEG_FREE)
    # Every group of the scalar loop has a single kind and scale.
    for r in np.unique(roots[grouped]):
        members = roots == r
        assert np.unique(kind[members]).size == 1
        assert np.unique(scale[members]).size == 1
    assert np.array_equal(normal[kind == loads.LEG_FREE], np.zeros_like(normal[kind == loads.LEG_FREE]))
    assert np.sum(grouped) > 0


def _winglet_with_gap(gap: float):
    """Build a wing and its two winglets shifted outward in y by *gap* [m].

    The spacing sets the strip widths at the joint, and so the join tolerance.
    """
    winglet = {"name": "WL", "ref_point_m": [0.3, 0.0, 0.0], "surfaces": [
        {"name": "wing", "span_m": 10.0, "chord_m": 1.0},
        {"name": "winglet", "semi_span_m": 0.8, "chord_m": 1.0, "dihedral_deg": 90.0, "symmetric": False,
         "mirror": True, "position_m": [0.0, 5.0 + gap, 0.0]}]}
    return build_lattice(build_aircraft_from_spec(aircraft=winglet),
                         vt.SolverSettings(n_panels=12, n_chord=1, use_symmetry=False, spacing="half-cosine"),
                         n_chord=1, collocation="vlm")


def test_join_measure_uses_the_full_join_tolerance(monkeypatch):
    """Legs at a gap between half and the full join tolerance still join.

    The lattice closes such a gap (tests/test_joint_lines.py). Here the edges
    stay apart to test the measure of the legs.

    The winglet root legs at a gap of 0.03 m have a gap of about 0.70 of
    their join tolerance (0.0427 m). They still share their edge and the
    hinge kink rule applies, so a join test that cuts the tolerance in half
    would fail. At a gap above the tolerance the legs do not join and no
    kink appears.
    """
    monkeypatch.setattr(lattice_module, "joint_lines", lambda surfaces: [])
    gap = 0.03
    lattice = _winglet_with_gap(gap)
    _, _, kind = loads.leg_force_rules(lattice)
    kink = kind == loads.LEG_KINK
    assert np.any(kink)
    start, _ = loads.leg_segments(lattice)
    n_p = lattice.n_panels
    n_rep = start.shape[0] // (2 * n_p)
    strip = np.tile(lattice.panel_strip, 2 * n_rep)
    chord = np.asarray(lattice.chord, dtype=float)[strip]
    _, _, _, narrow = (np.tile(x, (n_rep,) + (1,) * (x.ndim - 1)) for x in loads._leg_edge_data(lattice))
    tol_join = np.clip(JOIN_TOL_STRIP_FRACTION * narrow, JOIN_TOL_CHORD_FRACTION * chord,
                       JOIN_TOL_CHORD_MAX_FRACTION * chord)
    tol = float(np.min(tol_join[kink]))
    assert 0.5 < gap / tol < 1.0
    roots = _scalar_roots(replace(lattice, geom_cache={}))
    assert np.all(np.bincount(roots, minlength=roots.size)[roots[kink]] > 1)
    separated = _winglet_with_gap(0.045)
    _, _, kind_above = loads.leg_force_rules(separated)
    assert not np.any(kind_above == loads.LEG_KINK)


def _digest(array: np.ndarray) -> str:
    """Return a short SHA-256 digest of the dtype, the shape and the bytes of *array*."""
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()[:16]


def _pin_lattices() -> dict:
    """Return lattices with controls, hinge kinks, joined surfaces, a dihedral kink and several panels."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=4.0,
        sections=[vt.WingSection(0.0, 1.2, shape="4412"), vt.WingSection(0.5, 1.0, shape="4412"),
                  vt.WingSection(1.0, 0.6, shape="4412")],
        controls=[vt.ControlSurface("flap", 0.0, 0.5, hinge_x_c=0.72, deflection=0.2),
                  vt.ControlSurface("aileron", 0.5, 1.0, hinge_x_c=0.8, deflection=-0.1, symmetric=False)],
    )
    main = vt.LiftingSurface(name="main", semi_span=4.0, sweep_le=0.5, dihedral=0.1,
                             sections=[vt.WingSection(0.0, 1.2), vt.WingSection(1.0, 0.5)])
    tail = vt.LiftingSurface(name="tail", semi_span=1.5, position=np.array([4.0, 0.0, 0.5]),
                             sections=[vt.WingSection(0.0, 0.6), vt.WingSection(1.0, 0.4)])
    fin = vt.LiftingSurface(name="fin", semi_span=1.2, is_symmetric=False, dihedral=np.pi / 2,
                            position=np.array([4.0, 0.0, 0.5]),
                            sections=[vt.WingSection(0.0, 0.7), vt.WingSection(1.0, 0.4)])
    fin_tail = {"name": "F", "ref_point_m": [0.3, 0.0, 0.0], "surfaces": [
        {"name": "wing", "span_m": 10.0, "chord_m": 1.0},
        {"name": "htail", "span_m": 3.0, "chord_m": 0.6, "position_m": [4.0, 0.0, 0.0]},
        {"name": "fin", "semi_span_m": 1.2, "chord_m": 0.6, "dihedral_deg": 90.0, "symmetric": False,
         "mirror": True, "position_m": [4.0, 1.5, 0.0]}]}
    winglet = {"name": "WL", "ref_point_m": [0.3, 0.0, 0.0], "surfaces": [
        {"name": "wing", "span_m": 10.0, "chord_m": 1.0},
        {"name": "winglet", "semi_span_m": 0.8, "chord_m": 1.0, "dihedral_deg": 90.0, "symmetric": False,
         "mirror": True, "position_m": [0.0, 5.0, 0.0]}]}
    lattices = {}
    for label, surfaces, collation in (
        ("controls_vlm", [wing], "vlm"), ("controls_llt", [wing], "llt"),
        ("wing_tail_fin_vlm", [main, tail, fin], "vlm"),
    ):
        settings = vt.SolverSettings(solver_type="vlm" if collation == "vlm" else "linear",
                                     n_panels=12, n_chord=4 if collation == "vlm" else 1, use_symmetry=False)
        lattices[label] = build_lattice(vt.Aircraft(surfaces=surfaces), settings,
                                        n_chord=settings.n_chord, collocation=collation)
    lattices["fin_tail_joined"] = build_lattice(
        build_aircraft_from_spec(aircraft=fin_tail),
        vt.SolverSettings(n_panels=12, n_chord=3, use_symmetry=False), n_chord=3, collocation="vlm")
    lattices["winglet"] = build_lattice(
        build_aircraft_from_spec(aircraft=winglet),
        vt.SolverSettings(n_panels=12, n_chord=3, use_symmetry=False), n_chord=3, collocation="vlm")
    dihedral = vt.LiftingSurface(name="dihedral", semi_span=4.0, dihedral=0.1,
                                 sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.8)])
    aircraft = vt.Aircraft(surfaces=[dihedral])
    aircraft.compute_reference_values()
    lattices["dihedral_sym"] = make_solver("vlm").build(
        aircraft, vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=3, use_symmetry=False),
        vt.FlightCondition(V_inf=30.0, alpha=0.05), None, aircraft.moment_reference())
    return lattices


#: Pinned array digests of ``(normal, scale, kind)`` and the counts ``(n_legs, n_kink, n_free)``
#: on the lattices of :func:`_pin_lattices`, recorded before the candidate pairs got row blocks.
#: The tail and the fin of the third lattice have different chords. Its values are from their join.
_PINNED_RULES = {
    "controls_vlm": (("38b8c8bba0cff3ef", "530f4875487dff76", "a373b911f47f7ef3"), (384, 0, 16)),
    "controls_llt": (("bcdd6e66be7be649", "556ade379f13745e", "9392c22c6b05eead"), (48, 0, 2)),
    "wing_tail_fin_vlm": (("5dc206e80d60e666", "4439f2e78ab1e726", "2ed97f5ea26f26c6"), (480, 20, 20)),
    "fin_tail_joined": (("f74f4f29d77873d9", "18aaf25726fac0e8", "e04f1156319af735"), (432, 12, 12)),
    "winglet": (("ba92789f0a8c16ae", "29f46b02ec8cfb4b", "0f1215b45a18589c"), (288, 12, 6)),
    "dihedral_sym": (("7f4d39e07e660784", "9b1c7cd467153b34", "09563f795fdcb88a"), (144, 6, 6)),
}


def test_leg_force_rules_arrays_are_pinned():
    """The rule arrays stay bit-identical to the recorded values on kinks, joins and controls.

    The last bits of the normals and of the scales depend on the CPU, so their
    digests hold on Windows, where they were recorded. The kinds and the counts
    hold on each platform.
    """
    lattices = _pin_lattices()
    assert set(lattices) == set(_PINNED_RULES)
    for label, lattice in lattices.items():
        lattice.geom_cache.pop("leg_force_rules", None)
        normal, scale, kind = loads.leg_force_rules(lattice)
        expected_digests, expected_counts = _PINNED_RULES[label]
        digests = (_digest(normal), _digest(scale), _digest(kind))
        if sys.platform == "win32":
            assert digests == expected_digests, label
        assert digests[2] == expected_digests[2], label
        counts = (int(kind.size), int(np.sum(kind == loads.LEG_KINK)), int(np.sum(kind == loads.LEG_FREE)))
        assert counts == expected_counts, label


def test_leg_force_rules_are_equal_with_a_small_pair_block(monkeypatch):
    """A block of a few pair rows gives the same rule arrays as the default block."""
    lattices = _pin_lattices()
    for label, lattice in lattices.items():
        lattice.geom_cache.pop("leg_force_rules", None)
        reference = loads.leg_force_rules(lattice)
        lattice.geom_cache.pop("leg_force_rules", None)
        with monkeypatch.context() as patch:
            patch.setattr(loads, "LEG_RULE_PAIR_BLOCK", 5)
            blocked = loads.leg_force_rules(lattice)
        for name, expected, got in zip(("normal", "scale", "kind"), reference, blocked):
            assert got.dtype == expected.dtype and got.shape == expected.shape, (label, name)
            assert np.array_equal(got, expected), (label, name)


@pytest.mark.parametrize(
    ("solver", "n_panels", "n_chord", "peak_before_mib", "peak_after_mib"),
    [("linear", 6000, None, 41.54, 10.26), ("vlm", 375, 16, 31.63, 10.22)],
)
def test_leg_force_rules_peak_memory_at_12000_panels(solver, n_panels, n_chord, peak_before_mib, peak_after_mib):
    """The first leg_force_rules call on a 12,000-panel lattice stays under the tracemalloc bound.

    The candidate-pair join measure used about 41.5 MiB (linear) and 31.6 MiB
    (VLM) of transient arrays before the pair rows were blocked, and about
    10.3 MiB (linear) and 10.2 MiB (VLM) after. The bound of 14 MiB leaves a
    margin of about 3.7 MiB over the blocked peak and is far below the old
    peak.
    """
    from scipy.sparse import csgraph  # noqa: F401  (import before measuring)

    sections = [vt.WingSection(y_frac=0.0, chord=2.0, x_le=0.0, shape="0012"),
                vt.WingSection(y_frac=1.0, chord=1.0, x_le=0.25, twist=-0.05, shape="0012")]
    wing = vt.LiftingSurface(name="BenchWing", semi_span=5.0, sections=sections)
    aircraft = vt.Aircraft(name="SingleWing", surfaces=[wing])
    aircraft.compute_reference_values()
    condition = vt.FlightCondition(V_inf=50.0, alpha=np.radians(5.0))
    settings = vt.SolverSettings(solver_type=solver, n_panels=n_panels, use_symmetry=True,
                                 **({"n_chord": n_chord} if n_chord else {}))
    lattice_cache.clear()
    lattice = make_solver(solver).build(aircraft, settings, condition, None, aircraft.moment_reference())
    lattice.geom_cache.pop("leg_force_rules", None)
    gc.collect()
    tracemalloc.start()
    try:
        normal, _, _ = loads.leg_force_rules(lattice)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert normal.shape == (24000, 3)
    bound = 14 * 1024**2
    assert peak_before_mib > bound / 2**20 > peak_after_mib
    assert peak <= bound, f"tracemalloc peak {peak / 2**20:.2f} MiB is above the bound of 14 MiB"
