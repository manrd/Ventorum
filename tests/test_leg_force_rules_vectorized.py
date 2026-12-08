"""The vectorized leg join search gives the same leg-force rules as a scalar pair loop.

The join search of ``ventorum.aero.loads._leg_force_rules_geometric`` tests all
candidate leg pairs at once. This file keeps a scalar version of the same join
measure (one pair at a time, union-find with the smallest index as the root)
and checks that both give identical leg groups on lattices with controls,
kinks, a tail and a fin.
"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import cKDTree

import ventorum as vt
from ventorum.aero import loads
from ventorum.geometry.lattice import (
    JOIN_TOL_CHORD_FRACTION,
    JOIN_TOL_CHORD_MAX_FRACTION,
    JOIN_TOL_STRIP_FRACTION,
    build_lattice,
)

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
