# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity of the fold angles of a lattice with the scalar per-edge reference.

The reference below is the scalar algorithm (one ``_fold_deg`` call per spanwise
edge). The vectorized function must give the same dictionary, value for value
(bit-identical), on every kind of surface and for both collocation rules.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import ventorum as vt
from ventorum.core import trust as T


def _reference_fold_angles(lattice) -> dict[str, float]:
    """Return the fold angles with the scalar per-edge algorithm (the reference)."""
    out = {"root": 0.0, "junction": 0.0, "interior": 0.0}
    if lattice is None:
        return out
    ends = []
    for k, sf in enumerate(getattr(lattice, "surfaces", ()) or ()):
        span = getattr(sf, "strip_span_def", None)
        if span is None or len(span) == 0:
            continue
        span = np.asarray(span, dtype=float)
        n = span.shape[0]
        root_edge = n // 2 if (sf.is_symmetric and n % 2 == 0) else -1
        for e in range(1, n):
            fold = T._fold_deg(-span[e - 1], span[e])
            key = "root" if e == root_edge else "interior"
            out[key] = max(out[key], fold)
        joined = getattr(sf, "edge_joined", None)
        if joined is None:
            continue
        le = np.asarray(sf.edge_le, dtype=float)
        te = np.asarray(sf.edge_te, dtype=float)
        chord = np.asarray(sf.edge_chord, dtype=float)
        for e, u in ((0, span[0]), (n, -span[-1])):
            if bool(joined[e]):
                ends.append((k, le[e], te[e], u, float(chord[e])))
    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            k_a, le_a, te_a, u_a, c_a = ends[i]
            k_b, le_b, te_b, u_b, c_b = ends[j]
            if k_a == k_b:
                continue
            tol = 0.1 * min(c_a, c_b)
            if np.linalg.norm(le_a - le_b) > tol or np.linalg.norm(te_a - te_b) > tol:
                continue
            fold = T._fold_deg(u_a, u_b)
            on_root = abs(0.5 * float(le_a[1] + le_b[1])) <= 1e-9 * max(c_a, c_b, 1.0)
            key = "root" if on_root else "junction"
            out[key] = max(out[key], fold)
    return out


def _sections(chord=1.0, z=()):
    zs = list(z) or [0.0]
    if len(zs) == 1:
        return [vt.WingSection(y_frac=0.0, chord=chord), vt.WingSection(y_frac=1.0, chord=chord)]
    fracs = np.linspace(0.0, 1.0, len(zs))
    return [vt.WingSection(y_frac=float(f), chord=chord, z_le=float(zi)) for f, zi in zip(fracs, zs)]


def _wing(semi_span=4.0, chord=1.0, dihedral_deg=0.0, sections=None, **kw):
    return vt.LiftingSurface(
        name="wing", semi_span=semi_span, dihedral=math.radians(dihedral_deg),
        sections=sections or _sections(chord), **kw)


def _gull_sections():
    z1 = 1.4 * math.tan(math.radians(20.0))
    z2 = z1 + 2.6 * math.tan(math.radians(-5.0))
    return [vt.WingSection(y_frac=0.0, chord=1.0, z_le=0.0),
            vt.WingSection(y_frac=0.35, chord=1.0, z_le=z1),
            vt.WingSection(y_frac=1.0, chord=1.0, z_le=z2)]


def _joined_aircraft():
    """Two half wings joined at the symmetry plane."""
    half = _wing(is_symmetric=False)
    return vt.Aircraft(surfaces=[half, half.mirrored()])


def _winglet_aircraft():
    """A wing with a vertical tip surface on each side (a junction away from y = 0)."""
    wing = _wing()
    tip = vt.LiftingSurface(
        name="winglet", semi_span=0.8,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=0.5)],
        dihedral=math.radians(90.0), position=np.array([0.0, 4.0, 0.0]), is_symmetric=False)
    return vt.Aircraft(surfaces=[wing, tip, tip.mirrored()])


def _tapered_wing():
    """A flat tapered wing: the span directions are parallel but not equal."""
    return _wing(sections=[vt.WingSection(y_frac=0.0, chord=1.5), vt.WingSection(y_frac=1.0, chord=0.5)])


GEOMETRIES = {
    "flat": lambda: vt.Aircraft(surfaces=[_wing()]),
    "tapered": lambda: vt.Aircraft(surfaces=[_tapered_wing()]),
    "dihedral": lambda: vt.Aircraft(surfaces=[_wing(dihedral_deg=10.0)]),
    # A very small dihedral: the span directions differ by about 2e-6, so a
    # tolerance-based "all directions equal" exit would wrongly give 0 deg.
    "small_dihedral": lambda: vt.Aircraft(surfaces=[_wing(dihedral_deg=1e-4)]),
    "gull": lambda: vt.Aircraft(surfaces=[_wing(sections=_gull_sections())]),
    "joined": _joined_aircraft,
    "winglet": _winglet_aircraft,
}


def _lattice(geometry, collocation, n_chord):
    ac = geometry()
    settings = vt.SolverSettings(n_panels=10)
    return vt.build_lattice(ac, settings, collocation=collocation, n_chord=n_chord)


@pytest.mark.parametrize("collocation,n_chord", [("vlm", 4), ("llt", 1)])
@pytest.mark.parametrize("kind", sorted(GEOMETRIES))
def test_fold_angles_match_the_scalar_reference(kind, collocation, n_chord):
    lat = _lattice(GEOMETRIES[kind], collocation, n_chord)
    lat.geom_cache.pop("convergence_fold_angles", None)
    expected = _reference_fold_angles(lat)
    got = T.lattice_fold_angles(lat)
    assert got == expected


def test_fold_angles_of_a_dihedral_wing_are_twice_the_dihedral():
    lat = _lattice(GEOMETRIES["dihedral"], "vlm", 4)
    lat.geom_cache.pop("convergence_fold_angles", None)
    assert T.lattice_fold_angles(lat)["root"] == pytest.approx(20.0)
    assert T.lattice_fold_angles(None) == {"root": 0.0, "junction": 0.0, "interior": 0.0}


@pytest.mark.parametrize("collocation,n_chord", [("vlm", 4), ("llt", 1)])
def test_fold_angles_with_non_finite_span_directions(collocation, n_chord):
    """A non-finite span direction goes through the scalar path, with the same max semantics."""
    lat = _lattice(GEOMETRIES["dihedral"], collocation, n_chord)
    span = lat.surfaces[0].strip_span_def
    span = np.array(span, dtype=float)
    span[1, 0], span[2, 2], span[-2, 1] = np.nan, np.inf, -np.inf
    lat.surfaces[0].strip_span_def = span
    lat.geom_cache.pop("convergence_fold_angles", None)
    expected = _reference_fold_angles(lat)
    lat.geom_cache.pop("convergence_fold_angles", None)
    got = T.lattice_fold_angles(lat)
    assert got == expected or (
        all((g == e) or (math.isnan(g) and math.isnan(e)) for g, e in zip(got.values(), expected.values())))
