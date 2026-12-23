# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Mesh warning of surfaces that meet with strips of very different width.

The half-cosine spacing makes narrow strips at each tip, also where another
surface starts there. The wide first strip of the other surface then meets a
strip that is up to about 100 times narrower. The leg of each strip has the
core radius of its own strip, so the two legs at the common edge do not cancel
at the control points of the narrow strips, and the lift is too low. The
lattice gives a mesh warning, and each solver puts it into its trust notes.
The automatic spacing gives the strips at a joint one width
(``tests/test_joint_spacing.py``), so these cases set the spacing.
"""

from __future__ import annotations

import math
import re
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.core import trust as T
from ventorum.geometry import lattice as L
from ventorum.geometry.lattice import build_lattice
from ventorum.geometry.transform import transform_lattice
from ventorum.solvers.factory import make_solver

NOTE = "Strip widths at a joint"
SEMI_SPAN = 3.0


def _surface(name, semi_span, y=0.0, z=0.0, symmetric=True, chord=1.0, **kw):
    return vt.LiftingSurface(name=name, semi_span=semi_span, position=np.array([0.0, y, z]), is_symmetric=symmetric,
                             sections=[vt.WingSection(0.0, chord), vt.WingSection(1.0, chord)], **kw)


def _aircraft(*surfaces):
    return vt.Aircraft(surfaces=list(surfaces), S_ref=2 * SEMI_SPAN, b_ref=2 * SEMI_SPAN, c_ref=1.0)


def _one_wing(**kw):
    return _aircraft(_surface("wing", SEMI_SPAN, **kw))


def _three_parts(inner="half-cosine", outer="half-cosine"):
    part = _surface("outer", 1.5, y=1.5, symmetric=False, spacing=outer)
    return _aircraft(_surface("inner", 1.5, spacing=inner), part, part.mirrored())


def _t_tail():
    fin = _surface("fin", 1.5, symmetric=False, dihedral=math.radians(90.0), spacing="half-cosine")
    return _aircraft(fin, _surface("tail", 1.5, z=1.5, spacing="half-cosine"))


def _solve(aircraft, solver="vlm", n_panels=16, **kw):
    return vt.analyze(aircraft, vt.FlightCondition(alpha=0.05), vt.SolverSettings(solver_type=solver, n_panels=n_panels, **kw))


def _quiet(aircraft, solver="vlm", n_panels=16, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _solve(aircraft, solver, n_panels, **kw)


def _notes(result):
    return [w for w in result.totals.trust.warnings if w.startswith(NOTE)]


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_narrow_strips_at_the_joint_give_the_note(solver):
    """One note names the two surfaces, the two widths and their ratio. It is also a run-time warning."""
    with pytest.warns(RuntimeWarning, match=NOTE):
        result = _solve(_three_parts(), solver)
    (note,) = _notes(result)
    lattice = result.details["lattice"]
    width = {sf.name: lattice.width[sf.strips] for sf in lattice.surfaces}
    narrow, wide = width["inner"][-1], width["outer"][0]
    assert "'inner'" in note and "'outer'" in note
    numbers = [float(v) for v in re.findall(r"([\d.]+) m and ([\d.]+) m wide, a factor of ([\d.]+)", note)[0]]
    np.testing.assert_allclose(numbers, [narrow, wide, wide / narrow], rtol=5e-3)
    assert wide / narrow > 20.0


def test_the_note_does_not_change_the_score():
    trust = _quiet(_three_parts()).totals.trust
    kept = [w for w in trust.warnings if not w.startswith(NOTE)]
    assert len(kept) == len(trust.warnings) - 1
    both = [T.evaluate_aerodynamic_trust(AR=6.0, CL=0.2, CDi=0.002, notes=notes, solver_type="vlm")
            for notes in (kept, trust.warnings)]
    assert (both[0].score, both[0].rating, both[0].factors) == (both[1].score, both[1].rating, both[1].factors)


def test_the_fin_of_a_t_tail_meets_the_root_edge_of_the_tail():
    """The root edge of a symmetric surface is inside the surface: its narrower strip counts."""
    (note,) = _notes(_quiet(_t_tail()))
    assert "'fin'" in note and "'tail'" in note


def test_surfaces_with_similar_strips_give_no_note():
    half = _surface("half", SEMI_SPAN, symmetric=False)
    cases = [_one_wing(), _three_parts("uniform"), _three_parts("auto", "auto"), _aircraft(half, half.mirrored())]
    for aircraft in cases:
        assert not _notes(_quiet(aircraft))


def test_surfaces_that_do_not_meet_give_no_note():
    tail = _surface("tail", 0.5, z=0.5)
    tail.position = np.array([5.0, 0.0, 0.5])
    assert not _notes(_quiet(_aircraft(_surface("wing", SEMI_SPAN, spacing="uniform"), tail)))


@pytest.mark.parametrize("count, expected", [(15, False), (17, True)])
def test_the_limit_of_the_ratio(count, expected):
    """Even strips: 4 strips on the inner part, and *count* strips of the same total width on the outer part."""
    outer = _surface("outer", 1.5, y=1.5, symmetric=False, spacing="uniform", n_panels=count)
    aircraft = _aircraft(_surface("inner", 1.5, spacing="uniform", n_panels=4), outer, outer.mirrored())
    assert L.JOINT_WIDTH_RATIO_MAX == 4.0
    assert bool(_notes(_quiet(aircraft))) is expected


def test_the_worst_joint_gives_the_note():
    """Two joints pass the limit: the note gives the larger ratio."""
    middle = _surface("middle", 1.0, y=1.0, symmetric=False, n_panels=10, spacing="uniform")
    outer = _surface("outer", 1.0, y=2.0, symmetric=False, n_panels=60, spacing="uniform")
    inner = _surface("inner", 1.0, n_panels=100, spacing="uniform")
    (note,) = _notes(_quiet(_aircraft(inner, middle, middle.mirrored(), outer, outer.mirrored())))
    assert "'inner'" in note and "'middle'" in note and "a factor of 10 " in note


def test_a_cached_and_a_moved_lattice_keep_the_note():
    aircraft = _three_parts()
    first = _quiet(aircraft)
    with pytest.warns(RuntimeWarning, match=NOTE):
        second = _solve(aircraft)
    assert _notes(second) == _notes(first)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lattice = build_lattice(aircraft, vt.SolverSettings(n_panels=16))
    moved = transform_lattice(lattice, translation=np.array([0.0, 0.0, 1.0]))
    assert [m for m in moved.mesh_warnings if m.startswith(NOTE)] == _notes(first)


def test_the_statements_of_the_note():
    """The lift is several percent too low and the drag at one lift more than 10 % too low, also with more panels.

    Strips of about the same width at the joint remove the error.
    """
    one = _quiet(_one_wing(), n_panels=64).totals
    factor = one.CDi / one.CL**2
    for count in (16, 32):
        parts = _quiet(_three_parts(), n_panels=count).totals
        assert -0.06 < parts.CL / one.CL - 1.0 < -0.03
        assert parts.CDi / parts.CL**2 < 0.9 * factor
        even = _quiet(_three_parts("uniform"), n_panels=count).totals
        assert even.CL == pytest.approx(one.CL, rel=2e-3)
        assert even.CDi / even.CL**2 == pytest.approx(factor, rel=5e-3)


@pytest.mark.gpu
def test_a_gpu_sweep_gives_the_note():
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    device = gpu.get_device()
    gpu.set_device("gpu")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = make_solver("vlm").solve_sweep(_three_parts(), vt.FlightCondition(),
                                                     vt.SolverSettings(n_panels=16, n_chord=2), np.array([0.02, 0.05]))
    finally:
        gpu.set_device(device)
    assert [r.details["device"] for r in results] == ["gpu", "gpu"]
    assert [len(_notes(r)) for r in results] == [1, 1]
