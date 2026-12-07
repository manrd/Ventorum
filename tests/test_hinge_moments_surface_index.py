# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests that hinge moments look up controls by surface index, not surface name."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.hinge import HingeMoment, hinge_moments
from ventorum.solvers.control_derivatives import control_derivatives


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _wing_and_tail(
    wing_name: str,
    tail_name: str,
    *,
    wing_controls: list[vt.ControlSurface] | None = None,
    tail_controls: list[vt.ControlSurface] | None = None,
    wing_panels: int = 8,
    tail_panels: int = 8,
) -> vt.Aircraft:
    wing = vt.LiftingSurface(
        name=wing_name,
        semi_span=4.0,
        sections=[vt.WingSection(0.0, 1.2), vt.WingSection(1.0, 0.8)],
        controls=wing_controls or [],
        n_panels=wing_panels,
    )
    tail = vt.LiftingSurface(
        name=tail_name,
        semi_span=1.6,
        position=np.array([4.5, 0.0, 0.3]),
        sections=[vt.WingSection(0.0, 0.6), vt.WingSection(1.0, 0.45)],
        controls=tail_controls or [],
        n_panels=tail_panels,
    )
    return vt.Aircraft(name="WingTail", surfaces=[wing, tail])


def _assert_bit_identical(a: list[HingeMoment], b: list[HingeMoment]) -> None:
    assert len(a) == len(b)
    for ma, mb in zip(a, b):
        assert ma.control == mb.control
        assert ma.side == mb.side
        assert ma.mode == mb.mode
        assert ma.deflection == mb.deflection
        assert ma.hinge_x_c == mb.hinge_x_c
        assert ma.H == mb.H
        assert ma.Ch == mb.Ch
        assert ma.S_f == mb.S_f
        assert ma.c_f == mb.c_f
        assert ma.n_strips == mb.n_strips


@pytest.mark.parametrize("solver_type,n_chord", [("vlm", 6), ("linear", 1)])
def test_tail_elevator_hinge_moment_duplicate_surface_names_bit_identical(solver_type, n_chord):
    """Wing and tail both named 'Wing', elevator on the tail: bit-identical to distinct names."""
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    st = vt.SolverSettings(solver_type=solver_type, n_panels=8, n_chord=n_chord)
    elev = vt.ControlSurface("elevator", 0.0, 1.0, hinge_x_c=0.7, deflection=np.radians(-5.0))

    ac_dup = _wing_and_tail("Wing", "Wing", tail_controls=[elev.clone()])
    ac_ref = _wing_and_tail("MainWing", "Tail", tail_controls=[elev.clone()])

    r_dup = _quiet(vt.analyze, ac_dup, cond, st)
    r_ref = _quiet(vt.analyze, ac_ref, cond, st)

    m_dup = hinge_moments(r_dup)
    m_ref = hinge_moments(r_ref)

    assert [m.surface for m in m_dup] == ["Wing", "Wing"]
    assert [m.surface for m in m_ref] == ["Tail", "Tail"]
    _assert_bit_identical(m_dup, m_ref)


@pytest.mark.parametrize("solver_type,n_chord", [("vlm", 6), ("linear", 1)])
def test_wing_aileron_hinge_moment_duplicate_surface_names_bit_identical(solver_type, n_chord):
    """Wing and tail both named 'Wing', aileron on the wing: bit-identical to distinct names."""
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    st = vt.SolverSettings(solver_type=solver_type, n_panels=8, n_chord=n_chord)
    ail = vt.ControlSurface(
        "aileron", 0.5, 1.0, hinge_x_c=0.75, deflection=np.radians(6.0), symmetric=False,
    )

    ac_dup = _wing_and_tail("Wing", "Wing", wing_controls=[ail.clone()])
    ac_ref = _wing_and_tail("MainWing", "Tail", wing_controls=[ail.clone()])

    r_dup = _quiet(vt.analyze, ac_dup, cond, st)
    r_ref = _quiet(vt.analyze, ac_ref, cond, st)

    m_dup = hinge_moments(r_dup)
    m_ref = hinge_moments(r_ref)

    assert [m.surface for m in m_dup] == ["Wing", "Wing"]
    assert [m.surface for m in m_ref] == ["MainWing", "MainWing"]
    _assert_bit_identical(m_dup, m_ref)

    # Also when the wing with the aileron is the second surface (surface index 1).
    ac_dup_rev = vt.Aircraft(name="TailWing", surfaces=[ac_dup.surfaces[1].clone(), ac_dup.surfaces[0].clone()])
    ac_ref_rev = vt.Aircraft(name="TailWing", surfaces=[ac_ref.surfaces[1].clone(), ac_ref.surfaces[0].clone()])
    _assert_bit_identical(
        hinge_moments(_quiet(vt.analyze, ac_dup_rev, cond, st)),
        hinge_moments(_quiet(vt.analyze, ac_ref_rev, cond, st)),
    )


def test_wing_aileron_and_tail_elevator_different_strip_counts_duplicate_names():
    """Both surfaces named 'Wing' with different panel counts and controls on both surfaces."""
    cond = vt.FlightCondition(V_inf=25.0, alpha=np.radians(3.0))
    st = vt.SolverSettings(solver_type="vlm", n_chord=6)
    ail = vt.ControlSurface(
        "aileron", 0.5, 1.0, hinge_x_c=0.75, deflection=np.radians(4.0), symmetric=False,
    )
    elev = vt.ControlSurface("elevator", 0.0, 1.0, hinge_x_c=0.7, deflection=np.radians(-3.0))

    ac_dup = _wing_and_tail(
        "Wing", "Wing",
        wing_controls=[ail.clone()],
        tail_controls=[elev.clone()],
        wing_panels=10,
        tail_panels=6,
    )
    ac_ref = _wing_and_tail(
        "MainWing", "Tail",
        wing_controls=[ail.clone()],
        tail_controls=[elev.clone()],
        wing_panels=10,
        tail_panels=6,
    )

    r_dup = _quiet(vt.analyze, ac_dup, cond, st)
    r_ref = _quiet(vt.analyze, ac_ref, cond, st)
    _assert_bit_identical(hinge_moments(r_dup), hinge_moments(r_ref))

    cd_dup = _quiet(control_derivatives, ac_dup, cond, st)
    cd_ref = _quiet(control_derivatives, ac_ref, cond, st)
    _assert_bit_identical([h.moment for h in cd_dup.hinge], [h.moment for h in cd_ref.hinge])
    for hd, hr in zip(cd_dup.hinge, cd_ref.hinge):
        assert hd.Ch_alpha == hr.Ch_alpha
        assert hd.Ch_delta == hr.Ch_delta


def test_ground_effect_tail_elevator_duplicate_surface_names_bit_identical():
    """Ground-effect transformed lattice keeps surface_index and matches distinct names."""
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=2.5)
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=6)
    elev = vt.ControlSurface("elevator", 0.0, 1.0, hinge_x_c=0.7, deflection=np.radians(-5.0))

    ac_dup = _wing_and_tail("Wing", "Wing", tail_controls=[elev.clone()])
    ac_ref = _wing_and_tail("MainWing", "Tail", tail_controls=[elev.clone()])

    r_dup = _quiet(vt.analyze, ac_dup, cond, st)
    r_ref = _quiet(vt.analyze, ac_ref, cond, st)
    _assert_bit_identical(hinge_moments(r_dup), hinge_moments(r_ref))


def test_mean_line_jump_masks_the_control_of_the_right_surface():
    """The strip-jump diagnostic of the trust score finds the control surface by index, not by name."""
    from types import SimpleNamespace

    from ventorum.core.trust import mean_line_strip_jump

    wing = SimpleNamespace(name="Wing", index=0, strips=slice(0, 4))
    tail = SimpleNamespace(name="Wing", index=1, strips=slice(4, 8))
    lattice = SimpleNamespace(
        geometric_camber=np.ones(8, dtype=bool), has_camber_offset=True, n_strips=8,
        eta=np.array([0.125, 0.375, 0.625, 0.875] * 2), surfaces=[wing, tail],
        control_info=[{"surface": "Wing", "surface_index": 1, "deflection_rad": 0.1,
                       "eta_start_eff": 0.5, "eta_end_eff": 1.0}],
    )
    wing_cl = SimpleNamespace(Cl=np.array([0.50, 0.50, 0.50, 0.50]))
    tail_cl = SimpleNamespace(Cl=np.array([0.20, 0.20, 0.20, 0.60]))  # jump at the tail flap only
    # The flap strips of the tail (and their neighbours) are left out, so no jump remains.
    assert mean_line_strip_jump(lattice, [wing_cl, tail_cl]) == 0.0


def test_moving_control_built_deflection_found_by_surface_index():
    """An absolute moving-control input subtracts the built deflection of its own surface, not of a namesake."""
    def aircraft(duplicate):
        surfaces = []
        for i, (span, chord, x, delta) in enumerate(((3.0, 1.0, 0.0, 5.0), (1.0, 0.5, 3.0, -3.0))):
            surfaces.append(vt.LiftingSurface(
                name="Wing" if duplicate else f"Surface{i}", semi_span=span,
                position=np.array([x, 0.0, 0.2 * i]),
                sections=[vt.WingSection(0.0, chord), vt.WingSection(1.0, chord)],
                controls=[vt.ControlSurface("flap", 0.0, 1.0, hinge_x_c=0.5, deflection=np.radians(delta))],
            ))
        return vt.Aircraft(surfaces=surfaces)

    condition = vt.FlightCondition(V_inf=25.0, alpha=np.radians(4.0))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=8)
    runs = [vt.time_response(aircraft(dup), condition, settings, n_steps=3, controls={"flap": lambda t: 0.0})
            for dup in (False, True)]
    np.testing.assert_array_equal(runs[1].CL, runs[0].CL)
    np.testing.assert_array_equal(runs[1].Cm, runs[0].Cm)
