# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The agent work estimates of the unsteady tools cover the counted kernel work.

The budget unit is one influence-kernel evaluation for one target and one
source ring (see ``_check_call_work``). The test counts the ring-pair
evaluations of the vortex-ring kernels and the LU factorisations of real
calls, and checks that the estimate of the agent tool is not below the
count and not far above it. The estimates were too low before: the
dynamic-derivative estimate left out the wake, the ground images, the
controls and the loaded-mean-state matrices, and the time-march estimate
left out the ground images and the factorisations in ground effect.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.linalg as sl

import ventorum as vt
import ventorum.aero.vortex as vortex_mod
import ventorum.aero.vortex_ring as vortex_ring_mod
import ventorum.unsteady.harmonic as harmonic_mod
import ventorum.unsteady.rings as rings_mod
import ventorum.unsteady.tail as tail_mod
import ventorum.unsteady.timedomain as timedomain_mod
from ventorum import gpu
from ventorum.agent.tools import _harmonic_work, _lu_work, _time_march_work


@pytest.fixture
def counter(monkeypatch):
    """Count ring-pair kernel evaluations and LU work of the CPU solvers."""
    old_dev = gpu.get_device()
    gpu.set_device("cpu")
    box = {"work": 0.0, "depth": 0}

    # Count only the outermost kernel call: a ring kernel may call another
    # counted kernel (for example the fused sum calls ring_velocity, which
    # calls segment_velocity on the numpy backend).
    def counted(fn, work):
        def wrapped(*args, **kwargs):
            if box["depth"] == 0:
                box["work"] += work(*args)
            box["depth"] += 1
            try:
                return fn(*args, **kwargs)
            finally:
                box["depth"] -= 1
        return wrapped

    def ring_counted(fn, corner_arg):
        return counted(fn, lambda P, *args: (np.asarray(P).reshape(-1, 3).shape[0]
                                             * np.asarray(args[corner_arg]).reshape(-1, 4, 3).shape[0]))

    def segment_counted(fn):
        return counted(fn, lambda P, A, *args: (np.asarray(P).reshape(-1, 3).shape[0]
                                                * np.asarray(A).reshape(-1, 3).shape[0] / 4.0))

    rni = ring_counted(vortex_ring_mod.ring_normal_influence, 1)
    rv = ring_counted(vortex_ring_mod.ring_velocity, 0)
    rvs = ring_counted(vortex_ring_mod._ring_velocity_sum, 0)
    sv = segment_counted(vortex_mod.segment_velocity)
    for mod in (vortex_ring_mod, harmonic_mod, timedomain_mod, rings_mod, tail_mod):
        if hasattr(mod, "ring_normal_influence"):
            monkeypatch.setattr(mod, "ring_normal_influence", rni)
        if hasattr(mod, "ring_velocity"):
            monkeypatch.setattr(mod, "ring_velocity", rv)
        if hasattr(mod, "_ring_velocity_sum"):
            monkeypatch.setattr(mod, "_ring_velocity_sum", rvs)
        if hasattr(mod, "segment_velocity"):
            monkeypatch.setattr(mod, "segment_velocity", sv)
    lu_factor, solve = sl.lu_factor, sl.solve

    def lu_counted(a, *args, **kwargs):
        box["work"] += _lu_work(np.asarray(a).shape[0])
        return lu_factor(a, *args, **kwargs)

    def solve_counted(a, b, *args, **kwargs):
        box["work"] += _lu_work(np.asarray(a).shape[0])
        return solve(a, b, *args, **kwargs)

    monkeypatch.setattr(sl, "lu_factor", lu_counted)
    monkeypatch.setattr(sl, "solve", solve_counted)
    yield box
    gpu.set_device(old_dev)


def _aircraft(with_flap: bool) -> vt.Aircraft:
    flaps = [vt.ControlSurface(name="flap", eta_start=0.5, eta_end=1.0, hinge_x_c=0.75, deflection=0.0)]
    wing = vt.LiftingSurface(
        name="wing", semi_span=3.0, n_panels=4, controls=flaps if with_flap else [],
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=0.5)],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=[0.25, 0.0, 0.0])
    ac.compute_reference_values()
    return ac


_SETT = vt.SolverSettings(n_panels=4, n_chord=4, chord_spacing="cosine")


@pytest.mark.parametrize("h_ground", [None, 0.5])
@pytest.mark.parametrize("with_flap", [False, True])
def test_time_march_estimate_covers_the_counted_work(counter, h_ground, with_flap):
    """The time-march estimate is between 1 and 2 times the counted work of a moving march."""
    ac = _aircraft(with_flap)
    cond = vt.FlightCondition(V_inf=25.0, alpha=math.radians(4.0), h=h_ground)
    kw = {"motion": {"pitch": lambda t: 0.01 * math.sin(20.0 * t)}}
    if with_flap:
        kw["controls"] = {"flap": lambda t: 0.02 * math.sin(20.0 * t)}
    for initial_wake, length in (("impulsive", None), ("steady", 5.0)):
        counter["work"] = 0.0
        vt.time_response(ac, cond, _SETT, n_steps=15, initial_wake=initial_wake, initial_wake_length=length, **kw)
        est = _time_march_work(
            ac, _SETT, cond, n_steps=15, t_end_s=None, dt_s=None,
            initial_wake=initial_wake, initial_wake_length_m=length,
        )
        assert counter["work"] <= est <= 2.0 * counter["work"], (initial_wake, est, counter["work"])


@pytest.mark.parametrize("h_ground", [None, 0.5])
@pytest.mark.parametrize("with_flap", [False, True])
def test_harmonic_estimate_covers_the_counted_work(counter, h_ground, with_flap):
    """The dynamic-derivative estimate is between 1 and 2 times the counted work at a loaded state."""
    ac = _aircraft(with_flap)
    cond = vt.FlightCondition(V_inf=25.0, alpha=math.radians(4.0), h=h_ground)
    controls = ("flap",) if with_flap else ()
    for k, wake_chords in (([0.1], 5.0), ([0.05, 0.2, 0.4], 15.0)):
        counter["work"] = 0.0
        vt.dynamic_derivatives(ac, cond, _SETT, k=k, wake_chords=wake_chords, controls=controls)
        est = _harmonic_work(ac, _SETT, cond, n_k=len(k), wake_chords=wake_chords, n_controls=len(controls))
        assert counter["work"] <= est <= 2.0 * counter["work"], (k, wake_chords, est, counter["work"])


@pytest.mark.parametrize("h_ground", [None, 0.5])
def test_indicial_and_free_flight_estimates_cover_the_counted_work(counter, h_ground):
    """The indicial estimate (two marches) and the free-flight estimate (20 sub-iterations) are upper bounds."""
    ac = _aircraft(False)
    cond = vt.FlightCondition(V_inf=25.0, alpha=math.radians(4.0), h=h_ground)
    counter["work"] = 0.0
    vt.indicial_response(ac, cond, _SETT, kind="alpha", s_end=6.0)
    t_end = 6.0 * float(ac.c_ref) / (2.0 * 25.0)
    est = _time_march_work(ac, _SETT, cond, n_steps=None, t_end_s=t_end, dt_s=None, n_marches=2)
    assert counter["work"] <= est

    counter["work"] = 0.0
    vt.free_flight(ac, cond, _SETT, mass=80.0, inertia=np.diag([16.0, 24.0, 36.0]), dofs=("z", "pitch"), n_steps=15)
    est = 20 * _time_march_work(ac, _SETT, cond, n_steps=15, t_end_s=None, dt_s=None)
    assert counter["work"] <= est


@pytest.mark.parametrize("kernel", ["auto", "numpy"])
@pytest.mark.parametrize("n_chord", [4, 8])
@pytest.mark.parametrize("h_ground", [None, 0.5])
@pytest.mark.parametrize("with_flap", [False, True])
def test_harmonic_estimate_covers_a_short_wake(counter, monkeypatch, h_ground, with_flap, n_chord, kernel):
    """With one wake row the fixed bound and mean-state work dominates; the estimate still covers it.

    Regression: in ground effect the image work grows with n_bound^2 times
    the chordwise count. The estimate was up to 10 % low with 8 chordwise
    panels, and with the numpy kernels (VENTORUM_KERNEL=numpy) also with 4.
    """
    monkeypatch.setattr(vortex_mod, "_kernel_backend", vortex_mod._kernel_backend)
    vortex_mod.set_kernel_backend(kernel)
    sett = vt.SolverSettings(n_panels=4, n_chord=n_chord, chord_spacing="cosine")
    ac = _aircraft(with_flap)
    cond = vt.FlightCondition(V_inf=25.0, alpha=math.radians(4.0), h=h_ground)
    controls = ("flap",) if with_flap else ()
    counter["work"] = 0.0
    vt.dynamic_derivatives(ac, cond, sett, k=[0.1], wake_chords=0.1, controls=controls)
    est = _harmonic_work(ac, sett, cond, n_k=1, wake_chords=0.1, n_controls=len(controls))
    assert counter["work"] <= est <= 4.0 * counter["work"], (est, counter["work"])


@pytest.mark.parametrize("h_ground", [None, 0.5])
@pytest.mark.parametrize("with_flap", [False, True])
def test_free_flight_steady_start_estimate_covers_one_step(counter, h_ground, with_flap):
    """A steady start with one step and one sub-iteration stays within the free-flight estimate."""
    ac = _aircraft(with_flap)
    cond = vt.FlightCondition(V_inf=25.0, alpha=math.radians(4.0), h=h_ground)
    kw = {"controls": {"flap": lambda t: 0.02 * math.sin(20.0 * t)}} if with_flap else {}
    counter["work"] = 0.0
    vt.free_flight(ac, cond, _SETT, mass=250.0, inertia=np.diag([50.0, 75.0, 100.0]), dofs=("z", "pitch"),
                   n_steps=1, max_subiterations=1, initial_wake="steady", initial_wake_length=2.0, **kw)
    est = _time_march_work(ac, _SETT, cond, n_steps=1, t_end_s=None, dt_s=None,
                           initial_wake="steady", initial_wake_length_m=2.0)
    assert counter["work"] <= est, (est, counter["work"])
