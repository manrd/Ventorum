"""Small configurations shared by consistency tests; all lengths are in m."""

import numpy as np
import pytest

import ventorum as vt

CONFIGURATIONS = ("C1", "C2", "C3")
STEADY_SOLVERS = ("linear", "nonlinear", "vlm", "panel3d")
LATTICE_SOLVERS = tuple(s for s in STEADY_SOLVERS if s != "panel3d")


@pytest.fixture(autouse=True)
def cpu_float64():
    """Restore the global precision after each explicitly float64 CPU test."""
    old = vt.gpu.get_precision()
    vt.gpu.set_precision("float64")
    try:
        yield
    finally:
        vt.gpu.set_precision(old)


def steady_states(solvers=STEADY_SOLVERS, heights=(None, 0.15, 0.5, 2.0)):
    """List supported states; lifting lines require h_min/c >= 1."""
    return [(s, h) for s in solvers for h in heights
            if s not in ("linear", "nonlinear") or h is None or h >= 2.0]


def settings(solver="vlm", **overrides):
    """Return fixed CPU mesh settings, independent of automatic refinement."""
    values = dict(solver_type=solver, n_panels=4, n_chord=4, chord_spacing="uniform")
    values.update(overrides)
    return vt.SolverSettings(**values)


def condition(height=None, **overrides):
    """Return a low-speed state with angles in rad and height in m."""
    values = dict(V_inf=20.0, alpha=0.02, h=height)
    values.update(overrides)
    return vt.FlightCondition(**values)


def aircraft(configuration="C1", controls="none", *, solver="vlm", lateral=0.0, deflection=0.02):
    """Build a wing, a wing-tail pair, or a wing-tail-fin configuration.

    Lengths are in m. Control angles are in rad. C2 and C3 have wing sweep
    and dihedral. The 3D panel method uses symmetric NACA 0002 sections.
    """
    shape = "0002" if solver == "panel3d" else None

    def surface(name, span, chord, position, **kwargs):
        return vt.LiftingSurface(
            name=name, semi_span=span, position=np.array(position, dtype=float),
            sections=[vt.WingSection(0.0, chord, shape=shape), vt.WingSection(1.0, chord, shape=shape)],
            **kwargs,
        )

    wing = surface("wing", 3.0, 1.0, [0.0, 0.0, 0.0],
                   sweep_le=0.0 if configuration == "C1" else np.radians(8.0),
                   dihedral=0.0 if configuration == "C1" else np.radians(4.0))
    surfaces = [wing]
    if controls != "none":
        wing.controls = [vt.ControlSurface("flap", 0.0, 0.5, 0.75, deflection)]
    if controls == "multiple":
        wing.controls.append(vt.ControlSurface("aileron", 0.5, 1.0, 0.75, lateral, symmetric=False))
    if configuration in ("C2", "C3"):
        tail = surface("tail", 1.0, 0.5, [2.4, 0.0, 0.3])
        surfaces.append(tail)
        if controls == "multiple":
            tail.controls = [vt.ControlSurface("elevator", 0.0, 1.0, 0.75, -deflection)]
    if configuration == "C3":
        fin = surface("fin", 0.8, 0.5, [2.5, 0.0, 0.35], is_symmetric=False, dihedral=np.pi / 2.0)
        surfaces.append(fin)
        if controls == "multiple":
            fin.controls = [vt.ControlSurface("rudder", 0.0, 1.0, 0.75, lateral)]
    ac = vt.Aircraft(surfaces=surfaces, ref_point=np.array([0.25, 0.0, 0.0]))
    ac.compute_reference_values()
    return ac
