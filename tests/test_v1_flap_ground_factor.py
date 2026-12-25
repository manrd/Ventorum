"""Independent checks of the V1 flap shift in ground effect.

Use the ratio of the changes in the zero-circulation angle. A ratio of
the lift increments alone still contains the change in lift slope.
"""

import numpy as np
import pytest
from scipy.optimize import brentq

from test_alpha_correction import GlauertSource
from ventorum import gpu
from ventorum.aero.system import ground_plane_from_condition
from ventorum.airfoil import airfoil
from ventorum.core.datatypes import (
    Aircraft, ControlSurface, FlightCondition, LiftingSurface, SolverSettings, WingSection,
)
from ventorum.geometry.controls import flap_effectiveness
from ventorum.panel2d.solver import solve_inviscid
from ventorum.panel2d.viscous import solve_viscous as solve_section
from ventorum.solvers.factory import make_solver
from ventorum.utils.parallel import blas_single_thread
from ventorum.viscous.alpha_correction import (
    GROUND_FLAP_REFERENCE_PANELS, _section_flap_shift, _thin_airfoil_zero_lift, _vlm_section_lines, solve_viscous,
)


def _wing(hinge, flap_deg, aspect=8.0, shape=None):
    """Keep the quarter chord of the 1 m wing at the origin for all angles [deg]."""
    return LiftingSurface(
        semi_span=0.5 * aspect, spacing="uniform",
        sections=[WingSection(y, 1.0, x_le=-0.25, shape=shape) for y in (0.0, 1.0)],
        controls=[ControlSurface("flap", 0.0, 1.0, hinge, np.radians(flap_deg))],
    )


def _strip(hinge, height, n_chord=8, spacing="uniform", angle_deg=0.0, flap_deg=0.0):
    """Build the lattice at the quarter-chord height [m] and attitude [deg]."""
    ac = Aircraft(surfaces=[_wing(hinge, flap_deg)])
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(angle_deg), h=height)
    settings = SolverSettings(n_panels=4, n_chord=n_chord, chord_spacing=spacing)
    lattice = make_solver("vlm").build(ac, settings, cond, None, np.zeros(3))
    ground = ground_plane_from_condition(lattice, cond, np.zeros(3))
    assert ground.height(lattice.qc_mid[0]) == pytest.approx(height, abs=1e-14)
    return ac, lattice, ground


def _factor(lattice, ground, hinge, panels=GROUND_FLAP_REFERENCE_PANELS, flap_deg=0.0):
    """Return the ratio [-] of section shifts at one panel count, for a small flap or for the angle *flap_deg*."""
    with blas_single_thread():
        free = _section_flap_shift(lattice, 0, hinge, None, panels)
        return _section_flap_shift(lattice, 0, hinge, ground, panels, flap_angle=-np.radians(flap_deg)) / free


@pytest.mark.parametrize("hinge", [0.60, 0.75, 0.90])
def test_channel_limit(hinge):
    """Check K. Rozhdestvensky, Basics of Aerodynamics in Extreme Ground Effect (2001), Eqs. 51 and 52.

    In the limit of zero side leakage, linearise the pressure about
    parallel flow. With u measured upstream from the trailing edge in
    chords, integrate u for pitch and min(u, 1 - hinge) for flap.
    Take the small-angle limit before the small-height limit.
    """
    limit = (1.0 - hinge**2) / flap_effectiveness(hinge)
    factors = []
    for height in (0.25, 0.05, 0.005):
        _, lattice, ground = _strip(hinge, height)
        factors.append(_factor(lattice, ground, hinge))
    print("channel", hinge, factors, limit)
    assert limit < factors[2] < factors[1] < factors[0] < 1.0
    assert factors[2] - limit < 0.03


@pytest.mark.parametrize("hinge", [0.60, 0.75, 0.90])
@pytest.mark.parametrize("spacing", ["uniform", "cosine"])
def test_reference_and_lattice_refinement(hinge, spacing):
    """Separate the V1 reference from the fitted chord grid at a positive attitude."""
    factors, cuts = [], []
    for n in (4, 16, 64):
        ac, lattice, ground = _strip(hinge, 0.2, n, spacing, angle_deg=4.0, flap_deg=5.0)
        strips = np.array([0])
        use = np.array([True])
        slope, zero, clean = _vlm_section_lines(lattice, strips, ground, use)
        _, free, clean_free = _vlm_section_lines(lattice, strips, None, use)
        cuts.append(float((zero - clean)[0] / (free - clean_free)[0]))
        ref = _thin_airfoil_zero_lift(lattice, ac, strips, slope, zero, clean, ground, use)[0]
        factors.append(float((clean - ref)[0] / (np.radians(5.0) * flap_effectiveness(hinge))))
    fine = _factor(lattice, ground, hinge, 1024, 5.0)
    print("grid", hinge, spacing, factors, cuts, fine)
    np.testing.assert_allclose(factors, _factor(lattice, ground, hinge, flap_deg=5.0), rtol=1e-12, atol=1e-14)
    assert abs(factors[0] - fine) < 0.0005
    assert abs(cuts[-1] - fine) < abs(cuts[0] - fine)
    assert abs(cuts[-1] - fine) < 0.003


def _vlm_factor(hinge, height, n_chord, spacing="uniform", aspect=80.0, step_deg=0.05):
    """Measure the midspan circulation response on a finite wing with a full-span flap."""
    settings = SolverSettings(n_panels=6, n_chord=n_chord, chord_spacing=spacing)
    solver = make_solver("vlm")

    def gamma(h, alpha_deg, flap_deg):
        condition = FlightCondition(V_inf=30.0, alpha=np.radians(alpha_deg), h=h)
        result = solver.solve(_wing(hinge, flap_deg, aspect), condition, settings)
        assert result.converged
        span = result.spanwise[0]
        return float(span.gamma[np.argmin(abs(span.y))])

    def shift(h):
        d = step_deg
        return (gamma(h, 0, d) - gamma(h, 0, -d)) / (gamma(h, d, 0) - gamma(h, -d, 0))

    return shift(height) / shift(None)


@pytest.mark.slow
@pytest.mark.parametrize("hinge", [0.60, 0.75, 0.90])
def test_midspan_circulation_of_a_wide_wing(hinge):
    """Check the factor with the full VLM solve, independent of the V1 strip equations."""
    height = 0.25
    _, lattice, ground = _strip(hinge, height)
    reference = _factor(lattice, ground, hinge)
    coarse = _vlm_factor(hinge, height, 4)
    fine = _vlm_factor(hinge, height, 32)
    print("vlm", hinge, reference, coarse, fine)
    assert abs(fine - reference) < abs(coarse - reference)
    assert abs(fine - reference) < 0.003


def _zero(shape, height, viscous, bracket):
    """Find the zero of the Ventorum-2D circulation lift in the interval [deg]."""
    def lift(angle):
        if viscous:
            result = solve_section(shape, angle, 1e6, height=height)
            assert result.converged, (height, angle, result.reason)
        else:
            result = solve_inviscid(shape, angle, height=height)
        return float(result.Cl_circulation)

    return brentq(lift, *bracket, xtol=1e-5)


def _section_factor(section, hinge, height, viscous):
    """Subtract the clean zero at each height before the division."""
    flap = section.with_flap(hinge, 2.0)

    def shift(h):
        # Even a symmetric section can have a positive zero near the wall.
        clean = _zero(section, h, viscous, (-1.0, 3.0))
        deflected = _zero(flap, h, viscous, (-2.5, 2.0))
        print("zeros (deg)", h, clean, deflected)
        assert deflected < clean
        return clean - deflected

    return shift(height) / shift(None)


@pytest.mark.slow
@pytest.mark.parametrize("hinge", [0.60, 0.75, 0.90])
def test_thin_section_pitch_curve(hinge):
    """Compare the inviscid NACA 0002 pitch curve with the flat reference at zero incidence."""
    _, lattice, ground = _strip(hinge, 0.25)
    reference = _factor(lattice, ground, hinge)
    inviscid = _section_factor(airfoil("0002", n_points=241), hinge, 0.25, False)
    print("inviscid", hinge, reference, inviscid)
    assert abs(inviscid - reference) < 0.002


@pytest.mark.slow
def test_viscous_section_pitch_curve():
    """Check the sign and size of the ground effect with the boundary layer at Re = 1e6."""
    _, lattice, ground = _strip(0.75, 0.25)
    reference = _factor(lattice, ground, 0.75)
    viscous = _section_factor(airfoil("0012", n_points=121), 0.75, 0.25, True)
    print("viscous", reference, viscous)
    assert 0.0 < reference - viscous < 0.06
    assert abs(viscous - reference) < abs(viscous - 1.0)


@pytest.mark.slow
@pytest.mark.gpu
def test_ground_polar_flap_reference_on_gpu(monkeypatch):
    """A height-aware polar must activate the same flap reference on the CPU and GPU."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    wing = _wing(0.75, 2.0, shape="0002")
    condition = FlightCondition(V_inf=30.0, alpha=0.0, h=0.25)
    settings = SolverSettings(n_panels=4, n_chord=16)
    monkeypatch.setattr(gpu, "_precision", "float64")
    values = []
    for device in ("cpu", "gpu"):
        monkeypatch.setattr(gpu, "_device", device)
        # This synthetic source supplies only one lift field.
        with pytest.warns(RuntimeWarning, match="no circulation lift"):
            result = solve_viscous(wing, condition, settings, GlauertSource(supports_ground=True), model="vlm")
        assert result.converged and result.details["dispatch"]["device"] == device
        values.append(result.details["alpha0_thin_airfoil"] / (-np.radians(2.0) * flap_effectiveness(0.75)))
    np.testing.assert_allclose(values[1], values[0], rtol=1e-12, atol=1e-14)
    assert np.all((values[0] > 0.8) & (values[0] < 0.95))
