"""Check the optional pressure loss at a blunt trailing edge."""

import dataclasses
import warnings

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.panel2d import coupling, vii
from ventorum.panel2d.viscous import solve_viscous


@pytest.mark.slow
@pytest.mark.parametrize("closed, height", [(True, None), (False, None), (False, 1.0)])
def test_base_drag_in_both_drag_estimates(closed, height):
    """With the option, add Hoerner's loss once to each estimate. Keep the wake join unchanged."""
    chord = 2.0  # m
    points = chord * airfoil("0012", closed_te=closed).repanel(n_panels=160).coords
    angle = 2.0  # deg
    system = coupling.build_coupling_system(points, angle, height=height, chord_ref=chord)
    setup = vii.CaseSetup(system, 1e6, 9.0, (1.0, 1.0), base_drag=True)
    result = vii.newton_solve([setup], [vii.initial_state(setup)])[0]
    assert result.converged, result.reason
    out = vii.case_outputs(setup, result.state, result.ue)
    sy = 2 * out["wake_theta"][-1] / chord * out["wake_ue"][-1] ** ((out["wake_H"][-1] + 5) / 2)
    gap = (points[0, 1] - points[-1, 1]) / chord
    base = 0.0 if closed else 0.135 * gap ** (4 / 3) / sy ** (1 / 3)
    assert out["Cd"] == pytest.approx(sy + base, rel=1e-12)

    # Integrate the square of the linear velocity on each wall panel.
    gamma = out["gamma"]
    left, right = gamma[:-1], gamma[1:]
    cp = 1.0 - (left**2 + left * right + right**2) / 3.0
    dx, dy = np.diff(points, axis=0).T
    a = np.radians(angle)
    pressure = cp @ (dx * np.sin(a) - dy * np.cos(a)) / chord
    assert out["Cd_pressure"] == pytest.approx(pressure + base, abs=1e-13)
    assert out["wake_theta"][0] == pytest.approx(out["theta"][[0, -1]].sum(), rel=1e-6)

    # The polar increment gives no pitching moment at the quarter chord.
    x, y = 0.5 * (points[:-1] + points[1:]).T
    moment = -cp @ ((x - 0.25 * chord) * dx + y * dy) / chord**2
    assert out["Cm"] == pytest.approx(moment, abs=1e-13)
    moved_ref = (0.5 * chord, 0.1 * chord)
    moved = vii.case_outputs(setup, result.state, result.ue, x_ref=moved_ref)
    normal = out["Cl"] * np.cos(a) + out["Cd_pressure"] * np.sin(a)
    axial = out["Cd_pressure"] * np.cos(a) - out["Cl"] * np.sin(a)
    assert moved["Cm"] == pytest.approx(moment + 0.25 * normal - 0.1 * axial, abs=1e-13)

    # The default (no option) reports the uncorrected values of the same
    # solution, and its moment transfer uses the wall pressure force only.
    plain = dataclasses.replace(setup, base_drag=False)
    off = vii.case_outputs(plain, result.state, result.ue)
    assert off["Cd"] == float(2.0 * out["wake_theta"][-1] * out["wake_ue"][-1]
                              ** (0.5 * (out["wake_H"][-1] + 5.0)) / chord)
    assert off["Cd_pressure"] == pytest.approx(pressure, abs=1e-13)
    assert off["Cm"] == out["Cm"]
    off_moved = vii.case_outputs(plain, result.state, result.ue, x_ref=moved_ref)
    normal = off["Cl"] * np.cos(a) + off["Cd_pressure"] * np.sin(a)
    axial = off["Cd_pressure"] * np.cos(a) - off["Cl"] * np.sin(a)
    assert off_moved["Cm"] == pytest.approx(moment + 0.25 * normal - 0.1 * axial, abs=1e-13)


def _solve(section, alpha, **kw):
    """Return a viscous solve at Re 1e6 without the solver warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solve_viscous(section, alpha, 1e6, **kw)


# Default open sections (121 points), Re 1e6. The stored values are the
# outputs of the solver before the base drag option was added: Cd,
# Cd_pressure and Cm per angle. The default path must keep them.
_DEFAULT_CASES = {
    "0012": (lambda: airfoil("0012", n_points=121), [0.0, 2.0], {},
             ([0.006001800610221917, 0.0063347299182597745],
              [0.0006497480146568243, 0.0008364429954259463],
              [1.7737547541862853e-16, 0.003884277310904339])),
    "4412 off quarter chord": (lambda: airfoil("4412", n_points=121), 4.0, {"moment_ref": (0.5, 0.05)},
                               ([0.007590967086433046], [0.0013579316359434296], [0.13118255244866853])),
    "2412 flap 5 deg": (lambda: airfoil("2412", n_points=121).with_flap(x_hinge=0.75, deflection=5.0), 2.0, {},
                        ([0.008204869796254639], [0.0013877879777776901], [-0.09911827888645756])),
    "0012 ground": (lambda: airfoil("0012", n_points=121), 2.0, {"height": 0.5},
                    ([0.006290092666713357], [0.0008566320466307786], [0.006956328837655249])),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(_DEFAULT_CASES))
def test_default_path_keeps_the_former_loads(name):
    """Without the option the loads of default open sections do not change.

    On the machine that stored the values the agreement is exact; the
    tolerance allows for other BLAS builds (the converged Newton solution
    in ground effect moved by more than 1e-12 on the Linux BLAS of CI). The
    same solution with the option on differs only by the base term.
    """
    make, alpha, kw, (cd, cdp, cm) = _DEFAULT_CASES[name]
    result = _solve(make(), alpha, **kw)
    assert np.all(result.converged), result.reason
    got = [np.atleast_1d(np.asarray(getattr(result, k), dtype=float)) for k in ("Cd", "Cd_pressure", "Cm")]
    for g, ref in zip(got, (cd, cdp, cm)):
        assert np.allclose(g, ref, rtol=1e-9, atol=1e-15)
    with_base = _solve(make(), alpha, base_drag=True, **kw)
    assert np.array_equal(np.asarray(with_base.Cl), np.asarray(result.Cl))
    increment = np.asarray(with_base.Cd) - np.asarray(result.Cd)
    assert np.all(increment > 0.0)
    assert np.allclose(np.asarray(with_base.Cd_pressure) - np.asarray(result.Cd_pressure), increment,
                       rtol=1e-9, atol=1e-15)


def test_base_drag_option_input_and_polar_key():
    """The option takes True or False only. The polar source keeps the default key."""
    from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource
    from ventorum.panel2d.viscous_batch import ViscousCase, _case, _seq_key

    with pytest.raises(TypeError, match="base_drag"):
        solve_viscous(airfoil("0012", n_points=61), 2.0, 1e6, base_drag="yes")
    section = airfoil("0012", n_points=61).coords
    default, on = _case(ViscousCase(section, 2.0, 1e6)), _case(ViscousCase(section, 2.0, 1e6, base_drag=True))
    assert _seq_key(default) != _seq_key(on)
    source = Ventorum2DPolarSource()
    assert "base_drag" not in source.describe()["options"]
    assert "base_drag" not in source.describe(base_drag=False)["options"]
    assert source.describe(base_drag=True)["options"]["base_drag"] is True
    with pytest.raises(TypeError, match="base_drag"):
        source.describe(base_drag=1)
