"""The stall warnings of the lifting lines read the section lift on the speed |W_s| of their section relation."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.solvers.linear import LLTSettings

BETA = math.radians(20.0)
# A polar with its Cl maximum at 12 deg.
_ANGLES = np.radians(np.arange(-10.0, 25.0, 0.5))
_CL = np.where(_ANGLES <= np.radians(12.0), 2.0 * np.pi * _ANGLES,
               2.0 * np.pi * np.radians(12.0) - 3.0 * (_ANGLES - np.radians(12.0)))


@pytest.fixture(autouse=True)
def _on_cpu():
    old_dev, old_prec = gpu.get_device(), gpu._precision
    gpu.set_device("cpu")
    yield
    gpu.set_device(old_dev)
    gpu.set_precision(old_prec)


def _wing(airfoil) -> vt.Aircraft:
    """Return an AR 8 wing with 30 deg of quarter-chord sweep."""
    semi = 4.0
    tip = semi * math.tan(math.radians(30.0))
    wing = vt.LiftingSurface(name="Wing", semi_span=semi, sections=[
        vt.WingSection(0.0, 1.0, x_le=-0.25, airfoil=airfoil),
        vt.WingSection(1.0, 1.0, x_le=tip - 0.25, airfoil=airfoil)])
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    return ac


def _solve(ac, solver, alpha):
    settings = (LLTSettings(solver_type="linear", n_panels=20) if solver == "linear"
                else vt.SolverSettings(solver_type="nonlinear", n_panels=20, tolerance=1e-10))
    cond = vt.FlightCondition(V_inf=30.0, alpha=math.radians(alpha), beta=BETA)
    cls = vt.solvers.linear.LinearLLTSolver if solver == "linear" else vt.NonlinearLLTSolver
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls().solve(ac, cond, settings)


def _stall_warnings(r) -> list[str]:
    return [w for w in r.totals.trust.warnings if "stall" in w.lower()]


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_early_warning_one_degree_before_the_stall_in_sideslip(solver) -> None:
    """One degree before the stall the sections are above 90 % of Cl_max, while Cl on V is below 70 %."""
    ac = _wing(vt.TabulatedAirfoil(alpha=_ANGLES, Cl_data=_CL, Cd_data=0.008 + 0.0 * _ANGLES))
    r = _solve(ac, solver, 12.0)
    assert max(sw.Cl.max() for sw in r.spanwise) < 0.7 * _CL.max()
    assert [w for w in _stall_warnings(r) if w.startswith("Approaching section stall")]
    assert not _stall_warnings(_solve(ac, solver, 10.0))
    # The stall follows within 2 deg: strips of the nonlinear line pass the angle of Cl_max.
    after = _solve(ac, "nonlinear", 13.0)
    assert max(sw.alpha_eff.max() for sw in after.spanwise) > math.radians(12.0)


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_fixed_limit_of_linear_sections_reads_the_section_lift(solver) -> None:
    """A linear section has no stall in its polar. The fixed limit Cl 1.2 reads the section lift too."""
    ac = _wing(vt.LinearAirfoil(alpha_L0=math.radians(-4.0)))
    r = _solve(ac, solver, 9.0)
    assert max(np.abs(sw.Cl).max() for sw in r.spanwise) < 1.2
    assert max(np.abs(sw.alpha_eff).max() for sw in r.spanwise) < math.radians(12.0)
    [warning] = _stall_warnings(r)
    assert warning.startswith("Approaching section stall: peak section Cl=1.2")


@pytest.mark.gpu
@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_gpu_gives_the_same_stall_rating(solver) -> None:
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    ac = _wing(vt.TabulatedAirfoil(alpha=_ANGLES, Cl_data=_CL, Cd_data=0.008 + 0.0 * _ANGLES))
    cpu = _solve(ac, solver, 12.0)
    gpu.set_device("gpu")
    gpu.set_precision("float64")
    dev = _solve(ac, solver, 12.0)
    assert dev.details["dispatch"]["device"] == "gpu"
    assert dev.totals.trust.rating == cpu.totals.trust.rating
    assert _stall_warnings(dev) == _stall_warnings(cpu)
