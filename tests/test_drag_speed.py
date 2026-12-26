"""Profile drag with the local speed |W| of each section (:mod:`ventorum.aero.drag_speed`)."""

from __future__ import annotations

import importlib
import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.drag_speed import drag_speed
from ventorum.aero.system import freestream_direction

V = 30.0


@pytest.fixture(autouse=True)
def _on_cpu():
    """Run the tests on the CPU; a GPU test selects the GPU itself."""
    old_dev, old_prec = gpu.get_device(), gpu._precision
    gpu.set_device("cpu")
    yield
    gpu.set_device(old_dev)
    gpu.set_precision(old_prec)


def _wing(ar: float = 8.0, sweep: float = 0.0, dihedral: float = 0.0, airfoil=None) -> vt.Aircraft:
    """Return a wing with a 1 m chord, a straight quarter-chord line, sweep [deg] and dihedral [deg]."""
    semi = 0.5 * ar
    x_tip, z_tip = semi * math.tan(math.radians(sweep)), semi * math.tan(math.radians(dihedral))
    af = vt.LinearAirfoil(Cd0=0.01) if airfoil is None else airfoil
    wing = vt.LiftingSurface(name="Wing", semi_span=semi, sections=[
        vt.WingSection(0.0, 1.0, x_le=-0.25, z_le=0.0, airfoil=af),
        vt.WingSection(1.0, 1.0, x_le=x_tip - 0.25, z_le=z_tip, airfoil=af)])
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    return ac


def _solve(ac, solver="vlm", alpha=6.0, beta=0.0, h=None, n=20, n_chord=1):
    cond = vt.FlightCondition(V_inf=V, alpha=math.radians(alpha), beta=math.radians(beta), h=h)
    st = vt.SolverSettings(solver_type=solver, n_panels=n, n_chord=n_chord, tolerance=1e-10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.analyze(ac, cond, st)


def _speed(r) -> np.ndarray:
    """Return the speed |W| [m/s] of each strip of a result."""
    lat = r.details["lattice"]
    gamma = r.details["gamma"].reshape(lat.n_strips, lat.n_chord).sum(1)
    d = freestream_direction(r.condition.alpha, r.condition.beta)
    wd = np.asarray(r.details["wake_dir"], dtype=float)
    return drag_speed(lat, gamma[None], [r.condition], [r.details["ground"]], wd[None], r.details["ref_point"],
                      (V * d)[None])[0]


def _section_drag(r) -> np.ndarray:
    """Return c ds Cd [m^2] of each strip of a result."""
    sp = r.spanwise if isinstance(r.spanwise, list) else [r.spanwise]
    lat = r.details["lattice"]
    return lat.chord * lat.width * np.concatenate([x.Cd_profile for x in sp])


def _factor(r, ac) -> float:
    """Return CDp over the profile drag with the free-stream dynamic pressure [-]."""
    return r.totals.CDp * ac.S_ref / float(_section_drag(r).sum())


def test_total_is_the_section_drag_with_the_section_speed() -> None:
    """CDp is the sum of 1/2 rho |W|^2 c ds Cd over the strips."""
    ac = _wing(sweep=30.0)
    r = _solve(ac, alpha=8.0)
    s = _speed(r) / V
    assert r.totals.CDp == pytest.approx(float((s * s * _section_drag(r)).sum()) / ac.S_ref, rel=1e-12)


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_sideslip_keeps_the_whole_speed(solver) -> None:
    """In sideslip the profile drag uses |W|, not the speed in the section plane (cos(beta)^2 of the drag)."""
    ac = _wing()
    r = _solve(ac, solver, alpha=4.0, beta=20.0)
    assert _factor(r, ac) == pytest.approx(1.0, abs=5e-3)
    assert math.cos(math.radians(20.0)) ** 2 < 0.89   # the speed in the section plane would give this factor


def test_long_wing_near_the_ground_has_the_image_speed() -> None:
    """Mid-span of a long wing: |W| = V - Gamma / (4 pi h), the image of the bound vortex (lumped vortex)."""
    ac = _wing(ar=40.0)
    r = _solve(ac, alpha=4.0, h=1.0)
    lat, ground = r.details["lattice"], r.details["ground"]
    mid = int(np.argmin(np.abs(lat.qc_mid[:, 1] - 0.2)))
    height = float(ground.height(lat.qc_mid[mid]))
    gamma = float(r.details["gamma"][mid])
    expected = V - gamma / (4.0 * math.pi * height)
    assert gamma / (4.0 * math.pi * height) > 0.015 * V
    assert _speed(r)[mid] == pytest.approx(expected, abs=2e-3 * V)
    assert _factor(r, ac) < 0.98


@pytest.mark.parametrize("solver,n_chord", [("vlm", 1), ("vlm", 4), ("linear", 1), ("nonlinear", 1)])
def test_ground_polar_image_acts_once(solver, n_chord) -> None:
    """A polar of a ground height holds the image of its section, so |W| leaves it out."""
    alpha = np.radians(np.linspace(-15.0, 20.0, 71))
    cl = 2.0 * math.pi * 0.95 * np.sin(alpha)
    polar = vt.TabulatedAirfoil(alpha=alpha, Cl_data=cl, Cl_circulation_data=cl, Cd_data=0.01 + 0.0 * alpha,
                                h_over_c=1.2)
    r = _solve(_wing(ar=40.0, airfoil=polar), solver, alpha=4.0, h=1.2, n=20, n_chord=n_chord)
    lat, ground = r.details["lattice"], r.details["ground"]
    mid = int(np.argmin(np.abs(lat.qc_mid[:, 1] - 0.2)))
    assert float(ground.height(lat.qc_mid[mid])) == pytest.approx(1.2, rel=1e-12)
    # Without the removal, the image lowers |W| by about 1.5 percent of V here.
    assert _speed(r)[mid] == pytest.approx(V, abs=3e-3 * V)


@pytest.mark.parametrize("sweep,dihedral", [(30.0, 0.0), (0.0, 10.0), (30.0, 10.0)])
def test_speed_converges_with_the_mesh(sweep, dihedral) -> None:
    """In symmetric flow and with equal strip widths, a swept or bent vortex lattice has no singular strip at the kink."""
    ac = _wing(sweep=sweep, dihedral=dihedral)
    factors = []
    for n in (12, 48):
        r = _solve(ac, n=n, alpha=8.0)
        assert np.max(_speed(r)) < 1.05 * V
        factors.append(_factor(r, ac))
    assert factors[1] == pytest.approx(factors[0], abs=1.5e-3)


@pytest.mark.parametrize("solver", ["vlm", "nonlinear"])
@pytest.mark.parametrize("sweep,dihedral", [(30.0, 0.0), (0.0, 10.0), (30.0, 10.0), (0.0, 30.0)])
def test_drag_converges_with_the_mesh_in_sideslip(sweep, dihedral, solver) -> None:
    """In sideslip, the drag factor and the speed of the strips converge with the solution.

    One exception: the strips at a kink of a vortex lattice (the manual states
    it), so the test of the lattice leaves out the root region. On a bent wing
    the circulation itself converges slowly (CL changes by some tenths of a
    percent for each doubling of the strips), and the factor follows it."""
    ac = _wing(sweep=sweep, dihedral=dihedral)
    factors = []
    for n in (48, 96):
        r = _solve(ac, solver, n=n, alpha=8.0, beta=20.0)
        y = np.abs(r.details["lattice"].qc_mid[:, 1])
        strips = y > 0.15 * y.max() if solver == "vlm" else np.ones(y.size, dtype=bool)
        assert np.max(_speed(r)[strips]) < 1.05 * V
        factors.append(_factor(r, ac))
    assert factors[1] == pytest.approx(factors[0], abs=1e-3)


def _kernel_calls(monkeypatch) -> dict:
    """Count the calls of the horseshoe kernels that run; return the counter."""
    count = {"n": 0}
    names = ("induced_velocity", "velocity_tensor_unknowns", "influence_matrix", "_induced_velocity_batch",
             "_induced_uniform_batch")
    for module in ("ventorum.aero.vortex", "ventorum.solvers.core", "ventorum.aero.loads", "ventorum.aero.drag_speed"):
        module = importlib.import_module(module)
        for name in names:
            real = module.__dict__.get(name)
            if real is None:
                continue

            def counted(*args, _real=real, **kwargs):
                out = _real(*args, **kwargs)
                count["n"] += out is not None   # a batched kernel that does not run returns None
                return out

            monkeypatch.setattr(module, name, counted)
    return count


@pytest.mark.parametrize("solver,low_memory", [("linear", False), ("nonlinear", False), ("nonlinear", True)])
@pytest.mark.parametrize("state", [dict(beta=math.radians(8.0)), dict(p=0.6, q=0.3, r=0.2), dict(h=2.5)],
                         ids=["sideslip", "rates", "ground"])
def test_lifting_line_drag_takes_the_velocity_of_the_solve(monkeypatch, solver, low_memory, state) -> None:
    """The profile drag of a lifting line adds no kernel call, and it has the speed of drag_speed."""
    calls = _kernel_calls(monkeypatch)
    settings = vt.SolverSettings(solver_type=solver, n_panels=16, tolerance=1e-10, nonlinear_low_memory=low_memory)
    condition = vt.FlightCondition(V_inf=V, alpha=math.radians(5.0), **state)
    runs = {}
    for cd0 in (0.0, 0.01):
        ac = _wing(sweep=30.0, airfoil=vt.LinearAirfoil(Cd0=cd0))
        line = vt.solvers.factory.make_solver(solver)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calls["n"] = 0
            single = line.solve(ac, condition, settings)
            sweep = line.solve_sweep(ac, condition, settings, np.radians([3.0, 6.0]))
        runs[cd0] = (calls["n"], [single, *sweep], ac)
    without, (with_drag, results, ac) = runs[0.0][0], runs[0.01]
    assert with_drag == without > 0
    for r in results:
        speed = _speed(r) / V
        assert r.totals.CDp == pytest.approx(float((speed * speed * _section_drag(r)).sum()) / ac.S_ref, rel=1e-12)


@pytest.mark.parametrize("h", [None, 1.0])
def test_no_step_at_zero_dihedral(h) -> None:
    """A swept, twisted vortex lattice has no step of CDp at zero dihedral: the strip normal keeps the sweep."""
    af = vt.LinearAirfoil(Cd0=0.01, alpha_L0=math.radians(-2.0))
    values = []
    for dihedral in (0.0, 1e-7):
        surface = vt.LiftingSurface(name="Wing", semi_span=4.0, sweep_le=math.radians(30.0), dihedral=dihedral,
                                    sections=[vt.WingSection(0.0, 1.0, airfoil=af),
                                              vt.WingSection(1.0, 1.0, twist=math.radians(4.0), airfoil=af)])
        r = _solve(vt.Aircraft(surfaces=[surface]), alpha=6.0, beta=10.0, h=h, n=10, n_chord=2)
        values.append(r.totals.CDp)
    assert values[1] == pytest.approx(values[0], rel=1e-7)


@pytest.mark.parametrize("h", [None, 1.2])
def test_lattice_and_lifting_lines_agree(h) -> None:
    """A lifting line and a vortex lattice of one wing give about the same speed."""
    ac = _wing(sweep=20.0, dihedral=5.0)
    factors = [_factor(_solve(ac, solver, alpha=6.0, h=h, n_chord=nc), ac)
               for solver, nc in (("vlm", 1), ("vlm", 4), ("linear", 1), ("nonlinear", 1))]
    assert np.ptp(factors) < 2e-3
    if h is not None:
        assert factors[0] < 0.98


def test_mirror_strips_keep_their_bits() -> None:
    """A symmetric state gives the same speed on the two halves to the last bit."""
    r = _solve(_wing(sweep=25.0), alpha=5.0, h=1.5)
    lat = r.details["lattice"]
    s = _speed(r)
    left = np.flatnonzero(~lat.strip_is_right)
    np.testing.assert_array_equal(s[left], s[lat.strip_mirror[left]])


def test_gradient_of_the_profile_drag_near_the_ground() -> None:
    """The adjoint gradients of CDp follow the speed: they agree with finite differences."""
    from ventorum.sensitivity.check import check_gradients

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = check_gradients(_wing(ar=6.0, dihedral=5.0), vt.FlightCondition(V_inf=V, alpha=0.1, h=1.0),
                              vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=2),
                              outputs=("CDp",), wrt=("alpha", "h"), n_directions=1)
    assert out["pass"], out["reasons"]


def test_drag_breakdown_plot_takes_the_strip_speed() -> None:
    """The profile part of the drag bar of each surface is q(|W|) c Cd ds, so the sum is CDp."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ventorum.visualization.distributions import plot_component_breakdown

    r = _solve(_wing(ar=6.0), alpha=8.0, h=1.0)
    figure = plot_component_breakdown(r)
    total = sum(patch.get_height() for patch in figure.axes[0].patches[1:])
    plt.close(figure)
    sw, = r.spanwise
    q = 0.5 * r.condition.rho * V**2
    s_ref = float(np.sum(r.details["lattice"].chord * r.details["lattice"].width))
    induced = float(np.sum(sw.local_lift * sw.alpha_i * r.details["lattice"].width))
    assert total - induced == pytest.approx(q * s_ref * r.totals.CDp, rel=1e-6)
    assert float(np.max(_speed(r))) < 0.999 * V


@pytest.mark.gpu
@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_gpu_gives_the_same_profile_drag(solver) -> None:
    """The GPU loads use the same section speed as the CPU loads (float64)."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    ac = _wing(sweep=30.0, dihedral=5.0)
    cpu = _solve(ac, solver, alpha=6.0, beta=4.0, h=1.5)
    gpu.set_device("gpu")
    gpu.set_precision("float64")
    dev = _solve(ac, solver, alpha=6.0, beta=4.0, h=1.5)
    assert dev.details["dispatch"]["device"] == "gpu"
    assert dev.totals.CDp == pytest.approx(cpu.totals.CDp, rel=1e-11)


@pytest.mark.gpu
@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_gpu_lifting_line_takes_the_velocity_of_the_solve(monkeypatch, solver) -> None:
    """The GPU loads of a lifting line need no velocity of their own, and they give the CPU drag."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    from ventorum.gpu import engine

    ac = _wing(sweep=30.0, dihedral=4.0)
    settings = vt.SolverSettings(solver_type=solver, n_panels=16, tolerance=1e-10)
    condition = vt.FlightCondition(V_inf=V, beta=math.radians(8.0), q=0.3, h=2.5)
    line = vt.solvers.factory.make_solver(solver)
    angles = np.radians([3.0, 6.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cpu = line.solve_sweep(ac, condition, settings, angles)
        gpu.set_device("gpu")
        gpu.set_precision("float64")
        monkeypatch.setattr(engine, "drag_pressure", lambda *a, **k: pytest.fail("a second velocity evaluation"))
        device = line.solve_sweep(ac, condition, settings, angles)
    assert all(r.details["dispatch"]["device"] == "gpu" for r in device)
    for r, s in zip(cpu, device):
        assert s.totals.CDp == pytest.approx(r.totals.CDp, rel=1e-10)
