"""Joint chord and time refinement and the short-period mode of a thin wing."""

import numpy as np
import pytest
from test_panel3d_unsteady import _wing
from test_time_response import _wagner_jones
from test_unsteady_freeflight import _fit_damped_sinusoid, _short_period_linear_eigenvalue

import ventorum as vt


@pytest.mark.slow
def test_public_panel_default_against_wagner_and_finer_mesh():
    """Compare midspan lift with R. T. Jones (1940), NACA Report 681.

    Keep the span mesh fixed. Sample all grids at the same distances
    [semichords]. Use the steady load on each mesh to remove its lift slope.
    """
    ac = _wing(ar=40, section="0004", n_span=4)
    cond = vt.FlightCondition(V_inf=20.0, alpha=np.radians(2.0))
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=4, spacing="uniform")
    s = np.array([1, 2, 5, 10])
    jones = np.array([_wagner_jones(x) for x in s])
    ratios = []
    for nc in (16, 20, 32):
        options = {} if nc == 20 else {"resolution": nc / 20}
        response = vt.time_response(ac, cond, settings, n_steps=5 * nc, **options)
        steady = vt.time_response(ac, cond, settings, n_steps=1, initial_wake="steady", **options)
        assert response.n_chord == steady.n_chord == nc
        assert response.dt == pytest.approx(ac.c_ref / (nc * cond.V_inf))
        samples = nc * s // 2
        np.testing.assert_allclose(response.s[samples], s, rtol=1e-12)
        ratio = response.strip_cl[samples, 4] / steady.strip_cl[0, 4]
        print("Wagner n_chord, dt [s], lift ratios", nc, response.dt, ratio)
        assert np.all(np.diff(ratio) > 0)
        # The finite span lowers the steady lift relative to the 2D limit.
        assert np.max(abs(ratio - jones)) < 0.05
        ratios.append(ratio)
    coarse, default, fine = ratios
    assert np.linalg.norm(default - fine) < np.linalg.norm(coarse - fine)
    assert np.max(abs(default - fine)) < 0.01
    assert np.all(np.diff(abs(ratios - jones), axis=0) < 0)


@pytest.mark.slow
def test_trimmed_panel_short_period():
    """Compare the free heave and pitch mode with two lattice predictions.

    Use the linear model of Etkin and Reid (1996), chapters 4 and 6, with
    the harmonic derivatives at the first estimate of the mode frequency.
    Fit the same part of the pitch decay for both time marches. Use one
    explicit step [s] so that the fits have identical sampling.
    """
    ac = _wing(ar=8, section="0004", n_span=4)
    ac.surfaces[0].spacing = "half-cosine"
    ac.ref_point = np.array([-0.1, 0.0, 0.0])  # CG [m] ahead of the neutral point.
    cond = vt.FlightCondition(V_inf=25.0, alpha=0.0, rho=1.225)
    mass, iyy = 240.0, 40.0  # kg, kg m^2
    lattice = vt.SolverSettings(solver_type="vlm", n_chord=6, n_panels=4, chord_spacing="uniform")
    panel = vt.SolverSettings(solver_type="panel3d", n_panels=4)
    _, wd0, _, _ = _short_period_linear_eigenvalue(ac, cond, lattice, mass=mass, I_yy=iyy)
    mode, wd, _, zeta = _short_period_linear_eigenvalue(
        ac, cond, lattice, mass=mass, I_yy=iyy, k_eval=wd0 * ac.c_ref / (2 * cond.V_inf),
    )
    print("Linear omega_d [rad/s], zeta", wd, zeta)

    def free_mode(settings):
        inputs = dict(
            mass=mass, inertia=np.diag([80.0, iyy, 100.0]), initial_wake="steady",
            initial_wake_length=40.0, dt=ac.c_ref / (lattice.n_chord * cond.V_inf),
        )
        probe = vt.free_flight(ac, cond, settings, dofs=(), n_steps=1, **inputs)

        def thrust(t):
            return -probe.steady_force_imbalance_body, -probe.steady_moment_imbalance_body

        inputs.update(dofs=("z", "pitch"), thrust=thrust)
        trim = vt.free_flight(ac, cond, settings, n_steps=1, **inputs)
        assert np.max(abs(trim.initial_force_imbalance)) < 1e-9
        assert np.max(abs(trim.initial_moment_imbalance)) < 1e-9
        result = vt.free_flight(ac, cond, settings, n_steps=150, initial_state={"pitch_dot": 1e-3}, **inputs)
        assert np.max(result.residuals) <= 1e-10
        # Omit the initial adjustment of the wake over three chord lengths.
        use = result.time >= 3 * ac.c_ref / cond.V_inf
        omega, _, damping = _fit_damped_sinusoid(result.time[use], result.pitch[use], wd, mode.real)
        print(settings.solver_type, "omega_d [rad/s], zeta", omega, damping)
        assert omega > 0 and 0 < damping < 1
        return omega, damping

    wd_vlm, zeta_vlm = free_mode(lattice)
    wd_panel, zeta_panel = free_mode(panel)
    # Both marches use the same mass, inertia and trim. The frequency then
    # changes only with the load distribution and the mesh of each method.
    # Allow 2 % between the two marches. The linear model uses harmonic
    # derivatives at one frequency for a decaying mode. Allow 8 % for it.
    # The error in the incidence-rate moment acts on the damping. Allow
    # 0.03 between the two marches and 0.05 for the linear model.
    assert wd_panel == pytest.approx(wd_vlm, rel=0.02)
    assert wd_panel == pytest.approx(wd, rel=0.08)
    assert zeta_panel == pytest.approx(zeta_vlm, abs=0.03)
    assert zeta_panel == pytest.approx(zeta, abs=0.05)
