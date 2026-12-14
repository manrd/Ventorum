# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Surface pressure of the 3D panel method with body rates p, q, r.

With body rates the flow is steady in the body frame but not in the earth
frame. The unsteady Bernoulli equation in the earth frame gives
``Cp = (|V_k|^2 - |V|^2) / V_inf^2``, with ``V_k`` the local onset velocity
(free stream minus Omega x (x - x_ref)) and ``V`` the surface velocity
relative to the body. Without rates ``|V_k| = V_inf`` and the formula is the
usual ``Cp = 1 - |V|^2 / V_inf^2``.

Checks:

* a sphere of radius a that flies a circle (pitch rate q or yaw rate r about
  its centre): the only force is the added-mass force
  ``F = -m_a dU/dt`` with ``m_a = (2/3) pi rho a^3`` and the centripetal
  acceleration ``|dU/dt| = Omega V``. With ``S_ref = pi a^2``, the
  coefficient of the force towards the centre of the turn is
  ``-(4/3) a Omega / V``;
* the Cp of each solver path (Morino batch, single condition, pressure
  Kutta, gpu) satisfies the formula above;
* results without rates are unchanged;
* the yaw-rate derivatives CY_r and Cn_r of a rectangular wing agree with
  the vortex lattice (stability axes): the near-field Cn_r is a known limit
  on the 16 x 16 mesh, the far-field Cn_r (from Cn_trefftz) agrees;
* the viscous strip coupling uses the same Cp.

The derivation of the formula and of the sphere force is in the theory
manual (docs/theory/ventorum_3dp.md, pressure with body rates).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import ventorum as vt
from ventorum.core.axes import rotation_body_to_stability
from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    LiftingSurface,
    LinearAirfoil,
    SolverSettings,
    WingSection,
)
from ventorum.panel3d.mesh import PanelMesh, mesh_lifting_surface
from ventorum.panel3d.post import _surface_velocity_batch, compute_surface_velocity_and_cp
from ventorum.panel3d.solver import PanelSolver
from ventorum.reference.analytic3d import sphere_quad_mesh
from ventorum.solvers.rate_derivatives import rate_axes_transform


@pytest.fixture(autouse=True)
def _cpu():
    """Select the CPU, and restore the previous device and precision after the test."""
    from ventorum import gpu

    old = gpu.get_device()
    old_prec = gpu._precision
    gpu.set_device("cpu")
    yield
    gpu.set_device(old)
    gpu.set_precision(old_prec)


def _sphere_solver(n_lat: int = 16, radius: float = 1.0, **kw) -> PanelSolver:
    """Panel solver of a sphere centred at the origin, S_ref = pi a^2 [m^2]."""
    nodes, panels = sphere_quad_mesh(radius, n_lat, 2 * n_lat)
    mesh = PanelMesh(
        nodes=nodes,
        panels=panels,
        component=np.zeros(len(panels), dtype=int),
        kind=np.full(len(panels), "surface"),
        wake_edges=np.empty((0, 4), dtype=int),
    )
    return PanelSolver(mesh, S_ref=np.pi * radius**2, b_ref=2.0 * radius,
                       c_ref=2.0 * radius, **kw)


def _naca0012_coordinates(n: int = 41) -> np.ndarray:
    """Selig ordered unit-chord coordinates of a NACA 0012 section."""
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * 0.12 * (
        0.2969 * np.sqrt(np.maximum(x, 1e-12))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )
    upper = np.column_stack([x, yt])[::-1]
    lower = np.column_stack([x, -yt])[1:]
    return np.vstack([upper, lower])


def _wing_solver(kutta: str = "morino", half: bool = True, **kw) -> PanelSolver:
    """Small rectangular NACA 0012 wing (span 6 m, chord 1 m), quarter-chord reference."""
    surface = LiftingSurface(
        name="Wing", semi_span=3.0,
        sections=[WingSection(y_frac=0.0, chord=1.0), WingSection(y_frac=1.0, chord=1.0)],
        is_symmetric=True,
    )
    mesh = mesh_lifting_surface(surface, _naca0012_coordinates(), n_chord=6, n_span=6, half=half)
    return PanelSolver(mesh, S_ref=6.0, b_ref=6.0, c_ref=1.0,
                       ref_point=np.array([0.25, 0.0, 0.0]), kutta=kutta, **kw)


# ---------------------------------------------------------------------------
# 1. Sphere on a circular path: added-mass force
# ---------------------------------------------------------------------------

#: Mesh tolerance of the sphere force [-], relative. The force comes from
#: the kinematic pressure term and the surface velocity; the 16 x 32 mesh
#: (512 panels) gives -0.06530 for -0.06667 (2.1 percent) and the 24 x 48
#: mesh gives 0.9 percent, so the error falls with the mesh.
SPHERE_TOLERANCE = 0.03


@pytest.mark.parametrize("rate", ["q", "r"])
def test_sphere_on_a_circle_has_the_added_mass_force(rate):
    """Pitch or yaw rate: the force coefficient towards the turn centre is -(4/3) a Omega / V."""
    radius, speed, omega = 1.0, 1.0, 0.05
    solver = _sphere_solver(16, radius)
    res = solver.solve(FlightCondition(V_inf=speed, alpha=0.0, **{rate: omega}))
    exact = -4.0 / 3.0 * radius * omega / speed
    # A pitch rate turns the path up (+z, lift axis); a yaw rate turns it
    # to the right (+y, side axis at alpha = beta = 0).
    value = res.CL if rate == "q" else res.CY
    assert value == pytest.approx(exact, rel=SPHERE_TOLERANCE)
    # The other force components are zero by symmetry.
    other = res.CY if rate == "q" else res.CL
    assert abs(other) < 1e-3 * abs(exact)
    assert abs(res.CD_pressure) < 1e-3 * abs(exact)


def test_sphere_force_is_linear_in_the_rate():
    """The added-mass force is linear in the rate: twice the rate gives twice the force."""
    solver = _sphere_solver(12)
    one = solver.solve(FlightCondition(V_inf=1.0, q=0.05)).CL
    two = solver.solve(FlightCondition(V_inf=1.0, q=0.10)).CL
    assert two == pytest.approx(2.0 * one, rel=1e-9)


# ---------------------------------------------------------------------------
# 2. The Cp of each solver path satisfies the rotating-body formula
# ---------------------------------------------------------------------------

def _expected_cp(solver: PanelSolver, res, condition: FlightCondition) -> np.ndarray:
    """Return (|V_k|^2 - |V|^2) / V_inf^2 [-] on the solved panels."""
    onset = solver._condition_velocity(condition, solver.centroids)
    return (np.sum(onset**2, axis=1) - np.sum(res.velocity**2, axis=1)) / condition.V_inf**2


_RATE_CONDITIONS = [
    FlightCondition(V_inf=20.0, alpha=np.radians(3.0), q=0.4),
    FlightCondition(V_inf=20.0, alpha=np.radians(3.0), p=0.5, r=0.3),
]


@pytest.mark.parametrize("kutta", ["morino", "pressure"])
@pytest.mark.parametrize("condition", _RATE_CONDITIONS, ids=["q", "p_r"])
def test_cp_of_the_solver_paths_includes_the_rotation(kutta, condition):
    """Morino batch, single-condition Morino and pressure Kutta: Cp = (|V_k|^2 - |V|^2) / V_inf^2."""
    solver = _wing_solver(kutta)
    res = solver.solve(condition)
    np.testing.assert_allclose(res.cp, _expected_cp(solver, res, condition), rtol=0, atol=1e-12)
    if kutta == "morino":
        key, _, _ = solver._config_key(condition, None)
        single = solver._evaluate_result(solver._configs[key], condition)
        np.testing.assert_allclose(single.cp, _expected_cp(solver, single, condition),
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(single.cp, res.cp, rtol=0, atol=1e-10)


def test_pressure_kutta_closes_on_the_rotating_pressure():
    """With a pitch rate the pressure Kutta sets the jump of the rotating-body Cp to zero."""
    solver = _wing_solver("pressure")
    condition = _RATE_CONDITIONS[0]
    res = solver.solve(condition)
    assert res.kutta_converged
    assert res.kutta_residual < 1e-6
    np.testing.assert_allclose(res.cp, _expected_cp(solver, res, condition), rtol=0, atol=1e-12)


def test_batch_cp_mixes_rate_and_rate_free_conditions():
    """One batch with and without rates: each row uses its own formula."""
    rng = np.random.default_rng(3)
    onset = rng.normal(size=(2, 5, 3))
    normals = rng.normal(size=(5, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    gradient = rng.normal(size=(2, 5, 3))
    speed = np.array([2.0, 3.0])
    rates = np.array([False, True])
    velocity, cp = _surface_velocity_batch(onset, normals, gradient, speed, rates)
    for k in range(2):
        v_k, cp_k = compute_surface_velocity_and_cp(onset[k], normals, gradient[k], speed[k],
                                                    bool(rates[k]))
        np.testing.assert_array_equal(velocity[k], v_k)
        np.testing.assert_allclose(cp[k], cp_k, rtol=1e-14, atol=1e-14)
    expected = (np.sum(onset[1] ** 2, axis=1) - np.sum(velocity[1] ** 2, axis=1)) / 9.0
    np.testing.assert_allclose(cp[1], expected, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(cp[0], 1.0 - np.sum(velocity[0] ** 2, axis=1) / 4.0,
                               rtol=1e-14, atol=1e-14)


class _ConvergedReferencePolar(LinearAirfoil):
    """Polar that is the converged inviscid 2D reference curve of one strip (exact, no table)."""

    def __init__(self, curve):
        super().__init__(a0=2 * np.pi)
        self.curve = curve

    def Cl(self, angle):
        return np.vectorize(lambda a: self.curve.evaluate(a)[0], otypes=[float])(
            np.asarray(angle, dtype=float))


@pytest.mark.parametrize("kutta", ["morino", "pressure"])
def test_viscous_coupling_uses_the_rotating_pressure(kutta, monkeypatch):
    """Identity polar with a pitch rate: the viscous coupling gives the inviscid Cp and loads."""
    from ventorum.solvers.factory import make_solver
    from ventorum.viscous import alpha_correction as module
    from ventorum.viscous.alpha_correction import solve_viscous

    # The 3D panel coupling reads a polar relative to the converged inviscid
    # 2D section of each strip (defect correction: polar - converged section
    # + same-mesh section). The identity polar is therefore the converged
    # section curve. The same-mesh section line that this test used before
    # now gets the mesh-error correction, so it is not an identity polar.
    captured = {}
    original = module._PanelCoupling.references

    def record(self, ground, uses_height, curves):
        refs = original(self, ground, uses_height, curves)
        captured["refs"] = list(self.full(np.array(refs, dtype=object)))
        return refs

    monkeypatch.setattr(module._PanelCoupling, "references", record)

    wing = LiftingSurface(
        name="Wing", semi_span=4.0, spacing="uniform",
        sections=[WingSection(y_frac=0, chord=1, shape="0012"),
                  WingSection(y_frac=1, chord=1, shape="0012")],
    )
    settings = SolverSettings(n_panels=3, n_chord=10, spacing="uniform", panel_backend="numpy",
                              panel_cache=False, panel_kutta=kutta)
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), q=1.5)
    solve_viscous(wing, condition, settings, LinearAirfoil(a0=5.0), model="panel3d", tol=1e-10)
    # A strip and its mirror strip share one curve and one polar object, so
    # the coupling keeps the half mesh of the inviscid solve (different
    # polar objects on the two halves make it solve the full mesh).
    shared = {}
    polars = {i: shared.setdefault(id(curve), _ConvergedReferencePolar(curve))
              for i, curve in enumerate(captured["refs"])}
    result = solve_viscous(wing, condition, settings, polars, model="panel3d", tol=1e-10)
    inviscid = make_solver("panel3d").solve(wing, condition, settings)
    assert result.converged
    if kutta == "pressure":
        panel = result.details["panel_result"]
        ref = inviscid.details["panel_result"]
        assert panel.kutta_panel_residual > 1e-6
        assert panel.kutta_panel_residual == pytest.approx(ref.kutta_panel_residual, abs=1e-8)
        assert panel.trust_note in result.totals.trust.warnings
        np.testing.assert_allclose(panel.mu_w, ref.mu_w, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(result.details["cp"], inviscid.details["cp"], rtol=1e-8, atol=1e-9)
    for key in ("CL", "CY", "Cl", "Cn"):
        assert getattr(result.totals, key) == pytest.approx(getattr(inviscid.totals, key), abs=1e-8)


# ---------------------------------------------------------------------------
# 3. Results without rates are unchanged
# ---------------------------------------------------------------------------

def _baseline_wing() -> Aircraft:
    secs = [WingSection(0.0, 1.0, x_le=-0.25, shape="0012"),
            WingSection(1.0, 0.6, x_le=0.0, shape="0012")]
    return Aircraft(surfaces=[LiftingSurface(semi_span=3.0, sections=secs)])


_KEYS = ("CL", "CDi_nearfield", "CY", "Cl", "Cm", "Cn")

#: Values without rates from the code before the rotating-body pressure
#: (commit 42f56a8, "Merge the control-point limit warning and a docstring
#: fix"): (CL, CDi_nearfield, CY, Cl, Cm, Cn), the sum of the panel Cp
#: values and the Cp of panel 3. Numpy backend, 6 x 6 panels. Updated for
#: the second-moment far-field expansion about the panel centroid (the old
#: expansion had an error of 1e-4 to 3e-4 relative on this mesh). Updated
#: again for the least-squares node values of the surface gradient: with
#: the previous inverse-distance node values
#: (_build_surface_gradient_operator_shepard) the four cases give the
#: previous values bit for bit, so only the gradient moves them. On this
#: very coarse mesh (6 chordwise panels) the pressure values move much:
#: CDi_nearfield changes sign, Cm changes by 27 to 35 %, and CY of the
#: sideslip cases changes sign (the trust score gives a note below 16
#: chordwise panels for the near-field drag). Updated again for the
#: moment arm at the area centroid of each panel (it was the corner
#: average): Cm changes by 0.4 to 0.6 %, Cl and Cn of the sideslip cases by
#: 0.2 %; the forces and Cp do not change.
#: The pressure values now use the inverse-distance trailing-edge fit.
# Smooth section interpolation changes the mesh between input stations.
# The pressure case now fits the wake potential jump on every edge.
_BASELINE = {
    "morino_sym": ("morino", dict(alpha=4.0), (
        0.332749588614051, 0.011961123989225343, -5.0727221826797205e-20,
        -9.185423004546788e-18, -0.025025722643113348, 3.676986029944508e-18),
        -10.107666007848131, -0.07576512111101796),
    "morino_beta": ("morino", dict(alpha=4.0, beta=3.0), (
        0.33183817625576123, 0.01191102381567359, 0.0006414976799062101,
        -0.001131977593890376, -0.02495717587953182, 8.430408534607279e-05),
        -20.135074036797818, -0.0754903038845145),
    "pressure_beta": ("pressure", dict(alpha=4.0, beta=3.0), (
        0.3352718885500261, 0.012154808532575428, 0.0006586361363556272,
        -0.000954295553815881, -0.025229891994224284, 0.00010093597725967163),
        -20.392110009429025, -0.07293641446831445),
    "morino_ground": ("morino", dict(alpha=4.0, h=0.8), (
        0.3721943706050621, 0.011597315338480456, -8.632847116784143e-19,
        -2.995839801366572e-17, -0.029661620519881124, 3.623983834265927e-18),
        -9.243981821762748, -0.0074943689996207485),
}


@pytest.mark.parametrize("case", list(_BASELINE))
def test_results_without_rates_are_unchanged(case):
    """Without rates the coefficients and Cp agree with the stored values to round-off."""
    kutta, angles, totals, cp_sum, cp3 = _BASELINE[case]
    condition = FlightCondition(
        V_inf=30.0, alpha=np.radians(angles["alpha"]), beta=np.radians(angles.get("beta", 0.0)),
        h=angles.get("h"),
    )
    settings = SolverSettings(solver_type="panel3d", n_panels=6, n_chord=6, panel_kutta=kutta,
                              panel_backend="numpy", panel_cache=False)
    res = vt.analyze(_baseline_wing(), condition=condition, settings=settings)
    got = tuple(float(getattr(res.totals, k)) for k in _KEYS)
    cp = np.asarray(res.details["cp"])
    # Bit-identical on the machine that stored the values; other numpy and BLAS
    # builds (CI) change the dense solve in the last digits (about 3e-12 seen).
    np.testing.assert_allclose(got, totals, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose([float(np.sum(cp)), float(cp[3])], [cp_sum, cp3],
                               rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Yaw-rate derivatives of a wing agree with the vortex lattice
# ---------------------------------------------------------------------------

#: Agreement of the 3DP and VLM yaw-rate derivatives [-], relative. The
#: 3DP wing is thick (NACA 0012) and the lattice is thin, and the
#: near-field Cn_r is a small difference of near-field pressure drag
#: terms, so only a loose agreement is expected. On the 16 x 16 mesh, with
#: the least-squares node values of the surface gradient: CY_r -0.003067
#: against -0.002886; near-field Cn_r -0.002538 against -0.001702 (+49 %,
#: the known limit below: the first upper leading-edge panel row of a
#: 16-panel cosine chord is too slow, see the theory manual envelope);
#: far-field Cn_r (from Cn_trefftz) -0.001962 against the lattice
#: near-field -0.001702 (+15.2 %) and the lattice far-field -0.001629
#: (+20.4 %). The far-field value does not use the surface gradient.
YAW_TOLERANCE = 0.25


def _rate_matrix(aircraft, condition, settings, step=0.01, *, device="cpu"):
    """Return stability-axis derivatives [-] from central differences in body roll and yaw rates."""
    b_ref, c_ref, speed = aircraft.b_ref, aircraft.c_ref, condition.V_inf
    to_rate = {"p": 2 * speed / b_ref, "r": 2 * speed / b_ref}
    matrix = np.zeros((6, 3))
    for j, name in ((0, "p"), (2, "r")):
        values = []
        for sign in (1.0, -1.0):
            cond = dataclasses.replace(condition, **{name: sign * step * to_rate[name]})
            result = vt.analyze(aircraft, condition=cond, settings=settings)
            assert result.details["dispatch"]["device"] == device
            assert result.details["dispatch"]["precision"] == "float64"
            t = result.totals
            values.append(np.array([t.CL, t.CDi, t.CY, t.Cl, t.Cm, t.Cn]))
        matrix[:, j] = (values[0] - values[1]) / (2.0 * step)
    return rate_axes_transform(matrix, rotation_body_to_stability(condition.alpha), b_ref, c_ref)


def _rate_wing(swept=False):
    """Return the rectangular wing (span 8 m) or the tapered wing (span 6 m, sweep 30 deg)."""
    if swept:
        sections = [WingSection(0.0, 4.0 / 3.0, shape="0012"),
                    WingSection(1.0, 2.0 / 3.0, shape="0012")]
        wing = LiftingSurface(semi_span=3.0, sweep_le=np.radians(30.0), sections=sections)
    else:
        sections = [WingSection(0.0, 1.0, x_le=-0.25, shape="0012"),
                    WingSection(1.0, 1.0, x_le=-0.25, shape="0012")]
        wing = LiftingSurface(semi_span=4.0, sections=sections)
    aircraft = Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    return aircraft


def test_stability_yaw_rate_matches_pressure_moment():
    """Check both rotations against the pressure derivative about the quarter chord."""
    aircraft = _rate_wing()
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    settings = SolverSettings(solver_type="panel3d", n_panels=8, n_chord=12)
    step = 0.01
    matrix = _rate_matrix(aircraft, condition, settings, step)
    ca, sa = np.cos(condition.alpha), np.sin(condition.alpha)
    rate = step * 2.0 * condition.V_inf / aircraft.b_ref
    results = []
    for sign in (1.0, -1.0):
        cond = dataclasses.replace(condition, p=-sign * rate * sa, r=sign * rate * ca)
        results.append(vt.analyze(aircraft, condition=cond, settings=settings))
    mesh = results[0].details["mesh"]
    corners = mesh.nodes[mesh.panels]
    plus, minus = (r.details["panel_result"] for r in results)
    # At zero sideslip the derivative of the squared onset speed divided
    # by V_inf^2 is -4 y/b. Morino velocities are linear in the rate.
    velocity = 0.5 * (plus.velocity + minus.velocity)
    derivative = (plus.velocity - minus.velocity) / (2.0 * step)
    dcp = -4.0 * corners[:, :, 1].mean(axis=1) / aircraft.b_ref
    dcp -= 2.0 * np.sum(velocity * derivative, axis=1) / condition.V_inf**2
    np.testing.assert_allclose(dcp, (plus.cp - minus.cp) / (2.0 * step), rtol=0, atol=1e-12)

    # Integrate the two triangles separately so that a tip trapezoid has
    # the correct arm. The reference point is the origin.
    moment = 0.0
    for j in (1, 2):
        a, b, c = corners[:, 0], corners[:, j], corners[:, j + 1]
        area = 0.5 * np.cross(b - a, c - a)
        x, y, z = ((a + b + c) / 3.0).T
        fx, fy, fz = (-area * dcp[:, None]).T
        moment += np.sum(y * (ca * fx + sa * fz) - (ca * x + sa * z) * fy)
    assert matrix[5, 2] == pytest.approx(moment / (aircraft.S_ref * aircraft.b_ref), abs=1e-13)


@pytest.mark.slow
@pytest.mark.parametrize("row, name", [
    (2, "CY_r"),
    pytest.param(5, "Cn_r", marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "On the 16 x 16 mesh the near-field yaw damping exceeds the lattice tolerance. "
        "The coarse cosine chord under-resolves the leading-edge suction, and the "
        "spanwise resolution also contributes. Chord refinement alone levels off "
        "near the tolerance at 16 spanwise panels."))),
])
def test_yaw_rate_derivatives_agree_with_the_vortex_lattice(row, name):
    """Compare CY_r and Cn_r in stability axes on the AR 8 NACA 0012 wing at 4 deg.

    Both are negative: at positive lift the outer (advancing) wing of the
    turn has more lift and more induced drag, which yaws the nose out of
    the turn (yaw damping, Cn_r < 0).
    """
    aircraft = _rate_wing()
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    panel = _rate_matrix(aircraft, condition,
                         SolverSettings(solver_type="panel3d", n_panels=16, n_chord=16))
    lattice = _rate_matrix(aircraft, condition,
                           SolverSettings(solver_type="vlm", n_panels=40, n_chord=8))
    p3, vlm = panel[row, 2], lattice[row, 2]
    assert vlm < 0.0 and p3 < 0.0, f"{name}: 3DP {p3:.5f}, VLM {vlm:.5f}"
    assert p3 == pytest.approx(vlm, rel=YAW_TOLERANCE), f"{name}: 3DP {p3:.5f}, VLM {vlm:.5f}"


@pytest.mark.slow
@pytest.mark.parametrize("swept", [False, True], ids=["rectangular", "swept"])
def test_lateral_rate_derivatives_converge_with_the_chord(swept):
    """Refine the chord at fixed span resolution, then check the rectangular wing against the lattice.

    The chord levels use 16 spanwise panels per semi-span. On the
    rectangular wing a 32 x 48 mesh (span x chord) also refines the span,
    because chord refinement alone levels off near the lattice tolerance.
    """
    from ventorum.airfoil import airfoil
    from ventorum.panel3d.convergence import order_and_extrapolation

    aircraft = _rate_wing(swept)
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    ca, sa = np.cos(condition.alpha), np.sin(condition.alpha)
    step = 0.01
    rate = step * 2.0 * condition.V_inf / aircraft.b_ref
    # Apply yaw and roll directly in stability axes. Keep the spanwise
    # mesh of the yaw test and solve both modes on the half mesh.
    conditions = [dataclasses.replace(condition, p=rate * p, r=rate * r)
                  for p, r in ((-sa, ca), (sa, -ca), (ca, sa), (-ca, -sa))]
    def derivatives(n_span, n_chord):
        mesh = mesh_lifting_surface(aircraft.surfaces[0], airfoil("0012").coords,
                                    n_span=n_span, n_chord=n_chord, spacing="auto", half=True)
        solver = PanelSolver(mesh, S_ref=aircraft.S_ref, b_ref=aircraft.b_ref, c_ref=aircraft.c_ref,
                             ref_point=aircraft.moment_reference(), backend="numba")
        loads = np.array([[ca * t.Cn - sa * t.Cl, ca * t.Cl + sa * t.Cn, t.CY, t.Cn_trefftz]
                          for t in solver.solve_conditions(conditions)])
        yaw, roll = (loads[::2] - loads[1::2]) / (2.0 * step)
        return [*yaw, *roll[:2]]

    levels = (16, 24, 32)
    values = [derivatives(16, nc) for nc in levels]

    # Cn_r, Cl_r, CY_r, Cn_trefftz_r, Cn_p and Cl_p. Each increment
    # decreases in magnitude. Near and far yaw need not coincide on sweep.
    rates = np.asarray(values)
    coarse, fine = np.diff(rates, axis=0)
    assert np.all(np.abs(fine) < np.abs(coarse))
    near = rates[:, 0]
    assert near[0] < near[1] < near[2] < 0.0
    estimate = order_and_extrapolation(near, levels, "Cn_r")
    assert estimate.in_asymptotic_range
    if not swept:
        gap = np.abs(near - rates[:, 3])
        assert gap[2] < gap[1] < gap[0]
        # Refine chord and span. Do not compare the chord-only fit with the
        # lattice: its estimate keeps the spanwise error of 16 panels.
        lattice = _rate_matrix(aircraft, condition,
                               SolverSettings(solver_type="vlm", n_panels=40, n_chord=8))[5, 2]
        refined = [near[0], near[2], derivatives(32, 48)[0]]
        error = np.abs(np.asarray(refined) - lattice)
        assert error[2] < error[1] < error[0]
        assert refined[2] == pytest.approx(lattice, rel=YAW_TOLERANCE)


def _far_field_yaw_rate(aircraft, condition, settings, step=0.01):
    """Stability-axis Cn_r [-] of Cn_trefftz, central difference in the stability yaw rate.

    ``Cn_trefftz`` is already in stability axes. The stability yaw rate
    ``r_s`` (nondimensional ``r_s b / (2 V)`` = *step*) is the body rates
    ``p = -r_s sin(alpha)``, ``r = r_s cos(alpha)`` [rad/s].
    """
    rate = step * 2.0 * condition.V_inf / aircraft.b_ref
    values = []
    for sign in (1.0, -1.0):
        cond = dataclasses.replace(condition, p=-sign * rate * np.sin(condition.alpha),
                                   r=sign * rate * np.cos(condition.alpha))
        values.append(vt.analyze(aircraft, condition=cond, settings=settings).totals.Cn_trefftz)
    return (values[0] - values[1]) / (2.0 * step)


@pytest.mark.slow
def test_far_field_yaw_damping_agrees_with_the_vortex_lattice():
    """AR 8 NACA 0012 wing, alpha 4 deg: the 3DP far-field Cn_r agrees with the lattice Cn_r.

    The far-field Cn_r comes from the Trefftz-plane yawing moment of the
    wake strips (``Cn_trefftz``). It does not use the surface gradient,
    so it does not have the coarse-mesh leading-edge error of the
    near-field value (the known limit above). It is compared with the
    lattice near-field Cn_r of the test above and with the lattice
    far-field Cn_r.
    """
    aircraft = _rate_wing()
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    panel = _far_field_yaw_rate(aircraft, condition,
                                SolverSettings(solver_type="panel3d", n_panels=16, n_chord=16))
    lattice_settings = SolverSettings(solver_type="vlm", n_panels=40, n_chord=8)
    lattice = _rate_matrix(aircraft, condition, lattice_settings)[5, 2]
    lattice_far = _far_field_yaw_rate(aircraft, condition, lattice_settings)
    for name, vlm in (("near field", lattice), ("far field", lattice_far)):
        assert vlm < 0.0 and panel < 0.0, f"Cn_r, lattice {name}: 3DP {panel:.6f}, VLM {vlm:.6f}"
        assert panel == pytest.approx(vlm, rel=YAW_TOLERANCE), f"Cn_r, lattice {name}: 3DP {panel:.6f}, VLM {vlm:.6f}"


def _upper_row_speed_errors(n_chord, reference):
    """Speed error [-] of the first upper panel row against a fine chord, per station.

    Base flow (alpha 4 deg, no rates) on the wing of the yaw-rate test, 16
    spanwise panels per semi-span. The speed is ``sqrt(1 - Cp)``; the
    reference speed is the speed of the *reference* mesh, interpolated
    linearly at the same x on the same station.
    """
    aircraft = _rate_wing()
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))

    def upper(nc):
        res = vt.analyze(aircraft, condition=condition,
                         settings=SolverSettings(solver_type="panel3d", n_panels=16, n_chord=nc))
        mesh = res.details["mesh"]
        centroid = mesh.nodes[mesh.panels].mean(axis=1)
        keep = (np.asarray(mesh.kind) == "surface") & (np.asarray(mesh.side) == 1)
        speed = np.sqrt(1.0 - np.asarray(res.details["cp"]))
        return centroid[keep], speed[keep], np.asarray(mesh.chord_index)[keep]

    fine_c, fine_v, _ = upper(reference)
    c, v, ci = upper(n_chord)
    errors = []
    for k in np.flatnonzero((ci == 0) & (c[:, 1] > 0.0)):
        station = np.flatnonzero(np.abs(fine_c[:, 1] - c[k, 1]) < 1e-6)
        station = station[np.argsort(fine_c[station, 0])]
        errors.append(v[k] / np.interp(c[k, 0], fine_c[station, 0], fine_v[station]) - 1.0)
    return np.array(errors)


@pytest.mark.slow
def test_coarse_leading_edge_row_speed_converges_with_the_chord():
    """Known limit of the least-squares node values: the first upper row of a coarse chord is too slow.

    Against a 48-panel chord, the median speed error of the first upper
    panel row is about -9.6 % with 16 chordwise panels and -6.3 % with 24
    (theory manual, Envelope, coarse-mesh leading-edge speed). The error
    falls with chord refinement. The pressure derivative also depends
    on the change of the velocity with yaw rate.
    """
    coarse = _upper_row_speed_errors(16, 48)
    medium = _upper_row_speed_errors(24, 48)
    assert np.all(coarse < 0.0) and np.all(medium < 0.0)
    assert -0.12 < np.median(coarse) < -0.07
    assert abs(np.median(medium)) < 0.75 * abs(np.median(coarse))


def test_roll_rate_gives_no_side_force_on_a_planar_wing():
    """A flat wing with a symmetric section gets CY = 0 (round-off) from a roll rate.

    The flat tip cap has one panel across the thickness, so its surface
    gradient is chordwise only and the cap carries no spanwise edge
    suction: CY_p is 0 by construction of the cap (theory manual, Body
    rates, Envelope). The vortex lattice gives a positive CY_p on this
    wing from its free-edge legs.
    """
    aircraft = _rate_wing()
    res = vt.analyze(aircraft, FlightCondition(V_inf=20.0, alpha=np.radians(4.0), p=0.5),
                     SolverSettings(solver_type="panel3d", n_panels=12, n_chord=12))
    assert abs(res.totals.Cl) > 0.01            # the roll rate acts on the wing
    assert abs(res.totals.CY) < 1e-12


# ---------------------------------------------------------------------------
# 5. GPU paths
# ---------------------------------------------------------------------------

def _need_cuda(family="panel3d"):
    """Skip the test when PyTorch, a GPU or the requested kernels are missing."""
    torch = pytest.importorskip("torch")
    from ventorum import gpu as _vgpu

    if not _vgpu.has_kernels(family):
        pytest.skip(_vgpu.kernels_reason(family))
    if not torch.cuda.is_available():
        pytest.skip("A CUDA GPU is not available.")
    return torch


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("swept", [False, True], ids=["rectangular", "swept"])
@pytest.mark.parametrize("model", ["panel3d", "vlm"])
def test_gpu_lateral_rate_derivatives_match_cpu(swept, model):
    """Check Cn_r, Cl_r, CY_r, Cn_p and Cl_p [-] in stability axes on both wings."""
    from ventorum import gpu

    _need_cuda("lattice" if model == "vlm" else "panel3d")
    aircraft = _rate_wing(swept)
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    settings = SolverSettings(solver_type=model, n_panels=10, n_chord=12 if model == "panel3d" else 4)
    cpu = _rate_matrix(aircraft, condition, settings)
    gpu.set_device("gpu")
    gpu.set_precision("float64")
    device = _rate_matrix(aircraft, condition, settings, device="gpu")
    indices = ([5, 3, 2, 5, 3], [2, 2, 2, 0, 0])
    tolerance = max(1e-14, 1e-12 * np.max(np.abs(cpu[indices])))
    np.testing.assert_allclose(device[indices], cpu[indices], rtol=0, atol=tolerance)


@pytest.mark.gpu
@pytest.mark.parametrize("condition", _RATE_CONDITIONS + [
    FlightCondition(V_inf=20.0, alpha=np.radians(3.0))], ids=["q", "p_r", "none"])
def test_gpu_float64_rate_pressure_matches_numpy(condition):
    """Gpu float64 (batch and single-condition paths) matches numpy to 1e-10 with rates."""
    torch = _need_cuda()
    ref = _wing_solver(backend="numpy")
    gpu = _wing_solver(backend="gpu", dtype=torch.float64)
    res_ref, res_gpu = ref.solve(condition), gpu.solve(condition)
    np.testing.assert_allclose(res_gpu.cp, res_ref.cp, rtol=1e-10, atol=1e-10)
    for name in ("CL", "CY", "Cl", "Cm", "Cn"):
        assert getattr(res_gpu, name) == pytest.approx(getattr(res_ref, name), rel=1e-10, abs=1e-12)
    key, _, _ = gpu._config_key(condition, None)
    single = gpu._evaluate_result(gpu._configs[key], condition)
    np.testing.assert_allclose(single.cp, res_ref.cp, rtol=1e-10, atol=1e-10)


@pytest.mark.gpu
def test_gpu_sphere_on_a_circle():
    """Gpu float64: the sphere on a circle has the added-mass force."""
    torch = _need_cuda()
    res = _sphere_solver(16, backend="gpu", dtype=torch.float64).solve(
        FlightCondition(V_inf=1.0, q=0.05))
    assert res.CL == pytest.approx(-4.0 / 3.0 * 0.05, rel=SPHERE_TOLERANCE)
