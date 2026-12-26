"""Section and force velocities of the swept viscous lifting line."""

import math

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.loads import trefftz_induced_drag
from ventorum.aero.polar_table import PolarTable
from ventorum.aero.system import (
    build_sources,
    freestream_direction,
    make_unknown_map,
    panel_targets,
    rotation_velocity,
)
from ventorum.aero.vortex import induced_velocity
from ventorum.core.constants import MU_SL
from ventorum.viscous.alpha_correction import solve_viscous


def _case():
    """Give the pressure and circulation lifts different slopes [1/rad]."""
    wing = vt.LiftingSurface(semi_span=6.0, sweep_le=np.radians(35.0),
                             sections=[vt.WingSection(0.0, 1.2), vt.WingSection(1.0, 0.6)])
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    degrees = np.arange(-15.0, 16.0)
    angles = np.radians(degrees)[None, None, :]
    offset = np.array([0.0, 0.01])[:, None, None]
    polar = PolarTable(
        Re=np.array([1e5, 1e7]), flap_deg=np.array([0.0]), alpha_deg=degrees,
        Cl=5.5 * angles + offset, Cl_circulation=4.8 * angles + offset,
        Cd=0.012 + 0.1 * angles**2 + offset, Cm=-0.04 + 0.03 * angles - offset,
    )
    conditions = [vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), r=r, h=h)
                  for r, h in ((0.0, None), (0.4, 2.4))]
    return aircraft, conditions, vt.SolverSettings(n_panels=10), polar


def test_swept_viscous_section_and_force_points(monkeypatch):
    """Close the section equation at 3/4 chord and the force at 1/4 chord."""
    monkeypatch.setattr(gpu, "_device", "cpu")
    aircraft, conditions, settings, polar = _case()
    free, rated = solve_viscous(aircraft, conditions, settings, polar, model="llt", tol=1e-12)
    assert free.converged and free.symmetry_used
    assert rated.converged and not rated.symmetry_used
    case, data, strip = conditions[1], rated.details, rated.spanwise[0]
    lattice, gamma = data["lattice"], data["gamma"]
    direction = freestream_direction(case.alpha, case.beta)

    def onset(points):
        return case.V_inf * direction + rotation_velocity(case, points, data["ref_point"])

    # The strip coefficient uses the onset speed at the quarter-chord midpoint.
    qc = onset(lattice.qc_mid)
    speed = np.linalg.norm(qc, axis=1)
    np.testing.assert_allclose(strip.Cl, 2 * gamma / (speed * lattice.chord), rtol=1e-12)
    # The polar uses the part of this onset in the section plane, without the
    # flow along the bound vortex. This plane is the x-z plane of the flat wing.
    plane = qc - lattice.dl * (qc[:, 1] / lattice.dl[:, 1])[:, None]
    assert np.max(np.abs(np.linalg.norm(plane, axis=1) / speed - 1)) > 0.01
    cl = 2 * gamma / (np.linalg.norm(plane, axis=1) * lattice.chord)
    angle = cl / (2 * np.pi) + data["delta"]
    assert np.max(np.abs(data["delta"])) > 1e-3
    np.testing.assert_allclose(strip.alpha_eff, angle, rtol=1e-12)
    reynolds = case.rho * speed * lattice.chord / MU_SL
    sections = [polar.at(re, 0.0) for re in reynolds]
    for key, values in (("Cl_circulation", cl), ("Cd", strip.Cd_profile)):
        expected = [getattr(p, key)(a) for p, a in zip(sections, angle)]
        np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-14)
    # The couple of the polar has the dynamic pressure of the onset in the section
    # plane. Its part at zero lift has the cosine of the mid-chord sweep: the chords
    # are 1.2 m and 0.6 m at the ends of the semi-span of 6 m. The couple is normal
    # to the onset, so its part about the span axis +y has U . a / U_s . a (a = +x).
    cos_mid = 1.0 / math.hypot(1.0, math.tan(math.radians(35.0)) + 0.5 * (0.6 - 1.2) / 6.0)
    expected = [p.Cm(a) - (1.0 - cos_mid) * p.Cm(p.alpha_L0) for p, a in zip(sections, angle)]
    ratio = np.linalg.norm(plane, axis=1) / speed
    np.testing.assert_allclose(strip.Cm_section, ratio**2 * np.array(expected) * qc[:, 0] / plane[:, 0],
                               rtol=1e-12, atol=1e-14)

    # Reconstruct the corrected normal velocity [m/s] with the ground images.
    umap = make_unknown_map(lattice, False)
    sources = build_sources(lattice, data["wake_dir"], umap, data["ground"])
    targets = panel_targets(lattice, umap.unknown_panels)
    p34 = lattice.cp + 0.5 * lattice.chord[:, None] * lattice.chord_dir
    u34 = onset(p34)
    induced = induced_velocity(p34, sources, gamma, targets)
    normal = u34[:, 2] + induced[:, 2] + gamma / (np.pi * lattice.chord)
    # The section has no camber, so the relation is 2 G / (a0 c) = W . n. On this
    # flat wing a unit correction lowers the normal velocity by the x component
    # of the onset in the section plane.
    lhs = 2 * gamma / (lattice.a0 * lattice.chord)
    np.testing.assert_allclose(lhs, normal - plane[:, 0] * data["delta"], rtol=1e-12, atol=1e-14)

    velocity = onset(lattice.cp) + induced_velocity(lattice.cp, sources, gamma, targets)
    force = case.rho * gamma[:, None] * np.cross(velocity, lattice.dl)
    np.testing.assert_allclose(data["loads"].strip_force, force, rtol=1e-12, atol=1e-14)
    drag, _, _ = trefftz_induced_drag(lattice, gamma, data["wake_dir"], case.rho, data["ground"])
    q = 0.5 * case.rho * case.V_inf**2
    assert rated.totals.CDi == pytest.approx(drag / (q * aircraft.S_ref), rel=1e-12, abs=1e-14)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_swept_viscous_device_parity(monkeypatch, precision):
    """Check the folded free-air system and the full system with images and a yaw rate."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    args = _case()
    monkeypatch.setattr(gpu, "_precision", precision)
    monkeypatch.setattr(gpu, "_device", "cpu")
    cpu = solve_viscous(*args, model="llt", tol=1e-12)
    monkeypatch.setattr(gpu, "_device", "gpu")
    device = solve_viscous(*args, model="llt", tol=1e-12)

    def check(actual, expected):
        scale = np.max(np.abs(expected))
        limit = (1e-5 if precision == "float32" else 1e-12) * scale
        np.testing.assert_allclose(actual, expected, rtol=0, atol=max(1e-14, limit))

    for ref, result in zip(cpu, device, strict=True):
        assert ref.converged and result.converged
        assert result.symmetry_used == ref.symmetry_used
        assert result.details["dispatch"]["device"] == "gpu"
        assert result.details["dispatch"]["precision"] == precision
        for key in ("gamma", "alpha_eff", "delta"):
            check(result.details[key], ref.details[key])
        for key in ("Cl", "Cd_profile", "Cm_section", "local_lift", "Cd_i"):
            check(getattr(result.spanwise[0], key), getattr(ref.spanwise[0], key))
        check(result.details["loads"].strip_force, ref.details["loads"].strip_force)
        keys = ("CL", "CDi", "CDp", "Cm", "Cl", "CY", "Cn", "CDi_nearfield")
        check([getattr(result.totals, k) for k in keys], [getattr(ref.totals, k) for k in keys])
