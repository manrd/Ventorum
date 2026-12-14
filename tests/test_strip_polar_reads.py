"""Compare time-domain strip reads with the steady polar and section models."""

import numpy as np
import pytest

from ventorum.aero.polar_table import PolarTable
from ventorum.aero.system import GroundPlane
from ventorum.core.constants import MU_SL
from ventorum.core.datatypes import (
    Aircraft,
    ControlSurface,
    FlightCondition,
    LiftingSurface,
    LinearAirfoil,
    SolverSettings,
    TabulatedAirfoil,
    WingSection,
)
from ventorum.geometry.controls import flap_effectiveness
from ventorum.geometry.lattice import build_lattice
from ventorum.viscous._strip_reads import gap_flags, read_strips, resolve_strips
from ventorum.viscous.alpha_correction import _strip_stall_state, _StripPolars


def _mesh(n_chord=3, flap=0.0):
    wing = LiftingSurface(
        name="wing",
        semi_span=4.0,
        sections=[WingSection(y_frac=y, chord=1.0) for y in (0.0, 1.0)],
        controls=[ControlSurface("flap", 0.0, 1.0, 0.75, flap)] if flap else [],
    )
    aircraft = Aircraft(surfaces=[wing])
    settings = SolverSettings(n_panels=4, min_panels=1, spacing="uniform")
    return aircraft, build_lattice(aircraft, settings, n_chord=n_chord)


def _mixed_reads():
    aircraft, lattice = _mesh()
    angles = np.radians([-20.0, -10.0, 0.0, 10.0, 20.0])
    polar = TabulatedAirfoil(
        alpha=angles,
        Cl_data=4 * angles,
        Cl_circulation_data=[-0.9, -1.1, 0.0, 1.2, 1.0],
        Cd_data=0.01 + angles**2,
        Cm_data=-0.03 - angles**3,
        gap_mask=[False, False, True, False],
    )
    short = TabulatedAirfoil(alpha=[-0.1, 0.1], Cl_data=[-0.6, 0.6], Cd_data=[0.03, 0.06])
    linear = LinearAirfoil(a0=4.5, alpha_L0=-0.05, Cd0=0.013, Cm0=-0.02)
    resolver = _StripPolars({0: linear, 1: short, "default": polar}, aircraft)
    data = resolve_strips(resolver, lattice, FlightCondition(), None)
    alpha = np.radians([-32.0, 21.0, -26.0, -8.0, 4.0, 10.0, 15.0, 27.0])
    return resolver, data, alpha


def test_mixed_reads():
    resolver, data, alpha = _mixed_reads()
    cl, slope, cd, cm, dcm, stalled, outside = read_strips(data, alpha)
    polars = [parts[0] for parts in resolver.last_components]
    assert data["has_cm"].tolist() == [True, False] + [True] * 6
    assert data["has_gaps"].tolist() == [False, False] + [True] * 6
    assert data["use_circ"].tolist() == [False, False] + [True] * 6
    assert np.array_equal(gap_flags(data, alpha), resolver.gap_flags(alpha))
    assert np.flatnonzero(gap_flags(data, alpha)).tolist() == [4]
    assert np.flatnonzero(outside).tolist() == [1, 2, 7]
    with pytest.warns(RuntimeWarning, match="bridges"):
        for i, (p, a) in enumerate(zip(polars, alpha)):
            np.testing.assert_allclose([cd[i], cm[i]], [p.Cd(a), p.Cm(a)], rtol=1e-12, atol=1e-14)
            if i < 2:
                expected = [p.Cl(a), p.a0 if i == 0 else p.Cl_slope(a), 0.0]
            else:
                cm_slope = 0.0 if outside[i] else p._pchip()["Cm"](a, nu=1)
                expected = [p.Cl_circulation(a), p.Cl_circulation_slope(a), cm_slope]
            np.testing.assert_allclose([cl[i], slope[i], dcm[i]], expected, rtol=1e-12, atol=1e-14)
    expected = _strip_stall_state(polars, alpha, slope, data["use_circ"])
    np.testing.assert_array_equal((stalled, outside), expected)


@pytest.mark.gpu
def test_device_reads():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    _, data, alpha = _mixed_reads()
    device = {k: torch.as_tensor(v, device="cuda") for k, v in data.items()}
    angles = torch.as_tensor(alpha, device="cuda")
    for cpu, gpu in zip(read_strips(data, alpha), read_strips(device, angles, torch), strict=True):
        np.testing.assert_allclose(gpu.cpu().numpy(), cpu, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(gap_flags(device, angles, torch).cpu().numpy(), gap_flags(data, alpha))


def test_ground_table_at_local_speed_and_height():
    aircraft, lattice = _mesh(n_chord=1)
    alpha = np.array([-10.0, 0.0, 10.0])
    cl = np.arange(4).reshape(2, 1, 2, 1) * 0.01 + 5.0 * np.radians(alpha)
    table = PolarTable(
        Re=np.array([1e6, 2e6]), flap_deg=np.array([0.0]), alpha_deg=alpha,
        h_over_c=np.array([0.4, 0.8]), Cl=cl, Cl_circulation=1.1 * cl, Cd=0.02 + cl**2, Cm=-0.02 * cl,
    )
    resolver = _StripPolars(table, aircraft)
    condition = FlightCondition()
    re = np.linspace(1.1e6, 1.9e6, lattice.n_strips)
    speed = re * MU_SL / condition.rho
    for height in (0.5, 0.7):
        ground = GroundPlane(normal=np.array([0.0, 0.0, 1.0]), offset=-height)
        data = resolve_strips(resolver, lattice, condition, ground, speed)
        assert data["uses_height"].all()
        assert np.all(data["a_sec"] > 2.0 * np.pi)
        actual = read_strips(data, np.zeros_like(speed))[0]
        expected = [table.at(r, 0.0, height).Cl_circulation(0.0) for r in re]
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def test_flap_section_offsets():
    flap = np.radians(6.0)
    aircraft, lattice = _mesh(n_chord=4, flap=flap)
    data = resolve_strips(_StripPolars(LinearAirfoil(), aircraft), lattice, FlightCondition(), None)
    np.testing.assert_allclose(data["alpha0_ta"], -flap_effectiveness(0.75) * flap, atol=1e-14, rtol=1e-12)
    cl, _, _, cm, *_ = read_strips(data, data["alpha0"])
    np.testing.assert_allclose(cl, data["cl_offset"], atol=1e-14, rtol=1e-12)
    np.testing.assert_allclose(cm + data["cm_offset"], data["section_moment"][:, 0], atol=1e-14, rtol=1e-12)
    assert np.all(data["mode2_shift"] != 0.0)
