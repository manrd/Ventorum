# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Checks for the documented axes, wake limits and zero-frequency response."""

from pathlib import Path

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero import vortex_ring, vortex_ring_numba
from ventorum.geometry.lattice import build_lattice
from ventorum.unsteady.harmonic import _HarmonicRingSystem

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def _wing():
    return vt.LiftingSurface(
        semi_span=3.0, sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
    )


def test_pitch_moment_axes_include_the_mean_rotation():
    wing = _wing()
    wing.is_symmetric = False
    wing.dihedral = np.radians(10.0)
    aircraft = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
    aircraft.compute_reference_values()
    settings = vt.SolverSettings(n_panels=4, n_chord=4)
    lattice = build_lattice(aircraft, settings, n_chord=4)
    system = _HarmonicRingSystem(
        lattice, vt.FlightCondition(V_inf=25.0, alpha=np.radians(8.0)),
        S_ref=aircraft.S_ref, b_ref=aircraft.b_ref, c_ref=aircraft.c_ref,
        ref_point=aircraft.ref_point, wake_chords=1.0,
    )
    zero = np.zeros_like(system.P_load)
    args = dict(k=0.0, dU_load=zero, dv_geo_load=zero, FM_wake_k=None, SL_wake_k=None,
                include_apparent_mass=False, include_te_correction=False)
    rotated, _ = system._evaluate_linearised_loads(np.zeros(lattice.n_panels),
                                                  rotate_mean_geometry=True, **args)
    body, _ = system._evaluate_linearised_loads(np.zeros(lattice.n_panels),
                                               rotate_mean_geometry=False, **args)
    mean = system._to_steady_loads(system.F_total_0, system.M_total_0)
    np.testing.assert_allclose((rotated - body)[[3, 5]], [mean.Cn, -mean.Cl], rtol=1e-13, atol=1e-14)
    assert "Cl_alpha = dCl/dalpha + Cn_0" in vt.dynamic_derivatives.__doc__
    assert "Cn_alpha = dCn/dalpha - Cl_0" in vt.dynamic_derivatives.__doc__


@pytest.mark.parametrize("caller", ["dynamic_derivatives", "time_response"])
@pytest.mark.parametrize("alignment", ["body", "freestream"])
def test_body_wake_pitch_limit_is_in_result_notes(caller, alignment):
    kwargs = ({"k": [0.0], "wake_chords": 1.0} if caller == "dynamic_derivatives"
              else {"n_steps": 1, "motion": {"pitch": lambda t: 0.01 * t}})
    result = getattr(vt, caller)(
        _wing(), vt.FlightCondition(V_inf=25.0, alpha=0.1),
        vt.SolverSettings(n_panels=4, n_chord=2, wake_alignment=alignment), **kwargs,
    )
    has_note = any("body" in note and "periodic limit" in note for note in result.notes)
    assert has_note == (alignment == "body")


@pytest.mark.parametrize("h", [None, 0.5])
@pytest.mark.parametrize("alpha_deg", [0.0, 5.0])
def test_pure_pitch_response_zero_frequency_is_its_limit(h, alpha_deg):
    out = vt.dynamic_derivatives(
        _wing(), vt.FlightCondition(V_inf=25.0, alpha=np.radians(alpha_deg), h=h),
        vt.SolverSettings(n_panels=4, n_chord=4), k=[0.0, 1e-3], wake_chords=1.0,
    )
    for name in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        combined = h is None or alpha_deg == 0.0
        expected = out.k0[f"{name}_alpha"] + out.k0[f"{name}_h_dot"] if combined else 0.0
        assert out.H_pureq[name][0] == pytest.approx(expected, abs=1e-13)
        assert out.H_pureq[name][0].imag == 0.0
        assert out.H_pureq[name][0].real == pytest.approx(out.H_pureq[name][1].real, abs=5e-3)


def test_shear_documentation_uses_the_lift_direction():
    assert "lift_direction(alpha)" in vt.linear_shear.__doc__
    page = Path(__file__).resolve().parents[1] / "docs/user/how_to_time_response.md"
    assert "or `z` in free air" not in page.read_text(encoding="utf-8")


@pytest.mark.parametrize("module", [vortex_ring, vortex_ring_numba])
def test_ring_kernel_docs_name_the_existing_gpu_backend(module):
    assert "ventorum.gpu.ring_kernels" in module.__doc__
    assert "Cython and GPU" not in module.__doc__
