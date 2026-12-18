# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity checks of the faster CPU paths of the 3D panel solver.

Each test compares a faster path with the earlier computation. A path
that keeps the order of the floating-point operations must give the same
bits. A path that changes the order (several unit onsets in one
triangular solve) must agree to round-off; each tolerance states the
measured difference.
"""

from __future__ import annotations

import types
from dataclasses import fields, replace

import numpy as np
import pytest

from ventorum import FlightCondition, LiftingSurface, WingSection
from ventorum.airfoil import airfoil
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.solver import PanelSolver


def _wing(dihedral_deg: float = 0.0, sweep_deg: float = 0.0) -> LiftingSurface:
    """Return a tapered, twisted wing with lengths in m and angles in rad."""
    return LiftingSurface(
        name="Wing", semi_span=3.0, is_symmetric=True,
        sections=[WingSection(y_frac=0.0, chord=1.0, shape="2412"),
                  WingSection(y_frac=1.0, chord=0.7, shape="2412", twist=np.radians(-2.0))],
        dihedral=np.radians(dihedral_deg), sweep_le=np.radians(sweep_deg),
    )


def _mesh(half: bool = True, n_chord: int = 6, n_span: int = 6, **kwargs):
    """Return a small panel mesh of :func:`_wing`."""
    return mesh_lifting_surface(_wing(**kwargs), airfoil("2412").coords,
                                n_chord=n_chord, n_span=n_span, half=half)


def _conditions(alphas_deg, **kwargs) -> list[FlightCondition]:
    """Return conditions at 30 m/s for angles of attack in deg."""
    return [FlightCondition(V_inf=30.0, alpha=float(np.radians(a)), **kwargs) for a in alphas_deg]


def _bits(actual, expected, name=""):
    """Assert equal values and equal float64 bit patterns."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, name
    assert np.array_equal(actual, expected, equal_nan=True), name
    if actual.dtype == np.float64:
        valid = ~np.isnan(expected)
        assert np.array_equal(actual[valid].view(np.uint64), expected[valid].view(np.uint64)), name


def _results_close(new, old, rtol):
    """Assert that two result lists agree field by field to *rtol* of each field scale."""
    for a, b in zip(new, old, strict=True):
        floor = max(abs(getattr(b, k)) for k in ("CL", "CD_pressure", "CY", "Cl", "Cm", "Cn"))
        for f in fields(b):
            x, y = getattr(a, f.name), getattr(b, f.name)
            if isinstance(y, np.ndarray) and y.dtype.kind == "f":
                scale = max(float(np.max(np.abs(y))) if y.size else 0.0, 1e-300)
                assert np.max(np.abs(x - y), initial=0.0) <= rtol * scale, f.name
            elif isinstance(y, float):
                assert abs(x - y) <= rtol * max(abs(y), floor), f.name
            elif f.name != "condition":
                assert x == y, f.name


def _results_bits(new, old):
    """Assert that two result lists have the same bits in every field."""
    for a, b in zip(new, old, strict=True):
        for f in fields(b):
            x, y = getattr(a, f.name), getattr(b, f.name)
            if isinstance(y, (np.ndarray, float)):
                _bits(x, y, f.name)
            else:
                assert x == y, f.name


# ----------------------------------------------------------------------
# Unit onsets of a half-mesh parity system in one triangular solve
# ----------------------------------------------------------------------


def _column_unit_solutions(self, cfg, lu_info, rhs, cols, parity, image=None, image_m=None):
    """Solve the unit onsets one column at a time (the earlier CPU path)."""
    if parity == "full":
        cfg.unit_mu = self._lu_solve(lu_info, -np.ascontiguousarray(rhs))
        return
    for idx, k in enumerate(cols):
        cfg.unit_mu[:, k] = self._lu_solve(lu_info, -rhs[:, idx])


#: Largest relative difference [-] of the unit solutions and of each result
#: field between one multi-column solve and one solve per column. Both use
#: the same LU factors; only the order of the operations of the triangular
#: solves changes. On 2800 result arrays (free air, ground, pressure Kutta,
#: full and half meshes, both CPU LU backends) the largest measured
#: difference was 4.6e-14 of the field scale (2.6e-14 for cp, 8.2e-15 for
#: the unit solutions). The tolerance is a factor 20 above it.
_UNIT_SOLVE_RTOL = 1e-12


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("cpu_lu", ["scipy", "torch"])
def test_unit_solutions_match_column_solves(backend, cpu_lu):
    """One solve of all unit columns agrees to round-off with one solve per column."""
    if cpu_lu == "torch":
        pytest.importorskip("torch")
    if backend == "numba":
        pytest.importorskip("numba")
    mesh = _mesh()
    conditions = (_conditions([0.0, 4.0]) + [replace(c, beta=0.03, p=0.02) for c in _conditions([2.0])]
                  + _conditions([1.0, 3.0], h=0.6))
    for ground_solver in ("auto", "direct"):
        new = PanelSolver(mesh, backend=backend, cpu_lu=cpu_lu, ground_solver=ground_solver)
        old = PanelSolver(mesh, backend=backend, cpu_lu=cpu_lu, ground_solver=ground_solver)
        old._unit_solutions = types.MethodType(_column_unit_solutions, old)
        res_new = new.solve_conditions(conditions)
        res_old = old.solve_conditions(conditions)
        _results_close(res_new, res_old, _UNIT_SOLVE_RTOL)
        assert new.factorization_count == old.factorization_count
        for key, cfg in new._configs.items():
            ref = old._configs[key].unit_mu
            scale = np.max(np.abs(ref), axis=0)
            assert np.all(np.abs(cfg.unit_mu - ref) <= _UNIT_SOLVE_RTOL * scale)


# ----------------------------------------------------------------------
# Surface gradients of a batch of conditions
# ----------------------------------------------------------------------


@pytest.mark.parametrize("n_conditions", [1, 2, 9, 33])
def test_gradient_superposition_keeps_einsum_bits(n_conditions):
    """One einsum call per condition gives the bits of one call for all conditions."""
    from ventorum.panel3d.solver import _gradient_superposition

    solver = PanelSolver(_mesh(), backend="numpy", cpu_lu="scipy")
    conditions = [replace(c, beta=0.02 * (i % 3), p=0.01 * (i % 2), r=-0.01 * (i % 4 == 1))
                  for i, c in enumerate(_conditions(np.linspace(-4.0, 12.0, n_conditions)))]
    solver.solve_conditions(conditions)
    cfg = solver._configs[("free",)]
    coeffs = np.array([solver._condition_coeffs(c) for c in conditions])
    expected = np.einsum("ck,nkd->cnd", coeffs, cfg.unit_grad, order="C")
    _bits(_gradient_superposition(coeffs, cfg.unit_grad), expected)
    for i in range(n_conditions):
        _bits(_gradient_superposition(coeffs[i:i + 1], cfg.unit_grad), expected[i:i + 1])
    rng = np.random.default_rng(7)
    grad = rng.standard_normal((50, 6, 3))
    weights = rng.standard_normal((n_conditions, 6))
    _bits(_gradient_superposition(weights, grad), np.einsum("ck,nkd->cnd", weights, grad, order="C"))
