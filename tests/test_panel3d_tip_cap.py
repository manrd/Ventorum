# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Tests for the surface gradient on the flat tip caps of 3DP wings.

The centroids of the cap panels of a cambered section follow the camber
line, so the edge-neighbour least-squares stencil of a cap panel is almost
one-dimensional. Before the fix the fit kept the weak direction across the
chord, and round-off in the doublet values gave cap pressures of order 1e3
to 1e4. With dihedral the cap force then changed the lift. A cap panel now
keeps only the gradient along its row of neighbours, as a symmetric section
already did.
"""

from __future__ import annotations

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.core.datatypes import FlightCondition, LiftingSurface, WingSection
from ventorum.panel3d.kernels import _precompute_geometry
from ventorum.panel3d.mesh import check_mesh, mesh_lifting_surface
from ventorum.panel3d.post import (
    _build_surface_gradient_operator_reference,
    build_surface_gradient_operator,
)
from ventorum.panel3d.images import reconstruct_full_mesh
from ventorum.panel3d.solver import PanelSolver, _standardize_panels

ALPHA = np.radians(3.0)

# NACA 0012 results before the fix (commit 87fcc02), from this test setup:
# (CL, CD_pressure, CDi_trefftz, Cm, Cl) and the Cp of the right cap panels.
# The fix does not change a symmetric section: its cap stencils are already
# collinear to round-off. The coefficients were stored again after the
# change to least-squares node values in the surface gradient of the
# interior panels. With the previous inverse-distance node values
# (_build_surface_gradient_operator_shepard) this setup gives the previous
# values bit for bit, so only the gradient moves them. The cap Cp and the
# Trefftz drag do not change (the cap rows keep the row-only fit). On this
# mesh (12 chordwise panels) the near-field pressure drag is about 1.6 to
# 1.8 times the Trefftz drag (it was negative before); the trust score
# gives a note below 16 chordwise panels.
# CDi_trefftz updated for the VLM Trefftz evaluation point and per-strip
# core (old: 0.00247650183660262 at 0 deg, 0.0024940655832007483 at 10 deg).
# Updated again for the merge of the trailing vortices per trace node with
# one core per node from the shortest adjacent strip (old:
# 0.0028198642340068387 at 0 deg, 0.002901194035700896 at 10 deg).
# CL, CD_pressure and Cm include the inverse-distance fit at the trailing
# edge. The tip cap still uses its original row fit. Its Cp changes
# because the mesh follows the smooth section between input stations.
# At 10 deg dihedral the new section geometry between input stations
# changes CL, pressure drag and Cm. The row fit on the cap stays the same.
_BASE_0012 = {
    0.0: (
        (0.2511583274234266, 0.00443521712324013, 0.0028201047641297676, -0.06093365221646695,
         7.196668502059394e-18),
        [-0.07742089459915524, -0.102759571458239, -0.10672169246789753, -0.10024937444658466,
         -0.09106090300555625, -0.08094830273216913, -0.06912722297365881, -0.0543457074998106,
         -0.03509250772382688, -0.011089691779869737, 0.010793653328869945, 0.021715896059144812],
    ),
    10.0: (
        # Cm moved by 1.8e-6 relative when the moment arm became the panel
        # area centroid (the dihedral panels are not parallelograms).
        (0.24995542717849445, 0.004042568271159492, 0.002900424670031931, -0.06371239977874209,
         -1.7289876153349012e-17),
        [-0.041229393690777716, -0.0682240701284691, -0.08203529256058562, -0.08543222690348884,
         -0.08117761410412028, -0.07218514651956331, -0.05958486541455987, -0.04369476763310409,
         -0.02488620470399283, -0.004799941499959992, 0.009872008174224844, 0.01125237479085106],
    ),
}


def _wing(dihedral_deg: float) -> LiftingSurface:
    """Return a rectangular wing, semi-span 4 m, chord 1 m."""
    return LiftingSurface(
        name="Wing",
        semi_span=4.0,
        sections=[
            WingSection(y_frac=0.0, chord=1.0, twist=0.0),
            WingSection(y_frac=1.0, chord=1.0, twist=0.0),
        ],
        is_symmetric=True,
        dihedral=np.radians(dihedral_deg),
    )


def _solve(section: str, dihedral_deg: float, tip: str, n_chord: int = 16, n_span: int = 10):
    """Return the half mesh and the result at alpha 3 deg in free air."""
    mesh = mesh_lifting_surface(
        _wing(dihedral_deg), airfoil(section).coords, n_chord=n_chord, n_span=n_span, half=True, tip=tip
    )
    result = PanelSolver(mesh, far_ratio=np.inf).solve(FlightCondition(V_inf=1.0, alpha=ALPHA))
    return mesh, result


@pytest.mark.parametrize("section", ["2412", "4412"])
@pytest.mark.parametrize("dihedral_deg", [0.0, 10.0, 30.0])
def test_cambered_cap_pressure_is_bounded(section, dihedral_deg):
    """The cap pressures of a cambered section are of the order of the wing pressures."""
    mesh, res = _solve(section, dihedral_deg, "flat")
    assert check_mesh(mesh)["watertight"]
    assert check_mesh(mesh)["outward"]
    assert check_mesh(mesh)["valid_panels"]
    kind = np.asarray(mesh.kind)
    cap_cp = np.abs(res.cp[kind == "tip"])
    wing_cp = np.abs(res.cp[kind == "surface"])
    assert np.all(np.isfinite(cap_cp))
    assert cap_cp.max() < 3.0
    assert cap_cp.max() < 3.0 * wing_cp.max()


@pytest.mark.parametrize("section", ["2412", "4412"])
@pytest.mark.parametrize("dihedral_deg", [10.0, 30.0])
def test_cambered_cap_lift_follows_open_tip(section, dihedral_deg):
    """With dihedral the lift of the capped wing stays within 2 % of the open-tip wing."""
    _, flat = _solve(section, dihedral_deg, "flat")
    _, open_tip = _solve(section, dihedral_deg, "none")
    assert flat.CL == pytest.approx(open_tip.CL, rel=0.02)


@pytest.mark.slow
@pytest.mark.parametrize("section", ["2412", "4412"])
@pytest.mark.parametrize("dihedral_deg", [10.0, 30.0])
def test_cambered_cap_lift_follows_open_tip_default_mesh(section, dihedral_deg):
    """On the default mesh (40 chordwise, 20 spanwise panels) the old cap lift was 5 % to 28 % high."""
    _, flat = _solve(section, dihedral_deg, "flat", n_chord=40, n_span=20)
    _, open_tip = _solve(section, dihedral_deg, "none", n_chord=40, n_span=20)
    assert flat.CL == pytest.approx(open_tip.CL, rel=0.02)


@pytest.mark.parametrize("dihedral_deg", [0.0, 10.0])
def test_symmetric_section_does_not_change(dihedral_deg):
    """NACA 0012 gives the results from before the fix (round-off tolerance for other BLAS builds)."""
    mesh, res = _solve("0012", dihedral_deg, "flat", n_chord=12, n_span=8)
    coeffs, cap_cp = _BASE_0012[dihedral_deg]
    got = (res.CL, res.CD_pressure, res.CDi_trefftz, res.Cm, res.Cl)
    # Bit-identical on the machine that stored the values; other numpy and BLAS
    # builds (CI) change the dense solve in the last digits (about 3e-12 seen).
    np.testing.assert_allclose(got, coeffs, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(res.cp[np.asarray(mesh.kind) == "tip"], cap_cp, rtol=1e-10, atol=1e-12)


def test_cap_gradient_array_build_matches_reference():
    """The array build and the loop reference give the same cap rows on a cambered wing."""
    mesh = reconstruct_full_mesh(
        mesh_lifting_surface(_wing(10.0), airfoil("4412").coords, n_chord=12, n_span=6, half=True)
    )
    panels = _standardize_panels(mesh.panels, mesh.nodes)
    geom = _precompute_geometry(mesh.nodes[panels])
    args = (mesh.nodes, panels, geom.centroid, geom.normal, geom.area, mesh.wake_edges)
    op = build_surface_gradient_operator(*args, kinds=mesh.kind)
    ref = _build_surface_gradient_operator_reference(*args, kinds=mesh.kind)
    np.testing.assert_allclose(op.toarray(), ref.toarray(), rtol=1e-12, atol=1e-12)


def test_cap_gradient_is_along_the_row():
    """A cap panel of a cambered section has a gradient in one direction only."""
    mesh = reconstruct_full_mesh(
        mesh_lifting_surface(_wing(0.0), airfoil("2412").coords, n_chord=12, n_span=6, half=True)
    )
    panels = _standardize_panels(mesh.panels, mesh.nodes)
    geom = _precompute_geometry(mesh.nodes[panels])
    op = build_surface_gradient_operator(
        mesh.nodes, panels, geom.centroid, geom.normal, geom.area, mesh.wake_edges, kinds=mesh.kind
    ).toarray()
    kind = np.asarray(mesh.kind)
    for p in np.flatnonzero(kind == "tip"):
        block = op[3 * p:3 * p + 3]
        sv = np.linalg.svd(block, compute_uv=False)
        assert sv[1] <= 1e-10 * sv[0]
    # A surface panel next to the cap keeps a two-dimensional gradient.
    surf = np.flatnonzero(kind == "surface")
    ranks = [np.linalg.matrix_rank(op[3 * p:3 * p + 3]) for p in surf]
    assert min(ranks) == 2
