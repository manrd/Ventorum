# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Run mesh convergence studies and find the best discretisation.

The module does these tasks:

1. Run a mesh convergence analysis over candidate panel counts and spacing
   schemes.
2. Compare the results with a high-resolution reference solution.
3. Calculate the Grid Convergence Index (GCI, Roache 1998) with the
   observed order of Celik et al. (2008).
4. Find the **minimal mesh** that meets the error tolerance.
5. Recommend a **general mesh** with a margin, for similar geometries,
   sweep angles and flight conditions.
6. Give dimensionless scaling laws (panels per unit aspect ratio, span
   density, spacing rules).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Literal
import warnings
from collections.abc import Sequence

import numpy as np

from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    LiftingSurface,
    SolverResult,
    SolverSettings,
)
from ventorum.core.error_bars import (
    FLOAT32_FLOOR,
    HIGH_ORDER_NOTE,
    ORDER_LOWER,
    _above_formal_order,
    _coefficient_error_bar,
    _level_precision,
    _precision_note,
    observed_order,
)
from ventorum.geometry.processing import discretize_aircraft_surfaces

_LATERAL = ("CY", "Cl", "Cn", "CY_beta", "Cl_beta", "Cn_beta")
# Use the same reference floor as for lift near zero.
_LATERAL_FLOOR = 1e-4


# ═══════════════════════════════════════════════════════════════════════════════
# Data structures for Mesh Convergence Study
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(slots=True)
class MeshConvergencePoint:
    """A single evaluation point in a mesh convergence study.

    Parameters
    ----------
    n_panels : int
        Nominal panels per semi-span on the primary reference surface.
    spacing : str
        Spacing scheme applied ('auto', 'half-cosine', 'cosine', 'uniform', etc.).
    total_panels : int
        Total aerodynamic panels across all surfaces of the aircraft.
    panels_solved : int
        Total number of panels of the lattice that was solved, all surfaces.
        This count holds both halves and all chordwise panels, so it is
        larger than ``n_panels`` when the mesh has several surfaces, a
        mirrored half, or more than one chordwise panel.
    CL : float
        Lift coefficient at the nominal/cruise condition.
    CDi : float
        Induced drag coefficient.
    CD_total : float
        Total drag coefficient (including profile drag if polar data available).
    Cm : float
        Pitching moment coefficient.
    error_cl_pct : float
        Relative percentage error in CL with respect to the reference solution.
    error_cdi_pct : float
        Relative percentage error in CDi with respect to the reference solution.
    error_gamma_l2_pct : float
        Relative L2-norm percentage error of the spanwise circulation distribution Γ(y).
    max_sweep_error_pct : float
        Maximum relative error across all evaluated angles of attack in a sweep.
    mean_sweep_error_pct : float
        Mean relative error across all evaluated angles of attack in a sweep.
    solve_time_ms : float
        Median measured solve time [ms]. Information only: the selection of
        the minimal and recommended meshes does not use it.
    cond_num : float
        Condition number of the aerodynamic influence coefficient (AIC) matrix
        [-]. NaN when it is unknown (the matrix could not be assembled or its
        SVD failed; the study gives a RuntimeWarning with the reason).
    min_panel_ar : float
        Minimum panel aspect ratio (Δy / chord) across all panels.
    is_accurate : bool
        Whether this mesh meets the user-defined accuracy tolerance.
    is_safe : bool
        Whether the mesh avoids numerical ill-conditioning and aspect ratio
        collapse. A level with an unknown condition number is not safe.
    efficiency_score : float
        Composite score that balances accuracy and computational cost [-]:
        ``(panels_solved_ref / panels_solved)**2 / (1 + mean error in %)``,
        with the mean of the CL and CDi errors. The cost is the work of one
        dense solve (panels solved squared), not the measured time, so the
        score is the same on every run and on every machine.
    gci_cl : float | None
        Grid Convergence Index (%) for CL if part of a monotonic refinement triplet.
    gci_cdi : float | None
        Grid Convergence Index (%) for CDi if part of a monotonic refinement triplet.
    result : SolverResult | None
        Full solver result for this mesh configuration.
    lateral_value : float or None
        Selected lateral coefficient [-] or sideslip derivative [1/rad].
    error_lateral_pct : float or None
        Error of the selected lateral quantity at the primary condition [%].
    """

    n_panels: int
    spacing: str
    total_panels: int
    panels_solved: int
    CL: float
    CDi: float
    CD_total: float | None = None
    Cm: float = 0.0
    error_cl_pct: float = 0.0
    error_cdi_pct: float = 0.0
    error_gamma_l2_pct: float = 0.0
    max_sweep_error_pct: float = 0.0
    mean_sweep_error_pct: float = 0.0
    solve_time_ms: float = 0.0
    cond_num: float = 1.0
    min_panel_ar: float = 0.1
    is_accurate: bool = True
    is_safe: bool = True
    efficiency_score: float = 1.0
    gci_cl: float | None = None
    gci_cdi: float | None = None
    result: SolverResult | None = None
    lateral_value: float | None = None
    error_lateral_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert convergence point to serializable dictionary."""
        cd_tot = float(self.CD_total) if self.CD_total is not None else float(self.CDi)
        data = {
            "n_panels": self.n_panels,
            "spacing": self.spacing,
            "total_panels": self.total_panels,
            "panels_solved": self.panels_solved,
            "CL": float(self.CL),
            "CDi": float(self.CDi),
            "CD_total": cd_tot,
            "Cm": float(self.Cm),
            "error_cl_pct": float(self.error_cl_pct),
            "error_cdi_pct": float(self.error_cdi_pct),
            "error_gamma_l2_pct": float(self.error_gamma_l2_pct),
            "max_sweep_error_pct": float(self.max_sweep_error_pct),
            "mean_sweep_error_pct": float(self.mean_sweep_error_pct),
            "solve_time_ms": float(self.solve_time_ms),
            "cond_num": float(self.cond_num),
            "min_panel_ar": float(self.min_panel_ar),
            "is_accurate": bool(self.is_accurate),
            "is_safe": bool(self.is_safe),
            "efficiency_score": float(self.efficiency_score),
            "gci_cl": float(self.gci_cl) if self.gci_cl is not None else None,
            "gci_cdi": float(self.gci_cdi) if self.gci_cdi is not None else None,
        }
        if self.lateral_value is not None:
            data["lateral_value"] = self.lateral_value
            data["error_lateral_pct"] = self.error_lateral_pct
        return data


@dataclass(slots=True)
class GeneralizationGuideline:
    """Design guidelines and dimensionless scaling laws extracted from the convergence study.

    Provides rules to transfer the optimal mesh parameters to similar geometries,
    aspect ratios, and operating conditions.

    Attributes
    ----------
    aspect_ratio : float
        Aspect ratio of the studied geometry [-].
    semi_span : float
        Semi-span of the studied geometry [m].
    panels_per_semi_span : float
        Recommended panels per metre of semi-span [1/m].
    min_dy_over_chord : float
        Smallest strip width divided by the local chord [-].
    dihedral_threshold_deg : float
        Dihedral above which the guideline adds panels [deg].
    """

    recommended_n_panels: int
    recommended_spacing: str
    proportional_panels: bool
    min_panels: int
    aspect_ratio: float
    semi_span: float
    panels_per_ar: float
    panels_per_semi_span: float
    min_dy_over_chord: float
    dihedral_threshold_deg: float
    sweep_threshold_deg: float
    scaling_formula: str
    multi_surface_scaling_rule: str
    spacing_selection_rule: str
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        """Convert generalization guidelines to dictionary."""
        return {
            "recommended_n_panels": self.recommended_n_panels,
            "recommended_spacing": self.recommended_spacing,
            "proportional_panels": self.proportional_panels,
            "min_panels": self.min_panels,
            "aspect_ratio": float(self.aspect_ratio),
            "semi_span": float(self.semi_span),
            "panels_per_ar": float(self.panels_per_ar),
            "panels_per_semi_span": float(self.panels_per_semi_span),
            "min_dy_over_chord": float(self.min_dy_over_chord),
            "scaling_formula": self.scaling_formula,
            "multi_surface_scaling_rule": self.multi_surface_scaling_rule,
            "spacing_selection_rule": self.spacing_selection_rule,
            "explanation": self.explanation,
        }

    def to_markdown(self) -> str:
        """Format guidelines as markdown documentation."""
        return (
            f"### Mesh Generalization Guidelines for Similar Geometries\n\n"
            f"- **Primary Wing Resolution**: `N = max({self.min_panels}, round({self.panels_per_ar:.2f} * AR))` panels per semi-span.\n"
            f"- **Span Density**: `{self.panels_per_semi_span:.1f}` panels/meter of semi-span.\n"
            f"- **Recommended Spacing**: `{self.recommended_spacing}` (see selection criteria below).\n"
            f"- **Multi-Surface Scaling**: `{self.multi_surface_scaling_rule}`\n"
            f"- **Spacing Selection Rule**: {self.spacing_selection_rule}\n\n"
            f"**Rationale**:\n{self.explanation}\n"
        )


@dataclass
class MeshConvergenceResult:
    """Comprehensive output of an Ventorum mesh convergence study.

    Contains all evaluated mesh points, the identified minimal mesh, the recommended
    production mesh, the reference solution, and generalization rules.

    Parameters
    ----------
    converged : bool
        True only when at least one evaluated level meets the tolerance on
        every checked quantity. When False, the minimal and recommended
        meshes are the finest evaluated level.
    scope : str
        Direction of refinement and chordwise count of the solved meshes.
    """

    case_name: str
    points: list[MeshConvergencePoint]
    minimal_mesh: MeshConvergencePoint
    recommended_mesh: MeshConvergencePoint
    recommended_settings: SolverSettings
    reference_point: MeshConvergencePoint
    reference_result: SolverResult
    tolerance_pct: float
    target_metric: str
    generalization: GeneralizationGuideline
    alpha_tested_deg: list[float]
    geometry_summary: dict[str, Any]
    profiling: dict[str, Any] = field(default_factory=dict)
    # Panel count of each surface that has its own ``n_panels`` (None for the
    # other surfaces), scaled to the recommended mesh.
    recommended_surface_n_panels: list[int | None] = field(default_factory=list)
    converged: bool = False
    # Cause of a NOT CONVERGED study (None when converged). Names the likely
    # cause when the solver is a lifting line on a swept wing.
    diagnosis: str | None = None
    notes: list[str] = field(default_factory=list)
    scope: str = ""

    def summary(self, as_markdown: bool = False) -> str:
        """Format a human-readable or Markdown summary table."""
        ref_cl = self.reference_point.CL
        ref_cdi = self.reference_point.CDi
        ref_panels = self.reference_point.total_panels
        do_sweep = len(self.alpha_tested_deg) > 1
        smallest_err = smallest_reached_error_pct(self.points, self.target_metric, do_sweep)
        lateral = self.reference_point.lateral_value
        extra_header = extra_rule = ""
        if lateral is not None:
            extra_header = f" {self.target_metric} | {self.target_metric} Err% |"
            extra_rule = ":-------:|:-------:|"

        def lateral_columns(pt: MeshConvergencePoint) -> str:
            if pt.lateral_value is None:
                return ""
            return f" {pt.lateral_value:.6g} | {pt.error_lateral_pct:.3f}% |"

        lines: list[str] = []
        if as_markdown:
            lines.append(f"## Ventorum Mesh Convergence Study: {self.case_name}")
            lines.append("")
            lines.append(f"- **Target Tolerance**: `{self.tolerance_pct:.2f}%` on `{self.target_metric}`")
            lines.append(f"- {self.scope}")
            if not self.converged:
                lines.append(
                    f"- **Convergence**: not converged within tolerance `{self.tolerance_pct:.2f}%`; "
                    f"smallest error reached `{smallest_err:.3f}%`."
                )
            lines.append(f"- **Reference Solution**: `N={self.reference_point.n_panels} {self.reference_point.spacing}` ({ref_panels} total panels)")
            ref_tot_drag = f"{self.reference_point.CD_total:.6f}" if self.reference_point.CD_total is not None else f"{ref_cdi:.6f}"
            lines.append(f"  - $C_L = {ref_cl:.6f}$, $C_{{Di}} = {ref_cdi:.6f}$, $C_{{D,tot}} = {ref_tot_drag}$")
            if lateral is not None:
                lines.append(f"  - `{self.target_metric} = {lateral:.6g}`")
            for note in self.notes:
                lines.append(f"- **Note**: {note}")
            lines.append("")
            lines.append(f"| N_ref | Spacing | N_tot | N_sol | CL | CL Err% | CDi Err% | Γ L2 Err% |{extra_header} Max Swp% | Time (ms) | Cond # | Status |")
            lines.append(f"|:-----:|:-------:|:-----:|:-----:|:--:|:-------:|:--------:|:---------:|{extra_rule}:--------:|:---------:|:------:|:------:|")
            for pt in self.points:
                status = "Pass" if pt.is_accurate else "Coarse"
                if self.converged:
                    if pt == self.minimal_mesh:
                        status = "**[MINIMAL]**"
                    if pt == self.recommended_mesh:
                        status = "**[RECOMMENDED]**"
                lines.append(
                    f"| {pt.n_panels} | {pt.spacing} | {pt.total_panels} | {pt.panels_solved} | {pt.CL:.5f} | "
                    f"{pt.error_cl_pct:.3f}% | {pt.error_cdi_pct:.3f}% | {pt.error_gamma_l2_pct:.3f}% |{lateral_columns(pt)} "
                    f"{pt.max_sweep_error_pct:.3f}% | {pt.solve_time_ms:.2f} | {pt.cond_num:.1e} | {status} |"
                )
            lines.append("")
            lines.append("### Optimal Mesh Selection")
            if not self.converged:
                lines.append(
                    f"- **Convergence**: not converged within tolerance `{self.tolerance_pct:.2f}%` on "
                    f"`{self.target_metric}`; smallest error reached `{smallest_err:.3f}%`. "
                    f"No level meets the tolerance, so no mesh is recommended and no scaling "
                    f"guideline is given."
                )
                if self.diagnosis:
                    lines.append(f"- **Likely cause**: {self.diagnosis}")
            else:
                lines.append(
                    f"- **Minimal Mesh**: `N={self.minimal_mesh.n_panels} {self.minimal_mesh.spacing}` "
                    f"({self.minimal_mesh.total_panels} total panels, {self.minimal_mesh.panels_solved} panels solved) -> $C_L$ err: `{self.minimal_mesh.error_cl_pct:.3f}%`, "
                    f"$C_{{Di}}$ err: `{self.minimal_mesh.error_cdi_pct:.3f}%`, Solve time: `{self.minimal_mesh.solve_time_ms:.2f} ms`"
                )
                lines.append(
                    f"- **Recommended Mesh**: `N={self.recommended_mesh.n_panels} {self.recommended_mesh.spacing}` "
                    f"({self.recommended_mesh.total_panels} total panels, {self.recommended_mesh.panels_solved} panels solved) -> $C_L$ err: `{self.recommended_mesh.error_cl_pct:.3f}%`, "
                    f"$C_{{Di}}$ err: `{self.recommended_mesh.error_cdi_pct:.3f}%`, Solve time: `{self.recommended_mesh.solve_time_ms:.2f} ms`"
                )
                lines.append("")
                if self.recommended_mesh.is_safe:
                    lines.append(self.generalization.to_markdown())
                else:
                    lines.append(self.generalization.explanation)
        else:
            w = 115
            ref_tot_drag = f"{self.reference_point.CD_total:.6f}" if self.reference_point.CD_total is not None else f"{ref_cdi:.6f}"
            lines.append("=" * w)
            lines.append(f"Ventorum MESH CONVERGENCE STUDY: {self.case_name.upper()}".center(w))
            lines.append("=" * w)
            lines.append(
                f"Target Tolerance: {self.tolerance_pct:.2f}% ({self.target_metric}) | "
                f"Reference Mesh: N={self.reference_point.n_panels} {self.reference_point.spacing} ({ref_panels} panels)"
            )
            lines.append(self.scope)
            if lateral is not None:
                lines.append(f"Reference {self.target_metric} = {lateral:.6g}")
            if not self.converged:
                lines.append(
                    f"Convergence: not converged within tolerance {self.tolerance_pct:.2f}% "
                    f"({self.target_metric}); smallest error reached {smallest_err:.3f}%."
                )
            lines.append(
                f"Reference Solution: CL = {ref_cl:.6f}, CDi = {ref_cdi:.6f}, CD_total = {ref_tot_drag} "
                f"(solve time: {self.reference_point.solve_time_ms:.2f} ms)"
            )
            for note in self.notes:
                lines.append(f"Note: {note}")
            lines.append("-" * w)
            header = f"{'N_ref':<6} | {'Spacing':<12} | {'N_tot':<6} | {'N_sol':<6} | {'CL':<9} | {'CL Err%':<8} | {'CDi Err%':<9} | {'Gamma L2%':<9} |{extra_header} {'Max Swp%':<9} | {'Time (ms)':<9} | {'Cond #':<9} | {'Status'}"
            lines.append(header)
            lines.append("-" * w)
            for pt in self.points:
                status = "Accurate" if pt.is_accurate else "Coarse"
                if self.converged:
                    if pt == self.minimal_mesh:
                        status = "[MINIMAL]"
                    if pt == self.recommended_mesh:
                        status = "[RECOMMENDED]"
                row = (
                    f"{pt.n_panels:<6d} | {pt.spacing:<12s} | {pt.total_panels:<6d} | {pt.panels_solved:<6d} | {pt.CL:<9.5f} | "
                    f"{pt.error_cl_pct:<7.3f}% | {pt.error_cdi_pct:<8.3f}% | {pt.error_gamma_l2_pct:<8.3f}% |{lateral_columns(pt)} "
                    f"{pt.max_sweep_error_pct:<8.3f}% | {pt.solve_time_ms:<9.2f} | {pt.cond_num:<9.1e} | {status}"
                )
                lines.append(row)
            lines.append("-" * w)
            if not self.converged:
                lines.append(
                    f"[!] NOT CONVERGED: not converged within tolerance {self.tolerance_pct:.2f}% ({self.target_metric}); "
                    f"smallest error reached {smallest_err:.3f}%. No level meets the tolerance, so no mesh "
                    f"is recommended and no scaling guideline is given."
                )
                if self.diagnosis:
                    lines.append(f"[!] Likely cause: {self.diagnosis}")
            else:
                spd_min = self.reference_point.solve_time_ms / max(self.minimal_mesh.solve_time_ms, 1e-6)
                spd_rec = self.reference_point.solve_time_ms / max(self.recommended_mesh.solve_time_ms, 1e-6)
                lines.append(
                    f"[+] MINIMAL MESH:     N={self.minimal_mesh.n_panels:<2d} {self.minimal_mesh.spacing:<11s} "
                    f"({self.minimal_mesh.total_panels} panels, {self.minimal_mesh.panels_solved} solved) | CL err: {self.minimal_mesh.error_cl_pct:.3f}% | "
                    f"CDi err: {self.minimal_mesh.error_cdi_pct:.3f}% | Time: {self.minimal_mesh.solve_time_ms:.2f}ms ({spd_min:.1f}x speedup)"
                )
                lines.append(
                    f"[+] RECOMMENDED MESH: N={self.recommended_mesh.n_panels:<2d} {self.recommended_mesh.spacing:<11s} "
                    f"({self.recommended_mesh.total_panels} panels, {self.recommended_mesh.panels_solved} solved) | CL err: {self.recommended_mesh.error_cl_pct:.3f}% | "
                    f"CDi err: {self.recommended_mesh.error_cdi_pct:.3f}% | Time: {self.recommended_mesh.solve_time_ms:.2f}ms ({spd_rec:.1f}x speedup)"
                )
                if self.recommended_mesh.is_safe:
                    lines.append(
                        f"    -> Scaling Guideline: k_AR = {self.generalization.panels_per_ar:.2f} panels/AR. "
                        f"For similar geometries: N ~= max({self.generalization.min_panels}, round({self.generalization.panels_per_ar:.2f} * AR))."
                    )
                else:
                    lines.append(self.generalization.explanation)
            if self.profiling:
                t_tot = self.profiling.get("t_total_ms", 0.0)
                t_ref = self.profiling.get("t_ref_ms", 0.0)
                t_cands = self.profiling.get("t_cands_ms", 0.0)
                t_ana = self.profiling.get("t_analysis_ms", 0.0)
                th_p = self.profiling.get("throughput_panels_sec", 0.0)
                th_s = self.profiling.get("throughput_solves_sec", 0.0)
                lines.append("-" * w)
                lines.append(
                    f"[*] Study Execution Profile: Total={t_tot:.1f}ms | Ref Solve={t_ref:.1f}ms ({(t_ref/max(t_tot,1e-6))*100:.1f}%) | "
                    f"Candidate Sweep={t_cands:.1f}ms ({(t_cands/max(t_tot,1e-6))*100:.1f}%) | Analytics={t_ana:.1f}ms | "
                    f"Throughput: {th_p:.0f} panels/s, {th_s:.1f} solves/s"
                )
            lines.append("=" * w)

        return "\n".join(lines)

    def plot(self, save_path: str | Path | None = None, show: bool = False) -> Any:
        """Generate a 4-panel publication-grade mesh convergence plot."""
        from ventorum.visualization.convergence import plot_mesh_convergence
        return plot_mesh_convergence(self, save_path=save_path, show=show)

    def to_dict(self) -> dict[str, Any]:
        """Convert entire study to a JSON-serializable dictionary."""
        if self.converged:
            minimal: dict[str, Any] | None = self.minimal_mesh.to_dict()
            recommended: dict[str, Any] | None = self.recommended_mesh.to_dict()
            settings: dict[str, Any] | None = {
                "n_panels": self.recommended_settings.n_panels,
                "spacing": self.recommended_settings.spacing,
                "proportional_panels": self.recommended_settings.proportional_panels,
                "min_panels": self.recommended_settings.min_panels,
                "use_symmetry": self.recommended_settings.use_symmetry,
                "n_chord": self.recommended_settings.n_chord,
                "surface_n_panels": list(self.recommended_surface_n_panels),
            }
            generalization: dict[str, Any] | None = self.generalization.to_dict()
        else:
            # No level meets the tolerance: no recommended level and no
            # scaling guideline.
            minimal = None
            recommended = None
            settings = None
            generalization = None
        return {
            "case_name": self.case_name,
            "scope": self.scope,
            "converged": bool(self.converged),
            "tolerance_pct": float(self.tolerance_pct),
            "target_metric": self.target_metric,
            "alpha_tested_deg": [float(a) for a in self.alpha_tested_deg],
            "geometry_summary": self.geometry_summary,
            "reference": self.reference_point.to_dict(),
            "minimal_mesh": minimal,
            "recommended_mesh": recommended,
            "recommended_settings": settings,
            "generalization": generalization,
            "diagnosis": self.diagnosis,
            "notes": list(self.notes),
            "points": [p.to_dict() for p in self.points],
            "profiling": self.profiling,
        }

    def to_dataframe(self) -> Any:
        """Export convergence points to a pandas DataFrame (if pandas is available)."""
        try:
            import pandas as pd
            records = [p.to_dict() for p in self.points]
            return pd.DataFrame(records)
        except ImportError as e:
            raise ImportError("pandas is required for to_dataframe(). Install with 'pip install pandas'.") from e


# ═══════════════════════════════════════════════════════════════════════════════
# Core Study Engine
# ═══════════════════════════════════════════════════════════════════════════════

def _scaled_count(count: int, n_level: int, n_base: int) -> int:
    """Return the spanwise count of one surface at a study level."""
    return max(4, int(round(count * (n_level / max(int(n_base), 1)))))


def _refinement_counts(aircraft: Aircraft, levels: list[int], n_base: int) -> list[int]:
    """Check each override and return the counts for the refinement ratios.

    The nominal count represents the main surface. When every surface
    overrides it, use the actual counts of the main surface instead.
    """
    for surface in aircraft.surfaces:
        if surface.n_panels is None:
            continue
        counts = [_scaled_count(surface.n_panels, n, n_base) for n in levels]
        if len(set(counts)) != len(counts):
            raise ValueError(
                f"Surface {surface.name!r} has the same panel count at two levels {counts}. "
                "Use a larger spanwise count or a larger refinement ratio."
            )
    if all(s.n_panels is not None for s in aircraft.surfaces):
        main = aircraft.surfaces[aircraft.main_surface_index()]
        return [_scaled_count(main.n_panels, n, n_base) for n in levels]
    return levels


def _level_aircraft(aircraft: Aircraft, n_level: int, n_base: int) -> Aircraft:
    """Aircraft for one mesh level.

    A surface with its own ``n_panels`` keeps it for every level of the
    solver settings, so the study would not refine it. Here that count is
    taken as the count for *n_base* panels and is scaled by
    ``n_level / n_base`` (at least 4, the smallest count that the input
    check accepts). A surface with its own ``spacing`` keeps it.
    """
    from ventorum.geometry.lattice import _has_node_motion

    # Error bars check the input arrays on the fine mesh. A coarser
    # level has different stations but the same zero motion.
    zero = [i for i, s in enumerate(aircraft.surfaces)
            if n_level != n_base and s.node_displacements is not None and not _has_node_motion(s)]
    if not zero and all(s.n_panels is None for s in aircraft.surfaces):
        return aircraft
    out = aircraft.clone()
    for i in zero:
        out.surfaces[i].node_displacements = None
    for surf in out.surfaces:
        if surf.n_panels is not None:
            surf.n_panels = _scaled_count(surf.n_panels, n_level, n_base)
    return out


def _level_key(aircraft: Aircraft, settings: SolverSettings, n_level: int) -> tuple:
    """Key of the mesh that a level gives (two levels with the same key give the same mesh)."""
    from ventorum.geometry.lattice import resolve_spacing
    from ventorum.solvers.factory import resolve_solver_type

    canonical = resolve_solver_type(settings.solver_type)
    collocation = "vlm" if canonical == "vlm" else "llt"
    spacings = tuple(
        resolve_spacing(s.spacing if s.spacing is not None else settings.spacing, s, collocation)
        for s in aircraft.surfaces
    )
    return (int(n_level), spacings)


def _mesh_stats(
    res: SolverResult, aircraft: Aircraft, settings: SolverSettings, use_symmetry: bool,
) -> tuple[int, float, int]:
    """Total spanwise panels, smallest panel width / chord, and panels solved.

    The third value is the total number of panels of the lattice that was
    solved, all surfaces (both halves and all chordwise panels).
    """
    lat = res.details.get("lattice") if res.details else None
    if lat is not None:
        # With symmetry, the left half of a symmetric surface is not counted.
        counted = (lat.strip_is_right | (lat.strip_mirror < 0)) if use_symmetry else np.ones(lat.n_strips, bool)
        min_ar = float(np.min(lat.width / np.maximum(lat.chord, 1e-12)))
        return int(np.sum(counted)), min_ar, int(lat.n_panels)
    ds = discretize_aircraft_surfaces(aircraft, settings, half_mesh=use_symmetry)
    min_ar = min(float(np.min(d.dy_panels / np.maximum(d.chords, 1e-12))) for d in ds)
    total = sum(len(d.dy_panels) for d in ds)
    mesh = res.details.get("mesh") if res.details else None
    panels_solved = len(mesh.panels) if mesh is not None else total
    return total, min_ar, panels_solved


def _span_coordinate(res: SolverResult, s_idx: int) -> np.ndarray:
    """Span fraction (eta, signed) of the strips of surface *s_idx*.

    It is measured along the surface, so it is correct also for a vertical
    or a highly dihedral surface. Without a lattice (Fourier solver) the
    coordinate is y divided by its largest value.
    """
    sw = res.spanwise[s_idx]
    lat = res.details.get("lattice") if res.details else None
    if lat is not None and s_idx < len(lat.surfaces):
        eta = np.asarray(lat.eta[lat.surfaces[s_idx].strips], dtype=float)
        if eta.size == len(sw.gamma):
            return eta
    y = np.asarray(sw.y, dtype=float)
    return y / max(float(np.max(np.abs(y))), 1e-12) if y.size else y


def _gamma_l2_error_pct(res: SolverResult, ref_res: SolverResult) -> float:
    """Mean over the surfaces of the relative L2 error of the circulation [%].

    Each surface is compared along its span fraction, over the inner 95 % of
    the span.
    """
    l2_errs = []
    for s_idx in range(min(len(res.spanwise), len(ref_res.spanwise))):
        g_cand = np.asarray(res.spanwise[s_idx].gamma, dtype=float)
        g_ref = np.asarray(ref_res.spanwise[s_idx].gamma, dtype=float)
        if g_cand.size == 0 or g_ref.size == 0:
            continue
        e_cand = _span_coordinate(res, s_idx)
        e_ref = _span_coordinate(ref_res, s_idx)
        o_c = np.argsort(e_cand, kind="stable")
        e_cand, g_cand = e_cand[o_c], g_cand[o_c]
        b_s = max(float(np.max(np.abs(e_ref))), 1e-12)
        mask = np.abs(e_ref) <= 0.95 * b_s
        e_eval = e_ref[mask] if np.any(mask) else e_ref
        g_ref_eval = g_ref[mask] if np.any(mask) else g_ref
        gamma_interp = np.interp(e_eval, e_cand, g_cand)
        norm_diff = np.linalg.norm(gamma_interp - g_ref_eval)
        norm_ref = np.linalg.norm(g_ref_eval)
        l2_errs.append((norm_diff / max(norm_ref, 1e-12)) * 100.0)
    return float(np.mean(l2_errs)) if l2_errs else 0.0


def _solve_sweep(
    aircraft: Aircraft,
    condition: FlightCondition,
    settings: SolverSettings,
    alpha_sweep_deg: Sequence[float],
    primary: SolverResult,
) -> list[SolverResult]:
    """Solve each angle of the sweep; an angle equal to the primary condition uses *primary*."""
    from ventorum import analyze

    out: list[SolverResult] = []
    for alpha in alpha_sweep_deg:
        a_rad = float(np.radians(alpha))
        if np.isclose(a_rad, condition.alpha, rtol=0.0, atol=1e-12):
            out.append(primary)
            continue
        cond_a = condition.clone()
        cond_a.alpha = a_rad
        out.append(analyze(aircraft, condition=cond_a, settings=settings))
    return out


@dataclass(slots=True)
class _Sample:
    """Keep only the scalars needed to check one angle after the sweep."""

    values: dict[str, float]
    n_chord: int | None
    precision: str
    # The GPU memory notes of each solve of the sample (a CPU fallback).
    memory_notes: list[list[str]]


def _memory_notes(result: SolverResult) -> list[str]:
    """Return the notes of *result* on a CPU fallback after a memory problem of the GPU."""
    from ventorum.gpu.memory import is_memory_note

    return [n for n in result.details.get("notes", ()) if is_memory_note(n)]


def _level_samples(
    aircraft: Aircraft, condition: FlightCondition, settings: SolverSettings,
    primary: SolverResult, angles: Sequence[float], target: str,
) -> list[_Sample]:
    """Return the primary sample, then one sample per angle of attack [deg].

    Use the central difference of Ventorum's static derivatives for beta
    (Etkin and Reid, 1996). Keep the chordwise count of the base solve at
    each angle. Coefficients are dimensionless and derivatives use 1/rad.
    """
    from ventorum import analyze

    def sample(result: SolverResult) -> _Sample:
        memory_notes = [_memory_notes(result)]
        lattice = result.details.get("lattice")
        nc = lattice.n_chord if lattice is not None else result.details.get("panel", {}).get("n_chord")
        values = {"CL": result.totals.CL, "CDi": result.totals.CDi}
        if target in _LATERAL:
            if target.endswith("_beta"):
                step = float(np.radians(1.0))
                fixed = settings.clone()
                if nc is not None:
                    fixed.n_chord = int(nc)
                coeff = target.removesuffix("_beta")
                pair = []
                for delta in (step, -step):
                    stepped = (result.condition or condition).clone()
                    stepped.beta += delta
                    side = analyze(aircraft, condition=stepped, settings=fixed)
                    memory_notes.append(_memory_notes(side))
                    pair.append(getattr(side.totals, coeff))
                values[target] = float((pair[0] - pair[1]) / (2.0 * step))
            else:
                values[target] = float(getattr(result.totals, target))
        return _Sample(values, nc, _level_precision(result), memory_notes)

    base = sample(primary)
    sweep = _solve_sweep(aircraft, condition, settings, angles, primary)
    return [base, *(base if res is primary else sample(res) for res in sweep)]


def _study_scope(
    aircraft: Aircraft, condition: FlightCondition, settings: SolverSettings,
    counts: set[int], notes: list[str],
) -> str:
    """Report the chordwise counts in use and check the solver guidance."""
    from ventorum.core.trust import PANEL3D_N_CHORD_WARN
    from ventorum.solvers.factory import resolve_solver_type
    from ventorum.solvers.horseshoe import VortexLatticeSolver

    solver = resolve_solver_type(settings.solver_type)
    scope = "spanwise study only, n_chord = "
    if solver == "fourier":
        return scope + "not applicable (Fourier)"
    if solver == "panel3d":
        guide = PANEL3D_N_CHORD_WARN
    elif solver == "vlm":
        auto = settings.clone()
        auto.n_chord = None
        guide = VortexLatticeSolver().resolve_n_chord(aircraft, auto, condition, None)
    else:
        return scope + "1 (lifting line)"
    if not counts:
        counts.add(settings.n_chord or guide)
    if min(counts) < guide:
        notes.append(
            f"The chordwise count n_chord = {min(counts)} is below the {solver} guidance of {guide}. "
            "Check chordwise convergence separately."
        )
    if len(counts) > 1:
        notes.append("The chordwise count varies. Set n_chord to one value to isolate spanwise changes.")
    return scope + ", ".join(str(n) for n in sorted(counts))


def _reference_outlier(
    aircraft: Aircraft, n_base: int, settings: SolverSettings, reference: list[_Sample],
    levels: dict[int, list[_Sample]], limits: dict[str, float],
    sweep_limits: dict[str, float], angles: Sequence[float],
) -> str | None:
    """Check the reference against the three finest comparable candidates.

    Use the independent numerical interval of Roache (1998) and Celik et
    al. (2008) with the actual spanwise ratios. Only check quantities that
    miss their absolute tolerance at the finest level. Angles use deg.
    """
    from ventorum.geometry.lattice import _surface_count

    if len(levels) < 3:
        return None
    ref_n = settings.n_panels
    finest = sorted(levels, reverse=True)[:3]
    # Overrides and the minimum of proportional allocation can repeat a
    # surface mesh. Use the counts of the main surface for the ratios.
    ref_semi = max(s.semi_span for s in aircraft.surfaces)
    level = settings.clone()
    span_counts = []
    for n in [ref_n, *finest]:
        level.n_panels = n
        span_counts.append([
            _scaled_count(s.n_panels, n, n_base) if s.n_panels is not None else _surface_count(s, level, ref_semi)
            for s in aircraft.surfaces
        ])
    if any(len(set(row)) != 4 for row in zip(*span_counts)):
        return None
    main = aircraft.main_surface_index()
    counts = [row[main] for row in span_counts[1:]]
    if ref_n <= finest[0] or any(a / b < 1.15 for a, b in zip(counts, counts[1:])):
        return None
    for i, ref in enumerate(reference):
        samples = [levels[n][i] for n in finest]
        if any(s.n_chord != ref.n_chord for s in samples):
            continue
        for name, limit in (limits if i == 0 else sweep_limits).items():
            values = [s.values[name] for s in samples]
            change = ref.values[name] - values[0]
            if not np.isfinite(change) or abs(change) <= limit:
                continue
            precisions = [s.precision for s in samples]
            bar = _coefficient_error_bar(name, values, counts, precisions)
            layer = bar.layers["numerical"]
            if layer.state not in ("monotonic", "roundoff") or layer.half_width is None:
                continue
            floor = FLOAT32_FLOOR if "float32" in [*precisions, ref.precision] else 1e-12
            if abs(change) <= max(layer.half_width, floor * max(1.0, abs(values[0]))):
                continue
            angle = f" at alpha {angles[i - 1]:g} deg" if i else ""
            trend = "a monotonic Richardson trend" if layer.state == "monotonic" else "agreement to round-off"
            return (
                f"The reference (N={ref_n}) is a possible outlier for {name}{angle}. "
                f"Levels {finest[::-1]} show {trend}. The reference value {ref.values[name]:.6g} "
                f"lies outside their numerical interval. Check the reference with another spanwise count."
            )
    return None


# Errors of the condition-number check that the study reports as an unknown
# value: a lattice that cannot be built or assembled (ValueError), an SVD
# that does not converge (LinAlgError) and a matrix too large for the dense
# SVD (MemoryError). Other errors are defects and are not caught.
_COND_ERRORS = (ValueError, np.linalg.LinAlgError, MemoryError)


def _condition_number(aircraft: Aircraft, condition: FlightCondition, settings: SolverSettings,
                      label: str) -> float:
    """Return the 2-norm condition number [-] of the system matrix of one mesh level.

    When the matrix cannot be assembled or its SVD fails (``_COND_ERRORS``),
    the value is unknown: the function gives a RuntimeWarning with the
    reason and returns NaN. A level with an unknown condition number is not
    safe (see ``is_safe`` of :class:`MeshConvergencePoint`).
    """
    from ventorum.solvers.lattice_base import assemble_system_matrix

    try:
        return float(np.linalg.cond(assemble_system_matrix(aircraft, condition, settings)))
    except _COND_ERRORS as exc:
        warnings.warn(
            f"The condition number of the {label} mesh is unknown: {type(exc).__name__}: {exc}. "
            "The study stores NaN, and a candidate level with an unknown condition number is not safe.",
            RuntimeWarning, stacklevel=3)
        return float("nan")


def _evaluate_candidate(
    aircraft: Aircraft,
    condition: FlightCondition,
    settings: SolverSettings,
    alpha_sweep_deg: Sequence[float],
    ref_res: SolverResult,
    ref_samples: list[_Sample],
    sweep_scales: dict[str, float],
    target_metric: str,
    n_repeats: int = 1,
) -> tuple[SolverResult, float, float, float, float, float, float, int, int, list[_Sample]]:
    """Execute evaluation of a candidate mesh, computing errors, time, and conditioning.

    Returns ``(result, solve_ms, cond_num, min_panel_ar, max_sweep_err, mean_sweep_err,
    gamma_l2_err, total_panels, panels_solved, samples)``.
    """
    from ventorum import analyze

    cond_num = _condition_number(aircraft, condition, settings,
                                 f"candidate ({settings.n_panels} panels, {settings.spacing})")

    # Measure timing on the primary flight condition
    times: list[float] = []
    res_primary = None
    for _ in range(max(1, n_repeats)):
        t0 = time.perf_counter()
        res_primary = analyze(aircraft, condition=condition, settings=settings)
        times.append((time.perf_counter() - t0) * 1000.0)
    t_solve_ms = float(np.median(times)) if times else 0.0

    tot_panels, min_ar, panels_solved = _mesh_stats(res_primary, aircraft, settings, settings.use_symmetry)

    samples = _level_samples(aircraft, condition, settings, res_primary, alpha_sweep_deg, target_metric)
    sweep_errors = [
        max(abs(s.values[k] - ref.values[k]) / scale * 100.0 for k, scale in sweep_scales.items())
        for s, ref in zip(samples[1:], ref_samples[1:])
    ]

    max_swp_err = float(np.max(sweep_errors)) if sweep_errors else 0.0
    mean_swp_err = float(np.mean(sweep_errors)) if sweep_errors else 0.0

    # L2 circulation error compared to reference, per surface along its span.
    l2_gamma_err = _gamma_l2_error_pct(res_primary, ref_res)

    return res_primary, t_solve_ms, cond_num, min_ar, max_swp_err, mean_swp_err, l2_gamma_err, tot_panels, panels_solved, samples


def _monotonic_gci_pct(
    f_coarse: float,
    f_med: float,
    f_fine: float,
    r32: float,
    r21: float,
    float32: bool = False,
    notes: list[str] | None = None,
    label: str = "",
) -> float | None:
    """Return the relative Grid Convergence Index [%] for a monotonic triplet.

    Parameters
    ----------
    f_coarse : float
        Coarse-level coefficient value [-].
    f_med : float
        Medium-level coefficient value [-].
    f_fine : float
        Fine-level coefficient value [-].
    r32 : float
        Refinement ratio of medium to coarse (``n_med / n_coarse``) [-].
    r21 : float
        Refinement ratio of fine to medium (``n_fine / n_med``) [-].
    float32 : bool
        Whether any level used float32 arithmetic.
    notes : list of str or None
        Collect the reason for a conservative interval.
    label : str
        Coefficient, spacing and counts for the note.

    Returns
    -------
    float or None
        Relative GCI [%] on the fine level when the triplet converges
        monotonically at a positive observed order, else ``None``.
    """
    e23 = f_fine - f_med
    e12 = f_med - f_coarse
    if (e23 * e12) <= 0.0 or abs(e23) == 0.0:
        return None
    if float32:
        floor = FLOAT32_FLOOR * max(1.0, abs(f_coarse), abs(f_med), abs(f_fine))
        if max(abs(e23), abs(e12)) <= floor:
            return None
    order = observed_order(f_fine, f_med, f_coarse, r21, r32)
    if order is None:
        return None
    scale = max(abs(f_fine), 1e-6)
    if _above_formal_order(order):
        if notes is not None:
            notes.append(f"{label}: {HIGH_ORDER_NOTE}.")
        return float(3.0 * max(abs(e23), abs(e12)) / scale * 100.0)
    safety = 1.25 if order >= ORDER_LOWER else 3.0
    p_used = max(order, ORDER_LOWER)
    denom = (r21 ** p_used) - 1.0
    if denom <= 1e-6:
        return None
    gci = safety * abs(e23 / scale) / denom
    return float((max(gci, floor / scale) if float32 else gci) * 100.0)


def _compute_gci_triplets(
    points_by_spacing: dict[str, list[MeshConvergencePoint]],
    aircraft: Aircraft | None = None,
    n_base: int = 1,
    notes: list[str] | None = None,
) -> None:
    """Compute observed order and Grid Convergence Index (GCI) for monotonic triplets."""
    for _sp, pts in points_by_spacing.items():
        if len(pts) < 3:
            continue
        # Sort by panel count
        sorted_pts = sorted(pts, key=lambda p: p.n_panels)
        for i in range(len(sorted_pts) - 2):
            p1, p2, p3 = sorted_pts[i], sorted_pts[i + 1], sorted_pts[i + 2]
            counts = [p1.n_panels, p2.n_panels, p3.n_panels]
            if aircraft is not None:
                try:
                    counts = _refinement_counts(aircraft, counts, n_base)
                except ValueError as exc:
                    if notes is not None:
                        notes.append(f"No GCI for {_sp} levels {counts}. {exc}")
                    continue
            n1, n2, n3 = counts
            r12 = n2 / max(n1, 1)
            r23 = n3 / max(n2, 1)
            if r12 < 1.15 or r23 < 1.15:
                continue

            precisions = [_level_precision(p.result) for p in (p1, p2, p3) if p.result is not None]
            single = "float32" in precisions
            if single and notes is not None:
                notes.append(f"GCI for {_sp} levels {counts}. " + _precision_note(precisions, "coarse to fine"))
            label = f"for {_sp} levels {counts}"
            p3.gci_cl = _monotonic_gci_pct(p1.CL, p2.CL, p3.CL, r12, r23, single, notes, f"CL {label}")
            p3.gci_cdi = _monotonic_gci_pct(p1.CDi, p2.CDi, p3.CDi, r12, r23, single, notes, f"CDi {label}")


def _cost_key(p: MeshConvergencePoint) -> tuple[int, int]:
    """Return the deterministic cost of a mesh level for the selection.

    Parameters
    ----------
    p : MeshConvergencePoint
        Evaluated mesh level.

    Returns
    -------
    tuple of int
        ``(total_panels, panels_solved)``. The minimal and recommended meshes
        are the levels with the smallest key. The measured solve time is not
        part of the key, so the selection does not change with machine load.
    """
    return (int(p.total_panels), int(p.panels_solved))


def _checked_error_pct(
    pt: MeshConvergencePoint, target_metric: str, do_sweep: bool,
) -> float:
    """Largest error of one level over every checked quantity [%].

    The checked quantities are the ones that ``is_accurate`` tests: the
    target metric, plus the sweep error when a sweep was evaluated.
    """
    if target_metric == "CL":
        err = float(pt.error_cl_pct)
    elif target_metric == "CDi":
        err = float(pt.error_cdi_pct)
    elif target_metric == "circulation":
        err = float(pt.error_gamma_l2_pct)
    elif target_metric in _LATERAL:
        err = float(pt.error_lateral_pct)
    else:
        err = float(max(pt.error_cl_pct, pt.error_cdi_pct))
    if do_sweep:
        err = float(max(err, pt.max_sweep_error_pct))
    return err


def smallest_reached_error_pct(
    points: Sequence[MeshConvergencePoint], target_metric: str, do_sweep: bool,
) -> float:
    """Smallest checked error reached by any evaluated level [%]."""
    if not points:
        return float("nan")
    return float(min(_checked_error_pct(p, target_metric, do_sweep) for p in points))


def run_mesh_convergence_study(
    case: Any,
    condition: FlightCondition | None = None,
    *,
    tolerance_pct: float = 0.5,
    cl_tolerance_pct: float | None = None,
    cdi_tolerance_pct: float | None = None,
    target_metric: Literal["both", "CL", "CDi", "circulation", "CY", "Cl", "Cn", "CY_beta", "Cl_beta", "Cn_beta"] = "both",
    spacing_schemes: Sequence[str] | str = ("auto", "half-cosine", "cosine", "uniform"),
    panel_counts: Sequence[int] | None = None,
    ref_n_panels: int = 160,
    ref_spacing: str = "auto",
    reference_result: SolverResult | None = None,
    proportional_panels: bool = True,
    robustness_margin: float = 0.8,
    evaluate_sweep: bool | None = None,
    alpha_sweep_deg: Sequence[float] | None = None,
    solver_type: str | None = None,
    use_symmetry: bool = True,
    progress: bool = False,
    apply_to_case: bool = False,
) -> MeshConvergenceResult:
    """Execute a comprehensive aerodynamic mesh convergence study on a case.

    Determines the minimal and recommended mesh configurations that deliver accurate
    aerodynamic forces within tolerance across the studied flight envelope, and extracts
    generalization guidelines that apply to similar geometries and conditions.

    Selection rule. The minimal mesh is the accurate and safe level with the
    smallest cost. The recommended mesh is the robust level (error within
    ``robustness_margin * tolerance_pct``, at least 12 panels) with the smallest
    cost; a robust 'auto' level is preferred. The cost is the pair
    ``(total_panels, panels_solved)``. When two levels have the same cost, the
    level evaluated first is kept (order of ``spacing_schemes``, then of
    ``panel_counts``). The measured solve times are not used, so the same
    case gives the same recommendation on every run and on every machine.
    The solve times stay in the result as information. If a level meets
    the tolerance but no such level is safe, the fallback minimizes the
    largest checked error for the target and the requested sweep.

    Parameters
    ----------
    case : Ventorum | Aircraft | LiftingSurface
        The case or geometry to evaluate. If an `Ventorum` instance is supplied, its
        configured geometry, flight condition, solver settings, and alpha sweep are
        automatically utilized.
    condition : FlightCondition or None
        Flight condition override. If None and case is an instance, uses instance condition.
    tolerance_pct : float
        Overall target percentage error relative to reference (default 0.5%, i.e. 0.005).
    cl_tolerance_pct : float or None
        Explicit tolerance for CL (defaults to `tolerance_pct`).
    cdi_tolerance_pct : float or None
        Explicit tolerance for CDi (defaults to `tolerance_pct`).
    target_metric : str
        Use 'both' (CL and CDi), 'CL', 'CDi' or 'circulation'. These
        targets also check CL and CDi over a requested sweep. To check
        one lateral coefficient [-] at the specified sideslip [rad], use
        'CY', 'Cl' (roll) or 'Cn'. For its derivative [1/rad], use
        'CY_beta', 'Cl_beta' or 'Cn_beta' (central step of 1 deg).
        A lateral target uses tolerance_pct at the primary condition
        and across the sweep. Its reference scale has a floor of 1e-4.
    spacing_schemes : Sequence[str] or str
        Spanwise node spacing schemes to test (e.g. 'auto', 'half-cosine', 'cosine', 'uniform').
    panel_counts : Sequence[int] or None
        Panel counts per semi-span to evaluate. Default: (10, 15, 20, 30, 40, 60, 80).
        At least one count must be below ``ref_n_panels``.
    ref_n_panels : int
        Panels per semi-span for the high-fidelity reference solution (default 160).
    ref_spacing : str
        Spacing scheme for the reference solution (default 'auto').
    reference_result : SolverResult or None
        Optional user-provided reference solution. With a lateral sideslip-derivative target or an alpha
        sweep, the study still solves the reference derivative steps and sweep angles at ``ref_n_panels``
        and ``ref_spacing``, not on the mesh of the given result.
    proportional_panels : bool
        If True, scales panel counts proportionally across surfaces based on relative span.
        A surface with its own ``n_panels`` is refined too: its count is taken as the
        count for the ``n_panels`` of the case settings (default 80) and is scaled with
        each level. A surface with its own ``spacing`` keeps that spacing.
    robustness_margin : float
        Safety factor applied to the tolerance to determine the recommended mesh
        (default 0.8, targeting 0.8 * tolerance_pct to ensure robustness for similar cases).
    evaluate_sweep : bool or None
        Whether to evaluate accuracy across an angle-of-attack sweep. If None, automatically
        detected if case has an alpha sweep configured.
    alpha_sweep_deg : Sequence[float] or None
        Array of angles of attack [deg] for the sweep evaluation.
    solver_type : str or None
        Solver algorithm to use (default from case settings or 'horseshoe').
    use_symmetry : bool
        Whether to utilize symmetry plane acceleration.
    progress : bool
        If True, prints progress updates during execution.
    apply_to_case : bool
        If True and case is an `Ventorum` instance, automatically applies the recommended
        solver settings to the instance.

    Returns
    -------
    MeshConvergenceResult
        Comprehensive result container with points, minimal/recommended meshes, and guidelines.
    """
    from ventorum import analyze
    from ventorum.geometry.lattice import _clear_zero_displacements
    from ventorum.solvers.factory import resolve_solver_type
    from ventorum.solvers.linear import _section_point

    # 1. Unpack case geometry, flight condition, and settings
    is_instance = hasattr(case, "aircraft") and hasattr(case, "settings")
    if is_instance:
        aircraft = case.aircraft.clone()
        base_cond = condition.clone() if condition is not None else case.condition.clone()
        base_settings = case.settings.clone()
        case_name = getattr(case, "name", "Ventorum_Case")
        sweep = case.alpha_sweep_deg if alpha_sweep_deg is None else alpha_sweep_deg
    elif isinstance(case, LiftingSurface):
        aircraft = Aircraft(name=f"{getattr(case, 'name', 'Wing')}_Aircraft", surfaces=[case.clone()])
        aircraft.compute_reference_values()
        base_cond = condition.clone() if condition is not None else FlightCondition(alpha=np.radians(5.0))
        base_settings = SolverSettings()
        case_name = getattr(case, "name", "LiftingSurface")
        sweep = alpha_sweep_deg
    elif isinstance(case, Aircraft):
        aircraft = case.clone()
        aircraft.compute_reference_values()
        base_cond = condition.clone() if condition is not None else FlightCondition(alpha=np.radians(5.0))
        base_settings = SolverSettings()
        case_name = getattr(case, "name", "Aircraft")
        sweep = alpha_sweep_deg
    else:
        raise TypeError(f"Unsupported case type: {type(case)}. Expected Ventorum, Aircraft, or LiftingSurface.")

    # A surface's own n_panels is scaled with the level relative to this count.
    n_base = int(base_settings.n_panels)

    # Override solver settings if requested
    if solver_type is not None:
        base_settings.solver_type = solver_type
    if target_metric not in ("both", "CL", "CDi", "circulation", *_LATERAL):
        raise ValueError(
            f"target_metric {target_metric!r} is not known. Use 'both', 'CL', 'CDi', 'circulation' or one of "
            f"{', '.join(_LATERAL)} (case sensitive: 'Cl' is the rolling moment, 'CL' the lift)."
        )
    lateral = target_metric in _LATERAL
    canonical = resolve_solver_type(base_settings.solver_type)
    if lateral and canonical == "fourier":
        raise ValueError("The Fourier solver has no sideslip model for lateral targets.")
    base_settings.use_symmetry = use_symmetry
    base_settings.proportional_panels = proportional_panels
    _clear_zero_displacements(aircraft, base_settings)

    # Tolerances
    tol_cl = float(cl_tolerance_pct if cl_tolerance_pct is not None else tolerance_pct)
    tol_cdi = float(cdi_tolerance_pct if cdi_tolerance_pct is not None else tolerance_pct)
    sweep_tol = tolerance_pct if lateral else max(tol_cl, tol_cdi)

    # Spacing schemes
    if isinstance(spacing_schemes, str):
        schemes = [spacing_schemes]
    else:
        schemes = list(spacing_schemes)

    # Panel counts to test
    notes: list[str] = []
    if panel_counts is None:
        default_counts = [10, 15, 20, 30, 40, 60, 80]
        # Keep only counts strictly below ref_n_panels
        p_counts = [n for n in default_counts if n < ref_n_panels]
        if not p_counts:
            raise ValueError(
                f"No default panel count is below ref_n_panels={ref_n_panels}. "
                "Supply smaller panel_counts or increase ref_n_panels."
            )
    else:
        given_counts = [int(n) for n in panel_counts]
        dropped_counts = [n for n in given_counts if n >= ref_n_panels]
        p_counts = [n for n in given_counts if n < ref_n_panels]
        if not p_counts:
            raise ValueError(
                f"All given panel_counts {given_counts} are at or above ref_n_panels={ref_n_panels}; "
                "at least one tested level must be below ref_n_panels."
            )
        if dropped_counts:
            kept_counts = list(dict.fromkeys(p_counts))
            note_msg = (
                f"Dropped panel_counts {dropped_counts} at or above ref_n_panels={ref_n_panels}; "
                f"evaluated {kept_counts}."
            )
            warnings.warn(note_msg, UserWarning, stacklevel=2)
            notes.append(note_msg)
    p_counts = list(dict.fromkeys(p_counts))  # each level once

    # Angle of attack sweep setup
    if evaluate_sweep is None:
        do_sweep = bool(sweep is not None and len(sweep) > 1)
    else:
        do_sweep = bool(evaluate_sweep)

    if do_sweep and (sweep is None or len(sweep) == 0):
        sweep = np.array([-2.0, 0.0, 2.0, 5.0, 8.0, 10.0])
    if do_sweep and sweep is not None and len(sweep) == 1:
        # Solve exactly the requested angle. The study also solves the
        # primary condition, so a single angle different from it gives two
        # solves; a matching angle needs no extra solve.
        base_alpha_deg = float(np.degrees(base_cond.alpha))
        if not any(abs(float(a) - base_alpha_deg) < 1e-9 for a in sweep):
            sweep = [float(sweep[0]), base_alpha_deg]
    sweep_angles = [float(a) for a in sweep] if (do_sweep and sweep is not None) else [float(np.degrees(base_cond.alpha))]

    t_study_start = time.perf_counter()

    if progress:
        print(f"[*] Initiating Mesh Convergence Study for '{case_name}'...")
        print(f"    Target Tolerance: {tolerance_pct:.2f}% | Evaluated Schemes: {schemes}")

    # 2. Establish high-resolution Reference Solution
    ref_settings = base_settings.clone()
    ref_settings.n_panels = ref_n_panels
    ref_settings.spacing = ref_spacing
    ref_settings.proportional_panels = proportional_panels

    ref_aircraft = _level_aircraft(aircraft, ref_n_panels, n_base)
    if reference_result is not None:
        ref_res = reference_result
        ref_t_ms = 0.0
        ref_cond = 1.0
        if canonical == "panel3d":
            ref_cond = _condition_number(ref_aircraft, base_cond, ref_settings, "reference")
        ref_min_ar = 0.1
        ref_tot_panels, _, ref_panels_solved = _mesh_stats(ref_res, ref_aircraft, ref_settings, use_symmetry)
    else:
        # Measure reference solve
        t_ref0 = time.perf_counter()
        ref_res = analyze(ref_aircraft, condition=base_cond, settings=ref_settings)
        ref_t_ms = (time.perf_counter() - t_ref0) * 1000.0

        ref_tot_panels, ref_min_ar, ref_panels_solved = _mesh_stats(ref_res, ref_aircraft, ref_settings, use_symmetry)
        ref_cond = _condition_number(ref_aircraft, base_cond, ref_settings, "reference")

    angles = sweep_angles if do_sweep and len(sweep_angles) > 1 else []
    ref_samples = _level_samples(ref_aircraft, base_cond, ref_settings, ref_res, angles, target_metric)
    ref_lateral = ref_samples[0].values[target_metric] if lateral else None
    if lateral and not target_metric.endswith("_beta") and abs(ref_lateral) < _LATERAL_FLOOR:
        msg = (
            f"The reference {target_metric} = {ref_lateral:.3g} is below {_LATERAL_FLOOR:g}, so the errors use "
            f"{_LATERAL_FLOOR:g} as divisor and every level can look converged. In symmetric flow (zero "
            "sideslip) select a sideslip derivative target, for example 'Cl_beta'."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        notes.append(msg)
    # Use the envelope maximum to avoid a singularity at a zero crossing.
    floors = {target_metric: _LATERAL_FLOOR} if lateral else {"CL": 0.2, "CDi": 0.005}
    sweep_scales = {
        k: max(floor, max(abs(s.values[k]) for s in ref_samples[1:]))
        for k, floor in floors.items() if angles
    }
    chord_counts = {s.n_chord for s in ref_samples if s.n_chord is not None}

    t_ref_done = time.perf_counter()

    ref_point = MeshConvergencePoint(
        n_panels=ref_n_panels,
        spacing=ref_spacing,
        total_panels=ref_tot_panels,
        panels_solved=ref_panels_solved,
        CL=ref_res.totals.CL,
        CDi=ref_res.totals.CDi,
        CD_total=ref_res.totals.CD_total,
        Cm=ref_res.totals.Cm,
        error_cl_pct=0.0,
        error_cdi_pct=0.0,
        error_gamma_l2_pct=0.0,
        max_sweep_error_pct=0.0,
        mean_sweep_error_pct=0.0,
        solve_time_ms=ref_t_ms,
        cond_num=ref_cond,
        min_panel_ar=ref_min_ar,
        is_accurate=True,
        is_safe=True,
        efficiency_score=1.0,
        result=ref_res,
        lateral_value=ref_lateral,
        error_lateral_pct=0.0 if lateral else None,
    )

    # 3. Evaluate candidate mesh combinations
    points: list[MeshConvergencePoint] = []
    points_by_spacing: dict[str, list[MeshConvergencePoint]] = {sp: [] for sp in schemes}
    # Levels that give the same mesh (for example 'auto' and the spacing it
    # selects) are solved once.
    solved_levels: dict[tuple, tuple] = {}
    ref_spacings = _level_key(ref_aircraft, ref_settings, ref_n_panels)[1]
    comparable: dict[int, list[_Sample]] = {}

    for sp in schemes:
        for n_p in p_counts:
            cand_settings = base_settings.clone()
            cand_settings.n_panels = n_p
            cand_settings.spacing = sp
            cand_settings.proportional_panels = proportional_panels
            cand_aircraft = _level_aircraft(aircraft, n_p, n_base)

            key = _level_key(cand_aircraft, cand_settings, n_p)
            if key not in solved_levels:
                solved_levels[key] = _evaluate_candidate(
                    aircraft=cand_aircraft,
                    condition=base_cond,
                    settings=cand_settings,
                    alpha_sweep_deg=angles,
                    ref_res=ref_res,
                    ref_samples=ref_samples,
                    sweep_scales=sweep_scales,
                    target_metric=target_metric,
                )
            (
                res,
                t_ms,
                cond_num,
                min_ar,
                max_swp_err,
                mean_swp_err,
                l2_gamma_err,
                tot_panels,
                panels_solved,
                samples,
            ) = solved_levels[key]
            chord_counts.update(s.n_chord for s in samples if s.n_chord is not None)
            if key[1] == ref_spacings:
                comparable[n_p] = samples

            # Calculate relative percentage errors on primary condition
            err_cl = abs(res.totals.CL - ref_res.totals.CL) / max(abs(ref_res.totals.CL), 1e-4) * 100.0
            err_cdi = abs(res.totals.CDi - ref_res.totals.CDi) / max(abs(ref_res.totals.CDi), 1e-5) * 100.0

            # Determine accuracy pass/fail based on target_metric
            lateral_value = err_lateral = None
            if lateral:
                lateral_value = samples[0].values[target_metric]
                err_lateral = abs(lateral_value - ref_lateral) / max(abs(ref_lateral), _LATERAL_FLOOR) * 100.0
                metric_pass = err_lateral <= tolerance_pct
            elif target_metric == "CL":
                metric_pass = (err_cl <= tol_cl)
            elif target_metric == "CDi":
                metric_pass = (err_cdi <= tol_cdi)
            elif target_metric == "circulation":
                metric_pass = (l2_gamma_err <= tolerance_pct)
            else:  # "both"
                metric_pass = (err_cl <= tol_cl) and (err_cdi <= tol_cdi)

            if do_sweep:
                metric_pass = metric_pass and (max_swp_err <= sweep_tol)

            # Numerical safety checks. An unknown (NaN) condition number is not safe.
            is_safe = bool(np.isfinite(cond_num)) and (cond_num < 1e8) and (min_ar > 0.001)

            # Efficiency score: rewards a low cost and a small error. The
            # cost is the work of one dense solve (panels solved squared),
            # not the measured time, so the score is reproducible.
            cost_ratio = (ref_panels_solved / max(panels_solved, 1)) ** 2
            avg_err = 0.5 * (err_cl + err_cdi)
            eff_score = float(cost_ratio / (1.0 + avg_err))

            pt = MeshConvergencePoint(
                n_panels=n_p,
                spacing=sp,
                total_panels=tot_panels,
                panels_solved=panels_solved,
                CL=res.totals.CL,
                CDi=res.totals.CDi,
                CD_total=res.totals.CD_total,
                Cm=res.totals.Cm,
                error_cl_pct=err_cl,
                error_cdi_pct=err_cdi,
                error_gamma_l2_pct=l2_gamma_err,
                max_sweep_error_pct=max_swp_err,
                mean_sweep_error_pct=mean_swp_err,
                solve_time_ms=t_ms,
                cond_num=cond_num,
                min_panel_ar=min_ar,
                is_accurate=bool(metric_pass),
                is_safe=bool(is_safe),
                efficiency_score=eff_score,
                result=res,
                lateral_value=lateral_value,
                error_lateral_pct=err_lateral,
            )
            points.append(pt)
            points_by_spacing[sp].append(pt)

            if progress:
                status_str = "PASS" if (metric_pass and is_safe) else "FAIL"
                extra = f" {target_metric} err {err_lateral:.3f}% |" if lateral else ""
                print(f"    -> N={n_p:2d} {sp:<11s} | CL err: {err_cl:6.3f}% | CDi err: {err_cdi:6.3f}% |{extra} {status_str}")

    t_cands_done = time.perf_counter()

    # 4. Compute GCI for triplets
    _compute_gci_triplets(points_by_spacing, aircraft, n_base, notes)
    scope = _study_scope(ref_aircraft, base_cond, ref_settings, chord_counts, notes)
    from ventorum.gpu.memory import combined_memory_notes

    notes.extend(combined_memory_notes(
        solve for samples in (ref_samples, *(level[-1] for level in solved_levels.values()))
        for sample in samples for solve in sample.memory_notes))

    # 5. Identify Minimal Mesh
    # Must be accurate and safe. Among those, minimum total_panels, then
    # minimum panels_solved (the deterministic cost). The measured solve
    # time is not used, so the selection is the same on every run. When the
    # two counts are equal, the level evaluated first (order of
    # spacing_schemes, then panel_counts) is kept.
    # ``converged`` is True only when at least one level meets the tolerance
    # on every checked quantity.
    converged = bool(any(p.is_accurate for p in points))
    accurate_safe = [p for p in points if p.is_accurate and p.is_safe]
    if accurate_safe:
        minimal_mesh = min(accurate_safe, key=_cost_key)
    else:
        minimal_mesh = min(points, key=lambda p: _checked_error_pct(p, target_metric, do_sweep))

    # 6. Identify Recommended Production Mesh
    # The recommended mesh must provide a robustness margin (error <= robustness_margin * tolerance)
    # and favor well-behaved spacing schemes ('auto' or tip-clustered) to ensure it reliably
    # generalizes to similar geometries, sweeps, and conditions.
    robust_tol_cl = robustness_margin * tol_cl
    robust_tol_cdi = robustness_margin * tol_cdi
    robust_tol_swp = robustness_margin * sweep_tol

    def is_robust(p: MeshConvergencePoint) -> bool:
        if not p.is_safe:
            return False
        if lateral:
            pass_acc = p.error_lateral_pct <= robustness_margin * tolerance_pct
        elif target_metric == "CL":
            pass_acc = p.error_cl_pct <= robust_tol_cl
        elif target_metric == "CDi":
            pass_acc = p.error_cdi_pct <= robust_tol_cdi
        elif target_metric == "circulation":
            pass_acc = p.error_gamma_l2_pct <= (robustness_margin * tolerance_pct)
        else:
            pass_acc = (p.error_cl_pct <= robust_tol_cl) and (p.error_cdi_pct <= robust_tol_cdi)
        if do_sweep:
            pass_acc = pass_acc and (p.max_sweep_error_pct <= robust_tol_swp)
        return pass_acc

    robust_candidates = [p for p in points if is_robust(p) and p.n_panels >= 12]

    if robust_candidates:
        # Prefer 'auto' spacing if present and robust, otherwise take the
        # robust level with the lowest deterministic cost (same rule as the
        # minimal mesh).
        auto_robust = [p for p in robust_candidates if p.spacing == "auto"]
        if auto_robust:
            recommended_mesh = min(auto_robust, key=_cost_key)
        else:
            recommended_mesh = min(robust_candidates, key=_cost_key)
    else:
        # Use the same fallback as the minimal mesh.
        recommended_mesh = minimal_mesh

    if not converged:
        # No level meets the tolerance. The finest evaluated level is kept
        # in minimal_mesh and recommended_mesh so that plots still work, but
        # the summary, to_dict and the agent tool report no recommended
        # level and no scaling guideline (see diagnosis below).
        finest = max(points, key=lambda p: (p.panels_solved, p.total_panels))
        minimal_mesh = finest
        recommended_mesh = finest

    # 7. Formulate Dimensionless Generalization Guidelines
    b_ref = aircraft.b_ref
    s_ref = aircraft.S_ref
    ar_ref = (b_ref ** 2) / max(s_ref, 1e-6)
    semi_span_ref = b_ref / 2.0

    n_rec = recommended_mesh.n_panels
    k_ar = n_rec / max(ar_ref, 1e-4)
    dens_b = n_rec / max(semi_span_ref, 1e-4)

    # Spacing rationale based on surface features
    has_angled_junction = any(
        abs(getattr(s, "dihedral", 0.0)) > np.radians(5.0) or abs(getattr(s, "sweep_le", 0.0)) > np.radians(15.0)
        for s in aircraft.surfaces
    )

    # Likely cause of a NOT CONVERGED study. A lifting line with
    # quarter-chord section points (section_point="quarter_chord") is not
    # grid convergent with sweep: the lift falls as panels are added, so no
    # level meets the tolerance. The Weissinger points (the default, and
    # the swept surfaces of section_point="auto") converge with sweep.
    diagnosis: str | None = None
    if not converged:
        limits = {}
        if target_metric in ("both", "CL"):
            limits["CL"] = tol_cl * max(abs(ref_point.CL), 1e-4) / 100.0
        if target_metric in ("both", "CDi"):
            limits["CDi"] = tol_cdi * max(abs(ref_point.CDi), 1e-5) / 100.0
        if lateral:
            limits[target_metric] = tolerance_pct * max(abs(ref_lateral), _LATERAL_FLOOR) / 100.0
        diagnosis = _reference_outlier(
            aircraft, n_base, ref_settings, ref_samples, comparable, limits,
            {k: sweep_tol * scale / 100.0 for k, scale in sweep_scales.items()}, angles,
        )
        max_sweep_deg = max(
            (abs(float(np.degrees(getattr(s, "sweep_le", 0.0)))) for s in aircraft.surfaces),
            default=0.0,
        )
        quarter_chord = canonical in ("linear", "nonlinear") and _section_point(ref_settings) == "quarter_chord"
        if diagnosis is None and quarter_chord and (has_angled_junction or max_sweep_deg > 15.0):
            diagnosis = (
                f"the '{canonical}' lifting-line solver with quarter-chord section points on a swept wing "
                f"(max leading-edge sweep {max_sweep_deg:.1f} deg): this method is not grid convergent "
                f"with sweep and the lift falls as panels are added. Repeat the study with "
                f"section_point='weissinger' (the default) or with solver='vlm'."
            )
        elif diagnosis is None:
            smallest_diag_err = smallest_reached_error_pct(points, target_metric, do_sweep)
            diagnosis = (
                f"no evaluated level meets tolerance {tolerance_pct:.2f}% on '{target_metric}'; "
                f"the smallest error reached is {smallest_diag_err:.3f}%. "
                f"Refine with larger panel_counts or a larger ref_n_panels."
            )

    spacing_rule = (
        "Use 'half-cosine' (tip-clustered) for planar wings (|dihedral| <= 5 deg, |sweep| <= 15 deg) "
        "because dGamma/dy = 0 at the root plane by mirror symmetry, saving ~40% panels over uniform meshing. "
        "Use 'cosine' (both root and tip clustered) for surfaces with dihedral kinks (e.g. V-tails) "
        "or sweep > 15 deg where crossflow and apex vortex induction create root-plane gradients."
    )

    multi_surf_rule = (
        "N_secondary = clamp(round(N_main * sqrt(b_secondary / b_main)), min=8, max=500)"
    )

    scaling_formula = f"N = max(12, int(round({k_ar:.2f} * AR)))"

    smallest_err = smallest_reached_error_pct(points, target_metric, do_sweep)
    if converged and not recommended_mesh.is_safe:
        explanation = (
            f"No mesh that meets the tolerance on '{target_metric}' passed the numerical safety checks. "
            f"The fallback mesh (N = {n_rec}, '{recommended_mesh.spacing}' spacing) has the smallest "
            f"checked error ({smallest_err:.3f}%). Check the condition number and panel aspect ratios "
            "before you use this mesh."
        )
    elif converged and lateral:
        explanation = (
            f"The {target_metric} error at the primary condition is {recommended_mesh.error_lateral_pct:.3f}% "
            f"with N = {n_rec} panels per semi-span and '{recommended_mesh.spacing}' spacing. "
            "Check the lateral loads again if the surface junctions or the flight condition change."
        )
    elif converged:
        explanation = (
            f"The studied case '{case_name}' (AR = {ar_ref:.2f}, b = {b_ref:.2f} m) converged with high fidelity "
            f"at N = {n_rec} panels/semi-span using '{recommended_mesh.spacing}' spacing (delivering "
            f"{recommended_mesh.error_cl_pct:.3f}% CL error and {recommended_mesh.error_cdi_pct:.3f}% CDi error "
            f"with a solve time of {recommended_mesh.solve_time_ms:.2f} ms). "
            f"This corresponds to {k_ar:.2f} panels per unit aspect ratio. "
            f"For similar geometries or extended flight envelopes, applying this scaling ensures equivalent "
            f"tip-vortex resolution and circulation gradient capture without numerical ill-conditioning."
        )
    else:
        explanation = (
            f"The studied case '{case_name}' (AR = {ar_ref:.2f}, b = {b_ref:.2f} m) is not converged "
            f"within tolerance {tolerance_pct:.2f}% on '{target_metric}'; the smallest error reached is "
            f"{smallest_err:.3f}%. The finest evaluated mesh (N = {n_rec} panels/semi-span, "
            f"{recommended_mesh.panels_solved} panels solved, '{recommended_mesh.spacing}' spacing) gives "
            f"{recommended_mesh.error_cl_pct:.3f}% CL error and {recommended_mesh.error_cdi_pct:.3f}% CDi error. "
            f"No scaling guideline is given because no level is verified to meet the tolerance."
            + (f" {diagnosis[0].upper() + diagnosis[1:]}" if diagnosis else "")
        )

    generalization = GeneralizationGuideline(
        recommended_n_panels=n_rec,
        recommended_spacing=recommended_mesh.spacing,
        proportional_panels=proportional_panels,
        min_panels=8,
        aspect_ratio=ar_ref,
        semi_span=semi_span_ref,
        panels_per_ar=k_ar,
        panels_per_semi_span=dens_b,
        min_dy_over_chord=recommended_mesh.min_panel_ar,
        dihedral_threshold_deg=5.0,
        sweep_threshold_deg=15.0,
        scaling_formula=scaling_formula,
        multi_surface_scaling_rule=multi_surf_rule,
        spacing_selection_rule=spacing_rule,
        explanation=explanation,
    )

    # 8. Build Recommended SolverSettings object: the settings of the case
    # with only the refined values changed.
    recommended_settings = base_settings.clone()
    recommended_settings.n_panels = n_rec
    recommended_settings.spacing = recommended_mesh.spacing
    recommended_settings.proportional_panels = proportional_panels
    recommended_settings.use_symmetry = use_symmetry
    rec_surface_n = [s.n_panels for s in _level_aircraft(aircraft, n_rec, n_base).surfaces]

    # Apply to case instance if requested. A NOT CONVERGED study has no
    # recommendation, so it changes nothing.
    if apply_to_case and is_instance and converged:
        case.settings = recommended_settings.clone()
        for surf, n_s in zip(case.aircraft.surfaces, rec_surface_n):
            if n_s is not None:
                surf.n_panels = n_s

    geom_summary = {
        "aircraft_name": aircraft.name,
        "n_surfaces": len(aircraft.surfaces),
        "b_ref": float(aircraft.b_ref),
        "S_ref": float(aircraft.S_ref),
        "c_ref": float(aircraft.c_ref),
        "aspect_ratio": float(ar_ref),
        "has_angled_junction": bool(has_angled_junction),
    }

    t_study_end = time.perf_counter()
    t_total_ms = (t_study_end - t_study_start) * 1000.0
    t_ref_ms = (t_ref_done - t_study_start) * 1000.0
    t_cands_ms = (t_cands_done - t_ref_done) * 1000.0
    t_analysis_ms = (t_study_end - t_cands_done) * 1000.0

    # A sweep can include the primary angle or add only other angles.
    n_sweep_pts = 1 + sum(s is not ref_samples[0] for s in ref_samples[1:])
    if target_metric.endswith("_beta"):
        n_sweep_pts *= 3
    total_solves = (len(solved_levels) + 1) * n_sweep_pts
    total_panels_evaluated = (sum(v[7] for v in solved_levels.values()) + ref_point.total_panels) * n_sweep_pts
    if reference_result is not None:
        total_solves -= 1
        total_panels_evaluated -= ref_point.total_panels

    throughput_panels_sec = total_panels_evaluated / max(t_total_ms / 1000.0, 1e-6)
    throughput_solves_sec = total_solves / max(t_total_ms / 1000.0, 1e-6)

    profiling_data = {
        "t_total_ms": t_total_ms,
        "t_ref_ms": t_ref_ms,
        "t_cands_ms": t_cands_ms,
        "t_analysis_ms": t_analysis_ms,
        "total_solves": total_solves,
        "total_panels_evaluated": total_panels_evaluated,
        "throughput_panels_sec": throughput_panels_sec,
        "throughput_solves_sec": throughput_solves_sec,
    }

    result = MeshConvergenceResult(
        case_name=case_name,
        points=points,
        minimal_mesh=minimal_mesh,
        recommended_mesh=recommended_mesh,
        recommended_settings=recommended_settings,
        reference_point=ref_point,
        reference_result=ref_res,
        tolerance_pct=tolerance_pct,
        target_metric=target_metric,
        generalization=generalization,
        alpha_tested_deg=sweep_angles,
        geometry_summary=geom_summary,
        profiling=profiling_data,
        recommended_surface_n_panels=rec_surface_n,
        converged=converged,
        diagnosis=diagnosis,
        notes=notes,
        scope=scope,
    )

    if progress:
        print("\n" + result.summary())

    return result
