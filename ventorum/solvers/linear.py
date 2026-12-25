# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Linear numerical lifting line, after Phillips and Snyder (2000).

One horseshoe per spanwise strip, on the quarter-chord line.
The Kutta-Joukowski force is set equal to the section lift
``a0 (alpha - alpha_L0)``. Both use the local velocity ``W_i = V_inf + sum_j
v_ij G_j`` in the section plane. At small angles this gives the linear system::

    [2 / (a0_i c_i)] G_i - sum_j (v_ij . z_i) G_j = V_inf . z_i
    z_i = n_i - alpha_L0_i a_s,i

The axis ``a_s,i`` lies in the plane of the strip, normal to its bound vortex.
:mod:`ventorum.aero.section_speed` defines it and gives the sources of the
relation. The nonlinear lifting line (:mod:`ventorum.solvers.nonlinear`) has
the same relation for a section polar, so the two solvers agree for a linear
section at small angles, also in sideslip and near the ground. Phillips and
Snyder use the free-stream speed in the section lift.

In ground effect, a section polar of a ground height gives ``a0_i`` and
``alpha_L0_i`` without the image that it holds
(:func:`ventorum.aero.section_speed.line_without_image`). The ground images of
the wing hold the same 2D ground effect, so the solver counts it once.

The option ``LLTSettings.section_point`` selects where the solver
evaluates the induced velocity for the section equation:

* ``"weissinger"`` (the default, also for a plain ``SolverSettings``):
  the three-quarter-chord points of J. Weissinger (NACA TM 1120, 1947)
  on every surface. Subtract the two-dimensional self velocity there
  (O. Cayon, M. Gaunaa and R. Schmehl 2023, eq. 3). Evaluate forces on
  the original bound vortices. The result converges with the strip count
  on straight and swept wings.
* ``"quarter_chord"``: the classical points on the bound vortex. For
  straight (unswept) lifting lines this is the Lanchester–Prandtl
  lifting-line theory for arbitrary planform, twist, camber, dihedral and
  several surfaces. With cosine spacing and control points at the mid
  parameter it gives ``e = 1`` for the elliptic wing with 10 to 20 panels
  per semi-span. On a swept line the result drifts with the strip count.
* ``"auto"``: Weissinger points on each surface with more than
  ``ventorum.core.trust.LLT_MESH_SWEEP_DEG`` of quarter-chord sweep on
  any segment, quarter-chord points on the other surfaces.

Reference: W. F. Phillips and D. O. Snyder, "Modern adaptation of Prandtl's
classic lifting-line theory", Journal of Aircraft 37(4), 2000, pp. 662-670.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import wraps
from typing import Literal

import numpy as np

from ventorum.aero.system import GroundPlane
from ventorum.core.datatypes import FlightCondition, SolverSettings
from ventorum.core.errors import ValidityError
from ventorum.core.trust import DEFAULT_LLT_SECTION_POINT, _llt_sweep_notes
from ventorum.geometry import lattice_cache
from ventorum.geometry.lattice import VortexLattice
from ventorum.solvers.core import SolveInfo, solve_llt_linear, solve_llt_linear_batch
from ventorum.solvers.lattice_base import LatticeSolver


def _section_point(settings: SolverSettings) -> str:
    """Check the rule again at each solve because settings are mutable."""
    point = getattr(settings, "section_point", DEFAULT_LLT_SECTION_POINT)
    if point not in ("auto", "quarter_chord", "weissinger"):
        raise ValueError("section_point must be 'auto', 'quarter_chord' or 'weissinger'.")
    return point


@dataclass(slots=True)
class LLTSettings(SolverSettings):
    """Select the section point for the linear, nonlinear and viscous lifting lines.

    Parameters
    ----------
    section_point : str
        ``"quarter_chord"`` uses the Phillips and Snyder line on all surfaces.
        ``"weissinger"`` uses the three-quarter chord on all surfaces.
        ``"auto"`` uses Weissinger points on each surface with a quarter-chord
        segment sweep above 1 deg in magnitude. Set ``solver_type`` separately.
    """

    section_point: Literal["auto", "quarter_chord", "weissinger"] = DEFAULT_LLT_SECTION_POINT

    def __post_init__(self):
        _section_point(self)


def _section_lattice(lattice: VortexLattice, settings: SolverSettings) -> VortexLattice:
    """Keep the geometry when a caller selects new points on a prebuilt lattice."""
    point = _section_point(settings)
    if lattice.geom_cache.get("llt_section_point", DEFAULT_LLT_SECTION_POINT) == point:
        return lattice
    # The mesh builder stores its geometry under string keys. Do not reuse
    # the derived strip, device, influence or trust data of the other rule.
    geometry = {k: v for k, v in lattice.geom_cache.items() if isinstance(k, str)}
    geometry["llt_section_point"] = point
    return replace(lattice, geom_cache=geometry, kernel_cache=None)


class _NumericalLLTSolver(LatticeSolver):
    """Keep the same section points in the equations, loads, gradients and trust score."""

    collocation = "llt"

    @wraps(LatticeSolver.build)
    def build(self, aircraft, settings, condition, ground=None, ref_point=None, fingerprint=None):
        point = _section_point(settings)
        # The lattice cache shares geometry and device data between solves.
        # Include the rule in its key before any backend prepares section data.
        if fingerprint is None:
            fingerprint = lattice_cache.surfaces_fingerprint(aircraft)
        lattice = super().build(aircraft, settings, condition, ground, ref_point, (fingerprint, point))
        lattice.geom_cache["llt_section_point"] = point
        return lattice

    @wraps(LatticeSolver.solve_lattice)
    def solve_lattice(self, lattice, condition, settings, *args, **kwargs):
        return super().solve_lattice(_section_lattice(lattice, settings), condition, settings, *args, **kwargs)

    @wraps(LatticeSolver.solve_batch)
    def solve_batch(self, lattice, conditions, settings, *args, **kwargs):
        return super().solve_batch(_section_lattice(lattice, settings), conditions, settings, *args, **kwargs)

    def _case_constants(self, lattice: VortexLattice, main_surface: int) -> dict:
        constants = super()._case_constants(lattice, main_surface)
        if constants["sweep_note"] is not None:
            # Issue the existing method note once, at the usual warning threshold.
            constants["sweep_note"] = None
            constants["quiet"] = constants["quiet"].difference(_llt_sweep_notes(lattice, main_surface))
        return constants


class LinearLLTSolver(_NumericalLLTSolver):
    """Linear numerical lifting line, after Phillips and Snyder (2000)."""

    name = "linear"

    def solve_circulation(
        self,
        lattice: VortexLattice,
        condition: FlightCondition,
        settings: SolverSettings,
        ground: GroundPlane | None,
        wake_dir: np.ndarray | None = None,
        gamma0: np.ndarray | None = None,
        ref_point: np.ndarray | None = None,
    ) -> tuple[np.ndarray, None, SolveInfo]:
        """Solve for the panel circulation.

        *ref_point* [m] is the moment reference point, the centre of the
        body rates of *condition* (the origin if None).

        Returns
        -------
        gamma : numpy.ndarray
            Circulation of each panel [m^2/s].
        alpha_eff : None
            This solver gives no effective angle of attack.
        info : SolveInfo
            Convergence information.
        """
        if getattr(condition, "mach", None) is not None and condition.mach > 0.0:
            raise ValidityError("Lifting-line solver 'linear' does not support compressibility (mach > 0). Use solver='vlm'.")
        lattice = _section_lattice(lattice, settings)
        gamma, info = solve_llt_linear(lattice, condition, ground,
                                       use_symmetry=getattr(settings, "use_symmetry", True), wake_dir=wake_dir,
                                       ref_point=ref_point,
                                       report_condition=bool(getattr(settings, "report_condition", False)))
        return gamma, None, info

    def solve_circulation_batch(
        self,
        lattice: VortexLattice,
        conditions: list[FlightCondition],
        settings: SolverSettings,
        grounds: list[GroundPlane | None],
        wake_dirs: np.ndarray,
        continuation: bool = True,
        ref_point: np.ndarray | None = None,
    ) -> list[tuple[np.ndarray, None, SolveInfo]]:
        """Solve all cases together: one kernel call and one call of the dense solver.

        Each case gets the same circulation, to the last bit, as
        :meth:`solve_circulation`. *continuation* has no effect (the system
        is linear).
        """
        if any(getattr(c, "mach", None) is not None and c.mach > 0.0 for c in conditions):
            raise ValidityError("Lifting-line solver 'linear' does not support compressibility (mach > 0). Use solver='vlm'.")
        lattice = _section_lattice(lattice, settings)
        sols = solve_llt_linear_batch(lattice, conditions, grounds,
                                      getattr(settings, "use_symmetry", True), wake_dirs, ref_point,
                                      report_condition=bool(getattr(settings, "report_condition", False)))
        if sols is None:
            return super().solve_circulation_batch(lattice, conditions, settings, grounds, wake_dirs, False,
                                                   ref_point=ref_point)
        return [(g, None, info) for g, info in sols]


def __getattr__(name: str):
    """Return the old class name with a deprecation warning."""
    if name == "LinearSolver":
        from ventorum.utils.deprecation import warn_deprecated_class

        warn_deprecated_class("LinearSolver", "LinearLLTSolver")
        return LinearLLTSolver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
