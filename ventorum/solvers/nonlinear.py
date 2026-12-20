# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Nonlinear numerical lifting line with section polars.

The equations are those of the linear lifting line (Phillips & Snyder 2000),
but the section lift comes from the section polar at the local angle of
attack, and the local velocity includes the induced velocity::

    R_i = 2 |W_i x dl_i| G_i - V_inf^2 dA_i Cl_i(alpha_i) = 0
    W_i = V_inf + sum_j v_ij G_j,   alpha_i = atan2(W_i . n_i, W_i . a_i)

The system is solved by Newton's method with a backtracking line search,
starting from the linear solution. Convergence is tested on the error of
the section lift coefficient (``SolverSettings.tolerance``).

By default (``section_point="weissinger"``) the section equations use
the three-quarter-chord point of J. Weissinger (1947) on every surface.
``LLTSettings.section_point="quarter_chord"`` keeps the classical
quarter-chord line. ``"auto"`` uses Weissinger points only on surfaces
with more than 1 deg of quarter-chord sweep. See
``ventorum.solvers.linear.LLTSettings``.

The polar already includes the two-dimensional bound vortex. Remove
its velocity before the polar lookup (O. Cayon, M. Gaunaa and R. Schmehl
2023, eq. 3). The forces still act on the quarter chord.

Limitations
-----------
* Newton convergence measures the section lift error on one mesh.
  Check the change in lift and drag with the strip count.
* Past the maximum lift the solution may not be unique; the solver reports
  ``converged=False`` when Newton's method does not reach the tolerance.
"""

from __future__ import annotations

import warnings

import numpy as np

from ventorum.aero.system import GroundPlane, freestream_direction
from ventorum.core.datatypes import FlightCondition, SolverSettings
from ventorum.core.errors import ValidityError
from ventorum.geometry.lattice import VortexLattice
from ventorum.solvers.core import (
    SolveInfo,
    _unknown_map,
    linear_llt_from_tensor,
    llt_batch_chunk_size,
    llt_velocity_tensors,
    solve_llt_nonlinear,
)
from ventorum.solvers.linear import _NumericalLLTSolver, _section_lattice


class NonlinearLLTSolver(_NumericalLLTSolver):
    """Nonlinear lifting line with tabulated (or linear) section polars."""

    name = "nonlinear"

    def solve_circulation(
        self,
        lattice: VortexLattice,
        condition: FlightCondition,
        settings: SolverSettings,
        ground: GroundPlane | None,
        wake_dir: np.ndarray | None = None,
        gamma0: np.ndarray | None = None,
        Vt: np.ndarray | None = None,
        ref_point: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, SolveInfo]:
        """Solve for the panel circulation with Newton's method.

        If the solve does not converge, the method starts again from the
        linear solution and from scaled linear solutions. It keeps the
        result with the smallest finite residual. The velocity tensor per unknown
        (*Vt*, computed here if None) is shared by all starts. *ref_point*
        [m] is the moment reference point, the centre of the body rates of
        *condition* (the origin if None).

        Returns
        -------
        gamma : numpy.ndarray
            Circulation of each panel [m^2/s].
        alpha_eff : numpy.ndarray
            Effective angle of attack of each strip [rad].
        info : SolveInfo
            Convergence information.
        """
        if getattr(condition, "mach", None) is not None and condition.mach > 0.0:
            raise ValidityError("Lifting-line solver 'nonlinear' does not support compressibility (mach > 0). Use solver='vlm'.")
        lattice = _section_lattice(lattice, settings)
        use_sym = getattr(settings, "use_symmetry", True)
        umap = _unknown_map(lattice, condition, ground, use_sym)
        if wake_dir is None:
            wake_dir = freestream_direction(condition.alpha, condition.beta)
        if Vt is None:
            Vt = llt_velocity_tensors(lattice, umap, np.asarray(wake_dir, dtype=float)[None, :], [ground])[0]
        kw = dict(
            use_symmetry=use_sym,
            max_iterations=int(settings.max_iterations),
            tolerance=float(settings.tolerance),
            wake_dir=wake_dir,
            Vt=Vt,
            ref_point=ref_point,
        )
        gamma, alpha_eff, info = solve_llt_nonlinear(lattice, condition, ground, gamma0=gamma0, **kw)
        if not info.converged:
            # Past the maximum lift Newton's method can stop in a local
            # minimum of the residual. Start again from the linear solution
            # (if a start value was given) and from scaled linear solutions,
            # and keep the best result.
            g_lin = linear_llt_from_tensor(lattice, condition, umap, Vt, ref_point)[umap.panel_column]
            starts = ([None] if gamma0 is not None else []) + [f * g_lin for f in (0.85, 0.7, 0.55, 1.15)]
            for g_start in starts:
                g2, a2, i2 = solve_llt_nonlinear(lattice, condition, ground, gamma0=g_start, **kw)
                candidate = i2.residual_history[-1]
                best = info.residual_history[-1]
                if np.isfinite(candidate) and (not np.isfinite(best) or candidate < best):
                    gamma, alpha_eff, info = g2, a2, i2
                if info.converged:
                    break
        if not info.converged:
            last = info.residual_history[-1] if info.residual_history else float("nan")
            warnings.warn(
                f"NonlinearLLTSolver did not converge in {info.iterations} Newton iterations "
                f"(section Cl error {last:.2e}). The result is not reliable; this is common "
                "past the maximum lift.",
                RuntimeWarning,
                stacklevel=4,
            )
        return gamma, alpha_eff, info

    def solve_circulation_batch(
        self,
        lattice: VortexLattice,
        conditions: list[FlightCondition],
        settings: SolverSettings,
        grounds: list[GroundPlane | None],
        wake_dirs: np.ndarray,
        continuation: bool = True,
        ref_point: np.ndarray | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray, SolveInfo]]:
        """Solve the cases in order; one kernel call gives the velocity tensors of one chunk.

        The velocity tensors of the cases are kept for one chunk only, the
        same chunk of the lifting-line batch (see
        :func:`ventorum.solvers.core.llt_batch_chunk_size`): the peak of the
        sweep does not grow with the number of cases. Each case gets the same
        result, to the last bit, as :meth:`solve_circulation` with the same
        start value, whatever the chunk size, because each tensor is computed
        with the same operations as a single evaluation.
        """
        lattice = _section_lattice(lattice, settings)
        if not conditions:
            return []
        use_sym = getattr(settings, "use_symmetry", True)
        umaps = [_unknown_map(lattice, c, g, use_sym) for c, g in zip(conditions, grounds)]
        if any(u is not umaps[0] for u in umaps):
            return super().solve_circulation_batch(lattice, conditions, settings, grounds, wake_dirs, continuation,
                                                   ref_point=ref_point)
        step = llt_batch_chunk_size(umaps[0].n, len(conditions))
        out = []
        g_prev = None
        for k0 in range(0, len(conditions), step):
            k1 = min(len(conditions), k0 + step)
            Vts = llt_velocity_tensors(lattice, umaps[0], wake_dirs[k0:k1], grounds[k0:k1])
            for j, k in enumerate(range(k0, k1)):
                sol = self.solve_circulation(lattice, conditions[k], settings, grounds[k], wake_dirs[k],
                                             gamma0=g_prev if continuation else None, Vt=Vts[j],
                                             ref_point=ref_point)
                g_prev = sol[0] if sol[2].converged else None
                out.append(sol)
        return out


def __getattr__(name: str):
    """Return the old class name with a deprecation warning."""
    if name == "NonlinearSolver":
        from ventorum.utils.deprecation import warn_deprecated_class

        warn_deprecated_class("NonlinearSolver", "NonlinearLLTSolver")
        return NonlinearLLTSolver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
