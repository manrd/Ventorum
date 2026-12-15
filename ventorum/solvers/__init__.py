# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Vortex-lattice, lifting-line and 3D panel solvers.

The derivative functions (for example ``derivative_matrix``) live in their own
modules of this package, which have the same names; they are exported from
``ventorum`` only, so that the package attribute names the module.
"""

from ventorum.solvers.base import BaseSolver
from ventorum.solvers.fourier import FourierSolver
from ventorum.solvers.horseshoe import VortexLatticeSolver
from ventorum.solvers.linear import LinearLLTSolver
from ventorum.solvers.nonlinear import NonlinearLLTSolver

__all__ = [
    "BaseSolver",
    "FourierSolver",
    "LinearLLTSolver",
    "NonlinearLLTSolver",
    "PanelMethodSolver",
    "VortexLatticeSolver",
]


def __getattr__(name: str):
    """Load the panel solver on first access or warn about an old solver name."""
    if name == "PanelMethodSolver":
        from ventorum.solvers.panel3d import PanelMethodSolver

        globals()[name] = PanelMethodSolver
        return PanelMethodSolver

    from ventorum.utils.deprecation import DEPRECATED_CLASS_NAMES, warn_deprecated_class

    if name in DEPRECATED_CLASS_NAMES:
        import ventorum.solvers as solvers

        warn_deprecated_class(name, DEPRECATED_CLASS_NAMES[name])
        return getattr(solvers, DEPRECATED_CLASS_NAMES[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include the panel solver without loading its module."""
    return sorted(set(globals()) | set(__all__))
