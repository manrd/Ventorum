# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Ventorum-2D: two-dimensional panel method for airfoils, with ground effect."""

#: Revision of the 2D inviscid and viscous solvers. It changes whenever a
#: change of the solvers can change results (polar caches use it in their key).
SOLVER_REVISION = "2026-12-14.2"

__all__ = ["SOLVER_REVISION", "TransitionResolutionWarning", "solve_viscous_flapped"]


def __getattr__(name: str):
    """Return lazy exports of ventorum.panel2d."""
    if name in ("solve_viscous_flapped", "TransitionResolutionWarning"):
        from ventorum.panel2d import viscous

        globals()[name] = getattr(viscous, name)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return module attribute names, including lazy exports."""
    return sorted(set(globals().keys()) | set(__all__))
