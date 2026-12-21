# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Provide the plot functions of Ventorum."""

from __future__ import annotations

from importlib import import_module
from typing import Any

#: Lazy exports of the package as ``(module, public names)``. Importing the
#: package or a module of a sweep does not import matplotlib: a plot name
#: loads its module on the first access of the name (PEP 562, the same rule
#: as ``ventorum/__init__.py``).
_LAZY_IMPORTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ventorum.visualization.distributions", (
        "plot_lift_distribution", "plot_cl_distribution", "plot_alpha_distribution",
        "plot_induced_drag_distribution", "plot_all_distributions", "plot_fourier_spectrum",
        "plot_component_breakdown",
    )),
    ("ventorum.visualization.drag_polar", (
        "alpha_sweep", "plot_drag_polar", "plot_cl_vs_alpha", "plot_sweep_summary",
    )),
    ("ventorum.visualization.geometry_plot", (
        "plot_geometry", "plot_surface_results", "plot_panel_results",
    )),
    ("ventorum.visualization.convergence", ("plot_convergence",)),
    ("ventorum.visualization.relaxed_wake", ("plot_relaxed_wake",)),
    ("ventorum.visualization.wake_plot", ("plot_vortex_wake", "plot_trefftz_plane")),
    ("ventorum.visualization.planform_plot", ("plot_planform_2d", "plot_span_loading")),
    ("ventorum.visualization.performance_plot", (
        "plot_efficiency_curves", "plot_pitching_moment", "plot_airfoil_polar",
    )),
    ("ventorum.visualization.dashboard", ("plot_aircraft_dashboard",)),
)
_LAZY_EXPORTS: dict[str, str] = {name: module for module, names in _LAZY_IMPORTS for name in names}

__all__ = [
    # Distributions
    "plot_lift_distribution",
    "plot_cl_distribution",
    "plot_alpha_distribution",
    "plot_induced_drag_distribution",
    "plot_all_distributions",
    "plot_fourier_spectrum",
    "plot_component_breakdown",
    # Polars & Sweeps
    "alpha_sweep",
    "plot_drag_polar",
    "plot_cl_vs_alpha",
    "plot_sweep_summary",
    # Geometry & 3D Surface Panels
    "plot_geometry",
    "plot_surface_results",
    "plot_panel_results",
    # Convergence
    "plot_convergence",
    # Wake & Trefftz Plane
    "plot_vortex_wake",
    "plot_relaxed_wake",
    "plot_trefftz_plane",
    # Planform & Span Loading
    "plot_planform_2d",
    "plot_span_loading",
    # Performance & Stability
    "plot_efficiency_curves",
    "plot_pitching_moment",
    "plot_airfoil_polar",
    # Dashboard
    "plot_aircraft_dashboard",
]


def __getattr__(name: str) -> Any:
    """Load a plot function on the first access of its name."""
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the public names without importing the plot modules."""
    return sorted(set(globals()) | set(__all__))
