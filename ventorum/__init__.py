# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Analyse the aerodynamics of wings and aircraft with Ventorum.

Vortex-lattice method (default), numerical lifting line (Phillips and
Snyder) and the classical Fourier lifting line, for incompressible, attached
flow, with flat-ground effect. See README.md for the valid envelope.

Quick start
-----------
>>> import ventorum as vt
>>> wing = vt.LiftingSurface(semi_span=5.0, sections=[
...     vt.WingSection(y_frac=0.0, chord=2.0),
...     vt.WingSection(y_frac=1.0, chord=1.0),
... ])
>>> result = vt.analyze(wing, alpha_deg=5.0)
>>> print(f"CL = {result.totals.CL:.4f}, CDi = {result.totals.CDi:.6f}")
"""

from __future__ import annotations

import sys
import types

import numpy as np

# --- re-export public API ----------------------------------------------------
from ventorum.core.config import load_aircraft_from_json, save_aircraft_to_json
from ventorum.core.datatypes import (  # noqa: F401
    Aircraft,
    ControlSurface,
    DiscretizedSurface,
    FlightCondition,
    IntegratedResult,
    LinearAirfoil,
    LiftingSurface,
    NodeDisplacements,
    SolverResult,
    SolverSettings,
    SpanwiseResult,
    TabulatedAirfoil,
    TrustScore,
    WingSection,
    aircraft_from_json,
    aircraft_to_json,
)
from ventorum.core.trust import evaluate_aerodynamic_trust  # noqa: F401
from ventorum.core.error_bars import (  # noqa: F401
    ErrorBar,
    ErrorBarResult,
    combine_error_bars,
    numerical_error_bars,
)
from ventorum.core.input_uncertainty import input_error_bars  # noqa: F401
from ventorum.sensitivity.errors import GradientScopeError  # noqa: F401
from ventorum.core.errors import GroundStrikeError, InputError, ValidityError, VentorumError


# ═══════════════════════════════════════════════════════════════════════════════
# Top-level convenience function
# ═══════════════════════════════════════════════════════════════════════════════

def analyze(
    geometry: Aircraft | LiftingSurface,
    condition: FlightCondition | None = None,
    settings: SolverSettings | None = None,
    *,
    alpha_deg: float | None = None,
    V_inf: float | None = None,
    solver: str | None = None,
    n_panels: int | None = None,
    use_symmetry: bool | None = None,
) -> SolverResult:
    """One-call entry point for an analysis.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        If a single :class:`LiftingSurface` is given, it is wrapped into an
        :class:`Aircraft` automatically.
    condition : FlightCondition or None
        If *None*, one is built from *alpha_deg* and *V_inf*. If
        ``condition.h`` is set, the ground plane is ``h`` below
        ``Aircraft.ref_point`` (default: the origin), parallel to the free
        stream when phi = 0 (see :mod:`ventorum.aero.system`).
        For other height conventions use :func:`analyze_ground_effect`.
    settings : SolverSettings or None
        If *None*, defaults are used with *solver* and *n_panels*.
    alpha_deg : float or None
        Angle of attack in **degrees** (convenience shorthand, default 5
        deg when *condition* is None).
    V_inf : float or None
        Free-stream velocity [m/s] (convenience shorthand, default 50 m/s
        when *condition* is None).
    solver : str or None
        ``"auto"`` (default) is always ``"vlm"``. Also ``"vlm"``,
        ``"linear"`` (lifting line), ``"nonlinear"`` (select
        it to use tabulated polars past the linear range) and ``"fourier"``.
        With *settings*, it replaces ``settings.solver_type``.
    n_panels : int or None
        Spanwise panels per semi-span (convenience shorthand, default 80
        when *settings* is None).
    use_symmetry : bool or None
        Use the y = 0 symmetry plane when the geometry and flow allow it.
        With *settings*, it replaces ``settings.use_symmetry``.

    Returns
    -------
    SolverResult

    Raises
    ------
    InputError
        A shorthand argument is given together with the object that holds
        the same value, and the two values are different: *alpha_deg* or
        *V_inf* with *condition* (``condition.alpha`` [rad],
        ``condition.V_inf`` [m/s]), or *n_panels* with *settings*
        (``settings.n_panels``). The object does not take the shorthand
        value, so the call is refused instead of ignoring the shorthand. An
        equal value is accepted.
    """
    from ventorum.solvers.factory import make_solver, resolve_solver_type
    from ventorum.utils.deprecation import canonical_settings
    from ventorum.utils.validation import validate_flight_condition, validate_solver_settings

    from ventorum.solvers.lattice_base import LatticeSolver

    aircraft = Aircraft(name="SingleWing", surfaces=[geometry]) if isinstance(geometry, LiftingSurface) else geometry
    _check_shorthand(condition, settings, alpha_deg, V_inf, n_panels)

    if condition is None:
        alpha_rad = np.radians(alpha_deg) if alpha_deg is not None else np.radians(5.0)
        condition = FlightCondition(V_inf=50.0 if V_inf is None else V_inf, alpha=alpha_rad)

    if settings is None:
        settings = SolverSettings(solver_type=solver or "auto", n_panels=80 if n_panels is None else n_panels)
    elif solver is not None:
        settings = settings.clone()
        settings.solver_type = solver
    if use_symmetry is not None:
        from ventorum.utils.validation import _check_boolean

        _check_boolean("use_symmetry", use_symmetry)
        settings = settings.clone()
        settings.use_symmetry = bool(use_symmetry)

    validate_flight_condition(condition)
    settings = canonical_settings(settings)
    validate_solver_settings(settings)

    canonical = resolve_solver_type(settings.solver_type)
    solver_obj = make_solver(canonical)
    if isinstance(solver_obj, LatticeSolver):
        # The condition is checked above: the solver does not check it again,
        # so the warnings of the check are given once.
        result = solver_obj.solve(aircraft, condition, settings, _condition_checked=True)
    else:
        result = solver_obj.solve(aircraft, condition, settings)
    return result


def _check_shorthand(condition: FlightCondition | None, settings: SolverSettings | None,
                     alpha_deg: float | None, V_inf: float | None, n_panels: int | None) -> None:
    """Refuse a shorthand argument of :func:`analyze` that the given object would override.

    Parameters
    ----------
    condition : FlightCondition or None
        Flight condition of the call.
    settings : SolverSettings or None
        Solver settings of the call.
    alpha_deg : float or None
        Shorthand angle of attack [deg].
    V_inf : float or None
        Shorthand free-stream speed [m/s].
    n_panels : int or None
        Shorthand spanwise panel count.

    Raises
    ------
    InputError
        When a shorthand value is given and differs from the value of the
        object that is used instead.
    """
    import math

    def _differ(a: float, b: float) -> bool:
        try:
            return not math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-15)
        except (TypeError, ValueError):
            return True

    if condition is not None:
        if alpha_deg is not None and _differ(np.radians(alpha_deg), condition.alpha):
            raise InputError(
                f"analyze: alpha_deg={alpha_deg!r} deg differs from condition.alpha="
                f"{float(np.degrees(condition.alpha))!r} deg. Give the angle in one place only: "
                "the condition is used, and alpha_deg would be ignored.")
        if V_inf is not None and _differ(V_inf, condition.V_inf):
            raise InputError(
                f"analyze: V_inf={V_inf!r} m/s differs from condition.V_inf={condition.V_inf!r} m/s. "
                "Give the speed in one place only: the condition is used, and V_inf would be ignored.")
    if settings is not None and n_panels is not None and _differ(n_panels, settings.n_panels):
        raise InputError(
            f"analyze: n_panels={n_panels!r} differs from settings.n_panels={settings.n_panels!r}. "
            "Give the panel count in one place only: the settings are used, and n_panels would be ignored.")


def _check_sweep_conditions(condition: FlightCondition, alpha_rad: np.ndarray) -> None:
    """Apply the flight-condition check of :func:`analyze` to the cases of a sweep.

    Parameters
    ----------
    condition : FlightCondition
        Base condition of the sweep.
    alpha_rad : numpy.ndarray
        Angles of attack of the sweep [rad].

    Raises
    ------
    ValueError
        With the same text as :func:`analyze` for the same value.
    """
    from ventorum.utils.validation import _check_angle, validate_flight_condition

    validate_flight_condition(condition)
    for a in np.atleast_1d(np.asarray(alpha_rad, dtype=float)):
        _check_angle("alpha", float(a))


def analyze_sweep(
    geometry: Aircraft | LiftingSurface,
    alpha_deg_range: np.ndarray,
    V_inf: float = 50.0,
    solver: str | None = None,
    n_panels: int = 80,
    spacing: str = "auto",
    n_jobs: int | str = "auto",
    backend: str = "auto",
    progress: bool = False,
    settings: SolverSettings | None = None,
    use_symmetry: bool | None = None,
    hysteresis: bool = False,
) -> list[SolverResult]:
    """Run the solver over a range of angles of attack.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
    alpha_deg_range : np.ndarray
        Array of angles of attack in degrees.
    V_inf : float
        Free-stream velocity [m/s].
    solver : str or None
    n_panels : int
    spacing : str
        Panel distribution (default ``"auto"``, the same as
        :class:`SolverSettings` and :func:`analyze`).
    n_jobs : int or str
        Number of parallel workers for the vortex-lattice solver (1 = serial,
        >1 = parallel, -1 = all cores, ``"auto"``). The lifting-line solvers
        solve all angles as one batch on all kernel threads; the nonlinear
        solver starts each angle from the solution of the previous one.
    backend : str
        Pool for the parallel cases: ``"auto"`` (threads), ``"thread"`` or
        ``"serial"``.
    progress : bool
        If True, displays live progress in the terminal.
    settings : SolverSettings or None
        Custom solver settings if desired.
    use_symmetry : bool or None
        Use the y = 0 symmetry plane when the geometry and flow allow it.
    hysteresis : bool
        If True, run the nonlinear lifting-line hysteresis sweep. Each result
        of the returned up branch (input order) carries the down branch in
        ``details["hysteresis"]``. Only the nonlinear lifting line supports
        the option; another solver raises ValueError. Default False.

    Returns
    -------
    list[SolverResult]

    Raises
    ------
    ValueError
        The flight condition or an angle of the sweep is not valid (the
        same check and text as :func:`analyze`), or a solver that does not
        support *hysteresis* is selected with it.
    TypeError
        *hysteresis* is not a boolean.
    """
    from ventorum.utils.validation import _check_boolean

    _check_boolean("hysteresis", hysteresis)
    if isinstance(geometry, LiftingSurface):
        aircraft = Aircraft(name="SingleWing", surfaces=[geometry])
    else:
        aircraft = geometry

    condition = FlightCondition(V_inf=V_inf, alpha=0.0)
    alpha_range = np.radians(alpha_deg_range)
    _check_sweep_conditions(condition, alpha_range)

    if settings is None:
        settings = SolverSettings(solver_type=solver or "auto", n_panels=n_panels, spacing=spacing)
    else:
        # The shorthand mesh arguments are not used when settings are given:
        # refuse a value that differs from its default and from the settings.
        if n_panels != 80 and n_panels != settings.n_panels:
            raise InputError(
                f"analyze_sweep: n_panels={n_panels!r} differs from settings.n_panels={settings.n_panels!r}. "
                "Give the panel count in one place only: the settings are used, and n_panels would be ignored.")
        if spacing != "auto" and spacing != settings.spacing:
            raise InputError(
                f"analyze_sweep: spacing={spacing!r} differs from settings.spacing={settings.spacing!r}. "
                "Give the spacing in one place only: the settings are used, and spacing would be ignored.")
        if solver is not None:
            settings = settings.clone()
            settings.solver_type = solver
    if use_symmetry is not None:
        from ventorum.utils.validation import _check_boolean

        _check_boolean("use_symmetry", use_symmetry)
        settings = settings.clone()
        settings.use_symmetry = bool(use_symmetry)

    from ventorum.utils.deprecation import canonical_settings

    settings = canonical_settings(settings)

    from ventorum.visualization.drag_polar import alpha_sweep

    return alpha_sweep(
        aircraft, condition, settings, alpha_range,
        n_jobs=n_jobs, backend=backend, progress=progress, hysteresis=bool(hysteresis),
    )

__version__ = "0.7.2"

# Names of ventorum.sensitivity that load PyTorch (given by __getattr__).
_LAZY_SENSITIVITY = ("GradientResult", "check_gradients", "gradient_vjp", "gradients")

# Public re-exports that load on the first access of their name (PEP 562), so
# that ``import ventorum`` stays light. Each entry is (module, names): the
# module that the eager import took the names from. __getattr__ (below) does
# the import and keeps the value in the module globals.
_LAZY_IMPORTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ventorum.solvers", ("BaseSolver", "FourierSolver", "VortexLatticeSolver", "LinearLLTSolver",
                          "NonlinearLLTSolver")),
    ("ventorum.solvers.vlm_settings", ("VLMSettings",)),
    ("ventorum.solvers.linear", ("LLTSettings",)),
    ("ventorum.solvers.trimming", ("TrimResult", "trim")),
    ("ventorum.solvers.control_derivatives", ("ControlDerivatives", "ControlDerivativesResult",
                                             "HingeMomentDerivatives", "control_derivatives")),
    ("ventorum.aero.hinge", ("HingeMoment", "hinge_moments")),
    ("ventorum.solvers.rate_derivatives", ("RateDerivativesResult", "rate_axes_transform", "rate_derivatives")),
    ("ventorum.solvers.height_derivatives", ("HeightDerivativesResult", "height_derivatives")),
    ("ventorum.solvers.static_derivatives", ("StaticDerivativesResult", "static_derivatives")),
    ("ventorum.solvers.derivative_matrix", ("DerivativeMatrixAllDict", "DerivativeMatrixResult",
                                            "derivative_matrix")),
    ("ventorum.unsteady", ("DynamicDerivativesResult", "FlightState", "FreeFlightResult", "IndicialResult",
                           "TimeResponseResult", "dynamic_derivatives", "free_flight", "free_flight_batch",
                           "indicial_response", "linear_shear", "logarithmic_shear", "one_minus_cosine",
                           "sharp_edged", "time_response", "time_response_batch", "wind_shear")),
    ("ventorum.aero.polars", ("load_xfoil_polar", "load_csv_polar", "blend_tabulated")),
    ("ventorum.aero.loads", ("compute_loads", "trefftz_induced_drag")),
    ("ventorum.aero.system", ("GroundPlane", "make_ground_plane", "freestream_direction", "ground_normal")),
    ("ventorum.geometry.deformation", ("displacements_from_section_motion", "undeformed_nodes")),
    ("ventorum.geometry.lattice", ("VortexLattice", "build_lattice")),
    ("ventorum.solvers.lattice_base", ("assemble_system_matrix",)),
    ("ventorum.geometry.processing", ("discretize_surface", "discretize_aircraft_surfaces")),
    ("ventorum.geometry.discretization", ("get_spacing", "cosine_spacing", "half_cosine_spacing",
                                          "root_cosine_spacing", "uniform_spacing", "power_spacing",
                                          "determine_optimal_spacing", "compute_surface_n_panels")),
    ("ventorum.aero.xfoil_runner", ("run_xfoil",)),
    ("ventorum.visualization.distributions", ("plot_lift_distribution", "plot_cl_distribution",
                                              "plot_alpha_distribution", "plot_induced_drag_distribution",
                                              "plot_all_distributions", "plot_fourier_spectrum",
                                              "plot_component_breakdown")),
    ("ventorum.visualization.drag_polar", ("alpha_sweep", "plot_drag_polar", "plot_cl_vs_alpha",
                                           "plot_sweep_summary")),
    ("ventorum.visualization.geometry_plot", ("plot_geometry", "plot_surface_results", "plot_panel_results")),
    ("ventorum.visualization.convergence", ("plot_convergence", "plot_mesh_convergence")),
    ("ventorum.geometry.mesh_convergence", ("run_mesh_convergence_study", "MeshConvergenceResult",
                                            "MeshConvergencePoint", "GeneralizationGuideline")),
    ("ventorum.visualization.wake_plot", ("plot_vortex_wake", "plot_trefftz_plane")),
    ("ventorum.visualization.planform_plot", ("plot_planform_2d", "plot_span_loading")),
    ("ventorum.visualization.performance_plot", ("plot_efficiency_curves", "plot_pitching_moment",
                                                 "plot_airfoil_polar")),
    ("ventorum.visualization.dashboard", ("plot_aircraft_dashboard",)),
    ("ventorum.instance", ("Ventorum", "VentorumInstance", "VentorumCaseManager", "run_parallel_instances")),
    ("ventorum.hardware", ("tune_machine",)),
    ("ventorum.agent", ("call_tool", "get_tool_schemas", "wing_analysis", "polar_sweep", "ground_effect",
                        "stability_derivatives", "batch_evaluate")),
    ("ventorum.ground_effect", ("GroundEffectCondition", "GroundEffectResult", "analyze_ground_effect",
                                "GroundEffectSweep", "GroundEffectSweepResult", "sweep_height", "sweep_roll",
                                "sweep_alpha", "plot_height_sweep", "plot_roll_effect", "plot_pitch_stability",
                                "plot_asymmetric_distributions", "plot_ground_effect_matrix",
                                "plot_clearance_envelope")),
)
_LAZY_EXPORTS: dict[str, str] = {name: module for module, names in _LAZY_IMPORTS for name in names}


class _PublicModule(types.ModuleType):
    """Module that keeps a public name over a submodule of the same name.

    An import sets the submodule as an attribute of its package. The public
    name ``ground_effect`` (the agent tool) and the package
    ``ventorum.ground_effect`` share a name, and the eager imports of the
    past always gave the tool. This class refuses that one assignment, so
    the result does not depend on which module was imported first.
    """

    def __setattr__(self, name: str, value) -> None:
        if name in _LAZY_EXPORTS and isinstance(value, types.ModuleType):
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _PublicModule

# Direct submodules of ventorum, given on the first access too.
_SUBMODULES = ("aero", "agent", "airfoil", "bodies", "core", "geometry", "gpu", "ground_effect",
               "hardware", "ibl2d", "instance", "mdo", "panel2d", "panel3d", "reference",
               "sensitivity", "solvers", "unsteady", "utils", "viscous", "visualization")

# Submodules that need an optional package: submodule name -> import name of the package.
# ``dir(ventorum)`` lists such a submodule only when the package can be found.
_OPTIONAL_SUBMODULES = {"mdo": "openmdao"}



__all__ = [
    "Aircraft",
    "BaseSolver",
    "ControlDerivatives",
    "ControlDerivativesResult",
    "ControlSurface",
    "DerivativeMatrixAllDict",
    "DerivativeMatrixResult",
    "DiscretizedSurface",
    "DynamicDerivativesResult",
    "ErrorBar",
    "ErrorBarResult",
    "FlightCondition",
    "FlightState",
    "FourierSolver",
    "FreeFlightResult",
    "GeneralizationGuideline",
    "GradientScopeError",
    "GroundEffectCondition",
    "GroundEffectResult",
    "GroundEffectSweep",
    "GroundEffectSweepResult",
    "GroundPlane",
    "GroundStrikeError",
    "HeightDerivativesResult",
    "HingeMoment",
    "HingeMomentDerivatives",
    "IndicialResult",
    "InputError",
    "IntegratedResult",
    "LLTSettings",
    "LiftingSurface",
    "LinearAirfoil",
    "LinearLLTSolver",
    "MeshConvergencePoint",
    "MeshConvergenceResult",
    "NodeDisplacements",
    "NonlinearLLTSolver",
    "PanelMethodSolver",
    "RateDerivativesResult",
    "SolverResult",
    "SolverSettings",
    "SpanwiseResult",
    "StaticDerivativesResult",
    "TabulatedAirfoil",
    "TimeResponseResult",
    "TrimResult",
    "TrustScore",
    "VLMSettings",
    "ValidityError",
    "Ventorum",
    "VentorumCaseManager",
    "VentorumError",
    "VentorumInstance",
    "VortexLattice",
    "VortexLatticeSolver",
    "WingSection",
    "aircraft_from_json",
    "aircraft_to_json",
    "alpha_sweep",
    "analyze",
    "analyze_ground_effect",
    "analyze_sweep",
    "assemble_system_matrix",
    "batch_evaluate",
    "blend_tabulated",
    "build_lattice",
    "call_tool",
    "combine_error_bars",
    "compute_loads",
    "compute_surface_n_panels",
    "control_derivatives",
    "cosine_spacing",
    "derivative_matrix",
    "determine_optimal_spacing",
    "discretize_aircraft_surfaces",
    "discretize_surface",
    "displacements_from_section_motion",
    "dynamic_derivatives",
    "evaluate_aerodynamic_trust",
    "free_flight",
    "free_flight_batch",
    "freestream_direction",
    "get_spacing",
    "get_tool_schemas",
    "ground_effect",
    "ground_normal",
    "half_cosine_spacing",
    "height_derivatives",
    "hinge_moments",
    "indicial_response",
    "input_error_bars",
    "linear_shear",
    "load_aircraft_from_json",
    "load_csv_polar",
    "load_xfoil_polar",
    "logarithmic_shear",
    "make_ground_plane",
    "numerical_error_bars",
    "one_minus_cosine",
    "plot_aircraft_dashboard",
    "plot_airfoil_polar",
    "plot_all_distributions",
    "plot_alpha_distribution",
    "plot_asymmetric_distributions",
    "plot_cl_distribution",
    "plot_cl_vs_alpha",
    "plot_clearance_envelope",
    "plot_component_breakdown",
    "plot_convergence",
    "plot_drag_polar",
    "plot_efficiency_curves",
    "plot_fourier_spectrum",
    "plot_geometry",
    "plot_ground_effect_matrix",
    "plot_height_sweep",
    "plot_induced_drag_distribution",
    "plot_lift_distribution",
    "plot_mesh_convergence",
    "plot_panel_results",
    "plot_pitch_stability",
    "plot_pitching_moment",
    "plot_planform_2d",
    "plot_roll_effect",
    "plot_span_loading",
    "plot_surface_results",
    "plot_sweep_summary",
    "plot_trefftz_plane",
    "plot_vortex_wake",
    "polar_sweep",
    "power_spacing",
    "rate_axes_transform",
    "rate_derivatives",
    "root_cosine_spacing",
    "run_mesh_convergence_study",
    "run_parallel_instances",
    "run_xfoil",
    "save_aircraft_to_json",
    "sharp_edged",
    "stability_derivatives",
    "static_derivatives",
    "sweep_alpha",
    "sweep_height",
    "sweep_roll",
    "time_response",
    "time_response_batch",
    "trefftz_induced_drag",
    "trim",
    "tune_machine",
    "undeformed_nodes",
    "uniform_spacing",
    "wind_shear",
    "wing_analysis",
    *_LAZY_SENSITIVITY,
]


def _lazy_import(name: str, module: str):
    """Import *module* and return its public *name*, kept in the module globals.

    The import of a submodule also sets it as an attribute of its package.
    The package class refuses that assignment for a public name, so the name
    stays as the eager imports left it. When the last component of *module*
    is itself a public name (the package ``ventorum.ground_effect`` and the
    agent tool ``ground_effect``), this function sets the public name again
    after the import.
    """
    from importlib import import_module

    value = getattr(import_module(module), name)
    globals()[name] = value
    sub = module.rpartition(".")[2]
    if sub != name and sub in _LAZY_EXPORTS:
        globals()[sub] = getattr(import_module(_LAZY_EXPORTS[sub]), sub)
    return value


def __getattr__(name: str):
    """Load a public name on first access or warn about an old solver name."""
    module = _LAZY_EXPORTS.get(name)
    if module is not None:
        return _lazy_import(name, module)

    if name in _SUBMODULES:
        from importlib import import_module

        value = import_module(f"{__name__}.{name}")
        globals()[name] = value
        return value

    if name == "PanelMethodSolver":
        from ventorum.solvers import PanelMethodSolver

        globals()[name] = PanelMethodSolver
        return PanelMethodSolver

    if name in _LAZY_SENSITIVITY:
        import ventorum.sensitivity as sensitivity

        value = getattr(sensitivity, name)
        globals()[name] = value
        return value

    from ventorum.utils.deprecation import DEPRECATED_CLASS_NAMES, warn_deprecated_class

    if name in DEPRECATED_CLASS_NAMES:
        import ventorum.solvers as solvers

        warn_deprecated_class(name, DEPRECATED_CLASS_NAMES[name])
        return getattr(solvers, DEPRECATED_CLASS_NAMES[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include the lazy exports without loading their modules.

    A submodule that needs an optional package is listed only when that
    package is installed. Explicit access (``ventorum.mdo``) still imports
    the submodule and raises a clear error when the package is missing.
    """
    from importlib.util import find_spec

    names = set(globals()) | set(__all__) | set(_SUBMODULES)
    for sub, package in _OPTIONAL_SUBMODULES.items():
        try:
            found = find_spec(package) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            names.discard(sub)
    return sorted(names)
