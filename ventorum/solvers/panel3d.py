# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""3D source-doublet panel method solver family integration (Ventorum-3DP).

This module connects the 3D panel method to the Ventorum solver architecture.
It takes an Aircraft, FlightCondition (or sweep), and SolverSettings, and
returns standard SolverResult objects with integrated totals, spanwise strip
loads, trust scoring, and execution dispatch records.

Settings
--------
The panel solver reads these fields of :class:`SolverSettings`:
``n_panels`` (spanwise panels per semi-span, as the lattice), ``n_chord``
(chordwise panels per surface, 40 when None), ``spacing``,
``proportional_panels``, ``min_panels``, ``use_symmetry``,
``panel_kutta``, ``panel_backend``, ``panel_ground_solver``, ``panel_wake_length``,
``panel_chord_spacing`` (cosine by default),
``panel_body_n_rings`` and ``panel_body_n_circ`` (body surface mesh counts
[-], None keeps the body mesh defaults of 32 rings by 32 panels),
``panel_estimate_mesh_error``, ``panel_scale_root_thickness`` (True
by default: the root section of a symmetric surface with dihedral keeps
its thickness normal to the local surface; see
:mod:`ventorum.panel3d.mesh`) and ``panel_cache``.

Solver cache
------------
With ``panel_cache=True`` (default) a solve keeps its mesh, its mesh check
and its :class:`ventorum.panel3d.solver.PanelSolver` with the factorized
systems in the cache of :mod:`ventorum.panel3d.cache`. A later solve of the
same geometry with the same mesh and solver settings uses them again: a
new angle of attack, sideslip or body rate in free air needs no new
factorization. Cached and uncached results agree to round-off. Ground
GMRES solves can differ in their last digits when they reuse another anchor.
``ventorum.panel3d.clear_cache()`` frees the cache.

The mesh uses the defaults of :func:`ventorum.panel3d.mesh.mesh_lifting_surface`:
an open (blunt) trailing edge is closed, the side edges of a deflected
control are sealed transitions, and the fold guard keeps the root strip
of a wing with dihedral open. ``details["panel"]`` records these choices.

Backend selection
-----------------
``panel_backend="auto"`` follows the device and precision selection of
:mod:`ventorum.gpu`, as the lattice solvers do: the device setting
``"cpu"`` keeps the solve on the CPU; inside a CPU worker thread the
``"auto"`` device stays on the CPU; otherwise :func:`ventorum.gpu.use_gpu`
decides with the work of the dense systems (influence evaluations,
``N^2`` per system, twice in ground effect) and the panel cost rule.
On the GPU the precision is :func:`ventorum.gpu.get_precision`.
On the CPU auto selection uses Numba when installed, and the numpy
reference kernels otherwise.

Published sources
-----------------
* Morino, L. and Kuo, C. C., 1974, Subsonic potential aerodynamics for
  complex configurations: A general theory, AIAA Journal, Vol. 12, No. 2,
  pp. 191-197.
* Katz, J. and Plotkin, A., 2001, Low-Speed Aerodynamics, 2nd ed.,
  Cambridge University Press, section 9.4 and chapter 12.
* Wieselsberger, C., 1921, Ueber den Fluegelwiderstand in der Naehe des Bodens,
  Zeitschrift fuer Flugtechnik und Motorluftschiffahrt, Vol. 12, No. 10.
* Brent, R. P., 1973, Algorithms for Minimization without Derivatives,
  Prentice-Hall, chapter 4 (bracketed root finder of the 2D ground pitch
  curve of the viscous coupling).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import inspect
import math
import time
import warnings
from collections.abc import Sequence

import numpy as np
import scipy.linalg
import scipy.sparse

from ventorum import gpu
from ventorum.aero.system import (
    GroundPlane,
    freestream_direction,
    has_rates,
    is_symmetric_condition,
    lift_direction,
    rotation_velocity,
)
from ventorum.airfoil import airfoil
from ventorum.core.errors import GroundStrikeError, InputError, ValidityError
from ventorum.core import _thick_wing
from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    IntegratedResult,
    LiftingSurface,
    SolverResult,
    SolverSettings,
    SpanwiseResult,
)
from ventorum.core.trust import (
    PANEL3D_BODY_CARRYOVER_NOTE,
    PANEL3D_BODY_MESH_NOTE,
    PANEL3D_BODY_NO_WAKE_NOTE,
    PANEL3D_BODY_ONLY_MESH_NOTE,
    PANEL3D_BODY_PANEL_CAP,
    PANEL3D_FAR_FIELD_FREE_AIR_NOTE,
    PANEL3D_FAR_FIELD_GROUND_NOTE,
    PANEL3D_OUTER_STRIP_GROUND_NOTE,
    PANEL3D_ROOT_SCALE_WARNING,
    PANEL3D_TOTAL_PANEL_CAP,
    _PANEL3D_BODY_GAP_NOTE,
    _PANEL3D_BODY_GAP_RATIO,
    _PANEL3D_BODY_POTENTIAL_FLOW_NOTE,
    _PANEL3D_FAR_FIELD_OTHER_NOTE,
    _PANEL3D_FAR_FIELD_OTHER_PREFIX,
    _evaluate_aerodynamic_trust_case,
    _panel3d_junction_notes,
    evaluate_aerodynamic_trust,
    panel3d_convergence_notes,
    panel3d_swept_nose_notes,
)
from ventorum.geometry.lattice import (
    _AirfoilBlender,
    _sorted_sections,
    _surface_count,
    _surface_eta,
    airfoil_linear_properties,
    resolve_spacing,
    root_axis_pairs,
    surface_edge_geometry,
    surface_reference_line,
)
from ventorum.gpu.memory import DeviceMemoryShort
from ventorum.panel3d.images import (
    check_ground_clearance,
    ground_plane_parameters,
)
from ventorum.panel3d.body_mesh import _base_rings_from_mesh, _body_corners, _pointed_ends, mesh_body
from ventorum.panel3d.junction import (
    JUNCTION_RING_GROWTH,
    _build_wing_body,
    _junction_data,
    _junction_wake_load,
    _mirror_wing_body,
)
from ventorum.panel3d.mesh import (
    CONTACT_GAP_FRACTION,
    CONTROL_TRANSITION,
    PanelMesh,
    _active_controls,
    _check_mesh,
    _check_no_node_displacements,
    _junction_refusal,
    _refuse_body_surface_contact,
    _steep_root,
    _transition_edge_lists,
    check_contact,
    combine_wake_cp_frac,
    mesh_lifting_surface,
)
from ventorum.panel3d import cache as panel_cache
from ventorum.panel3d import solver as panel_solver_module
from ventorum.panel3d.cache import CachedGeometry
from ventorum.panel3d.post import _condition_arrays, integrate_component_loads
from ventorum.panel3d.solver import (
    _JUNCTION_STRIKE_ADVICE,
    PanelResult,
    PanelSolver,
    _check_junction_condition,
)
from ventorum.solvers.base import BaseSolver
from ventorum.solvers.lattice_base import LatticeSolver, as_aircraft
from ventorum.utils.validation import (
    _check_array,
    _check_length,
    _memory_query_scope,
    _validate_solver_settings,
    check_flight_condition_values,
    check_solve_memory,
    check_symmetric_root_on_plane,
    validate_aircraft,
)

__all__ = ["PanelMethodSolver"]

_TRUST_NOTES_NO_WARN = {
    PANEL3D_FAR_FIELD_GROUND_NOTE,
    PANEL3D_FAR_FIELD_FREE_AIR_NOTE,
    PANEL3D_OUTER_STRIP_GROUND_NOTE,
    PANEL3D_BODY_NO_WAKE_NOTE,
    PANEL3D_BODY_CARRYOVER_NOTE,
    _PANEL3D_BODY_POTENTIAL_FLOW_NOTE,
}

#: Default chordwise panel count per surface [-]. A mesh-error study of the
#: method chose the smallest count for which no test wing gets the mesh
#: warning of the trust score.
_DEFAULT_N_CHORD = 40

#: Wake length limits in spans of the main surface [-].
_MIN_WAKE_SPANS = 0.5
_WARN_WAKE_SPANS = 2.0

#: Accepted values of the panel options of :class:`SolverSettings`.
_KUTTA_OPTIONS = ("morino", "pressure")
_BACKEND_OPTIONS = ("auto", "numpy", "numba", "tenuon", "gpu")
_CHORD_SPACINGS = ("cosine", "uniform")

#: Names of a per-panel strip index that a mesh may carry (attribute of
#: PanelMesh). When present and consistent with the lattice strips, it
#: replaces the geometric strip assignment.
_STRIP_METADATA_NAMES = ("strip", "strip_index")

#: Per-panel and per-node metadata of the mesh builder that the combined
#: mesh carries when the PanelMesh class has these fields.
_PANEL_METADATA = ("chord_index", "side")
_NODE_METADATA = ("node_station",)


#: Module functions that build the mesh data of a solve. The objects
#: themselves are part of the key of the solver cache, so that code which
#: replaces one (for example a test that counts calls) never gets mesh data
#: built with the original. Add each new helper of :func:`_build_geometry`.
_GEOMETRY_HELPERS = (
    "_build_geometry", "mesh_lifting_surface", "mesh_body", "_base_rings_from_mesh", "_body_corners",
    "_pointed_ends", "_check_mesh",
    "_surface_strip_maps", "_assign_strips",
    "_strip_metadata", "_combined_metadata", "_sorted_sections", "_surface_eta", "resolve_spacing",
    "surface_reference_line", "_AirfoilBlender", "airfoil_linear_properties", "_check_self_intersection",
    "_steep_root", "_active_controls", "_transition_edge_lists", "_strip_data", "_body_mesh_entry",
    "_build_junction_geometry", "_build_wing_body", "_mirror_wing_body",
)


def _body_half_supported(body) -> bool:
    """Return True when the plane of symmetry of the body is y = 0."""
    return (
        float(body.position[1]) == 0.0
        and float(body.roll) == 0.0
        and float(body.yaw) == 0.0
        and not bool(body.mirror_y)
    )


def _bodies_cache_key(bodies) -> tuple:
    """Return a hashable key of the complete geometry of the bodies [m, rad]."""
    out = []
    for body in bodies or ():
        fields = []
        for fld in dataclasses.fields(body):
            if fld.name.startswith("_"):
                continue
            value = getattr(body, fld.name)
            if isinstance(value, np.ndarray):
                arr = np.ascontiguousarray(np.asarray(value))
                fields.append((fld.name, arr.dtype.str, arr.shape, arr.tobytes()))
            else:
                fields.append((fld.name, value))
        out.append(tuple(fields))
    return tuple(out)


def _body_auto_reference_values(bodies) -> dict[str, float]:
    """Return automatic reference values [m^2, m, m] of an aircraft with bodies only.

    The reference area is the largest section area (pi / 4 times the largest
    width times the largest height), the span is the largest width and the
    chord is the length of the largest body, as in the body mesh tests.
    """
    body = max(bodies, key=lambda b: b.volume())
    width = float(np.max(body.width))
    height = float(np.max(body.height))
    length = float(body.x[-1] - body.x[0])
    return {"S_ref": float(np.pi / 4.0 * width * height), "b_ref": width, "c_ref": length}


def _geometry_helpers() -> tuple:
    """Return the helper objects of the mesh data and its bookkeeping."""
    from ventorum.geometry import lattice as lattice_module
    from ventorum.panel3d import mesh as mesh_module

    module = globals()
    return tuple(module.get(name) for name in _GEOMETRY_HELPERS) + (
        getattr(lattice_module, "compute_surface_n_panels", None),
        mesh_module._plain_mesh_bookkeeping,
        mesh_module._finish_mesh,
        mesh_module._flip_panels,
    )


#: Functions whose output a cached solver keeps (geometry, wakes, gradient
#: operator, influence matrices, factorizations and unit solutions), per
#: module. As for the mesh helpers, the objects themselves enter the key of
#: the solver cache: code that replaces one (for example a test that counts
#: the factorizations) never gets a solver built with the original.
_SOLVER_HELPERS = {
    "ventorum.panel3d.solver": (
        "_standardize_panels", "_precompute_geometry", "largest_streamwise_chord", "build_wake",
        "reconstruct_full_mesh", "build_surface_gradient_operator", "mirror_panels_y", "reflect_panels_plane",
        "influence_matrices", "doublet_potential", "strip_influence_matrix", "_fold_wake", "surface_gradient",
        "_trefftz_factors",
    ),
    "scipy.linalg": ("lu_factor", "lu_solve"),
    "scipy.sparse.linalg": ("gmres",),
}
_SOLVER_HELPERS_NUMBA = {"ventorum.panel3d.kernels_numba": ("influence_matrices_numba",)}
_SOLVER_HELPERS_TENUON = {
    "ventorum.panel3d.kernels_tenuon": (
        "influence_matrices_tenuon", "doublet_pair_matrix_tenuon", "doublet_pair_sets_tenuon",
        "pair_system_tenuon", "source_velocity_tenuon", "doublet_velocity_tenuon",
        "copy_to_fortran_tenuon", "add_to_fortran_tenuon",
    ),
}
_SOLVER_HELPERS_GPU = {
    "ventorum.panel3d.gpu": (
        "influence_matrices_device", "doublet_potential_device", "strip_sum", "lu_factor_device",
        "lu_solve_device", "doublet_pair_matvec_device",
    ),
}


def _solver_helpers(backend: str) -> tuple:
    """Return the helper objects of a solver with the given backend (see ``_SOLVER_HELPERS``)."""
    import importlib

    table = dict(_SOLVER_HELPERS)
    if backend == "numba":
        table.update(_SOLVER_HELPERS_NUMBA)
    elif backend == "tenuon":
        table.update(_SOLVER_HELPERS_TENUON)
    elif backend == "gpu":
        table.update(_SOLVER_HELPERS_GPU)
    out = []
    for module_name, names in table.items():
        module = importlib.import_module(module_name)
        out.extend(getattr(module, name, None) for name in names)
    return tuple(out)


def _cuda_device_index(backend: str) -> int | None:
    """Return the current CUDA device index of the gpu backend, or None for a CPU backend."""
    if backend != "gpu":
        return None
    import torch

    return int(torch.cuda.current_device()) if torch.cuda.is_available() else None


def _solver_defaults(solver_class) -> tuple[float, int]:
    """Return the far-field ratio [-] and the wake panel count [-] that a solver class uses by default.

    The factory does not pass these two values, so the solver takes its
    defaults. They come from the signature of *solver_class* when it gives
    a default for them, else from :class:`ventorum.panel3d.solver.PanelSolver`
    (a subclass or a wrapper that takes ``*args, **kwargs``).
    """
    values = {}
    try:
        parameters = inspect.signature(solver_class).parameters
    except (TypeError, ValueError):
        parameters = {}
    base = inspect.signature(panel_solver_module.PanelSolver).parameters
    for name in ("far_ratio", "n_wake"):
        param = parameters.get(name)
        if param is None or param.default is inspect.Parameter.empty:
            param = base[name]
        values[name] = param.default
    return float(values["far_ratio"]), int(values["n_wake"])


def _thread_settings(backend: str) -> tuple:
    """Return the thread settings that can change the bits of a factorization.

    The Numba thread count of the calling thread (numba backend) and the
    BLAS limit of :func:`ventorum.utils.parallel.blas_single_thread` (CPU
    backends) enter the key of the solver cache, so that a cached solver
    has the bits of an uncached solve with the same thread settings.
    """
    if backend == "gpu":
        return (None, None)
    from ventorum.utils import parallel

    # Tenuon keeps its own thread pool (all threads by default), so its
    # thread count does not enter the solver cache key.
    numba_threads = parallel.kernel_threads() if backend == "numba" else None
    return (numba_threads, parallel._blas_depth > 0)


def _estimate_panel_mesh_error(
    aircraft: Aircraft,
    condition: Sequence[FlightCondition],
    settings: SolverSettings,
    *,
    base_results: Sequence[SolverResult] | None,
    ground: GroundPlane | None = None,
    ref_point: np.ndarray | None = None,
):
    """Run a directional panel convergence study for the trust notes.

    The study refines the chordwise and the spanwise panel count
    separately (three levels each at ratio 1.5, the base mesh first) and
    adds the two directional error estimates (see
    :mod:`ventorum.panel3d.convergence`).

    Parameters
    ----------
    aircraft : Aircraft
        Case geometry.
    condition : sequence of FlightCondition
        Flight conditions of the study, solved together on each mesh.
    settings : SolverSettings
        Solver settings of the base (coarsest) mesh, the mesh of the user.
    base_results : sequence of SolverResult or None
        Factory results of the base mesh, in condition order, before the
        study adds its trust notes, or None to solve the base mesh again.
    ground : GroundPlane or None, optional
        Explicit ground plane (unit normal [-], offset [m]). None uses
        the ground from each condition.h.
    ref_point : numpy.ndarray or None, optional
        Moment reference point [m]. None uses the aircraft reference.

    Returns
    -------
    list of ConvergenceReport
        Per quantity (CL, CDi and Cm) the error estimate of the base mesh,
        with the values per level, the observed order and the Richardson
        value of each direction, one report per condition.
    """
    from ventorum.panel3d.convergence import panel_mesh_convergence

    return panel_mesh_convergence(
        aircraft, condition, settings, levels=3, ratio=1.5, quantities=("CL", "CDi", "Cm"),
        base_results=base_results, ground=ground, ref_point=ref_point,
    )


def _auto_cpu_backend() -> tuple[str, str]:
    """Return the CPU kernel backend of ``panel_backend="auto"`` and a reason suffix.

    The compiled Numba kernels agree with the numpy reference kernels to
    round-off and run on all kernel threads, so "auto" uses them on the
    CPU. Without Numba it uses the numpy reference kernels. A machine
    profile can choose the Tenuon backend for the CPU panel kernels after
    the tuner parity check; its record must be valid for the current
    Tenuon capability set.

    Returns
    -------
    tuple of str
        ("numba", "; CPU kernels: numba"), ("tenuon", "; CPU kernels:
        tenuon") or ("numpy", "; CPU kernels: numpy (Numba is not
        available)").
    """
    try:
        import numba  # noqa: F401
    except ImportError:
        return "numpy", "; CPU kernels: numpy (Numba is not available)"
    from ventorum.hardware.profile import tuned_setting

    if tuned_setting("panel3d_cpu", "backend", default=None) == "tenuon":
        from ventorum.utils import tenuon_parity as _tup

        if _tup.tuned_tenuon_allowed():
            return "tenuon", "; CPU kernels: tenuon"
    return "numba", "; CPU kernels: numba"


def _option(settings: SolverSettings, name: str, default, allowed: tuple[str, ...]) -> str:
    """Return a string option of the settings, checked against the allowed values."""
    value = getattr(settings, name, default)
    key = str(default if value is None else value).strip().lower()
    if key not in allowed:
        raise ValueError(f"settings.{name}={value!r} must be one of {allowed}.")
    return key


def _has_antisymmetric_control(aircraft: Aircraft) -> bool:
    """Return True if a surface has a deflected antisymmetric control (geometry not symmetric)."""
    for surf in aircraft.surfaces:
        for ctrl in getattr(surf, "controls", None) or ():
            if float(getattr(ctrl, "deflection", 0.0)) != 0.0 and not bool(getattr(ctrl, "symmetric", True)):
                return True
    return False


def _combined_metadata(subs: list[PanelMesh]) -> dict:
    """Return the builder metadata of the combined mesh of several surfaces.

    The strips are offset per surface, as :func:`ventorum.panel3d.mesh.mesh_aircraft`
    does; the other fields are concatenated. Only the fields of the
    PanelMesh class that all surface meshes carry are returned.
    """
    names = {f.name for f in dataclasses.fields(PanelMesh)}
    out: dict = {}
    if "tip" in names:
        out["tip"] = "flat"
    if "strip" in names and all(getattr(m, "strip", None) is not None for m in subs):
        parts = []
        n_strips = 0
        for m in subs:
            st = np.asarray(m.strip, dtype=int)
            parts.append(np.where(st >= 0, st + n_strips, -1))
            n_strips += int(np.max(st)) + 1 if np.any(st >= 0) else 0
        out["strip"] = np.concatenate(parts)
    for name in _PANEL_METADATA + _NODE_METADATA:
        if name in names and all(getattr(m, name, None) is not None for m in subs):
            out[name] = np.concatenate([np.asarray(getattr(m, name), dtype=int) for m in subs])
    if "root_scale_warning" in names:
        out["root_scale_warning"] = any(getattr(m, "root_scale_warning", False) for m in subs)
    if "wake_cp_frac" in names and subs:
        # The one merge rule of the mesh module: a mesh without fractions gets
        # the midpoint 0.5 for its own strips only, the others keep theirs.
        cp = combine_wake_cp_frac(subs)
        if cp is not None:
            out["wake_cp_frac"] = cp
    return out


def _ground_of(condition: FlightCondition, ground: GroundPlane | None, ref_point: np.ndarray):
    """Return the ground plane of one condition (explicit plane, else condition.h), or None."""
    if ground is not None:
        return GroundPlane(normal=np.asarray(ground.normal, dtype=float), offset=float(ground.offset))
    gp = ground_plane_parameters(condition, ref_point)
    if gp is None:
        return None
    return GroundPlane(normal=np.asarray(gp[0], dtype=float), offset=float(gp[1]))


def _shedding_chords(mesh: PanelMesh, metadata: list[dict]) -> np.ndarray:
    """Return the two endpoint chords [m] of each wake edge on the full mesh."""
    edges = mesh.wake_edges
    component = mesh.component[edges[:, 0]]
    station = mesh.node_station[edges[:, 2:]]
    chords = np.empty(station.shape)
    for index, meta in enumerate(metadata):
        local = component == index
        rows = station[local]
        chord = meta["edge_chord"]
        if meta["is_symmetric"]:
            # The full mesh numbers stations from the left tip to the right tip.
            rows = np.abs(rows - (len(chord) - 1))
        chords[local] = chord[rows]
    return chords


def _wing_strips(mesh: PanelMesh, surfaces: tuple[int, ...]) -> list[tuple[np.ndarray, ...]]:
    """Return the nodes and the spanwise strips of each lifting surface of *surfaces* for :func:`_mean_wing_clearance`.

    One tuple per surface: the nodes, the station row of each node, the two
    station rows of each strip, and the strip width in the y-z plane [m].
    """
    owner = mesh.component[mesh.wake_edges[:, 0]]
    strips = []
    for surface in surfaces:
        nodes = np.unique(mesh.panels[mesh.component == surface])
        ends = mesh.wake_edges[owner == surface, 2:]
        width = np.linalg.norm(np.diff(mesh.nodes[ends][:, :, 1:], axis=1)[:, 0], axis=1)
        strips.append((nodes, mesh.node_station[nodes], mesh.node_station[ends], width))
    return strips


def _mean_wing_clearance(mesh: PanelMesh, strips: list[tuple[np.ndarray, ...]], ground: GroundPlane) -> float:
    """Return the mean over the span of the smallest skin height [m] of the lifting surfaces of *strips*.

    Each spanwise strip has the mean of the smallest node heights of its two
    station rows. The weight is the strip width in the y-z plane [m]. *mesh*
    is the full mesh and *strips* the result of :func:`_wing_strips`. The
    thick-wing ground rule of the trust score uses the value
    (:mod:`ventorum.core._thick_wing`).
    """
    height = ground.height(mesh.nodes)
    total = weight = 0.0
    for nodes, station, ends, width in strips:
        lowest = np.full(int(station.max()) + 1, np.inf)
        np.minimum.at(lowest, station, height[nodes])
        total += float(np.sum(width * lowest[ends].mean(axis=1)))
        weight += float(np.sum(width))
    return total / weight


def _strip_metadata(mesh: PanelMesh) -> np.ndarray | None:
    """Return a per-panel strip index of a mesh, or None when the mesh has none."""
    for name in _STRIP_METADATA_NAMES:
        value = getattr(mesh, name, None)
        if value is None:
            continue
        arr = np.asarray(value)
        if arr.ndim == 1 and arr.shape[0] == np.asarray(mesh.panels).shape[0]:
            return arr.astype(int)
    return None


def _assign_strips(
    centroids: np.ndarray,
    surf: LiftingSurface,
    eta_e: np.ndarray,
    offset: np.ndarray,
) -> np.ndarray:
    """Return the lattice strip index of each panel from its centroid.

    The strips of the lattice are bounded by the station planes at the
    spanwise stations *eta_e*. A station plane holds the station point of
    the reference line and is normal to the span direction in the y-z
    plane (the same plane as the mesh sections). A panel belongs to the
    strip whose station planes enclose its centroid. Panels in a station
    plane (tip caps, control side closures) go to the inboard strip, and a
    cap at the last station to the last strip.

    Parameters
    ----------
    centroids : numpy.ndarray
        Panel centroids of the right side of the surface with shape (n, 3)
        in m.
    surf : LiftingSurface
        Surface definition.
    eta_e : numpy.ndarray
        Spanwise stations of the lattice strips with shape (n_strips + 1,)
        [-].
    offset : numpy.ndarray
        Position offset of the surface with shape (3,) in m.

    Returns
    -------
    numpy.ndarray
        Strip index of each panel with shape (n,).
    """
    _, y_ref, z_ref = surface_reference_line(surf, eta_e)
    pts = np.column_stack([y_ref + offset[1], z_ref + offset[2]])
    n_st = pts.shape[0]
    axis = np.column_stack([np.gradient(y_ref, eta_e), np.gradient(z_ref, eta_e)])
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-300)
    if surf.is_symmetric:
        axis[np.asarray(eta_e) <= 1e-12] = np.array([1.0, 0.0])
    c_yz = np.asarray(centroids, dtype=float)[:, 1:3]
    tol = 1e-9 * max(1.0, float(surf.semi_span))
    inner = range(1, n_st - 1)
    strip = np.zeros(c_yz.shape[0], dtype=int)
    for j in inner:
        side = (c_yz - pts[j]) @ axis[j]
        strip += (side > tol).astype(int)
    return np.clip(strip, 0, max(n_st - 2, 0))


def _surface_strip_maps(
    sub: PanelMesh,
    surf: LiftingSurface,
    n_span: int,
    eta_e: np.ndarray,
    first_panel: int,
    half: bool,
) -> tuple[list[list[int]], list[list[int]] | None]:
    """Map the panels of one surface to the lattice strips.

    Parameters
    ----------
    sub : PanelMesh
        Mesh of the surface alone.
    surf : LiftingSurface
        Surface definition.
    n_span : int
        Spanwise strips on the semi-span [-].
    eta_e : numpy.ndarray
        Spanwise stations of the strips with shape (n_span + 1,) [-].
    first_panel : int
        Index of the first panel of the surface in the combined mesh.
    half : bool
        True if the surface is meshed as the right half only.

    Returns
    -------
    right_strip_panels : list of list of int
        Panel indices (combined mesh) of each strip on the right side, root
        to tip.
    left_strip_panels : list of list of int or None
        Panel indices of each strip on the left side, left tip to root, or
        None on a half mesh or for a surface without a mirror side.
    """
    nodes = np.asarray(sub.nodes, dtype=float)
    panels = np.asarray(sub.panels, dtype=int)
    centroids = np.mean(nodes[panels], axis=1)
    # Repeated corners of triangles: use the mean of the distinct corners.
    repeated = ((panels[:, 0] == panels[:, 1]) | (panels[:, 0] == panels[:, 2])
                | (panels[:, 0] == panels[:, 3]) | (panels[:, 1] == panels[:, 2])
                | (panels[:, 1] == panels[:, 3]) | (panels[:, 2] == panels[:, 3]))
    for i in np.flatnonzero(repeated):
        row = panels[i]
        uniq = list(dict.fromkeys(int(a) for a in row))
        if len(uniq) < 4:
            centroids[i] = np.mean(nodes[uniq], axis=0)
    offset = np.asarray(surf.position, dtype=float).reshape(3)
    symmetric = bool(surf.is_symmetric)
    mirror_side = symmetric and not half
    left = np.zeros(panels.shape[0], dtype=bool)
    c_right = centroids.copy()
    if mirror_side:
        # The mirror side of a symmetric surface lies at y < 0.
        left = centroids[:, 1] < 0.0
        c_right[left, 1] = -c_right[left, 1]
    elif bool(getattr(surf, "mirror_y", False)) and not symmetric:
        c_right[:, 1] = -c_right[:, 1]

    strip = _assign_strips(c_right, surf, eta_e, offset)
    meta = _strip_metadata(sub)
    if meta is not None:
        # Strip index of the mesh builder: a full symmetric surface numbers
        # its strips from the left tip (0) to the right tip (2 n - 1), a half
        # mesh or a one-sided surface from the root (0) to the tip (n - 1);
        # tip and side panels have -1. It is used when its strips are the
        # lattice strips (the stations of a control can add mesh strips).
        valid = meta >= 0
        n_meta = int(np.max(meta[valid])) + 1 if np.any(valid) else 0
        if mirror_side and n_meta == 2 * n_span:
            left = np.where(valid, meta < n_span, left)
            strip = np.where(
                valid, np.where(meta < n_span, n_span - 1 - meta, meta - n_span), strip
            )
        elif not mirror_side and n_meta == n_span:
            strip = np.where(valid, meta, strip)

    indices = np.arange(len(panels)) + first_panel
    right = [indices[(strip == j) & ~left].tolist() for j in range(n_span)]
    left_map = ([indices[(strip == n_span - 1 - j) & left].tolist()
                 for j in range(n_span)] if mirror_side else None)
    return right, left_map


def _surface_strip_maps_reference(
    sub: PanelMesh,
    surf: LiftingSurface,
    n_span: int,
    eta_e: np.ndarray,
    first_panel: int,
    half: bool,
) -> tuple[list[list[int]], list[list[int]] | None]:
    """Map the panels of one surface to the lattice strips.

    Parameters
    ----------
    sub : PanelMesh
        Mesh of the surface alone.
    surf : LiftingSurface
        Surface definition.
    n_span : int
        Spanwise strips on the semi-span [-].
    eta_e : numpy.ndarray
        Spanwise stations of the strips with shape (n_span + 1,) [-].
    first_panel : int
        Index of the first panel of the surface in the combined mesh.
    half : bool
        True if the surface is meshed as the right half only.

    Returns
    -------
    right_strip_panels : list of list of int
        Panel indices (combined mesh) of each strip on the right side, root
        to tip.
    left_strip_panels : list of list of int or None
        Panel indices of each strip on the left side, left tip to root, or
        None on a half mesh or for a surface without a mirror side.
    """
    nodes = np.asarray(sub.nodes, dtype=float)
    panels = np.asarray(sub.panels, dtype=int)
    centroids = np.mean(nodes[panels], axis=1)
    # Repeated corners of triangles: use the mean of the distinct corners.
    for i, row in enumerate(panels):
        uniq = list(dict.fromkeys(int(a) for a in row))
        if len(uniq) < 4:
            centroids[i] = np.mean(nodes[uniq], axis=0)
    offset = np.asarray(surf.position, dtype=float).reshape(3)
    symmetric = bool(surf.is_symmetric)
    mirror_side = symmetric and not half
    left = np.zeros(panels.shape[0], dtype=bool)
    c_right = centroids.copy()
    if mirror_side:
        # The mirror side of a symmetric surface lies at y < 0.
        left = centroids[:, 1] < 0.0
        c_right[left, 1] = -c_right[left, 1]
    elif bool(getattr(surf, "mirror_y", False)) and not symmetric:
        c_right[:, 1] = -c_right[:, 1]

    strip = _assign_strips(c_right, surf, eta_e, offset)
    meta = _strip_metadata(sub)
    if meta is not None:
        # Strip index of the mesh builder: a full symmetric surface numbers
        # its strips from the left tip (0) to the right tip (2 n - 1), a half
        # mesh or a one-sided surface from the root (0) to the tip (n - 1);
        # tip and side panels have -1. It is used when its strips are the
        # lattice strips (the stations of a control can add mesh strips).
        valid = meta >= 0
        n_meta = int(np.max(meta[valid])) + 1 if np.any(valid) else 0
        if mirror_side and n_meta == 2 * n_span:
            left = np.where(valid, meta < n_span, left)
            strip = np.where(
                valid, np.where(meta < n_span, n_span - 1 - meta, meta - n_span), strip
            )
        elif not mirror_side and n_meta == n_span:
            strip = np.where(valid, meta, strip)

    right: list[list[int]] = [[] for _ in range(n_span)]
    left_map: list[list[int]] = [[] for _ in range(n_span)]
    for i in range(panels.shape[0]):
        j = int(strip[i])
        if mirror_side and left[i]:
            left_map[n_span - 1 - j].append(first_panel + i)
        else:
            right[j].append(first_panel + i)
    return right, (left_map if mirror_side else None)


def _strip_geometric_angle(condition, meta, ref_point, *, left=False):
    """Return the strip onset angle [rad] in its chord-normal plane.

    With body rates use the onset at the three-quarter chord [m], as in
    the lattice strip output (Katz and Plotkin 2001).
    """
    chord_dir, normal = meta["chord_dir"], meta["normal"]
    points = meta["qc_mid"] + 0.5 * meta["chord"][:, None] * chord_dir
    if left:
        mirror = np.array([1.0, -1.0, 1.0])
        chord_dir, normal, points = chord_dir[::-1] * mirror, normal[::-1] * mirror, points[::-1] * mirror
    onset = float(condition.V_inf) * freestream_direction(condition.alpha, condition.beta)
    if has_rates(condition):
        onset = onset + rotation_velocity(condition, points, ref_point)
    return np.arctan2(np.sum(normal * onset, axis=1), np.sum(chord_dir * onset, axis=1))


def _strip_span_axes(meta):
    """Return unit pitch axes [-] in strip order, normal to the section planes."""
    span = np.cross(meta["normal"], meta["chord_dir"])
    span /= np.linalg.norm(span, axis=1)[:, None]
    # Use the same planar limit as the panel section coupling.
    planar = (np.abs(span[:, 0]) < 1e-12) & (np.abs(span[:, 2]) < 1e-12) & (span[:, 1] > 0.0)
    span[planar] = (0.0, 1.0, 0.0)
    return span


def _strip_lift_axes(span, direction, lift_axis):
    """Return section lift directions [-] normal to the in-plane onset.

    The direction is the unit onset crossed with the section span axis
    (Katz and Plotkin 2001). A purely spanwise onset gives zero lift.
    Strips whose span axis is +y keep the aircraft lift axis, also with body rates.
    """
    axis = np.cross(direction, span)
    norm = np.linalg.norm(axis, axis=-1, keepdims=True)
    axis = np.divide(axis, norm, out=np.zeros_like(axis), where=norm > 1e-12)
    planar = np.all(span == (0.0, 1.0, 0.0), axis=-1)
    return np.where(planar[:, None], lift_axis, axis)


def _strip_onset(condition: FlightCondition, points: np.ndarray, ref_point: np.ndarray) -> np.ndarray:
    """Return the onset velocity [m/s] at the strip quarter-chord *points* (m, 3) [m].

    The onset is the free stream plus the velocity of the body rates about
    *ref_point* [m] (:func:`ventorum.aero.system.rotation_velocity`), without
    the induced velocity: the onset of the lattice strip Cl.
    """
    u = float(condition.V_inf) * freestream_direction(condition.alpha, condition.beta)[None, :]
    rot = rotation_velocity(condition, points, ref_point)
    if rot is not None:
        u = u + rot
    return u


def _max_onset_speed(condition: FlightCondition, solver) -> float | None:
    """Return the largest onset speed [m/s] at the mesh nodes with body rates, else None.

    The onset is the free stream plus the body-rate velocity about the
    moment reference point, without the induced velocity. A half mesh also
    uses its mirror image, because a roll or yaw rate is not symmetric.
    """
    if not has_rates(condition):
        return None
    nodes = np.asarray(solver.mesh.nodes, dtype=float)
    if solver.mesh.half:
        nodes = np.vstack([nodes, nodes * np.array([1.0, -1.0, 1.0])])
    return float(np.max(np.linalg.norm(_strip_onset(condition, nodes, solver.ref_point), axis=1)))


def _strip_moment_points(solver):
    """Return panel area centroids [m] without round-off changes on parallelograms.

    A triangle or parallelogram has its area centroid at the collocation
    point. Keep the original bits there. Compare opposite edges within
    coordinate round-off to include translated and rotated panels.
    """
    corners = solver.body_verts
    scale = np.max(np.abs(corners), axis=(1, 2))
    tol = 8.0 * np.finfo(float).eps * scale
    opposite = (corners[:, 1] - corners[:, 0]) - (corners[:, 2] - corners[:, 3])
    parallelogram = np.max(np.abs(opposite), axis=1) <= tol
    triangle = np.all(corners[:, 2] == corners[:, 3], axis=1)
    return np.where((parallelogram | triangle)[:, None], solver.centroids,
                    solver._moment_points[:len(solver.areas)])


def _spanwise_results_batch(solver, panel_results, conditions, strip_maps, metadata):
    """Integrate all strips and conditions with one shared incidence matrix.

    Solver geometry is in m and m^2. Pressures are dimensionless. Return
    per-condition SpanwiseResult objects with their documented SI units.
    Quarter-chord arms are formed before reduction, as in the scalar path.
    """
    if not strip_maps:
        return [[] for _ in conditions]
    maps, quarter_chords, spans, surfaces = [], [], [], []
    for (right, left), meta in zip(strip_maps, metadata):
        first = len(maps)
        qc = meta["pos_mid"].copy()
        qc[:, 0] += 0.25 * meta["chord"]
        maps.extend(right)
        quarter_chords.extend(qc)
        span = _strip_span_axes(meta)
        spans.append(span)
        if left is not None:
            qc_left = qc[::-1].copy()
            qc_left[:, 1] *= -1
            maps.extend(left)
            quarter_chords.extend(qc_left)
            # The pitch axis is an axial vector. Reflection reverses x and z.
            spans.append(span[::-1] * [-1.0, 1.0, -1.0])
        surfaces.append((first, len(right), left is not None))
    spans = np.concatenate(spans)
    tilted = np.any(spans != (0.0, 1.0, 0.0))
    lengths = np.fromiter(map(len, maps), dtype=int)
    row = np.repeat(np.arange(len(maps)), lengths)
    col = np.concatenate([np.asarray(ids, dtype=int) for ids in maps])
    incidence = scipy.sparse.csr_matrix(
        (np.ones(len(col)), (row, col)), shape=(len(maps), len(solver.areas)),
    )
    owner = np.zeros(len(solver.areas), dtype=int)
    owner[col] = row
    quarter_chords = np.asarray(quarter_chords, dtype=float).reshape(-1, 3)
    arm = _strip_moment_points(solver) - quarter_chords[owner]
    out = [[] for _ in conditions]
    size = max(1, panel_solver_module._CONDITION_BATCH_BYTES // solver._condition_bytes())
    for start in range(0, len(conditions), size):
        chunk = conditions[start:start + size]
        _, speed, rho, lift_axis, drag_axis = _condition_arrays(chunk)
        q = 0.5 * rho * speed**2
        # Dynamic pressure of the strip Cl and Cm_section [Pa], one row per
        # condition: q_inf without body rates; with rates the local onset
        # (free stream and rotation, no induced velocity) at the strip
        # quarter-chord point, the rule of the lattice strips. Cd_i stays on
        # q_inf (a part of the total induced drag).
        q_strip = np.broadcast_to(q[:, None], (len(chunk), len(maps))).copy()
        direction = np.broadcast_to(drag_axis[:, None, :], (*q_strip.shape, 3)).copy() if tilted else None
        for i, c in enumerate(chunk):
            if has_rates(c):
                onset = _strip_onset(c, quarter_chords, solver.ref_point)
                u = np.linalg.norm(onset, axis=1)
                q_strip[i] = 0.5 * rho[i] * u**2
                if tilted:
                    direction[i] = onset / np.maximum(u[:, None], 1e-300)
        cp = np.array([r.cp for r in panel_results[start:start + size]])
        force = -cp[..., None] * solver.areas[:, None] * solver.normals * q[:, None, None]
        moment = np.cross(arm, force)

        def reduce_panels(values):
            flat = values.transpose(1, 0, 2).reshape(len(solver.areas), -1)
            return (incidence @ flat).reshape(len(maps), values.shape[0], 3).transpose(1, 0, 2)

        strip_force = reduce_panels(force)
        strip_moment = reduce_panels(moment)
        lift_axis = lift_axis[:, None, :]
        if tilted:
            lift_axis = _strip_lift_axes(spans, direction, lift_axis)
        lift = np.sum(strip_force * lift_axis, axis=-1)
        pitch = np.sum(strip_moment * spans, axis=-1) if tilted else strip_moment[..., 1]
        drag = np.sum(strip_force * drag_axis[:, None, :], axis=-1)
        for meta, (first, n, has_left) in zip(metadata, surfaces):
            stop = first + n * (2 if has_left else 1)
            ids = np.arange(first, stop)
            area, chord, width = meta["area"], meta["chord"], meta["width"]
            a0, alpha0 = meta["a0"], meta["alpha_L0"]
            y = meta["pos_mid"][:, 1]
            geometric = np.array([_strip_geometric_angle(c, meta, solver.ref_point) for c in chunk])
            if has_left:
                # The incidence rows are right then left. Public strips
                # are left tip to right tip.
                ids = np.concatenate([ids[n:], ids[:n]])
                area = np.concatenate([area[::-1], area])
                chord = np.concatenate([chord[::-1], chord])
                width = np.concatenate([width[::-1], width])
                a0 = np.concatenate([a0[::-1], a0])
                alpha0 = np.concatenate([alpha0[::-1], alpha0])
                y = np.concatenate([-y[::-1], y])
                geometric_left = np.array([_strip_geometric_angle(c, meta, solver.ref_point, left=True)
                                           for c in chunk])
                geometric = np.concatenate([geometric_left, geometric], axis=1)
            cl = lift[:, ids] / np.maximum(q_strip[:, ids] * area, 1e-300)
            cdi = drag[:, ids] / np.maximum(q[:, None] * area, 1e-300)
            cm = pitch[:, ids] / np.maximum(q_strip[:, ids] * area * chord, 1e-300)
            local = lift[:, ids] / np.maximum(width, 1e-300)
            gamma = local / np.maximum(rho * speed, 1e-300)[:, None]
            # 2 Gamma / (V_inf c) = local_lift / (q_inf c): the free-stream rule of the lattice.
            cl_ff = 2.0 * gamma / np.maximum(speed[:, None] * chord, 1e-300)
            effective = alpha0 + cl / np.maximum(a0, 1e-9)
            induced = geometric - effective
            arrays = dict(Cl=cl, Cd_i=cdi, Cm_section=cm, local_lift=local,
                          gamma=gamma, alpha_eff=effective, alpha_i=induced, Cl_freestream=cl_ff)
            if meta["is_symmetric"] and not has_left:
                arrays = {key: np.concatenate([a[:, ::-1], a], axis=1)
                          for key, a in arrays.items()}
                y = np.concatenate([-y[::-1], y])
                chord = np.concatenate([chord[::-1], chord])
            elif meta.get("mirror_y", False):
                # Strips run from the left tip to the root (y increasing), as
                # in the lattice and on the left half of a symmetric surface.
                arrays = {key: a[:, ::-1] for key, a in arrays.items()}
                y = y[::-1]
                chord = chord[::-1]
            for i in range(len(chunk)):
                out[start + i].append(SpanwiseResult(
                    y=y, chord=chord, surface_name=meta["name"],
                    **{key: a[i] for key, a in arrays.items()},
                ))
    return out


def _spanwise_reference(solver, p_res, cond, surface_strip_maps, surface_geom_meta):
    """Retain the scalar strip integration for parity tests (SI units)."""
    alpha, beta, v_inf = float(cond.alpha), float(cond.beta), float(cond.V_inf)
    q_inf = 0.5 * float(cond.rho) * v_inf**2
    rated = has_rates(cond)

    l_hat, d_hat = lift_direction(alpha), freestream_direction(alpha, beta)

    def section_data(points, span):
        """Return dynamic pressure [Pa] and lift directions [-] at the quarter chords [m]."""
        if not rated:
            return np.full(len(points), q_inf), _strip_lift_axes(span, d_hat, l_hat)
        onset = _strip_onset(cond, points, solver.ref_point)
        speed = np.linalg.norm(onset, axis=1)
        direction = onset / np.maximum(speed[:, None], 1e-300)
        return 0.5 * float(cond.rho) * speed**2, _strip_lift_axes(span, direction, l_hat)

    x_hat = np.array([1.0, 0.0, 0.0])
    # Evaluate forces on mesh panels
    # p_res.cp corresponds to solver.mesh panels (half mesh if use_half)
    cp_arr = p_res.cp
    areas = solver.areas
    normals = solver.normals
    centroids = _strip_moment_points(solver)

    # Panel pressure forces in geometry axes: dF = -Cp * q_inf * Area * n
    dF_panel = -cp_arr[:, None] * areas[:, None] * normals * q_inf

    # Build SpanwiseResult for each surface
    spanwise_list: list[SpanwiseResult] = []
    for s_idx, meta in enumerate(surface_geom_meta):
        r_map, l_map = surface_strip_maps[s_idx]
        n_sp = len(r_map)

        r_mid = meta["pos_mid"]
        r_chord = meta["chord"]
        r_width = meta["width"]
        r_area = meta["area"]

        # Right half strip forces and moments
        r_lift = np.empty(n_sp)
        r_drag = np.empty(n_sp)
        r_cm = np.empty(n_sp)
        r_qc = r_mid + 0.25 * r_chord[:, None] * x_hat[None, :]
        r_span = _strip_span_axes(meta)
        r_q, r_axis = section_data(r_qc, r_span)
        for j in range(n_sp):
            p_ids = r_map[j]
            fj = np.sum(dF_panel[p_ids], axis=0) if p_ids else np.zeros(3)
            r_lift[j] = float(np.dot(fj, r_axis[j]))
            r_drag[j] = float(np.dot(fj, d_hat))

            # Quarter-chord point
            qc_j = r_mid[j] + 0.25 * r_chord[j] * x_hat
            arm = centroids[p_ids] - qc_j[None, :] if p_ids else np.zeros((0, 3))
            mj = np.sum(np.cross(arm, dF_panel[p_ids]), axis=0) if p_ids else np.zeros(3)
            r_cm[j] = float(mj @ r_span[j]) / max(float(r_q[j]) * r_area[j] * r_chord[j], 1e-300)

        r_cl = r_lift / np.maximum(r_q * r_area, 1e-300)
        r_cdi = r_drag / np.maximum(q_inf * r_area, 1e-300)
        r_local_lift = r_lift / np.maximum(r_width, 1e-300)
        r_gamma = r_local_lift / max(float(cond.rho) * v_inf, 1e-300)
        r_alpha_eff = meta["alpha_L0"] + r_cl / np.maximum(meta["a0"], 1e-9)
        r_alpha_i = _strip_geometric_angle(cond, meta, solver.ref_point) - r_alpha_eff

        if meta["is_symmetric"]:
            if l_map is not None:
                # Direct integration on full mesh left strips
                l_lift = np.empty(n_sp)
                l_drag = np.empty(n_sp)
                l_cm = np.empty(n_sp)
                l_qc = r_qc[::-1] * np.array([1.0, -1.0, 1.0])
                l_span = r_span[::-1] * [-1.0, 1.0, -1.0]
                l_q, l_axis = section_data(l_qc, l_span)
                for k in range(n_sp):
                    p_ids = l_map[k]
                    j = n_sp - 1 - k
                    fk = np.sum(dF_panel[p_ids], axis=0) if p_ids else np.zeros(3)
                    l_lift[k] = float(np.dot(fk, l_axis[k]))
                    l_drag[k] = float(np.dot(fk, d_hat))

                    qc_k = np.array([r_mid[j, 0], -r_mid[j, 1], r_mid[j, 2]]) + 0.25 * r_chord[j] * x_hat
                    arm = centroids[p_ids] - qc_k[None, :] if p_ids else np.zeros((0, 3))
                    mk = np.sum(np.cross(arm, dF_panel[p_ids]), axis=0) if p_ids else np.zeros(3)
                    l_cm[k] = float(mk @ l_span[k]) / max(float(l_q[k]) * r_area[j] * r_chord[j], 1e-300)

                l_cl = l_lift / np.maximum(l_q * r_area[::-1], 1e-300)
                l_cdi = l_drag / np.maximum(q_inf * r_area[::-1], 1e-300)
                l_local_lift = l_lift / np.maximum(r_width[::-1], 1e-300)
                l_gamma = l_local_lift / max(float(cond.rho) * v_inf, 1e-300)
                l_alpha_eff = meta["alpha_L0"][::-1] + l_cl / np.maximum(meta["a0"][::-1], 1e-9)
                l_alpha_i = _strip_geometric_angle(cond, meta, solver.ref_point, left=True) - l_alpha_eff
            else:
                # Symmetric flow reflection on half mesh
                l_lift = r_lift[::-1]
                l_cl = r_cl[::-1]
                l_cdi = r_cdi[::-1]
                l_cm = r_cm[::-1]
                l_local_lift = r_local_lift[::-1]
                l_gamma = r_gamma[::-1]
                l_alpha_eff = r_alpha_eff[::-1]
                l_alpha_i = r_alpha_i[::-1]

            y_full = np.concatenate([-r_mid[::-1, 1], r_mid[:, 1]])
            chord_full = np.concatenate([r_chord[::-1], r_chord])
            cl_full = np.concatenate([l_cl, r_cl])
            cdi_full = np.concatenate([l_cdi, r_cdi])
            cm_full = np.concatenate([l_cm, r_cm])
            local_lift_full = np.concatenate([l_local_lift, r_local_lift])
            gamma_full = np.concatenate([l_gamma, r_gamma])
            alpha_eff_full = np.concatenate([l_alpha_eff, r_alpha_eff])
            alpha_i_full = np.concatenate([l_alpha_i, r_alpha_i])
        else:
            # A mirror_y surface runs from the left tip to the root (y increasing).
            order = slice(None, None, -1) if meta.get("mirror_y", False) else slice(None)
            y_full = r_mid[order, 1]
            chord_full = r_chord[order]
            cl_full = r_cl[order]
            cdi_full = r_cdi[order]
            cm_full = r_cm[order]
            local_lift_full = r_local_lift[order]
            gamma_full = r_gamma[order]
            alpha_eff_full = r_alpha_eff[order]
            alpha_i_full = r_alpha_i[order]

        spanwise_list.append(
            SpanwiseResult(
                y=y_full,
                gamma=gamma_full,
                Cl=cl_full,
                Cd_i=cdi_full,
                alpha_eff=alpha_eff_full,
                alpha_i=alpha_i_full,
                local_lift=local_lift_full,
                surface_name=meta["name"],
                chord=chord_full,
                Cm_section=cm_full,
                Cl_freestream=2.0 * gamma_full / np.maximum(v_inf * chord_full, 1e-300),
            )
        )

    return spanwise_list


def _check_surface_contact(mesh: PanelMesh, names: list[str]) -> None:
    """Refuse a panel mesh where two distinct closed surfaces touch.

    Each surface of a 3D panel model is one closed body. Two bodies that
    touch, or that pass through each other, make the influence matrix
    close to singular: a wing with winglets meshed as separate surfaces
    that touch the wing tip gives lift coefficients of the order of -1e3
    to -1e5, although each surface is watertight. The rule of
    :func:`ventorum.panel3d.mesh.check_contact` with
    :data:`ventorum.panel3d.mesh.CONTACT_GAP_FRACTION` finds such panels:
    a panel centroid or a panel node inside another surface, or a panel
    centroid nearer to another surface than ``CONTACT_GAP_FRACTION`` times
    the local panel size.

    Parameters
    ----------
    mesh : PanelMesh
        Combined mesh with one component index per surface.
    names : list of str
        Surface name of each component index.

    Raises
    ------
    ValueError
        If a panel of one surface touches or enters another surface. The
        message names the two surfaces.
    """
    contact = check_contact(mesh)
    if contact["n_contact_panels"] == 0:
        return
    a, b, n_hit, gap, _ = contact["contact_pairs"][0]
    raise ValueError(
        f"3D panel surfaces '{names[a]}' and '{names[b]}' touch or pass through each other: "
        f"{n_hit} panels of '{names[a]}' are inside '{names[b]}' or nearer to it than "
        f"{CONTACT_GAP_FRACTION:g} times the local panel size (smallest gap {gap:.3g} m). "
        "The 3D panel method does not support joined closed surfaces: each surface is one "
        "closed body. Leave a gap between the surfaces, or define them as one surface."
    )


def _check_self_intersection(mesh_stats: dict, names: list[str]) -> None:
    """Refuse a panel mesh where a closed surface passes through itself or its mirror image.

    The key ``n_self_intersections`` of
    :func:`ventorum.panel3d.mesh.check_mesh` counts the panel edges that
    cross a panel of the same surface (or of its mirror image in y = 0)
    with which they share no node. A symmetric wing with steep dihedral and
    ``scale_root_thickness=False`` can give such a mesh: stations near the
    root put the upper surface nodes past the plane of symmetry, so the two
    halves pass through each other. The fold test of neighbour station rows
    does not find this. The lift of such a mesh does not converge with the
    spanwise panel count.

    Parameters
    ----------
    mesh_stats : dict
        Output of :func:`ventorum.panel3d.mesh.check_mesh`.
    names : list of str
        Surface name of each component index.

    Raises
    ------
    ValueError
        If a surface intersects itself or its mirror image. The message
        names the surface.
    """
    n_x = int(mesh_stats.get("n_self_intersections", 0) or 0)
    if n_x == 0:
        return
    comps = list(mesh_stats.get("self_intersecting_components", []))
    shown = ", ".join(f"'{names[c]}'" for c in comps) if comps else "a surface"
    raise ValueError(
        f"3D panel surface {shown} intersects itself or its mirror image (plane of symmetry y = 0): "
        f"{n_x} panel edges cross panels of the same closed surface. The influence matrix of such a "
        "mesh is not valid and the loads can be wrong by orders of magnitude. Use "
        "panel_scale_root_thickness=True (scale_root_thickness=True, the default), or change the "
        "spanwise panel count or the dihedral."
    )


def _force_along_ground(totals: IntegratedResult, condition: FlightCondition, ground: GroundPlane | None) -> float:
    """Return the pressure force coefficient [-] of a body alone in the stream direction along the ground plane.

    The exact force of a closed body above a plane is normal to the plane,
    also when the stream is not parallel to the plane (momentum theorem: the
    disturbance has no flow through the plane, and its velocity along the
    plane has the integral zero). The force then has a part along the stream
    that is not an error of the solve. In free air, and above a plane that is
    parallel to the stream, the value is the pressure drag.

    Parameters
    ----------
    totals : IntegratedResult
        Force coefficients [-] of the body in wind axes.
    condition : FlightCondition
        Flight condition with the angles [rad].
    ground : GroundPlane or None
        Ground plane of the case. None is free air.

    Returns
    -------
    float
        The force coefficient on the reference area of *totals* [-].
    """
    drag = float(totals.CDi_nearfield)
    stream = freestream_direction(condition.alpha, condition.beta)
    through = 0.0 if ground is None else float(stream @ ground.normal)
    if abs(through) < 1e-12:
        return drag
    lift = lift_direction(condition.alpha)
    force = drag * stream + float(totals.CL) * lift + float(totals.CY) * np.cross(lift, stream)
    along = stream - through * np.asarray(ground.normal)
    return float(force @ along / np.linalg.norm(along))


def _body_mesh_reduction(body, n_rings: int, n_circ: int, half: bool,
                         circ_step: int | None = None) -> tuple[int, int, int] | None:
    """Return a reduced body mesh count under the body panel cap.

    Parameters
    ----------
    body : SlenderBody
        Body definition [m].
    n_rings, n_circ : int
        Current body mesh counts [-] (axial base intervals and
        circumferential panels of a full ring).
    half : bool
        True for a half body mesh.
    circ_step : int or None, optional
        The circumferential count is a multiple of this number [-]. None uses
        2 for a half mesh and 1 for a full mesh.

    Returns
    -------
    tuple of (int, int, int) or None
        Axial base intervals [-], circumferential panels of a full ring [-]
        and full body mesh panels [-] of a coarser mesh that fits the cap,
        or None when no count in the search fits.
    """
    from ventorum.panel3d import body_mesh as body_mesh_module

    # The hint stays at or above the smallest counts that the settings accept.
    min_rings = body_mesh_module.BODY_MIN_N_RINGS
    min_circ = body_mesh_module.BODY_MIN_N_CIRC
    step = circ_step if circ_step is not None else (2 if half else 1)
    for factor in (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.4, 0.3):
        rings = max(min_rings, int(round(n_rings * factor)))
        circ = max(min_circ, int(round(n_circ * factor)))
        circ = max(min_circ, circ - (circ % step))
        if rings == n_rings and circ == n_circ:
            continue
        try:
            mesh = body_mesh_module.mesh_body(body, n_rings=rings, n_circ=circ, half=half)
        except ValueError:
            continue
        panels = int(np.asarray(mesh.panels).shape[0])
        full = 2 * panels if half else panels
        if full <= PANEL3D_BODY_PANEL_CAP:
            return rings, circ, full
    return None


def _strip_data(surf: LiftingSurface, eta_e: np.ndarray, eta_mid: np.ndarray, root_pair: bool) -> dict:
    """Return the data of the strips of one surface for the strip loads.

    Parameters
    ----------
    surf : LiftingSurface
        Surface definition.
    eta_e, eta_mid : numpy.ndarray
        Span fractions [-] of the strip edges, shape (n + 1,), and of the
        strip control points, shape (n,).
    root_pair : bool
        True when the root is one half of a pair on the plane y = 0 (see
        :func:`ventorum.geometry.lattice.root_axis_pairs`).

    Returns
    -------
    dict
        Name and symmetry of the surface, and per strip the positions [m],
        chords [m], widths [m], areas [m^2], lift slopes [1/rad], zero-lift
        angles [rad], and unit chord directions and normals [-].
    """
    x_ref, y_ref, z_ref = surface_reference_line(surf, eta_mid)
    offset = np.asarray(surf.position, dtype=float).reshape(3)
    pos_mid = np.column_stack([x_ref, y_ref, z_ref]) + offset
    # A mirror_y surface is the mirror image (y -> -y) of its geometry,
    # position included (as its mesh): its strips lie at y < 0.
    mirrored = bool(getattr(surf, "mirror_y", False)) and not bool(surf.is_symmetric)
    if mirrored:
        pos_mid[:, 1] = -pos_mid[:, 1]

    fr = np.array([float(s.y_frac) for s in _sorted_sections(surf)])
    chords_def = np.array([float(s.chord) for s in _sorted_sections(surf)])
    strip_chords = np.interp(eta_mid, fr, chords_def)
    x_e, y_e, z_e = surface_reference_line(surf, eta_e)
    pos_e = np.column_stack([x_e, y_e, z_e]) + offset
    dl = pos_e[1:] - pos_e[:-1]
    strip_width = np.sqrt(dl[:, 1] ** 2 + dl[:, 2] ** 2)
    edge_ch = np.interp(eta_e, fr, chords_def)
    strip_area = 0.5 * (edge_ch[:-1] + edge_ch[1:]) * strip_width

    # The skin has extra stations at the sides of a deflected control.
    active = _active_controls(surf)
    if active:
        stations, _, _ = _transition_edge_lists(
            surf, eta_e, active, lambda e, f=fr, c=chords_def: float(np.interp(e, f, c)), CONTROL_TRANSITION,
        )
        edge_ch = np.interp(stations, fr, chords_def)

    # Linear airfoil properties for alpha_eff
    blender = _AirfoilBlender(_sorted_sections(surf))
    afs = [blender.at(float(e)) for e in eta_mid]
    props = [airfoil_linear_properties(af) for af in afs]
    a0 = np.array([p[0] for p in props], dtype=float)
    alpha_L0 = np.array([p[1] for p in props], dtype=float)

    edges = surface_edge_geometry(surf, eta_e, root_pair)
    cdir = edges["chord_dir"][:-1] + edges["chord_dir"][1:]
    cdir /= np.linalg.norm(cdir, axis=1)[:, None]
    span = np.diff(edges["qc"], axis=0)
    if np.all(span[:, 2] == 0.0):
        # On a planar wing each section lies at constant y. Sweep
        # moves the quarter chord but does not turn the pitch axis.
        span[:, 0] = 0.0
    normal = np.cross(cdir, span)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    qc_mid = 0.5 * (edges["qc"][:-1] + edges["qc"][1:])
    if mirrored:
        mirror = np.array([1.0, -1.0, 1.0])
        cdir, normal, qc_mid = cdir * mirror, normal * mirror, qc_mid * mirror

    return {
        "name": surf.name,
        "is_symmetric": bool(surf.is_symmetric),
        "mirror_y": mirrored,
        "pos_mid": pos_mid,
        "chord": strip_chords,
        "edge_chord": edge_ch,
        "width": strip_width,
        "area": strip_area,
        "a0": a0,
        "alpha_L0": alpha_L0,
        "chord_dir": cdir,
        "normal": normal,
        "qc_mid": qc_mid,
    }


def _body_mesh_entry(body, body_n_rings: int | None, body_n_circ: int | None, use_half: bool,
                     circ_step: int | None = None) -> tuple[PanelMesh, dict]:
    """Return the mesh of one body alone and its entry of the mesh statistics.

    Parameters
    ----------
    body : SlenderBody
        Body definition [m].
    body_n_rings, body_n_circ : int or None
        Body surface mesh counts [-]. None keeps the default counts.
    use_half : bool
        True for a half body mesh.
    circ_step : int or None, optional
        The panel count around the body of a suggested mesh is a multiple of
        this number [-]. None uses 2 for a half mesh and 1 for a full mesh.

    Returns
    -------
    tuple of (PanelMesh, dict)
        Body mesh and its entry (names, counts [-], axis [-] and largest
        section area [m^2]).

    Raises
    ------
    InputError
        If the full body mesh has more panels than the body cap. The message
        gives smaller counts.
    """
    from ventorum.panel3d.body_mesh import BODY_MIN_N_CIRC, BODY_MIN_N_RINGS, BODY_N_CIRC, BODY_N_RINGS

    body_kwargs = {}
    if body_n_rings is not None:
        body_kwargs["n_rings"] = int(body_n_rings)
    if body_n_circ is not None:
        body_kwargs["n_circ"] = int(body_n_circ)
    sub = mesh_body(body, half=use_half, **body_kwargs)
    sub_panels = int(np.asarray(sub.panels).shape[0])
    full_panels = 2 * sub_panels if use_half else sub_panels
    if full_panels > PANEL3D_BODY_PANEL_CAP:
        current_rings = BODY_N_RINGS if body_n_rings is None else int(body_n_rings)
        current_circ = BODY_N_CIRC if body_n_circ is None else int(body_n_circ)
        hint = _body_mesh_reduction(body, current_rings, current_circ, use_half, circ_step)
        if hint is None:
            suggestion = (
                "Reduce panel_body_n_rings or panel_body_n_circ (at least "
                f"{BODY_MIN_N_RINGS} and {BODY_MIN_N_CIRC}) so that the body mesh has at most "
                f"{PANEL3D_BODY_PANEL_CAP} panels, or use fewer body stations (each station is a ring)."
            )
        else:
            rings, circ, count = hint
            suggestion = (
                "Reduce panel_body_n_rings or panel_body_n_circ: "
                f"panel_body_n_rings={rings} and panel_body_n_circ={circ} gives {count} panels."
            )
        raise InputError(
            f"Body {body.name!r} mesh has {full_panels} panels, above the body cap of "
            f"{PANEL3D_BODY_PANEL_CAP} panels. {suggestion}"
        )
    node_station = np.asarray(sub.node_station, dtype=np.int64)
    # Each end disk closes with one fan of triangles (one per circumferential panel);
    # the base rings of a blunt end are quadrilaterals.
    sub_panels_array = np.asarray(sub.panels)
    base_count = int(np.sum((np.asarray(sub.kind) == "base")
                            & (sub_panels_array[:, 2] == sub_panels_array[:, 3])))
    base_rings = _base_rings_from_mesh(body, sub)
    if base_rings is None:
        base_rings = int(np.unique(node_station).size)
    nose_pointed, tail_pointed = _pointed_ends(body)
    _, body_axes = body._frame()
    info = {
        "name": body.name,
        "n_panels": int(full_panels),
        "n_panels_solved": sub_panels,
        "n_rings": int(base_rings),
        "n_circ": int(base_count if use_half else base_count // 2),
        # Ends that the mesh closes with a flat disk at the end section.
        "blunt_ends": [end for end, pointed in (("nose", nose_pointed), ("tail", tail_pointed))
                       if not pointed],
        # Unit vector of the body axis (nose to tail) in geometry axes [-].
        "axis": [float(value) for value in body_axes[:, 0]],
        # Largest section area [m^2]: the force scale of the pressure force check.
        "largest_section_area": float(np.pi / 4.0 * (body.length / body.fineness()) ** 2),
        # Corners at the stations: the body mesh rule and the pressure force check read them.
        **_body_corners(body, BODY_N_RINGS if body_n_rings is None else int(body_n_rings),
                        BODY_N_CIRC if body_n_circ is None else int(body_n_circ)),
    }
    if info["n_rings"] < BODY_N_RINGS or info["n_circ"] < BODY_N_CIRC:
        try:
            default_sub = mesh_body(body, half=use_half)
        except (InputError, ValueError):
            info["default_mesh_refused"] = True
        else:
            default_panels = int(np.asarray(default_sub.panels).shape[0])
            default_full = 2 * default_panels if use_half else default_panels
            if default_full > PANEL3D_BODY_PANEL_CAP:
                info["default_mesh_refused"] = True
    return sub, info


def _junction_count_hint(n_solved: int, n_chord: int, n_span: int, n_circ: int, use_half: bool) -> str:
    """Return the advice for a wing-body mesh above the total panel cap.

    The body has a ring at each chord station of the root section, so the
    chordwise count sets a part of the body panels too.

    Parameters
    ----------
    n_solved : int
        Solved panels of the mesh [-].
    n_chord, n_span, n_circ : int
        Chordwise panels per side, spanwise panels per exposed half wing and
        panels around the body [-].
    use_half : bool
        True for a half mesh.

    Returns
    -------
    str
        One or two sentences with counts that fit the cap.
    """
    if not use_half and n_solved // 2 <= PANEL3D_TOTAL_PANEL_CAP:
        return f"Use use_symmetry=True: the half mesh of this symmetric case has {n_solved // 2} solved panels."
    halves = 1 if use_half else 2

    def wing_part(chordwise: int, spanwise: int) -> int:
        """Return the panels of the wing and of the body beside the root chord."""
        return halves * chordwise * (2 * spanwise + 1 + n_circ // 2)

    rest = n_solved - wing_part(n_chord, n_span)
    for factor in (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.4, 0.3):
        chordwise, spanwise = max(2, int(n_chord * factor)), max(1, int(n_span * factor))
        count = rest + wing_part(chordwise, spanwise)
        if count <= PANEL3D_TOTAL_PANEL_CAP:
            return (
                f"Reduce n_panels and n_chord together, for example n_panels={spanwise} and n_chord={chordwise} "
                f"(about {count} solved panels). A smaller n_chord also removes body panels beside the root chord."
            )
    return "Reduce n_panels, n_chord, panel_body_n_rings and panel_body_n_circ."


def _build_junction_geometry(
    ac: Aircraft,
    settings: SolverSettings,
    section_coords: list[np.ndarray],
    n_chord: int,
    chord_spacing: str,
    use_half: bool,
    scale_root_thickness: bool,
    *,
    check_memory: bool,
    body_n_rings: int | None,
    body_n_circ: int | None,
) -> CachedGeometry:
    """Build the closed mesh of one wing that crosses one body, and the strip data of its exposed part.

    The wing is component 0 and the body is component 1, as in a mesh of
    separate components. The strips are those of the exposed wing: the first
    strip starts at the body side. The body panel cap counts the body alone
    at the same counts, because the rings at the root chord depend on the
    wing mesh. The total cap counts all solved panels.

    Parameters
    ----------
    ac : Aircraft
        Case geometry with one lifting surface and one body (see
        :func:`ventorum.panel3d.junction.check_junction`).
    section_coords : list of numpy.ndarray
        Unit-chord coordinates of each section of the wing [-].

    The other parameters are those of :func:`_build_geometry`.

    Returns
    -------
    CachedGeometry
        As :func:`_build_geometry`. The mesh statistics also have the entry
        ``junction`` with the data of the junction (see
        :func:`ventorum.panel3d.junction._junction_data`).

    Raises
    ------
    InputError
        If the mesher refuses the geometry or a count, or above a panel cap.
        The message of a cap gives smaller counts.
    """
    from ventorum.panel3d.body_mesh import BODY_N_CIRC, BODY_N_RINGS

    surf, body = ac.surfaces[0], ac.bodies[0]
    n_span = _surface_count(surf, settings, float(surf.semi_span))
    n_rings = BODY_N_RINGS if body_n_rings is None else int(body_n_rings)
    n_circ = BODY_N_CIRC if body_n_circ is None else int(body_n_circ)
    if check_memory:
        check_solve_memory((1 if use_half else 2) * (2 * n_span + 1) * n_chord, "panel3d", host_only=True)
    half, data = _build_wing_body(
        surf, section_coords, body, n_chord, n_span, chord_spacing, settings.spacing, n_rings, n_circ, "cosine",
        JUNCTION_RING_GROWTH,
    )
    _, info = _body_mesh_entry(body, n_rings, n_circ, use_half, circ_step=4)
    mesh = half if use_half else _mirror_wing_body(half)
    n_solved = int(len(mesh.panels))
    if n_solved > PANEL3D_TOTAL_PANEL_CAP:
        raise InputError(
            f"The mesh of surface {surf.name!r} on body {body.name!r} has {n_solved} solved panels, above the hard "
            f"cap of {PANEL3D_TOTAL_PANEL_CAP} panels. {_junction_count_hint(n_solved, n_chord, n_span, n_circ, use_half)}"
        )

    # The panels of the wing in the combined mesh, and their strips.
    component = np.asarray(mesh.component)
    wing = np.flatnonzero(component == 0)
    sub = dataclasses.replace(
        mesh, panels=mesh.panels[wing], component=component[wing], kind=np.asarray(mesh.kind)[wing],
        strip=mesh.strip[wing], chord_index=mesh.chord_index[wing], side=mesh.side[wing],
    )
    right, left = _surface_strip_maps(sub, surf, n_span, data["eta_e"], 0, use_half)
    strip_map = ([wing[ids].tolist() for ids in right],
                 None if left is None else [wing[ids].tolist() for ids in left])

    n_body = int(np.sum(component == 1))
    info.update(
        n_panels_alone=info["n_panels"], n_panels=2 * n_body if use_half else n_body, n_panels_solved=n_body,
        profile=str(body.profile), volume_error=float(data["body_volume"]) / float(body.volume()) - 1.0,
    )
    mesh_stats = _check_mesh(mesh, self_intersections=not scale_root_thickness)
    _check_self_intersection(mesh_stats, [surf.name, body.name])
    mesh_stats.update(
        body_meshes=[info], n_panels_total=n_solved, body_only=False, junction=_junction_data(surf, body, data),
        root_scale_warning=False, steep_root_dihedral=False, scale_root_thickness=bool(scale_root_thickness),
    )
    return CachedGeometry(
        mesh=mesh,
        strip_maps=[strip_map],
        geom_meta=[_strip_data(surf, data["eta_e"], data["eta_mid"], root_axis_pairs(ac)[0])],
        n_panels=n_solved,
        mesh_stats=mesh_stats,
    )


def _build_geometry(
    ac: Aircraft,
    settings: SolverSettings,
    section_coords_by_surface: list[list[np.ndarray]],
    n_chord: int,
    chord_spacing: str,
    use_half: bool,
    scale_root_thickness: bool,
    *,
    check_memory: bool = True,
    body_n_rings: int | None = None,
    body_n_circ: int | None = None,
    junction: tuple[int, int] | None = None,
) -> CachedGeometry:
    """Build the panel mesh, the strip maps and the strip data, and check the mesh.

    The data depend only on the geometry, the mesh settings and the half-mesh
    flag, so the solver cache keeps them with the solvers (see
    :mod:`ventorum.panel3d.cache`).

    Parameters
    ----------
    ac : Aircraft
        Case geometry.
    settings : SolverSettings
        Settings with the spanwise mesh fields (``n_panels``, ``spacing``,
        ``proportional_panels``, ``min_panels``).
    section_coords_by_surface : list of list of numpy.ndarray
        Unit-chord coordinates of each section of each surface [-].
    n_chord : int
        Chordwise panels per surface [-].
    chord_spacing : str
        Chordwise panel distribution ("cosine" or "uniform").
    use_half : bool
        True to mesh the right half only (symmetry plane y = 0).
    scale_root_thickness : bool
        Root-thickness scaling of the mesh (see
        :func:`ventorum.panel3d.mesh.mesh_lifting_surface`).
    check_memory : bool, optional
        True (default) checks the memory of the growing mesh. The CPU retry
        after a short device memory sets it False: the solve checks the host
        memory once after its dispatch.
    body_n_rings, body_n_circ : int or None, optional
        Body surface mesh counts [-]: axial base intervals and
        circumferential panels of a full ring. None (default) keeps the
        default counts of :func:`ventorum.panel3d.body_mesh.mesh_body`.
    junction : tuple of int or None, optional
        The surface and the body of a wing-body junction (the value of
        :func:`ventorum.bodies.check_body_support`): the wing and the body
        then get one closed mesh. None (default) meshes each component as its
        own closed surface.

    Returns
    -------
    CachedGeometry
        Mesh, strip maps, strip data (positions in m, chords, widths in m,
        areas in m^2, lift slopes in 1/rad, zero-lift angles in rad), the
        number of solved panels and the mesh statistics.

    Raises
    ------
    ValueError
        If two distinct closed surfaces touch or pass through each other
        (see :func:`_check_surface_contact`), or if a surface intersects
        itself or its mirror image (see :func:`_check_self_intersection`).

    Notes
    -----
    The self-intersection count of the mesh check runs only when
    *scale_root_thickness* is False. With the root thickness scaling no
    test mesh had a self-intersection, and the count is the most expensive
    part of the check. Without the count, the mesh statistics do not have
    the keys ``n_self_intersections`` and ``self_intersecting_components``.

    The mesh statistics also get ``steep_root_dihedral`` (True when the
    dihedral of the first panel row of a symmetric surface is
    ``ventorum.panel3d.mesh.STEEP_ROOT_DIHEDRAL_DEG`` or more) and
    ``scale_root_thickness``. The trust score reads them (see
    :func:`ventorum.core.trust.panel3d_mesh_checks`).
    """
    if junction is not None:
        return _build_junction_geometry(
            ac, settings, section_coords_by_surface[0], n_chord, chord_spacing, use_half, scale_root_thickness,
            check_memory=check_memory, body_n_rings=body_n_rings, body_n_circ=body_n_circ,
        )
    # 2. Build panel mesh and track strip-to-panel associations
    bodies = list(getattr(ac, "bodies", []) or ())
    node_parts = []
    panel_parts = []
    kind_parts = []
    comp_parts = []
    wake_parts = []
    n_nodes_total = 0
    n_panels_total = 0

    surface_strip_maps: list[tuple[list[list[int]], list[list[int]] | None]] = []
    surface_geom_meta: list[dict] = []
    sub_meshes: list[PanelMesh] = []

    ref_semi = max((s.semi_span for s in ac.surfaces), default=1.0)
    root_pairs = root_axis_pairs(ac)
    steep_root = False
    for s_idx, (surf, coords) in enumerate(zip(ac.surfaces, section_coords_by_surface)):
        if getattr(settings, "proportional_panels", False) and surf.n_panels is None:
            from ventorum.geometry.lattice import compute_surface_n_panels

            n_span = compute_surface_n_panels(
                surf,
                base_n_panels=settings.n_panels,
                reference_semi_span=ref_semi,
                min_panels=getattr(settings, "min_panels", 8),
            )
        else:
            n_span = surf.n_panels if surf.n_panels is not None else settings.n_panels

        # Check the basic mesh before allocating its nodes. Controls can
        # add stations and panels, so the solve also checks the final count.
        halves = 2 if surf.is_symmetric and not use_half else 1
        caps = halves if surf.is_symmetric else 2
        if check_memory:
            check_solve_memory(n_panels_total + (2 * halves * int(n_span) + caps) * n_chord, "panel3d",
                               host_only=True)
        sub = mesh_lifting_surface(
            surf,
            coords,
            n_chord=n_chord,
            chord_spacing=chord_spacing,
            tip="flat",
            half=use_half,
            n_span=n_span,
            spacing=settings.spacing,
            scale_root_thickness=scale_root_thickness,
        )

        spacing = resolve_spacing(surf.spacing if surf.spacing is not None else settings.spacing, surf, "vlm")
        eta_e, eta_mid = _surface_eta(surf, n_span, spacing)
        eta_e = np.asarray(eta_e, dtype=float)
        if _steep_root(surf, eta_e):
            steep_root = True

        surface_strip_maps.append(
            _surface_strip_maps(sub, surf, int(n_span), eta_e, n_panels_total, use_half)
        )

        # Geometry stations and properties for strip integration
        surface_geom_meta.append(_strip_data(surf, eta_e, eta_mid, root_pairs[s_idx]))

        sub_meshes.append(sub)
        node_parts.append(np.asarray(sub.nodes, dtype=float))
        panel_parts.append(np.asarray(sub.panels, dtype=int) + n_nodes_total)
        kind_parts.append(np.asarray(sub.kind))
        comp_parts.append(np.full(np.asarray(sub.panels).shape[0], s_idx, dtype=int))
        w = np.asarray(sub.wake_edges, dtype=int).copy()
        if w.size:
            w[:, 0:2] += n_panels_total
            w[:, 2:4] += n_nodes_total
        wake_parts.append(w.reshape(-1, 4))
        n_nodes_total += int(np.asarray(sub.nodes).shape[0])
        n_panels_total += int(np.asarray(sub.panels).shape[0])

    body_entries = []
    if bodies and use_half and body_n_circ is not None and int(body_n_circ) % 2:
        raise InputError(
            f"panel_body_n_circ={int(body_n_circ)} must be even for a half body mesh "
            "(use_symmetry with a symmetric body and flow). Use an even count, or "
            "use_symmetry=False for the full mesh."
        )

    for b_idx, body in enumerate(bodies):
        sub, info = _body_mesh_entry(body, body_n_rings, body_n_circ, use_half)
        sub_panels = int(info["n_panels_solved"])
        body_entries.append(info)
        node_parts.append(np.asarray(sub.nodes, dtype=float))
        panel_parts.append(np.asarray(sub.panels, dtype=int) + n_nodes_total)
        kind_parts.append(np.asarray(sub.kind))
        comp_parts.append(np.full(sub_panels, len(ac.surfaces) + b_idx, dtype=int))
        wake_parts.append(np.asarray(sub.wake_edges, dtype=int).reshape(-1, 4))
        n_nodes_total += int(np.asarray(sub.nodes).shape[0])
        n_panels_total += sub_panels
        sub_meshes.append(sub)

    if bodies and n_panels_total > PANEL3D_TOTAL_PANEL_CAP:
        raise InputError(
            f"The 3D panel configuration with bodies has {n_panels_total} solved panels, above the "
            f"hard cap of {PANEL3D_TOTAL_PANEL_CAP} panels. Reduce n_panels, n_chord or the body "
            "mesh size."
        )

    mesh = PanelMesh(
        nodes=np.vstack(node_parts),
        panels=np.vstack(panel_parts),
        component=np.concatenate(comp_parts),
        kind=np.concatenate(kind_parts),
        wake_edges=np.vstack(wake_parts).reshape(-1, 4),
        half=use_half,
        **_combined_metadata(sub_meshes),
    )

    # 3. Check mesh quality
    if bodies:
        all_names = [surf.name for surf in ac.surfaces] + [body.name for body in bodies]
        contact_info = _refuse_body_surface_contact(mesh, ac)
        if len(ac.surfaces) > 1:
            _check_surface_contact(mesh, all_names)
        mesh_stats = _check_mesh(mesh, self_intersections=not scale_root_thickness)
        _check_self_intersection(mesh_stats, all_names)
        # Enclosed volume of each body mesh against the exact body volume (the
        # graded body mesh rule of the trust score). A half mesh holds half the volume.
        component_volume = mesh_stats.get("component_volume", {})
        for b_idx, (body, info) in enumerate(zip(bodies, body_entries)):
            volume = float(component_volume.get(len(ac.surfaces) + b_idx, float("nan")))
            info["profile"] = str(body.profile)
            info["volume_error"] = (2.0 if use_half else 1.0) * volume / float(body.volume()) - 1.0
        mesh_stats["body_meshes"] = body_entries
        mesh_stats["n_panels_total"] = int(n_panels_total)
        mesh_stats["body_only"] = not ac.surfaces
        if ac.surfaces:
            mesh_stats["wing_body_gap_ratio"] = float(contact_info["min_surface_body_gap_ratio"])
    else:
        _check_surface_contact(mesh, [surf.name for surf in ac.surfaces])
        mesh_stats = _check_mesh(mesh, self_intersections=not scale_root_thickness)
        _check_self_intersection(mesh_stats, [surf.name for surf in ac.surfaces])
    mesh_stats["root_scale_warning"] = bool(getattr(mesh, "root_scale_warning", False))
    mesh_stats["steep_root_dihedral"] = bool(steep_root)
    mesh_stats["scale_root_thickness"] = bool(scale_root_thickness)
    return CachedGeometry(
        mesh=mesh,
        strip_maps=surface_strip_maps,
        geom_meta=surface_geom_meta,
        n_panels=n_panels_total,
        mesh_stats=mesh_stats,
    )


def _morino_section_solution(polygon, ground=None):
    """Solve a unit-chord polygon for the two unit onsets.

    The constant source/doublet Dirichlet method uses the two-dimensional
    logarithmic Green function and its normal derivative. The wake is a
    semi-infinite doublet sheet along +x (along the ground line with a
    ground). Its strength is the upper minus lower trailing-edge doublet.
    See Katz and Plotkin (2001), chapters 11 and 12, and Morino and Kuo
    (1974). Coordinates are in chord units in upper-TE, LE, lower-TE
    order. Two unit onsets share one factorization. An optional ground
    line has a unit normal and an offset in chord units. Equal-strength
    source and reflected doublet images impose zero normal velocity there
    (Katz and Plotkin, method of images).

    Returns
    -------
    tuple
        The lift coefficient [-] as a function of the onset angle [rad]
        from the chord, and coefficients [-] of
        Cm = c0 + cxx cos(alpha)^2 + cxz cos(alpha) sin(alpha)
        + czz sin(alpha)^2 about the clean quarter chord. With a ground,
        the onset of a physical solution is parallel to the ground line.
    """
    points = np.asarray(polygon, dtype=float)
    edges = np.diff(points, axis=0)
    length = np.linalg.norm(edges, axis=1)
    tangent = edges / length[:, None]
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]])
    center = 0.5 * (points[:-1] + points[1:])
    def matrices(vertices, tangents, normals):
        rel = center[:, None, :] - vertices[None, :-1, :]
        x = np.sum(rel * tangents, axis=-1)
        h = np.sum(rel * normals, axis=-1)
        ah = np.abs(h)

        def primitive(u):
            return 0.5 * u * np.log(np.maximum(u * u + h * h, 1e-300)) - u + ah * np.arctan2(u, ah)

        b = (primitive(x) - primitive(x - length)) / (2 * np.pi)
        c = -np.sign(h) * (np.arctan2(x, ah) - np.arctan2(x - length, ah)) / (2 * np.pi)
        return b, c

    def wake_column(origin, direction, wake_normal):
        relative = center - origin
        x, h = relative @ direction, relative @ wake_normal
        return -np.sign(h) * (np.arctan2(x, np.abs(h)) + np.pi / 2) / (2 * np.pi)

    b, c = matrices(points, tangent, normal)
    np.fill_diagonal(c, 0.5)
    direction = np.array([1.0, 0.0])
    if ground is not None:
        ng, offset = ground
        reflection = np.eye(2) - 2 * np.outer(ng, ng)
        image = points @ reflection + 2 * offset * ng
        bi, ci = matrices(image, tangent @ reflection, normal @ reflection)
        b += bi
        c += ci
        direction -= (direction @ ng) * ng
        direction /= np.linalg.norm(direction)
    wake_normal = np.array([-direction[1], direction[0]])
    wake = wake_column(points[0], direction, wake_normal)
    if ground is not None:
        wake += wake_column(image[0], direction @ reflection, wake_normal @ reflection)
    c[:, 0] += wake
    c[:, -1] -= wake
    mu = scipy.linalg.lu_solve(scipy.linalg.lu_factor(c), b @ normal)
    # Interior nodes use the linear interpolation of the two adjacent panel
    # values in arc length (inverse-distance weights of two points). In 2D
    # this is also the least-squares linear node value of the 3D panel
    # surface gradient: exact for a linear field. The trailing edge cuts the
    # upper/lower connection.
    node = (length[1:, None] * mu[:-1] + length[:-1, None] * mu[1:]) / (
        length[:-1] + length[1:]
    )[:, None]
    gradient = np.empty_like(mu)
    gradient[1:-1] = (node[1:] - node[:-1]) / length[1:-1, None]
    gradient[0] = (mu[1] - mu[0]) / np.dot(center[1] - center[0], tangent[0])
    gradient[-1] = (mu[-1] - mu[-2]) / np.dot(center[-1] - center[-2], tangent[-1])
    velocity = tangent - gradient

    def lift(angle):
        direction = np.array([np.cos(angle), np.sin(angle)])
        cp = 1 - (velocity @ direction)**2
        force = -np.sum(cp[:, None] * length[:, None] * normal, axis=0)
        return force @ np.array([-np.sin(angle), np.cos(angle)])

    def lift_slope(angle):
        # Exact derivative of lift(angle) for this factorization [1/rad].
        direction = np.array([np.cos(angle), np.sin(angle)])
        turn = np.array([-np.sin(angle), np.cos(angle)])
        along = velocity @ direction
        cp = 1 - along**2
        dcp = -2 * along * (velocity @ turn)
        force = -np.sum(cp[:, None] * length[:, None] * normal, axis=0)
        dforce = -np.sum(dcp[:, None] * length[:, None] * normal, axis=0)
        return dforce @ turn - force @ direction

    lift.slope = lift_slope

    # Positive pitch is z Fx - x Fz in the geometry x-z plane.
    arm = center - np.array([0.25, 0.0])
    weight = -length * (arm[:, 1] * normal[:, 0] - arm[:, 0] * normal[:, 1])
    moment = np.array([np.sum(weight), -np.sum(weight * velocity[:, 0]**2),
                       -2 * np.sum(weight * velocity[:, 0] * velocity[:, 1]),
                       -np.sum(weight * velocity[:, 1]**2)])
    return lift, moment


def _section_moment(moment, angle):
    """Return Cm [-] of a moment quadratic at the onset angle *angle* [rad]."""
    co, si = np.cos(angle), np.sin(angle)
    return moment[0] + moment[1] * co**2 + moment[2] * co * si + moment[3] * si**2


#: Half step [rad] of the central difference of the ground section line.
GROUND_SECTION_STEP = np.radians(0.5)

#: Half step [rad] of the central difference that gives the local slope of
#: the 2D ground pitch curve at the inverted effective angle.
GROUND_CURVE_STEP = 1e-5

#: Absolute tolerance [rad] of the bracketed root finder that inverts the
#: 2D section curves (the root is then at the round-off of the curve).
GROUND_CURVE_XTOL = 1e-15

#: Step tolerance [rad] and iteration limit [-] of the Newton root that gives
#: the zero-lift angle of :func:`_morino_section_line`.
SECTION_ZERO_TOL = 1e-14
SECTION_ZERO_MAX_ITER = 10


def _section_line_data(lift, moment):
    """Return the lift slope, zero-lift angle and moment quadratic of a 2D solution.

    Parameters
    ----------
    lift : callable
        Lift coefficient [-] as a function of the onset angle [rad].
    moment : numpy.ndarray
        Moment quadratic coefficients [-] about the clean quarter chord.

    Returns
    -------
    tuple
        Lift slope [1/rad], zero-lift angle [rad], and the moment
        coefficients.
    """
    slope_fn = getattr(lift, "slope", None)

    def deriv(angle: float) -> float:
        if callable(slope_fn):
            return float(slope_fn(angle))
        return float(
            (lift(angle + GROUND_CURVE_STEP) - lift(angle - GROUND_CURVE_STEP))
            / (2.0 * GROUND_CURVE_STEP)
        )

    cl0 = float(lift(0.0))
    slope = deriv(0.0)
    alpha0 = -cl0 / slope if slope != 0.0 else 0.0
    for _ in range(SECTION_ZERO_MAX_ITER):
        f_val = float(lift(alpha0))
        df_val = deriv(alpha0)
        if df_val == 0.0:
            break
        step = f_val / df_val
        alpha0 -= step
        if abs(step) <= SECTION_ZERO_TOL:
            break
    return float(slope), float(alpha0), moment


def _morino_section_line(polygon, ground=None):
    """Return the lift line and moment quadratic of a unit-chord polygon.

    The lift slope is the derivative of the lift curve at 0 deg from one
    factorization of :func:`_morino_section_solution` (the exact slope
    method of the lift callable when present, else a central difference
    with half step ``GROUND_CURVE_STEP`` [rad]). The zero-lift angle is
    the Newton root of that lift curve starting from ``-Cl(0) / slope``
    to a step tolerance of ``SECTION_ZERO_TOL`` [rad]. With a fixed ground
    line these onsets cross the ground unless the ground is parallel to
    the chord; :func:`_morino_section_ground_line` gives the reference of
    a section in ground effect.

    Returns
    -------
    tuple
        Lift slope [1/rad], zero-lift angle [rad], and coefficients [-]
        of Cm = c0 + cxx cos(alpha)^2 + cxz cos(alpha) sin(alpha)
        + czz sin(alpha)^2. The moment reference is the clean quarter chord.
    """
    return _section_line_data(*_morino_section_solution(polygon, ground))

#: Chordwise panels per side of the cut section of the converged inviscid
#: 2D reference of the viscous coupling [-]. With the second-order
#: linear-vortex method of Ventorum-2D, 128 panels per side give Cl within
#: 1e-4 of 256 panels per side (NACA 0012, free air and h/c 0.5, 10 deg;
#: ``tests/test_panel3d_v1_ground_reference.py`` checks this).
SECTION_REFERENCE_PANELS = 128

#: Knot spacing [rad] of the cubic Hermite interpolation of the converged
#: inviscid 2D reference of the viscous coupling.
SECTION_REFERENCE_STEP = np.radians(0.5)


def _section_attitude_height(ground):
    """Return the attitude [rad] and the quarter-chord height [chord] of a section ground line.

    Parameters
    ----------
    ground : tuple
        Unit ground normal, shape (2,), in the chord frame and offset
        [chord] of the ground line ``n . x = offset``.

    Returns
    -------
    tuple of float
        The attitude ``theta = atan2(-n_x, n_z)`` [rad] (the onset
        parallel to the ground, measured from the chord) and the height
        ``h`` [chord] of the quarter chord above the ground line.
    """
    normal, offset = ground
    normal = np.asarray(normal, dtype=float)
    attitude = float(np.arctan2(-normal[0], normal[1]))
    height = float(np.array([0.25, 0.0]) @ normal - offset)
    return attitude, height


def _morino_section_pitch(polygon, height, angle):
    """Return Cl and Cm [-] of a section pitched about its quarter chord in ground effect.

    The section pitches to the attitude *angle* [rad] about its quarter
    chord, which stays at the height *height* [chord] above the ground.
    The ground line and the onset are parallel at the angle *angle* from
    the chord (see :func:`_morino_section_ground_line`). One 2D Morino
    solve with images gives one point of the pitch curve ``Cl(alpha; h)``.
    """
    quarter = np.array([0.25, 0.0])
    tilted = np.array([-np.sin(angle), np.cos(angle)])
    lift, moment = _morino_section_solution(polygon, (tilted, float(quarter @ tilted) - height))
    return lift(angle), _section_moment(moment, angle)


class _SectionCurve:
    """Lift curve ``Cl(alpha)`` [-] of a 2D section and its inversion.

    A subclass gives :meth:`lift`, :meth:`slope` and :meth:`clearance`.
    :meth:`invert` finds the angle at which the section has a given lift
    with a bracketed root finder (Brent 1973) on the attached branch.
    """

    def clearance(self, angle):
        """Return the smallest height [chord] of the section above the ground (inf in free air)."""
        return np.inf

    def invert(self, cl, start, slope):
        """Return the angle with the lift *cl*, the local slope and a flag.

        Parameters
        ----------
        cl : float
            Section lift coefficient [-].
        start : float
            Start value [rad]: the inversion of the section line.
        slope : float
            Slope of the section line [1/rad] for the fallback at ground contact.

        Returns
        -------
        tuple
            The angle ``alpha`` [rad] with ``Cl(alpha) = cl``, the local
            slope ``dCl/dalpha`` [1/rad] there, and a flag. Follow the
            attached branch from zero incidence to the first extremum.
            Hold the angle at that extremum if the lift goes beyond it.
            If ground contact limits the range first, continue the last
            clear tangent. If the slope vanishes in the last interval
            before contact, continue from the peak with the slope of
            the section line. If the section touches the ground or the
            lift slope is not positive at zero incidence, return *start*,
            *slope* and the flag. The flag is True outside the branch.
        """
        import scipy.optimize

        limit = 0.5 * np.pi - 1e-6
        a0 = 0.0
        if self.clearance(a0) <= 0.0:
            # There is no clear origin for the attached branch.
            return float(start), float(slope), True
        f0 = self.lift(a0) - cl
        if f0 == 0.0:
            return a0, self.slope(a0), False
        if self.slope(a0) <= 0.0:
            # A lift slope at or below zero at zero incidence gives no
            # attached branch. Use the section line and set the flag.
            return float(start), float(slope), True
        direction = -np.sign(f0)
        # An expanding bracket can cross both roots at a peak. Check the
        # slope in small intervals before testing the lift at the far end.
        step = np.radians(5.0)
        while True:
            a1 = direction * min(abs(a0) + step, limit)
            edge = abs(a1) == limit
            # Leave room for the central difference on the pitch curve.
            ground_limit = self.clearance(a1 + direction * GROUND_CURVE_STEP) <= 0.0
            if ground_limit:
                contact = scipy.optimize.brentq(self.clearance, a0, a1 + direction * GROUND_CURVE_STEP,
                                                xtol=1e-13)
                a1 = contact - direction * (GROUND_CURVE_STEP + 1e-9)
                edge = True
            local = self.slope(a1)
            if local <= 0.0:
                a1 = scipy.optimize.brentq(self.slope, a0, a1, xtol=GROUND_CURVE_XTOL)
                excess = direction * (cl - self.lift(a1))
                rounding = 16 * np.finfo(float).eps * max(1.0, abs(cl))
                if excess >= -rounding:
                    if ground_limit and excess > rounding and slope > 0.0:
                        # A horizontal tangent has no inverse. Anchor the
                        # section-line continuation at the last peak.
                        return float(a1 + direction * excess / slope), float(slope), True
                    return float(a1), 0.0, bool(excess > rounding)
            f1 = self.lift(a1) - cl
            if np.sign(f1) != np.sign(f0):
                root = scipy.optimize.brentq(lambda a: self.lift(a) - cl, min(a0, a1), max(a0, a1),
                                             xtol=GROUND_CURVE_XTOL, rtol=4 * np.finfo(float).eps,
                                             maxiter=200)
                return float(root), self.slope(root), False
            if edge:
                return float(a1 - f1 / local), float(local), True
            a0, f0 = a1, f1


class _FreeSectionCurve(_SectionCurve):
    """Lift curve of a 2D section in free air (one 2D Morino factorization).

    The Morino solution of :func:`_morino_section_solution` gives the
    pressure lift at any onset angle [rad] from the chord, and its exact
    derivative.

    Parameters
    ----------
    polygon : numpy.ndarray
        Section coordinates in chord units, upper-TE, LE, lower-TE order.
    solution : tuple, optional
        An existing ``(lift, moment)`` of :func:`_morino_section_solution`
        for the same *polygon*. The call then reuses its factorization
        instead of solving again.
    """

    def __init__(self, polygon, solution=None):
        self.polygon = np.asarray(polygon, dtype=float)
        if solution is None:
            solution = _morino_section_solution(self.polygon)
        self._lift = solution[0]

    def lift(self, angle):
        """Return Cl [-] at the onset angle *angle* [rad]."""
        return float(self._lift(float(angle)))

    def slope(self, angle):
        """Return dCl/dalpha [1/rad] at *angle* [rad] (exact)."""
        return float(self._lift.slope(float(angle)))


class _ConvergedSectionCurve:
    """Converged inviscid 2D lift curve of a section (Ventorum-2D reference).

    The values come from :func:`ventorum.panel2d.solver.solve_inviscid`
    (linear-strength vortex panels, second order; Katz and Plotkin 2001),
    with the unit chord, the pivot and the moment reference at the quarter
    chord. In ground effect the section pitches about the quarter chord at
    the fixed height (the pitch curve of a polar with a height axis). The
    solves are at knots ``k * SECTION_REFERENCE_STEP`` [rad], when they
    are first needed, and a cubic Hermite interpolation with central
    difference knot slopes (Catmull-Rom) joins them: the curve and its
    derivative are continuous. Outside the knots at which the section
    clears the ground (by 0.01 chord) and at most 60 deg, the curve is the
    tangent continuation from the last interval.

    Parameters
    ----------
    polygon : numpy.ndarray
        Section coordinates in chord units, upper-TE, LE, lower-TE order.
    height : float or None
        Quarter-chord height above the ground [chord], or None in free air.
    """

    #: Smallest clearance [chord] and largest angle [rad] of a knot.
    MIN_CLEARANCE = 0.01
    MAX_ANGLE = np.radians(60.0)

    def __init__(self, polygon, height=None):
        self.polygon = np.asarray(polygon, dtype=float)
        self.height = None if height is None else float(height)
        self.step = float(SECTION_REFERENCE_STEP)
        self._knots = {}
        self._arm = self.polygon - np.array([0.25, 0.0])
        self._range = None

    def _valid(self, k):
        angle = k * self.step
        if abs(angle) > self.MAX_ANGLE:
            return False
        if self.height is None:
            return True
        tilted = np.array([-np.sin(angle), np.cos(angle)])
        return self.height + float(np.min(self._arm @ tilted)) > self.MIN_CLEARANCE

    def _knot(self, k):
        if k not in self._knots:
            from ventorum.panel2d.solver import solve_inviscid

            if self.height is None:
                # In free air the system matrix does not depend on the angle:
                # solve every valid knot from one LU factorization and a
                # linear combination of the two unit-onset solutions (Katz
                # and Plotkin 2001).
                half = int(np.floor(self.MAX_ANGLE / self.step))
                while self._valid(half + 1):
                    half += 1
                while half > 0 and not self._valid(half):
                    half -= 1
                ks = np.arange(-half, half + 1)
            else:
                # In ground effect each attitude has its own images and geometry.
                ks = np.array([k])
            angles = [np.degrees(int(j) * self.step) for j in ks]
            result = solve_inviscid(self.polygon, angles, height=self.height,
                                    pivot=(0.25, 0.0), chord_ref=1.0, moment_ref=(0.25, 0.0))
            values = np.ravel(np.asarray(result.Cl, dtype=float))
            for j, value in zip(ks, values):
                self._knots[int(j)] = float(value)
        return self._knots[k]

    def _intervals(self):
        """Return the first and last interval index with four valid knots."""
        if self._range is None:
            lo = 0
            while self._valid(lo - 1):
                lo -= 1
            hi = 0
            while self._valid(hi + 1):
                hi += 1
            if hi - lo < 3:
                raise ValueError("The section has fewer than four clear knots for its 2D reference curve.")
            self._range = (lo + 1, hi - 2)
        return self._range

    def _hermite(self, k, t):
        f0, f1, f2, f3 = (self._knot(k + i) for i in (-1, 0, 1, 2))
        m1, m2 = 0.5 * (f2 - f0), 0.5 * (f3 - f1)
        t2, t3 = t * t, t * t * t
        value = (2 * t3 - 3 * t2 + 1) * f1 + (t3 - 2 * t2 + t) * m1 + (-2 * t3 + 3 * t2) * f2 + (t3 - t2) * m2
        slope = ((6 * t2 - 6 * t) * f1 + (3 * t2 - 4 * t + 1) * m1 + (-6 * t2 + 6 * t) * f2
                 + (3 * t2 - 2 * t) * m2) / self.step
        return value, slope

    def evaluate(self, angle):
        """Return Cl [-] and dCl/dalpha [1/rad] of the reference at *angle* [rad]."""
        first, last = self._intervals()
        x = float(angle) / self.step
        k = int(np.floor(x))
        if k < first:
            value, slope = self._hermite(first, 0.0)
            return value + slope * (float(angle) - first * self.step), slope
        if k > last:
            value, slope = self._hermite(last, 1.0)
            return value + slope * (float(angle) - (last + 1) * self.step), slope
        return self._hermite(k, x - k)


class _GroundPitchCurve(_SectionCurve):
    """Pitch curve ``Cl(alpha; h)`` of a 2D section in ground effect and its inversion.

    The curve is the one that :func:`_morino_section_ground_line` makes
    its tangent from: the section pitches about its quarter chord at the
    fixed quarter-chord height ``h`` [chord], with the onset parallel to
    the ground. Each attitude needs one 2D Morino solve with images
    (Katz and Plotkin 2001, method of images). :meth:`invert` finds the
    attitude at which the section has a given lift with a bracketed root
    finder (Brent 1973) on the attached branch.

    Parameters
    ----------
    polygon : numpy.ndarray
        Section coordinates in chord units, upper-TE, LE, lower-TE order.
    height : float
        Quarter-chord height above the ground [chord].
    """

    def __init__(self, polygon, height):
        self.polygon = np.asarray(polygon, dtype=float)
        self.height = float(height)
        self._lift = {}
        # Each point p of the section is at the height
        # h + n(alpha) . (p - quarter), n(alpha) = (-sin(alpha), cos(alpha)).
        self._arm = self.polygon - np.array([0.25, 0.0])

    def clearance(self, angle):
        """Return the smallest height [chord] of the section above the ground at *angle* [rad]."""
        tilted = np.array([-np.sin(angle), np.cos(angle)])
        return float(self.height + np.min(self._arm @ tilted))

    def lift(self, angle):
        """Return Cl [-] of the pitch curve at the attitude *angle* [rad]."""
        angle = float(angle)
        if angle not in self._lift:
            self._lift[angle] = float(_morino_section_pitch(self.polygon, self.height, angle)[0])
        return self._lift[angle]

    def slope(self, angle):
        """Return dCl/dalpha [1/rad] of the pitch curve at *angle* [rad] (central difference)."""
        return (self.lift(angle + GROUND_CURVE_STEP) - self.lift(angle - GROUND_CURVE_STEP)) / (
            2.0 * GROUND_CURVE_STEP)


def _morino_section_ground_line(polygon, ground, step=GROUND_SECTION_STEP):
    """Return the lift line and moment quadratic of a section in ground effect.

    The ground line fixes the attitude of the section: the onset is
    parallel to the ground, at the angle ``theta = atan2(-n_x, n_z)`` [rad]
    from the chord, where ``n`` is the unit ground normal in the chord
    frame. The quarter-chord height ``h`` [chord] above the ground stays
    fixed. The section pitches about its quarter chord to the attitudes
    ``theta - step``, ``theta`` and ``theta + step``. Each attitude has its
    own ground line and an onset parallel to it, so each needs one
    factorization. This is the pitch curve ``Cl(alpha; h)`` of a 2D polar
    with a height axis. The line is its tangent at the attitude: the slope
    ``(Cl(theta + step) - Cl(theta - step)) / (2 step)`` and the zero-lift
    angle ``theta - Cl(theta) / slope``. The moment quadratic
    ``A + B cos(2 alpha) + C sin(2 alpha)`` goes through the three
    pitch-curve moments.

    Parameters
    ----------
    polygon : numpy.ndarray
        Section coordinates in chord units, upper-TE, LE, lower-TE order.
    ground : tuple
        Unit ground normal, shape (2,), and offset [chord] of the ground
        line ``n . x = offset``.
    step : float
        Half step of the central difference [rad].

    Returns
    -------
    tuple
        Lift slope [1/rad], zero-lift angle [rad], and the moment
        coefficients [-] as in :func:`_morino_section_line`.
    """
    attitude, height = _section_attitude_height(ground)
    angles = attitude + np.array([-step, 0.0, step])
    lifts, moments = [], []
    for angle in angles:
        lift, moment = _morino_section_pitch(polygon, height, angle)
        lifts.append(lift)
        moments.append(moment)
    slope = (lifts[2] - lifts[0]) / (2.0 * step)
    fit = np.linalg.solve(np.column_stack([np.ones(3), np.cos(2 * angles), np.sin(2 * angles)]),
                          np.asarray(moments))
    # A + B cos(2a) + C sin(2a) = A + B cos^2 + 2 C cos sin - B sin^2.
    moment = np.array([fit[0], fit[1], 2.0 * fit[2], -fit[1]])
    return float(slope), float(attitude - lifts[1] / slope), moment


def _content_key(arrays):
    """Return a content key of arrays.

    The key hashes the dtype, the shape and the bytes of every array. An
    in-place edit or a copy with other content gives another key, so a
    cache keyed by it cannot go stale.

    Parameters
    ----------
    arrays : iterable of numpy.ndarray
        Arrays that the cached result depends on.

    Returns
    -------
    bytes
        A 16-byte digest [-].
    """
    digest = hashlib.blake2b(digest_size=16)
    for array in arrays:
        a = np.ascontiguousarray(array)
        digest.update(str(a.dtype).encode())
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    return digest.digest()


def _polygon_cache_key(mesh, maps, lattice, strips, ground, with_images):
    """Return the content key of one section polygon extraction.

    Only the arrays that the extraction reads enter the key: the mesh
    arrays, the strip maps, the strip frames of the reporting strips, the
    ground plane and the image flags.
    """
    strips = np.asarray(strips, dtype=int)
    arrays = [
        mesh.nodes, mesh.panels, mesh.strip, mesh.side, mesh.chord_index, mesh.node_station,
        strips, lattice.qc_mid[strips], lattice.normal[strips], lattice.chord_dir[strips],
        lattice.le_left[strips], lattice.le_right[strips], lattice.chord[strips],
    ]
    arrays.extend(np.asarray(ids, dtype=int) for ids in maps)
    if ground is not None:
        arrays.extend([np.asarray(ground.normal, dtype=float), np.array([float(ground.offset)])])
    if with_images is not None:
        arrays.append(np.asarray(with_images, dtype=bool))
    return _content_key(arrays)


def _sorted_along(points, direction):
    """Return point pairs sorted by their projection on *direction*.

    Parameters
    ----------
    points : numpy.ndarray
        Point pairs [m], shape (n, 2, 3).
    direction : numpy.ndarray
        Direction [-], shape (3,).

    Returns
    -------
    numpy.ndarray
        The pairs with the smaller projection first, shape (n, 2, 3).
    """
    projection = points @ direction
    swap = projection[:, 1] < projection[:, 0]
    return np.where(swap[:, None, None], points[:, ::-1], points)


def _section_chain_direct(mesh, panels, target, axis, chord_direction):
    """Return the chain points of one side with the direct per-panel loop."""
    chain = []
    for pid in panels:
        vertices = mesh.panels[pid]
        stations = mesh.node_station[vertices]
        segments = []
        for station in np.unique(stations):
            p = mesh.nodes[vertices[stations == station]]
            p = p[np.argsort(p @ chord_direction)]
            segments.append(p)
        mids = np.mean(segments, axis=1)
        fraction = np.dot(target - mids[0], axis) / np.dot(mids[1] - mids[0], axis)
        segment = segments[0] + fraction * (segments[1] - segments[0])
        chain.append(segment[0])
    chain.append(segment[-1])
    return np.asarray(chain)


def _section_chain(mesh, panels, target, axis, chord_direction):
    """Return the chain points of one side of a reporting strip.

    Each chordwise panel gives the two points of the section plane: the
    linear interpolation between the midpoints of its two spanwise node
    pairs at the target span position.

    Parameters
    ----------
    mesh : PanelMesh
        Mesh of the surface.
    panels : numpy.ndarray
        Panel indices of one side of the selected strip row, in chord
        order [-].
    target : numpy.ndarray
        Midspan point [m] of the reporting strip.
    axis : numpy.ndarray
        Span axis [-] of the reporting strip (unit vector).
    chord_direction : numpy.ndarray
        Chord direction of the reporting strip in geometry axes [-].

    Returns
    -------
    numpy.ndarray
        The first section point of each panel and the last one of the last
        panel [m], shape (len(panels) + 1, 3).
    """
    vertices = mesh.panels[panels]
    stations = mesh.node_station[vertices]
    order = np.argsort(stations, axis=1)
    ordered = np.take_along_axis(stations, order, axis=1)
    regular = (
        (ordered[:, 0] == ordered[:, 1])
        & (ordered[:, 2] == ordered[:, 3])
        & (ordered[:, 1] != ordered[:, 2])
    )
    if not np.all(regular):
        # Degenerate panels keep the direct path.
        return _section_chain_direct(mesh, panels, target, axis, chord_direction)
    first = np.take_along_axis(vertices, order[:, :2], axis=1)
    second = np.take_along_axis(vertices, order[:, 2:], axis=1)
    segment0 = _sorted_along(mesh.nodes[first], chord_direction)
    segment1 = _sorted_along(mesh.nodes[second], chord_direction)
    mid0 = (segment0[:, 0] + segment0[:, 1]) / 2.0
    mid1 = (segment1[:, 0] + segment1[:, 1]) / 2.0
    fraction = ((target - mid0) @ axis) / ((mid1 - mid0) @ axis)
    segment = segment0 + fraction[:, None, None] * (segment1 - segment0)
    return np.vstack([segment[:, 0], segment[-1, -1]])


def _panel_section_polygons(mesh, maps, lattice, strips, ground=None, with_images=None, cache=None):
    """Return the midspan section polygon and the section ground line of reporting strips.

    Panel metadata selects the upper and lower chordwise segments. The
    intersection with the reporting section plane gives its polygon.
    Coordinates are projected into the clean section frame and divided by
    chord [m]. A strip with images has the ground line of its section
    plane (unit normal and offset [chord]); the other strips have None.

    Parameters
    ----------
    mesh : PanelMesh
        Mesh of the surface.
    maps : list of numpy.ndarray
        Panel indices of each reporting strip.
    lattice : VortexLattice
        Lattice that holds the strip frames.
    strips : numpy.ndarray
        Lattice strip index of each map.
    ground : GroundPlane, optional
        Ground plane.
    with_images : numpy.ndarray, optional
        True for each strip that has an image in the ground.
    cache : dict, optional
        Cache of the results, keyed by the content of every input array.
        An edited input misses the cache. The cached arrays are read-only.

    Returns
    -------
    list of tuple
        The section coordinates [chord] and the section ground line
        (unit normal, offset [chord]) or None of each strip.
    """
    key = None
    if cache is not None:
        key = _polygon_cache_key(mesh, maps, lattice, strips, ground, with_images)
        hit = cache.get(key)
        if hit is not None:
            return list(hit)
    out = []
    for index, (ids, strip) in enumerate(zip(maps, strips)):
        ids = np.asarray(ids, dtype=int)
        skin = ids[np.asarray(mesh.side)[ids] != 0]
        rows = np.unique(np.asarray(mesh.strip)[skin])
        target = lattice.qc_mid[strip]
        axis = np.cross(lattice.normal[strip], lattice.chord_dir[strip])
        distances = []
        for row in rows:
            vertices = mesh.nodes[mesh.panels[skin[mesh.strip[skin] == row]]]
            span = (vertices - target) @ axis
            distances.append(max(float(np.min(span)), -float(np.max(span)), 0.0))
        row = rows[np.argmin(distances)]
        skin = skin[mesh.strip[skin] == row]
        chains = []
        chord_direction = lattice.chord_dir[strip]
        for side in (1, -1):
            panels = skin[mesh.side[skin] == side]
            panels = panels[np.argsort(mesh.chord_index[panels])]
            chains.append(_section_chain(mesh, panels, target, axis, chord_direction))
        polygon = np.vstack([chains[0][::-1], chains[1][1:]])
        origin = 0.5 * (lattice.le_left[strip] + lattice.le_right[strip])
        relative = (polygon - origin) / lattice.chord[strip]
        coords = np.column_stack([relative @ lattice.chord_dir[strip], relative @ lattice.normal[strip]])
        section_ground = None
        if ground is not None and with_images[index]:
            ng = np.array([ground.normal @ lattice.chord_dir[strip], ground.normal @ lattice.normal[strip]])
            norm = np.linalg.norm(ng)
            if norm < 1e-12:
                raise ValueError("The ground plane has no normal in this 2D section plane.")
            offset = (ground.offset - ground.normal @ origin) / (lattice.chord[strip] * norm)
            section_ground = ng / norm, offset
        out.append((coords, section_ground))
    if cache is not None:
        for coords, section_ground in out:
            coords.setflags(write=False)
            if section_ground is not None:
                section_ground[0].setflags(write=False)
        cache[key] = tuple(out)
    return out


def _panel_section_lines(mesh, maps, lattice, strips, ground=None, with_images=None, curves=False,
                         cache=None, polar_lines=None):
    """Solve the actual midspan section polygons of reporting strips in 2D.

    The polygons come from :func:`_panel_section_polygons`. A strip with
    images uses the ground line of its section plane. Its line is the
    tangent of the pitch curve at the attitude of the strip (onset
    parallel to the ground, see :func:`_morino_section_ground_line`).
    Return slopes [1/rad], zero-lift angles [rad], and moment quadratics [-].
    With *curves* True, also return a list with the lift curve of each
    strip: the pitch curve (:class:`_GroundPitchCurve`) of a strip with
    images, the free-air curve (:class:`_FreeSectionCurve`) of the other
    strips. Strips with the same polygon bytes and ground line share one
    curve; the slopes and the moments are shared when the polygons agree
    to 12 decimals.
    The optional *cache* is the polygon cache of
    :func:`_panel_section_polygons`.
    A strip with a row in *polar_lines* has the ground line of its polar
    (:func:`ventorum.viscous.alpha_correction._polar_ground_lines`).
    """
    slopes, zeros, moments, pitch_curves = [], [], [], []
    memo = {}
    curve_memo = {}
    solution_memo = {}
    polygons = _panel_section_polygons(mesh, maps, lattice, strips, ground, with_images, cache=cache)
    for index, (coords, section_ground) in enumerate(polygons):
        if polar_lines is not None and np.isfinite(polar_lines[index, 2]):
            line_normal = polar_lines[index, :2].copy()
            section_ground = line_normal, 0.25 * line_normal[0] - polar_lines[index, 2]
        # The base memo shares the slopes and the moments of sections that
        # agree to 12 decimals.
        key = (np.round(coords, 12).tobytes(), None if section_ground is None
               else tuple(np.round(np.r_[section_ground[0], section_ground[1]], 12)))
        # A lift curve belongs to the exact section geometry.
        exact = (coords.tobytes(), None if section_ground is None
                 else (section_ground[0].tobytes(), section_ground[1]))
        if key not in memo:
            if section_ground is None:
                solution = _morino_section_solution(coords)
                solution_memo[exact] = solution
                memo[key] = _section_line_data(*solution)
            else:
                memo[key] = _morino_section_ground_line(coords, section_ground)
        a, a0, cm = memo[key]
        slopes.append(a)
        zeros.append(a0)
        moments.append(cm)
        if curves:
            if exact not in curve_memo:
                if section_ground is None:
                    solution = solution_memo.get(exact)
                    if solution is None:
                        # The rounded key shared another polygon's solution.
                        solution = _morino_section_solution(coords)
                        solution_memo[exact] = solution
                    curve_memo[exact] = _FreeSectionCurve(coords, solution)
                else:
                    curve_memo[exact] = _GroundPitchCurve(
                        coords, _section_attitude_height(section_ground)[1])
            pitch_curves.append(curve_memo[exact])
    if curves:
        return np.asarray(slopes), np.asarray(zeros), np.asarray(moments), pitch_curves
    return np.asarray(slopes), np.asarray(zeros), np.asarray(moments)


class PanelMethodSolver(BaseSolver):
    """Inviscid three-dimensional potential flow panel solver.

    Follows the BaseSolver interface for full integration with Aircraft,
    FlightCondition, SolverSettings, and SolverResult.
    """

    name: str = "panel3d"

    def _resolve_backend(
        self,
        settings: SolverSettings,
        n_panels: int = 0,
        n_configs: int = 1,
        in_ground: bool = False,
    ) -> tuple[str, str, str, str]:
        """Resolve the backend, device, precision and reason of one solve.

        Parameters
        ----------
        settings : SolverSettings
            Settings with ``panel_backend``.
        n_panels : int, default=0
            Number of solved panels [-].
        n_configs : int, default=1
            Number of systems to factorize (configurations) [-].
        in_ground : bool, default=False
            True when a condition is in ground effect.

        Returns
        -------
        tuple of str
            (backend, device, precision, reason): backend "numpy", "numba"
            or "gpu"; device "cpu" or "gpu"; precision "float32" or
            "float64"; one sentence that gives the reason.
        """
        choice = _option(settings, "panel_backend", "auto", _BACKEND_OPTIONS)
        if choice in ("numpy", "numba"):
            return choice, "cpu", "float64", f"panel_backend setting is {choice}"
        if choice == "tenuon":
            from ventorum.utils import tenuon as _tp
            from ventorum.utils import tenuon_parity as _tup

            if not _tp.available():
                raise ValueError("The tenuon panel backend needs the tenuon package.")
            _tup.ensure_parity()
            return "tenuon", "cpu", "float64", "panel_backend setting is tenuon"
        if choice == "gpu":
            return "gpu", "gpu", gpu.get_precision(), "panel_backend setting is gpu"
        cpu_backend, cpu_note = _auto_cpu_backend()
        if gpu.get_device() == "cpu":
            return cpu_backend, "cpu", "float64", gpu._REASON_DEVICE_CPU + cpu_note
        from ventorum.utils.parallel import _local as _par_local

        if gpu.get_device() == "auto" and getattr(_par_local, "worker_threads", None) is not None:
            # A worker thread keeps its own Numba thread count (set when the
            # worker starts), so the compiled kernels use the share of that worker.
            return cpu_backend, "cpu", "float64", "called inside a CPU worker thread" + cpu_note
        n = int(n_panels)
        # Each ground configuration needs its own assembly and factorization.
        # Count it once, as in the cold single-configuration panel cost model.
        work = float(max(n_configs, 1)) * n * n
        use, reason = gpu.use_gpu(work, "panel3d", max(int(n_configs), 1), n, return_reason=True)
        if use:
            return "gpu", "gpu", gpu.get_precision(), reason
        return cpu_backend, "cpu", "float64", reason + cpu_note

    def solve(
        self,
        aircraft: Aircraft | LiftingSurface,
        condition: FlightCondition | Sequence[FlightCondition],
        settings: SolverSettings,
        *,
        ground: GroundPlane | None = None,
        ref_point: np.ndarray | None = None,
        _force_cpu: bool = False,
        _fallback_reason: str | None = None,
    ) -> SolverResult | list[SolverResult]:
        """Solve one flight condition or a sequence of conditions.

        Parameters
        ----------
        aircraft : Aircraft or LiftingSurface
            Geometry definition.
        condition : FlightCondition or sequence of FlightCondition
            Operating free-stream condition(s).
        settings : SolverSettings
            Discretization and solution settings. The chordwise count
            must be at least 2. The count
            ``n_chord`` [-] (40 when None) also goes to the trust score:
            it sets the chordwise rule of
            :func:`ventorum.core.trust.panel3d_mesh_checks` and, in ground
            effect, the rule for chordwise panels longer than the gap.
            The wake length [m] must be at least half the span of the
            main surface. A length below two spans gives a trust note.
        ground : GroundPlane or None, optional
            Ground plane of all conditions (normal and offset in m). If
            None, ``condition.h`` sets the ground, as for the vortex
            lattice.
        ref_point : numpy.ndarray or None, optional
            Moment reference point [m].

        Returns
        -------
        SolverResult or list of SolverResult
            ``details["cp"]`` holds the panel pressure coefficients of the
            solved mesh. The keys ``device`` and ``precision`` in ``details``
            give the values from ``details["dispatch"]``. This record gives the backend, device,
            precision, the factorizations of this call
            (``factorization_count``) and whether the call used a cached
            solver (``cached_solver``). On the float32 GPU path,
            ``details["dispatch"]["float64_relative_residuals"]`` gives
            ``||b - A64 x|| / ||b||`` [-] per unit onset index (0 to 5
            for u, v, w, p, q, r): the float32 unit solutions against the
            float64 system matrix. The product uses the float64 blocks
            that the assembly kept during the call when they fit in the
            free device memory, else one more pass of the doublet kernel,
            block by block. The
            dict is empty on the other paths. A value above 1e-4 (or not
            finite) gives a trust warning (``FLOAT32_RESIDUAL_WARNING`` of
            :mod:`ventorum.core.trust`).
            ``details["panel"]`` holds the panel options used (Kutta option,
            chordwise spacing and count, wake length in m, half mesh,
            root-thickness scaling, trailing-edge closure, control side
            edges and fold guard of the mesh). With the solver cache
            the arrays of ``details["mesh"]`` are read-only when a cached
            solver uses that mesh; the other arrays belong to the call.

        Notes
        -----
        Mesh error estimate. ``settings.panel_estimate_mesh_error=True``
        runs a panel mesh convergence study for each condition: a
        chordwise and a spanwise refinement of three levels each (ratio
        1.5, the given mesh first), each with a Richardson extrapolation,
        added with a separable error model (the error estimate of the
        given mesh is the sum of the two directional estimates; see
        :mod:`ventorum.panel3d.convergence`). The study adds the error
        estimate of the given mesh to the trust warnings and stores the
        report in ``details["mesh_convergence"]``. It solves five meshes;
        the dense LU work grows with the cube of the panel count, so the
        study costs about ``1 + 2 (1.5**3 + 1.5**6)`` (about 30) times one
        base solve. It is off by default.
        """
        ac = as_aircraft(aircraft)
        has_bodies = bool(ac.bodies)
        body_only = has_bodies and not ac.surfaces
        if body_only:
            from ventorum.bodies import validate_body

            for body in ac.bodies:
                validate_body(body)
        else:
            validate_aircraft(ac)
        junction = None
        if has_bodies:
            from ventorum.bodies import check_body_support

            junction = check_body_support(ac, self.name)
            if ac.surfaces:
                # A blunt end has attached potential flow while a real flow
                # separates there (at a base: no base drag and no base lift;
                # at a flat nose: no separation bubble), and the end changes
                # the configuration moment: refused with a wing until a
                # separation model of the end exists (owner rule).
                for body in ac.bodies:
                    nose_pointed, tail_pointed = _pointed_ends(body)
                    if not (nose_pointed and tail_pointed):
                        ends = " and ".join(end for end, pointed in (("nose", nose_pointed), ("tail", tail_pointed))
                                            if not pointed)
                        reasons = []
                        if not nose_pointed:
                            reasons.append(
                                "a separation model of a flat nose exists: attached potential flow does not "
                                "separate at the sharp rim of a flat nose, while a real flow separates at the "
                                "sharp rim and reattaches on the body side behind it"
                            )
                        if not tail_pointed:
                            reasons.append(
                                "a base-separation model exists: attached potential flow gives no base drag "
                                "and no base lift, and a real base separates"
                            )
                        raise InputError(
                            f"Body {body.name!r} has a blunt {ends} (a flat end disk). The 3D panel method "
                            "refuses a body with a blunt end together with a lifting surface until "
                            + "; and until ".join(reasons)
                            + ". Use a pointed or rounded end, or solve the body alone."
                        )
        _validate_solver_settings(settings, panel_surfaces=ac.surfaces)
        is_single = isinstance(condition, FlightCondition)
        cond_list: list[FlightCondition] = [condition] if is_single else list(condition)
        for cond in cond_list:
            check_flight_condition_values(cond)
        if any(getattr(c, "mach", None) is not None and float(c.mach) > 0.0 for c in cond_list):
            raise ValidityError(
                "The 3D panel method does not support compressibility (mach > 0): it has no "
                "Prandtl-Glauert correction. Use solver='vlm' for a compressible case, or mach=None."
            )
        if junction is not None:
            # Refuse before the mesh. PanelSolver refuses the same conditions.
            if getattr(self, "_viscous_coupling", None) is not None:
                raise _junction_refusal("The viscous coupling")
            for cond in cond_list:
                _check_junction_condition(cond, ground)

        for surf in ac.surfaces:
            check_symmetric_root_on_plane(surf)
            _check_no_node_displacements(surf)
        if body_only:
            fallback = _body_auto_reference_values(ac.bodies)
            auto = {
                "S_ref": ac.S_ref if ac.S_ref is not None else fallback["S_ref"],
                "b_ref": ac.b_ref if ac.b_ref is not None else fallback["b_ref"],
                "c_ref": ac.c_ref if ac.c_ref is not None else fallback["c_ref"],
            }
            for key, value in auto.items():
                if not (math.isfinite(float(value)) and float(value) > 0.0):
                    raise InputError(f"Aircraft '{ac.name}': {key} must be a positive finite value for a body-only aircraft.")
        else:
            auto = ac._auto_reference_values()
        ac.compute_reference_values(auto=auto)
        main_ar = auto["b_ref"] ** 2 / auto["S_ref"]

        s_ref = ac.S_ref
        b_ref = ac.b_ref
        c_ref = ac.c_ref
        if ref_point is None:
            rp = ac.moment_reference()
        else:
            rp = _check_array("ref_point [m]", ref_point, (3,))
            for k, comp in enumerate(rp):
                _check_length(f"ref_point[{k}]", comp)

        kutta = _option(settings, "panel_kutta", "morino", _KUTTA_OPTIONS)
        ground_solver = _option(settings, "panel_ground_solver", "auto", ("auto", "direct", "krylov"))
        chord_spacing = _option(settings, "panel_chord_spacing", "cosine", _CHORD_SPACINGS)
        body_n_rings = getattr(settings, "panel_body_n_rings", None)
        body_n_circ = getattr(settings, "panel_body_n_circ", None)
        if body_n_rings is not None:
            body_n_rings = int(body_n_rings)
        if body_n_circ is not None:
            body_n_circ = int(body_n_circ)
        wake_length = getattr(settings, "panel_wake_length", None)
        if wake_length is not None:
            wake_length = float(wake_length)
            if not np.isfinite(wake_length) or wake_length <= 0.0:
                raise ValueError(f"settings.panel_wake_length={wake_length} must be positive.")
        n_chord = int(settings.n_chord) if getattr(settings, "n_chord", None) is not None else _DEFAULT_N_CHORD
        use_sym_setting = bool(getattr(settings, "use_symmetry", True))
        estimate_mesh_error = bool(getattr(settings, "panel_estimate_mesh_error", False))
        scale_root_thickness = bool(getattr(settings, "panel_scale_root_thickness", True))

        grounds = [_ground_of(c, ground, rp) for c in cond_list]
        body_ground_gaps: dict[tuple, list[tuple[str, float]]] = {}
        if has_bodies:
            from types import SimpleNamespace

            from ventorum.bodies.clearance import probe_gap

            for gnd in grounds:
                if gnd is None:
                    continue
                gkey = (tuple(gnd.normal), gnd.offset)
                if gkey in body_ground_gaps:
                    continue
                gaps = []
                for body in ac.bodies:
                    probe = SimpleNamespace(geom_cache={"probe_bodies": (body.clone(),)})
                    gap = float(probe_gap(probe, gnd, float("inf")))
                    if not (math.isfinite(gap) and gap > 0.0):
                        advice = "" if junction is None else f" {_JUNCTION_STRIKE_ADVICE}"
                        raise GroundStrikeError(
                            f"Body {body.name!r} touches or crosses the ground. Minimum clearance {gap:g} m.{advice}"
                        )
                    gaps.append((body.name, gap))
                body_ground_gaps[gkey] = gaps
        all_surfs_sym = all(s.is_symmetric for s in ac.surfaces) and not _has_antisymmetric_control(ac)
        all_conds_sym = all(is_symmetric_condition(c, g) for c, g in zip(cond_list, grounds))
        all_bodies_sym = all(_body_half_supported(body) for body in ac.bodies)
        use_half = bool(use_sym_setting and all_surfs_sym and all_conds_sym and all_bodies_sym)
        coupling = getattr(self, "_viscous_coupling", None)
        if use_half and coupling is not None and coupling.mirror_differs(ac, settings):
            # Different polars on the two halves: the half mesh would use the
            # right polars on both halves, so solve the full mesh.
            use_half = False

        # 1. Section shape extraction and coordinate preparation
        notes: list[str] = []
        section_coords_by_surface: list[list[np.ndarray]] = []
        for surf in ac.surfaces:
            surf_coords: list[np.ndarray] = []
            for sec in surf.sections:
                shape_spec = getattr(sec, "shape", None)
                if shape_spec is None:
                    shape_obj = airfoil("0012")
                    notes.append(
                        f"Section shape not specified on surface '{surf.name}' section at "
                        f"y_frac={sec.y_frac:.2f}; default NACA 0012 used."
                    )
                else:
                    shape_obj = airfoil(shape_spec)
                surf_coords.append(shape_obj.coords)
            section_coords_by_surface.append(surf_coords)

        # 2. Mesh, strip data and mesh check (from the solver cache when it has them)
        use_cache = bool(getattr(settings, "panel_cache", True))
        if coupling is not None:
            use_cache = False
        geom_key = None
        geometry = None
        if use_cache:
            mesh_settings = (
                int(n_chord), chord_spacing, settings.n_panels, settings.spacing,
                bool(getattr(settings, "proportional_panels", False)), getattr(settings, "min_panels", 8),
                scale_root_thickness, use_half, _bodies_cache_key(ac.bodies),
                body_n_rings, body_n_circ,
            )
            geom_key = panel_cache.geometry_key(ac, section_coords_by_surface, mesh_settings, _geometry_helpers())
            geometry = panel_cache.find_geometry(geom_key)
        with _memory_query_scope():
            if geometry is None:
                geometry = _build_geometry(
                    ac, settings, section_coords_by_surface, n_chord, chord_spacing, use_half, scale_root_thickness,
                    check_memory=not _force_cpu, body_n_rings=body_n_rings, body_n_circ=body_n_circ,
                    junction=junction,
                )
            mesh = geometry.mesh
            n_panels_total = geometry.n_panels
            surface_strip_maps = geometry.strip_maps
            # Each call gets its own strip data and mesh statistics: the results
            # hold these arrays, and the cached ones must not change.
            surface_geom_meta = [
                {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in meta.items()}
                for meta in geometry.geom_meta
            ]
            mesh_stats = copy.deepcopy(geometry.mesh_stats) if use_cache else geometry.mesh_stats
            if body_only:
                # The pressure force check of a body alone scales the coefficients
                # from this reference area [m^2] to the largest body section area.
                mesh_stats["S_ref"] = float(s_ref)

            # 4. Solve potential flow with PanelSolver
            ground_keys = {
                (tuple(np.round(g.normal, 12)), round(g.offset, 12), round(float(c.alpha), 12), round(float(c.beta), 12))
                for c, g in zip(cond_list, grounds)
                if g is not None
            }
            n_configs = len(ground_keys) + (1 if any(g is None for g in grounds) else 0)
            if _force_cpu:
                # Second pass after a short device memory: solve on the CPU.
                settings = settings.clone()
                settings.panel_backend = _auto_cpu_backend()[0]
            backend, device, precision, reason = self._resolve_backend(
                settings, n_panels_total, n_configs, bool(ground_keys)
            )
            # The dense systems of a GPU solve live in device memory. The GPU path
            # checks that memory with its own estimate before it allocates
            # (ventorum.panel3d.gpu.check_device_memory), and a short memory
            # sends the case to the CPU with one warning. Check only the host
            # term of a GPU solve here, or the dense work space of a CPU solve.
            check_solve_memory(n_panels_total, "panel3d", device=device, dtype=precision, host_only=True)
        if _fallback_reason:
            reason = f"{reason}; {_fallback_reason}"
        t0 = time.perf_counter()
        solver_class = PanelSolver
        if coupling is not None and not coupling.moment_only and backend == "gpu":
            from ventorum.gpu.viscous_panel import ViscousPanelSolver

            solver_class = ViscousPanelSolver
        # The far-field ratio and the wake panel count are the solver
        # defaults. They are in the cache key, so a cached solver never
        # serves a solve with other values.
        far_ratio, n_wake = _solver_defaults(solver_class)
        panel_default_far_ratio = _solver_defaults(panel_solver_module.PanelSolver)[0]

        def build_solver():
            panel_solver = solver_class(
                mesh,
                wake_length=wake_length,
                S_ref=s_ref,
                b_ref=b_ref,
                c_ref=c_ref,
                ref_point=rp,
                kutta=kutta,
                backend=backend,
                ground_solver=ground_solver,
                dtype=precision if backend == "gpu" else None,
            )
            if coupling is not None:
                coupling.prepare(panel_solver, geometry, ac, settings, cond_list)
            return panel_solver

        kernel_tag = None
        if backend == "gpu":
            from ventorum import gpu as gpu_select

            # The kernel module of the panel3d family is part of the solver key:
            # a cached solver built under another kernel backend must not be reused.
            kernel_tag = gpu_select.kernel_backend("panel3d") or "warp"
        key = None
        if use_cache:
            key = panel_cache.solver_key(geom_key, (
                solver_class, wake_length, far_ratio, n_wake, kutta, backend, kernel_tag, _cuda_device_index(backend),
                precision, ground_solver,
                float(s_ref), float(b_ref), float(c_ref), np.asarray(rp, dtype=float).tobytes(),
            ) + _thread_settings(backend) + _solver_helpers(backend))
        # A solver in use by another thread is not shared: acquire builds a
        # second one for this call (see ventorum.panel3d.cache). The build
        # (the coupling preparation included) can find the device memory
        # short, so it is inside the handler below.
        lease = None
        solve_ok = False
        fallback_exc = None
        fallback_oom = None
        try:
            lease = panel_cache.acquire(key, geom_key, geometry, build_solver, gpu=backend == "gpu")
            solver = lease.solver
            solver.reset_dense_solve_record()
            # Fallback stencils of the surface gradient (counts, no units).
            mesh_stats["gradient_stencil"] = dict(solver.gradient_stencil_stats)
            factorizations_before = int(solver.factorization_count)
            # Use the physical span also when the user sets another b_ref.
            # The solver has resolved the default length from the mesh here.
            span = auto["b_ref"]
            if ac.surfaces and solver.wake_length < _MIN_WAKE_SPANS * span:
                raise InputError(
                    f"panel_wake_length={solver.wake_length} m is below {_MIN_WAKE_SPANS:g} "
                    f"span of the main surface ({span:g} m). Use at least {_MIN_WAKE_SPANS * span:g} m."
                )
            panel_results: list[PanelResult] = solver.solve_conditions(
                cond_list, grounds=None if ground is None else [ground] * len(cond_list)
            )

            from ventorum.hardware.profile import active_profile

            backends = {"kernel": backend, "solve": "torch" if device == "gpu" else "scipy"}
            if device == "gpu" and kernel_tag == "tenuon":
                # The dispatch keys appear only when Tenuon runs the panel kernels.
                backends["kernel_backend"] = "tenuon"
                solve_record = solver.dense_solve_record()
                if solve_record is not None:
                    backends["solve"] = solve_record["solve"]
                    if solve_record["solve"] == "tenuon_mixed":
                        backends["refinement_steps"] = int(solve_record["refinement_steps"])
                        backends["refinement_fallback"] = bool(solve_record["refinement_fallback"])
            dispatch = {
                "backend": backend,
                "device": device,
                "dtype": precision,
                "factorization_count": int(solver.factorization_count) - factorizations_before,
                "factors_dropped": int(solver._factors_dropped),
                "configurations_evicted": int(solver._configurations_evicted),
                "cached_solver": bool(lease.cached),
                "precision": precision,
                "backends": backends,
                "threads": 1,
                "workers": 1,
                "plan_source": "default",
                "profile": active_profile() is not None,
                "reason": reason,
            }

            panel_options = {
                "kutta": kutta,
                "chord_spacing": chord_spacing,
                "n_chord": int(n_chord),
                "wake_length": float(solver.wake_length),
                "half_mesh": bool(use_half),
                "scale_root_thickness": scale_root_thickness,
                "trailing_edge": "close",
                "control_edge": "transition",
                "fold_guard": True,
            }

            # The ground limit uses the physical chord, including the root and tip.
            max_chord = max(
                (section.chord for surf in ac.surfaces for section in surf.sections), default=float(c_ref)
            )

            # 5. Build SolverResult per condition with strip integration
            dt_per_case = (time.perf_counter() - t0) / max(1, len(cond_list))
            spanwise_batches = _spanwise_results_batch(
                solver, panel_results, cond_list, surface_strip_maps, surface_geom_meta,
            )
            clearance = {}
            thick_wing = (None if body_only or all(gnd is None for gnd in grounds)
                          else _thick_wing.main_wing(ac, "0012", auto))
            full_mesh = solver._full_mesh
            shedding_chords = wing_strips = None   # of the mesh: the same for each ground plane
            for gnd in grounds:
                if gnd is not None:
                    key = (tuple(gnd.normal), gnd.offset)
                    if key not in clearance:
                        h_min = check_ground_clearance(full_mesh.nodes, gnd.normal, gnd.offset)
                        te_clearance_value = None
                        if full_mesh.wake_edges.size and surface_geom_meta:
                            endpoints = full_mesh.nodes[full_mesh.wake_edges[:, 2:]]
                            if shedding_chords is None:
                                shedding_chords = _shedding_chords(full_mesh, surface_geom_meta)
                            te_clearance_value = float(np.min(gnd.height(endpoints) / shedding_chords))
                        if has_bodies:
                            h_min = min(
                                [h_min] + [gap for _, gap in body_ground_gaps[key]]
                            )
                        mean_clearance = None
                        if thick_wing is not None and h_min / max_chord < _thick_wing.HEIGHTS["panel3d"][0]:
                            if wing_strips is None:
                                wing_strips = _wing_strips(full_mesh, thick_wing["surfaces"])
                            mean_clearance = _mean_wing_clearance(full_mesh, wing_strips, gnd)
                        clearance[key] = h_min, te_clearance_value, mean_clearance
            results: list[SolverResult] = []
            component_names = [surf.name for surf in ac.surfaces] + [body.name for body in ac.bodies]
            component_kinds = ["surface"] * len(ac.surfaces) + ["body"] * len(ac.bodies)
            # Mesh convergence and local pressure limits give notes without a penalty.
            # A body-only configuration has no lifting surface to refine or bias.
            if ac.surfaces:
                convergence_notes = panel3d_convergence_notes(ac.surfaces, int(n_chord))
                convergence_notes.extend(panel3d_swept_nose_notes(ac.surfaces, mesh, section_coords_by_surface,
                                                                        n_chord=int(n_chord)))
            else:
                convergence_notes = []
            if has_bodies and ac.surfaces:
                gap_ratio = mesh_stats.get("wing_body_gap_ratio")
                if gap_ratio is not None and float(gap_ratio) < _PANEL3D_BODY_GAP_RATIO:
                    convergence_notes.append(_PANEL3D_BODY_GAP_NOTE.format(
                        ratio=float(gap_ratio), threshold=_PANEL3D_BODY_GAP_RATIO))
            # In ground effect the size of a body is its largest diameter, not its length.
            ground_reference = max_chord
            if body_only:
                ground_reference = max(
                    max(float(np.max(body.width)), float(np.max(body.height))) for body in ac.bodies
                )
            if ac.surfaces and solver.wake_length < _WARN_WAKE_SPANS * span:
                convergence_notes.append(
                    f"The wake length ({solver.wake_length:g} m) is below {_WARN_WAKE_SPANS:g} spans "
                    f"of the main surface ({span:g} m). Lift and induced drag can be too low. "
                    f"Use a wake of at least {_WARN_WAKE_SPANS * span:g} m."
                )

            shared_stats = mesh_stats
            for case_index, (cond, gnd, p_res) in enumerate(zip(cond_list, grounds, panel_results)):

                # Ground clearance (a ground strike raises in the solve)
                h_min = te_clearance = mean_clearance = None
                if gnd is not None:
                    h_min, te_clearance, mean_clearance = clearance[(tuple(gnd.normal), gnd.offset)]
                near_wing = None if mean_clearance is None else (thick_wing, mean_clearance)

                spanwise_list = spanwise_batches[case_index]

                # Integrated totals
                ar = float(b_ref**2 / s_ref)
                cdi = float(p_res.CDi_trefftz)
                cl = float(p_res.CL)
                e_factor = cl**2 / (np.pi * ar * cdi) if cdi > 1e-12 else float("nan")

                totals = IntegratedResult(
                    CL=cl,
                    CDi=cdi,
                    CDp=None,
                    CD_total=cdi,
                    e=e_factor,
                    AR=ar,
                    Cl=float(p_res.Cl),
                    Cm=float(p_res.Cm),
                    Cn=float(p_res.Cn),
                    CY=float(p_res.CY),
                    CDi_nearfield=float(p_res.CD_pressure),
                    Cn_trefftz=None if p_res.Cn_trefftz is None else float(p_res.Cn_trefftz),
                    CY_farfield=None if p_res.CY_farfield is None else float(p_res.CY_farfield),
                )

                # Trust score evaluation
                all_notes = list(notes)
                if p_res.trust_note:
                    all_notes.append(p_res.trust_note)
                # The spanwise count of the main surface (largest projected
                # area), not of the first surface in the list.
                main_surf_n_span = (
                    len(geometry.strip_maps[ac.main_surface_index()][0]) if geometry.strip_maps else 0
                )
                far_ratio_active = solver.far_ratio
                if math.isfinite(far_ratio_active) and ac.surfaces:
                    if gnd is not None or main_surf_n_span > 80:
                        if far_ratio_active == panel_default_far_ratio:
                            note = (PANEL3D_FAR_FIELD_GROUND_NOTE if gnd is not None
                                    else PANEL3D_FAR_FIELD_FREE_AIR_NOTE)
                        else:
                            note = _PANEL3D_FAR_FIELD_OTHER_NOTE.format(
                                ratio=far_ratio_active, default=panel_default_far_ratio)
                        all_notes.append(note)

                if gnd is not None and ac.surfaces and getattr(mesh, "tip", "flat") != "none":
                    all_notes.append(PANEL3D_OUTER_STRIP_GROUND_NOTE)

                if getattr(mesh, "root_scale_warning", False):
                    all_notes.append(PANEL3D_ROOT_SCALE_WARNING)
                if has_bodies:
                    junction_notes = []
                    if junction is not None:
                        # The load on the wake depends on the condition: each result has its own statistics.
                        _, direction, _ = solver._config_key(cond, ground)
                        mesh_stats = {**shared_stats, "junction": {
                            **shared_stats["junction"],
                            **_junction_wake_load(solver.wake, p_res, float(s_ref), use_half, direction),
                        }}
                        junction_notes = _panel3d_junction_notes(
                            mesh_stats["junction"], float(cond.alpha),
                            None if h_min is None else h_min / ground_reference)
                    separate = (PANEL3D_BODY_NO_WAKE_NOTE, PANEL3D_BODY_CARRYOVER_NOTE) if junction is None else ()
                    for msg in (*separate, *junction_notes, _PANEL3D_BODY_POTENTIAL_FLOW_NOTE):
                        if msg not in all_notes:
                            all_notes.append(msg)
                all_notes.extend(m for m in convergence_notes if m not in all_notes)
                h_over_c = None if h_min is None else h_min / ground_reference

                # The chordwise count turns on the chordwise rule of the mesh
                # checks and the ground rule "chordwise panels longer than the
                # gap". The largest physical chord scales that ground rule, as for
                # the vortex lattice.
                # The configuration of this case: its solve records (also the
                # float64 residuals of a float32 GPU solve for the trust).
                config_solver = solver
                # Use the same input as solve_conditions. Passing the derived
                # plane here would normalize its normal a second time.
                config_key, wake_dir, gp = solver._config_key(cond, ground)
                if solver.mesh.half and not solver._symmetric_config(wake_dir, gp):
                    config_solver = solver._full_solver
                cfg = config_solver._configs[config_key]

                evaluate = evaluate_aerodynamic_trust
                private_inputs = {}
                if near_wing is not None:
                    # The public trust entry does not take this input.
                    evaluate = _evaluate_aerodynamic_trust_case
                    private_inputs["thick_wing"] = _thick_wing.case(*near_wing, totals.CL, s_ref)
                totals.trust = evaluate(
                    AR=main_ar,
                    condition=cond,
                    spanwise_list=spanwise_list,
                    CL=totals.CL,
                    CDi=totals.CDi,
                    CD_total=totals.CD_total,
                    converged=p_res.kutta_converged,
                    n_panels=int(main_surf_n_span),
                    solver_type="panel3d",
                    h_over_c=h_over_c,
                    te_clearance=te_clearance,
                    n_chord=None if body_only else int(n_chord),
                    notes=all_notes,
                    mesh_stats=mesh_stats,
                    CD_nearfield=_force_along_ground(totals, cond, gnd) if body_only else totals.CDi_nearfield,
                    n_span=(min(len(right) for right, _ in geometry.strip_maps)
                            if geometry.strip_maps else int(settings.n_panels or 1)),
                    float32_residuals=dict(cfg.float64_residuals),
                    # Near-field and far-field lateral rule, as for the lattice
                    # (CY in wind axes, Cn in stability axes).
                    CY=totals.CY,
                    CY_farfield=totals.CY_farfield,
                    Cn_stability=LatticeSolver._cn_stability(totals, cond, b_ref, c_ref),
                    Cn_trefftz=totals.Cn_trefftz,
                    CDp=totals.CDp,
                    Cl=totals.Cl,
                    Cm=totals.Cm,
                    Cn=totals.Cn,
                    # With the Morino condition the converged flag refers to the
                    # linear solve; the note gives the trailing-edge pressure jump.
                    kutta=kutta,
                    kutta_residual=float(p_res.kutta_residual),
                    reverse_flow_strips=p_res.reverse_flow_strips,
                    local_speed_max=_max_onset_speed(cond, solver),
                    **private_inputs,
                )

                result = SolverResult(
                    spanwise=spanwise_list,
                    totals=totals,
                    solver_type="panel3d",
                    converged=p_res.kutta_converged,
                    iterations=p_res.kutta_iters,
                    residual_history=[p_res.kutta_residual],
                    condition=cond,
                    execution_time=dt_per_case,
                    symmetry_used=use_half,
                    b_ref=float(b_ref),
                    c_ref=float(c_ref),
                )

                result.details = {
                    "cp": p_res.cp,
                    "panel_cp": p_res.cp,
                    "mesh": mesh,
                    "panel_result": p_res,
                    "mesh_stats": mesh_stats,
                    "h_min": h_min,
                    "notes": all_notes,
                    "device": dispatch["device"],
                    "precision": dispatch["precision"],
                    "dispatch": dict(dispatch),
                    "panel": panel_options,
                }
                if has_bodies:
                    full_geom = solver._full_geom
                    cp_solved = np.asarray(p_res.cp, dtype=float)
                    cp_full = np.concatenate([cp_solved, cp_solved]) if solver.mesh.half else cp_solved
                    result.details["component_loads"] = integrate_component_loads(
                        cp_full,
                        full_geom.area,
                        full_geom.normal,
                        full_geom.far_centre,
                        np.asarray(solver._full_mesh.component, dtype=int),
                        component_names,
                        component_kinds,
                        cond,
                        float(s_ref),
                        float(b_ref),
                        float(c_ref),
                        rp,
                    )
                result.details["dispatch"].update({
                    "ground_solver": cfg.ground_solver,
                    "ground_solver_reason": cfg.ground_solver_reason,
                    "iterations": dict(cfg.iterations),
                    "matrix_passes": cfg.matrix_passes,
                    "wake_shared": cfg.wake_shared,
                    "relative_residuals": dict(cfg.relative_residuals),
                    "float64_relative_residuals": dict(cfg.float64_residuals),
                    "fallbacks": copy.deepcopy(cfg.fallbacks),
                })
                if coupling is not None:
                    if precision == "float32":
                        if coupling.moment_only:
                            residual = float(np.max(list(cfg.float64_residuals.values())))
                        else:
                            residual = cfg.refinement_residual
                        result.details["dispatch"]["refinement_residual"] = residual
                    # The coupling indexes its state by the input condition.
                    # Keep the result's own copy after the lookup and load update.
                    snapshot = result.condition
                    result.condition = cond
                    try:
                        coupling.finish_result(result, solver, geometry, ac, main_surf_n_span, h_over_c, te_clearance,
                                               near_wing)
                    finally:
                        result.condition = snapshot
                for msg in all_notes:
                    # Trust notes only, no Python warning (as for the far-field notes).
                    if msg == p_res.trust_note and not (p_res.reverse_flow_strips or p_res.kutta_error):
                        continue
                    if (msg in _TRUST_NOTES_NO_WARN or msg in convergence_notes
                            or (junction is not None and msg in junction_notes)
                            or msg.startswith(_PANEL3D_FAR_FIELD_OTHER_PREFIX)):
                        continue
                    if msg == PANEL3D_ROOT_SCALE_WARNING:
                        continue
                    warnings.warn(msg, RuntimeWarning, stacklevel=2)

                results.append(result)
            solve_ok = True
        except Exception as exc:  # noqa: BLE001 - only the memory errors are caught
            if _force_cpu:
                raise
            # A short device memory is not a refusal (owner decision): solve
            # the same case on the CPU with one warning. Leave the handler
            # before the second pass, so the traceback and its tensors are free.
            from ventorum.gpu.pipeline import is_out_of_memory

            if isinstance(exc, DeviceMemoryShort):
                fallback_exc = exc.with_traceback(None)
            elif device == "gpu" and is_out_of_memory(exc):
                fallback_oom = exc.with_traceback(None)
            else:
                raise
        finally:
            if lease is not None:
                panel_cache.release(lease, solve_ok)
        if fallback_exc is not None or fallback_oom is not None:
            from ventorum.gpu import memory as gpu_memory

            if fallback_exc is not None:
                reason = gpu_memory.warn_device_memory_fallback(fallback_exc, "The 3D panel solve")
                del fallback_exc
            else:
                reason = gpu_memory.warn_out_of_memory_fallback(fallback_oom, "The 3D panel solve")
            return self.solve(aircraft, condition, settings, ground=ground, ref_point=ref_point,
                              _force_cpu=True, _fallback_reason=reason)

        if _fallback_reason:
            # The CPU pass after a GPU memory fallback: the result note gives
            # the device reason (owner decision), in the notes and the trust
            # warnings. The coefficients and the rating do not change. The
            # mesh estimate below reads the note of the base solve.
            from ventorum.gpu import memory as gpu_memory

            gpu_memory.add_device_memory_note(results, _fallback_reason)
        if estimate_mesh_error:
            if not ac.surfaces:
                for result in results:
                    if PANEL3D_BODY_ONLY_MESH_NOTE not in result.details["notes"]:
                        result.details["notes"].append(PANEL3D_BODY_ONLY_MESH_NOTE)
                    trust = result.totals.trust
                    if PANEL3D_BODY_ONLY_MESH_NOTE not in trust.warnings:
                        trust.warnings.append(PANEL3D_BODY_ONLY_MESH_NOTE)
            else:
                # Keep the default base reuse and pass explicit inputs to every level.
                reuse = ground is None and ref_point is None
                estimate_inputs = {}
                if ground is not None:
                    estimate_inputs["ground"] = ground
                if ref_point is not None:
                    estimate_inputs["ref_point"] = ref_point
                conv_reports = _estimate_panel_mesh_error(
                    ac, cond_list, settings, base_results=results if reuse else None, **estimate_inputs,
                )
                from ventorum.gpu.memory import is_memory_note

                for result, conv_report in zip(results, conv_reports):
                    result.details["mesh_convergence"] = conv_report.to_dict()
                    # The memory note of the study stays in the study: the result has the one of its own solve.
                    study_notes = [note for note in conv_report.notes if not is_memory_note(note)]
                    result.details["notes"].extend(study_notes)
                    # Study notes add warnings only, as in evaluate_aerodynamic_trust.
                    trust = result.totals.trust
                    for msg in study_notes:
                        if msg not in trust.warnings:
                            trust.warnings.append(msg)
                        warnings.warn(msg, RuntimeWarning, stacklevel=2)
                    if has_bodies:
                        if PANEL3D_BODY_MESH_NOTE not in result.details["notes"]:
                            result.details["notes"].append(PANEL3D_BODY_MESH_NOTE)
                        if PANEL3D_BODY_MESH_NOTE not in trust.warnings:
                            trust.warnings.append(PANEL3D_BODY_MESH_NOTE)

        return results[0] if is_single else results

    def solve_sweep(
        self,
        aircraft: Aircraft | LiftingSurface,
        condition: FlightCondition,
        settings: SolverSettings,
        alpha_range: np.ndarray,
        ref_point: np.ndarray | None = None,
    ) -> list[SolverResult]:
        """Solve an angle-of-attack sweep.

        Parameters
        ----------
        aircraft : Aircraft or LiftingSurface
            Geometry definition.
        condition : FlightCondition
            Base free-stream condition.
        settings : SolverSettings
            Discretization and solution parameters.
        alpha_range : numpy.ndarray
            Array of angles of attack [rad].
        ref_point : numpy.ndarray or None, optional
            Moment reference center [m].

        Returns
        -------
        list of SolverResult
        """
        conds = [dataclasses.replace(condition, alpha=float(a)) for a in np.asarray(alpha_range, dtype=float)]
        res_list = self.solve(aircraft, conds, settings, ref_point=ref_point)
        return res_list if isinstance(res_list, list) else [res_list]
