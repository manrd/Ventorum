"""Private time march for closed source-doublet meshes with sealed controls.

L. Morino and C. C. Kuo (1974) give the internal Dirichlet condition.
L. Morino, L. T. Chen and E. O. Suciu (1975) give the unsteady potential
formulation. See also L. Morino and M. Gennaretti (1992) for moving bodies,
J. Katz and B. Maskew (1988) and J. Katz and A. Plotkin (2001, chapter 13)
for time stepping, wake shedding and the unsteady Bernoulli equation.
For ground images in time see A. O. Nuhait and D. T. Mook (1989).
For discrete gusts see R. L. Bisplinghoff, H. Ashley and R. L. Halfman
(1955, chapter 5) and F. M. Hoblit (1988, chapter 2).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ventorum.aero.system import GroundPlane, freestream_direction, is_symmetric_condition, lift_direction, side_direction
from ventorum.airfoil import airfoil
from ventorum.core.datatypes import Aircraft, FlightCondition, SolverSettings
from ventorum.core.errors import InputError, ValidityError
from ventorum.geometry.lattice import _sorted_sections, _surface_eta, resolve_spacing, surface_reference_line
from ventorum.panel3d._moving_controls import _ControlRig, _move_geometry, _proposed_geometry, _rig_aircraft
from ventorum.panel3d.images import check_ground_clearance, mirror_panels_y, mirror_points_y, reflect_panels_plane
from ventorum.panel3d.kutta import TOLERANCE, _unsteady_pressure
from ventorum.panel3d.mesh import (
    CONTROL_TRANSITION,
    PanelMesh,
    _active_controls,
    _refuse_jump_lines,
    _transition_edge_lists,
)
from ventorum.panel3d.post import compute_surface_velocity_and_cp, surface_gradient
from ventorum.panel3d.solver import PanelSolver
from ventorum.solvers.panel3d import _build_geometry, _has_antisymmetric_control
from ventorum.unsteady.gusts import _flow_basis
from ventorum.unsteady.timedomain import (
    _StepLoads,
    _advect_wake_nodes_rk4,
    _angular_velocity_321,
    _eval_gust,
    _rotation_matrix_321,
    _validate_initial_wake_args,
)

_DEFAULT_N_CHORD = 20
_SHED_FRACTION = 0.25  # Katz and Plotkin (2001, chapter 13).
_WAKE_BLOCK_BYTES = 64 * 2**20


def _strip_dimensions(surf, meta, spacing):
    """Return the mesh strip areas [m^2] and widths [m] from root to tip."""
    controls = _active_controls(surf)
    if not controls:
        return meta["area"], meta["width"]
    # The steady load report uses the requested stations. The wake also
    # has strips at the ends of the control transitions.
    rule = resolve_spacing(surf.spacing if surf.spacing is not None else spacing, surf, "vlm")
    base, _ = _surface_eta(surf, len(meta["area"]), rule)
    sections = _sorted_sections(surf)
    fr = [s.y_frac for s in sections]
    chords = [s.chord for s in sections]
    edges, _, _ = _transition_edge_lists(
        surf, base, controls, lambda eta: float(np.interp(eta, fr, chords)), CONTROL_TRANSITION,
    )
    # The two stations of a side closure do not enclose a wake strip.
    edges = np.unique(edges)
    _, y, z = surface_reference_line(surf, edges)
    width = np.hypot(np.diff(y), np.diff(z))
    chord = np.interp(edges, fr, chords)
    return 0.5 * (chord[:-1] + chord[1:]) * width, width


def _body_volume_and_centroid(mesh):
    """Return the enclosed volume [m^3] and its centroid [m] of a closed mesh.

    Use the divergence theorem on the triangulated surface,
    ``V = (1/3) oint r . n dS`` and ``V r_c = (1/4) oint r (r . n) dS``,
    summed as signed tetrahedra from a reference point. A triangle repeats
    its third corner in the fourth entry. The sum is exact for a polyhedron.

    Parameters
    ----------
    mesh : PanelMesh
        Closed surface mesh with nodes [m] and panel corner indices [-].

    Returns
    -------
    volume : float
        Enclosed volume [m^3], positive.
    centroid : numpy.ndarray
        Volume centroid [m] in the mesh axes, shape (3,).
    """
    nodes, panels = mesh.nodes, mesh.panels
    origin = nodes.mean(axis=0)
    rel = [nodes[panels[:, i]] - origin for i in range(panels.shape[1])]
    triangles = [(rel[0], rel[1], rel[2])]
    if len(rel) > 3:
        quad = np.any(rel[3] != rel[2], axis=1)
        triangles.append((rel[0][quad], rel[2][quad], rel[3][quad]))
    volume = 0.0
    moment = np.zeros(3)
    for p, q, r in triangles:
        tet = np.einsum("ij,ij->i", p, np.cross(q, r)) / 6
        volume += tet.sum()
        moment += np.einsum("i,ij->j", tet, p + q + r) / 4
    return abs(float(volume)), origin + moment / volume


@dataclass(slots=True)
class _PanelMesh:
    """Mesh, full strip areas [m^2] and mean convective time step [s]."""

    mesh: PanelMesh
    strip_area: np.ndarray
    n_chord: int
    dt_default: float
    rig: _ControlRig | None


def _prepare_panel_mesh(
    aircraft: Aircraft, condition: FlightCondition, settings: SolverSettings,
    *, longitudinal: bool = False, ground: GroundPlane | None = None, moving_controls: Sequence[str] = (),
) -> _PanelMesh:
    """Get the actual mesh size and time step [s] before dense assembly."""
    if not np.isfinite(condition.V_inf) or condition.V_inf <= 0:
        raise InputError("V_inf must be positive and finite [m/s].")
    if moving_controls:
        aircraft, trim = _rig_aircraft(aircraft, moving_controls)
    nc = _DEFAULT_N_CHORD if settings.n_chord is None else settings.n_chord
    coords = [[airfoil(sec.shape if sec.shape is not None else "0012").coords
               for sec in surf.sections] for surf in aircraft.surfaces]
    # The stepper does not know the future motion when it builds the mesh.
    half = (longitudinal and settings.use_symmetry and is_symmetric_condition(condition, ground)
            and aircraft.moment_reference()[1] == 0 and all(s.is_symmetric for s in aircraft.surfaces)
            and not _has_antisymmetric_control(aircraft))
    geometry = _build_geometry(
        aircraft, settings, coords, nc, settings.panel_chord_spacing,
        use_half=half, scale_root_thickness=settings.panel_scale_root_thickness,
    )
    # Mesh strips run left tip to right tip for a symmetric surface.
    areas = []
    total_width = 0.0
    for surf, meta in zip(aircraft.surfaces, geometry.geom_meta):
        area, width = _strip_dimensions(surf, meta, settings.spacing)
        if meta["is_symmetric"]:
            areas.append(area[::-1])
        areas.append(area)
        total_width += (2 if meta["is_symmetric"] else 1) * np.sum(width)
    strip_area = np.concatenate(areas)
    dt_default = float(np.sum(strip_area) / (total_width * nc * condition.V_inf))
    rig = _ControlRig(aircraft, trim, coords, geometry, settings, nc) if moving_controls else None
    return _PanelMesh(geometry.mesh, strip_area, nc, dt_default, rig)


@dataclass(slots=True)
class _PanelState:
    """Accepted sample, doublet history [m^2/s] and wake in convected coordinates [m]."""

    step: int
    n_initial_wake: int
    steady: bool
    fixed: bool
    shift: np.ndarray
    prev_gust: np.ndarray
    prev_gust2: np.ndarray
    prev_gust_uniform: bool
    prev_gust2_uniform: bool
    prev_step_uniform: bool
    prev_mu: np.ndarray | None
    prev2_mu: np.ndarray | None
    prev_jump: np.ndarray | None
    previous_edge: np.ndarray | None
    previous_shed: np.ndarray | None
    rows: list[np.ndarray]
    strengths: list[np.ndarray]
    age_blocks: list[np.ndarray]
    mesh: PanelMesh
    angles: dict[tuple[int, int], float] | None


@dataclass(slots=True, kw_only=True)
class _MarchLoads(_StepLoads):
    """Pressure Kutta updates and the largest absolute edge jump [-]."""

    kutta_iters: int = 0
    kutta_residual: float = 0.0
    kutta_converged: bool = True
    initial_kutta: tuple[int, float, bool] | None = None

    def record_kutta(self, result, jump):
        """Keep the diagnostics of this trial, without its sensitivity columns."""
        self.kutta_iters = result.n_iters
        self.kutta_residual = float(abs(jump).max())
        self.kutta_converged = result.converged and self.kutta_residual < TOLERANCE


@dataclass(slots=True)
class _PanelLoads(_MarchLoads):
    """Mean-frame loads and body-frame surface fields for one step.

    Attributes
    ----------
    mu, mu_w : numpy.ndarray
        Body doublets and current wake strengths including any correction [m^2/s].
    sigma : numpy.ndarray
        Body sources [m/s].
    velocity : numpy.ndarray
        Surface velocity relative to the local material [m/s].
    mu_dot : numpy.ndarray
        Time derivative of the doublets along the mesh [m^2/s^2].
    cp : numpy.ndarray
        Unsteady pressure coefficient [-].
    peak_onset_speed : float
        Maximum local onset speed [m/s].
    clearance : float or None
        Minimum height of a body node above the plane [m], or None in free air.
    """

    mu: np.ndarray
    mu_w: np.ndarray
    sigma: np.ndarray
    velocity: np.ndarray
    mu_dot: np.ndarray
    cp: np.ndarray
    peak_onset_speed: float
    clearance: float | None


class _PanelStepper:
    """March a body and its prescribed wake in free air or over flat ground.

    Parameters
    ----------
    solver : PanelSolver
        Morino or pressure Kutta. Use a half mesh only for symmetric
        longitudinal motion. The wake length [m] sets the steady starting row.
    condition : FlightCondition
        Mean speed [m/s], density [kg/m^3], alpha and beta [rad].
        Use mach=None or mach=0 for incompressible flow.
    dt : float
        Positive uniform time step [s].
    strip_area : numpy.ndarray, optional
        Planform areas [m^2] in full strip order. Omit for a body without a wake.
    initial_wake : str
        "impulsive" starts with no wake. "steady" starts with one long row
        at the mean flight condition before any motion or gust.
    wake_alignment : str
        Convect along the mean "freestream" or the mean "body" x axis.
        In ground effect the wake follows the stream parallel to the plane.
    uniform_gust : callable, optional
        Uniform air velocity in mean geometry axes [m/s] at time t [s].
        Treat it as opposite rigid translation.
    gust : callable, optional
        Velocity field gust(points, t) [m/s] in mean geometry axes at
        points [m] and time [s]. Use only one gust input.
    ground : GroundPlane, optional
        Fixed plane in mean geometry axes. Supply it for ground effect,
        including when the condition specifies a height [m].
    rig : _ControlRig, optional
        Sealed controls on the mesh owned by the aircraft builder.
    froude_krylov : bool
        Include the Froude-Krylov load of a uniform gust, ``rho V dw/dt``
        at the volume centroid [N]. False (default) omits it, so the results
        do not change. The term applies to uniform gusts only; a spatially
        varying gust field skips the term and adds a trust note. A gust
        field counts as uniform when its samples agree at every time level
        of the time derivative and inside every step between those levels.
        The volume integral uses the closed mesh of the current pose (the
        mean mesh when no control moves).
    """

    _backends = ("numpy", "numba", "tenuon")

    def __init__(
        self,
        solver: PanelSolver,
        condition: FlightCondition,
        *,
        dt: float,
        strip_area: np.ndarray | None = None,
        initial_wake: str = "impulsive",
        wake_alignment: str = "freestream",
        uniform_gust: Callable[[float], np.ndarray] | None = None,
        gust: Callable[[np.ndarray, float], np.ndarray] | None = None,
        ground: GroundPlane | None = None,
        rig: _ControlRig | None = None,
        froude_krylov: bool = False,
    ) -> None:
        _refuse_jump_lines(solver.mesh, "The unsteady march")
        if solver.backend not in self._backends or solver.n_wake != 1:
            raise InputError("Use a compatible mesh with one starting panel per strip.")
        if condition.h is not None and ground is None:
            raise InputError("Supply the ground plane for a height or omit the height for free air.")
        if condition.p or condition.q or condition.r:
            raise InputError("Supply the body rates to advance().")
        if solver.mesh.half and (not is_symmetric_condition(condition, ground) or solver.ref_point[1] != 0):
            raise InputError("Use a full mesh for asymmetric flow or an off-centre pivot.")
        if gust is not None and (not callable(gust) or uniform_gust is not None):
            raise InputError("Supply one callable gust(points, t) or uniform_gust(t).")
        if condition.mach is not None and float(condition.mach) > 0.0:
            raise ValidityError(
                "The 3D panel method does not support compressibility (mach > 0): it has no "
                "Prandtl-Glauert correction. Use solver='vlm' for a compressible case, or mach=None."
            )
        for name, value in (("dt", dt), ("V_inf", condition.V_inf), ("rho", condition.rho),
                            ("S_ref", solver.S_ref), ("b_ref", solver.b_ref), ("c_ref", solver.c_ref)):
            if not np.isfinite(value) or value <= 0:
                raise InputError(f"{name} must be positive and finite.")
        _validate_initial_wake_args(initial_wake, None)
        if wake_alignment not in ("freestream", "body"):
            raise InputError("Use 'freestream' or 'body' for wake_alignment.")

        if not isinstance(froude_krylov, (bool, np.bool_)):
            raise InputError("froude_krylov must be a boolean.")
        self.solver = solver
        self._rig = rig
        self.dt = float(dt)
        self.dt_default = self.dt
        self.step = 0
        self.initial_wake = initial_wake
        self.n_initial_wake = 0
        self.speed = float(condition.V_inf)
        self.rho = float(condition.rho)
        self.q_inf = 0.5 * condition.rho * self.speed**2
        self.wind = np.array([
            freestream_direction(condition.alpha, condition.beta),
            side_direction(condition.alpha, condition.beta),
            lift_direction(condition.alpha),
        ])
        self._stream = self.speed * self.wind[0]
        self._convection = self._stream if wake_alignment == "freestream" else np.array([self.speed, 0., 0.])
        self.ground = ground
        self._axes = self.wind if ground is None else np.array(_flow_basis(condition, ground))
        self._sheet_dir = np.array([1., 0., 0.])
        self._sheet = solver.wake.panels
        if ground is not None:
            key, self._sheet_dir, plane = solver._config_key(condition, ground)
            self._convection = self.speed * self._sheet_dir
            if initial_wake == "steady":
                self._sheet = solver._new_config(key, self._sheet_dir, plane).wake.panels
        bind = getattr(gust, "_bind_flow", None)
        self._field = bind(condition, ground) if callable(bind) else gust
        self._uniform_gust = uniform_gust
        self._shift = np.zeros(3)
        self._prev_gust = np.zeros(3)
        self._prev_gust2 = np.zeros(3)
        self._prev_gust_uniform = True
        self._prev_gust2_uniform = True
        self._gust_uniform_now = True
        self._prev_step_uniform = True
        self._step_uniform_now = True
        self._prev_mu = self._prev2_mu = self._prev_jump = None
        self._froude_krylov = bool(froude_krylov)
        self._fk_load = None
        self.fk_skipped = False
        self._body_volume = self._body_centroid = None
        if self._froude_krylov and rig is None:
            # A moving control changes the mesh, so its integral is fresh.
            self._body_volume, self._body_centroid = _body_volume_and_centroid(solver._full_mesh)

        wake = solver.wake
        self._pressure_kutta = solver.kutta == "pressure" and bool(len(wake.wake_up))
        self._edge_ids = np.r_[wake.wake_up, wake.wake_lo]
        self._te = solver.mesh.nodes[wake.wake_edges[:, 2:]]
        # Keep the orientation of the steady wake, also on mirrored surfaces.
        self._reverse = np.all(self._sheet[:, 1] == self._te[:, 1], axis=1)
        self._previous_edge = None
        self._previous_shed = None
        self._rows: list[np.ndarray] = []
        self._strengths: list[np.ndarray] = []
        self._steady = initial_wake == "steady"
        self._fixed = initial_wake == "impulsive" and gust is None
        self._age_blocks: list[np.ndarray] = []
        self._block_rows = max(1, _WAKE_BLOCK_BYTES // (8 * len(solver.centroids) * max(1, len(self._te))))
        if self._steady and ground is None:
            solver._check_wake_crossing(solver._full_wake)
        self.strip_area = np.asarray([] if strip_area is None else strip_area, dtype=float)
        if (self.strip_area.shape != solver._full_wake.wake_up.shape
                or np.any(self.strip_area <= 0) or not np.all(np.isfinite(self.strip_area))):
            raise InputError("Supply one positive finite area [m^2] per strip.")
        if self.strip_area.size and solver.mesh.strip is None:
            raise InputError("Strip loads need panel strip indices.")

        self._dense_sources = self._field is not None or rig is not None
        self._plane = None
        self._initialize_system()

    def _initialize_system(self):
        """Assemble the CPU source operator and the fixed body matrix."""
        solver = self.solver
        body, self._sources = self._system(solver.body_verts)
        if self.ground is not None or self._rig is not None:
            self._body = body
        if self.ground is None:
            self._lu = solver._factorize(body.copy(order="F") if self._rig else np.asfortranarray(body))

    @property
    def n_rows(self):
        """Number of shed wake rows, excluding the attached row [-]."""
        return len(self._rows)

    @classmethod
    def from_aircraft(
        cls, aircraft: Aircraft, condition: FlightCondition, settings: SolverSettings,
        *, backend: str, dt: float | None = None, longitudinal: bool = False,
        ground: GroundPlane | None = None, moving_controls: Sequence[str] = (),
        prepared: _PanelMesh | None = None, **kwargs,
    ) -> _PanelStepper:
        """Build the steady geometry and use the mean panel length for dt.

        Parameters
        ----------
        aircraft : Aircraft
            Aircraft with reference area [m^2], lengths and pivot [m].
        condition : FlightCondition
            Mean flight condition.
        settings : SolverSettings
            Chord count, spacing and panel settings.
        backend : str
            Kernel backend for this stepper. Use "numpy", "numba" or
            "tenuon" on the CPU and "gpu" in the CUDA subclass.
        dt : float, optional
            Time step [s]. The default is the strip-width-weighted mean
            chord [m] divided by the chord count and mean speed [m/s].
        longitudinal : bool, optional
            Declare a longitudinal history with symmetric gusts. This
            permits a half mesh if the settings and geometry allow it.
        ground : GroundPlane, optional
            Fixed plane in mean geometry axes.
        moving_controls : sequence of str, optional
            Names of controls that can move. Their initial deflections
            [rad] define the trim mesh, including the neutral stations.
        prepared : _PanelMesh, optional
            Mesh prepared for this march, including its own control rig.
        **kwargs
            Other arguments of the stepper.

        Returns
        -------
        _PanelStepper
            Stepper at the start of the march.
        """
        if backend not in cls._backends or settings.panel_kutta not in ("morino", "pressure"):
            raise InputError("The panel march needs compatible kernels and Morino or pressure Kutta.")
        if prepared is None:
            prepared = _prepare_panel_mesh(
                aircraft, condition, settings, longitudinal=longitudinal, ground=ground, moving_controls=moving_controls,
            )
        if dt is None:
            dt = prepared.dt_default
        solver = PanelSolver(
            prepared.mesh, backend=backend, S_ref=aircraft.S_ref, b_ref=aircraft.b_ref,
            c_ref=aircraft.c_ref, ref_point=aircraft.ref_point, wake_length=settings.panel_wake_length,
            # Keep the original operator for the residual at either LU precision.
            dtype="float64", kutta=settings.panel_kutta,
        )
        kwargs.setdefault("wake_alignment", settings.wake_alignment)
        kwargs.setdefault("froude_krylov", settings.panel_gust_froude_krylov)
        march = cls(solver, condition, dt=dt, strip_area=prepared.strip_area, ground=ground, rig=prepared.rig, **kwargs)
        march.dt_default = prepared.dt_default
        return march

    def save_state(self) -> _PanelState:
        """Save the accepted sample for repeated free-flight trials.

        Wake advection replaces the rows. No trial changes a saved array.
        Copy only the lists, including the stationary influence cache.
        """
        return _PanelState(
            self.step, self.n_initial_wake, self._steady, self._fixed,
            self._shift, self._prev_gust, self._prev_gust2,
            self._prev_gust_uniform, self._prev_gust2_uniform, self._prev_step_uniform,
            self._prev_mu, self._prev2_mu, self._prev_jump,
            self._previous_edge, self._previous_shed, self._rows.copy(),
            self._strengths.copy(), self._age_blocks.copy(), self.solver.mesh,
            None if self._rig is None else self._rig.current,
        )

    def restore_state(self, saved: _PanelState) -> None:
        """Discard a trial without a copy of the dense body or image matrices."""
        self.step, self.n_initial_wake = saved.step, saved.n_initial_wake
        self._steady, self._fixed = saved.steady, saved.fixed
        self._shift, self._prev_gust, self._prev_gust2 = saved.shift, saved.prev_gust, saved.prev_gust2
        self._prev_gust_uniform = saved.prev_gust_uniform
        self._prev_gust2_uniform = saved.prev_gust2_uniform
        self._prev_step_uniform = saved.prev_step_uniform
        self._prev_mu, self._prev2_mu = saved.prev_mu, saved.prev2_mu
        self._prev_jump = saved.prev_jump
        self._previous_edge, self._previous_shed = saved.previous_edge, saved.previous_shed
        self._rows, self._strengths = saved.rows.copy(), saved.strengths.copy()
        self._age_blocks = saved.age_blocks.copy()
        if self._rig is not None and self._rig.current != saved.angles:
            # A trim probe can change the mesh before the initial wake solve.
            # Restore the accepted control geometry. The next trial supplies
            # the ground plane for its own pose.
            mesh = saved.mesh
            moved = _move_geometry(self.solver, mesh, *_proposed_geometry(self.solver, mesh))
            self._te = mesh.nodes[mesh.wake_edges[:, 2:]]
            self._rig.current = saved.angles
            if saved.step == 0:
                self._body, self._sources = self._system(self.solver.body_verts)
            else:
                self._update_blocks(moved, self.solver.body_verts, self._body, self._sources)
            self._plane = self._lu = None

    def _strip_order(self):
        """Map full wake arrays to the order of the strip loads."""
        solver = self.solver
        return np.argsort(solver._full_mesh.strip[solver._full_wake.wake_up])

    def wake_corners(self) -> np.ndarray:
        """Return mean-frame wake corners [m] with the attached row first."""
        if self._previous_shed is None:
            return np.empty((0, len(self.strip_area), 4, 3))
        first = self._wake_row(self._previous_edge, self._previous_shed)
        rows = np.stack([first, *reversed(self._rows)])
        rows += self._shift + self.solver.ref_point
        if self.solver.mesh.half:
            image = mirror_points_y(rows[:, :, [0, 3, 2, 1]])
            rows = np.concatenate((rows, image), axis=1)
        return rows[:, self._strip_order()]

    def wake_strengths(self) -> np.ndarray:
        """Return wake doublet jumps [m^2/s] in the order of wake_corners()."""
        if self._previous_shed is None:
            return np.empty((0, len(self.strip_area)))
        rows = np.stack([self._prev_jump, *reversed(self._strengths)])
        if self.solver.mesh.half:
            rows = np.tile(rows, 2)
        return rows[:, self._strip_order()]

    def _system(self, panels):
        """Return C and either B [m] or its products with six unit sources."""
        solver = self.solver
        mirror = mirror_panels_y(panels) if solver.mesh.half else None
        if not self._dense_sources:
            return solver._pair_system(panels, mirror, 1.0, range(6))
        # Assemble trim in the same panel order as the steady solver.
        # A spatial field or hinge rate need not be a sum of the six rigid onsets.
        return self._block(solver.centroids, panels, mirror)

    def _block(self, points, panels, mirror):
        """Return one block of C and B [m] with its symmetry image."""
        b, c = self.solver._matrices(points, panels)
        if mirror is not None:
            bm, cm = self.solver._matrices(points, mirror)
            b += bm
            c += cm
        return c, b

    def _update_blocks(self, moved, panels, c, b):
        """Refresh moved rows and the remaining entries of moved columns."""
        points = self.solver.centroids
        ids = np.arange(len(panels))
        partner = self._rig.partner if panels is self.solver.body_verts else None
        if partner is not None:
            # Opposite corner orders can give different round-off near
            # the trailing edge. The time difference amplifies this error.
            # Reuse the influences only for exact pairs. The two halves
            # still have independent unknowns and can have different loads.
            ids = ids[ids < partner]
        for rows, cols in ((ids[moved[ids]], np.arange(len(panels))), (ids[~moved[ids]], np.flatnonzero(moved))):
            if not len(rows) or not len(cols):
                continue
            block = panels[cols]
            mirror = mirror_panels_y(block) if self.solver.mesh.half else None
            cc, bb = self._block(points[rows], block, mirror)
            target = np.ix_(rows, cols)
            c[target], b[target] = cc, bb
            if partner is not None:
                image = np.ix_(partner[rows], partner[cols])
                c[image], b[image] = cc, bb

    def _plane_in_body(self, rot, x, z):
        """Return the plane normal and offset [m] in the proposed body axes."""
        normal = self.ground.normal
        local = normal @ rot
        level = self.ground.offset + (local - normal) @ self.solver.ref_point - z
        # With an explicit plane the mean stream can have a normal part.
        # Use the same parallelism test as PanelSolver._ground_wake_dir.
        slope = normal @ self._axes[0]
        if abs(slope) > 1e-12:
            level -= x * slope
        return local, level

    def min_ground_clearance(
        self, *, x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0, controls=None,
    ) -> tuple[float, np.ndarray] | None:
        """Get the least height [m] and its mean-frame point [m] without a solve.

        Use the translations [m], angles [rad] and control commands [rad]
        of advance(). Return None in free air. A nonpositive height means
        that the flight must stop before this sample.
        """
        if self.ground is None:
            return None
        mesh = self.solver._full_mesh
        if self._rig is not None:
            mesh, _ = self._rig.pose(self.solver.mesh, controls or {}, {})
        rot = _rotation_matrix_321(roll, pitch, yaw)
        normal, level = self._plane_in_body(rot, x, z)
        nodes = mesh.nodes
        if mesh.half:
            nodes = np.vstack((nodes, mirror_points_y(nodes)))
        heights = nodes @ normal - level
        index = int(np.argmin(heights))
        ref = self.solver.ref_point
        point = ref + np.array([x, y, z]) @ self._axes + rot @ (nodes[index] - ref)
        return float(heights[index]), point

    def _body_plane(self, rot, x, z, mesh=None):
        """Check the pose and return the body plane and clearance [m]."""
        if self.ground is None:
            return None, None
        local, level = self._plane_in_body(rot, x, z)
        nodes = self.solver._full_mesh.nodes if mesh is None else mesh.nodes
        clearance = check_ground_clearance(nodes, local, level)
        if mesh is not None and mesh.half:
            clearance = min(clearance, check_ground_clearance(mirror_points_y(nodes), local, level))
        return (local, level), clearance

    def _set_ground(self, plane, moved=None):
        """Factor the sum of real and image C once per relative pose."""
        solver = self.solver
        if plane is None:
            if moved is not None or self._lu is None:
                self._lu = solver._factorize(self._body.copy(order="F"))
            return
        same = self._plane is not None and plane[1] == self._plane[1] and np.array_equal(plane[0], self._plane[0])
        if same and moved is None:
            return
        image = reflect_panels_plane(solver.body_verts, *plane)
        if same:
            self._update_blocks(moved, image, self._image_body, self._image_sources)
            c = self._image_body + self._body
        else:
            c, self._image_sources = self._system(image)
            if self._rig is not None:
                self._image_body = c
                c = c + self._body
            else:
                c += self._body
        self._lu = solver._factorize(np.asfortranarray(c))
        self._plane = plane

    def _source_rhs(self, weights, sigma):
        """Apply the real and image source operators [m^2/s]."""
        vector = sigma if self._dense_sources else weights
        rhs = -(self._sources @ vector)
        if self.ground is not None:
            rhs -= self._image_sources @ vector
        return rhs

    def _wake_matrix(self, panels):
        """Include the current images of the attached or shed panels [m]."""
        solver = self.solver
        half = solver.mesh.half
        if solver.backend in ("numba", "tenuon") and (half or self._plane is not None):
            # Sum every set in one kernel call. The kernel adds the sets
            # left to right, as the separate calls below, so the bits stay.
            if solver.backend == "tenuon":
                from ventorum.panel3d.kernels_tenuon import doublet_pair_sets_tenuon as doublet_sets
            else:
                from ventorum.panel3d.kernels_numba import doublet_pair_sets_numba as doublet_sets

            sets = [panels]
            if half:
                sets.append(mirror_panels_y(panels))
            if self._plane is not None:
                image = reflect_panels_plane(panels, *self._plane)
                sets.append(image)
                if half:
                    sets.append(mirror_panels_y(image))
            return doublet_sets(solver.centroids, sets, far_ratio=solver.far_ratio)
        d = solver._doublet(solver.centroids, panels)
        if half:
            d += solver._doublet(solver.centroids, mirror_panels_y(panels))
        if self._plane is not None:
            image = reflect_panels_plane(panels, *self._plane)
            d += solver._doublet(solver.centroids, image)
            if half:
                d += solver._doublet(solver.centroids, mirror_panels_y(image))
        return d

    def _solve(self, rhs, first):
        """Return Morino doublets [m^2/s] and optional wake sensitivities [-]."""
        solver = self.solver
        if first is None:
            return solver._lu_solve(self._lu, rhs), None
        # If E takes the upper minus lower jump, solve (C + D E) mu = rhs.
        # Use the same LU of C for both y = C^-1 rhs and Z = C^-1 D.
        d = self._wake_matrix(first)
        solution = solver._lu_solve(self._lu, np.column_stack((rhs, d)))
        y, z = solution[:, 0], solution[:, 1:]
        up, lo = solver.wake.wake_up, solver.wake.wake_lo
        strips = np.eye(len(up)) + (z[up] - z[lo])
        if self._pressure_kutta:
            # -(C + D E)^-1 D = -Z (I + E Z)^-1. Use the same strip solve.
            cols = np.linalg.solve(strips, np.column_stack((y[up] - y[lo], np.eye(len(up)))))
            return y - z @ cols[:, 0], -z @ cols[:, 1:]
        return y - z @ np.linalg.solve(strips, y[up] - y[lo]), None

    def _edge_values(self, values, indices):
        """Select the rows of the edge stencil for the strip solve."""
        return values[indices]

    def _fit_pressure(self, mu, sensitivity, onset, prev=None, prev2=None, slide=None):
        """Fit the new wake and return the pressure solution and edge gradient [m/s].

        Restrict the surface operator to the edge rows. Fold the columns of
        a mirrored panel onto its independent doublet. Rebuild the stencil
        from the current geometry after a control moves.
        """
        ids = self._edge_ids
        rows = (3 * ids[:, None] + np.arange(3)).ravel()
        op = self.solver._grad_op[rows].tocsr()
        columns = np.unique(op.indices)
        op = op[:, columns]
        columns %= len(mu)
        take = self._edge_values
        grad = (op @ take(mu, columns)).reshape(-1, 3)
        n = len(ids) // 2
        if sensitivity is None:
            # At an impulsive start the attached row has zero area.
            # Only the direct term in the common edge fit remains.
            z = np.zeros((len(ids), n))
            g_z = np.zeros((len(ids), 3, n))
        else:
            z = take(sensitivity, ids)
            g_z = (op @ take(sensitivity, columns)).reshape(len(ids), 3, n)
        value = take(mu, ids)
        if prev is None:
            rate, alpha = np.zeros_like(value), 0.0
        else:
            last = take(prev, ids)
            rate, alpha = (value - last) / self.dt, 1 / self.dt
            if prev2 is not None:
                rate = (3 * (value - last) - (last - take(prev2, ids))) / (2 * self.dt)
                alpha = 1.5 / self.dt
        return _unsteady_pressure(
            self.solver, value, z, grad, g_z, take(onset, ids), self.speed, rate, alpha,
            None if slide is None else take(slide, ids),
        )

    def _old_wake_rhs(self, rhs, origin, rot):
        """Subtract the potential of the shed rows [m^2/s] in bounded blocks."""
        solver = self.solver
        # Only the current block needs the transform to body coordinates.
        size = self._block_rows
        if self._fixed and len(self._rows) <= size:
            # A stationary wing sees the same row at the same age. Only
            # the oldest row reaches a new age at this step.
            if self._rows:
                oldest = self._rows[0] - origin + solver.ref_point
                self._age_blocks.append(self._wake_matrix(oldest))
                for block, strength in zip(self._age_blocks, reversed(self._strengths)):
                    rhs -= block @ strength
            return
        self._age_blocks.clear()
        for i in range(0, len(self._rows), size):
            panels = np.concatenate(self._rows[i:i + size])
            body = (panels - origin) @ rot + solver.ref_point
            rhs -= self._wake_matrix(body) @ np.concatenate(self._strengths[i:i + size])

    def _wake_row(self, edge, back):
        """Join two lines [m] with the panel orientation of the steady wake."""
        row = np.stack((edge[:, 0], back[:, 0], back[:, 1], edge[:, 1]), axis=1)
        row[self._reverse] = row[self._reverse][:, [0, 3, 2, 1]]
        return row

    def _attached_row(self, rhs, origin, rot, starting_sheet):
        """Apply the shed wake to the RHS [m^2/s] and return the attached panels [m]."""
        solver = self.solver
        if not len(self._te):
            return None
        edge = (self._te - solver.ref_point) @ rot.T + origin
        previous = self._previous_edge
        self._previous_edge = edge
        if starting_sheet:
            # Solve the full starting sheet. Store only the part aft of
            # the first shed line so the sheet stays continuous at release.
            length = min(_SHED_FRACTION * self.speed * self.dt, solver.wake_length)
            direction = rot @ self._sheet_dir
            self._previous_shed = edge + length * direction
            self._rows.clear()
            self._strengths.clear()
            if length < solver.wake_length:
                far = edge + solver.wake_length * direction
                self._rows.append(self._wake_row(self._previous_shed, far))
            return self._sheet
        if previous is None:
            return None

        # The old edge has moved with the air. Trace one quarter of the
        # local step along this path.
        shed = edge + _SHED_FRACTION * (previous - edge)
        if self._previous_shed is not None:
            self._rows.append(self._wake_row(shed, self._previous_shed))
            self._strengths.append(self._prev_jump)
            self._old_wake_rhs(rhs, origin, rot)
        self._previous_shed = shed
        return (self._wake_row(edge, shed) - origin) @ rot + solver.ref_point

    def _gust(self, time):
        """Return the uniform gust [m/s] at time [s]."""
        gust = np.asarray(self._uniform_gust(time), dtype=float)
        if gust.shape != (3,) or not np.all(np.isfinite(gust)):
            raise InputError("The uniform gust must give a finite velocity vector [m/s].")
        if self.solver.mesh.half and gust[1] != 0:
            raise InputError("Use a full mesh for a lateral gust.")
        return gust

    def _shift_gust_history(self, gust):
        """Move the gust [m/s] of this sample and its uniformity flags one time level back.

        The CPU and the CUDA march call this at the end of an accepted sample.
        """
        self._prev_gust2, self._prev_gust = self._prev_gust, gust.copy()
        self._prev_gust2_uniform, self._prev_gust_uniform = (
            self._prev_gust_uniform, self._gust_uniform_now
        )
        self._prev_step_uniform = self._step_uniform_now

    def _samples_agree(self, values):
        """Return True if the field values [m/s] at the body samples equal the pivot value.

        The last row is the pivot sample. The limit is 1e-12 of the speed.
        """
        return bool(np.max(np.abs(values[:-1] - values[-1])) <= 1e-12 * self.speed)

    def _uniform_inside_step(self, samples, time):
        """Return False if the field disagrees over the samples inside the last step.

        A frozen field that convects with the stream moves ``U dt`` [m] in
        one step. If that is longer than the extent of the samples along the
        free stream, a gust front can cross every sample between two time
        levels, and both levels then see a field that is uniform over the
        samples. Evaluate the field at the current samples [m] at
        intermediate times [s] inside the step, so that the front moves
        less than that extent between two evaluations. A step that is
        shorter than the transit time needs no intermediate evaluation.
        A gust of the package can carry its own front speed [m/s]; use the
        larger of that speed and the stream speed. The front speed of a gust
        function of the user is not known: the check then uses the stream
        speed.
        """
        along = samples @ self.wind[0]
        extent = float(np.max(along) - np.min(along))
        if extent <= 0.0:
            return True
        speed = max(self.speed, abs(float(getattr(self._field, "_V_inf", None) or 0.0)))
        n_sub = int(np.floor(speed * self.dt / extent)) + 1
        for k in range(1, n_sub):
            if not self._samples_agree(self._sample_field(samples, time - k * self.dt / n_sub)):
                return False
        return True

    def _gust_acceleration(self, gust, field, samples=None, time=0.0):
        """Return the uniform-gust acceleration [m/s^2] of this sample, or None.

        Use the same second-order backward difference as the doublet rate:
        zero at the first sample, a backward difference at the second and
        the three-point formula later. The term applies to uniform gusts
        only, and a spatially varying gust field skips it: the field must
        agree over its samples (the panel centroids and the pivot [m]) at
        every time level that the backward difference uses, and inside
        every step between those levels (see :meth:`_uniform_inside_step`).
        A non-uniform gust has no first-order background acceleration, and
        a convected front must not enter the difference. A skipped term sets
        ``fk_skipped``, which gives the trust note.
        """
        uniform = True
        if field is not None and len(field) > 1:
            uniform = self._samples_agree(field)
        # The step from the previous level matters only when both of its
        # levels agree; else the difference that uses it is skipped anyway.
        inside = True
        if (samples is not None and len(samples) > 1 and uniform
                and self.step >= 1 and self._prev_gust_uniform):
            inside = self._uniform_inside_step(samples, time)
        self._gust_uniform_now = uniform
        self._step_uniform_now = inside
        used_uniform = uniform
        if self.step >= 1:
            used_uniform = used_uniform and self._prev_gust_uniform and inside
        if self.step >= 2:
            used_uniform = used_uniform and self._prev_gust2_uniform and self._prev_step_uniform
        if not used_uniform:
            self.fk_skipped = True
            return None
        if self.step == 0:
            return np.zeros(3)
        if self.step == 1:
            return (gust - self._prev_gust) / self.dt
        return (3 * gust - 4 * self._prev_gust + self._prev_gust2) / (2 * self.dt)

    def _froude_krylov_load(self, rot, accel):
        """Return the Froude-Krylov force [N] and moment [N m], or None.

        The force is density times volume times the gust acceleration,
        ``rho V dw/dt``, and it acts at the volume centroid. This is the
        pressure-gradient part of the force on a body in a slowly varying
        stream, separate from the added-mass part (J. N. Newman, Marine
        Hydrodynamics, 40th anniversary edition, MIT Press, 2018, chapter 4,
        section 4.17, equation (151)).
        """
        if accel is None:
            return None
        if self._rig is None:
            volume, centroid = self._body_volume, self._body_centroid
        else:
            volume, centroid = _body_volume_and_centroid(self.solver._full_mesh)
        force = (self.rho * volume) * accel
        arm = rot @ (centroid - self.solver.ref_point)
        return force, np.cross(arm, force)

    def _sample_field(self, points, time):
        """Evaluate the field [m/s] on both sides of a symmetry plane."""
        if not self.solver.mesh.half:
            return _eval_gust(self._field, points, time)
        pair = np.vstack((points, mirror_points_y(points)))
        right, left = np.split(_eval_gust(self._field, pair, time), 2)
        if not np.array_equal(right, mirror_points_y(left)):
            raise InputError("Use a full mesh for an asymmetric gust.")
        return right

    def _parallel(self, velocity):
        """Return the part of a uniform gust [m/s] that convects the wake."""
        if self.ground is None:
            return velocity
        normal = self.ground.normal
        return velocity - (velocity @ normal) * normal

    def _advect_field(self):
        """Move the old edge, shed line and all older corners [m] by RK4."""
        if self._previous_edge is None:
            return False
        # Field coordinates have a fixed origin at the mean pivot. Pack
        # pairs of corners for the same RK4 stages as the lattice march.
        parts = [self._previous_edge]
        if self._previous_shed is not None:
            parts.append(self._previous_shed)
        parts.extend(self._rows)
        ref = self.solver.ref_point
        ns = len(self._te)
        points = np.concatenate([p.reshape(-1, ns, 2, 3) for p in parts]) + ref
        base = np.broadcast_to(self._convection, (ns, 3))
        disturbed = False

        def field(p, time):
            nonlocal disturbed
            if time < 0:
                return np.zeros_like(p)
            velocity = self._sample_field(p, time)
            disturbed |= bool(np.any(velocity))
            return velocity

        _advect_wake_nodes_rk4(
            points[:, :, 0], points[:, :, 1], len(points), base, field,
            (self.step - 1) * self.dt, self.dt, self.ground,
        )
        if self.ground is not None:
            check_ground_clearance(points, self.ground.normal, self.ground.offset)
        # Keep the old arrays intact for a free-flight retry. Unpack
        # views of the new buffer in the same order as the input.
        moved = points - ref
        self._previous_edge = moved[0]
        if self._previous_shed is not None:
            self._previous_shed = moved[1]
            self._rows = list(moved[2:].reshape(len(self._rows), ns, 4, 3))
        return disturbed

    def _start_steady(self, gust):
        """Solve one mean sample before a disturbance at time zero."""
        # The gust is zero before time zero. A uniform gust uses Simpson's
        # rule. A field moves the initial sheet in the first RK4 step.
        origin = np.zeros(3) if self._field is not None else self.dt * (self._convection + self._parallel(gust) / 6)
        plane, _ = self._body_plane(np.eye(3), 0, 0)
        self._set_ground(plane)
        weights = np.r_[self._stream, np.zeros(3)]
        rhs = self._source_rhs(weights, self.solver._unit_sigma @ weights)
        sheet = self._attached_row(rhs, origin, np.eye(3), starting_sheet=True)
        mu, sensitivity = self._solve(rhs, sheet)
        wake = self.solver.wake
        if self._pressure_kutta:
            onset = np.einsum("i,ijk->jk", weights, self.solver._v_unit)
            result, _ = self._fit_pressure(mu, sensitivity, onset)
            mu = mu + sensitivity @ result.delta
        self._prev_mu = mu
        self._prev_jump = mu[wake.wake_up] - mu[wake.wake_lo]
        if self._pressure_kutta:
            self._prev_jump += result.delta
        if self._rows:
            self._strengths.append(self._prev_jump)
        if self._pressure_kutta:
            return result.n_iters, result.residual, result.converged
        return None

    def advance(
        self, *, x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0,
        x_dot=0.0, y_dot=0.0, z_dot=0.0, roll_dot=0.0, pitch_dot=0.0, yaw_dot=0.0,
        controls=None, controls_dot=None,
    ) -> _PanelLoads:
        """Solve at the next sample, starting at time zero.

        Parameters
        ----------
        x, y, z : float
            Pivot translation along the mean flight axes [m]. In ground
            effect z follows the ground normal.
        roll, pitch, yaw : float
            Intrinsic 3-2-1 angles [rad], with the signs of Cl, Cm and Cn.
        x_dot, y_dot, z_dot : float
            Pivot velocity along the same axes [m/s].
        roll_dot, pitch_dot, yaw_dot : float
            Euler angle rates [rad/s].
        controls, controls_dot : mapping of str to float, optional
            Absolute control angles [rad] and rates [rad/s]. Omitted
            values use the aircraft trim angles and zero rates. The
            stepper does not calculate the rates from the angles. Supply
            rates that agree with the angle history. If an angle changes
            with a zero rate, the surface moves without hinge velocity.

        Returns
        -------
        _PanelLoads
            Surface fields, strip lift and integrated loads.
        """
        solver = self.solver
        if solver.mesh.half and any((y, roll, yaw, y_dot, roll_dot, yaw_dot)):
            raise InputError("Use a full mesh for lateral motion, roll or yaw.")
        rot = _rotation_matrix_321(roll, pitch, yaw)
        rig = self._rig
        mesh = None
        if rig is not None:
            mesh, angles = rig.pose(solver.mesh, controls or {}, controls_dot or {})
        elif controls or controls_dot:
            raise InputError("Declare moving controls when building the panel stepper.")
        plane, clearance = self._body_plane(rot, x, z, mesh)
        omega = _angular_velocity_321(pitch, yaw, roll_dot, pitch_dot, yaw_dot)
        offset = np.array([x, y, z]) @ self._axes
        velocity = np.array([x_dot, y_dot, z_dot]) @ self._axes
        time = self.step * self.dt
        gust = mid = np.zeros(3)
        shift = time * self._convection
        if self._uniform_gust is not None:
            gust = self._gust(time)
            if self.step:
                # For a spatially uniform gust, RK4 reduces to Simpson's rule.
                mid = self._gust((self.step - 0.5) * self.dt)
                avg = (self._prev_gust + 4 * mid + gust) / 6
                shift = self._shift + self.dt * (self._convection + self._parallel(avg))
        # Only the uniform gust belongs to the six rigid onsets. The
        # field sample at the pivot below is for the load report.
        weights = np.concatenate((
            (self._stream + gust - velocity) @ rot, (omega @ rot) * [-1, 1, -1],
        ))
        at_rest = (not np.any(gust) and not np.any(mid)
                   and not any((x, y, z, roll, pitch, yaw, x_dot, y_dot, z_dot, roll_dot, pitch_dot, yaw_dot)))
        centres = solver.centroids
        material = grid = field = samples = None
        if rig is not None:
            material, grid = rig.velocities(mesh, angles, controls_dot or {})
            at_rest = at_rest and angles == rig.trim and not np.any(material)
            if mesh is not solver.mesh:
                full, geom = _proposed_geometry(solver, mesh)
                centres = geom.centroid[:len(centres)]
        if self._field is not None:
            pivot = solver.ref_point + offset
            points = pivot + (centres - solver.ref_point) @ rot.T
            samples = np.vstack((points, pivot))
            field = self._sample_field(samples, time)
            gust = field[-1]
            at_rest = at_rest and not np.any(field)
            shift = np.zeros(3)

        # Start from trim before a command at time zero moves the edge.
        # A field can reach the old sheet before it reaches the body.
        initial = None
        if self._steady and self.step == 0 and (not at_rest or self._field is not None):
            initial = self._start_steady(gust)
        moved = None
        if rig is not None and mesh is not solver.mesh:
            moved = _move_geometry(solver, mesh, full, geom)
            self._te = mesh.nodes[mesh.wake_edges[:, 2:]]
            rig.current = angles
        if self._froude_krylov:
            accel = self._gust_acceleration(gust, field, samples, time)
            self._fk_load = self._froude_krylov_load(rot, accel)
            at_rest = at_rest and not np.any(accel)
        else:
            self._fk_load = None
        loads = self._advance_sample(
            rot, offset, shift, weights, gust, at_rest, plane, clearance, moved, material, grid, field,
        )
        loads.initial_kutta = initial
        return loads

    def _advance_sample(self, rot, offset, shift, weights, gust, at_rest, plane, clearance, moved, material, grid, field):
        """Apply the body motion and solve one sample on the CPU."""
        solver, rig = self.solver, self._rig
        if rig is not None:
            self._grid_velocity = grid
        if moved is not None:
            self._update_blocks(moved, solver.body_verts, self._body, self._sources)
        self._set_ground(plane, moved)
        onset = np.einsum("i,ijk->jk", weights, solver._v_unit)
        if rig is not None:
            # The steady construction deforms the panels at the hinge
            # notch and on the ramps. Take the normal velocity from the
            # moving grid, so the sources match the discrete surface.
            # Keep the tangential hinge velocity for the pressure.
            normals = solver.normals
            material = material + normals * np.sum((grid - material) * normals, axis=1)[:, None]
            onset -= material
        if self._field is not None:
            onset += field[:-1] @ rot
            disturbed = self._advect_field()
            at_rest = at_rest and not disturbed
            if self.step == 0 and at_rest:
                self._prev_mu = None
        sigma = -np.sum(onset * solver.normals, axis=1) if self._dense_sources else solver._unit_sigma @ weights
        rhs = self._source_rhs(weights, sigma)
        origin = offset - shift
        self._fixed = self._fixed and at_rest
        # Keep the finite, flat steady wake compressed up to the first
        # disturbance. Release it as a single material row at that point.
        steady = self._steady and at_rest and (self.ground is not None or not np.any(self._convection[1:]))
        starting_sheet = steady or (self._steady and self._prev_mu is None)
        first = self._attached_row(rhs, origin, rot, starting_sheet)
        mu, sensitivity = self._solve(rhs, first)
        if self._pressure_kutta:
            # A compressed sheet is the same steady boundary condition
            # at every sample. Its material derivative is exactly zero.
            result, edge_grad = self._fit_pressure(
                mu, sensitivity, onset, None if starting_sheet else self._prev_mu, self._prev2_mu,
                None if rig is None else grid - material,
            )
            if sensitivity is not None:
                mu = mu + sensitivity @ result.delta
        jump = mu[solver.wake.wake_up] - mu[solver.wake.wake_lo]
        if self._pressure_kutta:
            jump += result.delta
        if self._prev_mu is None:
            mu_dot = np.zeros_like(mu)
        elif self._prev2_mu is None:
            mu_dot = (mu - self._prev_mu) / self.dt
        elif rig is not None or self._pressure_kutta:
            # Difference first so a held deflection gives exactly zero.
            mu_dot = (3 * (mu - self._prev_mu) - (self._prev_mu - self._prev2_mu)) / (2 * self.dt)
        else:
            mu_dot = (3 * mu - 4 * self._prev_mu + self._prev2_mu) / (2 * self.dt)
        full_mu = np.tile(mu, 2) if solver.mesh.half else mu
        gradient = surface_gradient(solver._grad_op, full_mu)[:len(mu)]
        if self._pressure_kutta:
            gradient[self._edge_ids] = edge_grad
        surface, cp = compute_surface_velocity_and_cp(
            onset, solver.normals, gradient, self.speed, rates=True,
        )
        cp += (2 / self.speed**2) * mu_dot
        if rig is not None:
            # Convert the derivative along the grid to a material derivative.
            cp -= (2 / self.speed**2) * np.sum((self._grid_velocity - material) * gradient, axis=1)
        loads = self._loads(rot, gust, cp, surface, sigma, mu, mu_dot, jump, onset, clearance)
        if self._pressure_kutta:
            loads.record_kutta(result, cp[solver.wake.wake_up] - cp[solver.wake.wake_lo])
        self._prev_jump = jump.copy()
        if starting_sheet and self._rows:
            self._strengths.append(self._prev_jump)
        if self.step == 0:
            self.n_initial_wake = len(self._rows) + int(self._previous_shed is not None)
        self._steady = steady
        self._prev2_mu, self._prev_mu = self._prev_mu, mu.copy()
        self._shift_gust_history(gust)
        self._shift = shift
        self.step += 1
        return loads

    def _loads(self, rot, gust, cp, surface, sigma, mu, mu_dot, jump, onset, clearance):
        """Rotate the net force [N] and moment [N m] to mean geometry axes."""
        solver = self.solver
        full_cp = np.tile(cp, 2) if solver.mesh.half else cp
        geom = solver._full_geom
        forces = (-self.q_inf * full_cp * geom.area)[:, None] * geom.normal
        force = rot @ forces.sum(axis=0)
        moment = rot @ np.cross(solver._moment_points - solver.ref_point, forces).sum(axis=0)
        fk = self._fk_load
        if fk is not None:
            force = force + fk[0]
            moment = moment + fk[1]
        scale = self.q_inf * solver.S_ref
        cd, cy, cl = self.wind @ force / scale
        strip_cl = np.empty(0)
        if self.strip_area.size:
            strips = solver._full_mesh.strip
            keep = strips >= 0
            lift = forces[keep] @ (self.wind[2] @ rot)
            strip_cl = np.bincount(strips[keep], weights=lift) / (self.q_inf * self.strip_area)
        return _PanelLoads(
            CL=float(cl), CD=float(cd), CY=float(cy),
            Cl=float(-moment[0] / (scale * solver.b_ref)),
            Cm=float(moment[1] / (scale * solver.c_ref)),
            Cn=float(-moment[2] / (scale * solver.b_ref)),
            F_tot=force, M_tot=moment, strip_cl=strip_cl, gust_ref=gust,
            mu=mu, mu_w=jump, mu_dot=mu_dot, sigma=sigma, velocity=surface, cp=cp,
            peak_onset_speed=float(np.sqrt(np.max(np.sum(onset**2, axis=1)))), clearance=clearance,
        )
