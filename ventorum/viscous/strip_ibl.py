"""Strip integral boundary layers with displacement feedback on a Morino wing.

Use the strip interaction of Kjelgaard and Thomas (1979, NASA TM-80088)
and the defect form of Veldman (2005, Eq. 9). The local law is the
diagonal strip block of the steady source response. The section equations
and sharp wake start are those of Ventorum-2D (Drela and Giles, 1987,
Drela, 1989). All lengths are in m. The speed scale is V_inf [m/s].
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ventorum.aero.system import freestream_direction, has_rates
from ventorum.core import _thick_wing, trust
from ventorum.core.datatypes import FlightCondition
from ventorum.core.errors import InputError
from ventorum.geometry.lattice import surface_reference_line
from ventorum.panel2d import coupling, vii, viscous
from ventorum.panel2d.solver import panel_layout
from ventorum.solvers.factory import make_solver
from ventorum.solvers.lattice_base import as_aircraft
from ventorum.solvers.panel3d import (
    _BACKEND_OPTIONS,
    _auto_cpu_backend,
    _max_onset_speed,
    _option,
    _panel_section_polygons,
)
from ventorum.viscous.alpha_correction import (
    REFINEMENT_FLOOR_PANEL,
    _PanelCoupling,
    _record_refinement,
    strip_reynolds_number,
)
from ventorum.viscous.strip_panel import StripPanel

_N_WAKE = 30  # Ventorum-2D default, over one reference chord.
_MIN_INTERVALS = 40  # Layer intervals per side on the panel section.
# Upper bound of the Aitken factor on the pressure Kutta path [1]. The
# exact Kutta Newton leaves a strong global mode of the outer fixed
# point, so the requested factor alone is too small. Measured on eight
# cases (cambered wing 0 to 8 deg, ground, rates, swept tapered wing,
# sideslip) with bounds 1, 2, 3 and 5: 5 took no more sweeps than 3 in
# any case and nine fewer on the slowest one (cambered wing at 8 deg:
# 25 against 34); the converged loads agree within the tolerance. Bounds
# above 5 were not measured.
_PRESSURE_AITKEN_UPPER = 5.0
# Refusal threshold, not an operating envelope. A two-grid convergence
# screen on a swept rectangular wing at 2 deg only set these limits.
# Convergence can fail inside them at other incidences and on finer grids.
_SWEEP_RANGE_DEG = (-5.0, 20.0)
# Note of a V2 result with body rates, or with a rolling or yawing moment of
# the profile-drag force (sideslip or an asymmetric aircraft). The pressure moments come from a field
# with the displacement sources, so they hold part of the profile drag as form
# drag; the profile-drag force holds all of it (friction and form drag).
# Measured on the AR 4 closed NACA 0012 wing (2 x 20 panels, 4 deg, Re 1e6):
# the near-field pressure drag exceeds the Trefftz drag by 6.57e-4, against
# -1.26e-4 for the inviscid solve on the same mesh, so 7.8e-4 (11.7 % of CDp)
# is form drag in the pressure field. The pressure part of dCn/dr moves from
# +6.1e-6 (inviscid) to -5.9e-6 per rad/s, 5.9 % of the total -2.0e-4; the
# form-drag fraction of the profile-force part is 11.3 % of the total.
_RATE_FORM_DRAG_NOTE = (
    "V2 adds the moments of the strip profile-drag force to the pressure moments. "
    "The pressure field already holds part of the profile drag as form drag (about 12 % of CDp on an "
    "AR 4 NACA 0012 test wing at 4 deg). The moments can thus count that part twice: up to "
    "about 6 to 12 % of the yaw damping Cn_r on that wing, and a similar part of Cn in sideslip."
)
# Smallest rolling or yawing moment coefficient [-] of the profile-drag force
# that gives the note. A symmetric case has round-off only (below 1e-15).
_LATERAL_PROFILE_MOMENT_FLOOR = 1e-10


def _check_sweep(surface):
    """Refuse a segment outside the quarter-chord sweep threshold [deg].

    Check the signed sweep of each untwisted segment. The threshold
    comes from a convergence screen at 2 deg incidence only. A segment
    inside it can still fail to converge.
    """
    sections = sorted(surface.sections, key=lambda section: section.y_frac)
    eta = np.array([section.y_frac for section in sections])
    chord = np.array([section.chord for section in sections])
    x, y, z = surface_reference_line(surface, eta)
    dx = np.diff(x + 0.25 * chord)
    span = np.hypot(np.diff(y), np.diff(z))
    angle = np.degrees(np.arctan2(dx, span))
    low, high = _SWEEP_RANGE_DEG
    # Allow round-off in the projection at the two limits.
    if np.any((angle < low - 1e-12) | (angle > high + 1e-12)):
        raise InputError(f"V2 requires quarter-chord sweep from {low:g} to {high:g} deg "
                         f"on every segment of {surface.name}.")


def _smooth_centres(length):
    """Filter signed velocities [-] once on the arc grid [m].

    Use the three-point filter of R. Shapiro (1970). For unequal
    intervals, interpolate the two neighbours at the centre in arc
    length. This preserves a linear velocity through stagnation.
    """
    d = 0.5 * (length[:-1] + length[1:])
    f = np.eye(len(length))
    i = np.arange(1, len(length) - 1)
    f[i, i] = 0.5
    f[i, i - 1] = 0.5 * d[1:] / (d[1:] + d[:-1])
    f[i, i + 1] = 0.5 * d[:-1] / (d[1:] + d[:-1])
    return f


def _node_map(length, sharp=True):
    """Interpolate signed speeds from panel centres to nodes in arc length [m].

    At the sharp edge fit one common downstream speed to the two
    adjacent centres. Keep the original centre difference as a diagnostic.
    This condition applies to the layer only. The panel pressure is unchanged.
    A blunt edge has two independent trailing-edge nodes.
    """
    n = len(length)
    a = np.zeros((n + 1, n))
    j = np.arange(n - 1)
    f = length[:-1] / (length[:-1] + length[1:])
    a[j + 1, j] = 1 - f
    a[j + 1, j + 1] = f
    if sharp:
        a[0, 0], a[0, -1] = 0.5, -0.5
        a[-1] = -a[0]
    else:
        a[0, 0] = 1.0
        a[-1, -1] = 1.0
    return a


def _te_gap(nodes):
    """Return the trailing-edge gap normal to the bisector [m].

    Use the same definition as the 2D coupling
    (:func:`ventorum.panel2d.coupling.build_coupling_system`): the gap
    vector between the upper and the lower trailing-edge node, projected on
    the normal of the edge bisector. A sharp edge gives zero.
    """
    vector = nodes[0] - nodes[-1]
    if not np.any(vector):
        return 0.0
    tu = nodes[0] - nodes[1]
    tl = nodes[-1] - nodes[-2]
    bis = tu / np.hypot(*tu) + tl / np.hypot(*tl)
    bis = bis / np.hypot(*bis)
    return float(abs(vector[0] * bis[1] - vector[1] * bis[0]))


@dataclass
class _Strip:
    """One ordered skin row and the wake of its shedding edge."""

    ids: np.ndarray
    section: np.ndarray
    axes: np.ndarray
    chord: float
    length: np.ndarray
    wake_s: np.ndarray
    scale: np.ndarray
    sweep_axis: np.ndarray | None = None
    half_surface: tuple | None = None
    origin: np.ndarray | None = None
    ground_line: tuple | None = None
    length_clean: np.ndarray | None = None
    section_clean: np.ndarray | None = None
    te_gap: float = 0.0
    base_drag: bool = False
    onset_ratio: np.ndarray | None = None

    def set_ground(self, ground):
        """Store the ground line of this strip's section plane [chord].

        Parameters
        ----------
        ground : tuple or None
            Unit ground normal [m] and offset [m] in geometry axes, or
            None in free air. The line is the intersection of the ground
            plane with the section plane: ``n . x = offset``, with the
            normal and the offset in chord units of the clean section.
            A section plane parallel to the ground (a vertical fin, an
            end plate or a 90 deg winglet) has no ground line; the strip
            keeps ground_line None and the layer receives the ground
            through the 3D response. The ground line sets the direction
            of the section wake in ground effect (see :meth:`setup`) and
            the clearance of the swept normal-section start. A strip
            without a line keeps the free-air wake rule. The wake
            direction sets only the reported wake coordinates; the wake
            lengths and the source response do not depend on it.
        """
        if ground is None:
            self.ground_line = None
            return
        normal, offset = ground
        normal = np.asarray(normal, dtype=float)
        projected = np.array([normal @ self.axes[0], normal @ self.axes[1]])
        norm = np.hypot(*projected)
        if norm < 1e-12:
            self.ground_line = None
            return
        self.ground_line = (
            projected / norm,
            float((offset - normal @ self.origin) / (self.chord * norm)),
        )

    def normal_section(self, condition, ncrit, xtr):
        """Build a starting problem normal to the quarter-chord line.

        Use the independence principle of R. T. Jones (1947, NACA
        TN 1402) and J. C. Cooke (1969, ARC CP 1040, appendix 3).
        Project both the chord [m] and the free stream [m/s]. The
        parallel velocity does not enter this two-dimensional solve.
        A strip with images passes the ground line of its section plane
        to the 2D solve, as the strip itself uses it.
        """
        normal = np.cross(self.sweep_axis, self.axes[1])
        chord_ratio = normal @ self.axes[0]
        direction = (freestream_direction(condition.alpha, condition.beta)
                     if self.onset_ratio is None else self.onset_ratio)
        u, w = normal @ direction, self.axes[1] @ direction
        if u <= 0:
            return None
        chord = chord_ratio * self.chord
        re = strip_reynolds_number(condition, chord) * np.hypot(u, w)
        kwargs = {}
        if self.ground_line is not None:
            line, offset = self.ground_line
            scaled = np.array([line[0] / chord_ratio, line[1]])
            norm = np.hypot(*scaled)
            pivot = np.array([0.25 * chord, 0.0])
            # The ground line offset is in chord units of the clean section.
            kwargs = dict(height=float((pivot @ scaled - offset * self.chord) / norm), pivot=tuple(pivot))
            if kwargs["height"] <= 0:
                return None
        try:
            system = coupling.build_coupling_system(
                self.section * [chord_ratio, 1.0], np.degrees(np.arctan2(w, u)),
                chord_ref=chord, n_wake=len(self.wake_s) - 1, **kwargs,
            )
        except InputError:
            return None
        return vii.CaseSetup(system, re, ncrit, xtr)

    def in_plane_onset(self, condition):
        """Return the onset in the section plane of the strip, divided by V_inf [-].

        Without body rates the onset is the free stream. With body rates it
        is the rotation onset of the steady panel solution at the strip
        quarter chord (``onset_ratio``). The norm of the result is the
        in-plane speed ratio of the strip: the layer sees this stream, and
        its wake recovers to it.

        Parameters
        ----------
        condition : FlightCondition
            Flight condition; ``alpha`` and ``beta`` [rad] give the free
            stream when the strip has no rotation onset.

        Returns
        -------
        numpy.ndarray
            Onset components along the chord direction and the section
            normal [-], shape (2,).
        """
        if self.onset_ratio is None:
            return self.axes @ freestream_direction(condition.alpha, condition.beta)
        # The rotation onset of the steady panel solution at this strip
        # (quasi-steady, about the moment reference point).
        return self.axes @ self.onset_ratio

    def bind(self, response, subdivisions=1):
        """Map the local response [-] to the layer stations.

        Keep every original vertex. Interpolate the signed speeds in
        arc length [m] and hold the nearest value at either end. Use
        the mean logarithmic source term of Katz and Plotkin (2001,
        chapter 10) as in the sharp wake of Ventorum-2D. The signed
        skin tangent points against increasing contour distance.
        """
        if self.length_clean is None:
            # A new operator (a ground configuration) can rebind the strip.
            self.length_clean = self.length
            self.section_clean = self.section
        self.length = self.length_clean
        self.section = self.section_clean
        self.block = response[np.ix_(self.ids, self.ids)]
        self.n_skin = len(self.length)
        self.subdivisions = subdivisions
        local = self.block * self.scale
        if subdivisions > 1:
            mid = np.cumsum(self.length) - 0.5 * self.length
            self.length = np.repeat(self.length / subdivisions, subdivisions)
            fine = np.cumsum(self.length) - 0.5 * self.length
            t = np.arange(len(self.length) + 1) / subdivisions
            self.section = np.column_stack([np.interp(t, np.arange(len(x)), x) for x in self.section.T])
            interpolate = np.column_stack([np.interp(fine, mid, col) for col in np.eye(self.n_skin)])
            # A subinterval supplies its fraction of the parent source.
            skin = np.repeat(local[:, :self.n_skin] / subdivisions, subdivisions, axis=1)
            local = np.column_stack([skin, local[:, self.n_skin:]])
        self.layout = panel_layout([self.section])
        sharp = bool(self.layout.sharp[0])
        self.nodes = _node_map(self.length, sharp) @ _smooth_centres(self.length)
        if subdivisions > 1:
            self.nodes = self.nodes @ interpolate
        self.gamma_src = self.nodes @ local[:self.n_skin]
        j = np.arange(1, len(self.length))
        if sharp:
            self.gamma_src[j, j] += 1.0 / (2.0 * np.pi)
            self.gamma_src[j, j - 1] -= 1.0 / (2.0 * np.pi)
        self.q_src = local[self.n_skin:]
        if not sharp:
            # The gap panel carries no viscous source (see vii._source_matrix).
            # Keep its zero column so that the source order is the layout order.
            self.gamma_src = np.insert(self.gamma_src, len(self.length), 0.0, axis=1)
            self.q_src = np.insert(self.q_src, len(self.length), 0.0, axis=1)
        # A layout that is sharp by its tolerance has no base, as in the 2D coupling.
        self.te_gap = 0.0 if sharp else _te_gap(self.section)

    def without_gap(self, sigma):
        """Drop the gap panel of a blunt edge from a layer source vector.

        The source order of the layer is the layout order: the skin
        panels, the gap panel of a blunt edge, then the wake panels. The
        gap panel has no viscous source (see :func:`ventorum.panel2d.vii._source_matrix`).
        """
        if self.layout.sharp[0]:
            return sigma
        n = len(self.length)
        return np.r_[sigma[:n], sigma[n + 1:]]

    def sources(self, sigma):
        """Return area-scaled panel sources [-] from layer flux differences."""
        n = len(self.length)
        sigma = self.without_gap(sigma)
        if self.subdivisions > 1:
            sigma = np.r_[sigma[:n].reshape(self.n_skin, self.subdivisions).mean(axis=1), sigma[n:]]
        return self.scale * sigma

    def setup(self, field, source, condition, ncrit, xtr):
        """Anchor the on-strip interaction to the current wing field [-]."""
        # Remove the current contribution of this strip before Newton
        # adds its new sources. The other strips retain their influence.
        base = field[self.ids] - self.block @ source[self.ids]
        n = self.n_skin
        direction = self.in_plane_onset(condition)
        alpha = np.degrees(np.arctan2(direction[1], direction[0]))
        # In free air the panel wake sources lie along the body x axis, with
        # and without body rates.
        axis = self.axes[:, 0]
        if self.ground_line is not None:
            # The steady panel wake follows the free stream in ground effect,
            # projected into this section plane. It does not depend on the
            # body rates, so the rotation onset does not turn it.
            free = self.axes @ freestream_direction(condition.alpha, condition.beta)
            free_speed = np.hypot(*free)
            if free_speed > 0:
                axis = free / free_speed
        wake = self.section[0] + self.wake_s[:, None] * axis
        system = coupling.CouplingSystem(
            alpha=alpha, nodes=self.section, nodes_ref=self.section, layout=self.layout,
            s=np.r_[0.0, np.cumsum(self.length)], x_over_c=self.section[:, 0] / self.chord,
            gamma_inv=self.nodes @ base[:n], gamma_src=self.gamma_src, q_inv=base[n:], q_src=self.q_src,
            wake_nodes=wake, wake_len=np.diff(self.wake_s), panel_len=self.length, te_gap=self.te_gap,
            chord_ref=self.chord, e_drag=direction, e_lift=np.array([-direction[1], direction[0]]),
            ground=False, x_ref=(0.25 * self.chord, 0.0),
        )
        # The edge speeds and the boundary-condition field are normalised by
        # V_inf. The chord Reynolds number of V_inf is thus the consistent
        # one: Re_theta = (u_e / V_inf) theta Re_inf / c = u_e theta / nu.
        # The local onset speed enters through the edge speeds; do not
        # multiply the Reynolds number by the onset ratio again.
        re = strip_reynolds_number(condition, self.chord)
        return vii.CaseSetup(system, re, ncrit, xtr, base_drag=self.base_drag)


def _sections(solver, maps, lattice, strips, widths):
    """Match each clean section cut to one skin chain and one shedding edge."""
    mesh = solver.mesh
    edges = {(u, l): i for i, (u, l, *_) in enumerate(mesh.wake_edges)}
    if len(edges) != len(maps):
        raise InputError("V2 needs one skin row and one shedding edge per strip.")
    polygons = _panel_section_polygons(mesh, maps, lattice, strips)
    tangent = np.zeros_like(solver.normals)
    wake_s = np.empty((len(edges), _N_WAKE + 1))
    rows = []
    for (polygon, _), group, strip, width in zip(polygons, maps, strips, widths):
        ids = np.asarray(group, dtype=int)
        upper, lower = (ids[mesh.side[ids] == side] for side in (1, -1))
        skin = np.r_[upper[np.argsort(mesh.chord_index[upper])[::-1]], lower[np.argsort(mesh.chord_index[lower])]]
        k = edges.pop((skin[0], skin[-1]), None)
        if k is None or len(skin) != len(polygon) - 1 or len(np.unique(mesh.strip[skin])) != 1:
            raise InputError("V2 needs an unambiguous section cut and one shedding edge per strip.")
        axes = np.array([lattice.chord_dir[strip], lattice.normal[strip]])
        chord = lattice.chord[strip]
        section = polygon * chord
        step = np.diff(section, axis=0)
        length = np.linalg.norm(step, axis=1)
        # The contour goes from the upper trailing edge to the nose.
        # Ventorum-2D takes the opposite tangent as positive.
        tangent[skin] = -(step @ axes) / length[:, None]
        wl = coupling.wake_spacing(0.5 * (length[0] + length[-1]), chord, _N_WAKE)
        wake_s[k] = np.r_[0.0, np.cumsum(wl)]
        indices = np.r_[skin, len(tangent) + k * _N_WAKE + np.arange(_N_WAKE)]
        # Lighthill (1958). A panel receives width times the outgoing
        # minus incoming volume defect, also on the stagnation panel.
        # Twist can change the projected width of the wake sheet. Scale
        # its strengths to carry the same strip flux as the skin.
        edge = solver.wake.p_right[k] - solver.wake.p_left[k]
        wake_width = np.hypot(edge[1], edge[2])
        if wake_width <= 0:
            raise InputError("V2 requires a positive wake width at each shedding edge.")
        scale = np.r_[width * length / solver.areas[skin], np.full(_N_WAKE, width / wake_width)]
        axis = lattice.dl[strip] / np.linalg.norm(lattice.dl[strip])
        half_surface = (lattice.strip_surface[strip], lattice.strip_is_right[strip])
        origin = 0.5 * (lattice.le_left[strip] + lattice.le_right[strip])
        rows.append(_Strip(indices, section, axes, chord, length, wake_s[k], scale, axis, half_surface, origin))
    return rows, tangent, wake_s


def _wake_join(setup, result):
    """Check the trailing-edge balances [-] (common speed at a sharp edge)."""
    if not result.converged:
        return False
    n = setup.n
    u = result.ue[[0, n - 1, n]]
    theta, mass = result.state.x[[0, n - 1, n], :2].T
    tol = setup.sys.chord_ref * result.residual + 1e-14
    if setup.sys.te_gap > 0.0:
        # A blunt edge has a base: the wake start takes the gap mass and
        # the two trailing-edge speeds differ. The mass balance is one of
        # the Newton equations (see eq.trailing_edge_residuals), so its
        # converged residual already covers it. Check positive speeds and
        # the momentum-thickness balance.
        return bool(u[0] > 0 and u[1] > 0 and u[2] > 0
                    and abs(theta[2] - theta[0] - theta[1]) <= tol)
    return bool(u[0] > 0 and u[0] == u[1] == u[2]
                and abs(mass[2] - mass[0] - mass[1]) <= tol
                and abs(theta[2] - theta[0] - theta[1]) <= tol)


def _unique_stagnation(setup):
    """Require one reversal of the signed velocity and downstream wake flow."""
    gamma = setup.sys.gamma_inv
    return gamma[0] > 0 and np.count_nonzero(np.diff(np.signbit(gamma))) == 1


def _solve_layer(setup, previous, tol, max_iter):
    """Solve one strip at full local interaction with the Ventorum-2D march."""
    if not _unique_stagnation(setup):
        return vii.NewtonResult(None, None, False, 0, np.inf, "No unique stagnation point or invalid wake join.")
    if previous is not None:
        start = viscous.warm_state(setup, *previous)
        result = viscous._solve_one(setup, start, tol, max_iter, 1.0)
        if result.converged:
            return result
    return viscous._cold_solve(setup, tol, max_iter)


def _continue_strip(target, other, state, tol, max_iter):
    """Continue the quasi-simultaneous law from a neighbour to a root or tip.

    Start with zero spanwise gradient as at the ends in Coenen,
    Veldman and Patrianakos (2000). Continue the interaction law
    of A. E. P. Veldman (2009, Eq. 13) in both the external speed
    ratios and their local source response. Use the Ventorum-2D
    subdivision limit. Keep the target section, Reynolds number and
    transition inputs at every step.
    """
    steps = 2**viscous.SUBSTEP_DEPTH
    previous = other
    for j in range(1, steps + 1):
        setup = target
        if j < steps:
            fields = {}
            for key in ("gamma_inv", "q_inv", "gamma_src", "q_src"):
                a, b = getattr(other.sys, key), getattr(target.sys, key)
                fields[key] = a + (j / steps) * (b - a)
            setup = replace(target, sys=replace(target.sys, **fields))
        if not _unique_stagnation(setup):
            return None
        start = viscous.warm_state(setup, previous, state)
        result = viscous._solve_one(setup, start, tol, max_iter, 1.0)
        if not _wake_join(setup, result):
            return None
        previous, state = setup, result.state
    return result


def _swept_start(row, setup, condition, tol, max_iter):
    """Use the infinite swept wing only to start a failed finite-wing strip."""
    # As in Ventorum-2D, halve the incidence step if the start fails.
    # The full-wing solve always uses the requested incidence.
    angles = (condition.alpha, condition.alpha / 2) if condition.alpha else (0.,)
    for angle in angles:
        normal = row.normal_section(replace(condition, alpha=angle), setup.ncrit, setup.xtr)
        if normal is None:
            return None
        seed = _solve_layer(normal, None, tol, max_iter)
        if _wake_join(normal, seed):
            start = viscous.warm_state(setup, normal, seed.state)
            return viscous._solve_one(setup, start, tol, max_iter, 1.0)
    return None


def _retry_strip(i, rows, layers, accepted, condition, tol, max_iter):
    """Try the original direct transfer before any swept-strip recovery."""
    row = rows[i]
    setup, result = layers[i]
    # A direct transfer needs only the same station count. Keep strip
    # order for ties, including a tie across the centreline at a root.
    candidates = [j for j in accepted if layers[j][0].n_st == setup.n_st]
    if candidates:
        other, seed = layers[min(candidates, key=lambda j: abs(i - j))]
        start = viscous.warm_state(setup, other, seed.state)
        result = viscous._solve_one(setup, start, tol, max_iter, 1.0)
    if result.converged or row.sweep_axis is None or row.sweep_axis[0] == 0.:
        return result

    retry = _swept_start(row, setup, condition, tol, max_iter)
    if retry is None or not retry.converged:
        # Continuation interpolates two strip operators. Keep both
        # strips on the same half of the same surface.
        local = [j for j in candidates if rows[j].half_surface == row.half_surface]
        if local:
            other, seed = layers[min(local, key=lambda j: abs(i - j))]
            retry = _continue_strip(setup, other, seed.state, tol, max_iter)
    return retry if retry is not None and retry.converged else result


def _iterate(rows, panel, condition, ncrit, xtr, tol, max_iter, relaxation, field_of=None):
    """Solve the strip blocks and check the full wing residual after each sweep.

    *field_of* maps a source vector to ``(field, kutta)`` for the pressure
    Kutta path: the field is the strip field of that source and *kutta*
    holds its residual. None keeps the fixed Morino response.
    """
    onset = panel.baseline(condition) / condition.V_inf
    source = np.zeros_like(onset)
    field = onset if field_of is None else field_of(source)
    if field is None:
        return source, onset, [], [np.inf], 0
    if field_of is not None:
        field = field[0]
    previous = [None] * len(rows)
    last_step = None
    omega = relaxation
    lower = min(0.05, relaxation)
    # The pressure Kutta adds a strong global mode. Its exact Newton solve
    # lets Aitken over-relax beyond the requested factor (see
    # _PRESSURE_AITKEN_UPPER for the measured bound).
    upper = relaxation if field_of is None else max(relaxation, _PRESSURE_AITKEN_UPPER)
    backtracks = 0
    history = []
    for _ in range(max_iter):
        trial = np.zeros_like(source)
        layers = []
        for row, old in zip(rows, previous):
            setup = row.setup(field, source, condition, ncrit, xtr)
            result = _solve_layer(setup, old, tol, max_iter)
            layers.append((setup, result))
        # A cold start can reach a rejected sharp-wake branch. Use a
        # nearby solution only as a seed. Solve the failed strip again
        # with its own geometry, Reynolds number and 3D response.
        accepted = [j for j, (_, r) in enumerate(layers) if r.converged]
        for i, (row, (setup, result)) in enumerate(zip(rows, layers)):
            if not result.converged and result.state is not None and previous[i] is None:
                result = _retry_strip(i, rows, layers, accepted, condition, tol, max_iter)
                layers[i] = (setup, result)
            if result.converged:
                _, _, m = vii.host_edge(setup, result.state)
                trial[row.ids] = row.sources(vii._source_matrix(setup, result.state) @ m)
        if not all(_wake_join(*layer) for layer in layers):
            history.append(np.inf)
            if last_step is not None and omega > lower and len(history) < max_iter:
                # Retry from the last complete set of layer solutions.
                # A failed strip supplies neither a seed nor a source.
                reduced = max(0.5 * omega, lower)
                source -= (omega - reduced) * last_step
                if field_of is None:
                    field = onset + panel.response @ source
                else:
                    out = field_of(source)
                    if out is None:
                        break
                    field = out[0]
                omega = reduced
                backtracks += 1
                continue
            break

        kutta = None
        if field_of is None:
            updated = onset + panel.response @ trial
        else:
            out = field_of(trial)
            if out is None:
                history.append(np.inf)
                break
            updated, kutta = out
        error = 0.0
        for i, (row, (setup, result)) in enumerate(zip(rows, layers)):
            previous[i] = (setup, result.state)
            # The section solve already includes the on-strip change.
            # Recheck the Newton equations with the other strips updated.
            exact = row.setup(updated, trial, condition, ncrit, xtr)
            residual = vii._residual_at_one(exact, result.state)
            if vii._update_structure(exact, result.state.copy()):
                residual = np.inf
            mismatch = np.max(np.abs(exact.base - setup.base))
            error = max(error, residual, mismatch, result.residual)
        if kutta is not None:
            # The Kutta equations close on the same source vector.
            error = max(error, float(kutta.result.residual))
        history.append(error)
        if error < tol:
            source = trial
            field = updated
            break
        # Aitken relaxation of the complete source vector (Irons and
        # Tuck, 1969). Use the requested relaxation as the upper bound.
        step = trial - source
        if last_step is not None:
            change = step - last_step
            norm = change @ change
            if norm > 0:
                weight = -omega * (last_step @ change) / norm
                omega = float(np.clip(weight, lower, upper))
        last_step = step
        source += omega * step
        if field_of is None:
            field = onset + panel.response @ source
        elif omega == 1.0:
            field = updated
        else:
            out = field_of(source)
            if out is None:
                history.append(np.inf)
                break
            field = out[0]
    return source, field, layers, history, backtracks


def _local_wake_drag(theta, H, ue, chord, speed_ratio):
    """Return the Squire and Young wake drag of a strip on the free-stream dynamic pressure [-].

    H. B. Squire and A. D. Young (1938, ARC R&M 1838, eq. 18) give the
    profile drag of a section in a stream of speed U as
    ``2 theta (u_e / U)^((H + 5) / 2) / c``. For a strip in a local stream
    ``s V_inf`` the wake recovers to ``s V_inf``. The drag coefficient on
    the free-stream dynamic pressure thus has the factor ``s^2`` and the
    edge speed ratio ``u_e / (s V_inf)``. The V2 layer stores the edge
    speed divided by V_inf. The operation order gives the 2D expression of
    :func:`ventorum.panel2d.vii.case_outputs` bit for bit at ``s = 1``.

    Parameters
    ----------
    theta : float
        Momentum thickness at the wake end [m].
    H : float
        Shape factor at the wake end [-].
    ue : float
        Edge speed at the wake end divided by V_inf [-].
    chord : float
        Strip chord [m].
    speed_ratio : float
        Local onset speed divided by V_inf [-].

    Returns
    -------
    float
        Profile drag coefficient on the free-stream dynamic pressure [-].
    """
    return float(2.0 * theta * (ue / speed_ratio) ** (0.5 * (H + 5.0)) / chord
                 * (speed_ratio * speed_ratio))


def _strip_profile_drag(theta, H, ue, chord, speed_ratio, te_gap):
    """Return the profile drag of a strip, with its base drag, on the free-stream dynamic pressure [-].

    The wake part is the Squire and Young (1938) drag of
    :func:`_local_wake_drag`. A blunt edge (``te_gap > 0``) adds the base
    drag of S. F. Hoerner (1965, chapter III), as applied by F. Grasso
    (2014, AIAA 2014-0168, eq. 1; see :func:`ventorum.panel2d.vii._base_drag`).
    That relation is local: it takes the wake drag of the section in its own
    stream ``s V_inf``. It therefore receives the wake drag on the local
    dynamic pressure (the value on the free-stream dynamic pressure divided
    by ``s^2``), and its result gets the factor ``s^2``. At ``s = 1`` this is
    the 2D drag of :func:`ventorum.panel2d.vii.case_outputs` bit for bit.

    Parameters
    ----------
    theta : float
        Momentum thickness at the wake end [m].
    H : float
        Shape factor at the wake end [-].
    ue : float
        Edge speed at the wake end divided by V_inf [-].
    chord : float
        Strip chord [m].
    speed_ratio : float
        In-plane onset speed divided by V_inf [-].
    te_gap : float
        Trailing-edge gap normal to the edge bisector [m]. Zero for a sharp
        edge or without the base-drag option.

    Returns
    -------
    float
        Profile drag coefficient on the free-stream dynamic pressure [-].
    """
    drag = _local_wake_drag(theta, H, ue, chord, speed_ratio)
    if te_gap > 0.0:
        dynamic = speed_ratio * speed_ratio
        drag += dynamic * vii._base_drag(te_gap, chord, drag / dynamic)
    return float(drag)


def _diagnostics(row, setup, result, field, condition):
    """Report layer data in SI units and retain the wake and resolution checks.

    The strip profile drag is the Squire and Young (1938) wake drag in the
    in-plane stream of the strip (:func:`_strip_profile_drag` with the speed
    ratio of :meth:`_Strip.in_plane_onset`), with and without body rates.
    One rule in both paths keeps the drag continuous at zero rate. The
    optional base drag of a blunt edge is referred to the same stream.
    """
    data = viscous.row_from_result(setup, result, setup.sys.alpha)
    if result.converged:
        # Squire and Young (1938) wake drag in the in-plane stream of the strip.
        speed_ratio = float(np.hypot(*row.in_plane_onset(condition)))
        wake = data["wake"]
        data["Cd"] = _strip_profile_drag(float(wake["theta"][-1]), float(wake["H"][-1]),
                                         float(wake["ue"][-1]), row.chord, speed_ratio,
                                         setup.sys.te_gap if setup.base_drag else 0.0)
    # The section layer uses a projection of the 3D edge velocity. Its
    # square and its line integral cannot give the 3D pressure or loads.
    for key in ("Cp", "Cl_circulation", "Cd_pressure", "Cl_pressure"):
        data.pop(key)
    n = len(row.length)
    projected = field[row.ids[:row.n_skin]]
    data.update(wake_join=_wake_join(setup, result), Re=setup.re,
                te_speed_jump=float(projected[0] + projected[-1]), flux_error=np.nan, momentum_error=np.nan)
    if result.converged:
        _, _, m = vii.host_edge(setup, result.state)
        sigma = row.without_gap(vii._source_matrix(setup, result.state) @ m)
        data["flux_error"] = float((np.r_[row.length, setup.sys.wake_len] @ sigma - m[-1]) / row.chord)
        i = [0, n, n + 1]
        momentum = result.ue[i]**2 * result.state.x[i, 0]
        data["momentum_error"] = float((momentum[2] - momentum[1] - momentum[0]) / row.chord)
    return data


def _strip_separation(setup, state, cf):
    """Return the closed bubble and open separation flags for one strip.

    Use the sign of the skin-friction coefficient [-] of M. Drela and
    M. B. Giles (1987). A change from negative to positive indicates
    reattachment (S. Hosseinverdi and H. F. Fasel, 2019, section 3.2).
    Check each side in flow order. A later reversal can stay open.
    """
    closed = open_tail = False
    for nodes in vii._sides(setup, state):
        side = cf[nodes]
        reverse = np.flatnonzero(side < 0.)
        if not reverse.size:
            continue
        positive = np.flatnonzero(side > 0.)
        last_positive = positive[-1] if positive.size else -1
        closed |= reverse[0] < last_positive
        open_tail |= reverse[-1] > last_positive
    return bool(closed), bool(open_tail)


def _separation_trust(totals, open_tail):
    """Apply one viscous envelope penalty for open separation on the wing.

    Use the magnitude of the existing viscous branch penalty. A local
    reversal alone gives no evidence of multiple solution branches.
    Keep the mesh score as a separate cap, as in the steady solver.
    """
    if not np.any(open_tail):
        return
    old = totals.trust
    factors = {**old.factors, "strip_separation": trust.POST_STALL_BRANCH_PENALTY}
    cap = 1.0 - sum(value for key, value in factors.items() if key != "error_model")
    score = min(old.score, max(0.0, cap))
    rating = "UNRELIABLE"
    if score >= trust.RATING_SCORE_MODERATE:
        rating = "MODERATE"
    elif score >= trust.RATING_SCORE_LOW:
        rating = "LOW"
    rating = min(old.rating, rating, key=trust.TRUST_RATING_ORDER.index)
    cl, cdi, ld = trust.uncertainty_bands(totals.CL, totals.CDi, totals.CD_total, score)
    totals.trust = replace(old, factors=factors, rating=rating, score=score,
                           uncertainty_CL=cl, uncertainty_CDi=cdi, uncertainty_LD=ld)


class _StripCoupling(_PanelCoupling):
    """Use the V1 reporting stations and the native pressure integration."""

    def __init__(self, ncrit, xtr, max_iter, tol, relaxation, base_drag=False):
        super().__init__(None, max_iter, tol, relaxation)
        self.ncrit = ncrit
        self.xtr = xtr
        self.base_drag = bool(base_drag)
        self.operator = None
        self.operator_key = None
        self.panel_solver = None
        self.auto_backend = False

    def prepare(self, solver, geometry, aircraft, settings, conditions):
        """Build the V1 cut sections without a polar target or angle response."""
        from ventorum.panel3d.mesh import _refuse_jump_lines

        _refuse_jump_lines(solver.mesh, "The viscous coupling")
        # The operator belongs to the solver of this call: a retry on another
        # device (after a short device memory) must build it again.
        self.operator = None
        self.operator_key = None
        self.lattice = self._metadata_lattice(aircraft, settings)
        self.strips = (np.flatnonzero(self.lattice.strip_is_right) if solver.mesh.half
                       else np.arange(self.lattice.n_strips))
        maps, areas, widths = [], [], []
        for (right, left), meta in zip(geometry.strip_maps, geometry.geom_meta):
            order = self._strip_order(meta, len(right))
            maps.extend((left or []) + [right[k] for k in order])
            for name, values in (("area", areas), ("width", widths)):
                if left is not None:
                    values.extend(meta[name][::-1])
                values.extend(meta[name][order])
        self.area = self.full(areas)
        self.rows, self.tangent, self.wake_s = _sections(solver, maps, self.lattice, self.strips, widths)
        for row in self.rows:
            row.base_drag = self.base_drag
        solver._viscous_evaluator = self.evaluate
        # V2 needs the stored factors of every configuration for the source
        # response, also on the GPU (see PanelSolver._ensure). Keep the
        # solver that carries this marker so that the solve can clear it
        # (the public solver wraps it).
        self.panel_solver = solver
        solver._v2_strip_layers = True

    def evaluate(self, solver, cfg, condition):
        """Solve the layer and pressure field of one condition.

        The strip response depends on the ground plane (attitude, height
        and wake direction). Rebuild it when the configuration changes.
        """
        key = (None if cfg.ground is None else (np.asarray(cfg.ground[0], float).tobytes(), float(cfg.ground[1])),
               None if cfg.wake_dir is None else np.asarray(cfg.wake_dir, float).tobytes())
        if key != self.operator_key:
            # Store the key only after the operator is built: a short device
            # memory inside the build leaves both unset, so the CPU retry of
            # the panel solve builds the operator again.
            operator = StripPanel(solver, cfg, self.tangent, self.wake_s)
            self.operator = operator
            self.operator_key = key
            for row in self.rows:
                row.set_ground(cfg.ground)
                clean = row.length if row.length_clean is None else row.length_clean
                row.bind(self.operator.response, int(np.ceil(2 * _MIN_INTERVALS / len(clean))))
        # The rotation onset of the steady panel solution at the strip
        # quarter chords, as a ratio of the free-stream speed. It turns the
        # section incidence and sets the in-plane speed of the strip (the
        # wake recovery speed); the strip Reynolds number stays that of V_inf.
        if has_rates(condition):
            onset = solver._condition_velocity(condition, self.lattice.qc_mid[self.strips]) / condition.V_inf
        else:
            onset = [None] * len(self.rows)
        for row, ratio in zip(self.rows, onset):
            row.onset_ratio = ratio
        kutta_state = {}

        def field_of(source):
            out = self.operator.pressure_field(condition, source)
            if out is not None:
                kutta_state["last"] = out
            return None if out is None else (out.field, out)

        pressure = solver.kutta == "pressure"
        source, field, layers, history, backtracks = _iterate(
            self.rows, self.operator, condition, self.ncrit, self.xtr, self.tol, self.max_iter, self.relaxation,
            field_of=field_of if pressure else None,
        )
        if pressure:
            # Make the field and the Kutta state belong to the returned source.
            # At convergence the last solve already used it.
            out = kutta_state.get("last")
            if out is None or not history or history[-1] >= self.tol:
                out = self.operator.pressure_field(condition, source)
            if out is not None:
                kutta_state["last"] = out
                field = out.field
            else:
                kutta_state.pop("last", None)
            if "last" not in kutta_state:
                history.append(np.inf)
        data = [_diagnostics(row, *layer, field, condition) for row, layer in zip(self.rows, layers)]
        if len(data) != len(self.rows):
            reason = "The pressure Kutta condition did not close."
            data = [dict(wake_join=False, converged=False, reason=reason, Cd=np.nan, Cd_friction=np.nan,
                         transition_positions=np.zeros(2), separation_flags=(False, False)) for _ in self.rows]
        separation = [
            _strip_separation(setup, layer.state, row["Cf"]) if row["wake_join"] else (False, False)
            for row, (setup, layer) in zip(data, layers)
        ] if len(layers) == len(self.rows) else [(False, False)] * len(self.rows)
        self.states[id(condition)] = (data, history, backtracks, separation, kutta_state.get("last"),
                                      getattr(cfg, "refinement_residual", None))
        return self.operator.result(condition, source * condition.V_inf, kutta_state.get("last"))

    def finish_result(self, result, solver, geometry, aircraft, main_n_span, h_min_over_c, te_clearance,
                      thick_wing=None):
        """Add the Squire-Young profile drag once, with its force and moment.

        The strip profile drag follows H. B. Squire and A. D. Young (1938,
        ARC R&M 1838, eq. 18) in the in-plane stream of each strip (see
        :func:`_local_wake_drag`). The profile-drag force of each strip acts
        at its quarter chord along the local onset (the free stream without
        body rates). Its moment about the reference point is added to the
        pressure moments, with the axes and the moment convention of the V1
        panel coupling (Katz and Plotkin 2001, chapter 12, as in
        :meth:`ventorum.viscous.alpha_correction._PanelCoupling.finish_result`).
        The same rule applies with and without body rates, so the loads are
        continuous at zero rate. Without rates the force is along the drag
        axis, so it adds to ``CDp`` only, not to ``CL`` or ``CY``.
        *thick_wing* is the input of the V1 panel coupling for the thick-wing
        ground rule (:mod:`ventorum.core._thick_wing`), or None.
        """
        data, history, backtracks, separation, kutta, refinement = self.states[id(result.condition)]
        d, totals = result.details, result.totals
        result.solver_type = "viscous_panel3d"
        result.iterations = len(history)
        result.residual_history = history.copy()
        result.converged = bool(history[-1] < self.tol)
        notes = [*d["notes"], "V2 assumes attached strip flow. It omits spanwise layer transport and crossflow transition."]
        form_drag_note_at = len(notes)
        for i, row in zip(self.strips, data):
            if not row["wake_join"]:
                notes.append(f"Strip {i} has no valid sharp wake join. {row['reason']}")
            if row["converged"]:
                for note in (viscous._transition_resolution_note([row]), viscous.wake_sawtooth_note(row)):
                    if note:
                        notes.append(f"Strip {i}. {note}")
        closed, open_tail = self.full(separation).T
        for i in np.flatnonzero(closed):
            notes.append(f"Strip {i} has a closed separation bubble. Skin friction becomes positive again downstream.")
        for i in np.flatnonzero(open_tail):
            notes.append(f"Strip {i} has open separation. No reattachment follows the last negative skin friction value.")
        if d["panel_result"].trust_note:
            notes.append(d["panel_result"].trust_note)
        if not result.converged:
            # Every wing load comes from the invalid source field.
            for name in ("CL", "CDi", "e", "Cl", "Cm", "Cn", "CY", "CDi_nearfield", "CY_farfield", "Cn_trefftz"):
                setattr(totals, name, np.nan)
            notes.append("The V2 strip iteration did not converge. All wing loads are invalid. "
                         "Use the last panel state for diagnostics only.")
        full = [dict(row) for row in self.full(np.asarray(data, dtype=object))]
        cd = np.array([r["Cd"] if result.converged else np.nan for r in full])
        friction = np.array([r["Cd_friction"] if result.converged else np.nan for r in full])
        for surf, sw in zip(self.lattice.surfaces, result.spanwise):
            sw.Cd_profile = cd[surf.strips]
            for row, cl, cm in zip(full[surf.strips], sw.Cl, sw.Cm_section):
                row.update(Cl=cl, Cm=cm)
        # One rule with and without body rates, as in the V1 panel coupling:
        # the profile force acts at the strip quarter chord along the local
        # onset (the free stream without rates). Its moment about the
        # reference point uses the AVL convention (Cl > 0 right wing down,
        # Cm > 0 nose up, Cn > 0 nose right).
        condition = result.condition
        rates = has_rates(condition)
        drag_dir = freestream_direction(condition.alpha, condition.beta)
        profile_direction = drag_dir[None, :]
        if rates:
            onset = solver._condition_velocity(condition, self.lattice.qc_mid)
            speed = np.linalg.norm(onset, axis=1)
            profile_direction = onset / speed[:, None]
        # cd is already on the free-stream dynamic pressure (see
        # _local_wake_drag), so no local dynamic pressure ratio enters.
        profile_force = (self.area * cd)[:, None] * profile_direction
        arm = self.lattice.qc_mid - np.asarray(solver.ref_point, dtype=float)[None, :]
        moment = np.sum(np.cross(arm, profile_force), axis=0) / aircraft.S_ref
        totals.Cl -= moment[0] / aircraft.b_ref
        totals.Cm += moment[1] / aircraft.c_ref
        totals.Cn -= moment[2] / aircraft.b_ref
        if rates or max(abs(moment[0]), abs(moment[2])) / aircraft.b_ref > _LATERAL_PROFILE_MOMENT_FLOOR:
            notes.insert(form_drag_note_at, _RATE_FORM_DRAG_NOTE)
        if rates:
            totals.CDp = float(np.sum(profile_force @ drag_dir) / aircraft.S_ref)
            # A drag force along the local onset can also have lift and side
            # components in the wind axes. Without rates both are zero.
            lift_axis = np.array([-np.sin(condition.alpha), 0.0, np.cos(condition.alpha)])
            side_axis = np.cross(lift_axis, drag_dir)
            totals.CL += float(np.sum(profile_force @ lift_axis) / aircraft.S_ref)
            totals.CY += float(np.sum(profile_force @ side_axis) / aircraft.S_ref)
            if totals.CDi > 1e-12:
                totals.e = totals.CL**2 / (np.pi * totals.AR * totals.CDi)
        else:
            totals.CDp = float(self.area @ cd / aircraft.S_ref)
        totals.CD_total = totals.CDi + totals.CDp
        d.update(notes=notes, coupling="v2_strip_ibl", strip_area=self.area.copy(), source_backtracks=backtracks,
                 strip_ibl=full, cd_profile=cd, CD_friction=float(self.area @ friction / aircraft.S_ref),
                 x_transition=np.array([r["transition_positions"] for r in full]),
                 separated=np.array([r["separation_flags"] for r in full]))
        if d["dispatch"]["device"] == "gpu":
            d["dispatch"]["reason"] = (
                f"V2 uses GPU panel responses in {d['dispatch']['precision']} and host float64 strip layers. "
                + d["dispatch"]["reason"]
            )
        else:
            reason = d["dispatch"]["reason"]
            if self.auto_backend:
                # The user kept panel_backend="auto"; name it in the reason.
                label = f"panel_backend setting is {_auto_cpu_backend()[0]}"
                if reason.startswith(label):
                    reason = "panel_backend setting is auto; V2 keeps the CPU for auto" + reason[len(label):]
            d["dispatch"]["reason"] = (
                "V2 uses CPU float64 because the strip layers and the field updates run on the host. "
                + reason
            )
        evaluate = trust.evaluate_aerodynamic_trust
        private_inputs = {}
        if h_min_over_c is not None:
            # The public trust entry does not take these two inputs. The strip
            # layers see the edge velocity of the ground solution.
            evaluate = trust._evaluate_aerodynamic_trust_case
            private_inputs["uses_height"] = np.ones(len(self.strips), dtype=bool)
            if thick_wing is not None:
                private_inputs["thick_wing"] = _thick_wing.case(*thick_wing, totals.CL, aircraft.S_ref)
        totals.trust = evaluate(
            AR=self.lattice.geom_cache["main_aspect_ratio"], condition=result.condition, spanwise_list=result.spanwise,
            CL=totals.CL, CDi=totals.CDi, CD_total=totals.CD_total, converged=result.converged,
            n_panels=main_n_span, solver_type=result.solver_type, n_chord=d["panel"]["n_chord"],
            h_over_c=h_min_over_c, te_clearance=te_clearance,
            mesh_stats=geometry.mesh_stats, notes=notes, CD_nearfield=totals.CDi_nearfield,
            n_span=min(len(right) for right, _ in geometry.strip_maps), CY=totals.CY,
            CY_farfield=totals.CY_farfield, Cn_trefftz=totals.Cn_trefftz, CDp=totals.CDp,
            Cl=totals.Cl, Cm=totals.Cm, Cn=totals.Cn,
            kutta="pressure" if kutta is not None else "morino",
            kutta_residual=d["panel_result"].kutta_residual,
            reverse_flow_strips=d["panel_result"].reverse_flow_strips,
            local_speed_max=_max_onset_speed(result.condition, solver),
            **private_inputs,
        )
        _separation_trust(totals, open_tail)
        _record_refinement(result, refinement, REFINEMENT_FLOOR_PANEL)


def solve_strip_ibl(aircraft, conditions, settings, ncrit, xtr, max_iter, tol, relaxation, base_drag=False):
    """Solve the steady incompressible strip coupling.

    The strip layers run on the host in float64. The panel responses use the
    selected device of the settings.

    *base_drag* adds the base pressure loss of a blunt trailing edge to the
    profile drag of each strip (Hoerner 1965, as applied by Grasso 2014; see
    :func:`ventorum.panel2d.vii._base_drag`). It changes the reported drag
    and the moments of the profile-drag force, not the layer solution. The public ``solve_viscous`` does not expose it
    while the public panel mesh always closes an open trailing edge.
    """
    if not isinstance(base_drag, (bool, np.bool_)):
        raise TypeError(f"base_drag must be True or False, got {base_drag!r}.")
    single = isinstance(conditions, FlightCondition)
    cases = [conditions] if single else list(conditions)
    if not cases:
        return []
    viscous._check_viscous_inputs(ncrit=ncrit, xtr=xtr, max_iter=max_iter, tol=tol)
    if settings.panel_estimate_mesh_error:
        raise InputError("V2 does not support panel_estimate_mesh_error. Refine the coupled wing explicitly.")
    for condition in cases:
        if condition.mach:
            raise InputError("V2 requires incompressible flow.")
    for surf in as_aircraft(aircraft).surfaces:
        _check_sweep(surf)
        for sec in surf.sections:
            if sec.shape is None:
                raise InputError(f"V2 needs a section shape on surface {surf.name}.")
    from ventorum import gpu

    requested = _option(settings, "panel_backend", "auto", _BACKEND_OPTIONS)
    if requested == "auto" and gpu.get_device() != "gpu":
        # The strip layers and the field updates run on the host. The automatic
        # device choice keeps the CPU (see the dispatch reason). An explicit
        # global gpu device setting is followed, as the steady panel solve does.
        settings = replace(settings, panel_backend=_auto_cpu_backend()[0])
    solver = make_solver("panel3d")
    coupling = _StripCoupling(ncrit, tuple(xtr), max_iter, tol, relaxation, base_drag)
    coupling.auto_backend = requested == "auto"
    solver._viscous_coupling = coupling
    try:
        return solver.solve(aircraft, cases[0] if single else cases, settings)
    finally:
        # The panel callback refers back to the coupling. Break this
        # cycle so the next solve need not retain two dense responses.
        coupling = solver._viscous_coupling
        coupling.operator = None
        coupling.operator_key = None
        # These markers belong to this solve only. Clear them on the
        # solver that carries them (the public solver wraps it), so that a
        # later plain solve drops its factors again.
        if coupling.panel_solver is not None:
            coupling.panel_solver._v2_strip_layers = False
            coupling.panel_solver = None
