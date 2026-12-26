"""Experimental steady wakes for the VLM and Lanchester–Prandtl lifting-line theory.

Retrace streamlines with ground images after B. Maskew (ARC CP 1264,
1973, section 4.2). Rebuild the bound system after each damped sweep
as in S. C. Smith (NASA TP 3598, 1996, section 6). Use the lattice of
J. Katz and A. Plotkin (2001), the lifting line of W. F. Phillips and
D. O. Snyder (2000), and the force rules of ventorum.aero.loads.
"""

from dataclasses import dataclass, replace
import warnings

import numpy as np

from ventorum.aero import drag_speed, loads, system, vortex
from ventorum.aero._wake_paths import Paths
from ventorum.aero.section_couple import (
    couple_axis_parts,
    couple_geometry,
    section_plane_couple,
    zero_lift_couple,
)
from ventorum.aero.section_speed import section_speed_ratio
from ventorum.core.datatypes import IntegratedResult, SolverResult
from ventorum.solvers import core
from ventorum.utils.parallel import solve_threads
from ventorum.utils.validation import _dense_matrix_limit

#: Largest accepted peak face leakage, as a fraction of flight speed.
#: The value comes from the study cases of the theory manual. Plain wing
#: and coarse raised-tail cases stay below it. The swept flap cases with
#: leakage near one half of flight speed and more are above it.
FACE_LEAKAGE_LIMIT = 0.25


@dataclass
class RelaxedWake:
    """Store a diagnostic solution separately from the rigid solver result.

    Attributes
    ----------
    nodes : tuple of ndarray
        One array [m] per surface, indexed by row, edge and body coordinate.
        Row zero is the trailing edge. The last row starts the parallel rays.
    gamma : ndarray
        Panel circulation [m^2/s].
    strip_force : ndarray
        Real Kutta-Joukowski forces [N] in lattice strip order.
    totals : IntegratedResult
        Dimensionless coefficients. CDi uses the displaced exit trace.
    converged : bool
        True if the free segments and loads met the iteration test and
        face_residual is at or below FACE_LEAKAGE_LIMIT.
    iterations : int
        Number of accepted updates.
    residual_history : list of float
        Larger of the slope error and the accumulated error in chords.
    face_residual : float
        Peak normal speed at free face centres divided by flight speed.
    trust_note : str
        Limits of this experimental result.
    dispatch : dict
        Device, precision and reason for the selection.
    """

    nodes: tuple[np.ndarray, ...]
    gamma: np.ndarray
    strip_force: np.ndarray
    totals: IntegratedResult
    converged: bool
    iterations: int
    residual_history: list[float]
    face_residual: float
    trust_note: str
    dispatch: dict


@dataclass
class _State:
    nodes: tuple
    gamma: np.ndarray
    strip_force: np.ndarray
    totals: IntegratedResult
    outputs: np.ndarray


def _edges(left, right):
    if not np.allclose(left[1:], right[:-1], rtol=0, atol=1e-12):
        raise ValueError("Wake relaxation needs a continuous trailing edge on each surface.")
    return np.vstack((left[:1], right))


def _faces(w):
    return np.stack((w[:-1, :-1], w[:-1, 1:], w[1:, 1:], w[1:, :-1]), axis=-2).reshape(-1, 4, 3)


def _strip_hulls(lat, surf):
    """Return the vertices [m] of a conservative contact hull for each strip."""
    sl = surf.strips
    # Keep the four corners first for the projection axis in _overlap.
    # Use the deflected trailing edge. Adjacent strips can have different
    # leg nodes at a flap edge, so keep both sides of each strip.
    corners = np.stack((lat.le_left[sl], lat.le_right[sl], lat.te_right[sl], lat.te_left[sl]), axis=1)
    parts = [corners]
    for points in (lat.a, lat.b, lat.cp, lat.a_kink, lat.b_kink):
        if points is not None:
            parts.append(points.reshape(lat.n_strips, lat.n_chord, 3)[sl])

    # A common leg chain can omit a hinge at a control edge. A projected
    # tip keeps its physical mean line separately for clearance checks.
    hinges = lat.geom_cache.get("flap_hinges", {})
    if hinges:
        parts.append(np.array([hinges.get(s, corners[i, :2]) for i, s in enumerate(range(sl.start, sl.stop))]))
    if lat.camber_frames is not None:
        frame = lat.camber_frames[surf.index]
        if "profile_points" in frame:
            xi, height = frame["profile_points"]
            chord = frame["te"] - frame["le"]
            profile = frame["le"][:, None] + xi[None, :, None] * chord[:, None] + height[..., None] * frame["normal"][:, None]
            parts.extend((profile[:-1], profile[1:]))
    return np.concatenate(parts, axis=1)


def _overlap(a, b):
    # Screen the convex hulls of the old and new faces. Disjoint boxes or
    # disjoint projections on a face normal prove a safe pass. A possible
    # contact stops the update even if the samples miss the intersection.
    low, high = b.min(1), b.max(1)
    for start in range(0, len(a), 64):
        x = a[start : start + 64]
        i, j = np.where(np.all((x.min(1)[:, None] <= high) & (x.max(1)[:, None] >= low), axis=2))
        if len(i):
            p, q = x[i], b[j]
            possible = np.ones(len(i), dtype=bool)
            for face in (p, q):
                axis = np.cross(face[:, 2] - face[:, 0], face[:, 3] - face[:, 1])
                u, v = (f @ axis[..., None] for f in (p, q))
                possible &= (u.min(1) <= v.max(1))[:, 0] & (v.min(1) <= u.max(1))[:, 0]
            if possible.any():
                return True
    return False


class _Iteration:
    """Solve on a full lattice. A new path changes every wake influence."""

    def __init__(self, result, length, step):
        self.flow, self.method = result.condition, result.solver_type
        data = result.details
        if self.method not in ("vlm", "linear", "nonlinear") or "lattice" not in data or not result.converged:
            raise ValueError("Supply a converged rigid lattice result from vlm, linear or nonlinear.")
        lat = data["lattice"]
        if system.has_rates(self.flow) or self.flow.mach or lat.geom_cache.get("body_model") is not None:
            raise ValueError("Use incompressible flow without body rates or slender bodies.")
        self.e = system.freestream_direction(self.flow.alpha, self.flow.beta)
        if not np.allclose(data["wake_dir"], self.e, rtol=0, atol=1e-14):
            raise ValueError("Start from a freestream-aligned wake.")
        self.up = system.lift_direction(self.flow.alpha)
        self.ground = data.get("ground")
        self.c, self.b = result.c_ref, result.b_ref
        self.ar = result.totals.AR
        self.q = 0.5 * self.flow.rho * self.flow.V_inf**2
        self.qs = self.q * self.b**2 / self.ar
        self.ref = np.zeros(3) if data.get("ref_point") is None else data["ref_point"]
        # Keep mesh data only. The leg normals turn with the flap and
        # cannot be recovered from the deflected segments alone.
        cache = {key: lat.geom_cache[key] for key in ("llt_section_point", "leg_force_rules", "leg_split")
                 if key in lat.geom_cache}
        self.lat = lat = replace(lat, kernel_cache=None, geom_cache=cache)
        self.paths = Paths(lat, self.e, self.ground)
        self.umap = system.make_unknown_map(lat, False)
        self.sources = system.build_sources(lat, self.e, self.umap, self.ground)
        self.targets = system.panel_targets(lat, np.arange(lat.n_panels))
        self.section = lat.cp
        if self.method == "vlm":
            self.base, self.rhs, _ = core.assemble_vlm(lat, self.flow, self.ground, use_symmetry=False)
        else:
            self.section = core._llt_strip_data(lat, self.umap).get("section", lat.cp)
            self.base = core.llt_velocity_tensors(lat, self.umap, self.e[None], [self.ground])[0]
            if self.method == "nonlinear":
                core.remove_polar_images([self.base], lat, self.umap, [self.ground])

        points = [lat.force_points]
        if self.method == "vlm":
            a, b = loads.leg_segments(lat)
            self.legs = b - a
            self.normal, self.scale, _ = loads.leg_force_rules(lat)
            points.append((a + b) / 2)
        self.points = np.vstack(points)
        self.repeat = len(self.points) // lat.n_panels
        self.load_targets = system.panel_targets(lat, np.tile(np.arange(lat.n_panels), self.repeat))
        self.has_flap = self.method == "vlm" and "flap_field" in data["lattice"].geom_cache
        self.straight, self.initial, self.solids, self.widths = [], [], [], []
        cut = max((lat.te_left @ self.e).max(), (lat.te_right @ self.e).max()) + length * self.c
        memory = _dense_matrix_limit()
        for surf in lat.surfaces:
            sl = surf.strips
            if surf.edge_joined is not None and np.any(surf.edge_joined):
                raise ValueError("Wake relaxation needs separate lifting surfaces without joined edges.")
            te = _edges(lat.te_left[sl], lat.te_right[sl])
            last = np.arange(sl.start, sl.stop) * lat.n_chord + lat.n_chord - 1
            upstream = _edges(lat.a[last], lat.b[last])
            if lat.a_kink is not None:
                kink = _edges(lat.a_kink[last], lat.b_kink[last])
                use = np.linalg.norm(te - kink, axis=1) > 1e-12 * self.c
                upstream[use] = kink[use]
            tangent = te - upstream
            if np.any(tangent @ self.e <= 0):
                raise ValueError("The trailing edge must shed downstream.")
            distance = cut - te @ self.e
            rows_needed = distance.max() / (step * self.c)
            if not np.isfinite(rows_needed):
                raise ValueError("The wake length and step give a non-finite wake row count. Check length and step.")
            estimate = int(rows_needed * len(te) * 3 * 8)
            if estimate > memory:
                # The owner decided (decision of 2026-12-19: warn and solve when
                # memory is short) that a large wake array is not refused.
                from ventorum.utils.memory import warn_memory_short

                warn_memory_short("One wake array", estimate, memory, "the physical memory of this machine")
            count = max(2, int(np.ceil(rows_needed - 1e-12)))
            from ventorum.utils.memory import allocation_guard

            with allocation_guard("One wake array", (count + 1) * len(te) * 3 * 8, memory):
                w = te + np.linspace(0, 1, count + 1)[:, None, None] * distance[:, None] * self.e
            self.straight.append(w)
            # The first segment continues the actual last surface leg,
            # including a flap or camber. Pin it during every retrace.
            release = te + tangent * (distance / count / (tangent @ self.e))[:, None]
            self.initial.append(np.vstack((w[:1], release[None] + (w[1:] - w[1]))))
            width = self.targets.rc[last]
            self.widths.append(np.r_[width[0], np.minimum(width[:-1], width[1:]), width[-1]])
            self.solids.append(_strip_hulls(data["lattice"], surf))

    def check(self, nodes, old):
        hulls = []
        for i, (w, prev) in enumerate(zip(nodes, old, strict=True)):
            if not np.isfinite(w).all():
                raise ValueError("Nonfinite wake coordinates.")
            if self.ground is not None and np.min(self.ground.height(w)) <= 0:
                raise ValueError(f"Wake {i} touches the ground.")
            # Require consistent face orientation along and across each
            # strip. This conservative test can stop a tight tip roll.
            stream = np.diff(w, axis=0)
            span = np.diff(w, axis=1)
            normal = np.cross(stream[:, :-1] + stream[:, 1:], span[:-1] + span[1:])
            for edges in (span[:-1], span[1:]):
                for legs in (stream[:, :-1], stream[:, 1:]):
                    if np.any(np.sum(normal * np.cross(legs, edges), axis=-1) <= 0):
                        raise ValueError(f"Possible wake fold on surface {i}.")
            hull = np.concatenate((_faces(prev), _faces(w)), axis=1)
            for j, solid in enumerate(self.solids):
                if i != j and _overlap(hull, solid):
                    raise ValueError(f"Possible contact of wake {i} with surface {j}.")
            if any(_overlap(hull, other) for other in hulls):
                raise ValueError(f"Possible contact between wakes at surface {i}.")
            hulls.append(hull)

    def velocity(self, nodes, gamma, points, targets):
        """Return total velocity [m/s] at points [m] for the current wake and images."""
        if self.has_flap and points is self.points:
            # Match the rigid load integral on a flap. It can mirror the
            # leg velocities even for a full circulation solve. Apply the
            # curved wake correction to both halves independently.
            sets = list(points.reshape(self.repeat, self.lat.n_panels, 3))
            swap = [0, 2, 1, 4, 3][: self.repeat]
            rigid = np.empty_like(points)
            out = list(rigid.reshape(self.repeat, self.lat.n_panels, 3))
            loads._near_field_velocity(self.lat, gamma, self.flow, self.ground, self.e, sets, swap, True, out)
        else:
            rigid = vortex.induced_velocity(points, self.sources, gamma, targets)
        return self.flow.V_inf * self.e + rigid + self.paths.correction(nodes, points, targets, gamma)

    def solve(self, nodes):
        """Solve the circulation [m^2/s] and real strip loads [N] for fixed paths [m]."""
        lat = self.lat
        change = self.paths.correction(nodes, self.section, self.targets)
        alpha = None
        if self.method == "nonlinear":
            g, alpha, info = core.solve_llt_nonlinear(
                lat, self.flow, self.ground, use_symmetry=False, tolerance=1e-12, Vt=self.base + change
            )
            if not info.converged:
                raise ValueError("The nonlinear lifting line did not converge.")
        else:
            if self.method == "vlm":
                mat, rhs = self.base + np.einsum("ijk,ik->ij", change, lat.normal_bc), self.rhs
                if lat.fixed_control_points and self.ground is not None:
                    from ventorum.aero.section_slope import check_ground, steady_rows

                    # The feedback check uses the current matrix before
                    # the section correction. The solve keeps that term.
                    rows = steady_rows(lat)
                    idx = np.arange(lat.n_panels).reshape(rows.shape)
                    raw = mat.copy()
                    raw[idx[:, :, None], idx[:, None, :]] -= rows[:, :, None]
                    check_ground(raw, rows)
            else:
                mat, rhs = core.linear_llt_system(lat, self.flow, self.umap, self.base + change, ground=self.ground)
            g, cond = core.lu_solve_with_condition(mat, rhs)
            if not np.isfinite(cond) or cond * np.finfo(float).eps >= 1 or np.max(abs(mat @ g - rhs)) > 1e-10 * self.flow.V_inf:
                raise ValueError("Singular or inaccurate bound solve.")

        v = self.velocity(nodes, g, self.points, self.load_targets)
        n = lat.n_panels
        force = g[:, None] * np.cross(v[:n], lat.b - lat.a)
        if self.method == "vlm":
            leg = np.tile(loads.leg_strength(lat, g), self.repeat - 1)
            tangent = v[n:] - (v[n:] * self.normal).sum(1)[:, None] * self.normal
            force = np.vstack((force, (leg * self.scale)[:, None] * np.cross(tangent, self.legs)))
        force *= self.flow.rho
        moment = np.cross(self.points - self.ref, force).sum(0)
        strips = force.reshape(-1, lat.n_strips, lat.n_chord, 3).sum((0, 2))
        sg = g.reshape(lat.n_strips, lat.n_chord).sum(1)
        # Retain the same section moments as the rigid solve. The profile drag
        # has the dynamic pressure of the section speed of the current wake.
        if alpha is None:
            slope = lat.a0
            if self.method == "linear":
                slope = slope * section_speed_ratio(self.e, lat.chord_dir, lat.dl, np)
            alpha = lat.alpha_L0 + 2 * sg / (self.flow.V_inf * lat.chord * np.maximum(slope, 1e-9))
        cd = np.array([af.Cd(a) for af, a in zip(lat.airfoils, alpha)])
        cm = np.array([af.Cm(a) for af, a in zip(lat.airfoils, alpha)])
        cm0 = zero_lift_couple(lat.airfoils)
        if lat.geometric_camber is not None:
            cm[lat.geometric_camber] = 0.0
            cm0[lat.geometric_camber] = 0.0
        qs = self.q * lat.width * lat.chord
        speed = self._drag_speed(nodes, change, g, sg) if np.any(cd) else np.zeros(lat.n_strips)
        drag = 0.5 * self.flow.rho * speed * speed * lat.width * lat.chord * cd
        moment += np.cross(lat.qc_mid - self.ref, drag[:, None] * self.e).sum(0)
        # The section couple of the rigid loads (ventorum.aero.section_couple).
        geometry = couple_geometry(lat)
        couple = section_plane_couple(lat, self.e, cm, cm0, geometry.flap_cm)
        along, chordwise = couple_axis_parts(lat.chord_dir, lat.dl, self.e)
        moment += (qs * lat.chord * couple) @ (geometry.axis * along[:, None] + lat.chord_dir * chordwise[:, None])
        # A fresh trace prevents the rigid cache or a symmetry fold from
        # replacing the displaced exit points.
        trace = replace(
            lat,
            te_left=np.vstack([w[-1, :-1] for w in nodes]),
            te_right=np.vstack([w[-1, 1:] for w in nodes]),
            panel_mirror=np.full(n, -1),
            geom_cache={},
        )
        di = loads.trefftz_induced_drag(trace, sg, self.e, self.flow.rho, self.ground)[0] / self.qs
        f = strips.sum(0) / self.qs
        cl = f @ self.up
        roll, pitch, yaw = moment / (self.qs * np.array([-self.b, self.c, -self.b]))
        cdp = drag.sum() / self.qs if np.any(cd) else None
        totals = IntegratedResult(
            CL=cl,
            CDi=di,
            CDi_nearfield=f @ self.e,
            CDp=cdp,
            CD_total=di + cdp if cdp is not None else None,
            AR=self.ar,
            e=cl**2 / (np.pi * self.ar * di) if di > 1e-12 else np.nan,
            Cl=roll,
            Cm=pitch,
            Cn=yaw,
            CY=f @ np.cross(self.up, self.e),
        )
        components = [strips[s.strips].sum(0) @ self.up / self.qs for s in lat.surfaces]
        outputs = np.array([cl, di, totals.CDi_nearfield, totals.CY, roll, pitch, yaw, *components])
        if not np.isfinite(outputs).all():
            raise ValueError("Nonfinite wake loads.")
        return _State(nodes, g, strips, totals, outputs)

    def _drag_speed(self, nodes, change, g, sg):
        """Return the speed |W| [m/s] of the profile drag of each strip for the current wake paths.

        It is that of :func:`ventorum.aero.drag_speed.drag_speed` with the
        path correction of the curved wake at the section points. A lifting
        line uses the tensor of its section relation (*change* is that
        correction of the tensor [1/m]). *g* and *sg* are the circulation of
        the unknowns and of the strips [m^2/s].
        """
        lat, onset = self.lat, self.flow.V_inf * self.e
        if self.method == "vlm":
            line = drag_speed.section_lattice(lat)
            points = drag_speed.section_points(line)[0]
            targets = system.panel_targets(line, np.arange(line.n_panels), section_rows=False)
            extra = self.paths.correction(nodes, points, targets, g)
            return drag_speed.drag_speed(lat, sg[None], [self.flow], [self.ground], self.e[None], self.ref,
                                         onset[None], extra=extra[None])[0]
        W = onset + np.einsum("ijk,j->ik", self.base + change, g)
        # The tensor of the nonlinear line has no image of a ground polar. The linear line keeps it.
        if self.method == "linear":
            images = core.polar_image_velocity(lat, self.umap, self.ground)
            if images is not None:
                W = W - images * g[:, None]
        return np.linalg.norm(W, axis=1)

    def retrace(self, state, *, faces=False):
        """Integrate midpoint slopes at fixed streamwise stations [m]."""
        proposed = []
        peak = 0.0
        for w, widths, surf in zip(state.nodes, self.widths, self.lat.surfaces, strict=True):
            segment = np.diff(w[1:], axis=0)
            mid = 0.5 * (w[1:-1] + w[2:])
            if faces:
                span = np.diff(mid, axis=1)
                mid = 0.5 * (mid[:, :-1] + mid[:, 1:])
                widths = self.targets.rc[:: self.lat.n_chord][surf.strips]
            pts = mid.reshape(-1, 3)
            group = self.targets.group[surf.strips.start * self.lat.n_chord]
            tg = vortex.Targets(group=np.full(len(pts), group), rc=np.tile(widths, len(mid)))
            v = self.velocity(state.nodes, state.gamma, pts, tg).reshape(mid.shape)
            if faces:
                normal = np.cross(segment[:, :-1] + segment[:, 1:], span)
                normal /= np.linalg.norm(normal, axis=2, keepdims=True)
                peak = max(peak, np.max(abs((v * normal).sum(2))) / self.flow.V_inf)
                continue
            axial = v @ self.e
            if not np.isfinite(v).all() or np.min(axial) <= 0:
                raise ValueError("Nonpositive or invalid downstream velocity.")
            slope = v / axial[..., None]
            ds = (segment @ self.e)[..., None]
            target = w.copy()
            target[2:] = w[1] + np.cumsum(ds * slope, axis=0)
            peak = max(
                peak, np.linalg.norm(segment / ds - slope, axis=2).max(), np.linalg.norm(target - w, axis=2).max() / self.c
            )
            proposed.append(target)
        return proposed, float(peak)


def relax_wake(
    result: SolverResult,
    *,
    length: float = 2.0,
    step: float = 0.125,
    damping: float = 0.5,
    max_iterations: int = 200,
) -> RelaxedWake:
    """Relax a steady wake for one incompressible lattice result on the CPU.

    Parameters
    ----------
    result : SolverResult
        Converged VLM or numerical lifting-line result with freestream rays.
    length : float
        Distance from the last trailing edge to the exit in reference chords.
    step : float
        Maximum streamwise segment length in reference chords.
    damping : float
        Fraction of each undamped displacement to apply, in (0, 1].
    max_iterations : int
        Maximum number of updates.

    Returns
    -------
    RelaxedWake
        Last solved state. Inspect its convergence flag and trust note.

    Warns
    -----
    RuntimeWarning
        If the wake does not converge. A peak face leakage above
        FACE_LEAKAGE_LIMIT also counts as no convergence.

    Notes
    -----
    This experimental calculation does not change the input. The rigid
    trust score does not apply. Check the mesh, step and length separately.
    """
    for name, value in (("length", length), ("step", step), ("damping", damping)):
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if damping > 1 or not isinstance(max_iterations, (int, np.integer)) or isinstance(max_iterations, bool) or max_iterations < 1:
        raise ValueError("Use damping at most one and a positive integer iteration limit.")
    with solve_threads(getattr(result.details.get("lattice"), "n_panels", None)):
        return _relax(_Iteration(result, length, step), damping, max_iterations)


def _relax(trial, damping, max_iterations):
    nodes = tuple(trial.initial)
    trial.check(nodes, nodes)
    state = trial.solve(nodes)
    previous = None
    history = []
    good = 0
    reason = "Iteration limit."
    # As in Smith (1996), under-relax the displacement. Permit temporary
    # residual growth. A monotone line search can stall on a long sheet.
    for iteration in range(max_iterations + 1):
        try:
            target, error = trial.retrace(state)
        except ValueError as exc:
            reason = str(exc)
            history.append(np.inf)
            break
        history.append(error)
        if previous is not None:
            dg = abs((state.gamma - previous.gamma).reshape(-1, trial.lat.n_chord).sum(1)).max()
            stable = dg < 1e-5 * trial.flow.V_inf * trial.c and np.max(abs(state.outputs - previous.outputs)) < 1e-7
            good = good + 1 if error < 1e-5 and stable else 0
        if good >= 3 or iteration == max_iterations:
            break
        previous = state
        factor = damping
        for _ in range(9):
            nodes = tuple(x + factor * (y - x) for x, y in zip(state.nodes, target))
            try:
                trial.check(nodes, state.nodes)
                state = trial.solve(nodes)
                break
            except (ValueError, np.linalg.LinAlgError) as exc:
                reason = str(exc)
                factor *= 0.5
        else:
            break
        reason = "Iteration limit."
    leakage = trial.retrace(state, faces=True)[1]
    limit = 100 * FACE_LEAKAGE_LIMIT
    note = (
        "Experimental relaxed wake. Check mesh, step, free length and face leakage. "
        "Convergence tests the free paths and loads and requires a peak face leakage "
        f"at or below {limit:.3g}% of flight speed. "
        f"Peak face leakage in this run is {100 * leakage:.3g}% of flight speed. "
        "Peak leakage can increase with mesh refinement. The rigid trust score does not apply."
    )
    converged = good >= 3 and leakage <= FACE_LEAKAGE_LIMIT
    if good < 3:
        note += f" Wake did not converge. {reason}"
    elif not converged:
        note += " Wake did not converge. The free paths and loads met the iteration test."
    if leakage > FACE_LEAKAGE_LIMIT:
        note += f" The peak face leakage {100 * leakage:.3g}% is above the limit of {limit:.3g}% of flight speed."
    if not converged:
        note += " Returning the last iterate."
        warnings.warn(note, RuntimeWarning, stacklevel=3)
    dispatch = dict(
        device="cpu",
        precision="float64",
        reason="The GPU lattice pipelines support straight rays only. The curved wake uses CPU segment sums.",
    )
    return RelaxedWake(
        state.nodes,
        state.gamma,
        state.strip_force,
        state.totals,
        bool(converged),
        len(history) - 1,
        history,
        leakage,
        note,
        dispatch,
    )
