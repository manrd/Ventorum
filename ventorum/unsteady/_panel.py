"""Source-doublet mesh, sampling and loads for the public time marches.

Use the Morino, Chen and Suciu (1975) wake and the moving-body pressure
of Katz and Plotkin (2001, chapter 13) in ventorum.panel3d.unsteady.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ventorum.aero.system import freestream_direction, lift_direction, side_direction
from ventorum.core.datatypes import Aircraft, FlightCondition, SolverSettings
from ventorum.core.errors import InputError, ValidityError
from ventorum.core.trust import (
    REFINEMENT_RESIDUAL_UNRELIABLE,
    cap_nonconvergence_trust,
    cap_refinement_trust,
    isa_speed_of_sound,
)
from ventorum.panel3d.mesh import _check_no_node_displacements
from ventorum.panel3d.unsteady import (
    _DEFAULT_N_CHORD,
    _PanelMesh,
    _PanelStepper,
    _prepare_panel_mesh,
)
from ventorum.solvers.control_derivatives import _deflections, _difference_plan, _shifted
from ventorum.solvers.lattice_base import as_aircraft
from ventorum.solvers.panel3d import PanelMethodSolver, _auto_cpu_backend, _ground_of
from ventorum.unsteady.derivatives import (
    MIN_TRUST_WAKE_CHORDS,
    _apply_local_mach_trust,
    _check_incompressible_mach,
    _check_no_steady_rates,
    _progress_callback,
)
from ventorum.unsteady.gusts import _flow_basis, sharp_edged
from ventorum.unsteady.timedomain import (
    _check_control_command_limit,
    _check_motion_array,
    _check_prescribed_inputs,
    _check_wake_memory,
    _resolve_six_axis_motion,
    _sample_motion,
)
from ventorum.utils.parallel import run_cases
from ventorum.utils.validation import (
    _validate_solver_settings,
    check_symmetric_root_on_plane,
    validate_aircraft,
    validate_flight_condition,
)

_COEFFS = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
_LATERAL = frozenset(("roll", "yaw", "y"))

# Measured error [-] of Cm_alpha_dot against the Theodorsen value -pi/4 for
# a NACA 0004 wing of aspect ratio 40 in heave at k = 0.5027, with the tied
# step dt = c / (n V). A chord refinement study gives these values; a finer
# step at a fixed chord mesh does not reduce this error. Pair each count
# with its error and interpolate for the count in use.
_CM_ALPHA_DOT_ERROR = (
    (8, 0.303), (12, 0.215), (16, 0.163), (20, 0.128), (24, 0.103),
    (32, 0.067), (40, 0.0435), (48, 0.0266), (64, 0.0042),
)
# Above this count the error is below 3 % and the note is not given.
_CM_ALPHA_DOT_NOTE_LIMIT = 48


def _cm_alpha_dot_error(n_chord):
    """Return the measured Cm_alpha_dot error [-] at *n_chord* panels."""
    counts, errors = np.array(_CM_ALPHA_DOT_ERROR, dtype=float).T
    return float(np.interp(n_chord, counts, errors))


def panel_n_chord(settings, resolution):
    """Scale the nominal chord count [-] before any mesh allocation."""
    if (isinstance(resolution, (bool, np.bool_)) or not isinstance(resolution, (float, int, np.number))
            or not math.isfinite(resolution) or resolution <= 0):
        raise InputError("resolution must be a finite positive factor.")
    count = (_DEFAULT_N_CHORD if settings.n_chord is None else settings.n_chord) * float(resolution)
    if not math.isfinite(count) or round(count) < 2:
        raise InputError("resolution must give at least two chordwise panels and a finite count.")
    return round(count)


@dataclass
class _Plan:
    """One case with a private mesh and control rig, before dense assembly."""

    ac: Aircraft
    condition: FlightCondition
    settings: SolverSettings
    ground: Any
    prepared: _PanelMesh
    control_info: list[dict]

    @property
    def dt_default(self):
        """Tied time step [s]."""
        return self.prepared.dt_default

    @property
    def n_panels(self):
        """Full surface count [-], including the reflected half."""
        mesh = self.prepared.mesh
        return len(mesh.panels) * (2 if mesh.half else 1)

    @property
    def n_strips(self):
        """Full spanwise strip count [-]."""
        return len(self.prepared.strip_area)

    def time_grid(self, n_steps, t_end, dt):
        """Return the step count and step size [s] for planning and execution."""
        dt = self.dt_default if dt is None else dt
        if n_steps is None:
            ratio = t_end / dt
            if not math.isfinite(ratio):
                raise InputError("The ratio t_end / dt is too large.")
            n_steps = max(1, math.ceil(ratio - 1e-12))
        return n_steps, dt

    def grid(self, n_steps, t_end, dt, motion, controls, gust, initial_wake):
        """Resolve the grid and check arrays without calling any user function."""
        n_steps, dt = self.time_grid(n_steps, t_end, dt)
        # A disturbed start can have the attached, shed and far rows at t = 0.
        rows = n_steps + (3 if initial_wake == "steady" else 0)
        _check_wake_memory(rows, self.n_strips, dt, gust is not None)
        _check_prescribed_inputs(self, motion=motion, controls=None, gust=gust, n_pts=n_steps + 1)
        for name, spec in (controls or {}).items():
            if not callable(spec):
                values = _check_motion_array(spec, f"controls[{name!r}]", n_steps + 1)
                _check_control_command_limit(self, name, values, dt * np.arange(n_steps + 1))
        return n_steps, dt

    def steady(self, ac=None, condition=None):
        """Return the steady pressure solution at the fixed mean ground plane."""
        # Keep the float64 reference for trust, trim and steady differences.
        settings = self.settings.clone()
        if settings.panel_backend in ("auto", "gpu"):
            settings.panel_backend = _auto_cpu_backend()[0]
        return PanelMethodSolver().solve(
            self.ac if ac is None else ac, self.condition if condition is None else condition,
            settings, ground=self.ground,
        )

    def dispatch(self, n_steps):
        """Estimate one configuration per sample if the body matrix can change."""
        from ventorum import gpu

        ground = self.ground is not None
        configs = n_steps + 1 if ground or self.prepared.rig is not None else 1
        choice = PanelMethodSolver()._resolve_backend(
            self.settings, n_panels=len(self.prepared.mesh.panels), n_configs=configs, in_ground=ground,
        )
        # The steady solver also supports PyTorch alone. The unsteady
        # wake needs the matrix-free Warp kernel on a CUDA device.
        if choice[1] == "gpu" and (not gpu.available() or not gpu.warp_available()):
            reason = gpu.unavailable_reason() or "The panel wake needs NVIDIA Warp and CUDA."
            return _auto_cpu_backend()[0], "cpu", "float64", f"GPU unavailable. {reason}"
        return choice


def prepare_panel(geometry, condition, settings, *, resolution=1.0, controls=(), profile_drag=False,
                  longitudinal=False):
    """Build the geometry for one panel march or work estimate, without a solve."""
    ac = as_aircraft(geometry).clone()
    sett = settings.clone()
    _validate_solver_settings(sett, panel_surfaces=ac.surfaces)
    sett.n_chord = panel_n_chord(sett, resolution)
    if profile_drag:
        raise InputError("The inviscid panel march does not support profile_drag=True.")
    if sett.panel_kutta not in ("morino", "pressure"):
        raise InputError("Use Morino or pressure Kutta for the unsteady panel method.")
    if sett.panel_chord_spacing not in ("uniform", "cosine"):
        raise InputError("Use panel_chord_spacing='uniform' or 'cosine'.")
    if sett.panel_backend not in ("auto", "gpu", "numba", "numpy", "tenuon"):
        raise InputError("Use panel_backend='auto', 'numpy', 'numba', 'tenuon' or 'gpu'.")
    _check_incompressible_mach(condition)
    validate_flight_condition(condition)
    if condition.mach:
        raise ValidityError("The 3D panel method needs mach=None or mach=0.")
    _check_no_steady_rates(condition, "panel time march")
    validate_aircraft(ac)
    for surf in ac.surfaces:
        check_symmetric_root_on_plane(surf)
        _check_no_node_displacements(surf)
    ac.compute_reference_values()
    ground = _ground_of(condition, None, ac.moment_reference())
    info = [dict(name=c.name, deflection_rad=c.deflection, surface=s.name)
            for s in ac.surfaces for c in s.controls]
    prepared = _prepare_panel_mesh(
        ac, condition, sett, longitudinal=longitudinal, ground=ground, moving_controls=tuple(controls),
    )
    return _Plan(ac, condition, sett, ground, prepared, info)


def _deflected(ac, values):
    """Set absolute control angles [rad] on a copy."""
    changed = ac.clone()
    for surf in changed.surfaces:
        for c in surf.controls:
            if c.name in values:
                c.deflection = values[c.name]
    return changed


class _PanelMarch:
    """Supply the common motion, control and rigid-body march with panel loads."""

    te_correction = False

    def __init__(self, plan, n_steps, dt, gust, initial_wake, initial_wake_length, *, dispatch=None):
        self.plan = plan
        self.n_steps = n_steps
        self.time = dt * np.arange(n_steps + 1)
        self.dt, self.dt_default = dt, plan.dt_default
        self.n_chord = plan.settings.n_chord
        self.n_panels, self.n_strips = plan.n_panels, plan.n_strips
        self.initial_wake = initial_wake
        self.initial_wake_length = initial_wake_length
        self.gust_fn = gust
        self.delta0_by_name = {c["name"]: c["deflection_rad"] for c in plan.control_info}
        self.dispatch = plan.dispatch(n_steps) if dispatch is None else dispatch
        self.backend, self.device, self.precision, _ = self.dispatch
        self.notes = ["CD uses the near-field pressure force. The march is inviscid."]
        self.core = None
        self.last = None
        self.local_mach = np.zeros(n_steps + 1)
        self.clearance = np.full(n_steps + 1, np.inf)
        if plan.settings.panel_kutta == "pressure":
            self.initial_kutta = None
            self.kutta_iters = np.zeros(n_steps + 1, dtype=int)
            self.kutta_residual = np.zeros(n_steps + 1)
            self.kutta_converged = np.ones(n_steps + 1, dtype=bool)
        self.S_ref, self.c_ref, self.b_ref = plan.ac.S_ref, plan.ac.c_ref, plan.ac.b_ref
        cond = plan.condition
        self.qS = 0.5 * cond.rho * cond.V_inf**2 * self.S_ref
        self.e_x, self.e_y, self.e_z = _flow_basis(cond, plan.ground)
        self._sound = isa_speed_of_sound(cond.rho)
        self.dx_w = dt * cond.V_inf
        # Measure the upper edge panel along the chord at each strip midpoint.
        mesh = plan.prepared.mesh
        edge = mesh.nodes[mesh.wake_edges[:, 2:]]
        upper = mesh.nodes[mesh.panels[mesh.wake_edges[:, 0]]]
        lengths = 2 * np.linalg.norm(edge.mean(axis=1) - upper.mean(axis=1), axis=1)
        self.dx_te_mean = float(np.average(lengths, weights=np.linalg.norm(edge[:, 1] - edge[:, 0], axis=1)))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.device == "gpu" and self.core is not None:
            self.last = None
            self.core.release_gpu(force=True)

    def initialize(self, controls0):
        """Build a steady start at the time-zero control angles [rad]."""
        plan = self.plan
        settings = plan.settings.clone()
        prepared = plan.prepared
        if self.initial_wake == "steady":
            if self.initial_wake_length is not None:
                settings.panel_wake_length = self.initial_wake_length
            if any(c["name"] in controls0 and c["deflection_rad"] != controls0[c["name"]]
                   for c in plan.control_info):
                prepared = _prepare_panel_mesh(
                    _deflected(plan.ac, controls0), plan.condition, settings, ground=plan.ground,
                    longitudinal=prepared.mesh.half, moving_controls=tuple(controls0),
                )

        def build(stepper, **options):
            return stepper.from_aircraft(
                plan.ac, plan.condition, settings, prepared=prepared, backend=self.backend,
                dt=self.dt, gust=self.gust_fn, ground=plan.ground, initial_wake=self.initial_wake,
                **options,
            )

        if self.device == "gpu":
            from ventorum.gpu import memory as gpu_memory
            from ventorum.gpu.memory import DeviceMemoryShort
            from ventorum.gpu.panel_march import GPUPanelStepper

            try:
                self.core = build(GPUPanelStepper, precision=self.precision, n_steps=self.n_steps)
            except DeviceMemoryShort as exc:
                # A short device memory is not a refusal (owner decision):
                # fall back to the CPU with one warning, also for a GPU that
                # the user forced.
                reason = gpu_memory.warn_device_memory_fallback(exc, "The source-doublet march")
                self.dispatch = _auto_cpu_backend()[0], "cpu", "float64", reason
                self.backend, self.device, self.precision, _ = self.dispatch
        if self.device == "cpu":
            self.core = build(_PanelStepper)
        # Record the final device after the memory check.
        reason = " ".join(self.dispatch[3].split()).replace(".;", ";").rstrip(".")
        self._execution_note = (f"The source-doublet march ran on the {self.device.upper()} in {self.precision} "
                                f"({self.backend}). Device choice: {reason}.")
        self.notes.insert(0, self._execution_note)
        self.gust_fn = self.core._field
        if self.initial_wake == "steady":
            self.initial_wake_length = self.core.solver.wake_length

    @property
    def n_initial_wake(self):
        """Number of actual wake rows [-] after the initial sample."""
        return self.core.n_initial_wake

    def steady_loads(self, base, controls0):
        """Use the pressure drag that produced the moment in the trim balance."""
        if any(c["name"] in controls0 and c["deflection_rad"] != controls0[c["name"]]
               for c in self.plan.control_info):
            base = self.plan.steady(_deflected(self.plan.ac, controls0))
        t = base.totals
        return {k: float(t.CDi_nearfield if k == "CD" else getattr(t, k)) for k in _COEFFS}, None

    def min_ground_clearance(self, x, y, z, roll, pitch, yaw, dd_step):
        """Return the minimum height [m] of a node at the trial pose."""
        return self.core.min_ground_clearance(
            x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, controls=dd_step,
        )

    def save_state(self):
        """Keep the accepted loads for early termination on ground contact."""
        return self.core.save_state(), self.last

    def restore_state(self, saved):
        """Undo a trial or a trim probe."""
        state, self.last = saved
        self.core.restore_state(state)

    def _name_dense_solver(self):
        """Add the Tenuon dense solver that ran to the note on the device; PyTorch factors add nothing."""
        ran = self.core.solver.dense_solve_record()
        if ran is None:
            return
        text = " Tenuon DenseLU solved the dense systems"
        if ran["solve"] == "tenuon_mixed":
            steps = ran["refinement_steps"]
            text += (f" in mixed precision (a float32 factor with at most {steps} refinement step{'' if steps == 1 else 's'} "
                     "in float64 for 256 rows or more")
            text += "; the float64 LU fallback ran)" if ran["refinement_fallback"] else ")"
        self.notes[0] = f"{self._execution_note}{text}."

    def advance(self, *, dd_step=None, rate_step=None, **pose):
        """Record onset speed [m/s] and clearance [m] for the current trial."""
        i = self.core.step
        self.core._field = self.gust_fn
        self.last = loads = self.core.advance(controls=dd_step, controls_dot=rate_step, **pose)
        if self.device == "gpu":
            self._name_dense_solver()
        self.local_mach[i] = loads.peak_onset_speed / self._sound
        if self.plan.settings.panel_kutta == "pressure":
            # A retry writes the same sample. Contact excludes that sample.
            if i == 0:
                self.initial_kutta = loads.initial_kutta
            self.kutta_iters[i] = loads.kutta_iters
            self.kutta_residual[i] = loads.kutta_residual
            self.kutta_converged[i] = loads.kutta_converged
        if loads.clearance is not None:
            self.clearance[i] = loads.clearance
        return loads

    def strengths(self, store):
        """Return the final doublets [m^2/s], sources [m/s] and pressure coefficient [-]."""
        if store != "strengths":
            return {"wake_corners": None}
        copies = 2 if self.core.solver.mesh.half else 1
        if self.device == "gpu":
            mu, sigma, cp = self.core.surface_fields(self.last)
        else:
            mu, sigma, cp = self.last.mu, self.last.sigma, self.last.cp
        return dict(mu_body=np.tile(mu, copies), sigma_body=np.tile(sigma, copies),
                    cp=np.tile(cp, copies), mu_wake=self.core.wake_strengths(),
                    wake_corners=self.core.wake_corners())

    def trust(self, base, n_steps, mean=None):
        """Check the actual accepted history, including a possible early stop."""
        from ventorum.gpu import memory as gpu_memory

        trust = copy.deepcopy(base.totals.trust)
        notes = []
        for march in (self, mean):
            # A march on the CPU after a GPU memory fallback (its own, or the
            # one of the other history of an indicial pair) gives the note
            # with the device reason (owner decision).
            reason = None if march is None else march.dispatch[3]
            if gpu_memory.is_memory_fallback_reason(reason):
                note = gpu_memory.device_memory_note(reason)
                if note not in notes:
                    notes.append(note)
        if self.n_chord < _CM_ALPHA_DOT_NOTE_LIMIT:
            error = _cm_alpha_dot_error(self.n_chord)
            # Below the first measured count the error is larger than the held value.
            more = " or more" if self.n_chord < _CM_ALPHA_DOT_ERROR[0][0] else ""
            # The table was measured with the tied step.
            tied = "with the tied step, " if math.isclose(self.dt, self.dt_default, rel_tol=1e-12) else ""
            notes.append(
                f"Known limit: {tied}the incidence-rate pitching moment Cm_alpha_dot is "
                f"about {100 * error:.2g} %{more} from the Theodorsen value -pi/4 at n_chord = {self.n_chord}. "
                "It converges with joint chord and time refinement: a finer step alone does not help."
            )
        kutta_failed = False
        if self.plan.settings.panel_kutta == "pressure":
            accepted = slice(None, n_steps + 1)
            for march, label in ((self, ""), (mean, " in the mean history")):
                if march is None:
                    continue
                iterations = march.kutta_iters[accepted].max()
                peak = march.kutta_residual[accepted].max()
                failed = np.flatnonzero(~march.kutta_converged[accepted])
                parts = []
                if len(failed):
                    parts.append(f"at {len(failed)} of {len(march.kutta_converged[accepted])} samples "
                                 f"(first sample {failed[0]})")
                if march.initial_kutta is not None:
                    count, jump, closed = march.initial_kutta
                    iterations = max(iterations, count)
                    peak = np.maximum(peak, jump)
                    if not closed:
                        parts.insert(0, "on the initial sheet")
                status = "did not converge " + " and ".join(parts) if parts else "converged"
                kutta_failed = kutta_failed or bool(parts)
                notes.append(f"Pressure Kutta {status}{label}. Maximum Newton iterations {iterations}. "
                             f"Largest absolute edge pressure jump {peak:.6g}.")
        if kutta_failed and trust is not None:
            # Apply the penalty of a steady solve that did not converge.
            totals = base.totals
            trust = cap_nonconvergence_trust(trust, totals.CL, totals.CDi, totals.CD_total)
        if not math.isclose(self.dt, self.dt_default, rel_tol=1e-12):
            notes.append(f"Explicit dt = {self.dt:.6g} s breaks the mesh tie "
                         f"(mean panel step {self.dt_default:.6g} s). Check time convergence.")
        if self.initial_wake_length is None:
            length = n_steps * self.dx_w
        else:
            # The finite starting sheet stays fixed until the first disturbance.
            length = self.initial_wake_length + max(
                0, self.core.n_rows + 1 - self.n_initial_wake,
            ) * self.dx_w
        if length < MIN_TRUST_WAKE_CHORDS * self.c_ref:
            notes.append(f"The short wake length ({length / self.c_ref:.4g} reference chords) is below "
                         f"{MIN_TRUST_WAKE_CHORDS:g} chords. Check the start transient.")
        gap = np.min(self.clearance[:n_steps + 1])
        chord = max(c.chord for s in self.plan.ac.surfaces for c in s.sections)
        if gap < max(0.3, 1 / self.n_chord) * chord:
            notes.append(f"Minimum panel clearance was {gap:.5g} m ({gap / chord:.4g} of the largest chord). "
                         "Check gap resolution and viscous effects.")
        if getattr(self.core, "fk_skipped", False):
            notes.append("The Froude-Krylov term is not applied to a non-uniform gust. "
                         "It is first order only for a gust that is uniform in space.")
        if self.precision == "float32":
            from ventorum.gpu.panel_march import REFINEMENT_FLOOR

            residual = self.core.max_residual
            if mean is not None:
                # The indicial derivative uses both histories. Propagate NaN.
                residual = np.maximum(residual, mean.core.max_residual)
            if not math.isfinite(residual) or residual > REFINEMENT_FLOOR:
                severe = not math.isfinite(residual) or residual > REFINEMENT_RESIDUAL_UNRELIABLE
                limit = "UNRELIABLE" if severe else "MODERATE"
                notes.append(f"The float32 LU refinement missed the relative residual limit "
                             f"of {REFINEMENT_FLOOR:g} (largest residual {residual:.3g}). "
                             f"The rating is at most {limit}. Check the result in float64.")
                if trust is not None:
                    totals = base.totals
                    trust = cap_refinement_trust(trust, residual, REFINEMENT_FLOOR,
                                                 totals.CL, totals.CDi, totals.CD_total)
        if trust is not None:
            trust.warnings.extend(notes)
        peak = int(np.argmax(self.local_mach[:n_steps + 1]))
        _apply_local_mach_trust(trust, notes, base.totals, self.local_mach[peak], self.time[peak])
        return trust, notes


def _history(march, motion, controls, report):
    """Sample a prescribed motion once. Retain only the last surface fields."""
    time = march.time
    axes = _resolve_six_axis_motion(None, None, motion, time, march.dt, march.notes)
    angles, rates = {}, {}
    for name, spec in (controls or {}).items():
        angles[name], rates[name] = _sample_motion(
            spec, time, march.dt, f"controls[{name!r}]", march.notes, exact_hold=True,
        )
        _check_control_command_limit(march.plan, name, angles[name], time)
    march.initialize({name: values[0] for name, values in angles.items()})
    coeffs = {key: np.empty(len(time)) for key in _COEFFS}
    strips = np.empty((len(time), march.n_strips))
    gust = np.empty((len(time), 3))
    pose = {key: arr for key, (arr, _) in axes.items()}
    pose.update({key + "_dot": dot for key, (_, dot) in axes.items()})
    for i in range(len(time)):
        loads = march.advance(
            **{key: arr[i] for key, arr in pose.items()},
            dd_step={key: arr[i] for key, arr in angles.items()},
            rate_step={key: arr[i] for key, arr in rates.items()},
        )
        for key, arr in coeffs.items():
            arr[i] = getattr(loads, key)
        strips[i] = loads.strip_cl
        gust[i] = loads.gust_ref
        if report is not None and i:
            report(i)
    return dict(**pose, **coeffs, strip_cl=strips, gust_velocity=gust, controls=angles, controls_dot=rates)


def _metadata(march, base, mean=None):
    """Collect the public mesh, axes, units and trust of a prescribed history."""
    ac, cond = march.plan.ac, march.plan.condition
    trust, notes = march.trust(base, march.n_steps, mean)
    peak = int(np.argmax(march.local_mach))
    return dict(
        solver_type="panel3d", device=march.device, precision=march.precision,
        time=march.time, s=(2 * cond.V_inf / ac.c_ref) * march.time,
        n_steps=march.n_steps, dt=march.dt, n_chord=march.n_chord, n_panels=march.n_panels,
        n_strips=march.n_strips, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref,
        ref_point=ac.moment_reference().copy(), in_ground_effect=march.plan.ground is not None,
        h_m=cond.h, base=base, trust=trust, trust_notes=notes, notes=march.notes + notes,
        peak_local_mach=float(march.local_mach[peak]), peak_local_mach_time=float(march.time[peak]),
    )


def solve_panel_case(geometry, condition, settings, *, resolution, n_steps, t_end, dt, store,
                     motion=None, controls=None, gust=None, initial_wake="impulsive", initial_wake_length=None,
                     profile_drag=False, estimate_only=False, progress=False, flight=None):
    """Run one prescribed or coupled history on its own panel geometry."""
    from ventorum.unsteady.response import TimeResponseResult, _initial_wake_note

    if controls is not None and not isinstance(controls, Mapping):
        raise InputError("controls must be a mapping from control name to history.")
    if motion is not None and not isinstance(motion, Mapping):
        raise InputError("motion must be a mapping from axis name to history.")
    dofs = () if flight is None else flight["dofs"]
    longitudinal = (gust is None and not _LATERAL.intersection(motion or {})
                    and isinstance(dofs, (tuple, list)) and not _LATERAL.intersection(dofs))
    plan = prepare_panel(geometry, condition, settings, resolution=resolution, controls=controls or (),
                         profile_drag=profile_drag, longitudinal=longitudinal)
    n_steps, dt = plan.grid(n_steps, t_end, dt, motion, controls, gust, initial_wake)
    if estimate_only:
        from ventorum.agent.tools import _panel_march_work

        return _panel_march_work(
            (plan.n_panels, plan.n_strips, plan.dt_default), ground=plan.ground is not None,
            moving=bool(controls), steady=initial_wake == "steady", n_steps=n_steps,
            t_end_s=None, dt_s=dt, n_marches=1, panel_kutta=plan.settings.panel_kutta,
        )
    base = plan.steady()
    with _PanelMarch(plan, n_steps, dt, gust, initial_wake, initial_wake_length) as march:
        ac = plan.ac
        if flight is not None:
            from ventorum.unsteady.flight import _build_free_flight_result
            from ventorum.unsteady.freeflight import _solve_free_flight

            rp = ac.moment_reference()
            resp = _solve_free_flight(
                None, condition, panel=march, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref, ref_point=rp,
                n_steps=n_steps, dt=dt, ground=plan.ground, motion=motion, controls=controls, gust=gust,
                initial_wake=initial_wake, initial_wake_length=initial_wake_length,
                steady_loads=lambda angles: march.steady_loads(base, angles), **flight,
            )
            return _build_free_flight_result(
                resp, lattice=None, condition=condition, ac=ac, rp=rp, ground=plan.ground,
                base=base, store=store, panel=march,
            )

        history = _history(march, motion, controls, _progress_callback(progress, "step", n_steps))
        meta = _metadata(march, base)
        wake_note = _initial_wake_note(initial_wake, march.n_initial_wake, march.initial_wake_length)
        meta["notes"].append(wake_note)
        meta["trust_notes"].append(wake_note)
        if meta["trust"] is not None:
            meta["trust"].warnings.append(wake_note)
        return TimeResponseResult(
            **history, **meta, V_inf=condition.V_inf, rho=condition.rho, dt_default=plan.dt_default,
            dx_w=march.dx_w, dx_te_mean=march.dx_te_mean, store=store,
            gamma_bound=None, gamma_wake=None, initial_wake=initial_wake,
            n_initial_wake=march.n_initial_wake, initial_wake_length=march.initial_wake_length,
            **march.strengths(store),
        )


def panel_batch(single, geometry, condition, settings, cases, n_jobs, **shared):
    """Run GPU cases in order. Use the thread plan for CPU batches."""
    from ventorum import gpu
    from ventorum.unsteady.response import _reraise_with_case_index

    def run_one(indexed):
        i, case = indexed
        try:
            return single(geometry, condition, settings, **shared, **case)
        except Exception as exc:
            _reraise_with_case_index(exc, i)

    # Use the actual surface size to plan the inner kernel thread count.
    plan = prepare_panel(geometry, condition, settings, resolution=shared["resolution"])
    n_steps, _ = plan.time_grid(shared["n_steps"], shared["t_end"], shared["dt"])
    # A moving control can insert extra panels and cross the GPU threshold.
    # Keep automatic dispatch outside CPU workers in that case.
    if plan.dispatch(n_steps)[1] == "gpu" or (
        settings.panel_backend == "auto" and gpu.get_device() == "auto"
        and any(case.get("controls") is not None for case in cases) and gpu.warp_available()
    ):
        return [run_one(item) for item in enumerate(cases)]
    return run_cases(run_one, list(enumerate(cases)), n_panels=plan.n_panels, n_jobs=n_jobs)


def _steady_derivatives(plan, control, base):
    """Difference pressure loads on the fixed mean axes and ground plane [1/rad]."""
    cond = plan.condition
    axes = np.array([lift_direction(cond.alpha), freestream_direction(cond.alpha, cond.beta),
                     side_direction(cond.alpha, cond.beta)])
    delta = 1e-4
    scheme, shifts = "central", (delta, -delta)
    if control is not None:
        scheme, shifts = _difference_plan(_deflections(plan.ac, control), delta, math.degrees(delta), control)

    def fixed_axes(t, state):
        force = (t.CDi_nearfield * freestream_direction(state.alpha, state.beta)
                 + t.CL * lift_direction(state.alpha) + t.CY * side_direction(state.alpha, state.beta))
        return np.array([*(axes @ force), t.Cl, t.Cm, t.Cn])

    samples = []
    for shift in shifts:
        state = cond.clone()
        ac = plan.ac
        if control is None:
            state.alpha += shift
        else:
            ac = _shifted(ac, control, shift)
        samples.append(fixed_axes(plan.steady(ac, state).totals, state))
    if scheme == "central":
        diff = (samples[0] - samples[1]) / (2 * delta)
    else:
        diff = (-3 * fixed_axes(base.totals, cond) + 4 * samples[0] - samples[1]) / (2 * shifts[0])
    return dict(zip(_COEFFS, map(float, diff), strict=True))


def panel_indicial(geometry, condition, settings, *, resolution, kind, control, s_end, amplitude,
                   profile_drag, estimate_only, progress):
    """Subtract the mean panel transient, including its pressure drag."""
    from ventorum.unsteady.response import IndicialResult

    names = () if control is None else (control,)
    plan = prepare_panel(geometry, condition, settings, resolution=resolution, controls=names,
                         longitudinal=True, profile_drag=profile_drag)
    if control is not None:
        _check_control_command_limit(plan, control, amplitude, 0.0, increments=True)
    speed = condition.V_inf
    end = s_end * plan.ac.c_ref / (2 * speed)
    n_steps, dt = plan.grid(None, end, None, None, None, None, "impulsive")
    if estimate_only:
        from ventorum.agent.tools import _panel_march_work

        return _panel_march_work(
            (plan.n_panels, plan.n_strips, dt), ground=plan.ground is not None, moving=bool(names),
            steady=False, n_steps=n_steps, t_end_s=None, dt_s=dt, n_marches=2, panel_kutta=plan.settings.panel_kutta,
        )
    base = plan.steady()
    pert_plan = plan
    controls = mean_controls = None
    gust = None
    if kind == "alpha":
        velocity = speed * math.cos(condition.beta) * amplitude * lift_direction(condition.alpha)

        def gust(points, t):
            return np.broadcast_to(velocity, points.shape)

    elif kind == "gust":
        direction = freestream_direction(condition.alpha, condition.beta)
        front = float(np.min(plan.prepared.mesh.nodes @ direction))
        gust = sharp_edged(speed * amplitude, "vertical", x_front=front)
    else:
        # Use the same absolute command as the prescribed response when
        # the name has one trim angle. Multiple trims need separate increments.
        trim = {c["deflection_rad"] for c in plan.control_info if c["name"] == control}
        ac = plan.ac
        if len(trim) == 1:
            angle = trim.pop()
            controls = {control: np.full(n_steps + 1, angle + amplitude)}
            mean_controls = {control: np.full(n_steps + 1, angle)}
        else:
            ac = _shifted(ac, control, amplitude)
        pert_plan = prepare_panel(ac, condition, plan.settings, controls=names, longitudinal=True)
    # Use the same arithmetic on both sides of the difference.
    # Release the perturbed wake and factors before the mean history.
    with _PanelMarch(pert_plan, n_steps, dt, gust, "impulsive", None) as pert:
        high = _history(pert, None, controls, _progress_callback(progress, "step", 2 * n_steps))
    with _PanelMarch(plan, n_steps, dt, None, "impulsive", None, dispatch=pert.dispatch) as mean:
        low = _history(mean, None, mean_controls, _progress_callback(progress, "step", 2 * n_steps, offset=n_steps))
    if mean.device != pert.device:
        # Free memory fell between checks. Repeat the first history on
        # the CPU with a fresh control rig and no duplicate progress.
        fresh = prepare_panel(pert_plan.ac, condition, plan.settings, controls=names, longitudinal=True)
        with _PanelMarch(fresh, n_steps, dt, gust, "impulsive", None, dispatch=mean.dispatch) as pert:
            high = _history(pert, None, controls, None)
    values = {key: (high[key] - low[key]) / amplitude for key in (*_COEFFS, "strip_cl")}
    meta = _metadata(pert, base, mean)
    steady = None if kind == "gust" else _steady_derivatives(plan, control, base)
    return IndicialResult(**values, **meta, kind=kind, control=control, amplitude=amplitude, steady=steady)
