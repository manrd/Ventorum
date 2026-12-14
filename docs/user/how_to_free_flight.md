# Compute free-body flight with the time-domain solver

`ventorum.free_flight` couples the lattice or panel march of `ventorum.time_response` to the rigid-body equations of motion. The aircraft moves freely in the degrees of freedom that you select, under the aerodynamic loads, gravity, a point thrust force and moment, and control deflections that can depend on time or on the state. The run is in free air or over flat ground (`condition.h` set), in incompressible flow (Mach 0.3 or less). On the lattice, a stated Mach number (`condition.mach`) up to 0.3 gives no compressibility correction: the march and the steady imbalance are both incompressible, also in ground effect. The trust checks use the stated Mach number.

## Free flight with section thickness

Use `SolverSettings(solver_type="panel3d")` for a closed surface. Choose
`resolution` as in the [panel time response](how_to_time_response.md#use-the-3d-panel-method).
It scales the chord mesh and the reciprocal time step together.
Use the same mass, inertia tensor, state feedback, thrust, gust and
`dofs` inputs. Use `panel_kutta="morino"` (default) or
`panel_kutta="pressure"` on the CPU or GPU. Check `trust_notes` for
pressure Kutta convergence at the accepted steps.

The panel march uses the same device selection as `time_response`.
If CUDA or Warp is unavailable, the solver uses the CPU. If GPU memory
is insufficient, automatic selection uses the CPU and an explicit GPU
request raises `MemoryError`. Check `notes` for the device choice.
On CUDA the solver saves the accepted wake and
doublet history on the device. It restores them before each trial
and discards the residual of a rejected trial. Omit
`polars`, `dynamic_stall`, `profile_drag` and `mach`. For trim, set
`initial_wake="steady"` and use
the steady imbalance from this solver with the same resolution and
control commands. Its drag comes from surface pressures.

With `dofs=()`, the prescribed history gives the same loads as
`time_response`. With free motion, the solver tests the trial pose of
the thick skin, including the moving flap, before it applies the
ground images. At contact it returns the last valid sample and sets
`ground_contact_step` to the rejected step. A batch gives each case a
separate wake. CPU batches use the same thread plan as a lattice
batch. GPU cases run one after another.

## Inputs

- `geometry`, `condition`, `settings`: as in `ventorum.time_response`. The pose, the rotations and the coefficients use `Aircraft.ref_point` [m].
- `mass` [kg] and `inertia` [kg m^2]: the inertia tensor about the centre of gravity in geometry axes, shape (3, 3), symmetric and positive definite.
- `cg` [m]: the centre of gravity in geometry axes. The default is `Aircraft.ref_point`.
- `dofs`: the free degrees of freedom, a subset of `("x", "y", "z", "roll", "pitch", "yaw")`. The default is all six. The other degrees of freedom follow `motion` (default zero).
- `t_end` [s] or `n_steps`: give exactly one. On the lattice, `dt` [s] defaults to `dx_TE / V_inf`.
- `initial_state`: initial displacements (`"z"`, `"pitch"`, ...) [m, rad] and rates (`"z_dot"`, `"pitch_dot"`, ...) [m/s, rad/s] of the free degrees of freedom.
- `controls`: control deflections [rad] keyed by control name, as arrays, callables `fn(t)` or callables `fn(t, state)`. The values are absolute deflections: they replace the geometry deflection from t = 0, and the steady imbalance uses the values at t = 0. A commanded deflection above the limit of a built deflection (`MAX_CONTROL_DEFLECTION_DEG`, 30 deg) raises `InputError`: a time history before the march, a state-dependent value when it is evaluated.
- `thrust`: a callable `thrust(t)` or `thrust(t, state)` that returns `(force, moment)` in body axes [N, N m]. `thrust_point` [m] is the point of the force (default the centre of gravity).
- `gust`: a gust field from `ventorum.unsteady.gusts`, as in `ventorum.time_response`.
- On the lattice, set `profile_drag=True` to include quasi-steady section drag and its moment in the motion and trim. The default is off. Specify `Cd0` on a linear section or supply a tabulated polar. The default linear section has zero drag.
- `gravity` [m/s^2]: default 9.80665.
- `initial_wake`: `"impulsive"` (default, no wake at `t = 0`) or `"steady"` (starts from the steady flow of the mean state on the lattice with `N0 = ceil(L0 / dx_w)` steady initial wake rows).
- `initial_wake_length` [m]: optional length `L0` [m] of the steady initial wake (lattice default `max(20 * c_ref, 5 * b_ref)` [m]); allowed only with `initial_wake="steady"`.

`state` is a `ventorum.FlightState`: the time `t`, the six displacements `x, y, z, roll, pitch, yaw`, the six rates `x_dot, ..., yaw_dot` and the current control deflections `controls`. Inside the coupling sub-iterations of a step, the record holds the current iterate.

## Frames and signs

The inertial frame is the mean-flight frame. It translates at the constant mean flight velocity of `condition`. Its x axis is aft along the mean flight path, its z axis is up (along the lift direction in free air, along the ground normal in ground effect), and its y axis is to the right. Gravity acts along -z. The pose is the displacement of `ref_point` and the 3-2-1 Euler rotation about it, with AVL signs: roll > 0 right wing down, pitch > 0 nose up, yaw > 0 nose right. A positive control deflection moves the trailing edge down.

### Use section stall data

For the lattice, pass [the same polar and separation inputs](how_to_time_response.md#couple-a-polar-to-the-wake)
to `free_flight` or `free_flight_batch`. Use `initial_wake="steady"`
for both the trim probe and the flight. This sets the mean circulation
and the attachment state from the static polar. Each trial of a flight
step starts from the same saved wake and strip state. Only the final
trial advances the history. With an impulsive start the reported steady
imbalance excludes the strip correction. Check both the strip warnings
and the flight residuals before you use a result near stall.

## Trim the mean state

The march starts impulsively: there is no wake at t = 0, and the starting wake forms over the first chord lengths of travel. The load at t = 0 is therefore not the steady load.

:::{include} ../_measured.inc
:start-after: <!-- start-load:start -->
:end-before: <!-- start-load:end -->
:::

Do not trim with `initial_force_imbalance_body`: it cancels the load at t = 0 only.

Use the same `profile_drag`, `initial_wake` and starting wake length in the
probe and the trimmed run. Negate `steady_force_imbalance_body` and
`steady_moment_imbalance_body` to get the trim force and moment at the
centre of gravity. The imbalance includes weight and excludes thrust.

With an impulsive start, the steady VLM supplies the trim loads. By
default these exclude the profile force and its moment. With
`profile_drag=True`, trim uses total drag and includes the moment of
each strip drag force about the centre of gravity. The separate steady
result `res.base` always retains the full section loads. With a steady
start the ring march supplies its own trim loads, including profile drag
when selected. A longer starting wake reduces the small drift after trim.

```python
import numpy as np
import ventorum as vt

# aircraft, cond and settings as in examples/15_free_flight.py
probe = vt.free_flight(aircraft, cond, settings, mass=80.0, inertia=np.diag([16.0, 24.0, 36.0]), dofs=(), n_steps=1)
force_b = -probe.steady_force_imbalance_body
moment_b = -probe.steady_moment_imbalance_body

res = vt.free_flight(
    aircraft,
    cond,
    settings,
    mass=80.0,
    inertia=np.diag([16.0, 24.0, 36.0]),
    dofs=("z", "pitch"),
    n_steps=100,
    thrust=lambda t: (force_b, moment_b),
    controls={"elevator": lambda t, state: 0.10 * state.pitch_dot},  # pitch damper
)
```

The body still moves a little while the starting wake forms. Start a disturbance after this transient, for example a few chord lengths of travel after t = 0.

To trim without the starting transient, set `initial_wake="steady"`. The solver populates `N0 = ceil(L0 / dx_w)` steady initial wake rows at the mean pose (with the `t = 0` control deflections; default `L0 = max(20 * c_ref, 5 * b_ref)` [m], or a custom `initial_wake_length` [m]) and solves the steady bound and wake circulations before step 1. The trim is the step-0 load of this march at the mean pose without the gust, because the steady wake is solved without the gust. The trimmed body then stays near rest from `t = 0`, and a control input or gust can start at `t = 0`:

For example, add profile drag to the example aircraft and trim the steady start.

```python
for surface in aircraft.surfaces:
    for section in surface.sections:
        section.airfoil = vt.LinearAirfoil(Cd0=0.008)
probe_steady = vt.free_flight(
    aircraft, cond, settings, mass=80.0, inertia=np.diag([16.0, 24.0, 36.0]), dofs=(), n_steps=1,
    initial_wake="steady", profile_drag=True,
)
force_s = -probe_steady.steady_force_imbalance_body
moment_s = -probe_steady.steady_moment_imbalance_body

res_steady = vt.free_flight(
    aircraft,
    cond,
    settings,
    mass=80.0,
    inertia=np.diag([16.0, 24.0, 36.0]),
    dofs=("z", "pitch"),
    n_steps=100,
    thrust=lambda t: (force_s, moment_s),
    initial_wake="steady",
    profile_drag=True,
)
```

## Run a batch of cases

Use `ventorum.free_flight_batch` to run many free-flight cases of one aircraft in one call. Ventorum validates the shared inputs and builds the lattice once, then runs each case through the exact solver path of `ventorum.free_flight` so every result equals the single call bit for bit:

```python
import math

cases = [
    {"dofs": ("z", "pitch"), "initial_state": {"pitch_dot": math.radians(3.0)}, "thrust": lambda t: (force_b, moment_b)},
    {"dofs": ("z", "pitch"), "thrust": lambda t: (force_b, moment_b), "controls": {"elevator": lambda t, s: 0.10 * s.pitch_dot}},
    {"dofs": ("z", "pitch"), "thrust": lambda t: (force_s, moment_s), "gust": vt.one_minus_cosine(1.5, 5.0),
     "initial_wake": "steady", "profile_drag": True},
]
results = vt.free_flight_batch(
    aircraft, cond, settings,
    cases=cases, mass=80.0, inertia=np.diag([16.0, 24.0, 36.0]),
    n_steps=100, n_jobs="auto",
)
```

- Pass shared arguments once at the top level. These include `geometry`, `condition`, `settings`, `mass`, `inertia`, `cg`, `t_end` or `n_steps`, `dt`, `gravity`, `store`, `coupling_tol` and `max_subiterations`. Share `resolution` for panels or `polars` and `dynamic_stall` for the lattice.
- Each dict in `cases` accepts `dofs`, `initial_state`, `motion`, `controls`, `thrust`, `thrust_point`, `gust`, `profile_drag`, `initial_wake` and `initial_wake_length`. An empty `cases` list raises `InputError`. An unknown key or a shared key inside a case raises `InputError` naming the case index and key.
- Results return in case order as `list[FreeFlightResult]`. If a case fails, its error is raised with `cases[i]` in the message (no partial list).
- On the CPU, cases run in parallel worker threads (`n_jobs="auto"` by default), so Python callables (including state-dependent `controls` and `thrust` lambdas) work without pickling. On the GPU, cases run one after another.

## Results

`res` is a `ventorum.FreeFlightResult`. It holds the histories of the pose and rates, the controls, the thrust, the coefficients `CL, CD, CY` (mean wind axes) and `Cl, Cm, Cn` (body axes of the mean state), the dimensional aerodynamic force and moment at the centre of gravity in the inertial frame, the kinetic and potential energy, the work of the aerodynamic loads and of the thrust, the angular momentum, the initial and steady imbalances, the coupling sub-iterations and residuals per step, the trust record and the notes. `res.to_dict()` gives a JSON-safe dictionary. `store="strengths"` also keeps the final ring strengths and wake corners.

The `ventorum_free_flight` and `ventorum_free_flight_batch` tools report `gust_velocity_m_s` [m/s] and `peak_local_mach_time_s` [s] for each case. In Python, the corresponding fields are `gust_velocity` and `peak_local_mach_time`.

## Ground effect

With `condition.h` set, the mean state is over flat ground. When a wing, flap or vortex ring node (the ring lattice extends aft of the trailing edge) reaches the ground in free flight, the run stops at that step. The result holds the valid steps, `res.ground_contact` is True, `res.ground_contact_step` gives the step, and a note gives the time and the lowest node.

## Notes and limits

- The coupling is implicit, with sub-iterations and Aitken relaxation. `coupling_tol` [-] (default 1e-10) is the relative state tolerance and `max_subiterations` (default 20) the limit per step. A step that does not reach the tolerance gets a note, and the run continues. Light bodies need more sub-iterations, because the apparent-mass load is large compared with the inertia: increase `max_subiterations` for them.
- The rate of a time callable comes from a small central difference. A jump in a callable (a step input) has no finite rate. The solver finds a jump from the sampled values and rates, uses the grid rate of the sampled values next to it, as for an array input, and adds a note. The impulse of the jump is then spread over two time steps. For a defined input rate, give a smooth input (for example a sine doublet) or an array.
- **Device and precision.** The lattice solver runs on the CPU (float64) or on a CUDA GPU (`float64` or `float32`), controlled by `ventorum.gpu.set_device` (`VENTORUM_DEVICE`) and `ventorum.gpu.set_precision` (`VENTORUM_GPU_PRECISION`). On the GPU, wake buffers stay on the device across coupling sub-iterations (only the step loads return to the host) and are freed when the call ends. `res.device` and `res.precision` record what ran, and `res.notes` states the device or any fallback reason. A Python `gust` callable is evaluated on the host at every step and copies its velocities to the device, which adds a host cost per step.
- Use at least 8 chordwise lattice panels for the unsteady pitching moment; fewer panels give a trust warning.
- Both methods convect the wake with the free stream plus the gust. They omit roll-up.

:::{include} ../_measured.inc
:start-after: <!-- free-flight:start -->
:end-before: <!-- free-flight:end -->
:::

Pass `initial_wake="steady"` to `ventorum.free_flight` if you want to run the same cases from the steady mean flow without the starting transient. The [time-domain theory chapter](../theory/unsteady_time_domain.md) gives the equations and the verification.
