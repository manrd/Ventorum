# Compute time-domain unsteady response and gusts

`ventorum.time_response` marches a lifting surface or aircraft in the time domain with a prescribed wake on a vortex lattice or a closed panel mesh, in free air or in flat-ground effect. It supports six-axis rigid-body motion, moving control surfaces and arbitrary convected gust or wind-shear fields. `ventorum.indicial_response` computes unit-step Wagner, Kussner and control-step responses as functions of distance travelled in semichords `s = 2 V_inf t / c_ref`.

## Basic usage: motion and moving controls

Pass an `Aircraft` or `LiftingSurface`, a mean `FlightCondition`, optional `SolverSettings`, and either `t_end` [s] or `n_steps` [-] (give exactly one).

```python
import math
import numpy as np
import ventorum as vt

flap = vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.75, deflection=0.0)
wing = vt.LiftingSurface(
    name="wing",
    semi_span=3.0,
    sections=[
        vt.WingSection(y_frac=0.0, chord=1.0),
        vt.WingSection(y_frac=1.0, chord=1.0),
    ],
    controls=[flap],
)
aircraft = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(3.0))
settings = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=8, chord_spacing="uniform")

omega = 2.0 * 0.25 * cond.V_inf / 1.0  # reduced frequency k = 0.25
res = vt.time_response(
    aircraft,
    cond,
    settings,
    n_steps=48,
    motion={"pitch": lambda t: math.radians(2.0) * math.sin(omega * t)},
    controls={"flap": lambda t: math.radians(5.0) * math.sin(omega * t + 0.25 * math.pi)},
)
print("CL range:", np.min(res.CL), np.max(res.CL))
print("Cm range:", np.min(res.Cm), np.max(res.Cm))
```

- `motion` maps any subset of `"x"`, `"y"`, `"z"` [m] (translations along the mean-flight basis) and `"roll"`, `"pitch"`, `"yaw"` [rad] (intrinsic 3-2-1 rotations about `ref_point`, AVL signs: `roll > 0` right wing down, `pitch > 0` nose up, `yaw > 0` nose right) to either a 1-D array of length `n_steps + 1` or a callable of time `t` [s].
- `controls` maps control-surface names (`ControlSurface.name`) to deflection histories [rad] (1-D array of length `n_steps + 1` or callable of `t` [s]). Moving controls require a chordwise lattice (`n_chord >= 2`). A commanded deflection of each physical control must meet the limit of a built deflection (`MAX_CONTROL_DEFLECTION_DEG`, 30 deg, of `ventorum.geometry.controls`); a larger sampled value raises `InputError` before the march. For `indicial_response` with `kind="control"`, the built deflection plus the step is checked.
- The rate of an array input comes from second-order differences on the time grid. The rate of a callable comes from a small central difference of the callable. A callable with a jump (a step input) has no finite rate: the solver finds the jump, uses the grid rate of the sampled values next to it (as for an array), and adds a note.
- On the lattice, `dt` [s] defaults to `dx_TE / V_inf`, where `dx_TE` is the strip-width-weighted mean trailing-edge panel length. A user `dt` that differs from the default by more than 25 % adds a note to `res.notes`.
- `res.CL`, `res.CD` and `res.CY` are in the mean wind axes. `res.Cl`, `res.Cm` and `res.Cn` are in the body axes of the mean state about the instantaneous reference point. All coefficients use the nominal `V_inf` and `rho` of `condition`.
- `store="loads"` (default) keeps the motion, control and gust histories, the six coefficients and `strip_cl`. For a lattice, set `store="strengths"` to also keep the final `gamma_bound`, `gamma_wake` and `wake_corners`.
- `initial_wake="impulsive"` (default) starts with zero wake rows at `t = 0`. Set `initial_wake="steady"` to start from the steady flow of the mean pose (with the control deflections at `t = 0`), with `N0 = ceil(L0 / dx_w)` steady initial wake rows behind the lattice (default `L0 = max(20 * c_ref, 5 * b_ref)` [m]). Use `initial_wake_length` [m] (allowed only with `initial_wake="steady"`) to set another `L0`. Moving flaps and gusts then start from the steady state, and `res.notes` and `res.trust.warnings` state the start type.
- `res.to_dict()` returns a strict JSON-compatible dictionary.

## Use the 3D panel method

Choose `solver_type="panel3d"` to include the section thickness. Set the
`shape` of each wing section, for example `"0012"` (also the default).
Keep the same motion, control angles [rad] and gust field [m/s].
Use separate control edges so that the sealed transitions do not overlap.
Use `mach=None` or zero. The march uses an inviscid pressure force and a
prescribed wake. It refuses `profile_drag=True`, `polars` and `dynamic_stall`.

The default `panel_kutta="morino"` sets the new wake strength from the
upper and lower doublets. For equal pressure at the trailing edge, set
`panel_kutta="pressure"` in `SolverSettings`. The iteration includes the
change of the doublets with time. It corrects the wake strength before
the row leaves the edge. This option applies to `time_response`,
`indicial_response`, `free_flight` and the two batch functions.

Check `trust_notes` for the maximum number of Newton iterations and the
largest absolute edge pressure jump. If the iteration fails, the march
keeps the last iterate. The note gives the number of failed samples and
the first failed sample, counted from zero. The trust score then gets
the same penalty as a steady solve that does not converge. Check the
mesh and the time step before you use the loads.
For a steady comparison in free air, use `initial_wake="steady"` and
`wake_alignment="body"`.

Use `panel_backend="gpu"` to request CUDA for the march. With
`panel_backend="auto"`, the solver follows `ventorum.gpu.set_device`.
Automatic selection uses the panel cost model or the panel count
crossover. Explicit `"numpy"` and `"numba"` select the CPU in float64.
Check `device`, `precision` and `notes` on the result. If CUDA or Warp
is unavailable, the solver records the reason for CPU fallback.
If the system and wake exceed the available device memory, automatic
selection uses the CPU and records the reason. An explicit GPU request
raises `MemoryError` in this case. Use a coarser mesh or fewer steps.

Use `ventorum.gpu.set_precision` to select the LU precision. After a manual
selection of the Tenuon GPU kernels (see [Run solves on the GPU](how_to_gpu)),
Tenuon `DenseLU` factorizes the systems of the march. In float64 it uses the
mixed-precision mode for systems of 256 rows or more: a float32 factor with
iterative refinement in float64. The note on the device of the march names
this solver and gives its largest number of refinement steps. With float32
factors, the solver corrects the solution with float64 residuals before
it computes the pressure. A residual above the tested limit reduces the
maximum trust rating. See the [CUDA panel march](../theory/ventorum_3dp.md#cuda-panel-march).
The steady reference for trim, trust and steady derivatives uses the
CPU in float64.

```python
panels = vt.SolverSettings(solver_type="panel3d", n_panels=6)
case = dict(t_end=0.04, controls={"flap": lambda t: 0.01 * math.sin(omega * t)},
            gust=vt.one_minus_cosine(0.5, 2.0), initial_wake="steady")
coarse = vt.time_response(aircraft, cond, panels, **case)
fine = vt.time_response(aircraft, cond, panels, resolution=2, **case)
```

The nominal chord count is `settings.n_chord` or 20. The solver multiplies it
by `resolution` (default 1) and rounds to the nearest integer, at least two.
The default step [s] is the strip-width-weighted mean chord [m] divided by
this count and `V_inf` [m/s]. Doubling the count halves the step. Keep
`t_end` fixed when you refine. Use callables or resample input arrays.
An explicit `dt` that breaks the tie adds a trust note. The same factor
applies to `indicial_response`, `free_flight` and both batch functions.
Pass it once for the batch. Each case has its own mesh and wake.

For a steady start, the panel solver keeps a long initial sheet. Set its
length [m] with `initial_wake_length`, then `settings.panel_wake_length`
as the fallback. The default is 50 times the largest streamwise chord.
`n_initial_wake` counts the rows at the initial sample, including the
attached row when present. A short wake and small clearance of the moving
skin above the ground give trust notes. Check both before you use a load
history. See the [panel convergence checks](../theory/ventorum_3dp.md#resolution-and-checks)
for the known error in the incidence-rate pitching moment.

`SolverSettings.panel_gust_froude_krylov` (default False) adds the
Froude-Krylov load of a uniform gust on the body to the integrated loads of
the panel march: `rho V dw/dt` [N] at the volume centroid, with its moment.
The default keeps the previous results. The term applies to uniform gusts
only; a spatially varying gust field skips the term and gives a trust note.
A gust field counts as uniform when its samples on the body agree at every
time level of the backward difference and inside every step between those
levels. When a step is longer than the time that the stream or the gust
front (whichever is faster) needs to cross the samples, the march also
evaluates the field inside the step, so a gust front that crosses the body
inside one step also skips the term. The front speed of your own gust
function is not known: there the march uses the stream speed. The
volume and centroid come from the closed mesh of the current pose (the
mean mesh when no control moves). The term depends only on the gust
acceleration, not on the body motion: the panel solve carries the relative
motion. See
[the body system and wake](../theory/ventorum_3dp.md#body-system-and-wake).

Panel `CD` is the near-field pressure drag. With `store="strengths"`, the
last valid sample gives `cp` [-], `sigma_body` [m/s], `mu_body` and
`mu_wake` [m^2/s], and `wake_corners` [m]. Wake rows start at the trailing
edge. The columns follow `strip_cl`. The two lattice circulation fields are
`None`. Panel results include `solver_type` in the JSON output.

## Gusts and horizontal wind shear

Pass a gust callable `gust(points, t) -> velocities` [m/s] (geometry axes, shape `(n, 3)`). Ventorum provides constructors in `ventorum.unsteady.gusts` (re-exported on `ventorum`):

```python
# 1-cosine vertical gust (peak 2 m/s, total length 6 m, front starts at x = 0).
gust_cos = vt.one_minus_cosine(amplitude=2.0, length=6.0, direction="vertical", x_front=0.0)
res_gust = vt.time_response(aircraft, cond, settings, n_steps=64, gust=gust_cos)

# Sharp-edged headwind gust (adds 1.5 m/s airspeed behind the front).
gust_step = vt.sharp_edged(amplitude=1.5, direction="head", x_front=0.0)

# Logarithmic atmospheric surface-layer headwind shear near flat ground (h = 0.6 m).
cond_ge = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(3.0), h=0.6)
profile = vt.logarithmic_shear(u_ref=8.0, z_ref=10.0, z0=0.05)
res_shear = vt.time_response(aircraft, cond_ge, settings, n_steps=48, gust=vt.wind_shear(profile, direction="head"))
```

- `direction` accepts `"vertical"` (`lift_direction(alpha)` in free air or `ground.normal` in ground effect; positive upward), `"head"` (along the mean free stream `d_0`; positive adds airspeed), `"side"` (towards the right wingtip), or a unit 3-vector in geometry axes.
- `wind_shear` models horizontal winds (`"head"`, `"side"`, or a unit 3-vector) whose speed depends on height above the ground (`ground.height`). In free air, height is the coordinate along `lift_direction(alpha)` from the geometry origin [m], which equals `z` only at `alpha = 0`. Use `linear_shear(u0, du_dz, z_ref=0.0)`, `logarithmic_shear(u_ref, z_ref, z0)` (Stull 1988), or any user callable `profile(height) -> speed` [m/s] with an optional `time_factor(t)`.
- You can also pass any custom callable `gust(points, t) -> velocities` directly.
- With the panel march, the Froude-Krylov term is opt-in: `panel_gust_froude_krylov=True` adds it for uniform gusts only. A spatially varying gust field (for example a convected front or a 1-cosine gust) skips the term and gives a trust note.

## Input rates, wake memory and load limits

Callable motion and control rates use one-sided differences at both ends of the run. The solver does not sample them beyond the run interval. A callable failure raises `InputError` with the input name and sample time.

The persistent wake buffers have a limit of 1 GiB per device. An excessive request raises `InputError` with `dt`, the required row count and memory. Increase `dt` or reduce the initial wake length or step count.

### Section loads

Set `profile_drag=True` in `time_response` to include profile drag. The default
is off. Each strip takes the dynamic pressure of its local speed in the steady
state at the mean pose, as the steady loads do. This is meant for small
motions near the ground. Supply a `LinearAirfoil` with a nonzero `Cd0` or a `TabulatedAirfoil`
with `Cd_data`. For example, use the wing and condition above.

```python
for section in wing.sections:
    section.airfoil = vt.LinearAirfoil(Cd0=0.008)
with_drag = vt.time_response(aircraft, cond, settings, n_steps=64, profile_drag=True)
```

The force acts along the relative wind at each strip quarter chord. It
includes the effects of translation, rotation and gusts. A table uses the
effective angle from the current strip circulation. The force can project
onto all three mean wind axes. It contributes to `strip_cl` and to the
moment about the moving reference. At prescribed motion the option leaves
the ring strengths and wake unchanged. The polar is quasi-steady. Use it
in attached flow. It has no dynamic stall or extra wall correction.

Strips without geometric camber add their polar section moment at each step. The moment uses the part of the local relative onset at the quarter chord that is in the section plane. It acts about the span axis of the strip and, with flow along the span, normal to the onset. Strips with a mean-line shape already supply the camber moment through their vortex loads. Both types of strip can have profile drag.

In free air, the harmonic pitch response with `wake_alignment="body"` is not in general the periodic limit of this march. The two solvers use different steady-wake pitch geometry. Use `wake_alignment="freestream"` when comparing pitch or plunge motions.

### Couple a polar to the wake

Pass `polars` to change the lift and the circulation shed at each step.
The lattice accepts the same section data as the
[steady coupling](../theory/viscous_alpha_correction.md). Use a
`TabulatedAirfoil`, a `LinearAirfoil`, a `PolarTable`, a section polar
source or a dict keyed by strip, surface, airfoil or `"default"`.
For example, let `polar` be a measured section table with angles in rad.

```python
from ventorum.unsteady.dynamic_stall import GomanKhrabrov

run = vt.time_response(
    aircraft, cond, settings, n_steps=64, initial_wake="steady",
    polars=polar, dynamic_stall=GomanKhrabrov(),
    motion={"pitch": lambda t: np.radians(6) * np.sin(4 * t)},
)
print(run.trust_notes)
```

Omit `dynamic_stall` for the static curve. Omit both inputs for the
original march. With `polars`, the march includes profile drag once,
even if `profile_drag` is false. Give quarter-chord moment data on all
strips and use at least two chordwise panels to match lift and moment
together. Otherwise the march matches lift and adds the available
moment correction as a couple.

The two inputs also apply to `indicial_response`, `free_flight` and
both batch calls. Set them once for the batch. Each case has its own
separation history. The panel solver refuses both inputs. The steady
base result and the indicial steady derivatives remain references
without the strip correction. The Python work estimate excludes the
strip iterations. The agent tools also budget for the strip response,
polar lookups and both Newton attempts, including line search trials.
They count each case, both indicial histories and the free-flight
coupling trials. The strip solves at time zero, for a steady starting
wake and for a possible trim probe occur before the coupling loop.
Only later steps can repeat their strip solves. With `dofs=[]`, each
later step runs once.

`GomanKhrabrov(tau1=1.04, tau2=9.0)` uses the NACA 0015 ramp constants
in units of local semichord travel time. Supply nonnegative values
from data for the section if available. Zero for both gives the static
limit. The model describes trailing-edge separation. It cannot predict
a leading-edge vortex or the associated sudden change in pitch moment.
Provide both sides of the static lift peak and cover the delayed angle
range. Check the maximum number of stalled strips, peak excess over
static section lift, table limits and convergence in `trust_notes`.
The constants have no ground correction. See the
[equations and limits](../theory/unsteady_time_domain.md#viscous-strip-coupling).

### Deep dynamic stall on the lattice

Use `ShengGalbraithCoton` to include the lift peak and nose-down moment
from a leading-edge vortex. Use a section polar that extends past stall.
For example, for a wing with a quarter-chord pivot and a mean angle
of 15 deg, set the reduced frequency to 0.1.

```python
from ventorum.unsteady.dynamic_stall import ShengGalbraithCoton

omega = 2 * cond.V_inf * 0.1 / aircraft.c_ref
run = vt.time_response(
    aircraft, cond, settings, n_steps=256, dt=2 * np.pi / (128 * omega),
    polars=polar, dynamic_stall=ShengGalbraithCoton(),
    motion={"pitch": lambda t: np.radians(10) * np.sin(omega * t)},
    initial_wake="steady",
)
print(run.trust_notes)
```

Check the last complete cycle. Refine the time step until the peak lift,
minimum pitch moment and phases change little. The trigger uses the last
accepted strip state. A steady start above stall has no new vortex.
A linear polar or a table without an interior peak on the relevant
side of zero lift cannot trigger a vortex. Supply section moment data
to include the static couple. The vortex adds its own couple in both modes.

The defaults use NACA 0012 data and empirical time and force constants. Set
`alpha_ss` and `alpha_ds0` in rad from the section zero-lift angle.
Set `r0` in rad per semichord travel time. Set `t_alpha`, `t_f`,
`t_v`, `t_vl` and `t_r` in local semichord travel times.
Before onset the separation point lags the polar value at the delayed
angle. The default `t_f=3` comes from Dyachuk and Goude (2015).
This lag can change the loads before a vortex forms. A fully attached
linear section still gives the static polar response. After onset,
`t_v` controls the loss of attachment and `t_r` controls recovery.
The separation lag uses `t_f` again when the trigger rearms.

The vortex pulse reaches its peak at `t_v`. The moment arm then stays
fixed while the pulse decays to zero over `t_vl / 2`. The numerical
defaults come from Melani et al. (2024), Table 5. In that model the
first constant controls vortex decay and the second gives the time
for the vortex to cross the chord. Use the Ventorum definitions above
when you set these parameters.

A warning tells you when `alpha_ss` is more than 1 deg above the static
lift peak of your polar. Use below Mach 0.3. When the peak local Mach
number is above 0.3, a warning tells you and the trust score gets the
compressibility penalty. Check the number of strips
with a vortex and the calibration warning. In ground effect, supply a
`PolarTable` with `h_over_c` and `Cl_circulation`. The time constants
still come from free air.

The earlier comparisons with measurements predate the change to the
separation lag before onset. The model can underestimate
the nose-down moment peak in deep stall. Reattachment on the return
stroke can occur late. The light-stall phase and reattachment are
unverified. On a finite wing the lift near a round tip can be too low. See the
{ref}`model limits <leading-edge-vortex-model>`.

### Select a stall model in an agent tool

Give one top-level `polars` object for all strips and cases. Omit
`dynamic_stall` for the static polar. Give `{}` or set `model` to
`goman_khrabrov` for Goman-Khrabrov. Only this model accepts `tau1`
and `tau2`. To include a leading-edge vortex, use this input.

```json
{
  "dynamic_stall": {
    "model": "sheng_galbraith_coton",
    "alpha_ss_deg": 14.95,
    "alpha_ds0_deg": 18.73
  }
}
```

The agent takes both angle magnitudes in deg. Set `alpha_ds0_deg` at
least as high as `alpha_ss_deg`. The other optional keys are `r0`,
`t_alpha`, `t_f`, `t_v`, `t_vl`, `t_r`, `b1` and `b2`. They use
the Python units above. The angles, rate and time constants must be
positive. The force gain `b1` [-] must be nonnegative. The moment factor
`b2` [-] is signed. A negative value gives a nose-down vortex moment
at positive incidence. Omit a key to use its Python default.

## Ground effect

Set `condition.h` [m] to run over a flat ground plane. The wing, deflected flaps and wake receive mirror images in the ground plane. A mean geometry that touches or crosses the ground raises `GroundStrikeError`, in both single and batch calls. If prescribed motion puts any wing, deflected flap or vortex ring node (the ring lattice extends aft of the trailing edge) at or below the ground, the call raises `InputError` naming the step and time.

When a gust is active in ground effect:

- Wake rows convect with only the gust component parallel to the ground so that wake nodes never cross the ground plane.
- The gust field itself is applied as given without mirror reflection. A gust with a component normal to the ground does not satisfy ground impermeability by itself.
- Both facts are recorded in `res.notes`.

## Run a batch of cases

Use `ventorum.time_response_batch` to run many time-domain cases of one aircraft in one call. Ventorum validates the shared inputs and builds the lattice once, then runs each case with the exact solver path of `ventorum.time_response` so every result equals the single call bit for bit:

```python
cases = [
    {"motion": {"pitch": lambda t: math.radians(2.0) * math.sin(omega * t)}},
    {"controls": {"flap": lambda t: math.radians(5.0) * math.sin(omega * t)}},
    {"gust": vt.one_minus_cosine(amplitude=2.0, length=6.0, direction="vertical"), "initial_wake": "steady"},
]
results = vt.time_response_batch(aircraft, cond, settings, cases=cases, n_steps=48, n_jobs="auto")
```

- Pass shared arguments once at the top level. These include `geometry`, `condition`, `settings`, `t_end` or `n_steps`, `dt` and `store`. Share `resolution` for panels or `polars` and `dynamic_stall` for the lattice.
- Each dict in `cases` accepts `motion`, `controls`, `gust`, `profile_drag`, `initial_wake` and `initial_wake_length`. An empty `cases` list raises `InputError`. An unknown key or a shared key inside a case raises `InputError` naming the case index and key.
- Results return in case order as `list[TimeResponseResult]`. If a case fails, its error is raised with `cases[i]` in the message (no partial list).
- On the CPU, cases run in parallel worker threads via the two-level parallel plan of `ventorum.utils.parallel` (`n_jobs="auto"` by default, or `1`, `2`, `-1`, `"max"`). Because workers are threads, Python callables (such as lambdas and closures) work without pickling.
- GPU cases run one after another. In automatic mode the lattice solver selects an available GPU at 256 or more bound rings. The panel solver uses the panel cost model or the panel count.

The `ventorum_time_response` and `ventorum_time_response_batch` tools report
`gust_velocity_m_s` [m/s] and `peak_local_mach_time_s` [s] for each case.
In Python, the corresponding fields are `gust_velocity` and `peak_local_mach_time`.

## Indicial response helper

`ventorum.indicial_response` returns unit-step responses per radian (or per unit `w_g / V_inf` for `"gust"`) as functions of `s = 2 V_inf t / c_ref` [-]:

```python
wagner = vt.indicial_response(aircraft, cond, settings, kind="alpha", s_end=20.0)
kussner = vt.indicial_response(aircraft, cond, settings, kind="gust", s_end=20.0)
flap_step = vt.indicial_response(aircraft, cond, settings, kind="control", control="flap", s_end=20.0)
```

For `kind="alpha"` and `kind="control"`, `res.steady` gives the derivatives
from the selected steady solver. The panel method uses pressure forces in
the fixed mean axes. It subtracts a mean march even at zero lift because
the unperturbed pressure drag can be nonzero.

The following profile drag options apply to the lattice.
Use `profile_drag=True` in `indicial_response` to include the profile force
and moment in both marches. Even at zero lift, the solver subtracts the
mean drag before it divides by the step. The steady incidence derivative
uses the same option and projects the force on the original wind axes.
The steady control derivative retains the steady solver's drag convention.

On a loaded wing the solver subtracts two histories and divides by the step
amplitude. In float32 this can amplify round-off. The result notes give the
expected error scale for the default step. Use float64 for small differences.

## Trust, notes and limits

`time_response`, `free_flight`, their batch variants and `indicial_response` report
`peak_local_mach` [-] and `peak_local_mach_time` [s]. The peak covers all stored
steps and all bound-ring control points or body panel centres. It uses the free stream plus gust
minus local surface velocity, without induced velocity, divided by the ISA
speed of sound at `condition.rho`. At or above the incompressible Mach limit,
the run gives one `RuntimeWarning` and a trust note with the peak and its time.
The history trust uses the steady compressibility penalty for that peak and
retains all other penalties. The run continues even above the steady refusal
limit. The loads and coefficients keep the incompressible equations and do
not receive a compressibility correction. For an indicial response, the peak
describes the physical step before normalisation. In free flight, the peak
excludes discarded coupling iterates and steps rejected after ground contact.

The following limits and device choices apply to the lattice.

- Use at least 8 chordwise panels (`n_chord >= 8`) for unsteady pitching-moment accuracy. Values below 8 add a warning to `res.trust.warnings` and `res.trust_notes` while preserving the steady trust score and rating of `res.base.totals.trust`.
- **Device and precision.** The time-domain solver runs on the CPU (float64) or on a CUDA GPU (`float64` or `float32`). Select the device with `ventorum.gpu.set_device("auto" | "cpu" | "gpu")` (or `VENTORUM_DEVICE`) and the GPU precision with `ventorum.gpu.set_precision("auto" | "float32" | "float64")` (or `VENTORUM_GPU_PRECISION`). With `"auto"`, small marches stay on the CPU and larger marches run on the GPU. `res.device` and `res.precision` record what ran, and `res.notes` states the device (or the fallback reason if CUDA is unavailable or runs out of memory). On the GPU, a Python `gust` callable runs on the host at every step and copies its velocities to the device, so it adds a host cost per step. Device memory is freed when the call ends.
- Wind shear is rotational flow. The potential-flow vortex-ring solver feels shear only as an onset velocity at wing and wake nodes; `res.notes` states this whenever `wind_shear` is used.
- Select `solver_type="vlm"` or `"auto"` for the lattice. The time marches refuse lifting-line and Fourier solvers.
- Incompressible flow only: mean Mach numbers above 0.3 raise `InputError`. A stated Mach number (`condition.mach`) up to 0.3 gives no compressibility correction: the march and the steady metadata solves (the base state `res.base`, the free-flight steady imbalance and the indicial steady limits) are all incompressible, also in ground effect. The trust checks use the stated Mach number.
- Prescribed wake only: wake rows convect with the local free-stream plus gust velocity without induced roll-up. No surface pressure coefficient (`Cp`) output is computed.

:::{include} ../_measured.inc
:start-after: <!-- time-response:start -->
:end-before: <!-- time-response:end -->
:::

The [time-domain theory chapter](../theory/unsteady_time_domain.md) gives the equations and verification.
