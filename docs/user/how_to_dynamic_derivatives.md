# Get unsteady dynamic derivatives

`ventorum.dynamic_derivatives` computes frequency-dependent longitudinal dynamic derivatives of a wing or aircraft in free air or in flat-ground effect. It solves small-amplitude harmonic pitch and heave oscillations about a steady mean state on a vortex-ring lattice.

## Basic usage

```python
import numpy as np
import ventorum as vt

wing = vt.LiftingSurface(
    name="wing",
    semi_span=3.0,
    sections=[
        vt.WingSection(y_frac=0.0, chord=1.0),
        vt.WingSection(y_frac=1.0, chord=1.0),
    ],
)
aircraft = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
settings = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=8)

# Free air at reduced frequencies k = 0, 0.05 and 0.2.
cond_free = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
res_free = vt.dynamic_derivatives(aircraft, cond_free, settings, k=(0.0, 0.05, 0.2))

print("k -> 0:", res_free.k0["CL_alpha"], res_free.k0["Cm_q"], res_free.k0["Cm_alpha_dot"])
print("Cm_q(k):", res_free.derivatives["Cm_q"])
print("Cm_alpha_dot(k):", res_free.derivatives["Cm_alpha_dot"])

# Ground effect at h / c_ref = 0.5.
cond_ge = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=0.5)
res_ge = vt.dynamic_derivatives(aircraft, cond_ge, settings, k=(0.0, 0.05, 0.2))

print("Ground effect k -> 0 CL_h:", res_ge.k0["CL_h"], "CL_h_dot_ground:", res_ge.k0["CL_h_dot_ground"])
```

- `k` is a sequence of non-negative reduced frequencies `k = omega c_ref / (2 V_inf)` [-]. The default is `(0.0,)` (the `k -> 0` limit only).
- `res.k0` always holds the `k -> 0` limits, even when `0.0` is not in `k`.
- `res.derivatives` maps each derivative name to a 1-D array aligned with `res.k`.
- `res.H_theta`, `res.H_z` and `res.H_pureq` hold the underlying complex frequency-domain responses per coefficient.
- `res.CL0`, `res.Cm0` and `res.mean_state` hold the steady mean-state coefficients about which the harmonic motion is linearised.
- `res.to_dict()` returns a strict JSON-compatible dictionary (complex responses are split into `"re"` and `"im"` lists).

## Derivative keys and units

For each coefficient `C` in `CL`, `CD`, `CY`, `Cl`, `Cm` and `Cn`, both `res.k0` and `res.derivatives` contain six keys:

| Key | Definition | Unit |
| --- | --- | --- |
| `<C>_alpha` | `Re H_theta(k)`, pitch incidence derivative | 1/rad |
| `<C>_q` | `Im H_pureq(k) / k`, pitch-rate derivative per unit `q c_ref / (2 V_inf)` | - |
| `<C>_alpha_dot` | `Im H_theta(k) / k - C_q(k)`, incidence-rate derivative per unit `(dalpha/dt) c_ref / (2 V_inf)` | - |
| `<C>_h` | `Re H_z(k)`, height derivative per unit `h / c_ref` (in free air zero only in the limit k -> 0; at k > 0 it holds the in-phase heave response) | - |
| `<C>_h_dot` | `Im H_z(k) / (2 k)`, heave-rate derivative per unit `(dz/dt) / V_inf` | - |
| `<C>_h_dot_ground` | `C_h_dot(k) + C_alpha(k)`, ground-effect part of the heave-rate derivative | - |

- `axes="body"` (default) returns moments in the body axes of the mean state. `axes="stability"` rotates the moments by `alpha` about the `y` axis (leaving `CL`, `CD`, `CY` and `Cm` unchanged).
- These axes stay fixed at the mean attitude during a pitch motion. At zero sideslip in free air, the same steady load model gives `Cl_alpha = dCl/dalpha + Cn_0` and `Cn_alpha = dCn/dalpha - Cl_0` [1/rad]. The derivatives on the right use axes that follow the aircraft, as in `analyze`. The extra terms rotate the mean moment.
- Pitch rotation is about `Aircraft.ref_point` (default the origin) at constant height. Set `ref_point` to the centre of gravity.
- For a symmetric configuration in symmetric flight, the lateral keys (`CY_*`, `Cl_*`, `Cn_*`) are zero.

With `wake_alignment="body"` in free air, the harmonic pitch response is not in general the periodic limit of `time_response`. The harmonic pitch geometry keeps the steady wake aligned with the body. The time march convects shed rows in a direction fixed in space. Results carry a note about this limit. Use `wake_alignment="freestream"` when comparing pitch or plunge motions in the two solvers.

At `k = 0`, `H_pureq` contains its finite real limit. When pitch and heave are combined, this is `C_alpha(0) + s C_h_dot(0)`, with the heave scale `s` from the theory page. It uses the existing small-frequency probe for `C_h_dot(0)`. The direct pitch-rate solve has zero response at zero frequency.

## Control-surface modes and control-rate derivatives

Pass `controls=("flap", ...)` to solve small-amplitude harmonic deflections of named chordwise control surfaces (`n_chord >= 2`) about the built lattice deflection.

```python
import numpy as np
import ventorum as vt

flap = vt.ControlSurface(
    name="flap",
    eta_start=0.0,
    eta_end=1.0,
    hinge_x_c=0.75,
    deflection=0.0,
)
wing = vt.LiftingSurface(
    name="wing",
    semi_span=3.0,
    controls=[flap],
    sections=[
        vt.WingSection(y_frac=0.0, chord=1.0),
        vt.WingSection(y_frac=1.0, chord=1.0),
    ],
)
aircraft = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
settings = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=8)
cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))

res = vt.dynamic_derivatives(aircraft, cond, settings, k=(0.0, 0.05, 0.2), controls=("flap",))

print("k -> 0 CL_delta_flap:", res.k0["CL_delta_flap"])          # 2.505200 1/rad
print("k -> 0 CL_delta_dot_flap:", res.k0["CL_delta_dot_flap"])  # -2.026268 1/rad
print("k = 0.2 CL_delta_flap:", res.derivatives["CL_delta_flap"][2])          # 2.248831 1/rad
print("k = 0.2 Cm_delta_dot_flap:", res.derivatives["Cm_delta_dot_flap"][2])  # -0.464913 1/rad
```

For each requested control name `<name>` and each coefficient `C` in `CL`, `CD`, `CY`, `Cl`, `Cm` and `Cn`, the result adds:

| Key / Field | Definition | Unit |
| --- | --- | --- |
| `<C>_delta_<name>` | `Re H_delta[name][C](k)`, control effectiveness derivative (exact steady limit at `k = 0`) | 1/rad |
| `<C>_delta_dot_<name>` | `Im H_delta[name][C](k) / k`, control-rate derivative per unit `delta_dot c_ref / (2 V_inf)` | 1/rad |
| `res.H_delta[name][C]` | Complex response per unit control deflection, shape `(n_k,)` | 1/rad |

- `res.k0` holds `<C>_delta_<name>` from the exact steady ring solve and `<C>_delta_dot_<name>` from the small-frequency probe `k = 1e-3`.
- `res.to_dict()` includes the new keys in `"k0"`, `"derivatives"` and `"responses"["H_delta"]`.
- When `controls=()` (the default), no control keys are added and all longitudinal results stay unchanged.
- Unknown control names or section-mode controls (`n_chord = 1`) raise `InputError`.

## Mesh, wake and trust notes

- Use at least 8 chordwise panels (`n_chord >= 8`) for unsteady pitching-moment derivatives (`Cm_q`, `Cm_alpha_dot`). A chordwise count below 8 adds a warning to `res.trust.warnings` and `res.trust_notes`, while keeping the steady trust score and rating of the mean state (`res.base.totals.trust`).
- The default discrete wake length is `wake_chords=5.0` reference chords, closed to infinity by the exact 3D harmonic far-wake tail. Values below 5 chords add a note to `res.trust_notes`.
- All strips share one wake time step `dt = dx_w / V_inf`. When a strongly tapered wing gives a trailing-edge panel length ratio `dx_TE,s / dx_w` outside `[0.8, 1.25]`, a warning in `res.trust.warnings` and `res.trust_notes` gives the span of the ratio. The steady trust score and rating do not change.
- Reduced frequencies above `k = 1.0` add a note that the frequency is outside the verified test range.

## Device and GPU execution

`dynamic_derivatives` follows the device and precision settings of `ventorum.gpu` (`gpu.set_device`, `gpu.set_precision`, `VENTORUM_DEVICE`, `VENTORUM_GPU_PRECISION`). When the GPU is selected, the solver assembles the bound, wake and tail influence matrices with the ring kernels of the selected GPU kernel backend (NVIDIA Warp or PyTorch) and solves the reduced frequencies in batches with PyTorch on the GPU. `res.device` and `res.precision` (and `res.to_dict()`) record the device and precision used. Call `ventorum.gpu.release()` to free registered ring device arrays. When no GPU is available or the GPU runs out of memory twice, the solver falls back to the CPU and records a fallback note in `res.notes` and `res.trust.warnings`.

## Limits

- Only the vortex-lattice solver (`solver_type="vlm"` or `"auto"`) is supported. Lifting-line and Fourier solvers are refused with `InputError`.
- Incompressible flow only: Mach numbers above 0.3 (either stated in `condition.mach` or from `V_inf / a`) are refused with `InputError`. A stated Mach number up to 0.3 gives no compressibility correction: the harmonic loads and the steady base state `res.base` are both incompressible, also in ground effect. The trust checks use the stated Mach number.
- Cambered mean-line leg chains, deflected chordwise flaps and joined surfaces (such as winglets) are supported via bent ring side polylines. Harmonic control-surface modes require a chordwise lattice (`n_chord >= 2`); section-mode controls (`n_chord = 1`) raise `InputError`.
- Longitudinal rigid-body motions (pitch and heave) plus named chordwise control deflections only. Lateral rigid-body dynamic rates (`p`, `r`, `beta_dot`) are not yet included.
- At a loaded mean state (mean lift not zero) in free air, also in sideslip, the pure pitch-rate response that gives `C_q(k)` and `C_alpha_dot(k)` includes the movement of the wing relative to the steady wake, as the pitch and heave responses do. The straight-wake `C_q` of `rate_derivatives` leaves this term out, so at a loaded free-air state the two differ, also as `k -> 0`; the difference grows with the mean lift.
- At a loaded mean state in ground effect, the pure pitch-rate response keeps a straight wake: it does not include the movement of the wing relative to the steady wake. This is the model of `rate_derivatives`, so the `k -> 0` limits agree. The size of this model limit in ground effect is not measured.

See `examples/13_dynamic_derivatives.py` for a runnable script and the [theory chapter](../theory/unsteady_vortex_rings.md) for the equations, definitions and verification.
