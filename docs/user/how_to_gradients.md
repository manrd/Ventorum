# How to compute adjoint gradients

`ventorum.gradients` gives exact gradients of the solver outputs with respect to the
lattice nodes, the flow variables, the section properties, the reference values, the
control deflections and the body rates, for the vortex lattice and the linear and
nonlinear lifting lines, with linear or tabulated airfoils. The 3D panel solver gives
the gradients with respect to the flight-condition inputs (see below). One production
solve and one adjoint computation give all gradients, without finite differences.

A plain `import ventorum as vt` leaves PyTorch unloaded. Access to
`vt.gradients`, `vt.gradient_vjp`, `vt.check_gradients` or `vt.GradientResult`
loads the gradient code. A star import also loads it.

```python
import numpy as np
import ventorum as vt

wing = vt.LiftingSurface(
    name="Wing",
    semi_span=5.0,
    sections=[
        vt.WingSection(y_frac=0.0, chord=2.0),
        vt.WingSection(y_frac=1.0, chord=1.0),
    ],
)
aircraft = vt.Aircraft(surfaces=[wing])
condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
settings = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=2)

result = vt.gradients(
    aircraft, condition, settings,
    outputs=("CL", "CD", "Cm"),
    wrt=("alpha", "nodes"),
    axes="body",
)
print(f"CL = {result.values['CL']:.4f}, dCL/dalpha = {result.jacobian['CL']['alpha']:.4f} per rad")
```

The call runs a base production solve and then one adjoint system per output
(`n_adjoint`; the 3D panel path solves all outputs of a parity in one transposed
solve). Neutral-control joins can need more production solves.
`n_solves` counts these production solves; it does not count reference-system solves.
Surface names must be unique because the input and result dictionaries use them as keys.
The mesh topology is fixed: spanwise stations, chordwise count and
fractions do not change. Angles use rad, lengths use m.

## Inputs and outputs

Inputs (`wrt`): `"nodes"` (per surface the leading- and trailing-edge nodes of the
defining half), `"alpha"`, `"beta"`, `"V_inf"`, `"rho"`, `"h"`, `"phi"`, `"sections"`
(per strip `a0`, `alpha_L0`, `Cd0`, `Cm0` of the lattice), `"reference"`
(`S_ref`, `b_ref`, `c_ref`, `ref_point`), `"planform"` (per surface and
per section, see below; it cannot be combined with `"nodes"`), `"controls"` (per
control name, per unit deflection [1/rad]), `"mach"` (per unit Mach number,
see below) and `"p"`, `"q"`, `"r"` (body rates
[rad/s]; see below).

The input `"sections"` needs linear airfoils. When a surface has a tabulated airfoil,
the functions raise `GradientScopeError` and name the surface. On a tabulated strip
some of the four values do not enter the result: the linear solvers take the profile
drag and the section moment from the table (`Cd0` and `Cm0` are not used), and their
`a0` and `alpha_L0` are a fit of the table, not inputs of the airfoil; the nonlinear
lifting line takes the lift, the drag and the moment from the table (none of the four
values is used). The input names the four values of every surface, so one tabulated
surface refuses it also on an aircraft with other, linear surfaces. The other inputs
stay available.

Outputs: `"CL"`, `"CY"`, `"CDi"`, `"CDp"`, `"CD"`, `"Cl"`, `"Cm"`, `"Cn"` in the axes
`axes` (`"body"`, `"stability"`, `"wind"`). The vector outputs `"strip_force"` and
`"section_cl"` go through `gradient_vjp` with a seed per output:

Use the strips of the solved lattice for the seed shape. A seed must have the shape of
its output: (n_strips, 3) for `"strip_force"`, (n_strips,) for `"section_cl"` and a
float for a scalar output. Another shape (for example (n_strips, 1)) raises
`ValueError`:

```python
loads = vt.analyze(aircraft, condition, settings).details["loads"]
seed = np.ones_like(loads.strip_force)
direction = vt.gradient_vjp(
    aircraft, condition, settings,
    seeds={"strip_force": seed},
    wrt=("alpha",),
)
print(f"d(sum of strip forces)/dalpha = {direction['alpha']}")
```

With a lifting line in ground effect, the derivative of `"Cm"` with respect to `"h"`
has the rating UNRELIABLE, because the solver does not model the shift of the lift
with the height. `gradients` states the rating in `notes`, and `gradient_vjp` gives a
`RuntimeWarning`. Use the vortex lattice for this derivative.

## Planform parameters

`wrt="planform"` gives gradients with respect to the planform parameters of
each surface: semi-span [m], sweep of the leading edge [rad], dihedral [rad],
incidence [rad] and position [m], and per section chord [m], twist [rad],
leading-edge offsets `x_le` and `z_le` [m], span fraction `y_frac`
(dimensionless) and airfoil incidence `alpha_L0` [rad]. The jacobian maps each
surface name to these values, with the sections as a list in order. A section
that does not set `x_le` or `z_le` gives None there (it has no such
parameter). The root and tip span fractions are pinned (0 and 1) and give
0.0.

```python
import numpy as np
import ventorum as vt

pwing = vt.LiftingSurface(
    name="Wing",
    semi_span=5.0,
    sections=[
        vt.WingSection(y_frac=0.0, chord=2.0),
        vt.WingSection(y_frac=1.0, chord=1.0),
    ],
)
paircraft = vt.Aircraft(surfaces=[pwing])
pcondition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
psettings = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=2)

presult = vt.gradients(
    paircraft, pcondition, psettings,
    outputs=("CL", "CD", "Cm"),
    wrt=("planform",),
    axes="body",
)
print(f"dCL/dsemi_span = {presult.jacobian['CL']['planform']['Wing']['semi_span']:.4f} per m")
```

The chain rule runs through a differentiable port of the geometry builder,
not through finite differences. The mesh topology stays fixed: the panel
count, the spacing choice and the snap assignment of each spanwise station do
not change, but the stations move with the parameters (a station snapped to a
section tracks its span fraction). The automatic reference values follow the
planform. Planform inputs use the full system, also for symmetric cases. The
translation identity holds per surface: the position gradient equals the
summed node gradients of that surface.

Read the result notes. Two cases make the production output jump, and a note
tells you:

* A section break that lies exactly on a mesh edge. Any change of the span
  fraction of that section moves the edge, so the output jumps at the base
  point. The span-fraction gradient of that section is the derivative for any
  nonzero change (central differences agree with it).
* A mirror pair (a surface and its `mirrored()` copy) that gives the automatic
  reference values. The gradient is per copy; a change of both copies together
  is the sum of the two gradients. A change of one copy alone breaks the pair,
  so the automatic reference values change. `check_gradients` skips these
  components. Set `S_ref`, `b_ref` and `c_ref` explicitly to remove the jump.

## Control deflections and body rates

`wrt=("controls",)` gives, per control name, the derivative per unit change of the
`deflection` field [1/rad]. All controls with one name move together, and the left
half of an antisymmetric control (an aileron) moves the opposite way, as in
`vt.control_derivatives`. The derivative at zero deflection is included. The vortex
lattice with two or more chordwise panels turns the normals of the panels aft of the
hinge (chordwise mode); the lifting lines and the vortex lattice with one chordwise
panel use the thin-airfoil deflected section (section mode).

`wrt=("p", "q", "r")` gives the derivatives with respect to the body rates [rad/s]
(flight-dynamics body axes: `p > 0` right wing down, `q > 0` nose up, `r > 0` nose
right), also at zero rates. The rotation is quasi-steady about the moment reference
point, as in the production solve. A note gives the nondimensional derivatives per unit
`p b/(2V)`, `q c/(2V)` and `r b/(2V)`, the values of `vt.rate_derivatives` in body axes.

```python
import numpy as np
import ventorum as vt

cwing = vt.LiftingSurface(
    name="Wing",
    semi_span=5.0,
    sections=[
        vt.WingSection(y_frac=0.0, chord=2.0),
        vt.WingSection(y_frac=1.0, chord=1.0),
    ],
)
cwing.controls = [
    vt.ControlSurface(name="flap", eta_start=0.2, eta_end=0.55, hinge_x_c=0.75,
                      deflection=np.radians(5.0)),
    vt.ControlSurface(name="aileron", eta_start=0.6, eta_end=0.95, hinge_x_c=0.7,
                      deflection=0.0, symmetric=False),
]
caircraft = vt.Aircraft(surfaces=[cwing])
ccondition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), q=0.1)
csettings = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=4)

cresult = vt.gradients(
    caircraft, ccondition, csettings,
    outputs=("CL", "Cl", "Cm"),
    wrt=("controls", "p", "q", "r"),
)
print(f"dCL/dflap = {cresult.jacobian['CL']['controls']['flap']:.4f} per rad")
print(f"dCl/daileron = {cresult.jacobian['Cl']['controls']['aileron']:.4f} per rad")
print(f"dCm/dq = {cresult.jacobian['Cm']['q']:.4f} per rad/s")
```

The inputs p and r, and an antisymmetric control, break the symmetry about y = 0:
these gradients use the full system. The pitch rate q and symmetric controls keep the
fold when the rest of the case allows it.

## Nonlinear lifting line and tabulated airfoils

The nonlinear lifting line solves a residual that is nonlinear in the circulation. The
adjoint uses the Newton Jacobian of this residual at the converged state (see
[Section relation](../theory/numerical_lifting_line.md#section-relation)),
so one adjoint solve per output gives the gradients, as for the linear solvers. For a manual comparison with finite differences, use a tight
Newton `tolerance`. A loose tolerance can let Newton stop at the linear
start. For the nonlinear lifting line, `check_gradients` limits this
tolerance to 1e-12 for both the adjoint state and the finite differences.
It keeps a tighter user value and leaves the caller's settings unchanged.
The gradient comparison still uses the usual `rtol`.

* A solve that did not converge raises `GradientScopeError`: the gradient of a state
  that does not solve the equations is not defined.
* Past the maximum lift (a section lift slope that is zero or negative on a strip, at a
  section angle inside the table) the call warns, and a note says that the gradient is
  local and that the solution may not be unique. A section angle outside the table gets
  the note on angles outside the table instead. The notes name the strips of both halves
  of a symmetric surface.
* The derivatives of a tabulated polar are the derivatives of the interpolation of the
  production code (a shape-preserving cubic with a continuous first derivative). At a
  table point the derivative of the interval to the right is used, and a note names the
  strips. Outside the table the polar keeps its end value, so its derivative is zero; a
  note names those strips too.
* The planform input needs linear airfoils (`GradientScopeError` otherwise).

For lifting-line node and planform gradients, keep the
[receiver rule](../theory/numerical_lifting_line.md) fixed on each surface.
The derivative includes the motion of the receiver and the change of the
section velocity correction. It does not cover a switch between the
quarter chord and the three-quarter chord. If a step could cross the
1 deg limit, set [`LLTSettings.section_point`](solvers.md#choose-the-section-point)
to `"weissinger"` or `"quarter_chord"` for the whole comparison.

The vortex core acts on the distance from a point to the finite filament
(see [Vortex filaments](../theory/vortex_kernels.md)). Quarter-chord points
can lie on the extended lines of other bound segments. A core based on
the distance to the extended line changed the velocity at these points
and gave node gradients with errors of order one. With the present core
the node gradients agree with an exact-law reference within 2 %, and finite differences
do not depend on the step from 1e-8 m to 1e-3 m (`tests/test_core_node_gradients.py`).
A result note states the remaining limits of the lifting-line model when the lifting
line returns node or planform gradients.

## 3D panel solver

With `solver_type="panel3d"` (or `"3dp"`), `vt.gradients` gives the gradients of the
panel outputs with respect to the flight-condition inputs `"alpha"`, `"beta"`,
`"V_inf"`, `"rho"`, `"h"` (ground effect), `"p"`, `"q"` and `"r"`. The outputs are
`"CL"`, `"CY"`, `"CDi"`, `"CD"`, `"Cl"`, `"Cm"` and `"Cn"`; `"CD"` is the Trefftz
induced drag (the panel result has no profile drag), and the moments are in body axes
only.

```python
import numpy as np
import ventorum as vt

p3wing = vt.LiftingSurface(
    name="Wing",
    semi_span=3.0,
    sections=[
        vt.WingSection(y_frac=0.0, chord=1.0),
        vt.WingSection(y_frac=1.0, chord=1.0),
    ],
)
p3aircraft = vt.Aircraft(surfaces=[p3wing])
p3condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
p3settings = vt.SolverSettings(solver_type="panel3d", n_panels=8, n_chord=8)

p3result = vt.gradients(
    p3aircraft, p3condition, p3settings,
    outputs=("CL", "CDi", "Cm"),
    wrt=("alpha", "q"),
)
print(f"dCL/dalpha = {p3result.jacobian['CL']['alpha']:.4f} per rad")
print(f"dCm/dq = {p3result.jacobian['Cm']['q']:.4f} per rad/s")
```

The adjoint reuses the LU factors of the production solve: one transposed solve per
parity, with all requested outputs as its columns. Read the notes of the result:

* The near/far choice of the far-field switch is frozen at the base geometry in the
  assembly differences; a note gives the smallest relative distance of a pair from its
  switch. In ground effect the note also warns when this distance is below ten assembly
  steps (0.0001): central differences of the production solve can then cross the switch
  and disagree with the gradient. In free air the system matrix does not depend on the
  condition, so no pair can cross the switch; the note gives the margin only and adds no
  warning.
* In ground effect the gradient call uses the direct LU (not Krylov), and the
  derivatives of the system with respect to `alpha`, `beta` and `h` are central
  differences of the float64 assembly, because the ground plane turns with the attitude.
* A half mesh solves the symmetric and, when needed, the antisymmetric system; a
  lateral input or output needs the antisymmetric system also at a symmetric condition.
* On the GPU in float32, the gradient gate is 1e-3 relative (as `check_gradients` uses).
* The panel coefficients do not depend on `rho`: every `d/drho` is zero to round-off,
  and the note says so.

The later stages (geometry inputs, the pressure Kutta condition, the viscous
couplings, vector outputs, a `method` other than `"auto"`) raise `GradientScopeError`
with a clear message.

## Viscous coupling gradients

`coupling="v1"` extends the gradients to the V1 viscous coupling
([Viscous alpha correction](../theory/viscous_alpha_correction.md)): pass the section
polars with `polars`. A value of `polars`, or a value other than the default of
`decambering`, `max_iter`, `tol` or `relaxation`, without `coupling="v1"` raises
`ValueError`: the inviscid path would ignore it. The coupling solve is the implicit function; its
small dense Jacobian and the existing lattice adjoint give the gradient, without
finite differences of the coupling.

```python
import numpy as np
import ventorum as vt

vwing = vt.LiftingSurface(
    name="Wing",
    semi_span=4.0,
    sections=[
        vt.WingSection(y_frac=0.0, chord=1.0),
        vt.WingSection(y_frac=1.0, chord=1.0),
    ],
)
alpha = np.radians(np.linspace(-10.0, 25.0, 141))
stall = np.radians(10.0)
cl = np.where(alpha <= stall, 2 * np.pi * alpha, 2 * np.pi * stall - 1.5 * (alpha - stall))
cd = np.where(alpha <= stall, 0.01 + 0.005 * alpha**2,
              0.01 + 0.005 * stall**2 + 0.4 * (alpha - stall))
polar = vt.TabulatedAirfoil(name="StallingPolar", alpha=alpha, Cl_data=cl, Cd_data=cd, Re=1e6)
vcondition = vt.FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
vsettings = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=2)

vresult = vt.gradients(
    vwing, vcondition, vsettings,
    outputs=("CL", "CD", "Cm"),
    wrt=("alpha",),
    coupling="v1",
    polars=polar,
)
print(f"dCL/dalpha = {vresult.jacobian['CL']['alpha']:.4f} per rad")
```

The supported inputs are `"alpha"`, `"beta"`, `"V_inf"`, `"rho"`, `"h"` and
`"reference"`, for the vortex lattice and the lifting line, with one-variable
decambering. With body rates the correction column uses the local strip onset,
so the `"reference"` gradient includes the rotation centre (the moment
reference point). The solver types map as in `solve_viscous`: `"vlm"` uses the vortex
lattice; `"linear"`, `"nonlinear"` and `"fourier"` use the linear lifting line (the
coupling does not use the nonlinear section law). The 3D panel solver
(`"panel3d"`) raises `GradientScopeError`: its coupling has no adjoint in this
stage. A vortex lattice with `fixed_control_points=True` gives the gradient for
every section lift slope: the coupling keeps the control points at three
quarters of each panel without the section slope rows of the inviscid solve
(the modified alpha method: the section polar supplies the lift law, see
[Viscous alpha correction](../theory/viscous_alpha_correction.md)), and the
gradient differentiates the same matrix. So the section lift slope of the wing
airfoils does not enter the coupling or its gradient. The inputs `"nodes"`, `"planform"`, `"sections"`, `"controls"`, `"mach"`,
`"phi"` and the body rates raise `GradientScopeError` with the reason in this
stage.
`decambering="two_variable"`, `"moment_only"` and `"fixed_lift"` are refused too.
Vector outputs (`gradient_vjp`) are not available for the coupling in this stage.
The OpenMDAO components of `ventorum.mdo` do not expose the coupling: call
`ventorum.gradients` directly for the V1 gradients.

A polar table that varies with a requested input is refused with
`GradientScopeError`: a table with more than one Reynolds number refuses
`"V_inf"` and `"rho"` (without body rates the strip Reynolds number is `rho V c / mu`), and a table
with a height axis of more than one entry refuses `"h"`. A live polar source (a
`SectionPolarSource` with a callable `polar`) runs at the strip Reynolds number,
and at the strip height when it supports ground effect, so live polar sources
are refused for `"V_inf"` and `"rho"`, and for `"h"` when the source supports
ground effect. With body rates (`p`, `q` or `r` not zero) the strip Reynolds
number uses the local onset speed `|V_inf d(alpha, beta) - Omega x (x_qc - x_ref)|`
at the quarter-chord point `x_qc` of the strip, with the free-stream direction
`d`, the angular velocity `Omega = (-p, q, -r)` in the geometry axes and the
moment reference point `x_ref`. This speed depends on `alpha`, `beta` and `x_ref`. A polar table
or live polar source that varies with the Reynolds number therefore also refuses
`"alpha"`, `"beta"` and `"reference"` with `GradientScopeError` in that case.
The read along those axes is not in the differentiated chain in this stage, so
the gradient would miss it. Without body rates the other inputs stay available
in free air with such a table or source. In ground effect a height-reading polar
(a polar table with a height axis, or a ground-capable live polar source) also
refuses `"alpha"` and `"reference"` with `GradientScopeError`: the ground-plane
normal rotates with `alpha` and its offset moves with the reference point, so
the strip section images and the polar read height of the vortex lattice
and the lifting line change with those inputs, and that dependence is frozen in
this stage. `"beta"` stays available at zero bank only: with a nonzero bank the
ground normal rotates with `beta` and `"beta"` is refused too. One polar of a
ground height (a `TabulatedAirfoil` with `h_over_c`, or a table with one height
entry) does not read the height of the strip, so all these inputs stay available
with it. The derivative with respect to `"h"` then comes from the ground images of
the wing. The effects of the thickness and of the viscosity do not change with the
height.

The gradient functions differentiate the unseeded converged state: a nonzero
`SolverSettings.asymmetric_seed` raises `GradientScopeError` (also for the inviscid
gradients). A seeded solve selects a start state and can converge to another
solution branch, so its derivative is not defined by the unseeded adjoint. Set
`asymmetric_seed` to 0. The hysteresis option is not a keyword of `gradients`,
`gradient_vjp` or `check_gradients`; the private state hook of `solve_viscous`
refuses hysteresis and a nonzero seed with `ValueError`.

The call refuses a coupling that did not converge (also a state that the coupling
refuses for a correction of 90 deg or more on a strip), a converged state at a fold of
the decambering loop (a singular Jacobian), and a strip that reads a polar interval
with an UNRELIABLE two-solution flag (the derivative is not defined there).

An attached wing with a polar table that is too short keeps its result with the
rating UNRELIABLE (see the [limit of the
correction](../theory/viscous_alpha_correction.md#limit-of-the-correction)), and the
call returns its gradients. They are the derivatives of that result, not of the wing
with a complete table. The lift of a strip at the table end does not change with its
angle, so the lift slope of the wing is too small. Do not use the derivatives of the
induced drag and of the total drag. Give a polar table that contains the angles of all
strips.

Read the notes: they record the post-stall strips (the branch may not be unique), the
strips at a table end (one-sided gradient), bridged polar gaps, extended live polars,
more than one converged branch, two-solution flagged intervals of a lower level, an
ill-conditioned Jacobian and the frozen polar selection. `check_gradients` takes the
same keywords; use a tight coupling `tol` (for example 1e-12) so that the finite
differences are not noisy.

The production coupling solve can run in float32 on the GPU (`ventorum.gpu`
device and precision settings). The V1 adjoint runs in float64 on the device of
the production solve. The forward-match limit is 1e-8 when the production solve is
float64 and 1e-4 when it is float32; the result note names the precision and the
device of the production solve. A float32 GPU gradient agrees with the CPU float64
gradient at the float32 level.

The production coupling solve keeps its precision, and the V1 gradient step runs in
float64 for two reasons. An optimizer needs derivatives that agree with the function
that it computes. A float32 step would add the float32 round-off of its solves,
amplified by the condition of the lattice and coupling matrices. In float64 a check
against central differences of the coupling solve reaches 1e-8 relative, so it finds
small defects of the adjoint. The central differences of the section relation and of
the correction column always run in NumPy float64 on the host, also when the
production solve runs in float32 on the GPU. The script
`validation/v1_gradient_cost.py` in the source repository measures the time of the
float64 gradient step against the time of the production solve.

`check_gradients` with `coupling="v1"` solves its finite differences in the
production precision, so its default tolerance follows the production solve:
`rtol=1e-6` for a float64 production solve and `rtol=1e-2` (`RTOL_V1_FLOAT32`) for
a float32 production solve. The finite differences of a float32 coupling solve have
a reference error bound of up to about 5e-4 relative to the output, above the
0.1 * rtol = 1e-4 relative comparison threshold of the 1e-3 float32 gradient
tolerance, so 1e-3 would skip every component. The result gives the tolerance
in use in `check["rtol"]`.

## Trust

This section describes the inviscid gradients. The V1 viscous coupling
gradients use their own checks: the V1 path checks the forward output
difference (limit 1e-8 in float64 and 1e-4 in float32), the conditioning of
the coupling Jacobian (a singular Jacobian is refused and an ill-conditioned
one gives a note) and the backward error of its production state in the
lattice system of the reference copy. The check also uses the response of the
production solve to one equal correction of all strips. So it also shows a wrong
matrix where the circulation is zero (a wing at zero lift, or a fin at zero
sideslip). Above 1e-9 (float64 production solve)
or 1e-5 (float32 GPU production solve) that backward error raises
`GradientScopeError`, and the notes give its value. The check tests the lattice
system only: it does not show a wrong polar slope or another error in the
section part of the adjoint, because each correction gives a solution of the
lattice system. It also does not show a coupling with a large tolerance `tol`.
`check_gradients` tests the whole gradient. A float32 state above the
float32 round-off floor (1.9e-6) gets a note: repeat in float64
(`ventorum.gpu.set_precision("float64")` or the CPU), where the production state
has no float32 round-off.
The V1 path does not run the circulation checks below.

The reference copy also gives the output values. `forward_mismatch` reports the largest
relative difference to the production result. Above 1e-10 (when the gradients and the
production solve are both float64; else above 1e-4) the call raises `RuntimeError`: the gradient would not be the gradient of the reported
result. The call also checks that the production circulation solves the equations of
the reference copy (the componentwise backward error, limit 1e-9 in float64 and 3e-2 in
float32; see the theory manual). In float32 this check is coarse, so the call also
checks the production circulation against a float64 assembly of the same system (only
for the check; limit 1e-5 for a float32 production solve, 1e-9 for a float64 one). For
the nonlinear lifting line the limits are at least 100 times the solver tolerance. The notes of the result give both backward errors. A float32 state above the
round-off floor (1.9e-6) gets a note, as for the V1 gradients. A wrong term of a boundary
condition then raises `RuntimeError` also when the outputs do not show it. This check does
not show an error in the influence of a surface without load (a wing at zero lift). Very
near the ground, a float32 gradient of the drag is less accurate than the other gradients:
use float64 there. `check_gradients` checks the gradients against Richardson-extrapolated central
differences of the production solve. The default tolerance follows the precision of the
gradients: `rtol=1e-3` for float32 gradients (float32 is the default precision; 1e-3 is the
float32 floor) and `rtol=1e-6` for float64 gradients. The result gives the tolerance in
use in `check["rtol"]`:

```python
check = vt.check_gradients(
    aircraft, condition, settings,
    outputs=("CL", "CD", "Cm"),
    wrt=("alpha", "nodes"),
    n_directions=3,
)
print(f"gradients pass: {check['pass']} ({check['compared']} compared, {check['skipped']} skipped)")
print(check["reasons"])
```

The check fails when a component is outside the tolerance, and also when an input group
has no compared component; `reasons` says why.

Gradients run on the device of the production solve (the device setting of
`ventorum.gpu`). They run in float32 by default (the GPU precision setting, or the precision of the
machine profile, selects it)
and in float64 when that setting selects float64. `precision_primal` gives the precision
of the production solve. The symmetric system is folded only when the case is
symmetric and every requested input and output is symmetric (node inputs count as
symmetric when every surface is symmetric); else the full system is used.

## Speed: the path of the partial derivatives

The keyword `method` selects how the partial derivatives of the O(n^2) parts (system
rows, load points, Trefftz points) are made:

* `"auto"` (the default): the backend that `set_vjp_backend` forces, else the choice of
  the machine profile (`ventorum-tune` measures it per case size and device), else the
  default backend: Numba (then Cython, then numpy) on the CPU; on the GPU the kernels of
  the selected GPU kernel backend (`"warp"`, NVIDIA Warp, `"torch_kernels"`, PyTorch,
  any GPU of PyTorch, or `"tenuon"`, the optional Tenuon GPU kernels; see
  [Run solves on the GPU](how_to_gpu)).
  `set_vjp_backend("tenuon")` selects the optional Tenuon kernels of the device; Tenuon is
  never a default, and a tuned or manual Tenuon choice needs a valid parity record on the
  machine. The CPU and GPU Tenuon backends have separate parity records (see
  [Force a kernel backend](how_to_backends)). If the forced `"tenuon"` backend cannot run on
  the GPU (no valid GPU parity record), a GPU gradient call falls back to the GPU default
  (`"warp"` or `"torch_kernels"`) and gives a `RuntimeWarning` with the reason.
  The Tenuon VJP kernels of the GPU run in float64 only. With the float32 setting (the
  default), a gradient with a Tenuon choice runs the Warp or PyTorch kernels:
  `result.partials` names them, and a note in `result.notes` gives the reason
  (`gradient_vjp` returns no notes, so it gives a `RuntimeWarning` when you forced Tenuon).
  Select float64 with `ventorum.gpu.set_precision("float64")` to use Tenuon. On a lattice
  with nodes on its chordwise legs (a hinge line or a cambered section), Tenuon computes
  the Trefftz-plane wash only, and a note names the kernels of the other products.
* `"kernels"`: the compiled vector-Jacobian-product kernels of the device (a
  `ValueError` when the device has none).
* `"reference"`: the PyTorch reference copy (slower; the correctness reference).

All paths give the same gradients to round-off. `result.partials` names the path and
the backend, for example `"kernels:numba"`:

```python
fast = vt.gradients(aircraft, condition, settings, outputs=("CL",), wrt=("alpha",), method="kernels")
print(fast.partials)
```

## Compressibility correction

With `mach > 0` the vortex lattice in free air supports all free-air inputs
plus `"mach"` (per unit Mach number):

```python
mcond = vt.FlightCondition(V_inf=102.0, alpha=np.radians(4.0), mach=0.3)  # V_inf = 0.3 a at the ISA sea-level density
mres = vt.gradients(
    aircraft, mcond, settings,
    outputs=("CL", "CD", "Cm"),
    wrt=("alpha", "beta", "mach"),
)
print(f"dCL/dM = {mres.jacobian['CL']['mach']:.4f} per unit Mach")
```

At `mach = 0` the `"mach"` derivative is 0; at `mach = None` it is refused.
A Mach number of 0.7 or more is refused with `ValidityError`. A Mach number that does not
agree with `V_inf` (ISA speed of sound at the density) gives a warning.
Ground effect and the lifting lines refuse `mach > 0`. The gradients with
`mach > 0` run on the selected device (CPU or GPU).

## Limits

The Fourier solver is refused with `GradientScopeError` (a `ValueError`): it is a
closed form, and central differences of the production solve are the method there.
The 3D panel solver is refused with `GradientScopeError` before its solve for the
inputs and outputs of the later stages: geometry inputs, reference values, `"phi"`,
`"mach"`, the profile drag `"CDp"` and the vector outputs. `gradient_vjp` is refused for
the 3D panel solver. The input `"h"` needs a height in the condition (ground effect);
in free air it is refused with `GradientScopeError`.
Ground effect is supported: `h` is the height of the moment reference point, and the
ground plane and its images follow the inputs. With body rates the ground images stay
mirror images of the vortices, as in the production solve.
