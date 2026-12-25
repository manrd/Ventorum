# Run the 3D panel method

Ventorum-3DP solves steady, incompressible, inviscid potential flow around three-dimensional lifting configurations and non-lifting bodies. It uses a low-order boundary element formulation with flat quadrilateral and triangular panels (Morino and Kuo, 1974; Katz and Plotkin, 2001). The formulation enforces an internal Dirichlet boundary condition of zero perturbation potential inside the closed body.

The linear aerodynamic influence matrix is factorized once per configuration by LU decomposition. It solves for six fundamental unit onset flow states (three translation velocities and three angular rotation rates). Arbitrary angles of attack, sideslip, and rotation rates in free air follow by linear superposition.

## When to use the vortex lattice instead

The vortex-lattice method (VLM) models thin lifting surfaces with horseshoe vortices along the mean camber surface. It solves fast with few panels and low memory.

* **Use the vortex lattice** for preliminary design, rapid sweeps, dynamic simulations, and optimization loops where thin-wing assumptions hold.
* **Use the 3D panel method** when you need:
  * Detailed surface pressure distributions ($C_p$) across upper and lower surfaces;
  * Accurate capture of section thickness and displacement effects;
  * Suction peaks;
  * Physical ground clearance defined by the lower surface skin;
  * Near-field surface pressure integration alongside far-field Trefftz-plane drag.

## Build a wing with section shapes

A panel mesh requires cross-section coordinates. Define section shapes on `WingSection` objects using standard airfoil names (for example `"2412"`, `"0012"`) or coordinate arrays. If `shape` is omitted, the inviscid solver uses NACA 0012 and records a note in the trust score. The [strip boundary-layer option](#use-strip-boundary-layers) requires explicit shapes with sharp trailing edges.

```python
import numpy as np
import ventorum as vt
from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, SolverSettings, WingSection

wing = LiftingSurface(
    name="MainWing",
    semi_span=4.0,
    sections=[
        WingSection(y_frac=0.0, chord=1.0, shape="2412"),
        WingSection(y_frac=1.0, chord=0.7, shape="2412"),
    ],
    is_symmetric=True,
)
aircraft = Aircraft(name="Monoplane", surfaces=[wing])
```

By default, `panel_scale_root_thickness=True`. On a symmetric wing with dihedral, the root section thickness is multiplied by $1 / \cos(\Gamma)$, where $\Gamma$ is the root dihedral angle [rad]. This scaling keeps the thickness normal to the wing surface equal to the section thickness.

## Geometries the 3D panel method refuses

Ventorum treats each lifting surface as a separate closed body. Check
both the gap between bodies and the path of each wake.

* **Joined surfaces.** A winglet or endplate joined to a wing tip and a
  fin that touches the wing are examples of unsupported joints. Contact
  can make the influence matrix nearly singular. The solver raises
  `ValueError` if a panel centroid or corner lies inside another body, or
  if the gap from a centroid to the other surface is less than
  0.1 times the local panel size (`CONTACT_GAP_FRACTION`). To get the local
  size [m], take the square root of the larger area of the two panels.
  The second panel is the one on the other body with the nearest centroid.
  One mid wing that crosses one body of revolution has its own closed mesh
  and is solved (see [A wing on a body](#a-wing-on-a-body)). The solver
  refuses each other wing-body contact with `ValidityError` before the
  mesh build. `mesh_aircraft` refuses a wing-body contact and two bodies in
  contact with `InputError` for the same reason. Leave a gap or define one
  continuous surface where the geometry permits.
  The smallest accepted wing-body gap grows with the local panel size: at
  the default mesh (`n_chord=40`, `n_panels=80`) a 1 m chord wing over a
  2 m long spheroid of 1 m diameter is refused at a 1 mm nominal vertical
  offset and is accepted from a nominal vertical offset of 8.75 mm (the
  centroid gap at the boundary is 0.1 times the 0.0979 m local panel
  size). The nominal offset is the height of the wing chord plane above
  0.56 m (the body top plane plus the 0.06 m wing half-thickness), not
  the distance between the two skins; for a NACA 0012 wing the true
  smallest skin-to-skin distance at the accepted 8.75 mm offset is
  13.1 mm.
* **A surface in another surface's wake.** A rear wing in the wake plane
  of a front wing can intersect its wake sheet. The solver raises
  `ValidityError` if the sheet touches or crosses the other body, including
  overlap in the same plane. A close pass with a clear gap is allowed.
  Check the tail position at each attitude in ground effect, where the
  wake turns with the free stream.

## Slender bodies

The 3D panel method accepts `Aircraft.bodies` (`SlenderBody`) under the
release rule. It solves a body alone, a body clear of every lifting surface
(for example a float under a wing, a pod or a nacelle with a gap), and one
mid wing that crosses one body of revolution (see
[A wing on a body](#a-wing-on-a-body)). Each other lifting surface that
touches or enters a body is refused with `ValidityError` and a message that
names the surface and the body and gives the reasons. Two bodies that touch
or overlap are refused with `InputError`. For the contact margin and the
smallest accepted gap at the default mesh, see the joined-surfaces refusal
above.

```python
from ventorum.bodies import SlenderBody

body = SlenderBody(
    name="Fuselage",
    x=[0.0, 3.0, 6.0],
    width=[0.0, 1.0, 0.0],
    height=[0.0, 1.0, 0.0],
    profile="spheroid",
)
wing = LiftingSurface(
    name="Wing",
    semi_span=2.0,
    sections=[WingSection(y_frac=0.0, chord=1.0, shape="0012"),
              WingSection(y_frac=1.0, chord=1.0, shape="0012")],
    position=np.array([0.0, 0.0, 1.5]),
)
aircraft_body = Aircraft(
    name="WingAndBody", surfaces=[wing], bodies=[body],
    S_ref=4.0, b_ref=4.0, c_ref=1.0, ref_point=np.array([0.5, 0.0, 0.0]),
)
cond_body = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
settings_body = SolverSettings(solver_type="panel3d", n_panels=6, n_chord=6)
res_body = vt.analyze(aircraft_body, condition=cond_body, settings=settings_body)
for load in res_body.details["component_loads"]:
    print(load.name, load.kind, load.force, load.moment, load.CL, load.Cm)
```

The body mesh is built by `ventorum.panel3d.body_mesh.mesh_body` with the
default counts (32 axial base intervals and 32 circumferential panels) and
merged after the lifting-surface panels. The solver reads the body mesh
counts from `SolverSettings.panel_body_n_rings` (axial base intervals [-])
and `SolverSettings.panel_body_n_circ` (circumferential panels of a full
ring [-]). `None` (the default) keeps the default counts. Set smaller
counts to solve a body whose default mesh is refused above the 2000-panel
body cap: the refusal message names the setting and gives an example count
with the full panel count it gives. Counts below a minimum are refused with
`InputError`. The trust factor `body_resolution` grades each body mesh from
the error of its enclosed volume against the exact body volume, and a body
with straight lines between its stations also from its corners and the axial
length of the panels there (see below).
The tests in `tests/test_panel3d_body_mesh.py` check a spheroid of
fineness 8: the default mesh keeps its Munk moment within 1 % of the exact
Lamb value and its enclosed volume within 2 %, and the volume error falls
over three meshes. `validation/panel3d_body_mesh.py` measures the spheroid
range:

:::{include} ../_measured.inc
:start-after: <!-- body-mesh-default:start -->
:end-before: <!-- body-mesh-default:end -->
:::

The body mesh penalty of the default mesh also acts on a wing with bodies:

:::{include} ../_measured.inc
:start-after: <!-- body-mesh-penalty:start -->
:end-before: <!-- body-mesh-penalty:end -->
:::

The numbers of the body trust rules (minimum counts, volume factors, blunt
end penalty, ground note, incidence limits and the body Cm change of the
small-gap note) come from the code:

:::{include} ../_measured.inc
:start-after: <!-- body-trust-rules:start -->
:end-before: <!-- body-trust-rules:end -->
:::

A body-only aircraft is solved too; when `S_ref`, `b_ref`
and `c_ref` are not set, they come from the body with the largest volume
(its largest section area, largest width and length).

The small wing-body gap threshold comes from `validation/panel3d_body_gap.py`:

:::{include} ../_measured.inc
:start-after: <!-- body-gap-threshold:start -->
:end-before: <!-- body-gap-threshold:end -->
:::

### A wing on a body

A mid wing that crosses a body of revolution gets one closed mesh with it.
Define the wing from the plane of symmetry to the tip, and put its root chord
line on the body axis. Only the part outside the body gets panels:

```python
fuselage = SlenderBody(
    name="Fuselage", x=[0.0, 4.0, 8.0], width=[0.0, 1.0, 0.0],
    height=[0.0, 1.0, 0.0], profile="spheroid",
)
mid_wing = LiftingSurface(
    name="Wing",
    semi_span=3.0,
    sections=[WingSection(y_frac=0.0, chord=1.0, shape="0012"),
              WingSection(y_frac=1.0, chord=1.0, shape="0012")],
    position=np.array([3.5, 0.0, 0.0]),
)
wing_on_body = Aircraft(name="WingOnBody", surfaces=[mid_wing], bodies=[fuselage],
                        ref_point=np.array([3.75, 0.0, 0.0]))
res_on_body = vt.analyze(wing_on_body, condition=cond_body, settings=settings_body)
for load in res_on_body.details["component_loads"]:
    print(load.name, load.CL, load.Cm)
print(res_on_body.details["mesh_stats"]["junction"])
```

* **What is accepted**: one symmetric wing and one body with pointed ends, in
  free air or above level ground, without sideslip, bank and body rates. The
  largest body radius is at most 0.2 of the semi-span. The wing has no
  incidence or twist at the root, no root dihedral and no deflected control,
  and its section at the body side is at most half as high as the body.
  `panel_body_n_circ` is a multiple of 4. The message of a refusal gives each
  reason.
* **What is refused**: a second surface (a tail) or a second body, the
  viscous couplings, the gradients and the unsteady solvers. For a tail,
  sideslip, bank near the ground, body rates or gradients use the vortex
  lattice with the body (see [Slender bodies](how_to_bodies.md)).
* **Ground effect**: set `h`, the height of the moment reference point. A
  positive angle of attack brings the tail of the body down, and a body that
  touches the ground raises `GroundStrikeError`. `details["h_min"]` is the
  smallest clearance of the wing and the body, and the ground rules of the
  trust score use it. The height derivative of `Cm` and the height centre
  converge more slowly with the mesh than the lift: compare them on two
  meshes.
* **Loads**: the strips of `result.spanwise` are those of the exposed wing.
  `CDi` includes the width of the body, because the wake of the wing root lies
  along the body side. The reference area is that of the wing through the
  body, as you defined it. The part of the body in the lift is a diagnostic
  only.
* **Mesh**: the automatic spacing keeps the root strip of a swept wing wide
  enough for the body panels beside it. With very many strips, use more panels
  around the body too. A trust note tells you when the root strip is too
  narrow. The neutral point and the body moment converge more slowly than the
  lift: solve two meshes and compare them.
* **Limits**: potential flow has no boundary layer, so the result has no
  corner flow at the wing root and no separation of the afterbody. A result
  outside the range of the checks (body fineness, sweep, angle of attack and
  clearance from the ground) has a trust note.

See [Wing-Body Junction](../theory/panel3d.md#wing-body-junction) for the
method and for the measured errors.

### Bodies in the half mesh

A centreline body (`position` y zero, roll and yaw zero, no `mirror_y`)
with a symmetric flow uses the half mesh, and the result matches the full
mesh to round-off. A body off the centreline, a mirrored, rolled or yawed
body, a sideslip or an antisymmetric control uses the full mesh.

### Body loads, trust and limits

* The totals include the body pressure loads. `details["component_loads"]`
  is a list of `ComponentLoads` entries, one per surface and per body, with
  `name`, `kind` (`"surface"` or `"body"`), `component`, `n_panels`,
  `force` [N], `moment` [N m] about the reference point in geometry axes
  and the pressure coefficients `CL`, `CD_pressure`, `CY`, `Cl`, `Cm`, `Cn`.
  The component loads add up to the totals.
* A body that is clear of the wing carries pressure loads only and has no
  wake, so the Trefftz induced drag `CDi` comes from the lifting-surface wake
  only. A body alone has `CDi = 0`. The result carries trust notes that state
  this. A wing on a body has other notes, on its root wake and on the lift
  between the wing and the body.
* Every result with bodies adds the potential-flow limits note: the panel
  solve has no viscous cross-flow lift, its Munk moment is usually larger
  than the moment of a real body (afterbody separation), and a blunt base
  separates in real flow. A closed body without a wake has no pressure
  force in steady potential flow, so a blunt base or sharp edge gives a
  spurious force (Munk 1924; Multhopp 1942; Allen and Perkins 1951;
  Jorgensen 1977; see [Slender bodies](../theory/bodies.md)).
* One body mesh may have at most 2000 panels (the full body mesh). For a wing
  on a body this counts the body alone at the same counts. A
  configuration with bodies gets a trust warning above 8000 solved panels
  and is refused above the hard cap of 10000 solved panels with `InputError`.
  A body mesh above 2000 panels is refused with `InputError`; the message
  names `panel_body_n_rings` and `panel_body_n_circ` and gives an example
  count that fits. The agent tool `ventorum_panel_analysis` takes both
  counts. When a call gives none and the default mesh is above the cap, the
  tool uses counts that fit and says so in a note.
* The trust factor `body_resolution` grades each body mesh: the predicted
  Munk moment error is the volume factor of the body profile times the
  error of the enclosed volume of the mesh, and the penalty follows the
  error bands of the trust score. A linear body (straight lines between
  stations) has a second part for its convex corners: it grows with the square
  of a corner and with the axial length of the panels there, so it is large
  with few axial intervals. A predicted error of 2 % or more gives
  the trust warning `Body mesh error` and the advice to raise the counts. More
  axial intervals make the part of a corner smaller, but only slowly: if the
  real body is round there, give more stations with a smaller corner at each.
  `validation/panel3d_body_mesh.py --volume-table` and `--corner-table` measure
  the constants.
* A blunt end (a flat nose or base disk) is closed by a base disk with
  rings clustered at the rim. The panel solve gives attached potential flow
  there. At a base: no base drag and no base lift, while a real base
  separates (base pressure coefficient about -0.1 for small bodies,
  Hoerner). At a flat nose: a real flow separates at the sharp rim and
  reattaches on the body side behind it (a separation bubble, Sigurdson
  1986); the result includes the attached-flow pressure on the nose disk
  and not the bubble or its drag. A blunt body alone is rated LOW or
  below, with a warning that gives the text of each end type. A blunt body together with a
  lifting surface is refused with `InputError`. Both are interim rules until
  a base-separation model exists. To check the loads, solve the body with a
  pointed or rounded end in place of each blunt end and compare.
* A body alone in ground effect is at most MODERATE, with a note that the
  ground suction force of the default body mesh was low on the measured
  cases (`validation/panel3d_body_mesh.py --ground`). A wing with bodies in
  ground effect gets the note without the cap.
* A body at a large incidence (the angle between its axis and the free
  stream) gets a warning: the panel solve has no viscous cross-flow force
  (Allen and Perkins 1951). At larger incidences the rating is one band
  lower, and then also at most LOW.
* A body alone (no lifting surface) has no wing trust rules: the spanwise
  count warning, the calibrated wing error model, the chordwise lift bias,
  the Morino Kutta note, the Trefftz lateral comparison, the section stall
  rule and the sideslip penalty do not apply (the body incidence rule counts beta, so an
  axisymmetric body gets the same rating in sideslip as at the same angle
  of attack).
  The near-field pressure drag and far-field induced drag comparison stays
  as the body pressure force check: a closed body without a wake has no
  pressure force in potential flow, and a blunt base or a sharp edge gives
  a spurious force. The check measures the force on q times the largest
  body section area, so the check does not depend on `S_ref`. On a spheroid
  a small force already shows a probable error, and the result is at most
  LOW. A linear body has corners at its stations, and a correct solution has
  a corner force there. The level of such a body grows with its largest
  corner. Below the level it can get a note without a penalty: compare its
  moment with that of a finer body mesh. With
  body rates the force is physical, and the check does not act. See
  [Pressure force of a body alone](../theory/panel3d.md#pressure-force-of-a-body-alone).
  The rating comes from the body rules: the body mesh
  resolution (`body_resolution`), the pressure force check
  (`mesh_resolution`), the blunt end rule (`body_blunt_end`), the ground and
  incidence rules and the panel validity rules (`mesh_adequacy`). A body
  alone at any wing setting that does not change its body mesh keeps the
  same rating and notes.
* A wing and a body clear of it stay released. When the smallest wing-body
  gap is below the small-gap threshold of `ventorum.core.trust` in local
  panel sizes (set from the mesh-pair spread measured by
  `validation/panel3d_body_gap.py`), the result gets a trust
  note (no penalty) that it depends on the mesh at this gap. The note also
  says that the body component loads change most at small gaps. Refine the
  wing and body meshes and compare.
* The mesh error option `panel_estimate_mesh_error=True` includes the
  bodies in every level with the counts of `panel_body_n_rings` and
  `panel_body_n_circ` (the defaults when None) and adds a note that the
  body mesh counts do not change. A body-only configuration has no
  lifting-surface counts to refine; it gets a note and no mesh
  convergence study.
* In ground effect the body panels get the same images as the lifting
  surfaces, and the ground clearance of a body uses its exact skin with
  the pitched ground plane (`ventorum.bodies.clearance.probe_gap`).
  `details["h_min"]` includes the body clearance. For a body alone the
  ground proximity rule compares the clearance with the largest body
  diameter, not the body length (`h_min/D`). Contact with the ground
  raises `GroundStrikeError` with the body name. The GPU backend solves the
  body cases in float32 and float64, with parity to the CPU.

## Run in free air and in ground effect

Run the analysis with `solver="panel3d"`. To call the same solver directly,
use `vt.PanelMethodSolver().solve(aircraft, condition, settings)`.
You can also import `PanelMethodSolver` from `ventorum.solvers`.

In free air, the solver factorizes the system matrix once for the geometry. It solves unit onset flow states and superposes them for arbitrary flight conditions.

The free-air wake is body-fixed. It leaves each trailing-edge point along
the body +x axis (aft). Its direction stays fixed as the angle of attack
changes and does not follow local section twist. At high incidence or
with large twist, the wake can differ appreciably from the local flow.
Allow for this when you interpret induced drag and loads on a downstream
surface.

In ground effect, set `h` on the flight condition. The method of images enforces zero normal velocity on the ground plane (Wieselsberger, 1921). The wake leaves the trailing edge parallel to the ground plane. Contact with the ground raises `GroundStrikeError`.

```python
# Free-air condition
cond_free = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))

# Settings with small mesh counts for quick execution
settings = SolverSettings(
    solver_type="panel3d",
    n_panels=6,
    n_chord=6,
)

# Solve the free-air condition
res_free = vt.analyze(aircraft, condition=cond_free, settings=settings)

# Ground-effect condition at clearance height h = 0.8 m
cond_ground = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=0.8)
res_ground = vt.analyze(aircraft, condition=cond_ground, settings=settings)
```

## Try the experimental relaxed wake

Use the low-level `PanelSolver` for a single steady inviscid condition.
Leave `mach` unset or set it to zero. A positive Mach number raises
`ValidityError`, even on a mesh without a wake.
The regular `solve`, `solve_conditions` and `vt.analyze` calls keep their
rigid wake. A relaxed solve needs a new factorization for each wake
shape. The same solver can still reuse the rigid factors for a sweep.

```python
from ventorum.airfoil import airfoil
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.solver import PanelSolver

mesh = mesh_lifting_surface(wing, airfoil("2412").coords, n_span=4, n_chord=6, half=True)
panel = PanelSolver(mesh, wake_length=4.0, n_wake=8, kutta="morino")
rigid = panel.solve(cond_free)
state = panel.solve_relaxed(cond_free)
corners = state.wake.panels  # Full wake, four corners per face [m].
print(state.result.trust_note)
print(state.notes)            # Empty, or the reason of a CPU solve after a GPU memory problem.
print(state.iterations, state.residual)
if state.converged:
    print(state.result.CL - rigid.CL)
```

Set `kutta="pressure"` to close the trailing-edge pressure at each
step. Use `cond_ground` to include ground images. Both the body and
the wake must stay above the ground. The ground plane stays fixed
in body axes. The free stream must be tangent to the plane. Set the
body rates to zero unless the rotation axis is normal to the plane.
These limits also apply to an explicit ground plane.

A half mesh gives right-side
body distributions and a full wake for plotting. Use
`state.wake.strip_panel_indices` to select the faces of one strip.
Each face uses the diagonal from corner zero to corner two.
The plot endpoints keep their order at release. A rolled tip can
reverse their order in y. Do not use `state.wake` to compute drag.

To repeat the exit drag calculation, pass `state.exit_trace` to
`compute_trefftz_induced_drag` from `ventorum.panel3d.post`. This
trace keeps the signed endpoints and control fractions. Use the
same ground plane and initial wake direction as in the solve.
For a full mesh, use `state.result.mu` and `wake_gamma=state.result.mu_w`.
For symmetric flow on a half mesh, repeat each array twice. For
asymmetric flow, use a full mesh to get the strengths on both sides.

This free-air example continues the symmetric half-mesh calculation.

```python
from ventorum.panel3d.post import compute_trefftz_induced_drag

if state.converged:
    exit_drag = compute_trefftz_induced_drag(
        state.exit_trace, np.tile(state.result.mu, 2),
        cond_free.V_inf, cond_free.rho, panel.S_ref,
        wake_gamma=np.tile(state.result.mu_w, 2),
    )
    np.testing.assert_allclose(exit_drag, state.result.CDi_trefftz, atol=1e-14, rtol=1e-12)
```

Check `state.converged` before using any coefficient. A failed update
gives a warning and the last solved state for diagnosis. An invalid
initial geometry or pressure refusal raises an exception. Repeat
with a finer body mesh. Vary `n_wake` at fixed `wake_length` in m.
Then change the length at fixed row spacing. One row cannot resolve
curvature. The short sheet above only illustrates the call. The
[wake residual and exit drag](../theory/panel3d.md#experimental-relaxed-wake)
have different limits. Check both.

Use the relaxed wake as an experimental sensitivity tool. Where the
sheet ends can change the size and even the sign of the difference
from the rigid result. The exit drag is too sensitive for design ranking.

## Read Cp, forces, trust, and dispatch records

A `SolverResult` contains integrated aerodynamic totals, surface pressure coefficients, spanwise distributions, trust ratings, and execution dispatch metadata:

```python
# Integrated aerodynamic coefficients
totals = res_free.totals
print(f"CL: {totals.CL:.4f}")
print(f"CDi (Trefftz far field): {totals.CDi:.6f}")
print(f"CDi (near-field pressure): {totals.CDi_nearfield:.6f}")
print(f"Cm: {totals.Cm:.4f}")

# Surface pressure coefficients (Cp) on panel centroids
cp = res_free.details["cp"]
print(f"Panel count: {len(cp)}")
print(f"Minimum Cp: {np.min(cp):.4f}")

# Spanwise strip loads
strip = res_free.spanwise[0]
print(f"Spanwise strips: {len(strip.Cl)}")

# Trust score and warnings
trust = totals.trust
print(f"Trust rating: {trust.rating}")
for warning in trust.warnings:
    print(f"Trust warning: {warning}")

# Execution dispatch metadata
dispatch = res_free.details["dispatch"]
print(f"Backend: {dispatch['backend']}")
print(f"Device: {dispatch['device']}")
print(f"Factorizations in this call: {dispatch['factorization_count']}")
```

On a fin or a V tail, `strip.Cl` measures lift in the local section plane.
The positive lift direction is normal to the flow in that plane and points
towards the upper side at small angles. The stall check uses this value.
`strip.Cm_section` gives the pitch moment coefficient about the strip span
axis at the quarter chord. Use `totals.CL` for aircraft lift. The strip
lift directions can differ between surfaces.

### 3DP trust notes and warnings

Ventorum-3DP adds notes or warnings to `totals.trust` for specific aerodynamic and geometric edge cases:

* **Far-field kernel**: the far-field kernel is a second-moment expansion about the panel centroid. With the default finite `far_ratio` (6) in ground effect, a trust note reports that it agreed with exact integration within about 0.03 % in lift and induced drag and about 0.035 % in the moment in the tested ground cases, also at fine spanwise meshes. In ground effect the largest differences are 0.0044 % in lift, 0.035 % in the moment and 0.0073 % in induced drag at h/c 0.2, and 0.029 %, 0.022 % and 0.031 % at h/c 0.1. With the default ratio in free air, the note appears when the spanwise panel count of the main surface exceeds 80 and quotes the tested free-air agreement (about 0.03 % in lift and induced drag and about 0.1 % in the moment). In the same cases, a finite `far_ratio` other than the default gets a note that names the active ratio and the default ratio and says that the default-ratio accuracy figures do not apply; the note quotes no default figures. An infinite ratio adds no note. For reference values, use exact integration: `far_ratio=np.inf` on the low-level `ventorum.panel3d.solver.PanelSolver`. The far-field kernel note applies to lifting-surface results only: a body-alone result does not get it, because its figures are lifting-surface figures.
* **Outer strip of closed tip**: in ground effect with a closed tip (`tip="flat"` or `"round"`), a trust note reports that outermost strip loads are not resolved due to the sharp-edge feature, though total $C_L$ and $C_m$ remain within normal mesh error.
* **Thick wing near the ground at low lift**: the inviscid panel solve overstates the lift loss from the section thickness, so it gives too little lift. The rating is lower, and very near the ground it is UNRELIABLE. A note gives the direction of the error. Solve the case with the vortex lattice too, and take the lift between the two results (see [Rating of a thick wing at low lift](ground_effect.md#rating-of-a-thick-wing-at-low-lift)).
* **Dihedral root thickness scaling**: when station root-thickness scaling exceeds $1/\cos(75^\circ) \approx 3.86$ (from dihedral or fold-guard tilt with `scale_root_thickness=True`), the solver raises a `RuntimeWarning` and records a trust warning because root thickness scaling is not verified above 75 deg dihedral (lift can change by more than 10 %).
* **Steep root, default scaling**: when the first panel row of a symmetric surface has a dihedral of 60 deg or more (`ventorum.panel3d.mesh.STEEP_ROOT_DIHEDRAL_DEG`), the trust score gets a note: the lift converges slowly with the spanwise panel count, so the result needs a spanwise convergence study. Solve with at least two values of `n_panels` and compare the lift.
* **Steep root without the scaling**: with `panel_scale_root_thickness=False` and the same steep root, the pressure coefficient at the root is singular. The mesh builder raises a `RuntimeWarning`, and the trust score gets a warning and a penalty of 0.40 (`ventorum.core.trust.PANEL3D_PENALTY_STEEP_ROOT_UNSCALED`): the rating is LOW or lower. Use the default scaling.
* **Adjacent deflected controls**: when two deflected controls of one surface share a side edge (for example a flap next to an aileron), the mesh closes that edge with side panels (gap closure) and the flap increment of CL does not converge with spanwise refinement. The trust score gets a note (no penalty). Compare two values of `n_panels`, and compare the increment with the vortex lattice.
* **Chordwise bias**: every wing result gets a note with the probable low lift bias of the chordwise discretization, about $-(55 \text{ to } 85)/n_\text{chord}$ percent (see the next section). A body alone has no wing lift and gets no such note.
* **Bodies**: every result with bodies gets the potential-flow limits note (no viscous cross-flow lift, Munk moment usually larger than that of a real body, blunt base separation, and the spurious force of a blunt base or sharp edge in potential flow). A body alone also gets the body mesh rules and the pressure force check instead of the wing rules. A wing-body gap below the small-gap threshold (see the body section above) gets a note that the result depends on the mesh at this gap. A wing on a body gets notes on its wake and its lift, a note outside the range of the checks, and a note for a root strip that is too narrow. Its drag comparison includes the load on the wake along the body.
* **Dihedral break**: a dihedral break of more than 5 deg inside a surface (a gull wing) gets a note: the strip lift peak at the break grows with refinement, so use the integrated loads.
* **Self-intersection**: with `panel_scale_root_thickness=False` the solver also counts the self-intersections of the mesh and refuses a surface that passes through itself or its mirror image. With the default scaling the solver skips this count to save time; call `ventorum.panel3d.mesh.check_mesh` on the mesh to run it.

### Resolve the pressure at a rounded nose

For local pressure, use cosine chord spacing. Fit three complete panels on each side
between the nose and a point one nose radius aft. With the standard section coordinates,
the starting counts per side are 76 for NACA 0006, 51 for NACA 0009, 38 for NACA 0012 and 37 for NACA 2412.
Keep a higher count if you already use one. The default stays at 40.
The [mesh rule and convergence table](../theory/panel3d.md#chordwise-resolution-of-a-rounded-nose)
give the calculation for other sections.

The trust note gives the largest starting count for the rounded sections when that count
exceeds the default. The swept-root warning also gives this guidance.
The count applies to cosine spacing. Uniform spacing can leave the first pressure sample
well aft of the nose. The rule does not apply to a sharp edge.

1. Increase `n_chord`. Compare $C_p$ at the same span fraction and local $x/c$ on the same side.
2. On a swept wing, check the span spacing separately. If the leading edge moves more than
   five nose radii across half the root strip, use cosine span spacing or increase `n_panels`
   to narrow that strip. Compare the pressure again at the same positions.
3. Check lift, pitching moment and induced drag separately. Their trust score does not
   bound the local pressure error.

### Estimate the chordwise error

The constant-strength panels give a lift that is low by about $(55 \text{ to } 85)/n_\text{chord}$ percent at a trailing edge with a finite angle for $t/c$ from 6 to 24 %. At the default `n_chord` of 40 the rule gives a lift 1.4 to 2.1 % low. The Richardson extrapolation in `n_chord` estimates this error for your wing. Run the mesh convergence study and read its chordwise direction:

```python
from ventorum.panel3d.convergence import panel_mesh_convergence

report = panel_mesh_convergence(aircraft, cond_free, settings)
cl = report.quantities["CL"]
print(f"CL of the given mesh: {cl.base_value:.4f}")
print(f"Chordwise panel levels: {report.n_chord_levels}")
print(f"CL at the chordwise levels: {cl.chordwise.values}")
print(f"Richardson value in n_chord: {cl.chordwise.f_extrapolated}")
print(f"Estimated error of the given mesh: {cl.base_relative_error}")
```

The study solves five meshes (three levels in each direction), so it costs about 30 base solves. `panel_estimate_mesh_error=True` in `SolverSettings` runs the same study inside `vt.analyze` and adds the estimate to the trust warnings. A Richardson value is given only when the levels converge monotonically; otherwise the value is None and the note of the direction gives the reason.

## Use strip boundary layers

The `coupling="v2_strip_ibl"` option is **experimental**. Each call
issues a `RuntimeWarning`. Use it to study how boundary-layer displacement
changes pressure on a thick wing. Start with a straight wing in
attached flow. The default viscous coupling (`"v1"`) uses section
polars. V2 solves the boundary layers on the panel sections, so pass
`None` for the polars. Both options use `solve_viscous`.

Supply a shape at every section. The default panel mesh closes a
trailing-edge gap, so a blunt input section gives a sharp section cut in
the strip layer. Use `closed_te=True` when you generate a NACA section.
The name alone gives a finite gap. A cut with an actual base accepts the
blunt-edge path of Ventorum-2D (two independent trailing-edge stations and
the gap in the wake start). The base-drag option of that path is internal
(see below).

Use incompressible flow (`mach=None`). Both panel Kutta conditions are
available: `panel_kutta="morino"` (default) and `panel_kutta="pressure"`.
With the pressure condition the wake strip strengths are unknowns of the
coupled solution (see the theory page). Its trailing-edge pressure jump is
reported in `details["panel_result"].kutta_residual` and enters the
convergence test. A thick trailing edge keeps a pressure jump with the
default Morino condition. V2 also
solves in ground effect (`h` set, as the steady panel solver) and with body
rates (`p`, `q`, `r`). Each strip must have one skin row and one shedding
edge. A control that splits a strip into several rows can prevent a solve.

V2 refuses a wing with quarter-chord sweep outside 5 deg forward to
20 deg aft on **any segment**. This is a refusal threshold, not an
operating envelope. V2 checks the untwisted geometry, including taper
and explicit section offsets. A short segment at a rounded tip can
exceed the threshold even if the main wing is straight. The threshold
comes from a convergence screen on two meshes at 2 deg incidence only.
It does not establish accuracy or convergence inside the range.
Expect more failures at higher incidence, higher sweep and finer meshes.

If a swept strip fails to start, V2 can use a section normal to the
quarter-chord line for an initial estimate. Near a root or tip, V2
can also move in steps from a neighbouring strip's edge velocities
and source response to those of the failed strip. Each strip must
still converge in the full wing field at the requested incidence.
Check the notes for the strip index and the failure reason. Newton
reports stagnation if it cannot reduce the residual or if the smallest
residual decreases too slowly. A message about a non-unique stagnation
point refers to the signed velocity along the section. This velocity
must start positive and change sign exactly once.

On the AR 8 wing with 20 deg of aft sweep, V2 converged at 2 and 4 deg
incidence on the 6 x 48 and 8 x 64 meshes. At 8 deg incidence, it
failed on both meshes. These checks used a closed NACA 0012 section
and free transition. The mesh counts give the number of strips per
semi-span and the number of chordwise panels per side.

The viscous wake sheet follows body `+x` for one local chord in free air.
In ground effect it follows the free stream, as the steady panel wake
does. Its direction stays fixed at incidence. The cut ends the calculation
of wake growth. Large wake deflection or further mixing can make the
profile drag estimate inaccurate.

Ground effect. The strip source response and its wake carry the ground
images of the steady panel path, with the same signs and true clearances.
The strip layer sees the edge velocity of the ground solution. A section
plane parallel to the ground (for example a vertical fin) has no ground
line in its plane and is accepted. The ground line sets the direction of
the section wake in ground effect and the clearance of the swept
normal-section start; a strip without it keeps the free-air wake
direction. The wake direction changes only the reported wake coordinates
of the strip, not the loads. A ground strike is refused as in the steady solve. The
trust notes of the steady ground solver apply (a ground term in the error
model, the far-field kernel note and the outer-strip note). The image plane
models a slip wall, not a floor boundary layer.

Body rates. The strip incidence uses the local onset at the strip
quarter chord, which includes the rotation about the moment reference
point (quasi-steady). The strip Reynolds number is the chord Reynolds
number of `V_inf`; the edge speeds carry the local onset. The strip
profile drag is estimated in the in-plane stream of the strip, and its
force and moment follow the local onset (see the theory page). Without
rates the same rule uses the free stream: the profile-drag force acts at
the strip quarter chords along the free stream, and its moment enters
`Cl`, `Cm` and `Cn`. The loads are thus continuous at zero rate. The
pressure moments already hold part of the profile drag as form drag
(about 12 % of `CDp` on an AR 4 NACA 0012 test wing at 4 deg), so the
moments can count that part twice: up to about 6 to 12 % of the yaw
damping `Cn_r` on that wing, and a similar part of `Cn` in sideslip. A
result with body rates, in sideslip or of an asymmetric aircraft carries a
note that states this (see the theory page). The body rates do not turn
the reported section wake: it follows the body x axis in free air and the
free stream in ground effect. With zero rates the results are bit
for bit the unrated ones.

Base drag. The base pressure loss of a blunt trailing edge (Hoerner 1965,
as applied by Grasso 2014) is an internal option of V2,
`solve_strip_ibl(..., base_drag=True)`. It is off by default and changes
only the reported drag and the moment of the profile-drag force, not the
solution. Like the wake drag, it is referred to the in-plane stream of the
strip. A sharp cut has no base loss.
`solve_viscous` does not expose it: the public panel mesh always closes an
open trailing edge, so the option would do nothing for its users. It comes
back when the open edge is exposed.

Device. `panel_backend="gpu"` runs the panel source solves on the GPU. The
strip layers, the field assembly and the Kutta Newton stay on the host in
float64. The GPU factors are float64, or float32 with one float64
refinement step (the residual is reported in
`details["dispatch"]["refinement_residual"]`, with the floor
`details["dispatch"]["refinement_floor"]`). `panel_backend="auto"` keeps the
CPU: rough single-run timings on a shared machine (one solve per point, so
the ratios are not reproducible) showed no GPU gain in float64 at 100, 360
and 1360 panels, because the host strip work dominates; only the smallest
float32 case was faster on the GPU. An explicit global `gpu` device setting
(`ventorum.gpu.set_device("gpu")`) runs the panel responses on the GPU, as
the steady panel solve does. Use "gpu" only when the panel solves
dominate on your case.

This example uses a coarse span mesh. The speed sets the chord Reynolds
number for a chord of 1 m and a density of 1 kg/m³.

```python
from ventorum.airfoil import airfoil
from ventorum.core.constants import MU_SL
from ventorum.viscous.alpha_correction import solve_viscous

sharp = airfoil("0012", closed_te=True)
rectangular = LiftingSurface(
    name="Wing",
    semi_span=4.0,
    sections=[WingSection(y_frac=y, chord=1.0, shape=sharp) for y in (0.0, 1.0)],
)
flow = FlightCondition(V_inf=1e6 * MU_SL, rho=1.0, alpha=np.radians(2.0))
grid = SolverSettings(n_panels=3, n_chord=40, spacing="uniform")
v2 = solve_viscous(
    rectangular, flow, grid, None, model="panel3d",
    coupling="v2_strip_ibl", ncrit=8.0, xtr=(1.0, 1.0),
)
print(v2.converged, v2.totals.trust.rating, v2.details["notes"])
if v2.converged:
    print(v2.details["x_transition"], v2.details["separated"])
    print(v2.totals.CDi, v2.totals.CDp, v2.totals.CD_total)
```

`ncrit` sets the amplification threshold for free transition (default 9).
`xtr` gives the upper and lower trip positions as fractions of chord.
Use `1.0` on a side for free transition. For example, `xtr=(0.05, 0.10)`
places the trips at 5 % and 10 % chord. Natural transition can occur
before a trip. The trip model omits the drag of the roughness itself.

* Check `converged` and `totals.trust` first. A failed wake join on even
  one strip gives `UNRELIABLE` and a note. If the coupling fails,
  **all wing loads are invalid**. The solver returns NaN for `totals.CL`,
  `totals.CDi`, `totals.CY`, `totals.Cl`, `totals.Cm`, `totals.Cn`,
  span efficiency, profile drag, total drag and the near-field and
  Trefftz diagnostics. Use the last panel field and strip values only
  for diagnosis.
* Read `details["x_transition"]` and `details["separated"]` in strip
  order, with upper then lower columns. Each entry of `details["strip_ibl"]`
  gives the local skin friction `Cf`, wake data and solution status.
  A negative `Cf` at any station sets the local reversal flag. The
  flag stays set even if the flow reattaches. It cannot identify
  wing stall on its own.
* Read `details["notes"]` for the strip indices. A positive `Cf` after
  a negative value on the same side indicates a closed separation
  bubble. A closed bubble gives a note only. If no positive value
  follows the last reversal by the trailing edge, the note reports
  open separation. Both notes can apply to one strip. Only open
  separation adds the `strip_separation` factor. It caps wing trust
  at MODERATE or lower and applies once, regardless of the number
  of affected strips.
* Check `te_speed_jump` in each strip entry. It gives the upper minus
  lower downstream speed at the last panel centres divided by `V_inf`.
  The layer uses a common speed at the edge. Both the centre difference
  and the Morino pressure jump can remain nonzero. Check how each
  changes on a finer mesh.
  The entries `flux_error` and `momentum_error` give the signed
  balance errors. The first compares the integrated wall and wake
  sources to the defect at the wake cut, per unit width and divided
  by $V_\infty c$. The second compares the outgoing and incoming
  momentum defects at the join, divided by $V_\infty^2 c$ per unit
  density and width. Both should be close to zero.
* Use `details["cp"]` for the wing pressure and `spanwise` for its strip
  loads. In a strip entry, `Cl` and `Cm` are the pressure lift and
  quarter-chord moment of the strip. `totals.CD_total` adds
  Trefftz induced drag (`CDi`) and the strip wake estimate (`CDp`).
  `spanwise[0].Cd_profile` gives the first surface's strip estimates.
  Do not add `details["CD_friction"]` or the near-field pressure drag
  to this total.
* Increase `n_chord` and `n_panels` separately. Coarse panels can contain
  several layer intervals. Use the strip's `coordinates` to locate
  its stations. Compare transition,
  pressure and loads at the same span fractions. The automatic inviscid
  mesh estimate does not apply. Check tip strips individually. V2 omits
  spanwise transport and crossflow transition. A converged result on a
  swept wing can still have large errors. The panel trust score does
  not bound the error in transition or profile drag. See the
  [coupling equations and limits](../theory/viscous_coupling.md#strip-displacement-feedback).

`panel_backend="auto"` keeps the CPU for V2, because the strip layers and
the field updates run on the host in float64. An explicit global `gpu`
device setting (`ventorum.gpu.set_device("gpu")`) runs the panel responses
on the device, and `panel_backend="gpu"` does too.
`details["dispatch"]["reason"]` states the device and why. Allow extra
memory for a dense response matrix.
Its row count and column count each equal the sum of the body and viscous
wake panel counts.

## Choose the backend and device

Ventorum-3DP supports multiple execution backends via `panel_backend`:

* `"auto"` (default): uses the GPU when the workload exceeds tuned or default thresholds; otherwise uses the CPU. On the CPU, it chooses compiled Numba kernels if installed, or pure NumPy reference kernels. In a full tune, the tuner can choose Tenuon kernels instead of Numba after its parity check.
* `"numba"`: compiled CPU kernels with multi-threading.
* `"tenuon"`: optional Tenuon CPU kernels. Needs the `tenuon` extra and a passed parity check; see [Force a kernel backend](how_to_backends).
* `"numpy"`: pure NumPy reference CPU kernels.
* `"gpu"`: GPU execution with the influence kernels of the selected GPU kernel backend (NVIDIA Warp, PyTorch or Tenuon, see [Run solves on the GPU](how_to_gpu)) and PyTorch or Tenuon DenseLU linear algebra.

The GPU path uses the Tenuon kernels only after a manual selection (`gpu.set_kernel_backend("tenuon")` or `VENTORUM_GPU_KERNELS=tenuon`); a tuned Tenuon choice of the machine profile does not switch it. The dense solve then uses Tenuon `DenseLU`: a float64 GPU system with 256 rows or more uses the mixed-precision mode (a float32 factor with iterative refinement in float64), while smaller float64 systems and float32 systems use the plain Tenuon LU. `details["dispatch"]["backends"]["solve"]` names the dense solver that ran: `"tenuon_mixed"` with the keys `refinement_steps` (the largest refinement iteration count of the call) and `refinement_fallback` (true when Tenuon fell back to the float64 LU) in the same `backends` dict, `"tenuon"` for the plain Tenuon LU, or `"torch"` when Tenuon did not solve the system.

:::{include} ../_measured.inc
:start-after: <!-- tenuon-mixed-solve:start -->
:end-before: <!-- tenuon-mixed-solve:end -->
:::

```python
from ventorum import gpu

# Select the CPU backend explicitly
settings_cpu = SolverSettings(
    solver_type="panel3d",
    n_panels=6,
    n_chord=6,
    panel_backend="numpy",
)
res_cpu = vt.analyze(aircraft, condition=cond_free, settings=settings_cpu)

# GPU acceleration (if supported hardware and packages are available)
if gpu.available():
    settings_gpu = SolverSettings(
        solver_type="panel3d",
        n_panels=6,
        n_chord=6,
        panel_backend="gpu",
    )
    res_gpu = vt.analyze(aircraft, condition=cond_free, settings=settings_gpu)
    print(f"GPU device: {res_gpu.details['dispatch']['device']}")
```

On the GPU, the influence matrices are assembled in `float64`, because the on-plane self terms need `float64` coordinates. The factorization, the solve and the post-processing then run in the solve precision (`float32` by default).

In `float32` the solver also checks the unit solutions against the `float64` system. After the solve it multiplies the `float64` doublet matrices of the assembly by the solution, one block of rows at a time, and computes `||b - A64 x|| / ||b||` for each unit onset. `res_gpu.details["dispatch"]["float64_relative_residuals"]` gives these values, with the onset index as the key (0 to 5 for u, v, w, p, q, r). During the solve call the assembly keeps its `float64` blocks for this check when they fit in the device memory that the memory estimate leaves free (up to `8 N^2` bytes, at most 512 MiB); the solver gives this memory back before a memory check that does not fit and at the end of the call, so a cached solver holds none of it after the call. Then the check costs one matrix product per system. Otherwise it costs about one more pass of the doublet kernel per system and no more matrix memory. The dict is empty for a `float64` or CPU solve. A value above 1e-4 (or a value that is not finite) gives a trust warning (no penalty): the `float32` solution is then less accurate than normal. Check the mesh for thin or nearly coincident panels; a `float64` solve of the same case gives a reference.

The GPU device and the solve precision are global choices of `ventorum.gpu`. Read them with `gpu.get_device()` and `gpu.get_precision()` (after `from ventorum import gpu`), and set them with `gpu.set_device(...)` and `gpu.set_precision(...)` (for example `"float64"` when you compare with the CPU to round-off). See [Run solves on the GPU](how_to_gpu) for the device selection rules.

```python
print(f"GPU device setting: {gpu.get_device()}")
print(f"GPU solve precision: {gpu.get_precision()}")
```

## Solver settings reference

The panel solver accepts the following knobs in `SolverSettings`:

* `n_chord`: chordwise panel count per surface (default: 40 when None). Use at least 2 panels per side of the section.
* `n_panels`: spanwise panel count per semi-span (default: 80).
* `panel_chord_spacing`: `"cosine"` (default, clustered at leading and trailing edges) or `"uniform"`.
* `panel_kutta` selects `"morino"` (default, linear potential jump) or `"pressure"` (equal pressure for the edge-reconstructed trailing-edge velocity). With `"morino"` there is no Kutta iteration. The linear solve sets `result.converged` to True and `result.iterations` to zero. The largest remaining $|\Delta C_p|$ between the upper and lower trailing-edge panels is `result.details["panel_result"].kutta_residual`, also in `result.residual_history[0]`.
* `panel_backend`: `"auto"` (default), `"numba"`, `"tenuon"`, `"numpy"`, or `"gpu"`.
* `panel_ground_solver`: `"auto"` (default), `"direct"`, or `"krylov"`. Reuses an anchor LU factorization with GMRES for CPU ground sweeps with Morino Kutta. Free air, GPU backends, and pressure Kutta use direct LU solves.
* `panel_cache`: `True` (default) or `False`. Caches mesh, mesh check, and factorized solvers in memory. Free the cache with `ventorum.panel3d.clear_cache()`.
* `panel_wake_length`: wake length [m] (default: 50 times the largest streamwise chord).
  Use at least two spans of the main surface.
  A shorter wake can give too little lift and induced drag. It gives a
  trust note without a score penalty. The solver refuses a length below
  half a span. A user value of `b_ref` does not change these limits.
* `panel_estimate_mesh_error`: `False` (default) or `True`. Runs a directional mesh convergence study (three levels each in chordwise and spanwise directions) and attaches Richardson error estimates to the trust score.

```python
# Custom settings with pressure Kutta and direct ground solver
custom_settings = SolverSettings(
    solver_type="panel3d",
    n_panels=6,
    n_chord=6,
    panel_kutta="pressure",
    panel_ground_solver="direct",
    panel_cache=True,
    panel_estimate_mesh_error=False,
)
res_custom = vt.analyze(aircraft, condition=cond_free, settings=custom_settings)
print(f"Kutta condition: {res_custom.details['panel']['kutta']}")
```

### Check a pressure Kutta result

Use a closed trailing edge. Read `panel = result.details["panel_result"]`.
The value `panel.kutta_residual` is the largest absolute pressure coefficient
jump with the reconstructed velocity. The returned pressures and loads use
this velocity. The value `panel.kutta_panel_residual` gives the jump from
the ordinary panel gradients at the same wake strengths. This second jump
can remain large near a tip. Check both values and the wake strengths on
a finer mesh.

For comparisons, `mesh_lifting_surface(..., trailing_edge="base")` can
retain a solid base. If the panels have separate corners, `PanelSolver`
uses ordinary panel gradients for all strips and all conditions on the
mesh. The two pressure jumps then agree. A closed pressure jump does
not remove the singular flow at the base corners.

Read `panel.trust_note` before you use the loads. A nonempty
`panel.reverse_flow_strips` lists strips with reverse flow or stagnation
on at least one side. The indices start at zero in the full wake and
include the mirror strips of a half mesh. The solver keeps the closed
solution and lowers its trust rating by one level if possible.
The positive speed root on the reconstructed side does not guarantee
outflow on the other side. In a viscous sweep the ordinary pressure
diagnostic stays in the result notes. Reverse flow still gives a warning.

For a single condition, a failure to close the pressure jump raises
`ValidityError`. For two or more conditions, `PanelSolver.solve_conditions`
keeps the original order. Check `panel.kutta_error` on each result. If it
contains a message, the solver refused that condition. Its
`kutta_converged` is False and its loads and panel distributions are NaN.
Exclude that entry from plots and averages. Other conditions remain
available. Input errors and ground strikes still raise exceptions.

## Memory limits and configuration budget

Dense influence matrices require storage proportional to $N^2$ and factorization effort proportional to $N^3$, where $N$ is the total panel count.

To manage memory during large sweeps and repeated runs:
* **Host factor budget:** 25 % of physical system memory.
* **Device factor budget:** 50 % of free GPU memory plus device factors currently held.
* **Configuration limit:** the solver retains at most 256 configurations (free air and ground orientations). The limit applies at the start of each solve call, evicting the least recently used configurations.
* **Factor release:** Morino LU factors are dropped once unit onset solutions are computed, unless retained as a CPU Krylov anchor.

The dispatch dictionary records dropped factors in `dispatch["factors_dropped"]` and evicted configurations in `dispatch["configurations_evicted"]`.

## Control surfaces and edge ramp

Define control surfaces on a `LiftingSurface` using `ControlSurface`. Plain flaps deflect the camber and skin aft of the hinge line.

Deflected controls use `"transition"` side edges by default. The deflection ramps linearly over a spanwise transition width of `CONTROL_TRANSITION = 0.2` local chords centred on the control boundary.

A sharp open gap creates a fluid window between the upper and lower surfaces with a singular potential difference and strong side-edge vortex shedding. This causes the strip circulation next to the gap to drop as the mesh is refined. The sealed transition ramp eliminates this singularity and converges smoothly with spanwise refinement.

```python
from ventorum.core.datatypes import ControlSurface

# Define a wing with a 10 deg trailing-edge plain flap
flap = ControlSurface(
    name="flap",
    eta_start=0.2,
    eta_end=0.7,
    hinge_x_c=0.75,
    deflection=np.radians(10.0),
    symmetric=True,
)

wing_flapped = LiftingSurface(
    name="FlappedWing",
    semi_span=4.0,
    sections=[
        WingSection(y_frac=0.0, chord=1.0, shape="0012"),
        WingSection(y_frac=1.0, chord=1.0, shape="0012"),
    ],
    controls=[flap],
    is_symmetric=True,
)
aircraft_flapped = Aircraft(name="FlappedAircraft", surfaces=[wing_flapped])

res_flap = vt.analyze(aircraft_flapped, condition=cond_free, settings=settings)
print(f"Flapped wing CL: {res_flap.totals.CL:.4f}")
```

## References

* Morino, L. and Kuo, C. C., 1974, Subsonic potential aerodynamics for complex configurations: A general theory, AIAA Journal, Vol. 12, No. 2, pp. 191-197.
* Hess, J. L. and Smith, A. M. O., 1967, Calculation of potential flow about arbitrary bodies, Progress in Aeronautical Sciences, Vol. 8, pp. 1-138.
* Katz, J. and Plotkin, A., 2001, Low-Speed Aerodynamics, 2nd ed., Cambridge University Press.
* Wieselsberger, C., 1921, Ueber den Fluegelwiderstand in der Naehe des Bodens, Zeitschrift fuer Flugtechnik und Motorluftschiffahrt, Vol. 12, No. 10.
