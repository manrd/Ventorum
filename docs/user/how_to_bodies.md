# Add a slender body to a wing and tail

Use `vlm`, `linear` or `nonlinear` in free air or above flat ground. Keep the wing continuous
to the symmetry plane. A gap at the fuselage would put free vortex ends
at the wing roots.

## Define the sections

Give the local nose-to-tail stations, full widths and full heights in m.
The body has elliptic sections. A zero width and height at each end
close the body. A first station with a size is a solid front face, and a
last station with a size is an open end.

```python
import numpy as np
import ventorum as vt
from ventorum.bodies import SlenderBody

wing = vt.LiftingSurface(name="Wing", semi_span=5.0)
tail = vt.LiftingSurface(
    name="Tail", semi_span=2.0, position=np.array([4.0, 0.0, 0.7]),
    sections=[vt.WingSection(y_frac=eta, chord=0.7) for eta in (0.0, 1.0)],
)
body = SlenderBody(
    name="Fuselage", x=[-2.5, 0.0, 3.0, 5.8],
    width=[0.0, 0.8, 0.8, 0.0], height=[0.0, 1.0, 1.0, 0.0],
)
aircraft = vt.Aircraft(surfaces=[wing, tail], bodies=[body],
                       ref_point=[0.5, 0.0, 0.0])
result = vt.analyze(aircraft, alpha_deg=4.0, solver="vlm")
for part, alone, field in zip(aircraft.bodies, result.details["body_loads"],
                              result.details["body_induced_loads"]):
    print(part.name, alone.CL, alone.CY, alone.Cm, alone.Cn)
    print(part.name, field.CL, field.Cm)
print(result.totals.Cm, result.totals.trust.warnings)
print(result.details["notes"])
```

Set `position` in m and `roll`, `pitch` and `yaw` in rad to place a body.
Use `centerline_z` for section centre offsets in m. For twin floats, add
both the original and its `mirrored()` copy. Only the lifting surfaces
set the automatic reference area, span and chord.

## Check which surfaces receive body wash

The [C-light model](../theory/bodies.md) keeps the lift over the fuselage
on the continuous surface. A surface that passes through a body section
already carries this lift. The solver excludes the whole surface from
direct body wash, including its exposed strips.

Check `result.details["notes"]` for the names of the surfaces that
receive body wash. The solver uses the geometry to select them. The
main wing has the largest projected area. Its joined surfaces stay
part of the wing. A separate surface receives wash only if its entire
leading edge is aft of the main wing root trailing edge and it clears
the interior of every body.

| Configuration | How the rule applies |
| --- | --- |
| Canard | A forward surface receives no body wash. |
| T-tail | The horizontal tail above the body receives wash. |
| V-tail | A V-tail that crosses the body receives no wash. Separate panels clear of the body can receive wash. |
| Fin | A fin that starts at the skin and extends above it receives wash. A fin that starts inside the body does not. |
| Short-coupled tail | If any part of the leading edge overlaps the main wing root in x, the tail receives no wash. |
| Tandem wings | The aft wing can receive wash if the forward wing is the main wing and the aft wing meets both geometric conditions. |

For a gapped tail, give each exposed half as a separate surface.
Near the body, refine the spanwise mesh until the change in tail lift
with the body is stable. A coarse mesh can give the wrong sign.

## Read the loads

The totals contain two loads of each body. `result.details` has both, in
input order:

- `body_loads`: the body alone in the stream, with its ground image in
  ground effect. The solver uses the Munk moment with Multhopp's
  elliptic-section weighting and the finite-length factors of the ellipsoid
  with the length, the largest width and the largest height of the body.
  In free air a closed, straight body in uniform flow can have a
  moment with zero net lift and side force. A body with an open end, or with
  `separation_x`, has both forces: the slender-body force of the section at
  this station, without a finite-length factor. Its moment is the couple
  about the middle of the body, with the factors, plus the moment of this
  force about the reference point
  (see [open ends](../theory/bodies.md#open-ends)).
- `body_induced_loads`: the load of the body in the field of the lifting
  surfaces. The upwash ahead of the wing and the downwash behind it change
  the incidence of the nose and of the tail, and the pressure field of the
  wing acts on the volume of the body. A surface that crosses the body
  changes only `Cm`: its strips in the body already carry the lift of the
  body. A surface that clears the body, such as a T-tail or a wing above the
  body, also gives a force along the lift direction. This force is a part of
  `CL`, and it is negative for a surface with positive lift above or below
  the body. A fin or a pylon that holds the surface and passes through the
  body does not change this. Twin fins with their roots in the body beside
  its axis also give a force, because their strips do not span the body
  between them. If an end of the body is inside the chord of a surface, the
  body gets the part of the force that belongs to the chord outside the body.

Each entry is a `BodyLoads` record. Its `force` [N] and `moment` [N m] use
geometry axes. The moment is about the solver reference point. The
coefficients use the same axes and reference values as the totals. Positive
`Cm` is nose up. Positive `Cn` is nose right. The change in tail lift
appears in the surface results.

The load in the field of the surfaces is always on. It changes the neutral
point, the trim and all derivatives of `Cm`, because all of them use the
totals. `python examples/16_wing_body.py` prints both loads of a fuselage
with a wing and a tail:

:::{include} ../_measured.inc
:start-after: <!-- wing-body-example:start -->
:end-before: <!-- wing-body-example:end -->
:::

The [theory page](../theory/bodies.md#load-of-the-body-in-the-field-of-the-surfaces)
gives the model and its comparison with a panel model of the wing-body
junction.

Use `analyze_sweep` for several angles. With `solve_batch`, first call
the solver's `build` method with the aircraft. It takes a copy of the
bodies. Build again after a geometry change. The low-level mesh builder
`build_lattice` makes only the lifting surfaces.

## Check ground clearance and image loads

Set `FlightCondition.h` to the height of the moment reference point
in m. For other height conventions use `analyze_ground_effect`.
This example uses the aircraft above.

```python
from ventorum.ground_effect import analyze_ground_effect

near = analyze_ground_effect(aircraft, h=1.5, alpha_deg=4.0,
                             phi_deg=2.0, height_ref="ref", solver="vlm")
print(near.h_min, near.h_tip_left, near.h_tip_right)
print(near.phi_strike_limit)
for load in near.solver_result.details["body_loads"]:
    print(load.force, load.moment)
```

The minimum clearance includes each body skin. The tip heights still
refer to the main wing. Use `height_ref="min"` to specify the gap to
the lowest part. A belly, a float or a tail cone can touch first.
The strike check includes the part aft of `separation_x`.
Contact raises `GroundStrikeError`. A `GroundEffectSweep` marks that
case in `is_strike` and keeps the other cases. The lifting-line
clearance limit also uses the smallest gap.

The direct body load includes suction toward the ground and the
change in moment. The load in the field of the surfaces includes the
images of all vortices. An exposed tail also receives the reflected body
wash. Use `isolated_loads` only for the free-air contribution of the body
alone.
The [image model](../theory/bodies.md#slender-bodies-above-a-plane)
uses one reflection. It cannot resolve flow in a narrow gap. Check
clearance and mesh convergence before you use the result.

Hinge moments use the ground plane of the result. Both the section and
chordwise modes include the direct and reflected body wash on an exposed
tail. A surface that crosses a body receives no hinge wash. The image
uses the same one-reflection model and narrow-gap limits as the body
loads. See [Control surfaces](../theory/control_surfaces.md#hinge-moments).

`height_derivatives` uses the smaller of the surface probe clearance
and the exact body skin clearance for `h_min_m`. The height step is
`h_step` times this gap. Each change of attitude moves the lowest
point on the skin. The solver checks the skin against each new plane,
including when it checks the final surface mesh.

## Limits

- Use small angles and slender bodies. Check the warnings for body
  fineness and the ratio of radius to wing semi-span.
- The load in the field of the surfaces was compared with a panel model for
  a limited range of layouts. `result.totals.trust.warnings` gives this
  range, the error to expect, and each value of your case that is outside
  it, such as a low aspect ratio of the wing
  (see the [trust page](../theory/trust_score.md#slender-bodies-in-the-lattice-solvers)).
  Near the ground, the moment can be too small for a body that is mostly
  ahead of the wing.
- When you move a wing up through the crown of the body, `CL` falls in one
  step: the strips of a wing in the body carry the lift of the body, but a
  wing above the body pushes the body down. This step is a part of the
  model, not an error of the mesh. The
  [comparison](../theory/bodies.md#comparison-with-a-panel-model-of-the-junction)
  gives the size of the downward force.
- The load in the field of the surfaces changes a little, and not steadily,
  with the number of spanwise panels, because the skin of the body cuts the
  strips at other places. So `numerical_error_bars` can give no interval for
  `Cm`.
- Put the roots of a V-tail on the body axis. If the roots are apart and the
  inclination of the panels is below 60 deg, the lattice has a gap without
  lift in the body, and the body does not get the missing force.
- The side force, the rolling moment and the yawing moment of a body do not
  contain the field of the surfaces.
- Give a body an open end, or set `separation_x`, only where the flow leaves
  the body. The model does not predict this station. The end face has the
  pressure of the stream, so there is no base drag. The lift is too large if
  the end is directly behind a short nose, and too small behind a tail that
  becomes thinner toward the end.
- A first station with a size is a solid front face with attached flow
  behind it. A real flow separates at a sharp rim, and the model does not
  have this effect. See [blunt nose](../theory/bodies.md#blunt-nose).
- The body is inviscid. The model does not predict afterbody separation,
  apply body wash to the wing or add an induced drag term for the body.
  The tail circulation can change the induced drag. Span efficiency
  `e` uses the lift of the surfaces only, including the effect of wash.
  Compute
  [parasite drag](../theory/parasite_drag.md) separately.
- Fourier, viscous and unsteady analyses raise `ValidityError` for aircraft
  with bodies. Agent tools report `invalid_method` for this error. The 3D
  panel method accepts bodies alone, bodies clear of every lifting
  surface, and one mid wing that crosses one body of revolution; see
  [Slender bodies](how_to_panel3d.md#slender-bodies). That page gives the
  body mesh count settings (`panel_body_n_rings` and `panel_body_n_circ`),
  the body trust rules (graded body mesh, blunt end, ground effect and
  incidence), the potential-flow limits note and the small wing-body gap
  note.
- The lattice solvers support bodies on the CPU and GPU in free air and in
  ground effect. Check `result.details["dispatch"]` for the selected device
  and precision. The GPU computes the body loads and wash, with their ground
  image terms, in double precision with either lattice kernel backend.
  In `float32` the lattice system is
  single precision. A lateral coefficient (`CY`, `Cl` or `Cn`) near a
  cancellation of large panel loads then has that round-off size.
  Compare it with a floor that scales with `CL`, or use `float64`.
- Use `gradients`, `gradient_vjp` or `check_gradients` for flight inputs
  and lifting-surface nodes, also in ground effect: the adjoint includes
  the derivatives of the body image terms. The flight inputs work for all
  outputs. The input `"nodes"` does not work for the outputs that contain
  the load of a body in the field of the surfaces: `"Cm"`, also `"CL"` if a
  surface clears a body, a fin crosses it beside its axis or an end of the
  body is inside the chord of a surface, and also `"Cl"` with `axes="wind"`
  in sideslip.
  These calls raise `GradientScopeError`, and the message names the outputs
  that work. Use central differences of the solver for the others. Keep the
  body geometry fixed. Check that
  a small node displacement keeps the same surfaces clear of the body.
  A change in the set of exposed tails can cause a jump in the loads.
  Other gradient input groups raise `GradientScopeError`.

Run `python examples/16_wing_body.py` to compare the same lifting
surfaces with and without the fuselage. Run
`python validation/body_field.py` to compare the load in the field of the
surfaces with the panel model.
