# Ground effect

```python
from ventorum.ground_effect import analyze_ground_effect

res = analyze_ground_effect(wing, h=0.6, alpha_deg=4.0, phi_deg=2.0, height_ref="te")
print(res.CL, res.CDi, res.Cl, res.h_min_over_c)
```

- The ground is flat and rigid. The method of images makes the velocity normal to the ground zero. The wake leaves the trailing edge parallel to the ground.
- Read `res.totals` for the same integrated results as `res.solver_result.totals`. This read-only property gives `Cl` and `Cn` in body axes. The fields `res.Cl` and `res.Cn` use stability axes.
- Contact with the ground raises `GroundStrikeError`. The lifting-line solvers raise `ValidityError` below h_min/c = 1. Both are subclasses of `ValueError`.
- The validity check and the trust score divide the smallest clearance by the largest physical chord. The result stores this ratio in `h_min_over_c`. The ratio `h_over_c` uses the specified height and the reference chord. A change to the reference chord does not change the clearance limit.
- `GroundEffectSweep` runs grids of heights, angles of attack and bank angles. It uses one chordwise mesh for all cases. `compute_stability_derivatives()` gives the pitch and height aerodynamic centres and the Irodov margin `(x_alpha - x_h)/c`. Set `ref_point` to the centre of gravity. Check `warnings` when the height step exceeds 0.1 of the smallest clearance (see `h_step_over_clearance`). With a lifting line, `warnings` rates `Cm_h`, `x_h` and the margin UNRELIABLE: use the vortex lattice (see [Lifting lines: the missing shift of the lift](../theory/ground_effect.md#lifting-lines-the-missing-shift-of-the-lift)).

The `note` summarises the grid at the bank angle nearest zero. That angle
can be nonzero. The counts can include different points for each sign.
At each point, `F` gives the local lift slope with height at constant
`Cm`. The moment can differ from zero. Use the zero-moment interpretation
only at verified trim with `Cm = 0`.
The summary excludes a point if the centre or a neighbour used for a
difference has a missing or unconverged solution or nonfinite CL or Cm.
This filter applies only to the summary. Check the solver flags before
you use the derivative arrays.

At verified level trim, use [`height_derivatives`](how_to_height_derivatives.md)
to get the four local partials `CL_alpha`, `CL_h`, `Cm_alpha` and `Cm_h`.
Keep the speed and controls fixed. Apply the
[static checks at trim](../theory/ground_effect.md#static-checks-at-trim)
to those values. A positive margin alone cannot establish pitch stability or damping.

## Sweep order

Give `heights` [m] and `alphas_deg` [deg] in strictly increasing or strictly
decreasing order. You can choose the direction of each axis independently.
The sweep keeps the input order in the result grids and in `result_at`.
The stability derivatives use differences between adjacent grid points.
If either axis changes direction or repeats a value, the sweep raises
`InputError` before it solves any case. A single value on either axis is
valid. The order of the bank angles `phis_deg` [deg] is unrestricted.

## Height and ground contact

By default, `height_ref="ref"` sets the height `h` [m] of the moment
reference point. Use `"min"` to set the smallest clearance. Use `"qc"` for
the root quarter chord or `"te"` for the root trailing edge of the main
surface. Ventorum selects the surface with the largest planform area
projected onto the x-y plane, including its mirror copies. For `"qc"` and
`"te"`, the height point moves with a root flap if it lies aft of the
effective hinge.

With `height_ref="te"`, a banked wingtip or a lower tail can still strike
the ground at a positive `h`. Check `res.h_min` [m] for the smallest
clearance. Setting `compute_strike_limit=False` skips only the search for
the bank angle at first contact. A single analysis still raises
`GroundStrikeError`. A sweep still refuses the affected case and sets
`is_strike`.

Both `analyze_ground_effect` and `GroundEffectSweep` raise `ValidityError`
for `solver="panel3d"`. For the [3D panel method](how_to_panel3d.md), use
`vt.analyze(wing, condition=vt.FlightCondition(h=h), solver="panel3d")`.
Here `h` [m] is the height of the moment reference point.

## Mesh selection and refused cases

With `n_chord=None`, the vortex lattice selects its chordwise count from the
smallest ground gap. A ground-effect sweep uses one count for all cases, set
by the most demanding clearance. Angle-of-attack sweeps and the stability
tools also keep a common chordwise mesh, so a mesh change does not enter a
finite-difference derivative.

Ground-strike and refused cases in a sweep have NaN coefficients and the
flags `is_strike` or `refused`. The `errors` field explains each failure.
Import `GroundStrikeError` and `ValidityError` from `ventorum` or
`ventorum.core.errors`. Catch `ventorum.VentorumError` to handle both errors
and `ventorum.InputError` in the same handler.

The bank strike search stops at `ventorum.ground_effect.solver.MAX_BANK_DEG`. If it finds
no contact up to that limit, `strike_limit_found` is False; the reported limit
is not a measured contact angle.

For a thin lattice, thickness-induced suction and three-dimensional viscous
flow are not resolved. Small gaps reduce trust. Use the
[3D panel method](how_to_panel3d.md) to include section thickness, and read
its separate convergence and validity notes. At low lift, a thick wing needs
the results of both solvers (see
[Rating of a thick wing at low lift](#rating-of-a-thick-wing-at-low-lift)). For
the thin-wing bank derivative, `Cl_phi < 0` is restoring.

## Section thickness near the ground

The vortex lattice models the wing as a sheet without thickness. The unsteady
lattice and the viscous coupling with free-air section polars use the same
sheet. Near the ground, section thickness adds speed in the gap and lowers the
pressure on the lower surface. A sheet does not show this effect. At small
clearance and low lift coefficient, the vortex lattice therefore gives too much
ground lift gain for a thick section. A real wing can then have less lift than
in free air (Paulson and Kjelgaard, 1982). The effect decreases when the lift
coefficient increases. Two-dimensional theory also gives less ground lift for a
thicker section (Tomotika, Hasimoto and Urano, 1951; Coulliette and Plotkin,
1996).

Below h_min/c_max = 0.3 the warning of the vortex lattice says: "At low lift, a
real thick section gains less lift here, or loses lift." When the wing is thick
and its lift is low, a note with the values of the case replaces this sentence,
and the rating is lower (see
[Rating of a thick wing at low lift](#rating-of-a-thick-wing-at-low-lift)). The
lifting lines do not reach this clearance. The linear and nonlinear solvers
refuse a height below h_min/c = 1, and the Fourier solver has no ground effect.

The script `validation/panel3d_ground_spread.py` compares the vortex lattice
with the 3D panel method, which includes the section thickness. The ground lift
gain is the CL near the ground minus the CL in free air. The table gives the
difference of the 3D panel gain from the lattice gain, in per cent of the
lattice gain. Below -100 % the thick wing has less lift than in free air. The
script uses two definitions of the same height:

- Chord line: the trailing edges of the two chord lines have the same height.
  h/c is this height divided by the chord.
- Minimum clearance: the lowest points of the thick wing and of the sheet have
  the same height. h/c is the ratio h_min/c_max of the trust score.

:::{include} ../_measured.inc
:start-after: <!-- ground-spread:start -->
:end-before: <!-- ground-spread:end -->
:::

Both solvers are inviscid. The table compares two models. It does not compare a
model with a measurement. Neither solver gives the true lift near the ground.
NASA tested an unswept wing with a NACA 0018 section, configuration I-A
(Kjelgaard and Paulson, 1981; Paulson and Kjelgaard, 1982). At low angle of
attack and small clearance, the measured lift is between the results of the two
solvers. The vortex lattice misses the lift loss. The inviscid 3D panel method
overstates it. Neither solver models the viscous flow in the gap. The tested
model also had a centre body and vortex generators. The two solutions do not
include them.

To add the 2D thickness and viscous effects of the gap to the lattice, use the
[viscous coupling](../theory/viscous_alpha_correction.md) with section polars at
the strip height. Its warning near the ground gives the limit of that method.

The coupling with the lifting line (`solve_viscous(..., model="llt")`) also reads
such polars, from h_min/c = 1. Each coupling counts the 2D ground effect once:
the polar replaces the 2D ground effect that the wing model already has. With a
free-air polar, the wing model gives the ground effect alone. For the equations
and the measured lift increments, see
[Section of the lifting line in ground effect](../theory/viscous_alpha_correction.md#section-of-the-lifting-line-in-ground-effect).

Use polars of a ground height with a coupling, and give it the polar table with
the height axis, or a source with ground support. The coupling reads them at the
height of each strip.

One polar with the field `h_over_c` (for example from
`PolarTable.at(..., h_over_c=...)`) holds the 2D ground effect of this one height.
The coupling takes the ground effect of a thin section at this height out of it,
and the images of the wing give that of each strip. You can thus use such a polar
at other heights, in free air, and on a fin or a winglet. The effects of the
thickness and of the viscosity stay those of the height of the polar, and the
result has a note. They are large for a thick section when the polar or the wing
is lower than one chord (see the last table of
[Viscous coupling](../theory/viscous_alpha_correction.md)). Use a table with a
height axis there. The coupling with the 3D panel method (`model="panel3d"`) has
the thickness in its wing model, so there only the viscous effects stay those of
the height of the polar.

A polar in a wing section has one fixed height. Without a coupling, the vortex
lattice counts the 2D ground effect of such a polar twice, because it takes the
lift slope from it. The two lifting lines count it once: they take the image of
the section out, at the height of the polar (see
[Section polars of a ground height](../theory/numerical_lifting_line.md#section-polars-of-a-ground-height)).
The images of the wing then give the 2D ground effect at the height of each
strip. With the section point at the quarter chord (`section_point="quarter_chord"`,
and `"auto"` on a surface without sweep), only the loss of speed is at the height
of the strip. The upwash of the 2D ground effect then stays that of the height of
the polar. The effects of the thickness and the viscosity stay those of the height
of the polar. Follow these rules:

- Give a polar its circulation lift (`Cl_circulation_data`). The 2D solver of
  Ventorum gives it.
- Give the lifting lines a polar that was made at one chord or higher.
- Do not use a polar of a ground height in free air without a viscous coupling.
  The solvers then read it as a polar of free air, and the lift has the 2D ground
  effect of the polar.

The vortex lattice and the nonlinear lifting line give a warning that names the
number of such strips and the two alternatives: free-air section polars, or the
viscous coupling. The linear lifting line gives a warning in three cases: the
circulation lift of the polar does not rise with the angle of attack (the strips
then carry no lift), the polar has no circulation lift (the 2D ground effect then
counts twice), or its height is too far from the height of the strip. The limit is
on the difference of $1/h^2$, because the ground effect is about proportional to it
(see
[Section polars of a ground height](../theory/numerical_lifting_line.md#section-polars-of-a-ground-height)).
The solvers find these polars by `TabulatedAirfoil.h_over_c`. When you make a
polar of a ground height yourself, set this field.

### Rating of a thick wing at low lift

The trust score has a rule for this case. It applies to the vortex lattice and
to the 3D panel method: steady solves, sweeps, batches, unsteady runs and GPU
solves. The rule of the 3D panel method starts at a larger height, and its rating
very near the ground is lower. The result gets the note "Thick wing near the
ground at low lift". The note tells you if the lift is too high or too low. Then
do these steps:

1. Solve the case with the other solver too. Use the same geometry, angle of
   attack and height.
2. Take the lift between the two results.

The rule needs these three conditions:

:::{include} ../_measured.inc
:start-after: <!-- thick-wing-rule:start -->
:end-before: <!-- thick-wing-rule:end -->
:::

Definitions of the values:

- h_min is the smallest clearance of the configuration: of the lattice sheet, of
  the skin of the 3D panel mesh, or of a body. c_max is the largest physical
  chord. This is the ratio of the ground proximity rule.
- $C_L$ is the lift of the result on the projected area of the main wing. A
  user value of `S_ref` does not change the rule. The note calls it "wing CL".
- $AR$ is the aspect ratio of the main wing and $\Lambda$ its mean
  quarter-chord sweep.
- $\bar c$ is the mean chord of the main wing. $\bar h$ is the mean over its
  span of the smallest clearance of each strip.
- The thickness comes from the section shape or from a NACA designation in the
  name of the section airfoil. The 3D panel method uses NACA 0012 for a section
  without a shape. The rule does not apply to a lattice wing whose thickness is
  not known. The general warning stays.

A low tail or a body can set h_min while the wing is higher. The mean clearance
of the main wing then gives a smaller limit. The limit is zero when $\bar h$ is
$\bar c$ or more, so the rule does not apply to a high wing with a part near the
ground. A low wing tip in a banked attitude also sets h_min but not the limit.

The table gives the lift coefficient at which the effect of the thickness is 5 %
of the lift. The script `validation/thick_wing_ground.py` measures it. The effect
is the ground lift gain of the lattice minus the gain of the 3D panel method, at
the same position above the ground. The difference of the two solvers in free air
is thus not a part of it.

:::{include} ../_measured.inc
:start-after: <!-- thick-wing-limits:start -->
:end-before: <!-- thick-wing-limits:end -->
:::

With a viscous coupling, the polars decide:

- Section polars at the strip height hold the 2D thickness and viscous effects of
  the gap. The rule does not apply when they cover the main wing. The ground
  warning gives the limits of the coupling.
- Free-air section polars do not hold these effects. The rule stays.
- The strip boundary layers on the 3D panels (V2) are at the height of the wing,
  but the pressure comes from the panel solve. The rule stays.
- An unsteady run of the lattice with section polars starts from the rating of its
  steady mean state without the coupling. The thick-wing rule and the ground
  warning are those of the coupled steady state: section polars at the strip height
  on the main wing remove the rule, and free-air section polars do not.

A viscous coupling does not remove the error of the 3D panel method, and it has
the same height limits and ratings. Two effects of the boundary layer change the
lift. It lowers the lift from the angle of attack and the camber. It also weakens
the suction of the thickness in the gap, which raises the lift. The sum depends on
the case:

- Without a positive lift from the angle of attack and the camber, both effects
  raise the lift. The error is then smaller.
- At a small positive lift the two effects compete. The lift can rise towards the
  result of the vortex lattice. A boundary layer that is turbulent from the
  leading edge on can do this. The lift can also fall.
- At a higher lift the first effect is the larger one. The lift falls, away from
  the result of the vortex lattice.

The rule is a cap. It is not calibrated against measurements, and the loads do
not change. The band `uncertainty_CL` of the trust score is a heuristic value. The
effect of the thickness does not go to zero with the lift, so the band of a result
with this rule is not smaller than an estimate of the effect:

$$\Delta C_L = 0.05\,C_{L,\mathrm{lim}} + r\,(C_{L,\mathrm{lim}} - C_L),
\qquad r = \frac{t/2}{\bar h - t/2}$$

$C_{L,\mathrm{lim}}$ is the limit of the lift coefficient and $t$ the mean
thickness [m]. $\bar h$ [m] is the mean clearance of the lattice sheet. The lift of
the 3D panel method already contains the effect. Its slope is $r/(1 + r)$, and its
mean clearance of the skin is $\bar h - t/2$. The text below the table tells you how
often the band covers the measured effect. The estimate is usually too large. The
difference between the lifts of the two solvers is a better measure of the error.

## References

- J. W. Paulson, Jr. and S. O. Kjelgaard, [An experimental and theoretical investigation of thick wings at various sweep angles in and out of ground effect](https://ntrs.nasa.gov/citations/19830001746), NASA TP-2068, 1982.
- S. O. Kjelgaard and J. W. Paulson, Jr., [Effect of sweep and aspect ratio on the longitudinal aerodynamics of a spanloader wing in and out of ground effect](https://ntrs.nasa.gov/citations/19810023576), NASA TM-80199, 1981.
- S. Tomotika, Z. Hasimoto and K. Urano, [The forces acting on an aerofoil of approximate Joukowski type in a stream bounded by a plane wall](https://doi.org/10.1093/qjmam/4.3.289), *Quarterly Journal of Mechanics and Applied Mathematics* 4, 1951, pp. 289-307.
- C. Coulliette and A. Plotkin, [Aerofoil ground effect revisited](https://www.cambridge.org/core/journals/aeronautical-journal/article/abs/aerofoil-ground-effectrevisited/561E5C4DD13ED87435EF7B438859EE20), *The Aeronautical Journal* 100, 1996, pp. 65-74.
