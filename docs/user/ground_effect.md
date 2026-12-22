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
- `GroundEffectSweep` runs grids of heights, angles of attack and bank angles. It uses one chordwise mesh for all cases. `compute_stability_derivatives()` gives the pitch and height aerodynamic centres and the Irodov margin `(x_alpha - x_h)/c`. Set `ref_point` to the centre of gravity. Check `warnings` when the height step exceeds 0.1 of the smallest clearance (see `h_step_over_clearance`).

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

## Thin-wing ground lift

The thin solvers (vortex lattice and lifting lines) model the wing as a sheet
without thickness. At small clearance they over-predict the ground lift gain
of real thick sections: the flow speeds up in the gap below the lower
surface, so a thick section loses lift that a sheet does not. Published 2D
results give this thickness reduction at all heights in ground effect
(S. Tomotika, Z. Hasimoto and K. Urano, 1951; C. Coulliette and A. Plotkin,
1996). The script `validation/panel3d_ground_spread.py` measures the ground
increment of the 3D panel method and of the vortex lattice on rectangular
NACA 0012 wings at aspect ratio 4 and 8. It gives both height definitions:
(a) the same minimum clearance (the definition of the trust score), for
which the chord line (mid-surface) of the thick panel wing sits higher than
the lattice sheet, and (b) the same chord-line height, with the panel chord
line at the height of the lattice sheet. Part of the difference under (a)
comes from the height definition, because the thick wing's mid-surface sits
higher.

:::{include} ../_measured.inc
:start-after: <!-- ground-spread:start -->
:end-before: <!-- ground-spread:end -->
:::

Below h_min/c_max = 0.3 the ground-proximity warning of the thin solvers
adds the sentence "At low lift, a real thick section gains less lift here,
or loses lift." The 3D panel method includes section thickness; its ground
warnings are separate.

For a thin lattice, thickness-induced suction and three-dimensional viscous
flow are not resolved. Small gaps reduce trust. Use the
[3D panel method](how_to_panel3d.md) to include section thickness, and read
its separate convergence and validity notes. For the thin-wing bank
derivative, `Cl_phi < 0` is restoring.

## References

- S. Tomotika, Z. Hasimoto and K. Urano, [The forces acting on an aerofoil of approximate Joukowski type in a stream bounded by a plane wall](https://doi.org/10.1093/qjmam/4.3.289), *Quarterly Journal of Mechanics and Applied Mathematics* 4, 1951, pp. 289-307.
- C. Coulliette and A. Plotkin, [Aerofoil ground effect revisited](https://www.cambridge.org/core/journals/aeronautical-journal/article/abs/aerofoil-ground-effectrevisited/561E5C4DD13ED87435EF7B438859EE20), *The Aeronautical Journal* 100, 1996.
