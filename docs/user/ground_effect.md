# Ground effect

```python
from ventorum.ground_effect import analyze_ground_effect

res = analyze_ground_effect(wing, h=0.6, alpha_deg=4.0, phi_deg=2.0, height_ref="te")
print(res.CL, res.CDi, res.Cl, res.h_min_over_c)
```

- The ground is flat and rigid. The method of images makes the velocity normal to the ground zero. The wake leaves the trailing edge parallel to the ground.
- `height_ref` sets the definition of h: `"ref"` (the moment reference point), `"min"` (the lowest edge point), `"qc"` or `"te"` (the root quarter-chord or trailing-edge point of the main surface).
- Contact with the ground raises `GroundStrikeError`. The lifting-line solvers raise `ValidityError` below h_min/c = 1. Both are subclasses of `ValueError`.
- `GroundEffectSweep` runs grids of heights, angles of attack and bank angles. It uses one chordwise mesh for all cases. `compute_stability_derivatives()` gives the pitch and height aerodynamic centres and the Irodov margin `(x_alpha - x_h)/c` (stable if larger than 0; R. D. Irodov 1970). The criterion applies when the moment reference point is the centre of gravity: give it as `ref_point`. The height derivatives are differences on the height grid: when the height step is more than 0.1 of the smallest clearance, the result has a warning in `warnings` (see `h_step_over_clearance`). For the margin of one flight state with a small step, use `height_derivatives`.
- `vt.analyze(..., condition=vt.FlightCondition(..., h=...))` uses the same convention: h is the height of the moment reference point.

## Mesh selection and refused cases

With `n_chord=None`, the vortex lattice selects its chordwise count from the
smallest ground gap. A ground-effect sweep uses one count for all cases, set
by the most demanding clearance. Angle-of-attack sweeps and the stability
tools also keep a common chordwise mesh, so a mesh change does not enter a
finite-difference derivative.

Ground-strike and refused cases in a sweep have NaN coefficients and the
flags `is_strike` or `refused`. The `errors` field explains each failure.
`GroundStrikeError` and `ValidityError` are available in `ventorum.core.errors`.
The bank strike search stops at `ventorum.ground_effect.solver.MAX_BANK_DEG`. If it finds
no contact up to that limit, `strike_limit_found` is False; the reported limit
is not a measured contact angle.

For a thin lattice, thickness-induced suction and three-dimensional viscous
flow are not resolved. Small gaps reduce trust. Use the
[3D panel method](how_to_panel3d.md) to include section thickness, and read
its separate convergence and validity notes. For the thin-wing bank
derivative, `Cl_phi < 0` is restoring.
