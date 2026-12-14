---
orphan: true
---

# Add a slender body to a wing and tail

Use `vlm`, `linear` or `nonlinear` in free air. Keep the wing continuous
to the symmetry plane. A gap at the fuselage would put free vortex ends
at the wing roots.

## Define the sections

Give the local nose-to-tail stations, full widths and full heights in m.
The body has elliptic sections. A zero width and height at each end
close the body.

```python
import numpy as np
import ventorum as vt
from ventorum.bodies import SlenderBody

wing = vt.LiftingSurface(name="Wing", semi_span=5.0)
tail = vt.LiftingSurface(
    name="Tail", semi_span=2.0, position=np.array([4.0, 0.0, 0.0]),
    sections=[vt.WingSection(y_frac=eta, chord=0.7) for eta in (0.0, 1.0)],
)
body = SlenderBody(
    name="Fuselage", x=[-2.5, 0.0, 3.0, 5.8],
    width=[0.0, 0.8, 0.8, 0.0], height=[0.0, 1.0, 1.0, 0.0],
)
aircraft = vt.Aircraft(surfaces=[wing, tail], bodies=[body],
                       ref_point=[0.5, 0.0, 0.0])
result = vt.analyze(aircraft, alpha_deg=4.0, solver="vlm")
for part, load in zip(aircraft.bodies, result.details["body_loads"]):
    print(part.name, load.CL, load.CY, load.Cm, load.Cn)
print(result.totals.Cm, result.totals.trust.warnings)
```

Set `position` in m and `roll`, `pitch` and `yaw` in rad to place a body.
Use `centerline_z` for section centre offsets in m. For twin floats, add
both the original and its `mirrored()` copy. Only the lifting surfaces
set the automatic reference area, span and chord.

## Read the loads

The [C-light model](../theory/bodies.md) keeps the lift over the fuselage
on the wing. The body changes the onset flow on exposed tail points.
The solver treats a separate surface as a tail when its entire leading
edge is aft of the main wing root trailing edge. A surface joined to the
main wing stays part of that wing. Surface names do not select the tail.

Each `BodyLoads` entry gives the direct contribution in input order.
Its `force` [N] and `moment` [N m] use geometry axes. The moment is about
the solver reference point. The coefficients use the same axes and
reference values as the totals. Positive `Cm` is nose up. Positive `Cn`
is nose right. A closed, straight body in uniform flow can have a moment
with zero net lift and side force. A finite base can give both forces.
The change in tail lift appears in the surface results.

Use `analyze_sweep` for several angles. With `solve_batch`, first call
the solver's `build` method with the aircraft. It takes a copy of the
bodies. Build again after a geometry change. The low-level mesh builder
`build_lattice` makes only the lifting surfaces.

## Limits

- Use small angles and slender bodies. Check the warnings for body
  fineness and the ratio of radius to wing semi-span.
- The body is inviscid. The model does not predict afterbody separation,
  apply body wash to the wing or add an induced drag term for the body.
  The tail circulation can change the induced drag. Compute
  [parasite drag](../theory/parasite_drag.md) separately.
- Use free air only. The lattice solvers reject ground effect with bodies.
  Fourier and 3D panel analyses do not support these bodies. Call
  `ventorum.bodies.check_body_support(aircraft, solver_type)` before
  selecting a solver to catch an unsupported method.
- Body cases run on the CPU. Check `result.details["dispatch"]` for the
  reason. Adjoint gradients raise `GradientScopeError`.

Run `python examples/16_wing_body.py` to compare the same lifting
surfaces with and without the fuselage.
