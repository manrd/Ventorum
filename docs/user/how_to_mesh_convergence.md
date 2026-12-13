---
orphan: true
---

# Check spanwise mesh convergence

Use `ventorum.run_mesh_convergence_study` to compare spanwise counts and
spacing schemes. The default target, `"both"`, checks lift `CL` and induced
drag `CDi`. A small error in these coefficients can hide a change in the
rolling moment at a winglet or a fin junction.

## Check a lateral load

Set a sideslip angle in radians. Select one target per study. The case of
each letter matters. Use `Cl` for roll and `CL` for lift.

```python
import numpy as np
import ventorum as vt

wing = vt.LiftingSurface(
    name="Wing",
    semi_span=3.0,
    dihedral=np.radians(8.0),
    sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.7)],
)
condition = vt.FlightCondition(alpha=np.radians(4.0), beta=np.radians(3.0))
study = vt.run_mesh_convergence_study(
    wing, condition, target_metric="Cl", tolerance_pct=0.5,
    panel_counts=(8, 12, 18, 27), ref_n_panels=40, spacing_schemes="auto",
)
print(study.scope)
for point in study.points:
    print(point.n_panels, point.lateral_value, point.error_lateral_pct)
if study.converged:
    print(study.recommended_mesh.n_panels, study.recommended_mesh.spacing)
else:
    print(study.diagnosis)
```

| Quantity | Coefficient at the specified sideslip | Derivative with respect to sideslip [1/rad] |
| --- | --- | --- |
| Side force | `CY` | `CY_beta` |
| Rolling moment | `Cl` | `Cl_beta` |
| Yawing moment | `Cn` | `Cn_beta` |

The coefficients come from the solver totals. The moments use body axes.
For a symmetric case at zero sideslip, select a derivative to check the
response to sideslip. The study uses a central difference with the same
beta step as `static_derivatives`. It solves at plus and minus one degree
from the specified sideslip. Both solves use the chordwise count of the
base solve at that angle of attack. Fourier has no sideslip model.

For a lateral target, the study divides the absolute difference by the
absolute reference value, with a minimum divisor of `1e-4`. It reports
the error as a percentage. For an angle-of-attack sweep the divisor uses
the largest absolute reference value in the sweep, with the same minimum.
The primary error and the maximum sweep error must both meet
`tolerance_pct` for the selected lateral quantity. The lift and drag
errors remain available for comparison.

## Read the scope and diagnosis

The summary and `study.to_dict()["scope"]` give the chordwise counts in
use. The study keeps the base `n_chord` setting. With automatic selection,
the actual count can change with the ground gap. Set one count explicitly
to isolate spanwise changes. Check `study.notes` for a count below the
[solver guidance](solvers.md). For the 3D panel method, use the
[directional study](how_to_panel3d.md#estimate-the-chordwise-error) to
estimate chordwise error separately.

If no candidate meets the tolerance, check `study.diagnosis`. The study
compares the reference with the three finest candidates that use its
spacing. Each surface must have distinct spanwise counts. The chordwise
count must agree at the angle under test. The study uses the numerical
interval of the three candidates alone, with the actual refinement ratios
and the observed order (Roache, 1998 and Celik et al., 2008). It also
checks values that agree to round-off. Oscillating or divergent values
give no basis for this diagnosis.

A reference outside this interval can be an outlier. Repeat the study with
another reference count and the same spacing. The diagnosis leaves the
reference and all errors unchanged. A failed study gives no recommendation.

The study selects meshes by total panel count, then by the number of panels
solved. It keeps the first level in a tie. The recommendation prefers a
robust `"auto"` level. Solve times have no effect on the selection.
