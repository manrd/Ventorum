# Aerodynamic derivative matrix

`ventorum.derivative_matrix` gives the full aerodynamic derivative matrix of one flight state in one call.

The matrix contains the sensitivity of the six force and moment coefficients (CL, CD, CY, Cl, Cm, Cn) to static variables (alpha, beta), height variables in ground effect (phi, h/c), control surface deflections, and body rotation rates (p_hat, q_hat, r_hat).

The [trust score](../theory/trust_score.md#sideslip) gives no error estimate for CY, Cl, Cn or their sideslip derivatives. This also applies at zero sideslip and to analytical derivatives. For finite differences, check `stepped_trust_min` for a lower score on either side of the base condition.

## Example

```python
import numpy as np
import ventorum as vt

wing = vt.LiftingSurface(
    name="wing",
    semi_span=5.0,
    sections=[vt.WingSection(y_frac=0.0, chord=1.2), vt.WingSection(y_frac=1.0, chord=0.8)],
    controls=[
        vt.ControlSurface(name="flap", eta_start=0.1, eta_end=0.5, hinge_x_c=0.75, deflection=np.radians(2.0)),
        vt.ControlSurface(name="aileron", eta_start=0.6, eta_end=0.95, hinge_x_c=0.75, deflection=0.0, symmetric=False),
    ],
)
aircraft = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.3, 0.0, 0.0]))
condition = vt.FlightCondition(V_inf=35.0, alpha=np.radians(3.0), beta=np.radians(1.0))
settings = vt.SolverSettings(solver_type="linear", n_panels=16)

res = vt.derivative_matrix(aircraft, condition, settings, axes="body")

print(f"Matrix shape: {res.matrix.shape}")
print(f"Columns: {res.columns}")
print(f"Rows: {res.rows}")
print(f"Static margin: {res.diagnostics['static_margin']:.4f}")
print(f"Neutral point x: {res.diagnostics['neutral_point_x']:.4f} m")
print(res.as_table())
```

## Matrix layout

The matrix has six fixed rows:
- CL: lift coefficient [-].
- CD: drag coefficient [-].
- CY: side-force coefficient [-].
- Cl: rolling moment coefficient [-].
- Cm: pitching moment coefficient [-].
- Cn: yawing moment coefficient [-].

The columns appear in group order:
1. Static: `alpha` and `beta` [1/rad]. With the height group (ground effect only), `phi` [1/rad] and `h_over_c` [-] follow.
2. Control: `delta:<name>` [1/rad] for each control surface.
3. Rate: `p_hat`, `q_hat`, `r_hat` [-] for the nondimensional body rotation rates ($p b / 2V$, $q c / 2V$, $r b / 2V$).

## Axes

The `axes` argument selects the axis system:
- `"body"` (default): fixed to the geometry.
- `"stability"`: turned by alpha about the y axis.
- `"wind"`: turned by beta about the z axis.
- `"all"`: returns a dictionary with matrices in body, stability, and wind axes.

Force rows (CL, CD, CY) are relative to the free stream in every set. In the static, height and control columns, the moment rows turn with the reference span $b_\text{ref}$ and chord $c_\text{ref}$. In the rate columns, the rates turn together with the moments, as in `rate_derivatives`. Thus each column equals the result of its source function in the same axes.

## Ground effect

When `condition.h` is set and `groups` is the default, `derivative_matrix` adds the height group. With the height group, the static and height columns come from `height_derivatives` at fixed pivot height, and the diagnostics give the Irodov margin. Without the height group (for example `groups=("static",)`), the static columns come from `static_derivatives` at the same state: the bank and height cases are not solved, and the diagnostics have no Irodov margin. Requesting the height group in free air raises a `ValueError`.

With a lifting line, `notes` rates the height derivative of `Cm`, `x_h` and the Irodov margin UNRELIABLE at every height. `res.as_table()` gives this note below each table. `res.diagnostics["irodov"]["trust_rating"]` gives the rating of the margin for each solver. Use the vortex lattice for these values (see [Lifting lines: the missing shift of the lift](../theory/ground_effect.md#lifting-lines-the-missing-shift-of-the-lift)).

A case of the differences that touches the ground raises `GroundStrikeError`. The steps of `derivative_matrix` are fixed; use a larger height, or call `height_derivatives` or `static_derivatives` with smaller steps.

## Diagnostics and export

`DerivativeMatrixResult` contains diagnostics:
- `static_margin`: static margin fraction of body-axis pitch stability.
- `neutral_point_x`: neutral point x position in geometry coordinates [m].
- `irodov_margin`: height-pitch stability margin in ground effect.
- `irodov`: the dictionary of `height_derivatives` with the two centres, the margin, its verdict and its `trust_rating`.
- `controls`: one entry per control name, `diagnostics["controls"][name]`, with the Trefftz-plane lateral derivatives `CY_farfield` and `Cn_trefftz` [1/rad] and the trust warnings when the near/far lateral rule applies.

Export methods:
- `res.to_dict()`: returns a JSON-safe dictionary with lists for arrays and None for non-finite values.
- `res.as_table()`: returns a formatted Markdown table with axis labels.
