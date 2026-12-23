# Ventorum-3DP: Three-dimensional potential flow panel method

## Model

Ventorum-3DP solves steady, incompressible, inviscid potential flow around arbitrary three-dimensional lifting configurations and non-lifting bodies. The solver uses a low-order boundary element formulation with flat quadrilateral and triangular panels carrying constant distributions of sources and doublets (Morino and Kuo, 1974; Hess and Smith, 1967; Katz and Plotkin, 2001). The formulation enforces an internal Dirichlet boundary condition of zero perturbation potential inside the closed body. The linear aerodynamic influence matrix is factorized once per configuration (once for all free-air conditions) by LU decomposition and solved for six fundamental unit onset flow states (three translation velocities and three angular rotation rates). In ground effect on the CPU with the Morino Kutta condition, the default ground solve (`panel_ground_solver="auto"`) factorizes only one anchor configuration per reference-point ground height and solves the other configurations with GMRES, preconditioned by the anchor LU (see *Krylov solve in ground effect*). Flight conditions at arbitrary angles of attack, sideslip, and rotation rates follow by linear superposition. The method supports Morino and iterative non-linear pressure Kutta conditions, planar symmetry folding, ground effect via the method of images, near-field pressure integration, far-field Trefftz-plane induced drag calculation, grid convergence analysis, and multi-backend execution on CPU (NumPy, Numba) and CUDA GPU (NVIDIA Warp, PyTorch).

## Influence kernels

### Panel geometry and coordinate transformations

A panel is defined by four ordered vertex coordinates $\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3, \mathbf{p}_4$ [m] in three-dimensional Cartesian space. Triangular panels repeat the third vertex at the fourth entry ($\mathbf{p}_4 = \mathbf{p}_3$).

Diagonal vectors define the raw normal:

```{math}
\mathbf{d}_{13} = \mathbf{p}_3 - \mathbf{p}_1, \qquad \mathbf{d}_{24} = \mathbf{p}_4 - \mathbf{p}_2.
```

The outward unit normal vector points into the fluid:

```{math}
\mathbf{n}_{\text{raw}} = \mathbf{d}_{13} \times \mathbf{d}_{24}, \qquad \hat{\mathbf{n}} = \frac{\mathbf{n}_{\text{raw}}}{\|\mathbf{n}_{\text{raw}}\|}.
```

The projected panel area $A$ [m^2] is:

```{math}
A = \frac{1}{2} \|\mathbf{n}_{\text{raw}}\|.
```

Non-planar quadrilaterals are projected onto the mean plane passing through the vertex average $\mathbf{p}_{\text{avg}} = \frac{1}{4} \sum_{k=1}^4 \mathbf{p}_k$:

```{math}
\mathbf{p}'_k = \mathbf{p}_k - \left[(\mathbf{p}_k - \mathbf{p}_{\text{avg}}) \cdot \hat{\mathbf{n}}\right] \hat{\mathbf{n}}.
```

The panel centroid $\mathbf{p}_0$ (the collocation point and the origin of the local frame) is the mean of the corner points (for a quadrilateral that is not a parallelogram, this is not the area centroid; the far-field expansions use the area centroid, see below):
- For quadrilaterals: $\mathbf{p}_0 = \frac{1}{4} \sum_{k=1}^4 \mathbf{p}'_k$.
- For triangles: $\mathbf{p}_0 = \frac{1}{3} (\mathbf{p}'_1 + \mathbf{p}'_2 + \mathbf{p}'_3)$.

An orthonormal local reference frame $(\hat{\mathbf{l}}, \hat{\mathbf{m}}, \hat{\mathbf{n}})$ is defined on the panel:

```{math}
\hat{\mathbf{l}} = \frac{\mathbf{p}'_2 - \mathbf{p}'_1}{\|\mathbf{p}'_2 - \mathbf{p}'_1\|}, \qquad \hat{\mathbf{m}} = \hat{\mathbf{n}} \times \hat{\mathbf{l}}.
```

For any target field point $\mathbf{x} \in \mathbb{R}^3$, the local coordinates relative to the panel centroid are:

```{math}
x = (\mathbf{x} - \mathbf{p}_0) \cdot \hat{\mathbf{l}}, \qquad y = (\mathbf{x} - \mathbf{p}_0) \cdot \hat{\mathbf{m}}, \qquad z = (\mathbf{x} - \mathbf{p}_0) \cdot \hat{\mathbf{n}}.
```

Corner coordinates in the local plane are denoted $(x_k, y_k, 0)$ for $k = 1, \dots, 4$. The distance from the target point to corner $k$ is:

```{math}
r_k = \sqrt{(x - x_k)^2 + (y - y_k)^2 + z^2}.
```

For edge $k$ connecting corner $(x_k, y_k)$ to $(x_{k+1}, y_{k+1})$ with length $d_k = \sqrt{(x_{k+1} - x_k)^2 + (y_{k+1} - y_k)^2}$, the in-plane perpendicular distance is:

```{math}
r_{\perp, k} = \frac{(x - x_k)(y_{k+1} - y_k) - (y - y_k)(x_{k+1} - x_k)}{d_k}.
```

The edge logarithmic integral is:

```{math}
L_k = \ln\left(\frac{r_k + r_{k+1} + d_k}{r_k + r_{k+1} - d_k}\right).
```

When the target point lies on the edge segment ($r_k + r_{k+1} - d_k \le 0$), $L_k$ is set to 0.

### Exact singularity formulas

1. Solid angle:
The panel is split into two planar triangles: $(0, 1, 2)$ and $(0, 2, 3)$. For each triangle with vertices $\mathbf{a}, \mathbf{b}, \mathbf{c}$ relative to the target point, the solid angle follows from the van Oosterom and Strackee (1983) formula:

```{math}
\tan\left(\frac{\Omega_\Delta}{2}\right) = \frac{\mathbf{a} \cdot (\mathbf{b} \times \mathbf{c})}{\|\mathbf{a}\| \|\mathbf{b}\| \|\mathbf{c}\| + (\mathbf{a}\cdot\mathbf{b})\|\mathbf{c}\| + (\mathbf{a}\cdot\mathbf{c})\|\mathbf{b}\| + (\mathbf{b}\cdot\mathbf{c})\|\mathbf{a}\|}.
```

The total panel solid angle is $\Omega = \Omega_{\Delta, 1} + \Omega_{\Delta, 2}$.

2. Constant-strength doublet potential and velocity:
The doublet velocity potential per unit strength is:

```{math}
\Phi_D = \frac{\Omega}{4 \pi}.
```

Approaching the panel plane from the interior side ($z \to 0^-$) at the centroid gives the self-influence value $C_{ii} = +1/2$.
By Stokes theorem, the velocity induced by a constant-strength doublet panel equals the velocity of an equivalent vortex ring of unit circulation along the panel perimeter:

```{math}
\mathbf{V}_D = \nabla \Phi_D = \sum_{k=1}^4 \mathbf{v}_{\text{segment}}(\mathbf{p}'_k \to \mathbf{p}'_{k+1}),
```

where each straight vortex segment velocity is evaluated using the Biot-Savart formula.

3. Constant-strength source potential and velocity:
The source velocity potential per unit strength is:

```{math}
\Phi_S = \frac{1}{4 \pi} \left[ \sum_{k=1}^4 r_{\perp, k} L_k - z \Omega \right].
```

In local panel coordinates, the source-induced velocity components are:

```{math}
V_{S, x} = +\frac{1}{4 \pi} \sum_{k=1}^4 \frac{y_{k+1} - y_k}{d_k} L_k, \qquad
V_{S, y} = -\frac{1}{4 \pi} \sum_{k=1}^4 \frac{x_{k+1} - x_k}{d_k} L_k, \qquad
V_{S, z} = -\frac{1}{4 \pi} \Omega = -\Phi_D,
```

with $L_k = \ln\left((r_k + r_{k+1} + d_k)/(r_k + r_{k+1} - d_k)\right)$, where $r_k$ and $r_{k+1}$ are the distances from the target to the two ends of edge $k$ and $d_k$ is the edge length. Each velocity is $\mathbf{V} = +\nabla \Phi$, so the far-field velocities below are the gradients of the far-field potentials.

Transforming to global coordinates yields:

```{math}
\mathbf{V}_S = V_{S, x} \hat{\mathbf{l}} + V_{S, y} \hat{\mathbf{m}} + V_{S, z} \hat{\mathbf{n}}.
```

### Far-field multipole expansions

A pair of a target and a panel uses the far-field formulas when the distance $r = \|\mathbf{x} - \mathbf{p}_c\|$ from the area centroid $\mathbf{p}_c$ of the panel exceeds `far_ratio` times the panel diameter $D = \max_{i < j} \|\mathbf{p}_i - \mathbf{p}_j\|$ (solver default `far_ratio = 6`; the kernel functions default to 5). The far-field formulas are the Taylor (Cartesian multipole) expansion of $1/\|\mathbf{x} - \mathbf{y}\|$ about $\mathbf{p}_c$, integrated over the panel, up to the second moments of area (the derivation of the Cartesian multipole expansion is in Jackson 1999, section 4.1).

With $\mathbf{y} = \mathbf{p}_c + \mathbf{s}$ on the panel and $\mathbf{r} = \mathbf{x} - \mathbf{p}_c$:

```{math}
\frac{1}{\|\mathbf{r} - \mathbf{s}\|} = \frac{1}{r} + \frac{\mathbf{r} \cdot \mathbf{s}}{r^3} + \frac{3 (\mathbf{r} \cdot \mathbf{s})^2 - r^2 s^2}{2 r^5} + O\!\left(\frac{s^3}{r^4}\right).
```

The integral of $\mathbf{s}$ over the panel is zero about the area centroid, so the first-moment term drops out. The panel moments are the area $A$ [m^2] and the second-moment tensor $\mathbf{Q} = \int \mathbf{s} \mathbf{s}^{\mathsf{T}} \, dA$ [m^4]. $\mathbf{Q}$ lies in the panel plane ($\mathbf{Q} \hat{\mathbf{n}} = 0$). With the scalars $a = \mathbf{r}^{\mathsf{T}} \mathbf{Q} \mathbf{r}$ [m^6] and $q = \operatorname{tr} \mathbf{Q}$ [m^4], the integrated kernel is:

```{math}
S(\mathbf{r}) = \int \frac{dA}{\|\mathbf{r} - \mathbf{s}\|} = \frac{A}{r} + \frac{3 a - r^2 q}{2 r^5} + O\!\left(\frac{A D^3}{r^4}\right).
```

The source and doublet potentials and their gradients follow from $S$: $\Phi_S = -S / (4 \pi)$ and $\Phi_D = (\hat{\mathbf{n}} \cdot \nabla S) / (4 \pi)$. With $z = \mathbf{r} \cdot \hat{\mathbf{n}}$ and $f = (3 q / 2 - 15 a / (2 r^2)) / r^5$:

```{math}
\Phi_S^{\text{far}} = -\frac{1}{4 \pi} \left[\frac{A}{r} + \frac{3 a - r^2 q}{2 r^5}\right], \qquad
\mathbf{V}_S^{\text{far}} = \frac{1}{4 \pi} \left[\left(\frac{A}{r^3} - f\right) \mathbf{r} - \frac{3 \mathbf{Q} \mathbf{r}}{r^5}\right],
```

```{math}
\Phi_D^{\text{far}} = \frac{z}{4 \pi} \left[f - \frac{A}{r^3}\right], \qquad
\mathbf{V}_D^{\text{far}} = \frac{1}{4 \pi} \left[\left(f - \frac{A}{r^3}\right) \hat{\mathbf{n}} + z \left(\frac{105 a / 2 - 15 r^2 q / 2}{r^9} + \frac{3 A}{r^5}\right) \mathbf{r} - \frac{15 z}{r^7} \mathbf{Q} \mathbf{r}\right].
```

The first terms ($A$ only) are the point source and the point doublet. The area centroid and the moments come from the projected corners in the local frame with Green's theorem in the plane (sums over the four edges, a derivation): with $c_k = x_k y_{k+1} - x_{k+1} y_k$, $A = \frac{1}{2} \sum c_k$, $x_c = \frac{1}{6 A} \sum (x_k + x_{k+1}) c_k$, $\int x^2 dA = \frac{1}{12} \sum (x_k^2 + x_k x_{k+1} + x_{k+1}^2) c_k$, $\int x y \, dA = \frac{1}{24} \sum (x_k y_{k+1} + 2 x_k y_k + 2 x_{k+1} y_{k+1} + x_{k+1} y_k) c_k$, and the same for $y$. The parallel-axis rule moves the moments to the area centroid. A triangle (the fourth corner equal to the third) has an edge of zero length that adds zero.

Truncation error of one pair, relative to the size of the leading term:

| Expansion | General quadrilateral | Parallelogram |
| --- | --- | --- |
| Point singularity about the corner mean $\mathbf{p}_0$ | $O(D / r)$ | $O((D / r)^2)$ |
| Point singularity about the area centroid $\mathbf{p}_c$ | $O((D / r)^2)$ | $O((D / r)^2)$ |
| Area centroid with the second moments (used) | $O((D / r)^3)$ | $O((D / r)^4)$ |

For a parallelogram the third moments are zero (point symmetry about $\mathbf{p}_c$), so the error is one order smaller. The expansion centre is used only for the far-field formulas. The collocation point and the local frame of the exact formulas stay at the corner mean $\mathbf{p}_0$. So the results with `far_ratio = np.inf` do not depend on the far-field formulas.

Why the second moments are necessary: the switch distance is a fixed multiple of the panel diameter. On a refined mesh, more of the surface is in the far set of each target, and the far-set panels at a few diameters from the target carry a relative error that does not decrease with the panel size. The panels of a rectangular wing are parallelograms, so for them the area centroid alone changes nothing. With the point singularities alone, the lift of an aspect-ratio-6 rectangular wing moved away from the exact-integration value as the spanwise panel count grew, in free air and more in ground effect. With the second moments, `tests/test_panel3d_far_field.py` holds this difference below a small bound from 8 to 64 spanwise panels per semi-span.

Setting `far_ratio = np.inf` disables the far-field formulas and computes exact integrals everywhere.

Measured accuracy on the test set (AR 4, 8 and 16; NACA 0012 and 2412; 4 deg; free air and h/c 0.2 and 0.1; 20 to 160 spanwise panels; 40 chordwise panels). The values are the largest relative differences to exact integration ($\text{ratio} = \infty$) in %:

| `far_ratio` | largest CL | largest Cm | largest CDi |
| --- | --- | --- | --- |
| 5 | 0.071 | 0.273 | 0.074 |
| 6 (default) | 0.029 | 0.092 | 0.031 |
| 7 | 0.011 | 0.036 | 0.012 |
| 8 | 0.005 | 0.015 | 0.005 |

Ratio 5 fails the 0.2 % rule in Cm (the free-air Cm of the AR 8 wing at 160 spanwise panels); 6, 7 and 8 meet it. At ratio 6 the differences by group are: free air 0.0017 % in CL, 0.0918 % in Cm and 0.0033 % in CDi; h/c 0.2 0.0044 %, 0.0347 % and 0.0073 %; h/c 0.1 0.0291 %, 0.0221 % and 0.0308 %. `tests/test_panel3d_far_field.py` holds the rule.

## Surface meshes and geometry

### PanelMesh representation

The class `PanelMesh` represents the surface of one or more thick lifting surfaces. The mesh is composed of:
- `nodes`: Array of 3D node coordinates [m] of shape $(N_n, 3)$.
- `panels`: Array of four corner node indices of shape $(N_p, 4)$.
- `component`: Integer component index for each panel.
- `kind`: Array marking panels as `"surface"`, `"tip"`, or `"base"`.
- `wake_edges`: Array of wake shedding edge descriptors of shape $(N_w, 4)$ storing upper panel index, lower panel index, and the two trailing-edge node indices.
- `half`: Boolean flag indicating whether the mesh represents a right-half geometry open at $y = 0$.

### Wing meshing and trailing-edge treatment

Each lifting surface is discretized into spanwise strips. At each span station, the wing section carries its airfoil coordinates. The upper and lower surfaces are covered with quadrilateral panels. An open trailing edge (gap above the tolerance $10^{-6} c$) is closed by default: the upper and the lower ordinates move toward the mid point of the gap $g$ by $\tfrac{1}{2} g x^4$, which for the NACA 4-digit thickness law is the published closed trailing edge (Ladson et al., 1996). With a solid base between the two trailing-edge corners the Morino Kutta condition puts the Kutta point at the wake corner on fine chordwise meshes, and the lift does not converge to the lift of the closed section (see the [panel solver chapter](panel3d.md), section *Finite (blunt) Trailing Edge*). The option `trailing_edge="base"` keeps flat base panels and the wake at the upper corner. Flat tip caps close the wing tips to guarantee a watertight enclosed volume.

The section planes are normal to the span, except the root section of a symmetric surface (the plane $y = 0$). Where a narrow strip next to the root or a dihedral break would let two neighbour sections cross, the fold guard turns the plane of the outboard station toward the plane of its inboard neighbour until every node keeps a margin from the other plane (see the panel solver chapter, section *Fold guard*).

### Deflected plain control surfaces

The [section fit](panel3d.md#section-resampling) uses a square-root coordinate at a rounded nose
(Heletkanycz, Coder and Thurman, 2025) and monotone cubic Hermite segments
(Fritsch and Carlson, 1980). It keeps separate slopes at detected corners, including adjacent corners.
The lattice mean line and the two-dimensional panel nodes use separate geometry paths.

Plain control surfaces deflect the section geometry inside the specified span range using `ventorum.airfoil.flap.deflect_plain_flap`. Positive deflection rotates the trailing edge downward. Chordwise node distributions insert a node at the hinge line, preserving the geometric corner. Trailing-edge points rotate about the hinge line to floating-point roundoff.

At a lateral spanwise boundary of the control surface that borders an undeflected part, the deflection changes linearly over a transition of 0.2 local chords centred on the boundary (default `control_edge="transition"`), so the surface stays continuous. With `control_edge="gap"`, and at a boundary between two deflected controls, the mesh inserts two spanwise stations at the same span station $y$, one deflected and one undeflected, and flat side panels close the gap between the two curves. The gap closure leaves a window of fluid between the two outlines near the trailing edge, and the flapped wing does not converge with spanwise refinement; the [controls page](panel3d_controls.md) gives the reasons. Neither closure models gap leakage flow.

### Mesh validation

The function `check_mesh` inspects the closed mesh for geometric quality:
- Panel aspect ratio: $AR = \max(\text{edge}) / \min(\text{edge})$.
- Panel skewness: angle between panel diagonal vectors.
- Panel non-planarity (warp): perpendicular distance of vertices from the mean panel plane.
- Enclosed signed volume: computed by Gauss divergence theorem to verify consistent outward normal orientation.
- Folded strips: a node of a station row on the wrong side of the section plane of its neighbour row (needs the station rows of the mesh builder). Folded panels count as non-convex panels.

## Dirichlet formulation and system assembly

### Boundary integral equation

Ventorum-3DP sets the fictitious internal perturbation potential to zero throughout the interior of each closed body ($\phi_{\text{int}} = 0$). By Green's third identity, the perturbation potential at collocation point $\mathbf{c}_i$ approaches the internal boundary:

```{math}
\phi_{\text{int}}(\mathbf{c}_i) = \sum_{j=1}^{N} \mu_j C_{ij} + \sum_{k=1}^{N_w} \mu_{w, k} C_{ik}^w + \sum_{j=1}^{N} \sigma_j B_{ij} = 0,
```

where $C_{ij}$ is the doublet influence coefficient of body panel $j$, $C_{ik}^w$ is the doublet influence of wake panel $k$, and $B_{ij}$ is the source influence coefficient of body panel $j$.

The external flow tangency condition requires:

```{math}
\frac{\partial \phi}{\partial n} = -\mathbf{V}_{\text{onset}} \cdot \hat{\mathbf{n}}.
```

Because $\phi_{\text{int}} = 0$, the jump in normal velocity across the boundary equals the source strength:

```{math}
\sigma_j = -\mathbf{V}_{\text{onset}}(\mathbf{c}_j) \cdot \hat{\mathbf{n}}_j.
```

The source strengths $\sigma_j$ are known directly from the surface geometry and onset flow.

### Wake model and Kutta options

The following description applies to the default rigid wake.
For an experimental steady calculation with a moving sheet, see
[Experimental relaxed wake](panel3d.md#experimental-relaxed-wake).

Lifting surfaces shed flat vortex sheets from their trailing edges, one strip of panels per trailing-edge panel pair. The default wake length is 50 times the largest streamwise chord of the mesh (the largest x extent of a section). In free air the wake panels extend downstream along the body $+x$ axis, so the influence matrix does not change with the flight condition and one factorization serves a whole sweep. The free-air wake does not turn with the free stream, so the Trefftz plane is normal to the body $x$ axis. The far-field drag is then the induced force along the body $x$ axis, not along the free stream. Its relative difference to the drag of a wake along the free stream is of order $\sin^2 \alpha$ (an estimate, not a measured value: about 1 % of $C_{D_i}$ at $\alpha = 6$ deg and 7 % at 15 deg). The solver has no option for a free-stream wake in free air. In ground effect the wake follows the free stream, parallel to the ground: the matrix depends on the attitude in ground effect anyway, and no wake panel goes below the ground plane.

The aircraft solver uses the physical span of the main surface to check
the wake length, including the default. It uses the automatic span even
if the user changes `b_ref`. Below two spans the result includes a trust
note because the short wake can reduce lift and induced drag. Below
half a span the solver refuses the case.

1. Morino Kutta condition (`kutta="morino"`):
The doublet strength of each wake strip $\mu_w$ equals the difference between upper and lower surface doublet strengths at the trailing edge:

```{math}
\mu_w = \mu_{\text{upper}} - \mu_{\text{lower}}.
```

The wake influences fold directly into the body doublet matrix:

```{math}
A_{ij} = C_{ij} + \sum_{s \in \mathcal{W}_j} \pm C_{i, s}^w.
```

This yields the linear system:

```{math}
\mathbf{A} \boldsymbol{\mu} = -\mathbf{B} \boldsymbol{\sigma}.
```

The Morino condition is linear, so the solve has no Kutta iteration. The result fields of the Morino condition are therefore fixed: `kutta_converged` is always True and `kutta_iters` is 0. The panel solver takes `SolverResult.converged` from `kutta_converged`, so with the Morino condition `converged` True means only that the linear solve finished. The condition sets the doublet jump at the trailing edge, not the pressure jump. The pressure jump that remains is in `kutta_residual`: the largest $|\Delta C_p|$ between the upper and the lower trailing-edge panels (`result.details["panel_result"].kutta_residual`, also `result.residual_history[0]`). At a thick trailing edge it does not go to zero. The trust function gives a note with this information and no penalty (`ventorum.core.trust.morino_kutta_note`, inputs `kutta` and `kutta_residual` of `evaluate_aerodynamic_trust`).

2. Iterative pressure Kutta condition (`kutta="pressure"`):
The pressure Kutta option computes wake strip corrections $\delta_s$ [m$^2$/s] to give equal pressure for the edge-reconstructed trailing-edge velocity at a common edge.

```{math}
R_s = C_{p, \text{upper}(s)} - C_{p, \text{lower}(s)} = 0.
```

Starting from the Morino solution ($\boldsymbol{\delta} = 0$), a Newton-Raphson iteration updates $\boldsymbol{\delta}$:

```{math}
\mathbf{J} \, \Delta\boldsymbol{\delta} = -\mathbf{R}.
```

The sensitivity of body doublets to wake corrections reuses the factored body matrix $\mathbf{A}$:

```{math}
\mathbf{z}_t = \mathbf{A}^{-1} (-\mathbf{D}_{:, t}),
```

where $\mathbf{D}_{:, t}$ is the wake doublet influence of strip $t$. The exact Jacobian matrix is:

```{math}
J_{s, t} = \frac{2 \left(\mathbf{V}_{\text{upper}(s)} \cdot \mathbf{g}_{t, \text{upper}(s)} - \mathbf{V}_{\text{lower}(s)} \cdot \mathbf{g}_{t, \text{lower}(s)}\right)}{V_\infty^2},
```

where $\mathbf{g}_{t}$ is the surface gradient of sensitivity $\mathbf{z}_t$ (one sparse product for all columns). The iteration uses line-search backtracking and converges when $\max |R_s| < 10^{-6}$ (at most 20 steps). When the Jacobian is singular to round-off (its smallest singular value is at most $n\,\epsilon$ times its largest, with $n$ corrections and $\epsilon$ the float64 machine epsilon; Golub and Van Loan 2013, section 5.4.1), the step is the least-squares solution, and the result counts these steps (`PressureKuttaResult.lstsq_steps`). A degenerate trailing-edge pair gives such a Jacobian. The solver does not use an exact zero pivot of the LU factorization as the test, because that depends on the rounding of the BLAS kernel. On a half mesh, a symmetric condition has one correction per right strip (it also applies to the mirror strip); an asymmetric condition (sideslip, roll or yaw rate) has one correction per strip of the full wake, with the sensitivities $\frac{1}{2}(\mathbf{z}^{\text{sym}}_t \pm \mathbf{z}^{\text{asym}}_t)$ from the symmetric and the antisymmetric factorizations. No new factorization is needed.

At a common edge the velocities and sensitivity gradients include the
{ref}`edge potential fit <pressure-closure-at-a-wing-tip>`. Ventorum
extends the auxiliary potential of Bose (1994) to three dimensions. Its
side selection uses the larger attainable pressure at Morino. Near a
change of sign of the transverse speed, the Newton row uses the
{ref}`positive speed root <choice-of-the-outflow-root>` and its
derivative. The convergence test still uses the pressure jump. The
viscous Newton system also differentiates the fit for the incidence
corrections. Only the wake corrections have a direct jump term.

If a pair has separate trailing-edge corners, both solvers use the
ordinary panel gradients for all strips and all conditions on that mesh.
This retains the solid-base option for comparisons. The pressure jump
and its ordinary panel diagnostic then agree.

Read `result.details["panel_result"].kutta_residual` for the maximum
absolute edge pressure jump. The same object gives
`kutta_panel_residual` from the ordinary panel gradients at the corrected
doublets. The trust note reports this second jump. A closed root with
reverse flow or stagnation retains its loads. Its `reverse_flow_strips`
give the zero-based indices in the full wake. The trust rating drops one
level, with UNRELIABLE as the lower limit.

If pressure closure fails, a single condition raises
`ValidityError`. In a batch of two or more conditions,
`PanelSolver.solve_conditions` records the refusal in `kutta_error` at
the original index. That entry has `kutta_converged=False` and NaN loads
and distributions. The other conditions keep their own results. This
rule applies only to pressure closure. Ground strikes still raise.

## Six unit-onset superposition

Influence matrices $\mathbf{A}$ and $\mathbf{B}$ depend only on the geometry of the body, the wake and the images. Matrix $\mathbf{A}$ of each configuration is factored by LU decomposition when a condition first needs it, and the solver counts each factorization (`PanelSolver.factorization_count`):

```{math}
\mathbf{P} \mathbf{A} = \mathbf{L} \mathbf{U}.
```

The solver computes six unit-onset solution vectors:
1. Unit surge ($u = 1$): $\mathbf{V}^{(u)} = [1, 0, 0]^T$.
2. Unit sway ($v = 1$): $\mathbf{V}^{(v)} = [0, 1, 0]^T$.
3. Unit heave ($w = 1$): $\mathbf{V}^{(w)} = [0, 0, 1]^T$.
4. Unit roll rate ($p = 1$): $\mathbf{V}^{(p)} = [0, -(z - z_{\text{ref}}), y - y_{\text{ref}}]^T$.
5. Unit pitch rate ($q = 1$): $\mathbf{V}^{(q)} = [-(z - z_{\text{ref}}), 0, x - x_{\text{ref}}]^T$.
6. Unit yaw rate ($r = 1$): $\mathbf{V}^{(r)} = [-(y - y_{\text{ref}}), x - x_{\text{ref}}, 0]^T$.

The unit right-hand sides $\mathbf{b}^{(k)} = -\mathbf{B} \boldsymbol{\sigma}^{(k)}$ are solved simultaneously:

```{math}
\boldsymbol{\mu}^{(k)} = \mathbf{A}^{-1} \mathbf{b}^{(k)}, \qquad k \in \{u, v, w, p, q, r\}.
```

For any flight condition $(V_\infty, \alpha, \beta, p, q, r)$, translation velocity components in geometry axes are:

```{math}
u = V_\infty \cos\alpha \cos\beta, \qquad v = -V_\infty \sin\beta, \qquad w = V_\infty \sin\alpha \cos\beta.
```

The surface doublets and sources follow by linear superposition:

```{math}
\boldsymbol{\mu} = u \boldsymbol{\mu}^{(u)} + v \boldsymbol{\mu}^{(v)} + w \boldsymbol{\mu}^{(w)} + p \boldsymbol{\mu}^{(p)} + q \boldsymbol{\mu}^{(q)} + r \boldsymbol{\mu}^{(r)},
```

```{math}
\boldsymbol{\sigma} = u \boldsymbol{\sigma}^{(u)} + v \boldsymbol{\sigma}^{(v)} + w \boldsymbol{\sigma}^{(w)} + p \boldsymbol{\sigma}^{(p)} + q \boldsymbol{\sigma}^{(q)} + r \boldsymbol{\sigma}^{(r)}.
```

## Symmetry folding and ground effect

### Symmetry folding on half meshes

Configurations with geometric mirror symmetry about the x-z plane ($y = 0$) can be solved on a right-half mesh (`PanelMesh.half=True`). This halves the unknown count $N$. The assembly computes the self and mirror influences, $4 (N/2)^2 = N^2$ entries of $\mathbf{B}$ and $\mathbf{C}$ instead of $2 N^2$ (half the work). One factorization of a half-mesh system costs one eighth of a full factorization; a symmetric condition needs only the symmetric system, a condition with sideslip or rates needs both (one quarter of the full work).

Two systems are solved on the half mesh:
1. Symmetric system ($u, w, q$): Mirror panels carry equal strengths ($\mu' = +\mu, \sigma' = +\sigma$):

```{math}
\mathbf{A}^{\text{sym}} = \mathbf{A}_{\text{self}} + \mathbf{A}_{\text{mirror}}, \qquad \mathbf{B}^{\text{sym}} = \mathbf{B}_{\text{self}} + \mathbf{B}_{\text{mirror}}.
```

2. Antisymmetric system ($v, p, r$): Mirror panels carry opposite strengths ($\mu' = -\mu, \sigma' = -\sigma$):

```{math}
\mathbf{A}^{\text{asym}} = \mathbf{A}_{\text{self}} - \mathbf{A}_{\text{mirror}}, \qquad \mathbf{B}^{\text{asym}} = \mathbf{B}_{\text{self}} - \mathbf{B}_{\text{mirror}}.
```

Superposition of the two systems yields exact solutions for arbitrary asymmetric flight conditions.

### Ground effect by method of images

Near a flat boundary, the aircraft keeps its body geometry axes while the ground plane orientation moves with attitude $(\alpha, \beta, \phi)$. The unit normal pointing from the ground to the aircraft is:

```{math}
\hat{\mathbf{k}} = \hat{\mathbf{l}}_{\text{wind}} \cos\phi + (\hat{\mathbf{u}}_{\text{wind}} \times \hat{\mathbf{l}}_{\text{wind}}) \sin\phi.
```

The ground plane equation is $\mathbf{x} \cdot \hat{\mathbf{k}} = o$, with $o = \mathbf{r}_{\text{ref}} \cdot \hat{\mathbf{k}} - h$. Panel vertices reflect across the plane:

```{math}
\mathbf{x}' = \mathbf{x} - 2 (\mathbf{x} \cdot \hat{\mathbf{k}} - o) \hat{\mathbf{k}}.
```

The image panel vertex order is reversed to keep an outward-pointing unit normal. To cancel normal velocity at the ground, the image body carries:

```{math}
\mu' = +\mu, \qquad \sigma' = +\sigma.
```

The image wake is the reflection of the wake. The wake follows the free stream in ground effect, so it stays parallel to the ground and keeps the height of the trailing edge. The influence matrix depends on the attitude and the height; the solver groups the conditions by configuration (ground normal, offset and wake direction) and factorizes once per group with the direct solve. With the default Krylov ground solve on the CPU, only the anchor group of each reference-point ground height is factorized, and GMRES solves the other groups (see *Krylov solve in ground effect*). An explicit ground plane can replace `condition.h`. Geometry or wake on or below the ground raises `GroundStrikeError`.

The solver builds the wake of one attitude once and shares it between heights while that attitude is cached.

When solving a symmetric aircraft in ground effect on a half mesh, four-fold images are used: self, Y-mirror, Ground-mirror, and YG-mirror. They need a configuration that is symmetric about $y = 0$: with bank the ground normal has a $y$ component, and with sideslip the free-stream wake has one. The half-mesh solver then solves the full mesh of that configuration instead and returns the right half.

## Post-processing

### Tangential velocity and pressure coefficient

On the outer surface of a closed body with zero internal perturbation potential, the tangential perturbation velocity equals the negative surface gradient of the doublet strength:

```{math}
\mathbf{v}_{\text{pert}, t} = -\nabla_s \mu.
```

The surface gradient is a sparse linear operator built once per mesh. Around each corner node, the group of a panel is the set of panels that it reaches through edges that are not cut; wake shedding edges are cut, and so are sharp edges (in a mesh with panel kinds, the edges between the surface, tip, base and side panels, which meet at about 90 deg; in a mesh with one kind, folds above 45 deg, a method choice). The folds between surface panels stay connected, because a coarse leading edge can fold by more than 90 deg on a smooth surface. On an interior panel (all corner groups closed), the doublet values are reconstructed at the corner nodes with a least-squares linear fit in the node tangent plane (Blazek, 2015), which is exact for a field that is linear in that plane on any mesh (also at nodes with three panels, planform kinks and cosine end strips). Only a group with a fit of rank below 3 keeps inverse-distance weights (Shepard, 1968). The Green-Gauss theorem on the panel polygon (Blazek, 2015) then gives

```{math}
\nabla_s \mu_i = \frac{1}{A_i} \sum_{e = (a, b)} \frac{\mu_a + \mu_b}{2} \, (\mathbf{p}_b - \mathbf{p}_a) \times \hat{\mathbf{n}}_i.
```

The node values smooth the doublet error of the thin triangle fans at the poles of latitude-longitude meshes. A panel with a corner on a wake edge, a sharp edge or a mesh border uses a least-squares fit over the panels that share an uncut edge, in the tangent plane and anchored at the panel value:

```{math}
\Delta \mathbf{r}_{ij, t} = \Delta \mathbf{r}_{ij} - (\Delta \mathbf{r}_{ij} \cdot \hat{\mathbf{n}}_i) \hat{\mathbf{n}}_i, \qquad \Delta \mathbf{r}_{ij, t} \cdot \nabla_s \mu_i \approx \mu_j - \mu_i.
```

At a wide swept root the corner fit can extrapolate across the nose.
The [directional gradient](panel3d.md#directional-gradient-at-a-swept-root)
enters the Green-Gauss operator with a weight that rises linearly from zero to one
as the half-strip leading-edge offset increases from 0.7 to 0.9 mesh nose radii
(a Ventorum choice from a comparison with a fine-mesh reference at each panel centre).
It covers only complete interior stencils in the first three rows with root edge midpoints within one radius.
The span derivative uses the opposite half and the next strip at the same chord index
(B. Maskew, NASA CR-4023, 1987, section 3.4, equations 48 and 49).
The chord derivative uses five panel values along the strip.
It uses a least-squares quadratic, as in [P. A. Gorry (1991)](https://doi.org/10.1021/ac00005a031).
The two unit medians give the basis for the tangent-plane gradient.
The blend can slightly increase the error for an odd span field compared with the full directional fit.
The solver warns when the offset exceeds five input nose radii. The warning is about the rows aft
of rows 0 to 2, where large errors can remain.
Use a narrower root strip, for example the default cosine span spacing.

At each panel of a wake pair the solver divides both sides by the
in-plane centroid distance $\lVert\Delta\mathbf{r}_{ij,t}\rVert$
(Blazek, 2015, chapter 5). This gives the chordwise neighbour its
directional weight even at a trailing-edge kink with long spanwise
offsets. A zero offset contributes no direction.

The minimum-norm solution stays in the panel plane; displacement directions below $10^{-5}$ of the largest are treated as round-off. The anchored fit keeps the trailing-edge pressure sensitive to each wake strip, which the pressure Kutta iteration needs.

The total surface velocity is:

```{math}
\mathbf{V}_{\text{surf}, i} = \mathbf{V}_{\text{onset}, t}(\mathbf{c}_i) - \nabla_s \mu_i.
```

Without body rates, Bernoulli's equation gives the pressure coefficient:

```{math}
C_p = 1 - \frac{\|\mathbf{V}_{\text{surf}}\|^2}{V_\infty^2}.
```

#### Pressure with body rates

With body rates $p, q, r$ the body turns with the angular velocity $\boldsymbol{\Omega}$ (in geometry axes $\boldsymbol{\Omega} = (-p, q, -r)$). The point $\mathbf{x}$ of the body moves with the velocity $\mathbf{v}_b(\mathbf{x})$ in the earth frame. The local onset velocity of the solver is $\mathbf{V}_k(\mathbf{x}) = -\mathbf{v}_b(\mathbf{x}) = V_\infty \hat{\mathbf{d}} - \boldsymbol{\Omega} \times (\mathbf{x} - \mathbf{x}_{\text{ref}})$. The quasi-steady model takes the flow as steady in the body frame. The flow is then not steady in the earth frame, and the pressure follows from the unsteady Bernoulli equation for the perturbation potential $\phi$ in the earth frame, where the air is at rest far from the body:

```{math}
p - p_\infty = -\rho \left( \frac{\partial \phi}{\partial t} + \frac{1}{2} \|\nabla \phi\|^2 \right).
```

The potential is steady in the body frame. Thus at a point fixed in the earth frame $\partial \phi / \partial t = -\mathbf{v}_b \cdot \nabla \phi$. The velocity relative to the body is $\mathbf{V}_{\text{surf}} = \nabla \phi - \mathbf{v}_b = \nabla \phi + \mathbf{V}_k$, so $\|\mathbf{V}_{\text{surf}}\|^2 = \|\nabla \phi\|^2 - 2\, \mathbf{v}_b \cdot \nabla \phi + \|\mathbf{V}_k\|^2$. Substitution gives:

```{math}
C_p = \frac{p - p_\infty}{\frac{1}{2} \rho V_\infty^2} = \frac{\|\mathbf{V}_k(\mathbf{x})\|^2 - \|\mathbf{V}_{\text{surf}}\|^2}{V_\infty^2}.
```

Without rates $\|\mathbf{V}_k\| = V_\infty$ and the two forms are the same. The solver keeps the first form in that case, so results without rates do not change. The kinematic term $\|\mathbf{V}_k\|^2 / V_\infty^2 - 1$ does not depend on the doublets. The pressure Kutta Jacobian keeps its form. The pressure equation uses this full $C_p$ with the reconstructed edge velocity. The Morino batch path, the single-condition path, the pressure Kutta and the viscous strip coupling use this $C_p$, on the CPU and on the GPU. In ground effect the same quasi-steady formula applies; the model does not include the change of height and attitude in time.

Check (`tests/test_panel3d_rotation_pressure.py`): a sphere of radius $a$ flies a circle with the pitch rate $q$ (or the yaw rate $r$) about its centre. In the earth frame the flow is the flow of a translating sphere whose velocity turns, so the only force is the added-mass force $-m_a\, d\mathbf{U}/dt$. Here $m_a = \frac{2}{3} \pi \rho a^3$ (half the displaced mass) and the centripetal acceleration is $\|d\mathbf{U}/dt\| = \Omega V_\infty$. With $S_{\text{ref}} = \pi a^2$ the coefficient of the force towards the centre of the turn is $-\frac{4}{3} a \Omega / V_\infty$. A 16 x 32 mesh gives this value to 2.1 %. The former formula $1 - \|\mathbf{V}_{\text{surf}}\|^2 / V_\infty^2$ gave about three times this value ($-4 a \Omega / V_\infty$).

### Forces and moments

Integrating surface pressure over all panels gives the aerodynamic force vector:

```{math}
\mathbf{F} = \sum_{i=1}^{N} -C_{p, i} \, q_\infty \, A_i \, \hat{\mathbf{n}}_i, \qquad q_\infty = \frac{1}{2} \rho_\infty V_\infty^2.
```

Force coefficients in stability/wind axes are:

```{math}
C_L = \frac{\mathbf{F} \cdot \hat{\mathbf{l}}_{\text{wind}}}{q_\infty S_{\text{ref}}}, \qquad
C_Y = \frac{\mathbf{F} \cdot \hat{\mathbf{y}}_{\text{wind}}}{q_\infty S_{\text{ref}}}, \qquad
C_{D, \text{pressure}} = \frac{\mathbf{F} \cdot \hat{\mathbf{u}}_{\text{wind}}}{q_\infty S_{\text{ref}}}.
```

The aerodynamic moment vector about reference point $\mathbf{r}_{\text{ref}}$ is:

```{math}
\mathbf{M} = \sum_{i=1}^{N} (\mathbf{p}_{c, i} - \mathbf{r}_{\text{ref}}) \times \left(-C_{p, i} \, q_\infty \, A_i \, \hat{\mathbf{n}}_i\right).
```

The arm goes to the area centroid $\mathbf{p}_{c, i}$ of each panel, where the force of a constant $C_p$ acts. The corner mean (the collocation point) is a different point on a skewed or tapered panel. The viscous coupling uses the same arm.

Moments follow AVL flight-dynamics conventions:

```{math}
C_l = -\frac{M_x}{q_\infty S_{\text{ref}} b_{\text{ref}}}, \qquad
C_m = +\frac{M_y}{q_\infty S_{\text{ref}} c_{\text{ref}}}, \qquad
C_n = -\frac{M_z}{q_\infty S_{\text{ref}} b_{\text{ref}}}.
```

Spanwise strips. Each strip $j$ has width $w_j$ [m] in the $y$-$z$ plane,
chord $c_j$ [m] at its mid span fraction and area $S_j$ [m$^2$] from the
mean of the edge chords. The unit span axis $\hat{\mathbf e}_j$ is the
normalized cross product of the strip normal and chord direction. On
an inclined strip the section lift direction is normal to the onset in
the section plane (Katz and Plotkin, 2001).

```{math}
\hat{\mathbf l}_j =
\frac{\mathbf U_{qc,j} \times \hat{\mathbf e}_j}
     {\lVert \mathbf U_{qc,j} \times \hat{\mathbf e}_j \rVert}, \qquad
L_j = \mathbf F_j \cdot \hat{\mathbf l}_j .
```

A purely spanwise onset gives zero section lift on an inclined strip.
Strips whose span axis is +y retain the aircraft lift direction, also with body
rates. The total lift uses the aircraft lift direction on all panels.
The stall check uses the strip lift coefficient. For strip lift $L_j$
[N] the solver reports the following quantities.

```{math}
C_{l, j} = \frac{L_j}{q_j S_j}, \qquad
q_j = \tfrac{1}{2} \rho_\infty \lVert \mathbf{U}_{qc, j} \rVert^2, \qquad
L'_j = \frac{L_j}{w_j}, \qquad
\Gamma_j = \frac{L'_j}{\rho_\infty V_\infty}, \qquad
C_{l, j}^{\infty} = \frac{2 \Gamma_j}{V_\infty c_j} = \frac{L'_j}{q_\infty c_j}.
```

$\mathbf{U}_{qc, j}$ is the onset velocity (the free stream and the velocity of the body rates about the moment reference point, without the induced velocity) at the strip quarter-chord point, the leading edge of the strip at its mid span fraction plus $c_j / 4$ in $x$. This is the rule of the lattice strip $C_l$ (see the [rotation rates page](rotation_rates.md)). Without body rates $q_j = q_\infty$. $C_{l, j}$ is `Cl`, and the effective angle $\alpha_{L0} + C_{l, j} / a_0$ uses it. $C_{l, j}^{\infty}$ is `Cl_freestream`, with the same rule as the lattice strips: `Cl_freestream * q_inf * c` is $\rho_\infty V_\infty \Gamma_j$. It stays on $q_\infty$ also with body rates. The strip `Cm_section` is $\mathbf M_{qc,j} \cdot \hat{\mathbf e}_j / (q_j S_j c_j)$. The pressure moment $\mathbf M_{qc,j}$ [N m] is about the strip quarter chord. The local dynamic pressure is the same as for $C_{l,j}$. The strip `Cd_i` stays on $q_\infty$ also with body rates: it is a part of the total induced drag, which uses $q_\infty$. With body rates $C_{l, j} = C_{l, j}^{\infty} \, (V_\infty / \lVert \mathbf{U}_{qc, j} \rVert)^2 \, w_j c_j / S_j$. A yaw rate changes $\lVert \mathbf{U}_{qc} \rVert$ to first order in $r y / V_\infty$, so the two coefficients then differ by a relative amount of about $2 \lvert r y \rvert / V_\infty$ at the span station $y$.

Without body rates, $C_{l,j}^{\infty}/C_{l,j}=S_j/(w_j c_j)$ for nonzero strip lift.
The coefficients agree when the chord at the mid span fraction equals
the mean of the two edge chords. This holds for a constant chord and
for a linear taper with uniform spacing. With cosine spacing, the
midpoint in the spacing parameter can differ from the geometric
midpoint of the strip. On a tapered wing this changes the chord in
the denominator. The strip coefficient `Cl` uses the actual strip area.
The coefficient `Cl_freestream` preserves the lift per unit span
identity of the lattice strips.

:::{include} ../_measured.inc
:start-after: <!-- tip-lift:start -->
:end-before: <!-- tip-lift:end -->
:::

#### Yaw damping from pressure

At zero sideslip, let $\hat r = r_s b_{\rm ref}/(2 V_\infty)$ be the
stability yaw rate. A prime denotes a derivative with respect to $\hat r$
at zero rates. Apply $p=-r_s\sin\alpha$ and $r=r_s\cos\alpha$ in body
axes. This is the rotation from stability axes to body axes about the
lateral axis through $\alpha$ (B. Etkin and L. D. Reid, *Dynamics of
Flight: Stability and Control*, 1996, chapter 4, stability axes; section
number: to be checked). The component of the local onset along the free
stream changes by $-r_s y$, where $y$ is the lateral arm of the panel
centroid [m].
The pressure equation then gives

$$
C'_p=-\frac{4y}{b_{\rm ref}}
     -\frac{2}{V_\infty^2}\mathbf V_{\rm surf}\cdot\mathbf V'_{\rm surf}.
$$

Use the area centroid for the moment arm [m]. Let $x_s$ increase aft
along the free stream. With $\mathbf F'_i=-q_\infty A_i C'_{p,i}\hat{\mathbf n}_i$
[N], the near-field derivative is

$$
C_{n_r}=\frac{\sum_i(y_i F'_{x_s,i}-x_{s,i}F'_{y,i})}
                   {q_\infty S_{\rm ref} b_{\rm ref}}.
$$

This is the derivative of $C_n\cos\alpha-C_l\sin\alpha$.
It includes the side force on the tip caps. The derivative of
`Cn_trefftz` below measures the yawing moment of the wake drag alone.
Do not add it to the pressure moment. The two estimates can differ,
especially on a swept wing with a long arm for the side force.

### Trefftz-plane induced drag

Far-field induced drag is computed in the Trefftz plane, normal to the wake direction (the body $x$ axis in free air, the free stream in ground effect), from the trailing vortex sheet circulation $\Gamma_s = \mu_{w, s}$. Each strip trailing edge is projected on the plane; its ends carry 2D point vortices $\pm \Gamma_s$, with $+\Gamma_s$ at the end with the larger projection on $\hat{\mathbf{n}}_w \times \hat{\mathbf{d}}$ (strip normal on the upper side, wake direction). The strip ends at one trace node (a shared mesh node, or coincident ends) are merged into one vortex with the net circulation jump, as the trailing legs of a vortex lattice, and each node has one core radius $r_{c, v} = 0.01 \, \min l_s$ from the shortest strip adjacent to the node. For this core, $l_s$ is the 3D length of the trailing-edge segment of strip $s$ before projection. Two vortices with different cores at one node do not cancel: next to a narrow strip (a control-surface edge of the mesh builder) they give a false wash proportional to the full strip circulation. In ground effect the image vortices (reflected nodes, opposite circulation, taking the core radius of their source node) add their normal wash. The normal wash $w_{n, s}$ at the control-point span fraction $\mathbf{q}_s = \mathbf{p}_{l, s} + f_s (\mathbf{p}_{r, s} - \mathbf{p}_{l, s})$ of each projected segment (the span fraction of the control points of the vortex lattice from the spacing parameter, or $0.5$ when no spacing metadata is present; a method choice for consistency with the lattice Trefftz rule, with a measured spanwise order between 1 and 2, see the [3D panel method chapter](panel3d.md)) follows from the 2D Biot-Savart law with the squared distance $r^2 + r_{c, v}^2$ (see the [3D panel method chapter](panel3d.md) for the node rule):

```{math}
D_i = -\frac{1}{2} \rho_\infty \sum_{s=1}^{N_{\text{strips}}} \Gamma_s \, w_{n, s} \, l_s, \qquad
C_{Di, \text{trefftz}} = \frac{D_i}{q_\infty S_{\text{ref}}}.
```

The in-plane normal is $\hat{\mathbf{d}} \times (\mathbf{p}_r - \mathbf{p}_l) / l_s$, so the product $w_{n, s} \, l_s$ uses the length of the segment projected on the Trefftz plane, also for sweep and dihedral.

#### Yawing moment of the induced drag

The Trefftz plane also gives `Cn_trefftz`, the yawing moment of the induced-drag distribution, in stability axes. It is a far-field diagnostic next to the near-field `Cn`, with the rule of the vortex lattice (see [Forces and moments](forces_and_moments.md), section *Far-field lateral diagnostics*). The induced drag of each strip, $D'_s = -\tfrac{1}{2} \rho_\infty \Gamma_s w_{n, s} l_s$ [N] (the terms of the sum above), acts along the free stream $\hat{\mathbf{u}}$ at the strip evaluation point $\mathbf{q}_s$. The arm $\mathbf{a}_s$ is the vector $\mathbf{r}_s$ from the moment reference point to $\mathbf{q}_s$, projected on the Trefftz plane: $\mathbf{a}_s = \mathbf{r}_s - (\mathbf{r}_s \cdot \hat{\mathbf{d}}) \hat{\mathbf{d}}$. With the lift direction $\hat{\mathbf{L}}$ (the stability $z$ axis, up in the geometry axes):

```{math}
C_{n, T} = -\frac{\sum_s \left( \mathbf{a}_s \times D'_s \hat{\mathbf{u}} \right) \cdot \hat{\mathbf{L}}}{q_\infty S_{\text{ref}} b_{\text{ref}}}
= \frac{\sum_s D'_s \, y_s}{q_\infty S_{\text{ref}} b_{\text{ref}}},
```

where $y_s$ is the lateral arm along the wind-axis side direction. More drag on the right wing gives $C_{n, T} > 0$ (nose right), the AVL sign of `Cn`. The far-field drag and its distribution are those of the Trefftz-plane analysis (E. Trefftz, 1921; Katz and Plotkin, 2001; Drela, 2014). In ground effect the normal wash includes the image vortices; the image strips carry no moment. A symmetric flow on a half mesh (no sideslip, roll rate or yaw rate) gives 0 exactly, as in the lattice. The single-condition, batch and pressure Kutta paths use the same equations; the GPU batch path computes the strip terms $\Gamma_s w_{n, s} l_s$ and the strip circulations $\Gamma_s$ on the device in float64 and the moment on the host. The viscous strip coupling (`viscous_panel3d`) computes `Cn_trefftz` and `CY_farfield` from its coupled wake strengths with the same equations; its post-stall branches carry their own values.

The Trefftz plane also gives `CY_farfield`, the side force of the trailing vortex sheet, in wind axes (positive to the right), with the rule of the vortex lattice. The strip trace $\mathrm d\mathbf s_s$ goes from the $-\Gamma_s$ end to the $+\Gamma_s$ end (along $\hat{\mathbf{n}}_w \times \hat{\mathbf{d}}$) and is projected on the Trefftz plane. Its Kutta-Joukowski force is

$$
\mathbf F_s = -\rho_\infty V_\infty \Gamma_s \, (\hat{\mathbf{u}} \times \mathrm d\mathbf s_s), \qquad
C_{Y, \text{ff}} = \frac{\sum_s \mathbf F_s \cdot \hat{\mathbf{y}}_w}{q_\infty S_\text{ref}}, \qquad \hat{\mathbf{y}}_w = \hat{\mathbf{L}} \times \hat{\mathbf{u}}
$$

(Trefftz, 1921; Katz and Plotkin, 2001; Drela, 2014). The minus sign: with the doublet sign of the solver, a strip that lifts towards its upper side $\hat{\mathbf{n}}_w$ has $\Gamma_s = \mu_u - \mu_l < 0$, so $-\Gamma_s$ is the circulation of the Kutta-Joukowski law ($\hat{\mathbf{u}} \times \mathrm d\mathbf s_s$ points along $\hat{\mathbf{n}}_w$). The induced drag and `Cn_trefftz` are quadratic in $\Gamma_s$, so this sign does not enter them. The same sum along $\hat{\mathbf{L}}$ gives the lift of the wing (within 2 %; a check in the tests). A planar wing has no trace component normal to its plane, so `CY_farfield` is 0 for a planar wing in sideslip and with rates; the side force comes from dihedral and from fins. The ground images do not enter (the force on the real sheet), as in the lattice. A symmetric flow on a half mesh gives 0 exactly. All paths that give `Cn_trefftz` also give `CY_farfield`.

Properties of the free-air value. The free-air wake follows the body $x$ axis, so the Trefftz plane is the $y$-$z$ plane. On a planar wing in sideslip the side onset lies in the plane of the wing, the circulation stays symmetric and `Cn_trefftz` is 0. A vortex lattice with the wake along the free stream gives a value that is not zero there, because its wake turns with the sideslip; with the wake along the body $x$ axis (`wake_alignment="body"`) it also gives 0. With dihedral, and with roll and yaw rates, the circulation is antisymmetric and the value agrees with the lattice (checks below). `Cn_trefftz` does not use the surface gradient, so it does not have the coarse-mesh leading-edge error of the near-field `Cn` (see *Envelope*).

Checks (`tests/test_panel3d_trefftz_yaw.py`): the value equals an independent sum $\sum_s D'_s y_s / (q_\infty S b)$ of the wake strips on half and full meshes; a roll rate $p > 0$ gives $C_{n, T} > 0$ and a yaw rate $r > 0$ gives $C_{n, T} < 0$, and the opposite rate gives the opposite value; a symmetric flow gives 0; on a NACA 0006 wing of aspect ratio 8 (16 x 16 mesh) the yaw-rate, roll-rate and dihedral-sideslip values agree with the lattice `Cn_trefftz` within 10 % (Morino and pressure Kutta; the tolerance and the measured values are in the test); the GPU batch and single-condition paths agree with numpy (float64 to $10^{-10}$, float32 to its rounding floor). `tests/test_panel3d_rotation_pressure.py` compares the far-field yaw damping $C_{n_r}$ (central difference of `Cn_trefftz` in the stability yaw rate) with the lattice.

Checks of `CY_farfield` (`tests/test_panel3d_trefftz_side_force.py`): the value equals an independent Kutta-Joukowski sum over the wake strips on half and full meshes, and the same sum along the lift direction gives the pressure lift within 2 %; on a wing with 10 deg dihedral, sideslip $\beta > 0$ and a roll rate $p > 0$ give $C_{Y, \text{ff}} < 0$ and a yaw rate $r > 0$ gives $C_{Y, \text{ff}} > 0$ (the lattice has the same signs), and the opposite onset gives the opposite value; a planar wing and a symmetric flow give 0; on the NACA 0006 wing of aspect ratio 8 with 10 deg dihedral (16 x 16 mesh) the sideslip, yaw-rate and roll-rate values agree with the lattice `CY_farfield` (wake along the body $x$ axis) within 10 % (Morino and pressure Kutta; the measured values are in the test); the viscous coupling gives the inviscid values for the identity polar; the GPU batch and single-condition paths agree with numpy (float64 to $10^{-10}$, float32 to its rounding floor).

Float32 floor. On the GPU in float32, the doublets of a full-mesh solve are not symmetric to rounding. A case that is 0 in exact arithmetic then gives about $10^{-8}$ in `Cn_trefftz` and $10^{-7}$ in `CY_farfield`. Example: the planar NACA 0006 wing of aspect ratio 8 at $\beta = \pm 5$ deg (full mesh; `Cn_trefftz` is 0 in exact arithmetic, see above) gives $8.1 \times 10^{-8}$ for both signs of $\beta$ on the 24 x 24 mesh in float32, and about $2 \times 10^{-15}$ in float64 on the CPU and the GPU. The automatic backend can select the float32 GPU for this mesh size. These values are far below the floors of the near/far trust rule.

Trust. The 3D panel trust score applies the near-field and far-field lateral rule of the lattice (`ventorum.core.trust.near_far_lateral_warnings`, see [Forces and moments](forces_and_moments.md)): `CY` against `CY_farfield` in wind axes, and the near-field `Cn` in stability axes against `Cn_trefftz`, with the same floors. The viscous coupling compares the side force only, as the lattice coupling: the section profile drag of the two wing halves differs in sideslip and with a yaw rate and gives a real near-field yawing moment that the inviscid far field cannot contain. On the NACA 0006 wing of aspect ratio 8 (16 x 16 mesh, alpha 4 deg) the rule does not fire for the yaw rates $\hat r = 0.01$ and $0.05$, for sideslip up to 5 deg on the planar wing, and for sideslip 5 deg and a yaw rate on the wing with 10 deg dihedral. On the planar wing in sideslip the body-axis Trefftz plane gives `Cn_trefftz` = 0 (see above), and the near-field `Cn` grows with $\beta$: at 5 deg the difference is 0.95 times the Cn floor, and at 8 deg the Cn warning fires, as for the lattice with either wake alignment. At 10 deg the near-field side force of the thick wing (0.00102) is above the `CY` floor, so the `CY` warning fires instead; the thin lattice stays below that floor. In sideslip the warning text says that this difference is expected on a planar wing. With a roll rate the near-field and far-field `Cn` have opposite signs in both solvers, and the Cn warning fires for both. The numbers come from a study script (not in the repository) that runs `vt.analyze` on these cases; the tests check the cases that must not fire. The study values were measured on 2026-11-11.

The viscous-coupling trust statement above predates the correction that added profile-drag moments to the viscous panel result. It has not been measured again after that correction.

## Computational backends

Ventorum-3DP supports three computational backends:
- `"numpy"`: Reference vectorised kernel evaluations and the selected CPU LU solver.
- `"numba"`: JIT-compiled CPU kernels executing identical formulas with multithreaded loops and the selected CPU LU solver.
- `"gpu"`: GPU pipeline using NVIDIA Warp kernels for matrix assembly (one thread per panel-target pair) and PyTorch `torch.linalg.lu_factor` / `lu_solve` on the device. Unit onset solves are batched in a single call. Matrix assembly runs in float64; the matrices are kept, factorized and solved in the selected precision (float32 or float64). The gpu backend does no factorization on the CPU and keeps no copy of the matrices on the host. Before each configuration the solver estimates the device memory of its body, mirror and image matrices, systems and factors, and refuses a solve that does not fit (no silent fallback).

Float64 residual of the float32 solve. On the float32 path the system matrix is rounded to float32 after the float64 assembly, so the LU solve gives the solution of a nearby system. After the unit solve of each system, the solver measures the solution against the float64 system: it multiplies the float64 doublet pair matrices of the assembly (body and mirror, and the ground image pair) by the solution in float64, one block of target rows at a time, then adds the float64 wake strips through the trailing-edge fold. During a solve call the assembly keeps its float64 blocks for this product when they fit: in the device memory that is free beyond the memory estimate of the configuration, at most 512 MiB in all, and at most a quarter of the usable device memory for one matrix. The solver drops them before a memory check that does not fit and at the end of the call, so nothing of them stays on the device after the call. Otherwise the product runs the float64 doublet pair kernels again, block by block, and releases each block, so it accumulates $A_{64} x$ without storing $A_{64}$. Both ways give the same blocks and the same products in the same order, so the result does not depend on the choice. The right-hand sides $b = -R$ are the float64 source sums of the assembly. The dispatch record gives $\lVert b_k - A_{64} x_k \rVert_2 / \lVert b_k \rVert_2$ for each unit onset $k$ (`float64_relative_residuals`). The relative residual bounds the normwise backward error of the solution (Higham, 2002, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, chapter 7). With kept blocks the cost is one float64 matrix product per system and, during the call, the device memory of the kept float64 matrix ($8 N^2$ bytes), which the memory estimate does not count because only free memory beyond it is used. Without them it is about one more pass of the doublet kernel per system (no source kernel and no factorization) and one float64 block of rows (at most 64 MiB) of device memory, which the memory estimate already holds for the float32 assembly. The float64 GPU path and the CPU backends do not compute it. When a value is above 1e-4 (`FLOAT32_RESIDUAL_WARNING`, the same limit in free air and in ground effect) or is not finite, the trust of the result gets a warning, with no penalty: the float32 solution is then the exact solution of a system that differs from the float64 system by more than that relative amount, and the loads can have a relative error of that order times the condition number. The measured values of normal cases are 2.6e-7 to 1.65e-5 (the largest in ground effect), so the limit is about six times the largest measured value.

The solver family layer selects the backend with `panel_backend="auto"` as the lattice solvers do (`ventorum.gpu`: device setting, CPU worker threads, and `use_gpu` with the work of the dense systems and the panel-specific cost rule); the precision on the GPU is the selected precision. On the CPU, "auto" runs the compiled Numba kernels (they agree with the numpy reference kernels to round-off), or the numpy reference kernels when Numba is not installed; the dispatch reason names the CPU kernels.

## Mesh convergence and Richardson extrapolation

The module `ventorum.panel3d.convergence` estimates the mesh error of the base mesh (the mesh of the user, $n_s$ spanwise and $n_c$ chordwise panels) with a refinement in each direction separately:
- Chordwise refinement: the chordwise count is multiplied by a constant ratio $r$ (default 1.5) over three or four levels at the base spanwise count. Spanwise refinement: the spanwise count is multiplied by $r$ at the base chordwise count. The base mesh is the first level of both sequences.
- Reason. On a thick wing the chordwise error and the spanwise error of the lift have opposite signs (too little lift from the chordwise discretization, too much from the spanwise one). When both counts grow together, the two errors partly cancel, and the sequence is often not monotonic: a refinement in both directions at once gives no reliable order or Richardson value. Each direction alone has one sign of error, so its sequence is monotonic once that direction is in its asymptotic range.
- For each direction, Ventorum classifies the three finest levels with `ventorum.core.error_bars.coefficient_error_bar` (Roache 1998, Celik et al. 2008). For monotonic convergence, it estimates the observed order $p$. For unequal refinement ratios it uses the fixed-point iteration of Celik et al.
- The Richardson value (Richardson and Gaunt 1927) uses the fine value $f_1$, the medium value $f_2$ and their refinement ratio $r_{21}$. The solver limits the order $p_{\text{used}}$ in this formula to $[0.5, 4.0]$.

```{math}
f_{\text{extrap}} = \frac{r_{21}^{p_{\text{used}}} f_1 - f_2}{r_{21}^{p_{\text{used}}} - 1}.
```

- The grid convergence index (GCI) uses the safety factor $F_s = 1.25$ in the asymptotic range $p \in [0.5, 2.0]$. Below this range, it uses $p_{\text{used}} = 0.5$ and $F_s = 3.0$. In both cases the base mesh error estimate in that direction is $e = F_s \, |f_{\text{extrap}} - f_0|$.
- Above the formal order of 2, the Richardson value is diagnostic only. The fine mesh error bar has a half-width of 3 times the largest adjacent difference among the three levels. Add this half-width to $|f_1 - f_0|$ to estimate the base mesh error. At round-off, or when the order cannot be found, add the half-width of the fine mesh error bar of that state to $|f_1 - f_0|$ (see `ventorum.core.error_bars.coefficient_error_bar`). Oscillatory and divergent sequences give no estimate.
- Separable error model. The error is modelled as the sum of a spanwise and a chordwise term,

```{math}
f(n_s, n_c) = f_\infty + a\, n_s^{-p_s} + b\, n_c^{-p_c}.
```

The chordwise Richardson value is then $R_c = f(n_{s,0}, \infty)$ and the spanwise one $R_s = f(\infty, n_{c,0})$, so the converged value is $f_\infty = R_c + R_s - f_0$. The error estimate of the base mesh is the sum of the two directional estimates, $e = e_c + e_s$. The base error is $f_0 - f_\infty = (f_0 - R_c) + (f_0 - R_s)$, and each directional estimate is at least the distance to its Richardson value, so under the model the sum bounds the base error also when the two errors have opposite signs. This estimate goes to the trust notes when `panel_estimate_mesh_error` is set (`MeshErrorEstimate`, with the convergence of each direction).
- Cost. The study solves the base mesh and $L - 1$ more meshes in each direction ($L$ levels per direction; five meshes for three levels). A directional level multiplies the panel count by about $r$, and the dense LU work grows with the cube of the panel count. The study therefore costs $\sum_k (N_k / N_0)^3$ base solves over the solved meshes, about $1 + 2\,(r^3 + r^6)$ for three levels: about 30 at $r = 1.5$ (four levels add about $2 r^9$, about 107 in total).
- Checks (`tests/test_panel3d_convergence.py`): a constructed separable function with errors of opposite sign (the limit and the orders are recovered exactly); a sphere refined in latitude and longitude against the exact potential flow (Cp max and the axial force of the upstream half: order near 2 in both directions, the Richardson value more than ten times closer to the exact value than the base value, and the estimate covers the exact error); a rectangular wing, whose estimate covers one more level in each direction.

## Solver interface

`PanelMethodSolver` connects Ventorum-3DP to the standard solver API (`solver="panel3d"`):
- Inputs: `Aircraft`, `FlightCondition` (or sequences for sweeps), `SolverSettings`, and an optional `GroundPlane` (keyword `ground`) that replaces `condition.h`. The panel fields of `SolverSettings` are `panel_kutta`, `panel_backend`, `panel_ground_solver` (`"auto"` by default), `panel_wake_length`, `panel_chord_spacing` (cosine by default), `panel_estimate_mesh_error`, `panel_scale_root_thickness` (True by default; the root section of a symmetric surface with dihedral keeps its thickness normal to the local surface, see the panel solver theory page) and `panel_cache` (True by default; keeps the mesh and the factorized systems of the last solves); `panel_gust_froude_krylov` (time march only, False by default; adds the Froude-Krylov load of a uniform gust); `n_chord` is the chordwise panel count per surface (at least 2, 40 when None).
- Outputs: `SolverResult` containing `totals` (`IntegratedResult`), `spanwise` (`SpanwiseResult` strip loads, each panel assigned to the lattice strip whose station planes enclose its centroid, or by the strip index of the mesh builder), surface `cp` distribution, panel options (`details["panel"]`), trust score, and execution `dispatch` records with the counted factorizations.

### Krylov solve in ground effect

The default `"auto"` uses Krylov for CPU ground configurations with Morino Kutta and direct LU elsewhere.
The Krylov option uses
right-preconditioned GMRES for CPU float64 configurations with Morino
Kutta. The first configuration at each reference-point ground height is a direct anchor.
Later configurations use that anchor LU as the right preconditioner and
its corresponding unit-onset solution as the initial guess. Each system
matrix is still assembled. The solver checks the final residual of the
original system against its relative tolerance. A restart length and an
inner iteration cap bound the solve. If any onset fails, the whole
configuration uses direct LU and becomes the new anchor for that reference-point ground height.
The solver keeps only the current anchor factors at each reference-point ground height. It drops
finished work matrices and keeps unit solutions for cached configurations.
Free air, GPU backends and pressure Kutta use direct LU.

The unit onsets of each system run in lockstep. Each onset keeps its own
Arnoldi basis, Hessenberg matrix and Givens rotations. Modified
Gram-Schmidt forms each basis independently. The active columns share
each matrix product and each solve with the anchor LU factors. An onset
that reaches the inner limit leaves the active group. The remaining
onsets continue in their own spaces. The configuration and the dispatch
record count these matrix passes, including the initial, restart and
final true-residual products. Direct solves have no lockstep passes.

The method follows Y. Saad and M. H. Schultz,
["GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric
Linear Systems"](https://doi.org/10.1137/0907058), SIAM Journal on Scientific and Statistical Computing,
and Y. Saad, [*Iterative Methods for Sparse Linear Systems*](https://www-users.cse.umn.edu/~saad/books.html), second edition,
SIAM, chapters on Krylov methods and preconditioned iterations. Specific
page and equation numbers for right preconditioning: to be checked.

## Assumptions

- Steady, incompressible, irrotational potential flow.
- By default, a thin rigid wake along the body axis in free air and along the free stream in ground effect.
- Rigid aircraft geometry and rigid ground plane.
- Attached potential flow without flow separation or stall.

## Envelope

- Use pre-stall conditions at a speed of Mach 0.3 or less. The panel method refuses a positive `FlightCondition.mach`. See the [compressibility envelope](compressibility.md#envelope).
- Closed, watertight surface meshes without self-intersections.
- In ground effect, ground clearance of the body and the wake above zero (ground strikes raise `GroundStrikeError`, a `ValueError`).
- No wake sheet may touch or cross another closed surface. A surface directly behind another surface at the same height can make the initial sheet invalid. Both wake options refuse this case with `ValidityError` (see the panel solver chapter, section *Wake Through Another Surface*). A wake that ends at a body and continues from it (the wake model of B. Maskew, "Program VSAERO theory document", NASA CR-4023, 1987) is not modelled.
- **Chordwise bias.** The low-order scheme (constant-strength source and doublet panels) at a trailing edge with a finite angle gives a lift that is low by about $(55 \text{ to } 85)/n_\text{chord}$ percent, for $t/c$ from 6 to 24 %. At the default `n_chord` of 40 the rule gives a lift 1.4 to 2.1 % low. The 2D panel scheme of the same kind has the same error, so it is a property of the method, not a defect. Each 3D panel result gets a trust note with the bias range for its `n_chord` (no penalty). The Richardson extrapolation in `n_chord` estimates the error of a mesh: see [Run the 3D panel method](../user/how_to_panel3d.md), section *Estimate the chordwise error*.
- **Roll-rate side force.** The flat tip cap has one panel across the thickness and a chordwise-only surface gradient, so a planar wing gets $C_{Y_p} = 0$ by construction of the cap model, not by the physics (see [Body rates](rotation_rates.md), section *Envelope*).
- **Pitching moment of a thin cambered wing.** Refine the chord for
  $C_m$ even if $C_L$ changes little. Compare wings of the same aspect
  ratio at the same reference height. See the
  [quarter-chord moment check](panel3d.md#quarter-chord-moment-of-a-thin-cambered-wing).
- **Coarse-mesh leading-edge speed.** The least-squares fit at a node
  is exact for a field that is linear in the node tangent plane.
  The doublet strength varies rapidly across the nose. On a coarse
  cosine mesh the fit gives too low a speed on the first upper row.
  This changes the leading-edge suction and the axial pressure force.
  The near-field yaw damping is particularly sensitive to this error.
  Refine the chord to resolve the nose. Span refinement alone cannot
  resolve this variation along the chord.

  :::{include} ../_measured.inc
  :start-after: <!-- row-speed:start -->
  :end-before: <!-- row-speed:end -->
  :::

  :::{include} ../_measured.inc
  :start-after: <!-- yaw-damping:start -->
  :end-before: <!-- yaw-damping:end -->
  :::

  To isolate the effect of the node values, keep the solved doublets
  fixed and change only the gradient operator. The pressure moment of
  each panel row then shows which rows give the change in $C_{n_r}$
  between the inverse-distance and least-squares fits. The node values
  can change the base velocity and its rate derivative. With fixed
  doublets, the kinematic term and the wake strengths do not change.
  To compare two cosine meshes,
  sum the pressure moments over the same chord interval on both sides
  of the nose. The first row covers a smaller interval on the finer mesh.

  Use the far-field derivative for the wake drag on coarse meshes.
  For the pressure derivative, refine the chord and the span. Both the
  coarse chord and the spanwise resolution contribute to the difference
  from the lattice. With 16 spanwise panels per semi-span, chord
  refinement alone levels off near the lattice tolerance.
  The test `test_lateral_rate_derivatives_converge_with_the_chord` checks
  the chordwise trend on rectangular and swept tapered wings. On the
  rectangular wing it also refines the span and the chord together. It
  checks that the difference from the lattice decreases on each step,
  and that the finest of these meshes agrees with the lattice at the
  original tolerance.
  The script `validation/document_numbers.py` computes the row speeds
  and the yaw derivatives. The speed check in
  `tests/test_panel3d_rotation_pressure.py` uses the same interpolated
  reference. The yaw-rate tests use central differences.

- **Dihedral breaks.** At a dihedral break inside a surface (a gull wing), the peak of the strip lift at the break grows as the mesh is refined, so the strip loads next to the break are not converged. A break above `ventorum.core.trust.DIHEDRAL_BREAK_NOTE_DEG` (5 deg) gives a trust note (no penalty). Use the integrated loads.

## Implementation

- Mesh generation and quality: `ventorum.panel3d.mesh.PanelMesh`, `mesh_aircraft`, `check_mesh`.
- Influence kernels: `ventorum.panel3d.kernels`, `ventorum.panel3d.kernels_numba`, `ventorum.panel3d.kernels_warp`.
- Wake geometry and shedding: `ventorum.panel3d.wake.PanelWake`, `build_wake`, `check_wake_crossing`.
- Kutta conditions: `ventorum.panel3d.kutta.solve_pressure_kutta`.
- Image systems and symmetry: `ventorum.panel3d.images`.
- Core solver: `ventorum.panel3d.solver.PanelSolver`, `PanelResult`.
- Post-processing: `ventorum.panel3d.post`.
- GPU acceleration: `ventorum.panel3d.gpu`.
- Convergence studies: `ventorum.panel3d.convergence.panel_mesh_convergence`.
- Solver adapter: `ventorum.solvers.panel3d.PanelMethodSolver`.

## Verification

The [verification report](../verification_report.md) has these cases of the 3D panel method:

- [V11](../verification_report.md): sphere against the exact potential flow (Lamb), with the flow across and along the pole axis of the mesh: largest and rms Cp error on two meshes, and the net force (d'Alembert).
- [V12](../verification_report.md): tri-axial ellipsoid at oblique onset against the exact surface speed (Lamb): error away from the tips on three meshes, and the observed order of the tip error.
- [V13](../verification_report.md): thin-wing limit of a rectangular wing of aspect ratio 8: NACA 0006 to 0024 sections, CL, Cm and CDi extrapolated to zero thickness, against the vortex-lattice method on the same planform.
- [V14](../verification_report.md): ground effect by images against a free-air solve of the body and an explicit mirror mesh (Cp, CL and Cm at round-off level).

The 3D panel method implementation is also verified by tests in the test suite:
- Kernel parity and asymptotic limits: `tests/test_panel3d_kernels.py`, `tests/test_panel3d_backends.py`.
- Far-field multipole expansions (order of the per-pair error, lift with spanwise refinement against exact integration, backend parity): `tests/test_panel3d_far_field.py`.
- Mesh construction and control surface deflections: `tests/test_panel3d_mesh.py`, `tests/test_panel3d_controls.py`.
- Potential flow solution, unit onsets, surface gradient and Trefftz drag (sphere in two orientations, ellipsoid on all panels, stored free-air run, factorization count): `tests/test_panel3d_solver.py`.
- Wake sheets through another surface (refused tandem, unchanged offset tandem, wing and tail, biplane): `tests/test_panel3d_wake_crossing.py`.
- Symmetry plane and ground effect images (explicit mirror with the free-stream wake, Trefftz drag with images, bank and sideslip on a half mesh): `tests/test_panel3d_images.py`.
- Iterative pressure Kutta condition (stored Morino run, asymmetric half mesh against the full mesh): `tests/test_panel3d_kutta.py`.
- Mesh convergence and Richardson extrapolation: `tests/test_panel3d_convergence.py`.
- Refinement regressions (open trailing edge with chordwise refinement, dihedral root strip with spanwise refinement): `tests/test_panel3d_refinement.py`; flapped wing with spanwise refinement: `tests/test_panel3d_controls.py`.
- Solver family integration, settings, ground plane, strip map and trust scores: `tests/test_panel3d_factory.py`.
- GPU pipeline parity (when CUDA is available): `tests/test_panel3d_gpu.py`.
- Yawing moment of the Trefftz-plane induced drag (`Cn_trefftz`: independent strip sum, sign, lattice parity, all paths, GPU): `tests/test_panel3d_trefftz_yaw.py`.
- Side force of the Trefftz plane (`CY_farfield`: independent Kutta-Joukowski sum, lift sign check, sign, lattice parity, all paths, viscous coupling, GPU) and the near/far lateral trust rule: `tests/test_panel3d_trefftz_side_force.py`.

## References

- J. D. Anderson, *Fundamentals of Aerodynamics*, 5th ed., McGraw-Hill, New York, 2011.
- B. Etkin and L. D. Reid, *Dynamics of Flight: Stability and Control*, 3rd ed., Wiley, New York, 1996, chapter 4.
- I. B. Celik, U. Ghia, P. J. Roache, C. J. Freitas, H. Coleman and P. E. Raad, "Procedure for Estimation and Reporting of Uncertainty Due to Discretization in CFD Applications", *Journal of Fluids Engineering*, Vol. 130, No. 7, 078001, 2008.
- M. Drela, *Flight Vehicle Aerodynamics*, MIT Press, Cambridge, MA, 2014.
- J. Blazek, *Computational Fluid Dynamics: Principles and Applications*, 3rd ed., Butterworth-Heinemann, Oxford, 2015, chapter 5.
- G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., Johns Hopkins University Press, Baltimore, 2013, section 5.4.1.
- J. L. Hess and A. M. O. Smith, "Calculation of Potential Flow About Arbitrary Bodies", *Progress in Aeronautical Sciences*, Vol. 8, Pergamon Press, 1967, pp. 1-138.
- J. D. Jackson, *Classical Electrodynamics*, 3rd ed., John Wiley & Sons, New York, 1999, section 4.1.
- J. Katz and A. Plotkin, *Low-Speed Aerodynamics*, 2nd ed., Cambridge University Press, Cambridge, 2001.
- S. A. Kinnas and C. Y. Hsin, "Boundary Element Method for the Analysis of the Unsteady Flow Around Extreme Propeller Geometries", *AIAA Journal*, Vol. 30, No. 3, 1992, pp. 688-696.
- C. L. Ladson, C. W. Brooks, A. S. Hill and D. W. Sproles, "Computer Program To Obtain Ordinates for NACA Airfoils", NASA TM-4741, 1996.
- B. Maskew, "Program VSAERO Theory Document: A Computer Program for Calculating the Non-Linear Aerodynamic Characteristics of Arbitrary Configurations", NASA Contractor Report 4023, 1987.
- L. Morino and C. C. Kuo, "Subsonic Potential Aerodynamics for Complex Configurations: A General Theory", *AIAA Journal*, Vol. 12, No. 2, 1974, pp. 191-197.
- J. N. Newman, "Distributions of Sources and Normal Dipoles Over a Quadrilateral Panel", *Journal of Engineering Mathematics*, Vol. 20, 1986, pp. 113-126.
- L. F. Richardson and J. A. Gaunt, "The Deferred Approach to the Limit", *Philosophical Transactions of the Royal Society of London, Series A*, Vol. 226, 1927, pp. 299-361.
- P. J. Roache, *Verification and Validation in Computational Science and Engineering*, Hermosa Publishers, Albuquerque, NM, 1998.
- D. Shepard, "A Two-Dimensional Interpolation Function for Irregularly-Spaced Data", *Proceedings of the 23rd ACM National Conference*, 1968, pp. 517-524.
- B. L. Stevens, F. L. Lewis and E. N. Johnson, *Aircraft Control and Simulation: Dynamics, Controls Design, and Autonomous Systems*, 3rd ed., John Wiley & Sons, Hoboken, NJ, 2016.
- A. van Oosterom and J. Strackee, "The Solid Angle of a Plane Triangle", *IEEE Transactions on Biomedical Engineering*, Vol. BME-30, No. 2, 1983, pp. 125-126.
- E. Trefftz, "Prandtlsche Tragflaechen- und Propeller-Theorie", *Zeitschrift fuer angewandte Mathematik und Mechanik*, Vol. 1, 1921.
- C. Wieselsberger, "Wing Resistance Near the Ground", NACA TM-77, 1922; translated from *Zeitschrift fuer Flugtechnik und Motorluftschiffahrt*, Vol. 12, No. 10, 1921.

## Time march in free air or over flat ground

The public time functions select this method with
`SolverSettings(solver_type="panel3d")`. The CPU stepper in
`ventorum.panel3d.unsteady` and the CUDA stepper in
`ventorum.gpu.panel_march` use fixed panel
indices. The body can carry moving plain controls. The method follows
L. Morino and C. C. Kuo (1974), L. Morino,
L. T. Chen and E. O. Suciu (1975), and L. Morino and M. Gennaretti (1992).
For time stepping and unsteady pressure, see J. Katz and B. Maskew (1988)
and J. Katz and A. Plotkin (2001, chapter 13).

### Body system and wake

Let $R$ rotate body geometry axes into the mean flight frame. Translation
inputs use the mean wind axes in free air. Over ground, the vertical
axis follows the ground normal. The lateral axis follows its cross
product with the mean stream. The 3-2-1 angles and angle rates use the
convention of the [lattice time march](unsteady_time_domain.md).
In body axes the onset velocity at displacement $\mathbf r$ [m] from the
moving reference point is

$$
\mathbf V_k = R^T(\mathbf V_0+\mathbf v_g-\mathbf v_{\rm ref})
              - (R^T\boldsymbol\omega)\times\mathbf r,\qquad
\sigma=-\mathbf V_k\cdot\hat{\mathbf n}.
$$

The velocities and source strength $\sigma$ are in m/s. The angular
velocity $\boldsymbol\omega$ is in rad/s. The stepper treats a uniform
gust as the opposite rigid translation in the onset. This gives the
added-mass (diffraction) part. The default omits the force of the
background pressure gradient, the Froude-Krylov force, also on a thick
body. `SolverSettings.panel_gust_froude_krylov=True` adds it.

Let the undisturbed gust have velocity $\mathbf v_g(t)$ [m/s] and
acceleration $\mathbf a_g$ [m/s$^2$]. Let the body enclose the volume
$\mathcal V$ [m$^3$] with centroid $\mathbf r_c$ [m], and let
$\mathbf r_p$ be the reference point [m]. The unsteady Bernoulli
equation of the background flow gives the pressure
$p_b=-\rho\,\mathbf a_g\cdot(\mathbf r-\mathbf r_p)$ up to a constant.
The integral over the body is

$$
\mathbf F_{\rm FK}=\rho\,\mathcal V\,\mathbf a_g,\qquad
\mathbf M_{\rm FK}=(\mathbf r_c-\mathbf r_p)\times\mathbf F_{\rm FK}.
$$

The force is the density times the displaced volume times the gust
acceleration, and it acts at the volume centroid. With
$q=\tfrac12\rho V_\infty^2$ and the reference area $S$ [m$^2$] it gives
$C_{L,\rm FK}=2\,(\mathcal V/S)\,({\rm d}w_g/{\rm d}t)/V_\infty^2
=4k\,(\mathcal V/(S c))\,(w_0/V_\infty)$ for a harmonic vertical gust
$w_g=w_0e^{i\omega t}$ and $k=\omega c/(2V_\infty)$. The term is 90 deg
out of phase with the gust velocity. This is the Froude-Krylov and
diffraction split of marine hydrodynamics: the pressure-gradient force on
the displaced volume plus the added-mass force (J. N. Newman, *Marine
Hydrodynamics*, 40th anniversary edition, MIT Press, 2018, chapter 4,
section 4.17, equation (151)).

The march gets the volume and the centroid from the closed surface mesh
by the divergence theorem,
$\mathcal V=\tfrac13\oint\mathbf r\cdot\mathbf n\,{\rm d}S$ and
$\mathcal V\mathbf r_c=\tfrac14\oint\mathbf r\,(\mathbf r\cdot\mathbf n)\,{\rm d}S$.
It takes $\mathbf a_g$ with the same second-order backward difference as
the doublet rate: zero at the first sample, a backward difference at the
second and the three-point formula later. The term is first order only
for a gust that is uniform in space, because a frozen non-uniform gust
has a second-order background acceleration. Thus the term applies to
uniform gusts only; a spatially varying gust field skips the term. For a
gust field the march checks whether its samples (the panel centroids and
the pivot) agree (relative limit $10^{-12}$ of the speed) at every time
level used by the backward difference and inside every step between
those levels. Inside a step it evaluates the field at the samples of the
current level at intermediate times, spaced so that the stream or the
gust front (whichever is faster) moves less than the extent of the
samples along the free stream between two evaluations. A front of a gust
of this package thus cannot cross every sample inside one step unseen.
The front speed of a gust function of the user is not known; the march
then uses the stream speed. If the samples do not agree, the
march gives a trust note and no term; this also excludes a convected
gust front from the difference. In ground
effect the integral stays over the real body, since the ground does not
change the volume. A normal uniform gust still violates the ground
boundary condition, as described below. In free air the gust convects
the wake with the same relative displacement as that translation. Over
ground a vertical gust does not change the height of the body or the
wake.

With fixed controls, the real body doublet matrix $C$, source operator
$B$ and surface gradient are fixed. For rigid motion and uniform gusts the solver
assembles the six columns of $-B\sigma$ for unit translations and
rates once. In free air it factors $C$ once. Let $E$ take the upper
minus lower doublet jump at each trailing edge. Let $D$ contain the
influences of the attached wake row. With $b$ equal to the source
right-hand side minus the potential of the older rows, the Morino
condition gives

$$
(C + DE)\mu=b,\quad y=C^{-1}b,\quad Z=C^{-1}D,\quad
(I+EZ)g=Ey,\quad \mu=y-Zg .
$$

This is the Woodbury identity. The small system has one unknown per
strip. The new row carries $g=E\mu$ [m$^2$/s] at the current time.
Each older row keeps its strength at release. A body without a
trailing edge needs only the solve for $y$.

Let $\mathbf e_n$ be a trailing-edge point [m] and let
$\mathbf a_n$ be the wake displacement [m] over the last step.
The attached row ends at the shed line

$$
\mathbf s_n = \mathbf e_n +
f(\mathbf e_{n-1}+\mathbf a_n-\mathbf e_n),\qquad f=0.25 .
$$

For a fixed wing in a uniform stream the length is $V_\infty\Delta t/4$.
This places the shed vorticity in the range given by Katz and Plotkin
(2001, chapter 13). The same fraction sets the lattice closure when
the last panel length equals the wake step. The row between
$\mathbf s_n$ and $\mathbf s_{n-1}+\mathbf a_n$ carries $g_{n-1}$.
Thus the change in circulation lies on the current shed line. Each
older row moves with the free stream and the local gust. In free air,
body alignment uses the same mean speed along the mean body $x$ axis.
For a uniform gust, the stepper
integrates the added displacement with Simpson's rule.
There is no wake roll-up. The solver uses the steady flat-panel projection
for each wake quadrilateral. Use motions for which the wake stays clear
of the body. The steady starting sheet has a crossing check. The moving
sheet has no general crossing check.

An impulsive start has no wake at the first sample. The next sample
has only the attached row. A steady start uses one panel per strip
with the steady solver's wake length [m]. It follows the body axis
in free air and the stream parallel to the ground over a plane. The stepper solves
the mean condition without motion or gust. If a disturbance starts
at time zero, this steady solution supplies the previous sample. The
gust is zero before time zero, including at the preceding half step.
While the wing stays at rest and convection is along that sheet, the
stepper keeps the finite sheet compressed. This keeps its downstream
end at the steady cut. At release the part aft of the initial shed line
moves as one row. The initial shed line lies at most as far aft as the
steady cut. In free air at nonzero incidence or sideslip, free-stream convection
moves the initial sheet away from the body axis. The loads can then
change even on a fixed wing. Use body alignment for a steady comparison.

### Spatial gusts and wind shear

The field uses the [lattice gust convention](unsteady_time_domain.md).
It receives points in mean geometry axes [m] and time [s]. It returns
one velocity vector [m/s] per point. The stepper binds the mean flow
and plane to a gust object without changing the original object.
It samples the gust at the moving pivot for the load report. At each
body collocation point $\mathbf x_i$ the field gives a separate onset
and source increment

$$
\sigma_{g,i}=-\hat{\mathbf n}_i\cdot R^T\mathbf v_g(\mathbf x_i,t).
$$

These increments need not lie in the span of the six unit sources.
For a field the stepper retains $B$ and applies it to the total source
vector. The local onset also enters both speeds in the pressure equation.
A rotational shear is a prescribed velocity field. The method does
not solve for the evolution of the vorticity in that shear.

The stepper advances the previous trailing edge, the previous shed
line and all older wake corners with the lattice march's fourth-order
Runge-Kutta rule. Each stage samples the field at its own positions
and time. The quarter-step construction above then uses the advected
edge. In ground effect only the component of the gust parallel to the
ground moves those points. The body receives the complete prescribed
gust. The solver images the perturbation flow. A prescribed gust with
a normal velocity at the plane can violate the ground boundary condition.
Because the normal gust component does not move the wake over ground,
a ground run does not approach the free-air run with the same gust
as the height increases: the two wakes differ by the time integral of
the normal gust velocity. This difference is second order in the
ratio of gust speed to flight speed.

### Moving ground images and symmetry

Supply the fixed ground plane in mean geometry axes, as in the lattice
stepper. Let the plane satisfy $\mathbf k\cdot\mathbf x=o$ with unit
normal $\mathbf k$. Let $\mathbf p$ be the mean pivot and $\mathbf a$
its displacement [m]. The plane in body axes has

$$
\mathbf k_b=R^T\mathbf k,\qquad
o_b=o-\mathbf k\cdot(\mathbf p+\mathbf a)+\mathbf k_b\cdot\mathbf p .
$$

The stepper checks all body nodes before it samples a gust or changes
the wake. Contact or penetration raises `GroundStrikeError`. Convection
is parallel to the ground. The new shed line lies between the current
edge and the advected old edge, so it also stays above the plane.

Reflect each body panel and each wake panel in this plane. Reverse
the corner order to keep the outward normal. The image has the same
strength as the real panel (Katz and Plotkin, 2001, chapter 13).
For each new relative pose the stepper assembles the image operators.
The CPU factors $C+C_{\rm img}$ by direct LU. The CUDA solver can
reuse an earlier factorization. Both use the source term
$-(B+B_{\rm img})\sigma$ and subtracts both the real and image
potentials of every shed row. The Woodbury solve uses $D+D_{\rm img}$
for the attached row. Motion parallel to the plane leaves the body
factors valid. The wake can still change.

The private builder accepts a declaration of longitudinal motion
because it receives future poses one at a time. For a symmetric
aircraft, centred pivot, symmetric flow and symmetric controls, it
can then fold the left body and wake onto the right half. The fold
includes their ground images. The stepper checks gust symmetry on
both sides at each sample. Lateral motion, roll, yaw and asymmetric
gusts require a full mesh. The surface gradient uses the reconstructed
doublets across the root. Pressure integration and strip lift cover
both halves.

### Pressure and loads

The external perturbation potential is $-\mu$. The chain rule along a
moving body point gives the pressure coefficient

$$
C_p=\frac{\|\mathbf V_k\|^2-\|\mathbf V_{\rm surf}\|^2+2\dot\mu}
          {V_\infty^2}.
$$

Here $\mathbf V_{\rm surf}$ [m/s] is the tangential onset minus the
surface gradient of $\mu$. The derivative follows the same panel.
With no previous sample the derivative is zero. With one previous
sample the stepper uses a backward difference. This includes a
disturbance at time zero after a steady start. Later samples use
$(3\mu_n-4\mu_{n-1}+\mu_{n-2})/(2\Delta t)$ [m$^2$/s$^2$].

The pressure force acts at each panel's area centroid. The stepper
rotates the net force [N] and moment [N m] about the moving reference
point into the mean flight frame. It projects forces on the mean wind
axes and moments on the mean body axes. Drag comes from pressure
integration. The steady Trefftz construction does not include the
energy of the shed spanwise vorticity.

### Unsteady pressure Kutta condition

The default `panel_kutta="morino"` gives the linear wake jump above.
With `panel_kutta="pressure"`, the solver uses the iterative pressure
condition of S. A. Kinnas and C. Y. Hsin (1992) at every sample. The
attached row carries $g=E\mu+\delta$ [m$^2$/s]. Each older row keeps
its corrected strength. With the same body and image factors as in the
Morino solve, the response to the corrections is

$$
H=-(C+DE)^{-1}D=-Z(I+EZ)^{-1},\qquad
\mu=\mu_{\rm Morino}+H\delta .
$$

Before the first row of an impulsive start, $D=0$. The body doublets
then have zero sensitivity. The direct correction in the edge fit
still acts on the velocity. The march stores no wake row at that sample.
For a compressed steady sheet at rest the time derivative is zero.
If motion starts at time zero, the corrected steady sheet supplies
the previous doublets and the strength of the first material row.

At a common edge use the {ref}`edge potential of N. Bose (1994) <pressure-closure-at-a-wing-tip>`
with the same three-dimensional fit as in the steady solver. Choose
the side with the higher attainable pressure at Morino. Include the
current backward difference in that pressure. For a grid that slides
over the material, let $\mathbf d=\mathbf w-\mathbf u$ [m/s] as in
the control model below. Subtract $\mathbf d$ from both velocities in
the pressure equation to include the grid correction when selecting
the side. Keep the side fixed during Newton iteration.

Let $\mathbf g_{it}$ [1/m] be the fitted gradient of column $t$ of
$H$. The fit includes the direct derivative of the edge correction.
The rate on a moving panel has derivative
$aH_{it}-\mathbf d_i\cdot\mathbf g_{it}$ [1/s]. The coefficient $a$
is zero without history, $1/\Delta t$ with one previous sample and
$3/(2\Delta t)$ with two. For a rigid panel $\mathbf d=0$. With
$[f]_s=f_{u(s)}-f_{l(s)}$, the jump and its Jacobian are

$$
R_s=[C_p]_s,\qquad
J_{st}=\frac{2}{V_\infty^2}
\left[(\mathbf V_{\rm surf}-\mathbf d)\cdot\mathbf g_t+aH_t\right]_s .
$$

Newton starts at zero correction. The {ref}`outflow root and line search <choice-of-the-outflow-root>`
use the full unsteady jump. The test is $\max_s |R_s|<10^{-6}$.
The final surface pressures and integrated loads use the fitted
velocity. A failed step keeps the last iterate and adds a trust note.
The trust score then gets the non-convergence penalty of the steady
solver.
Only accepted samples enter the diagnostics. A free-flight retry
restores the corrected wake strength and both doublet histories.

`tests/test_panel3d_unsteady_kutta.py` checks the Jacobian by central
differences, compares a held sheet with the steady solver and checks
the pressure jump on NACA 0012 and 0018 wings in pitch and heave.

### Sealed moving controls

The private aircraft builder takes the names of the controls that can
move. The aircraft deflections give the trim angles [rad]. Each sample
can supply an absolute angle [rad] and an angular rate [rad/s] for
each name. The defaults are the trim angle and zero rate. Controls
with the same name keep their own hinge lines. A command at time zero
after a steady start releases the wake from the trim trailing edge.

The rig uses the [steady plain flap](panel3d_controls.md) with the hinge
at mid thickness (H. Glauert, 1927). Positive deflection lowers the
trailing edge on a horizontal wing. A linear spanwise ramp seals each
side edge over 0.2 local chords, subject to the steady limits on the
available span. The ramp is a Ventorum approximation. It has no slot
or separate side face. The flat caps close the tips.

The steady builder normally omits neutral controls. On a private copy,
the rig uses the smallest positive normal float64 angle at zero to
retain the hinge station and both ends of every ramp. The resulting
rotation is below mesh precision. The rig takes only the new node
coordinates from subsequent steady meshes. It checks the panel and
wake connectivity before it accepts a pose. The same panel index then
identifies all samples for the backward difference, even across zero.

At station $j$, let $\mathbf H_j$ [m] be the midpoint of the two neutral
hinge nodes. The steady mesh rotates the trailing edge exactly. Its turn
from neutral to a known positive angle gives a signed unit axis
$\mathbf a_j$ and the local fraction $f_j$ of the command. This includes
the ramp and the sign on the left wing. On the aft side of the hinge,
the material velocity relative to the rigid body is

$$
\mathbf u_j=f_j\dot\delta\,\mathbf a_j\times(\mathbf x_j-\mathbf H_j).
$$

Use zero on the fixed side. Average the velocities at the distinct
corners of a panel to obtain $\mathbf u$ [m/s]. This gives the hinge
velocity at the collocation point for a rigid turn. It also interpolates
the two station velocities across a transition.

The steady section construction resamples the rotated outline. Thus the
grid can slide over the material, especially at the hinge, the ramps
and the closing panels. Let $\mathbf w$ [m/s] be the derivative of the
collocation point in body axes. For each moving hinge, differentiate
the corner positions with respect to its angle. Multiply by the rate,
sum over hinges and average over the distinct corners. The centred
difference uses an angular step of $\epsilon^{1/3}$ rad for float64
machine precision $\epsilon$. This balances the second-order truncation
error and the round-off error of the subtraction. At a travel limit
use the second-order inward difference. This calculation needs no
future sample and no additional flow solve.

The resampled panels do not turn exactly as a rigid flap, mainly at
the hinge notch. There the normal parts of $\mathbf w$ and the rigid
hinge velocity differ by a few percent of the trailing-edge speed.
Thus replace the normal part of the hinge velocity with that of the
grid,

$$
\mathbf u\leftarrow\mathbf u+\mathbf n\,[(\mathbf w-\mathbf u)\cdot\mathbf n].
$$

The sources then match the normal velocity of the discrete moving
surface. The tangential part of $\mathbf u$ stays the hinge velocity.
Subtract $\mathbf u$ from the rigid onset to get $\mathbf V_k$ for the
source strength and the two speeds in the pressure equation.

The stepper does not calculate the rates from the commanded angles.
The caller supplies rates that agree with the angle history. An angle
change with a zero rate moves the surface without hinge velocity.

The derivative along the grid is $\dot\mu_g$ [m$^2$/s$^2$]. Apply the
chain rule to the external potential $-\mu$ (Morino and Gennaretti,
1992, Katz and Plotkin, 2001). The pressure becomes

$$
C_p=\frac{\|\mathbf V_k\|^2-\|\mathbf V_{\rm surf}\|^2+
  2\left[\dot\mu_g-(\mathbf w-\mathbf u)\cdot\nabla_s\mu\right]}
  {V_\infty^2}.
$$

After the replacement $\mathbf w-\mathbf u$ is tangential. The correction
vanishes where the grid follows the material. Use the collocation point
for this derivative and the area centroid for the moment arm.

The hinge rates require the full source operator $B$. For a change in
angle, recompute the rows of $B$ and $C$ for panels with moved corners.
Recompute their columns in the remaining rows. A symmetric full mesh
can reuse real body entries under simultaneous reflection of target
and source. The two sides still have independent unknowns. At a fixed
ground plane in body axes, update the same blocks of the image matrices.
If the plane also changes, rebuild the image matrices. The CPU factors
the new system by direct LU. A change of rate alone leaves the factors valid.

Update the sparse gradient rows of moved panels and their corner
neighbours. Include the surrounding panels in each fit. Retain the
complete root section for a swept nose stencil. The attached wake row
follows the moved trailing edge. Rows already shed retain their own
geometry and strength as they convect.

Use separate control edges and $|\delta|\leq 30$ deg. Adjacent active
controls and opposite deflections at a common root would need a gap
closure whose triangle count can change. The moving rig refuses these
cases. It also refuses two active controls on a surface if their
facing transitions overlap, that is if the gap in span parameter is
less than the sum of the two half transition widths. The steady builder
shortens overlapping transitions to the gap, and a small gap gives
sliver panels and incorrect loads. A declared antisymmetric control
needs a full mesh even at neutral. The local rotation assumes a fixed section plane. The checks
do not cover a fold guard that changes this plane during motion.
The method assumes attached inviscid flow and a prescribed
wake. The geometry range does not establish accuracy at large angles.

### CUDA panel march

The host prepares the mesh, control geometry and motion. The CUDA
solver keeps the wake, source and doublet operators, sparse surface
gradient and doublet histories on the device. It projects each shed
quadrilateral onto its panel plane. It applies the solid angle of
A. van Oosterom and J. Strackee (1983) and the same far expansion as
the steady solver. It sums the potentials in blocks. Reflection of the
target gives the image contribution without a second wake. Only the
attached row needs a matrix of wake influences.

The solver advances the wake with the same Runge-Kutta stages as the
CPU. It evaluates the sharp front and the cosine pulse on the device
at the wake nodes. Python gust functions receive host arrays. Their
velocities return to the device for the integration. The solver computes
the time difference, pressure, forces and moments on the device. The
flight equations receive the integrated loads. A request for strengths
also returns the final surface fields and wake. A device release during
a march saves the state on the host until the next use.

The Woodbury update (M. A. Woodbury, 1950) uses the current attached
row at every step. When the body or its image changes, the solver
uses the previous body LU and the new row as a right preconditioner
for GMRES (Y. Saad and M. H. Schultz, 1986). It checks the true
residual. If the iteration fails, it factors the current body system
and repeats the direct solve.

For pressure Kutta the device solves for the source column and the
columns of $-D$ with the same factors. The host receives the rows of
the edge gradient stencil and solves the small Newton system. The
device applies the corrections to the body doublets, the surface
gradient and the new wake row. The residual check includes each
sensitivity column with its own right-hand side norm.

The automatic device estimate counts one body configuration for rigid
motion in free air. It allows one per sample for a moving control or
ground images. If the device memory check fails, automatic selection
uses the CPU in float64 and records the reason. An explicit GPU request
retains the memory refusal. Both histories of an indicial difference
use the same device.

For a float32 LU, iterative refinement follows N. J. Higham
(*Accuracy and Stability of Numerical Algorithms*, second edition,
chapter 12). The direct solve uses two corrections. Each solves for
the defect with the same factors. The original operator, right-hand
side, residual and corrected doublets stay in float64. This limits
the error that the time difference amplifies in the pressure.

After a manual selection of the Tenuon GPU kernels, Tenuon `DenseLU`
factors the systems of the march. A float64 body system of 256 rows or
more then has a float32 factor and iterative refinement in float64 (see
[the dense solve of the steady method](panel3d.md#accuracy-at-the-trailing-edge-and-on-the-gpu)).
The residual check below uses the original float64 operator for these
solutions too. A note of the result names this solver and its number of
refinement steps.

The check uses the largest relative Euclidean residual of the complete
system $b-(C+DE)\mu$ over accepted samples. In ground effect the
operators include their images. An indicial response uses both
histories. The regression floor `ventorum.gpu.panel_march.REFINEMENT_FLOOR`
allows a margin above the refined residuals in the CUDA march tests.
It bounds the residual and gives no bound on the physical model error.
A missed floor caps trust at MODERATE. A nonfinite residual or a
residual above `REFINEMENT_RESIDUAL_UNRELIABLE` caps it at UNRELIABLE.
The tests in `tests/test_panel3d_unsteady_gpu.py` check these limits and
the effect of conditioning and time differencing on CPU and GPU parity.

### Resolution and checks

The step [s] is uniform. Its default is
$\Delta t=\sum_s A_s/(V_\infty n_c\sum_s w_s)$, with strip areas
$A_s$ [m$^2$], widths $w_s$ [m] and chordwise count $n_c$. Thus a cosine
mesh uses the mean chordwise panel length. The step and strip lift use
the actual mesh strips, including the strips at the ends of a deflected
control. The last chordwise panel can be much shorter than the mean.
The public functions multiply the nominal chord count (default 20)
by `resolution` and round to the nearest integer. The step follows
this count. A separate `dt` [s] overrides the step and gives a trust
note if it changes the ratio. The second-order
derivative on a smooth closed body does not imply second-order
convergence of a shed wake.

`tests/test_panel3d_unsteady.py` compares the body solution with a
direct solve and the added mass and pressure with H. Lamb (1932,
*Hydrodynamics*, articles 92 and 114). It also compares thin wings
with the lattice time march and T. Theodorsen (1935, NACA Report 496).
For the incidence step, each solver divides the midspan lift by its
own steady value on the same finite wing. Tip relief reduces this
denominator. The ratio can therefore exceed the two-dimensional
Wagner curve (H. Wagner, 1925, as approximated by R. T. Jones, 1940,
NACA Report 681). The tests report this bias separately.

For harmonic motion, check the chord count and time step together.
The linear Morino condition makes the potential jump continuous at
the trailing edge. A pressure jump can remain there. A smaller time
step alone can increase the error in the quarter-chord moment due to
a change in incidence. The default cosine mesh meets the harmonic
test bounds at its mean-length step. The same chord count with uniform
spacing can miss them. Check convergence for the motion of interest.

The incidence-rate moment remains sensitive to this choice. At the
default chordwise count, the error in $C_{m_{\dot\alpha}}$ against
$-\pi/4$ is larger than the error in the Theodorsen function $C(k)$.
With the tied step, both errors decrease monotonically as the chord
count increases. A chord refinement of that check gives about 30 % at 8
panels, 13 % at the default 20, 6.7 % at 32 and 2.7 % at 48. A finer
step at a fixed chord mesh does not reduce the moment error, because
the time and chord errors have opposite signs. The trust note gives the
interpolated error at the count in use and is not given from 48 panels.
`test_theodorsen_heave_and_quarter_chord_moment` and
`test_theodorsen_default_step_convergence` in
`tests/test_panel3d_unsteady.py` measure these errors and print them.

Three conditions of the march give notes and no penalty: a step that
breaks the mesh tie, a short wake and a small clearance. The measured
sizes are these. A step 4 times finer than the tie changes the early
Wagner lift by about 2.6 % (a step 2 times coarser by 2.5 %), and it
moves the moment error by about 7 points over an 8 times range with no
single sign. The wake length changes no harmonic moment and changes the
plunge transient by less than 1 %; it changes the steady reference by
3.5 % below 10 chords only. The spread between methods of the steady
ground increment grows to 16 to 24 % at $h/c=0.3$ and 30 % at 0.12. The
`ground_proximity` cap of the trust score is the rule for that case. At low
lift the spread is larger, and a thick wing also gets the `thick_wing_ground`
cap (see [Trust score](trust_score.md#thick-wing-near-the-ground)).
These measurements do not change a trust score.

The public convergence test in `tests/test_panel3d_unsteady_convergence.py`
also checks the Wagner response on a thin wing. The default is the
coarser of the two grids that meet the 15 % incidence-rate moment
bound in the harmonic test. This bound applies to that test case.

### Coupling to free flight

The pressure integral gives a force [N] and a moment [N m] about the
moving reference point. The [rigid-body integrator](unsteady_time_domain.md#free-body-flight-coupling)
transfers this moment to the centre of gravity with the same force.
It uses the equations of Kane and Levinson (1985) and the relaxation
of Kuttler and Wall (2008). Each trial starts from the last accepted
surface geometry, two doublet histories and wake. Only the accepted
trial advances the wake. A steady trim probe suppresses the gust and
uses the commanded initial angles with zero rates. It then restores
the start state. The contact test uses the minimum signed height [m]
of the actual skin, including the proposed control deflections.
It excludes a rejected trial from the load and Mach histories.

The thin-wing check fits a damped sinusoid to a small pitch disturbance
after trim. It compares the frequency and damping ratio with a lattice
march and the linear dynamic-derivative model of Etkin and Reid (1996).
Both marches use the same mass, inertia and trim. The frequency then
changes only with the load distribution and the mesh of each method.
The check allows 2 % between the two marches. The error in the
incidence-rate moment acts on the damping. The check allows an absolute
difference of 0.03 in the damping ratio. The linear model uses a
harmonic wake for a decaying motion. Its limits are 8 % and 0.05
respectively. These are cross-check tolerances
for a thin attached-flow case.

### Gust and ground checks

`tests/test_panel3d_unsteady_ground.py` uses the following bounds.
They apply to the specified grids and motions.

- At $h/c=0.5$ the six-axis test solves a second free-air aircraft
  with its own unknowns and wake history. It compares sources, doublets,
  trailing-edge jumps, pressure and loads at every step. The limit is
  $10^{-12}$ of the largest absolute reference value in each array,
  with an absolute floor of $10^{-14}$. Only floating-point round-off
  separates the two formulations. The folded and full solutions use
  the same limit.
- For the sharp edge on the aspect-ratio 40 wing, divide the midspan
  lift increment by $2\pi w_g/V_\infty$. Compare at $s=2V_\infty t/c$
  of 1, 2, 2.25, 5 and 10 with 16 and 32 steps per chord. Four uniform
  chordwise panels enter the gust per step. This resolves the last part
  of the chord before the pressure derivative samples the trailing edge.
  At $s=2$ the front is at the trailing edge. There the panel lift has
  a trailing-edge crossing transient: it is above the value at
  $s=2.25$, so the curve is not monotonic at the crossing, and its
  error converges more slowly than first order. During passage the
  error against the Fourier integral of the Sears function must
  decrease from 16 to 32 steps. The limits at 32 steps are measured
  envelopes, not derived bounds: $0.06$ for the crossing transient at
  $s=2$ and $0.02$ at $s=1$ and $2.25$. After passage the limit is the
  thickness ratio ($0.04$) for the thin-wing limit. For the
  two-exponential fit of Sears and Sparks (1941), add its approximation
  error allowance of $0.041$ at the first station and $0.008$ at $s=2$,
  5 and 10.
- On the aspect-ratio 6 wing, compare the 1-cosine gust, linear shear
  and plunge with the time-domain lattice at the same sample times.
  Use the thin-wing motion limits of $0.12$ for total and midspan lift
  and $0.04$ for quarter-chord moment, all relative to peak lattice
  lift. The finite thickness, different chord spacing and different
  trailing-edge closures affect the loads. The moment limit uses the
  shorter quarter-chord lever arm. In the shear test the mean lift
  dominates the peak. That test thus also applies the same limits to
  the change from the initial value of each load, relative to the peak
  change in lattice lift. It clusters spanwise strips at the dihedral
  joint.
- The plunge starts at $h/c=0.5$. After one chord of acceleration the
  downward speed is $0.04 V_\infty$. Each solver repeats the same sink
  history in free air. The ground increment of lift is the difference
  between the two histories. Each solver also supplies its own steady
  increment at the same gap and relative velocity, projected on the
  mean vertical and scaled with the mean dynamic pressure. At two
  through five chords of travel, both increments must rise. At two
  chords the transient increment must be below the steady increment.
  Its ratio to the steady increment must then rise, as the lag decays.
  This is consistent with the trend of Nuhait and Mook (1989). It does
  not fit a published load curve. The test does not require the
  transient increment to stay below the steady one at later samples.

### Moving control checks

`tests/test_panel3d_unsteady_controls.py` checks closure, positive
volume, fixed connectivity and self-influence $+1/2$ from $-30$ to
$+30$ deg. A steady start at fixed deflection must reproduce the
steady panel solution with the same backend and wake alignment. The
test checks sources, doublets, wake jumps, surface velocity, pressure
and coefficients. The bound on each array is the larger of $10^{-14}$
and $10^{-12}$ times its largest absolute reference value. The same
bound applies to the moving flap over ground at $h/c=0.5$. The reference
solves for both aircraft and their wakes in free air at each step.

For a full-span flap on a rectangular NACA 0004 wing of aspect ratio 6,
compare the histories with the lattice time march. Both use the same
sampled angles and rates. The hinge is at $x/c=0.75$. Use 16 steps per
chord. Exclude the initial half chord after a step, as for the incidence
step. For a sinusoid use the second cycle. Divide the maximum absolute
difference in each history by the peak absolute lattice lift coefficient
in that interval. The bounds are 12% for lift and 4% for moment.
`test_thin_flap_against_time_rings` applies them and prints the
measured errors.

For aspect ratio 40, compare the midspan lift per radian with
[T. Theodorsen (1935), NACA Report 496, equation X](https://ntrs.nasa.gov/api/citations/19930090935/downloads/19930090935.pdf).
Let $d=2x_h/c-1$, $\theta=\arccos d$ and $b=\sqrt{1-d^2}$. For
$\exp(i\omega t)$ and $k=\omega c/(2V_\infty)$, the flap terms give

$$
\begin{aligned}
T_1&=d\theta-(2+d^2)b/3, & T_4&=db-\theta,\\
T_{10}&=\theta+b, & T_{11}&=(1-2d)\theta+(2-d)b,\\
\frac{\hat C_l}{\hat\delta}
  &=k^2T_1-ikT_4+C(k)(2T_{10}+ikT_{11}).
\end{aligned}
$$

Here $C(k)=H_1^{(2)}(k)/(H_1^{(2)}(k)+iH_0^{(2)}(k))$. The sinusoid
has $k=4\pi/25$. The complex first harmonic includes the phase error.
For a unit step the first two terms give impulses only at the jump.
At positive time $s$ in semichords from the jump the regular response
is $2T_{10}\Phi(s)+T_{11}\Phi'(s)$. Obtain the Wagner function by
inversion,

$$
\Phi(s)=1+\frac{2}{\pi}\int_0^\infty
   \frac{\operatorname{Im} C(k)}{k}\cos(ks)\,{\rm d}k .
$$

Differentiate the integral for $\Phi'$. The sampled jump lies halfway
between the last zero and the first deflected sample. Interpolate the
lift at $s=1,2,5,10$. Take the largest absolute relative error over
these four points. For each motion this error must fall as the chord
count and steps per chord double together, with 8, 16 and 32 panels
per chord. `test_flap_limit_with_joint_refinement` applies this rule
and prints the errors. Its fine-grid limits are 1.5% for the step and
2% for the sinusoid. They are measured envelopes, rounded up to the
next half percentage point. They are bounds on the agreement, not a
proof of convergence to the theory.

The envelopes apply only to these grids, the 0.005 rad command and the
specified sampling intervals. Individual step samples can cross the
theoretical curve during refinement. The fine-grid sinusoid gives the
same result at aspect ratio 80, so the span is not the main cause of
the remaining difference. This difference is mainly in magnitude, and
it increases with the thickness ratio of the section. Theodorsen's
theory applies to a flat plate. For the step, the finite span reduces
the late samples. On the aspect-ratio 40 wing the steady midspan lift
of the flap is below $2T_{10}$. Thus at $s=5$ and 10 the agreement
includes a span effect opposite in sign to the thickness effect.

### Additional sources for the time march

- L. Morino, L. T. Chen and E. O. Suciu, "Steady and Oscillatory Subsonic and Supersonic Aerodynamics around Complex Configurations", *AIAA Journal*, 1975.
- L. Morino and M. Gennaretti, "Boundary Integral Equation Methods for Aerodynamics", *Computational Nonlinear Mechanics in Aerospace Engineering*, AIAA, 1992.
- J. Katz and B. Maskew, "Unsteady Low-Speed Aerodynamic Model for Complete Aircraft Configurations", *Journal of Aircraft*, 1988.
- H. Wagner, "Uber die Entstehung des dynamischen Auftriebes von Tragflugeln", *ZAMM*, 1925.
- R. T. Jones, "The Unsteady Lift of a Wing of Finite Aspect Ratio", NACA Report 681, 1940.
- T. Theodorsen, "General Theory of Aerodynamic Instability and the Mechanism of Flutter", NACA Report 496, 1935.
- H. G. Kussner, "Zusammenfassender Bericht uber den instationaren Auftrieb von Flugeln", *Luftfahrtforschung*, 1936.
- W. R. Sears and B. O. Sparks, "On the Reaction of an Elastic Wing to Vertical Gusts", *Journal of the Aeronautical Sciences*, 1941.
- R. L. Bisplinghoff, H. Ashley and R. L. Halfman, *Aeroelasticity*, 1955, chapter 5.
- F. M. Hoblit, *Gust Loads on Aircraft: Concepts and Applications*, AIAA, 1988, chapter 2.
- H. Lamb, *Hydrodynamics*, 6th ed., Cambridge University Press, 1932, articles on the kinetic energy of the fluid.
- J. N. Newman, *Marine Hydrodynamics*, 40th anniversary edition, MIT Press, 2018, chapter 4, section 4.17, the force on a body in a nonuniform stream.
- A. O. Nuhait and D. T. Mook, "[Numerical Simulation of Wings in Steady and Unsteady Ground Effects](https://doi.org/10.2514/3.45884)", *Journal of Aircraft*, 1989.
