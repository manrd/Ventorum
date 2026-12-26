# Vortex filaments

## Model

All lattice solvers of Ventorum (the vortex-lattice method and the numerical lifting line) use one element: a bent horseshoe vortex of constant circulation $\Gamma$ [m^2/s]. The velocity that it induces comes from the Biot-Savart law for straight vortex segments and semi-infinite vortex lines (Katz and Plotkin 2001, chapters 2 and 10). A small core term in each denominator keeps the velocity finite near a filament. A second, larger core acts only between different surfaces.

## The bent horseshoe

A horseshoe of a panel has five parts:

```text
infinity --(along d)--> TE_a --(along chord)--> A --(bound)--> B --(along chord)--> TE_b --(along d)--> infinity
```

- The bound vortex $A \to B$ lies on the quarter-chord line of the panel. Positive $\Gamma$ runs from $A$ to $B$.
- The two chordwise legs $A \to \text{TE}_a$ and $B \to \text{TE}_b$ follow the strip edges to the trailing edge, in the plane of the surface.
- From the trailing edge, two semi-infinite legs go to infinity along the unit wake direction $\hat{\mathbf d}$.
- On a strip of a chordwise control, the legs of a panel ahead of the hinge have a node at the hinge point of the strip edge: $A \to H_a \to \text{TE}_a$ and $B \to H_b \to \text{TE}_b$, one extra straight segment per leg, so the legs follow the deflected mean surface (see [Control surfaces](control_surfaces.md)). All kernel backends (numpy reference, Numba, Cython, PyTorch, NVIDIA Warp) evaluate the extra segment only for the sources that have a node; the other sources are computed as before.
- On a strip with geometric camber (a lattice on the section mean line, see [Vortex lattice](vortex_lattice.md)), the legs follow the curved mean surface: the legs of panel $k$ run from its bound points through the bound points of the panels $k+1, \dots, n-1$ of the same strip edge to the trailing edge. Between two bound points $A_k$ and $A_{k+1}$ the leg has one more node $M_k$ on the mean surface, at the middle chord fraction between them ($A_k \to M_k \to A_{k+1}$, two straight segments): one straight segment between two bound points cuts the chord of the curved mean line, and with four chordwise panels on narrow strips that segment still passed close to the control points of other strips. The last panel $n-1$ has one node $M_{n-1}$ on the mean surface between its bound point and the trailing edge, half a panel length aft of the bound point ($A_{n-1} \to M_{n-1} \to \text{TE}_a$, as a hinge node). The node of a flap hinge takes the place of $M_k$: on the panel whose bound points lie on both sides of the hinge (or whose bound point is ahead of a hinge on the last panel), the leg runs $A_k \to H_a \to A_{k+1}$ (or $A_{n-1} \to H_a \to \text{TE}_a$). Aft of the hinge, $M_k$ turns with the flap. The node $M_k$ is the first leg node of the panel (`a_kink`, `b_kink`), so the kernels need no new data. The data are one flag per horseshoe (`HorseshoeSet.leg_next`): where it is set, the legs of horseshoe $k$ end at the bound points of horseshoe $k+1$ and continue on its legs. Each segment of a chain belongs to the horseshoe whose bound point starts it and has its core, so a chain segment is a filament shared by the horseshoes ahead of it, with the strength of their circulation sum, as in a vortex-ring lattice (Katz and Plotkin 2001, section 12.3). The CPU kernels run the sources of each row from the last to the first and add the legs of the next horseshoe of the chain from a running sum, so each chain segment is computed once per point; the GPU kernels (one thread per point and unknown) walk the chain. Strips without a mean line, and strips with a zero mean line (a symmetric section), keep their straight legs, bit for bit, except where they share edges with a cambered strip. There they take the chain, on their chord line.

The chordwise legs stay on the surface. Thus a control point never sits just above or below a trailing leg at angle of attack, and the matrix does not become nearly singular for narrow panels (see [V6](../verification_report.md)). On a curved mean surface a straight leg from a bound point to the trailing edge leaves the surface: on narrow strips (cosine spacing near the tips) it passed close to control points of other strips, much closer than the strip width, and the solve was nearly singular with the default settings for strongly cambered sections. The leg chains above remove this; `tests/test_mean_line_legs.py` checks the default settings and the spanwise and chordwise refinement.

The wake direction is the free-stream direction $\hat{\mathbf u}$ by default (`wake_alignment="freestream"`). The option `wake_alignment="body"` gives $\hat{\mathbf d} = (1, 0, 0)$; the system matrix then does not depend on $\alpha$ and $\beta$. In ground effect the free-stream direction is always used, because the image method needs a wake parallel to the ground (see [Ground effect](ground_effect.md)). With the compressibility correction (`mach > 0`) the solve uses the stretched image of the wake direction, also for `"body"` (see [Compressibility](compressibility.md)); in this case the matrix depends on $\alpha$, $\beta$ and $M$.

## Biot-Savart law

For a straight segment from $\mathbf A$ to $\mathbf B$ and an evaluation point $\mathbf P$, let $\mathbf r_1 = \mathbf P - \mathbf A$, $\mathbf r_2 = \mathbf P - \mathbf B$ and $\mathbf r_0 = \mathbf B - \mathbf A$. The exact induced velocity is (Katz and Plotkin 2001, chapter 10)

```{math}
\mathbf v = \frac{\Gamma}{4\pi} \frac{\mathbf r_1 \times \mathbf r_2}{|\mathbf r_1 \times \mathbf r_2|^2}
\; \mathbf r_0 \cdot \left( \frac{\mathbf r_1}{|\mathbf r_1|} - \frac{\mathbf r_2}{|\mathbf r_2|} \right).
```

For a semi-infinite line that starts at $\mathbf A$ and goes to infinity along the unit vector $\hat{\mathbf d}$, with $\mathbf r = \mathbf P - \mathbf A$, the same law gives (derivation: put $\mathbf B = \mathbf A + L\hat{\mathbf d}$ and let $L \to \infty$; then $\mathbf r_2/|\mathbf r_2| \to -\hat{\mathbf d}$ and $|\mathbf r_1 \times \mathbf r_2| \to L\,|\hat{\mathbf d}\times\mathbf r|$)

```{math}
\mathbf v = \frac{\Gamma}{4\pi} \frac{\hat{\mathbf d} \times \mathbf r}{|\hat{\mathbf d} \times \mathbf r|^2}
\left( 1 + \frac{\hat{\mathbf d}\cdot\mathbf r}{|\mathbf r|} \right).
```

The velocity of the horseshoe is the sum of the bound segment, the two chordwise segments ($\text{TE}_a \to A$ and $B \to \text{TE}_b$), the semi-infinite line from $\text{TE}_b$ and, with the opposite sign, the semi-infinite line from $\text{TE}_a$.

## Core model

Each horseshoe has a core radius $r_c$ [m]. The core acts on the distance $D$ [m] from the evaluation point to the finite filament:

- **Over the filament.** The foot of the perpendicular from $\mathbf P$ to the line of the segment lies on the segment ($\mathbf r_0\cdot\mathbf r_1 \ge 0$ and $\mathbf r_0\cdot\mathbf r_2 \le 0$), or the point is in front of the start of a semi-infinite line ($\hat{\mathbf d}\cdot\mathbf r \ge 0$). Then $D = \rho$, the distance from the line, and Ventorum uses

```{math}
\mathbf v_\text{segment} = \frac{\Gamma}{4\pi} \frac{\mathbf r_1 \times \mathbf r_2}{|\mathbf r_1 \times \mathbf r_2|^2 + r_c^2 |\mathbf r_0|^2}
\; \mathbf r_0 \cdot \left( \frac{\mathbf r_1}{|\mathbf r_1|} - \frac{\mathbf r_2}{|\mathbf r_2|} \right),
\qquad
\mathbf v_\text{line} = \frac{\Gamma}{4\pi} \frac{\hat{\mathbf d} \times \mathbf r}{|\hat{\mathbf d} \times \mathbf r|^2 + r_c^2}
\left( 1 + \frac{\hat{\mathbf d}\cdot\mathbf r}{|\mathbf r|} \right).
```

  For a point at the distance $\rho$ from the line of a segment, $|\mathbf r_1 \times \mathbf r_2| = \rho\,|\mathbf r_0|$ exactly, so both forms are the exact law multiplied by $\rho^2/(\rho^2 + r_c^2)$.

- **Outside the filament.** The point is before $\mathbf A$, after $\mathbf B$, or behind the start of a semi-infinite line. Then $D$ is the distance to the nearest end point ($|\mathbf r_1|$, $|\mathbf r_2|$ or $|\mathbf r|$), and the velocity is the exact law multiplied by $D^2/(D^2 + r_c^2)$. The exact law is computed in a form without cancellation:

```{math}
\mathbf v_\text{segment} = \frac{\Gamma}{4\pi} \frac{(\mathbf r_1 \times \mathbf r_2)\,(|\mathbf r_1| + |\mathbf r_2|)}{|\mathbf r_1|\,|\mathbf r_2|\,(|\mathbf r_1|\,|\mathbf r_2| + \mathbf r_1\cdot\mathbf r_2)}\,\frac{D^2}{D^2 + r_c^2},
\qquad
\mathbf v_\text{line} = \frac{\Gamma}{4\pi} \frac{\hat{\mathbf d} \times \mathbf r}{|\mathbf r|\,(|\mathbf r| - \hat{\mathbf d}\cdot\mathbf r)}\,\frac{D^2}{D^2 + r_c^2}.
```

The factor $D^2/(D^2 + r_c^2)$ is the core profile of M. P. Scully (1975), the case $n = 1$ of the family of G. H. Vatistas, V. Kozel and W. C. Mih (1991), applied here to the distance from the finite filament. When $r_c \ll D$ both forms are the exact law. At $D = 0$ (a point on the filament) the velocity is zero, not infinite. A positive term of this kind in the denominator of the Biot-Savart law is the regularisation of L. Rosenhead (1930); R. Krasny (1986) uses the same idea for vortex sheets.

The two forms agree at the end points of the filament, where $D = \rho$. $D^2$ and its first derivative are continuous there ($D^2 = \rho^2 + s^2|\mathbf r_0|^2$ outside, with $s$ the distance from the end point along the line in segment lengths), so the velocity and its derivatives with respect to the geometry have no jump. A core that acts on the distance $\rho$ from the extended line of the filament (the form of the first two equations everywhere) also removes the velocity at points near the extended line, far outside the filament, where the exact law is finite. Such points are common: the force point of a bound vortex lies on the extended line of the bound vortex of the next strip. That core changed the node gradients of the lifting line by an amount of order one against the exact law, with a length scale $r_c$ that finite differences with small steps do not show. The core on the distance from the finite filament has no such effect; the tests check the node gradients against an exact-law reference and the independence of the finite differences from the step (`tests/test_core_node_gradients.py`). The form and the core sizes are choices of Ventorum.

The core of a horseshoe is a fixed fraction (`ventorum.geometry.lattice.CORE_RADIUS_FRACTION`) of the smaller panel dimension (strip width or chordwise panel length). The nearest control point of the same surface is half a panel dimension away, so at the control points this core changes the velocity very little; its task is to cap the velocity when a point comes close to a filament. The strips of two surfaces that meet at a joint can have very different widths. They have one core there, from the narrowest strip (see [Vortex core at a joint](vortex_lattice.md#vortex-core-at-a-joint)).

## VLM wake nodes in the Trefftz plane

J. Katz and A. Plotkin (2001, chapters 8 and 12) give the trailing
vorticity from the change in circulation across the span. Let $s$ and
$t$ be successive strips. The right end of $s$ and the left end of $t$
give opposite contributions at their common node $j$. With one core
radius $r_j$ [m], their sum at a point $\mathbf q$ [m] is

$$
\mathbf w_j =
\frac{\Gamma_s-\Gamma_t}{2\pi}
\frac{\hat{\mathbf d}\times(\mathbf q-\mathbf p_j)}
     {|\mathbf q-\mathbf p_j|^2+r_j^2},
\qquad
r_j=f_c\min_{s\text{ at }j} w_s .
$$

Here $\mathbf p_j$ [m] is the projected node, $w_s$ [m] is the physical
strip width and $f_c$ is `CORE_RADIUS_FRACTION`. Equal circulations
[m$^2$/s] give zero velocity [m/s]. Different radii would leave two
different denominators, even for equal circulation.

The VLM matches the trailing-edge points before projection. On one
surface it uses the same relative position tolerance as the
[3D panel method](ventorum_3dp.md),
`ventorum.panel3d.post.TREFFTZ_NODE_TOLERANCE`. At a join between
surfaces in the same core group, each end must lie within the core
of the other strip. Points in different core groups stay separate.

The load calculation uses the minimum width at each node. At a free
tip the only adjacent strip sets the radius. Ground images use the
same radii as the physical wake. For a target in another core group
the same target term enters both denominators. When a deflected control leaves
two nodes at a joint of two surfaces, both have the core of the narrowest strip at
the [joint](vortex_lattice.md#vortex-core-at-a-joint). The numerical lifting
line uses the near-field core of each strip at both ends of the strip.
The near-field horseshoes retain the panel core given above.

## Cross-surface core

A trailing vortex of one surface can pass between the control points of another surface (for example a wing wake that meets a tail). Then the velocity at the nearest control point depends on where the filament falls between two control points, and the result is not grid convergent. Ventorum adds a core at the target point when the source and the target are on different surfaces:

```{math}
r_{c,\text{total}}^2 = r_{c,\text{source}}^2 + r_{c,\text{target}}^2, \qquad
r_{c,\text{target}} = f_\text{cross}\, w_\text{target},
```

with $w_\text{target}$ [m] the strip width at the target point and $f_\text{cross}$ = `ventorum.geometry.lattice.CROSS_SURFACE_CORE_FRACTION`. The owner chose the value of $f_\text{cross}$ from a core-size study; [V10](../verification_report.md) shows its effect on split surfaces. Points and vortices of the same surface use the source core only.

Surfaces that share an edge (two halves of a V-tail, a split wing, a wing and its winglet) are one vortex sheet, so the cross-surface core must not act between them. The function `core_groups` puts two surfaces into one core group when an edge segment (the line from the leading-edge node to the trailing-edge node of one section) of one surface lies on an edge segment of the other within a tolerance. There are two cases. The chordwise grids of the two edges can match: they lie on each other over at least half of the shorter segment, and along the edge line the leading-edge and trailing-edge nodes of one edge are within the tolerance of the end nodes of the other. Or the chords are different (see [Joints of surfaces with different chords](vortex_lattice.md#joints-of-surfaces-with-different-chords)): the tolerance then applies to the common part, which is at least `JOIN_MIN_COMMON` (0.02) times the shorter segment. An edge inside a surface must also be at the line of the other edge: its distance along the span of the surface is at most `JOIN_TOL_INSIDE_FRACTION` (0.1) times the smaller strip width. With a larger distance the edge of the other surface is near the control points, and the join gave worse loads than the cross-surface core in our tests. A distance normal to the surface, for example from the incidence of a tailplane on a fin, has the full tolerance. In this case the strips of the two surfaces must also leave the edge in directions that are at least `JOIN_MIN_ANGLE_DEG` (15 deg) apart. A slotted flap close to a wing has many edges near those of the wing, but the two surfaces lie side by side and are not joined. The lattice then puts all edges of a joint [on one line](vortex_lattice.md#edges-of-a-joint-on-one-line). The join rule compares the edges as the surfaces define them. The tolerance is `JOIN_TOL_STRIP_FRACTION` = 0.999 times the smaller local strip width. It is at least `JOIN_TOL_CHORD_FRACTION` (1e-6) times the longer edge segment and at most `JOIN_TOL_CHORD_MAX_FRACTION` (0.1) times the shorter edge segment. Warnings (`near_miss_warnings`) are given for: nearly parallel edges that are near but not joined; edges with different chords that are within the tolerance but not joined, because the junction is not at a strip edge, or because the surfaces lie side by side and the edges overlap over at least half of the shorter one; and a join only through an interior strip edge of a surface (for example a tail tip on the side of a fin that passes through the tail plane), because such a join depends on the mesh. The root edge of a symmetric surface is not an interior edge for this rule.

## Assumptions

- The vortex filaments are straight and the wake is rigid: there is no wake roll-up and no wake relaxation.
- The wake legs are semi-infinite and straight along $\hat{\mathbf d}$.
- The fluid is inviscid and incompressible.

## Envelope

- A point on a filament gets a zero velocity from that filament (the core removes the singularity). Physical quantities are not taken at such points.
- The core changes the far-field velocity by a relative amount of order $(r_c/D)^2$.
- Wake-tail interaction depends on the cross-surface core size, which is a model choice. A measured wing-tail case is not yet available to calibrate it.

## GPU precision

The GPU kernels (`ventorum.gpu.kernels` for the horseshoes, `ventorum.gpu.ring_kernels` for the vortex rings and the steady wake) run in float64 or in float32. In float64 they use the formulas above. In float32 the coordinates can be large compared with the distances (a lattice far from the origin, a point near a filament), and plain float32 arithmetic then loses the digits that matter. Two guards keep them:

- Each float64 point $x$ is stored as a pair of float32 values $(x_h, x_l)$ with $x = x_h + x_l$ to about $10^{-15}$ relative (T. J. Dekker 1971). The point-node differences $\mathbf r = \mathbf P - \mathbf a$ are made from the pairs.
- The cross product of a segment $\mathbf a \to \mathbf b$ at the point $\mathbf P$ is $\mathbf r_1 \times \mathbf r_2 = (\mathbf b - \mathbf a) \times (\mathbf P - \mathbf a)$. It is zero for a point on the line of the segment (a lifting-line control point, a force point of the loads, a point on the extended line), and its plain float32 value there is rounding noise of size $2^{-24} |\mathbf r_1| |\mathbf r_2|$. The float32 kernels compute it as a compensated float32 product (`ventorum.gpu.compensated`): the differences $\mathbf r_1, \mathbf r_2$ are double-float values (a normalised float32 pair, made with the error-free sum TwoSum), the products of their high parts are error-free (TwoProduct with a fused multiply-add), and all error terms and the products with a low part go into one float32 correction term (the compensated dot product Dot2 of T. Ogita, S. M. Rump and S. Oishi 2005). The error is about $2^{-24} |\mathbf r_1 \times \mathbf r_2|$ plus the representation error of the pairs, about $2^{-46}$ of the coordinate magnitude times the lengths. A point on the line so gives zero to that level. The products $\hat{\mathbf d} \times \mathbf r$ and $\hat{\mathbf d} \cdot \mathbf r$ of the steady wake rays of the ring kernels use the same compensated products. The horseshoe wake legs use differences of per-case products $\hat{\mathbf d} \times \mathbf P$ and $\hat{\mathbf d} \times \mathbf{TE}$, made in float64 per case and stored as pairs.

Consumer GPUs run float64 at 1/32 of the float32 rate or less. The compensated products use only float32 operations, so the guard adds no float64 arithmetic to the float32 kernels. The kernels need correctly rounded float32 operations without reassociation (Warp compiles without fast-math) and a product that the compiler does not fuse with a following addition (CUDA `__fmul_rn`). `tests/test_gpu_compensated_cross.py` compares the compensated products with the float64 products on points on, on the extensions of and near segment lines at offsets up to $10^4$ m. The float32 parity tests of the kernels (`tests/test_gpu_pipeline.py`, `tests/test_gpu_ring_kernels.py`) use the float32 floor $2 \times 10^{-5}$.

## Implementation

Cached influence matrices reuse coincident wake-ray pairs. Adjacent sources
share a pair only when their trailing-edge points, wake direction, core
radius and core group match. The compiled kernel evaluates each pair once
per target. Numba and Cython fold the pair table in compiled loops. The
fold applies source signs and adds contributions in the original source
order. The fixed part of the matrix is then added as before. The numpy
reference and the uncached assembly keep their full horseshoe calculation.
The GPU lattice pipelines already use wake tables for this operation.
`tests/test_influence_wake_pairs.py` checks the source counts, the core
rule, and parity against the numpy reference and the unmerged paths.

- `ventorum.aero.vortex`: `segment_velocity`, `ray_velocity` and `horseshoe_velocity_tensor` (numpy reference); `influence_matrix`, `velocity_tensor_unknowns`, `induced_velocity`.
- Compiled backends with the same equations: `ventorum.aero.vortex_numba` (Numba), `ventorum.aero.vortex_cython` (Cython), `ventorum.aero.vortex_torch` (PyTorch), and the GPU kernels in `ventorum.gpu.kernels` (NVIDIA Warp). Parity tests compare each backend with the numpy reference (`tests/test_kernels.py`).
- `ventorum.aero.vortex.HorseshoeSet` (sources) and `Targets` (core groups of the evaluation points).
- `ventorum.geometry.lattice.core_groups`, `near_miss_warnings`, `CORE_RADIUS_FRACTION`, `CROSS_SURFACE_CORE_FRACTION`.

## Verification

- [V6](../verification_report.md): conditioning and mesh convergence of the bent horseshoe.
- [V10](../verification_report.md): split surfaces and the core groups.
- Unit tests compare the regularised kernels with the exact Biot-Savart law away from the filaments and at points on and near the extended lines of the filaments (`tests/test_kernels.py`); each backend equals the numpy reference to round-off there.
- `tests/test_core_node_gradients.py`: node gradients of the linear lifting line against an exact-law reference (within 2 %), and finite differences that do not depend on the step from 1e-8 m to 1e-3 m.

## References

- J. Katz and A. Plotkin, *Low-Speed Aerodynamics*, 2nd ed., Cambridge University Press, 2001: chapter 2 (Biot-Savart law), chapter 10 (vortex segment and horseshoe vortex).
- L. Rosenhead, "The spread of vorticity in the wake behind a cylinder", *Proceedings of the Royal Society of London A* 127, 1930, pp. 590-612.
- R. Krasny, "Desingularization of periodic vortex sheet roll-up", *Journal of Computational Physics* 65, 1986, pp. 292-313.
- M. P. Scully, "Computation of helicopter rotor wake geometry and its influence on rotor harmonic airloads", ASRL TR 178-1, Massachusetts Institute of Technology, 1975 (core velocity profile $r^2/(r^2 + r_c^2)$).
- G. H. Vatistas, V. Kozel and W. C. Mih, "A simpler model for concentrated vortices", *Experiments in Fluids* 11, 1991, pp. 73-76 (family of core profiles; $n = 1$ is the Scully profile).
- T. J. Dekker, "A floating-point technique for extending the available precision", *Numerische Mathematik* 18, 1971, pp. 224-242 (float pairs, exact product).
- T. Ogita, S. M. Rump and S. Oishi, "Accurate sum and dot product", *SIAM Journal on Scientific Computing* 26(6), 2005, pp. 1955-1988 (TwoSum, TwoProduct with FMA, compensated dot product Dot2).
