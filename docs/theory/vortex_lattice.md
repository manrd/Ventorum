# Vortex-lattice method

## Model

The vortex-lattice method (`solver_type="vlm"`, the default) models each lifting surface as a thin sheet of bound vorticity. The surface is cut into spanwise strips, and each strip into chordwise panels. Each panel carries one bent horseshoe vortex (see [Vortex filaments](vortex_kernels.md)) with its bound vortex on the quarter-chord line of the panel. The flow-tangency condition at one control point per panel gives a dense linear system for the circulations. The method goes back to V. M. Falkner (1943); the form with horseshoe vortices and the three-quarter-chord control point is the one of Katz and Plotkin (2001, section 12.1) and Drela (2014). The forces come from the Kutta-Joukowski law and the induced drag from the Trefftz plane (see [Forces and moments](forces_and_moments.md)).

## Lattice

### Spanwise strips

Each surface has `n_panels` strips per semi-span. The strip edges come from a spacing function $\eta(t)$ that maps a uniform parameter $t \in [0, 1]$ to the span fraction: the edges are at $t_k = k/n$ and the control point of strip $k$ is at the mid parameter $t = (k + \tfrac12)/n$, not at the mean of the two edges (except next to a section break, see below). The functions are

| Rule | $\eta(t)$ |
| --- | --- |
| `half-cosine` (tip clustering) | $\sin(\pi t / 2)$ |
| `cosine` (root and tip clustering) | $\tfrac12 (1 - \cos \pi t)$ |
| `root-cosine` | $1 - \cos(\pi t / 2)$ |
| `uniform` | $t$, control point at the strip centre |
| `power` | a power law with an exponent |

Over the whole span of a symmetric wing, `half-cosine` is the cosine distribution $y = \tfrac{b}{2}\cos\theta$ with uniform steps in $\theta$, and the control points are at the $\theta$ midpoints. With these control points the planar elliptic wing gives $e = 1$ with few panels (the quasi-vortex-lattice method of C. E. Lan 1974 uses a related semicircle rule in the chordwise direction; R. M. James 1972 explains the accuracy of the vortex lattice with such point placements). The `auto` rule selects `half-cosine` for planar wings and `cosine` for a symmetric surface with a dihedral kink or high sweep at the root (`ventorum.geometry.discretization.determine_optimal_spacing`). The lifting line always uses `half-cosine`. The `auto` rule measures the dihedral and the sweep of the quarter-chord line over the inner 10 % of the span. It selects `cosine` when the dihedral is above 5 deg or the sweep is above 15 deg (the arguments `dihedral_threshold_deg` and `sweep_threshold_deg`). A surface that is not symmetric gets `half-cosine`. Where the ends of surfaces meet, the rule changes (see [Strip widths at a joint](#strip-widths-at-a-joint)). The two limits and the 10 % band are code settings, not values from a source.

A section where the planform has a kink or the airfoil changes gets priority for a strip edge. This applies to surfaces with 3 to 6 sections and at most a third as many breaks as panels (at least one break is always allowed). Move the nearest free edge only if both adjacent strips retain at least a quarter of their widths. Then apply the same rule to each control limit, also on surfaces with more sections. These limits are Ventorum settings. Without a chordwise control, the two strips next to a moved edge use the mean of their edges for the control station.

### Strip widths at a joint

Two surfaces can share an edge: two parts of a wing, a wing and its winglet, or a fin and the tail on its tip. A tip needs narrow strips because the circulation falls to zero at the free edge with an infinite slope. At a tip where another surface starts there is no free edge. With the `auto` rule, a surface gets no narrow strips at such an end, and all the ends at one joint get the same strip width (`ventorum.geometry.lattice._aircraft_spacings`).

With a smooth change of the strip width, the control stations above make the error of the lattice fall faster than the strip width (R. M. James 1972 explains the reason). A step of the width at the joint makes the error first order in the width. M. Drela and H. Youngren recommend smooth changes of the strip width in the [AVL User Primer](https://web.mit.edu/drela/Public/web/avl/avl_doc.txt).

The rule uses a part of the cosine map between two angles $q_0$ and $q_1$ [rad]:

$$
\eta(t) = \frac{\sin q - \sin q_0}{\sin q_1 - \sin q_0}, \qquad q = q_0 + t\,(q_1 - q_0).
$$

The angles $(-\tfrac{\pi}{2}, \tfrac{\pi}{2})$ give `cosine`, $(0, \tfrac{\pi}{2})$ `half-cosine` and $(-\tfrac{\pi}{2}, 0)$ `root-cosine`. In the limit $q_1 \to q_0$ the map is `uniform`. A larger angle at an end gives a narrower strip there. The steps are:

1. Find the ends that meet: the leading-edge and trailing-edge points of a root or tip section of one surface lie on those of another surface, or the two sections have [different chords](#joints-of-surfaces-with-different-chords) on one line. Both halves of a symmetric surface must meet another surface at the tip. The ends must also satisfy the [join rule](vortex_kernels.md#cross-surface-core) with the strips of step 3.
2. Set the angle at each of these ends to zero. A free end keeps the angle of the `auto` rule of its surface.
3. Take the smallest strip width at the joint. Increase the angle at each other end until its strip has this width, or up to $\tfrac{\pi}{2}$. When a surface has a joint at both ends, repeat until the angles do not change.

A surface with an explicit spacing keeps it. The other surfaces at the joint use its strip width when it is the smallest one. The rule is a Ventorum rule with no published source. It applies to the vortex lattice and to the numerical lifting lines. The [3D panel method](panel3d.md) refuses closed surfaces that touch, so it has no joints.

The table gives the error of a rectangular wing of aspect ratio 6 in three parts, at an angle of attack of 4 deg. The reference is the same wing as one surface with 160 strips on each side. The parts meet at half of the semi-span. The lattice has 4 chordwise panels. The script `validation/document_numbers.py` writes the table.

:::{include} ../_measured.inc
:start-after: <!-- joint-widths:start -->
:end-before: <!-- joint-widths:end -->
:::

With `half-cosine` spacing on all parts, the width ratio at the joint is about $4n/\pi$ for $n$ strips on each part. The error falls about with $1/n$, although the ratio increases. The `auto` rule removes the step, and the error falls about with $1/n^2$. The lattice gives a mesh warning, which is also a note of the trust score without a penalty, when the ratio of the two widths at a joint is above `ventorum.geometry.lattice.JOINT_WIDTH_RATIO_MAX` (4). This can occur with an explicit spacing, or with very different strip counts. The limit is a Ventorum setting with no published source.

### Edges of a joint on one line

The [join rule](vortex_kernels.md#cross-surface-core) accepts two edges that are up to one strip width apart. Real aircraft need this: a tailplane has an incidence on its fin, a wing has washout at its winglet, and coordinates are rounded. But the legs of the strips at a joint cancel only on one line. Let the strips there have the circulation $\Gamma$ [m$^2$/s] and the width $w$ [m], and let two edges be $d$ [m] apart, normal to one of the strips. By the Biot-Savart law the control point in the middle of this strip then has the false normal velocity

$$
\Delta v = \frac{\Gamma}{\pi w}\;\frac{(2d/w)^2}{1+(2d/w)^2} .
$$

The first factor is large, because $\Gamma$ is the full circulation of a strip and $w$ is small. So a small part of a strip width is sufficient for a large error, and narrow strips make it worse. The wakes have the same error in the Trefftz plane.

So the lattice puts all edges of a joint on one line before it makes the strips (`ventorum.geometry.joint_lines`). Let $\hat{\mathbf u}$ be the direction of the line, $x$ [m] the station on it and $\mathbf p(x)$ its points. The strip $k$ at the joint has the edge $\mathbf L_k(x)$. It leaves this edge in the direction $\hat{\mathbf s}_k$, at right angles to $\hat{\mathbf u}$, and has the normal $\hat{\mathbf n}_k=\hat{\mathbf u}\times\hat{\mathbf s}_k$. The line is straight and gives the least value of

$$
\sum_k \int_{\text{chord }k} \left[\big(\hat{\mathbf n}_k\cdot(\mathbf p-\mathbf L_k)\big)^2
+ e^2\,\big(\hat{\mathbf s}_k\cdot(\mathbf p-\mathbf L_k)\big)^2\right]\mathrm dx .
$$

- The first term is the distance of the line from each surface. It is zero on the intersection of the surfaces. So each surface is trimmed or extended in its own plane, and it keeps its incidence. A fin ends at the root chord line of its tailplane. The root of a winglet follows the tip chord line of a wing with washout. The second term moves the line a little away from the intersection. At a right angle this is 4 % of $d$ for a tailplane on a fin, 8 % for a winglet on a wing tip and 15 % for a fin on an inner edge of a wing.
- At a flat joint the surfaces have no intersection. The line is then the mean of the edges, and the two strips beside it close the step as a rib does.
- The second term makes the problem regular and continuous between these two cases. With the weight $e$ = `SPAN_WEIGHT` = 0.3 the line can move along the span by at most $d/(4e)$ = 0.83 $d$ at a small fold. At a large fold the move is less than $d$. A smaller weight keeps the incidence of wide strips a little better, and it gives longer moves at a small fold. The weight is a Ventorum setting with no published source.

The line does not depend on the order of the surfaces, and it is symmetric for mirrored surfaces. The leading-edge and trailing-edge nodes at the joint move to the line, each at its own station. When a move is longer than half of the strip width, the next nodes take a part of it. This part falls linearly to zero over two times the length of the move. So no strip loses more than half of its width. A strip between two joints can be an exception, for example when the root of a tailplane crosses the first strip of a fin. The bound vortices, the legs, the control points and the wake follow these nodes, and all other nodes stay. When two edges of one surface are near a joint, only one of them goes to the line: the one with the smaller mean value of the integrand above, over the chord and over the strips at each edge. Edges that are on one line keep every bit. The step comes before the turn of the controls. So it closes the joint of the surfaces at rest, and the [slit of a deflected control](control_surfaces.md#open-slit-at-a-joint) stays as it is.

The table compares the lattice with closed vortex rings (`tests/ring_reference.py`), in which the fin ends at the tailplane and the winglet starts on the wing. The fin has a span of 1.5 m, the tailplane 3 m and the wing 6 m, with a chord of 1 m. The strips have a width of 62.5 mm. The angle of attack is 4 deg and the sideslip 5 deg. The incidence and the washout turn the chord lines about the quarter chord. The differences of $C_L$ and $C_Y$ are in percent of the force. The last columns show the lattice with each edge on its own line. The script `validation/document_numbers.py` writes the table.

:::{include} ../_measured.inc
:start-after: <!-- joint-lines:start -->
:end-before: <!-- joint-lines:end -->
:::

The join has an end. Two edges join up to a distance of one strip width, and at most 10 % of the chord. With the automatic mesh this is an incidence of about 1.4 deg for a T-tail with a chord of 1 m and a fin of 1.5 m. Beyond it each surface is separate, and the loads have a step. Fewer strips move the end of the join to a larger incidence. The rule is a Ventorum rule with no published source.

### Vortex core at a joint

The trailing vorticity is the change of the circulation across the span (Katz and Plotkin 2001, chapter 12). The circulation continues across a joint. So the trailing legs of the two strips there must cancel, except for the change of the circulation. The code adds the velocity of each leg with the full circulation of its strip. The [core model](vortex_kernels.md#core-model) multiplies the exact velocity of a leg at the distance $d$ [m] by $d^2/(d^2+r^2)$, with $r$ [m] the core radius. Let the narrow strip have the circulation $\Gamma_1$ [m$^2$/s] and the core $r_1$, and the wide strip $\Gamma_2$ and $r_2$. The two legs on one line then give a velocity in proportion to

$$
\Gamma_1\frac{d^2}{d^2+r_1^2}-\Gamma_2\frac{d^2}{d^2+r_2^2}
=(\Gamma_1-\Gamma_2)\frac{d^2}{d^2+r_1^2}
+\Gamma_2\left(\frac{r_2^2}{d^2+r_2^2}-\frac{r_1^2}{d^2+r_1^2}\right).
$$

The first term is the trailing vortex of the joint. The second term is a false vortex. It is proportional to the full circulation, and it is zero only when $r_1=r_2$. Consider strips of the widths $w_1$ and $w_2$ [m] with a core of their own, $r_i=f_c w_i$, with $f_c$ = `CORE_RADIUS_FRACTION`. The control point of the narrow strip is at $d=w_1/2$ with even strips, and at about $w_1/4$ at the end of a cosine spacing. The false vortex there has about the fraction $4f_c^2(w_2/w_1)^2$ of the circulation for even strips, while the fraction of the true vortex falls with the strip width. So more strips do not remove this error, and a clustering at the joint makes it larger.

Thus all the strips at a joint have the core radius of the narrowest strip there (`VortexLattice.core_width`, `VortexLattice.strip_joint`). This is a Ventorum rule. It uses the smallest strip width at the joint in place of the width of each strip; the [limit by the panel length](vortex_kernels.md#core-model) stays. A strip edge inside a surface, for example the root of a tail on a fin, has a strip on both sides. The rule does not change a single surface, equal strips at a joint, and surfaces that do not meet.

The next table shows what remains. The wing is the one of the table above. The outer parts keep 12 strips with `half-cosine` spacing, and the middle part has more and more even strips.

:::{include} ../_measured.inc
:start-after: <!-- joint-ratios:start -->
:end-before: <!-- joint-ratios:end -->
:::

This is the first-order error of the width step. Most of it is there at a ratio of 4, and it hardly grows with a larger ratio. It falls when the wide strips become narrower. At a fold the error is larger, and the side force, the roll and the yaw have larger errors than the lift and the drag.

A strip has one core for its bound vortex and its two legs. So the other leg of a wide strip at a joint also gets the small core, and the next strip keeps its own core. The nearest control points are half of a wide strip away from this edge. There the false vortex has only about the fraction $4f_c^2$ of the circulation, as between any two strips of different width in one surface. So a fin without load can change the loads of the tail on it a little when the strips of the fin are narrower.

The Trefftz plane must use the same core as the near field. On a straight lifting line with the wake in its plane, a leg with the circulation $\Gamma$ and the core $r$ induces the velocity $\Gamma d/(4\pi(d^2+r^2))$ [m/s] at the bound vortex and two times this value in the Trefftz plane. So the drag of the near field and the drag of the Trefftz plane agree, vortex by vortex, when the cores are the same. With different cores the false vortex acts in only one of the two. The numerical lifting line thus uses the core of each strip also in the Trefftz plane. The vortex lattice uses [one core for each wake node](vortex_kernels.md#vlm-wake-nodes-in-the-trefftz-plane), so the two legs at a joint also cancel there. When a deflected control opens a gap at the joint there are two nodes, and both have the core of the joint.

Strips whose widths differ by less than 1 % (`ventorum.geometry.lattice.JOINT_WIDTH_RTOL`) keep the core of their own width. The smallest of two equal widths has a kink when one of them changes. With this limit the loads and the gradients stay smooth when a small motion of the mesh, for example the deflection of a flexible wing, makes equal strips unequal. The equation above gives a false vortex of at most about $0.02\,(r_1/d)^2$ of the circulation at the control points. The force between the two legs does not depend on their cores (see [Legs at a joint of two surfaces](forces_and_moments.md#legs-at-a-joint-of-two-surfaces)). So the step of the loads at the limit is far below the error of the mesh. The limit is a Ventorum setting with no published source. The gradients differentiate the smallest width at all other joints.

### Joints of surfaces with different chords

Two surfaces can share only a part of a chordwise line: a winglet with a shorter root chord on a wing tip, a tailplane on a fin with a longer tip, or a chord step in a wing. Two separate surfaces would have two free edges there, and the end-plate effect would be lost.

**Condition at the line.** Let $x$ [m] be the station on the line and $\mu_k(x)$ [m$^2$/s] the potential jump of the sheet $k$ at the line. It is the circulation of its strip ahead of $x$. The vorticity has no source (Helmholtz; Katz and Plotkin 2001, chapters 2 and 12). Around the line, all sheets and wakes that touch it at the station $x$ thus obey

$$
\sum_k s_k\,\mu_k(x) = 0,
$$

with $s_k=+1$ for a sheet on the right of the line and $-1$ on the left. The edge of the longer surface has three parts:

- Ahead of the first other surface it is a free edge. There $\mu = 0$ at the edge, and the side-edge suction acts.
- On the common part the circulation of each strip continues in the other sheets.
- Behind the trailing edge of the shorter surface, the wake of this surface is on the edge. Its jump is constant, so $\mu$ of the longer surface keeps this value. This part is not a free edge.

**Lattice.** Three rules give this condition (`ventorum.geometry.chord_joints`):

1. All legs at the joint are [on one line](#edges-of-a-joint-on-one-line) with one [core](#vortex-core-at-a-joint). The strips there have [one width](#strip-widths-at-a-joint).
2. The wake leg of a shorter edge runs along the line up to the last trailing edge of the joint. All wakes leave the surface there, from one point (`VortexLattice.wake_run`).
3. The legs ahead of the first other surface have the force rule of their own surface. All other legs at the joint have the rule of the joint (see [Forces and moments](forces_and_moments.md#legs-at-a-joint-of-different-chords)).

The rows of the two surfaces do not match. A control point of one strip sees the other strip with the circulation of the last row ahead of it. So the sum above is a sawtooth, and its size is at most the circulation of one row. This is an error of the mesh that goes to zero with more rows. We also tried rows with common points on the line. They did not reduce the error of the loads, and they change the rows of a surface that is right without them. So each surface keeps its own rows.

The rules need no change of the vortex kernels. They change only points, force scales and span fractions of the lattice, so they are the same on the CPU and on the GPU, in the ground effect, in the viscous coupling, in the unsteady solvers and in the gradients.

**Three or more chord grids.** A wing tip can have two winglets with different chords, or a fin can go through a tailplane. Take narrow strips, with the control point at the fraction $f$ of the strip width from the line. The legs next to a control point then give its normal velocity. With $D_k = s_k\mu_k$ and $g = 1-f$, the flow condition of the strip $i$ is

$$
D_i = -g\sum_{k\ne i} D_k + (1-g)\,D_i^{\rm next},
$$

where $D_i^{\rm next}$ belongs to the next strip of the same surface. Each $D_k$ is taken at the control point of the strip $i$. The rows do not match, so this is another row of the strip $k$. With $N$ narrow strips side by side the gain $g$ becomes $gN/(gN+f)$, which goes to 1. Take rows of one length and a solution that changes its phase by $\theta$ from row to row. The determinant of two grids is $1-g^2$. It is positive for each gain below 1, so two chord grids need no more rules. When three grids alternate along the line, the determinant is

$$
1-3g^2+2g^3\cos\theta .
$$

At $\theta=\pi$ it is $(1-2g)(1+g)^2$, so it is zero at $g=1/2$. For each larger gain there is another $\theta$ with a zero. Then the circulations of the rows can grow without a limit and change their sign from row to row. The rows cannot resolve the flow closer to the line than a part of their length. So in this range the strips follow their outer neighbours: the control point moves away from the joint, up to `FOLLOW_FRACTION` (0.9) of the strip width, which makes the gain small. The move fades with the distance and ends at `FOLLOW_REACH_ROWS` (0.25) of the longest row at the joint. Wide strips keep their control points. The surface with a free part ahead of all others keeps them too, because its circulation goes to zero there. The force points and the evaluation points of the Trefftz plane do not move. The result gets a note when control points move, because the loads of such a joint are less accurate: the condition of the equations is good, but these control points are not at their best place.

**Camber.** The mean lines of two different chords are different curves. The heights of the mean lines thus go to zero at the joint, and the section slope stays in the flow condition, as for [different mean lines at a joint](#camber).

**Controls.** The hinge lines of the two surfaces do not meet. So a control [holds its edge](control_surfaces.md#held-edge-at-an-inner-edge-or-at-a-joint-of-three-surfaces) at the joint. With matching chords the join of a control that ends there goes on over the other surface. The loads of a deflected control thus have a small step where the edges stop to match, at a chord difference of about one strip width.

**Next to equal chords.** Equal chords keep the lattice without these rules. For a small difference of the chord lines the rules fade in with the smooth step $3t^2-2t^3$, where $t$ is the difference over `CHORD_FADE` (2 %) of the shortest chord. This holds for the height of the mean lines and the points of the leg rule. The last trailing edge of a joint is a maximum, which has a kink where two trailing edges are on one point. So the wakes leave the joint at a weighted mean of the trailing edges. The weight of a trailing edge falls with the same step from 1 at the last trailing edge to 0 at a distance of 2 % of the shortest chord. The common part starts at the first leading edge of the other surfaces. This is a minimum, which has the same kink, and it has the same weighted mean. The loads and the gradients are thus continuous, and all wake legs of a joint always leave the line at one point.

The table compares the lattice with closed vortex rings (`tests/ring_reference.py`). They have no core and no join rule, and their mesh points on the joint line coincide. The wing has a chord of 1 m and a span of 6 m, the fin a chord of 1 m and a span of 1.5 m. The chord and the start of the winglet or the tailplane are on the chord line of the wing tip or the fin tip. The angle of attack is 4 deg and the sideslip 5 deg. The differences of $C_L$ and $C_Y$ are in percent of the force. The last columns show the lattice without the join. The script `validation/document_numbers.py` writes the table.

:::{include} ../_measured.inc
:start-after: <!-- joint-chords:start -->
:end-before: <!-- joint-chords:end -->
:::

The rules are Ventorum rules. We found no published statement of them for a lattice. The limits are:

- The two edges must be near each other within the [join tolerance](vortex_kernels.md#cross-surface-core), and the common part must be at least 2 % of the shorter chord. A surface that passes through the joint needs a strip edge there, within 0.1 strip widths along its span. A fin on a wing that goes on past the fin is not joined when no strip edge is there, and the result gets a note. Make two surfaces of the wing that end at the fin. A section of the wing there is not sufficient.
- The wake of a shorter surface follows the joint line up to the last trailing edge, and the wakes of its next strips leave along the free stream. With an angle between these two directions the first wake strips can cross in the Trefftz plane. The induced drag then changes a little from mesh to mesh.
- A lifting line has one row. When the quarter-chord points of the two surfaces are far from each other, one surface sees the other only in part. In our tests this starts at a chord ratio below about 0.5 with the leading edges or the trailing edges on one point.
- With [camber](#camber) and a fold of more than 30 deg at the joint, the rating is at most MODERATE, because we have no reference for the loads of this joint approximation.
- The [relaxed wake](#experimental-steady-wake) refuses joined surfaces.

### Trailing-edge nodes

The VLM identifies the physical wake nodes before it projects the
trailing edge onto the Trefftz plane. On one surface, use the relative
node tolerance of the 3D panel method. The length scale is the largest
coordinate range of the trailing edges. This includes the root of a
mirrored wing. At a join the two grids can move independently. Ends
on different surfaces in the same core group share a radius while
each end lies within the other's strip core in three dimensions.
This keeps the connection under small changes of incidence or position.
The vortex positions stay on their respective edges. Wakes that only
cross in projection keep separate nodes.

Each end uses the [core of its node](vortex_kernels.md#vlm-wake-nodes-in-the-trefftz-plane).
The shortest adjacent strip sets this core. When a deflected control leaves two
nodes at a joint, both have the [core of the joint](#vortex-core-at-a-joint).
The two signed terms then
give the circulation jump of J. Katz and A. Plotkin (2001, chapters 8
and 12). A ground image keeps the radius of its source and reverses
the circulation. A symmetry fold reduces only the set of targets.
The adjoint keeps the node connections fixed and differentiates the
minimum width. At a tie to round-off the surfaces with a
shortest strip share the derivative equally, and so do the strips of one
surface. This is the central difference when one surface moves. A change
of the shortest strip can give a kink. Check the mesh again if a perturbation opens a join.

### Twist axis at the symmetry plane

Each section turns about its quarter chord. Let $\tau$ [rad] be the
sum of twist and incidence and $\Gamma$ [rad] the local dihedral. The
root chord of a joined pair must stay on the plane $y=0$. Thus a
symmetric surface, and each copy of a mirror pair (see
`LiftingSurface.mirrored`) with its root on $y=0$, use the axis
$(0,1,0)$ at the root. The root is on the plane if
$|y_0| \le 10^{-9} b$, with $y_0$ [m] the root position and $b$ [m]
the semi-span. A single surface, an offset surface and a vertical fin
keep their local span axis. A surface with $\cos\Gamma \le 0$ does
not use the blend below. If it is symmetric, only its root section
turns about the y axis.

The axis turns smoothly towards $(0,\cos\Gamma,\sin\Gamma)$ over
a length $L$ [m] along the span. Let $s$ [m] be the length of the
reference line in the y-z plane from the root. Use the following
angle in place of $\Gamma$ in the rotation axis.

$$
t=\min(s/L,1),\qquad \gamma=\Gamma\,t^2(3-2t).
$$

The cubic has zero slope at both ends. Let
$\mathbf e=(0,\cos\Gamma,\sin\Gamma)$ be the in-plane span direction.
A point at chord fraction $\xi$ moves along $\mathbf e$ by
$(\xi-1/4)c\sin\tau\sin(\gamma-\Gamma)$ [m]. This is zero outside the
blend. The longest arm is $3c/4$ at the trailing edge. The maximum slope
of the cubic is $3/2$. Thus, for constant root chord $c_0$ [m],
twist plus incidence $\tau_0$ and dihedral $\Gamma_0$, the change
of this displacement per metre of $s$ is at most
$9 c_0 |\sin(\tau_0)\,\Gamma_0|/(8 L)$. The reference line advances
one metre along $\mathbf e$ per metre of $s$. A sufficient lower bound
for positive span along $\mathbf e$ on both edges is therefore

$$
L > L_{\min}=\tfrac98 c_0 |\sin(\tau_0)\,\Gamma_0|.
$$

Ventorum uses $L=2L_{\min}$ to keep at least half the width under
this turn, as for the camber offset. This geometric rule is independent
of the mesh. The length along the span, not its y projection, keeps
the blend short on a steep surface. If $L=0$, only the root uses the
root axis. With explicit section heights the first segment sets
$\Gamma_0$. Taper, changes in twist or dihedral, and node
displacements can also change the span. The lattice rejects a strip
if either edge has nonpositive span along the in-plane direction of
its reference line, or if the two span vectors in the y-z plane have
a nonpositive dot product. Exclude the chordwise increments because
they can be large and opposite near an elliptic tip.

For an undeformed planar wing the standard VLM uses the span direction of
the reference line in the y-z plane for the strip section. The chord
direction $\mathbf c$ and the section normal $\mathbf c\times\mathbf e_y$
give the section moment axis $\mathbf e_y$. The swept quarter-chord
vector has a component along x. Using it to define the section would
tilt the moment axis when the section has twist. The flow-tangency
condition still uses the normal of the swept surface. The optional
fixed control points keep the swept normal for the section feedback
in the system matrix. In that mode the reported strip normal can
still give a tilted moment axis. The 3D panel solver also uses the
reference span direction for planar strip metadata. Its physical
panels and their boundary normals stay on the surface.

### Close sides at a turned root

At a symmetric root with an acute opening, the distance from a point
on one reference ray to the opposite ray is $s\sin(2|\Gamma_0|)$ [m].
As the opening decreases, the opposite vortex sheet acts at a distance
smaller than the local strip width. The root chord turns about y.
The incidence then loads the fold even on nearly vertical sides.
The near-field bound-vortex load at the apex can grow with each mesh
refinement. The two edges can also cross the symmetry plane for
one sign of the turn.

For nonzero total root incidence the VLM refuses the joined root when
the opening is acute and this separation is less than $s/2$. This
geometric limit uses the half-width margin of the root blend. It is a
Ventorum validity check. It gives no guarantee of convergence outside
the limit. A single fin has no opposite sheet. Zero total root
incidence does not turn the root chord.

### Stations and angles at a sealed control edge

For a chordwise control, keep the strip count and the indices of the root, tip and accepted edges. Let $t_i$ be the inverse spacing function at fixed index $i$. Between fixed indices $i$ and $j$, interpolate $t$ with a cubic Hermite polynomial in the index. The secant is $(t_j-t_i)/(j-i)$. At an interior knot with adjacent secants $a$ and $b$, use the slope $2ab/(a+b)$. At each end use the adjacent secant. Apply the spacing function to this polynomial at integer indices for the edges and at half indices for the control points. This spreads the shift over the nearby strips. If no edge moves, keep the original stations. Apply the cubic only on a surface with a control limit that is not at the root or the tip. A control from the root to the tip has no side join, so its surface keeps the stations of a surface without controls. A neutral control uses the same mesh as a deflected control.

The side join changes the angle linearly between adjacent commands. The edge nodes keep their local angles. This keeps the two legs on a shared edge together and attaches the wake to the turned trailing edge. Let $g_j(\eta)$ be the signed fraction of command $\delta_j$ [rad] in the join. A bend in the join can lie inside a strip. Interpolation between the two edge angles then gives an error in the integrated turn. Use the following angle for the control point and its boundary normal on strip $s$.

$$
w_{sj} = \frac{\int_s c(\eta)\,r(\eta)\,g_j(\eta)\,d\eta}{\int_s c(\eta)\,r(\eta)\,d\eta},
\qquad \bar{\delta}_s = \sum_j w_{sj}\delta_j .
$$

Use the reference chord $c$ [m] before node displacements. The length of the reference line per unit span parameter is $r$ [m]. Split the integral at section stations and join limits. On each part the chord and gain are linear and $r$ is constant. Evaluate the gain at the area centroid and weight it by the area times $r$. On a strip with one part, $r$ cancels. This integrates their product exactly.

In the steady lattice, interpolate the two edge hinge fractions at the
control station. Turn the control point and its normal together if the
point lies aft of that hinge. This applies also when the hinge crosses
the panel. Each bound endpoint, leg bend and leg force normal uses the
hinge of its own edge. Both strips at a common edge thus use the same
hinge even when their control hinges differ. A control point aft of the
hinge is on the flap, so it uses the flap normal also when its panel
starts ahead of the hinge (for example with a large CLAF).

The control point can depart from the surface interpolated between the edge nodes. The adjoint uses $w_{sj}$ for both turns and the local gains for edge motion. It adds the gains for controls with the same name. The planform derivative follows the cubic at fixed index assignments. The existing restriction on planform derivatives with deflected controls still applies.

The time march and the harmonic solver use the same weights. The reference planform and join limits stay fixed during a command. Thus the mean rate is $\dot{\bar{\delta}}_s = \sum_j w_{sj}\dot{\delta}_j$ [rad/s]. For an absolute command, subtract the weighted built angle of each commanded control. For an increment, apply the weighted increment directly. Controls with one name can have different built angles. Add their signed contributions before the subtraction.

Interpolate the hinge point $H_f$ [m] and the unit axis $\hat a_f$ at the geometric span fraction of the control point. Normalize the interpolated axis. At the moving point $P$ [m], the flap velocity is $\dot{\bar{\delta}}_s\,\hat a_f \times (P-H_f)$ [m/s]. For a unit harmonic command, the normal derivative is $w_{sj}\,\hat a_f \times n$ [1/rad] on the panels whose normals turn. The edge nodes and wake attachment still use their own gains. The adjoint checks the limiting hinge of a neutral control also when only the mean turns about a different hinge.

For a small control derivative, subtraction in the production solve can hide the slope. If the first central differences do not resolve a nonzero slope in float64, the checker can use another level of [Richardson and Gaunt's extrapolation](https://doi.org/10.1098/rsta.1927.0008). Let $R(h)$ be the fourth-order estimate at angular step $h$ [rad]. The combination $(16R(h/2)-R(h))/15$ cancels its fourth-order term. The checker includes the correction magnitude, round-off and agreement with a neighbouring step in the error bound. The comparison limits stay the same.

If the spanwise width guard prevents an edge move, a control can cover
part of a strip. The chord grid includes each control hinge on that
strip. For the hinge moment $H$ [N m], assume a constant bound moment
per unit span. Multiply the moment, flap area and area-weighted flap
chord sums by the same covered fraction. The control station still
determines strip ownership for the geometry.

M. R. Mendenhall and S. B. Spangler [align wing and flap columns](https://ntrs.nasa.gov/citations/19780022107) (NASA CR-3004). M. Drela and H. Youngren describe smooth spacing and control gains in the [AVL User Primer](https://web.mit.edu/drela/Public/web/avl/avl_doc.txt). A. V. Gomez discusses smoothing a control junction in [NASA CR-128588, section 2.7](https://ntrs.nasa.gov/citations/19750011106). D. E. Lehrian compares integrated loads on partial-span controls in [ARC R&M 3182, section 5](https://reports.aerade.cranfield.ac.uk/handle/1826.2/3750). The cubic and strip mean are Ventorum choices. The sealed sheet cannot represent the separate vortices at an exposed flap end measured by F. V. Hutcheson, D. J. Stead and D. M. Bremner in [NASA TM-2004-213240](https://ntrs.nasa.gov/citations/20040152074).

With `SolverSettings.proportional_panels`, each surface without its own `n_panels` gets a panel count from its semi-span (`compute_surface_n_panels`): `n_panels` times the square root of the ratio of its semi-span to the semi-span of the reference surface (the ratio at least 0.01). A surface smaller than the reference surface gets at most `2 n_panels` times that ratio (in proportion to the semi-span), so its strips are not narrower than half the strips of the reference surface. The result is at least `min_panels` (8) and at most `max(500, 2 n_panels)`. These rules are code settings, not values from a source. A surface with `mirror_y=True` is the mirror image (y to -y) of its definition; it is a separate surface, not a symmetric one.

### Chordwise panels

Each strip has `n_chord` panels, uniform or cosine-spaced in the chord. In free air the automatic count is `DEFAULT_N_CHORD` (4) for a lattice without mean lines or controls. If any surface has a shape at every section or a control at any deflection, the minimum is `CONTROL_MIN_AUTO_N_CHORD` (16). The finer mesh resolves the camber moment and the flap load. An explicit count takes precedence. In ground effect a panel should not be longer than the smallest gap $h_\text{min}$ [m] to the ground, so the default is

```{math}
n_\text{chord} = \left\lceil \frac{c_\text{max}}{h_\text{min}} \right\rceil,
```

kept between the applicable free-air minimum and `MAX_AUTO_N_CHORD` ($c_\text{max}$ [m] is the largest strip chord).

A flap needs a fixed chord station. H. Glauert (1927) places the
change of slope at the hinge. J. Katz and A. Plotkin (2001) impose
the boundary condition at a point on each panel. A panel that spans
the hinge can sample the slope on the wrong side for the flap load.
Ventorum uses the following mesh rule for two or more chordwise panels.

Start with the requested uniform or cosine fractions $x_i$. Keep the
leading and trailing edges fixed. Assign each hinge an interior index,
starting with the hinge closest to an original interior edge. Use the
nearest free index that leaves at least one panel between each pair of
successive fixed stations. For uniform spacing and a single hinge $h$,
this gives the nearest integer to $n_\text{chord} h$ panels in front,
with at least one panel on each side.

On a cosine grid with a single hinge, give the panel that spans the
hinge to the flap when there is room. Use its forward edge as the
index. The cosine grid can have wide panels near the hinge and very
short panels near the trailing edge. This choice retains all the
panels that sample any part of the flap. The scaling below keeps the
clustering at the leading and trailing edges.

For consecutive assigned indices $a,b$ with target fractions $u,v$,
use

$$
\xi_i = u + (v-u)\frac{x_i-x_a}{x_b-x_a},\qquad a\le i\le b.
$$

Set the endpoints to the specified fractions exactly. This scaling
preserves the panel length ratios inside each interval. It distributes
the displacement over the interval and keeps the panel count. The rule
is a Ventorum mesh choice. An aligned hinge keeps the original grid
to round-off. A strip with no flap or join keeps the original grid.

For a single hinge next to a clean strip, use the nearest interior
node for either spacing. Fix its two neighbours. Apply this local fit to
the entire flap and its joins. Keep this rule for a part-span control
even when its joins cover all clean strips of a coarse span mesh.
Only the two panels next to the hinge
change length. This keeps the other bound points coincident at the
clean edge and limits the changes to the common leg chain. The nearest
interior node always has the hinge between its neighbours.

A set of contiguous flap strips meets another grid when it ends at a
clean strip, when its controls do not cover the full span, or when its
surface has a joint with another surface (an end section of one surface
on a section of the other, within 1 % of the end chord). If such a set
has more than one hinge station, fit each strip on its own. A strip
with one hinge moves one node, as above. The legs at each strip edge
then share their nodes with the legs of the neighbour strip. A common
grid through such a set moves all rows. On a cambered section the legs
at its edge then do not coincide, and the loads need the rule of the
legs at a joint there (see [Forces and moments](forces_and_moments.md#legs-at-a-joint-of-two-surfaces)).

Otherwise use one set of fixed stations for contiguous flap strips when possible.
Include the hinges of the controls, their side joins and the stored
stations of the section shapes. When the grid needs a change, also
include the fixed edge hinges of the transition seal if they fit.
If the aft hinge then leaves only one panel on its flap, keep this
panel length on the flap and on the neighbouring strip of the seal.
The last panel length sets the wake closure offset of a vortex ring.
To limit the effect on the other control, return the last interior
row to its original station where that station lies aft of the
previous row. Use the weight $t^2(3-2t)$, where $t$ is the distance
in span fraction from the nearest fixed join strip centre divided by
the greatest such distance in this group of free strips. This gives
zero slope at both ends. Keep all required physical hinges fixed.

If the common grid cannot hold the physical hinges, or two of its
stations are too close (see below), use the stations of each strip
separately. A strip needs one interior edge per distinct physical
hinge. A smaller count gives `InputError`. If the extra seal station
does not fit, the lattice gives a warning and retains the local hinge
for rotation. A seal station closer than `HINGE_MIN_SPACING_FRACTION`
(0.25) times the base panel length to a hinge is not fitted.

Two hinge rows on one strip must be at least `HINGE_MIN_SPACING_FRACTION`
(0.25) times the local base panel length apart. A closer pair gives
`InputError`. The message names both controls (or the control and the
section hinge) and gives the smallest `n_chord` that resolves them. The
lattice does not change the requested mesh. The lattice warns when a
fitted panel is shorter than `FITTED_PANEL_MIN_FRACTION` (0.25) times
its base length, or when one panel row changes its length by more than
`FITTED_SPAN_RATIO_MAX` (4) between adjacent strips. In ground effect
the solver warns when the longest fitted panel exceeds
`FITTED_GROUND_PANEL_MAX` (1.25) times the longest base panel, because
the ground clearance count uses the base grid. These four limits are
Ventorum mesh settings with no published source. The [control model](control_surfaces.md)
defines the seal. The unsteady control rig and the adjoint use the
exact fractions of the steady lattice.

### Control point and section lift slope

On a panel from chord fraction $x_0$ to $x_1$ (length $\Delta x = x_1 - x_0$), the bound vortex is at $x_0 + \tfrac14 \Delta x$ and the control point at

```{math}
x_\text{cp} = x_0 + \tfrac14 \Delta x + \tfrac12 \Delta x\, \text{CLAF},
\qquad \text{CLAF} = \frac{a_0}{2\pi},
```

with CLAF limited to a fixed interval. For $\text{CLAF} = 1$ this is the three-quarter-chord point of the panel, which gives the exact lift of a flat plate in two-dimensional flow (the rule of E. Pistolesi 1937; Katz and Plotkin 2001, section 5.5, the lumped-vortex element).

Derivation of the shift: consider one panel of chord $c$ in two-dimensional flow, with a point vortex $\Gamma$ at the quarter chord and the control point a distance $d$ behind it. Flow tangency for a flat plate at the angle $\alpha$ gives $\Gamma/(2\pi d) = V_\infty \alpha$. The lift coefficient is $C_l = 2\Gamma/(V_\infty c) = 4\pi (d/c)\, \alpha$. For $C_l = a_0 \alpha$ the distance must be $d = \tfrac{c}{2}\,\frac{a_0}{2\pi}$, which is the shift above. Ventorum applies the same shift to every chordwise panel. With one chordwise panel the derivation is exact in two-dimensional flow; with several panels it is a model choice.

The shift also changes where each panel samples the mean-line slope and how it loads a flap. With several chordwise panels it can change the zero-lift angle, the flap effectiveness and the aerodynamic centre. On a parabolic mean line the lift due to camber can vary approximately with the square of CLAF. A large shift can put the last control point aft of the trailing edge. The VLM adds a trust note if a strip has $|\text{CLAF} - 1| > 0.05$ on a surface with a mean line or a chordwise control. This is an advisory threshold. It does not change the control point or the score.

### Fixed control points and a specified section slope

Use this option for attached flow on a multi-row lattice. For example, pass these settings to `analyze`, `analyze_sweep` or `check_gradients`.

```python
from ventorum.solvers.vlm_settings import VLMSettings

settings = VLMSettings(solver_type="vlm", n_chord=8, fixed_control_points=True)
```

The default is the shift described above. A one-row lattice and the lifting lines retain their original collocation rules. The agent settings object accepts the same boolean key. Build a new lattice when you change the option.

With fixed points, the vortex stays at one quarter and the control point stays at three quarters of each panel. The mean-line tangent and the flap turn use those points. Retain the actual section data, including the lift slope $a_0$ [1/rad]. Do not apply the position limits on CLAF to the slope.

#### Calibrate a strip

Use the change in incidence of [Gallay and Laurendeau (2015), equations 22 and 23](https://doi.org/10.2514/1.J053530). [Proulx-Cabana, Nguyen, Prothin, Michon and Laurendeau (2022), section 2.7](https://www.mdpi.com/2311-5521/7/2/81) apply the angle method on a multi-row lattice. The section tangent and linear elimination below are specific to Ventorum.

Take the isolated free-air section at zero chord incidence. Use the **current** camber and flap shape. For each bound segment interpolate its endpoints at the span fraction of the control point. Project the result, the control point and the actual boundary normal into the clean strip chord and normal directions. Let $(d_x,d_z)$ [m] be the control point minus the vortex point, and $(n_x,n_z)$ the projected boundary normal. For unit onset speed the discrete vortex of Coulliette and Plotkin (1996, section 3.2) gives

```{math}
(A_2)_{ij}=\frac{n_{x,i}d_{z,ij}-n_{z,i}d_{x,ij}}
                     {2\pi(d_{x,ij}^2+d_{z,ij}^2)},\qquad
A_2 u=-n_z,\qquad a_*=\frac{2}{c}\sum_j u_j .
```

Here $u$ [m/rad] is the change of circulation per unit speed and angle. Use the clean strip chord $c$ [m] of the loads for both lift coefficients. The section has no core, legs or images. The slope $a_*$ [1/rad] is $2\pi$ for a planar plate of constant chord. It can change with camber, a flap turn or the projection of a tapered strip. The section solve must be nonsingular. Both slopes must be finite and positive.

#### Eliminate the incidence change

Let $\ell$ be the strip circulation lift coefficient. Use the same zero-lift angle $\alpha_z$ [rad] on both sides of the linear section law. The extra incidence $\delta$ [rad] to carry that load satisfies

```{math}
\alpha_z+\ell/a_*+\delta=\alpha_z+\ell/a_0,\qquad
\delta=k\ell,\qquad k=1/a_0-1/a_* .
```

A positive $\delta$ reduces incidence. Freeze its direction at zero chord incidence. Let $V$ [m/s] be the reference speed. In strip $s$, let $L$ sum the panel circulations with weight $2/(V c_s)$. Let $B_{is}=V n_{z,i}$ on that strip and zero elsewhere. Write $K=\operatorname{diag}(k_s)$. With the physical boundary equation $A\Gamma=b$ below, the new equation is

```{math}
A\Gamma=b+B\delta,\qquad \delta=KL\Gamma,\qquad
H\Gamma=b,\qquad H=A-BKL .
```

Thus each entry of row $i$ in its own strip block gets the same addition $-2n_{z,i}k_s/c_s$ [1/m]. The speed cancels. One linear wing solve includes all interactions. Folding a mirror changes the physical influence. Apply the strip block only once. The cache holds the geometry and the section terms separately from wake influences. The condition estimate, when requested, is for $H$.

For the isolated section let $g_0=u\alpha+v$ be the uncorrected circulation divided by speed. Let $l(g)=2\sum g_j/c$. Substitution gives

```{math}
g=g_0-u k\ell,\qquad
\ell=\frac{l(g_0)}{1+a_* k}=\frac{a_0}{a_*}l(g_0),\qquad
g=v-\frac{u}{a_*}l(v)+\frac{u}{a_*}\ell .
```

The zero and its change with flap deflection are unchanged. So are the linearized moment at zero lift and the centre of incremental lift. The absolute lift increment of a flap can change. For a clean flat section, the thin-airfoil check of [Glauert (1927), equations 5 to 12](https://reports.aerade.cranfield.ac.uk/handle/1826.2/1412) gives $\alpha_z=-2m$ and $c_{m,c/4}=-\pi m$ for the parabolic camber $z/c=4m\xi(1-\xi)$. At a flap hinge $\xi_h=(1-\cos\theta_h)/2$ the angular effectiveness is $1-(\theta_h-\sin\theta_h)/\pi$. A finite mesh retains its discretization error.

These invariants apply to the isolated linear section. With a trigonometric onset, the shape load has a factor $\cos\alpha$. Strips can carry load at zero total wing lift. Compute all forces, moments and Trefftz drag with the solved circulation and the physical flow. The existing profile lookup still uses the polar zero and the strip lift from the loads. A geometric mean line still replaces the added polar moment. The calibration is incompressible. With a Mach number, the solver uses the Prandtl-Glauert stretched lattice, which is an incompressible problem on the stretched geometry. Thus the calibration uses the stretched section: the stretched points and chord, the effective boundary normals and the stretched surface normal $(\beta n_x, n_y, n_z)$ in free-stream axes, normalized. The incidence residual stays physical, $n\cdot n_s$, because the right-hand side is physical. The target is the incompressible $a_0$ and the chord is the stretched chord. The physical section slope is then $a_0/\beta$, as with the shift. The method does not establish the accuracy of predictions with compressibility effects beyond this linear rule, large rates or separated flow.

#### Ground images and singular feedback

Retain the free-air calibration. The opposite images enter $A$ and the loads. In a scalar mode with uncorrected ground slope $a_g$, the corrected slope is $1/(1/a_g+k)$. An increase of $a_0$ can make the denominator vanish and then reverse its sign. A small residual can occur on either side of this pole.

Write the signed update as $US=-BKL$, where $S$ sums the strengths in each strip. The determinant ratio along the path $A+tUS$ is $\det(I+tSA^{-1}U)$. The ground check solves $AX=U$ and tests the eigenvalues of $SX$. A real eigenvalue at or below $-1$ means a singularity for $0<t\leq1$. The test includes numerical uncertainty at the endpoint on the scale of the matrix precision. The CPU checks the even and odd systems for a folded lattice. The GPU checks the full system. A crossing raises `ValidityError`, even at zero load. The test costs extra solves in ground effect.

Before the pole, the feedback amplifies a strip mode by $1/|1+\mu|$. Let the margin $m$ be the smallest $|1+\mu|$ over all eigenvalues $\mu$. The result stores it in `details["section_feedback_margin"]`. The rule is:

- $m<0.1$ (an amplification above 10): the solve raises `ValidityError`, as for a crossing.
- $0.1\leq m<0.5$ (an amplification from 2 to 10): the solve continues. The trust score gets the warning and the cap penalty `section_slope_feedback` (0.35, the size of the post-stall branch penalty). The result is then at most MODERATE.
- $m\geq0.5$: no warning.

These limits are not calibrated. They mark where the result changes much with $a_0$ and the clearance. For example, `tests/test_vlm_section_slope.py` checks a rectangular wing of aspect ratio 8 at $h/c=0.05$: it gets the warning for $a_0/(2\pi)=1.2$, the refusal for 1.3, and no warning for a ratio at or below 1. The ring solvers apply the same refusal limit. The margin gives no validated clearance limit and no bound on the gradient near a pole.

#### Derivatives and other solvers

For a result $F$ and parameter $p$, solve $H^T\lambda=F_\Gamma^T$. Then $dF/dp=F_p+\lambda^T(b_p-H_p\Gamma)$, with the sign convention of the [discrete adjoint](https://doi.org/10.2514/1.J052184) of Martins and Hwang (2013). Differentiate the projections, the section solve and the strip block. In particular, $A_2 u_p=-n_{z,p}-A_{2,p}u$ and $k_p=-a_{0,p}/a_0^2+a_{*,p}/a_*^2$. Keep these terms even when $k=0$. A change in ground height alone leaves the calibration fixed.

The viscous coupling uses the raw fixed lattice. Its own angle correction, section reference and polar offsets supply the lift law. A second linear correction would count the slope twice. In the time march and the harmonic solver, ring strengths are cumulative along the chord. The last ring carries the strip sum. Add the strip term to its column. Recompute the section tangent when the flap turns and include its variation in the harmonic forcing. The pole check on the real systems does not test the stability of a time history.

### Camber

The lattice checks each supplied `WingSection.shape` with `AirfoilShape.validate()`. A point array must give both surfaces in Selig order with an interior leading edge. The lattice cache uses the coordinates and the stored reference geometry.

When all defining sections give `WingSection.shape` and the vortex lattice has more than one chordwise panel, it uses the section mean lines. The lattice translates the reference leading edge to the origin and divides the coordinates by the reference chord (`AirfoilShape.to_unit_chord()`). It keeps the section angle. A flap made with `with_flap` keeps the clean reference chord (H. Glauert, 1927). Without a stored reference, `reference_geometry()` derives the origin and length from the points.

The lattice maps each side that ends short of the last panel edge separately. For a plain flap it keeps the forward part and the hinge station fixed. If the hinge is at $h$ and the side ends at $e < 1$ in reference chord units, the panel station $\xi > h$ samples the outline at $h + (\xi - h)(e - h)/(1 - h)$. This preserves the flap drop without a flat extension. A side that reaches the panel edge keeps its original coordinates.

A shape made with `with_flap` stores `SectionReference.hinge_x_c` as a
fraction of the clean chord. The lattice fits that station even when
neither side needs a chord map. The interpolation of two section
splines at fixed chord fraction can contain the slope changes of both
sections. The grid therefore includes both stored stations if they
differ. The short-side map can still use the nearby outline corner.

Without a stored hinge, the lattice uses the trailing-edge drop from the clean reference to identify the compressed side. It looks for the largest inward turn on that side. The turn must decrease when the corner is omitted from the angle calculation. For a point file the lattice measures the drop from the chord axis. It accepts only a turn larger than the inclination of the whole chord. These checks help distinguish the hinge from smooth camber. The cut can put the corner just ahead of the hinge. The first station at or after the corner on the stretched side gives the start of the flap arc.

This estimate assumes a single plain flap with the corner retained, as in the default `with_flap` construction. Without an identifiable corner the lattice keeps the samples before a short end and maps the remaining interval. A tilted outline with no stored reference, no corner and both ends short keeps its projected chord map from the leading edge. Check the mean line if the outline has other corners or if smoothing removed the hinge.

The lattice takes the mean of the two surface ordinates at one set of stations. It keeps a shared input grid. If the grids differ, it interpolates both sides linearly at cosine stations. The number of intervals is half the outline point count, rounded down. The lattice keeps both ends and merges stations within $10^{-6}$ chord.

A cubic spline gives the height $z_c(\xi)$ [chord units]. Its derivative gives the slope. On a resampled grid with at least five stations, the first interval has its own cubic. The next two intervals share a cubic. This keeps a steep first secant at the nose from changing the slopes farther aft. The value and the first two derivatives remain continuous. Outside the chord the height stays at the end value and the slope is zero. Heights at a fixed chord fraction are interpolated linearly between the defining spanwise sections.

The bound-vortex endpoints and the control points move from their chord-plane positions to

```{math}
\mathbf p(\eta, \xi) = \mathbf p_{\mathrm{chord}}(\eta, \xi) + c(\eta)\, z_c(\eta, \xi)\,\hat{\mathbf n}(\eta),
\qquad
\hat{\mathbf n} = \frac{\hat{\mathbf c}\times\hat{\mathbf s}}{|\hat{\mathbf c}\times\hat{\mathbf s}|}.
```

The chord direction $\hat{\mathbf c}$ comes from the rotated and displaced section frame. Thus the camber rotates with incidence, twist and dihedral. The span direction $\hat{\mathbf s}(\eta)$ is in the y-z plane. It is one continuous field along the span, and every point of the lattice uses it: the edge nodes (leading edge, trailing edge, bound points, leg nodes and hinge points) and the control points. Thus the mean surface is the same surface at every mesh. Away from a fold, $\hat{\mathbf s}$ is the direction of the quarter-chord line (the central difference of the nodes at an edge node, the strip direction at a control point).

A fold is a node where the span direction of the geometry definition changes. Examples are a symmetric root with dihedral, a dihedral break and the common end of joined surfaces (`geometry.lattice._camber_folds`). At a two-sided fold, $\hat{\mathbf s}$ bisects the angle between the sides. On each side it turns to the direction of that side over the span length

```{math}
L = K\,\theta_h \max_\xi |c\, z_c|,
\qquad
\angle(\hat{\mathbf s}, \hat{\mathbf s}_{\mathrm{bis}}) = \theta_h\, b(d/L),
\qquad
b(t) = 3t^2 - 2t^3 \ (0 \le t \le 1),
```

Here $\theta_h$ is the half fold angle and $d$ is the span distance from
the fold in the y-z plane. Use the largest absolute height of the common
mean line at the fold. For two different end profiles, use the smaller
profile as described below. The turn is a spherical interpolation between
the bisector and the side direction. Where the next fold on the surface
is nearer than $2L$, limit the length on that side to half the distance
between folds. A length below $1.5L/K$ gives a warning. $K$ is
`CAMBER_FOLD_BLEND_FACTOR` = 3, a Ventorum setting. The length depends on the
geometry and is independent of the strip count.

The blend keeps every strip from turning over at every mesh. With $b' \le 1.5$, the offset direction turns at most at the rate $1.5\,\theta_h/L$, so the width of a strip at a chord station changes by at most $|c z_c| \cdot 1.5\,\theta_h / L \le 1.5/K$ of its reference width (plus the small terms of the change of chord and camber inside the blend). With $K = 3$ a strip keeps at least half its width. The earlier lattice took the bisector at the fold node and the side normal at the next node; the strip at the fold was then narrower by about $c z_c \sin\theta_h$ at each chord station and turned over when its width was smaller. `tests/test_camber_line_mesh.py` checks the strip widths down to root strips of $10^{-3}$ chord and fold angles up to 178 deg. For a typical dihedral the blend is short (a few hundredths of the chord), so a mesh with wider strips has only the fold node in it.

The normal of a panel follows the mean-line tangent at its control point, with the offset normal $\hat{\mathbf n}$ of the field at the span station of the control point:

```{math}
\mathbf t = \hat{\mathbf c} + z_c'(\xi_{cp})\hat{\mathbf n},
\qquad
\hat{\mathbf n}_{bc} = \frac{\mathbf t\times\hat{\mathbf s}_{\mathrm{strip}}}{|\mathbf t\times\hat{\mathbf s}_{\mathrm{strip}}|}.
```

The spanwise change of the offset (taper, a change of section, the fold blend) does not enter $\hat{\mathbf n}_{bc}$.

The normal uses the spline slope at the actual control point. The chordwise legs follow the mean surface: the legs of a panel run from its bound points through the bound points of the panels aft of it on the same strip edge to the trailing edge, with one node on the mean surface between each two bound points, and one node between the last bound point and the trailing edge (see [Vortex kernels](vortex_kernels.md)). A straight leg from a bound point on the curved mean line to the trailing edge would leave the mean surface and pass close to the control points of narrow strips. The node of the last panel is half a panel length aft of its bound point: the middle chord fraction to the bound point that a next panel of the same length would have, which is the chord fraction of its control point when CLAF = 1. Without it the legs of the last panel ran straight to the trailing edge, off the curved mean line at its control point by the sagitta of the mean line over the panel. On a tip strip narrower than that offset, the influence of the own legs at the control point collapsed and the circulation of the panel grew with the spanwise count. `tests/test_camber_line_mesh.py` checks the convergence of CL and Cm up to 128 spanwise panels (NACA 4412 and 6409 sections, dihedral 0, 5 and 10 deg, cosine and default spacing) and the side force in sideslip. Flap panels retain the normal rotation about the hinge axis.

The forces on a geometric mean surface already produce its camber moment. The CPU and GPU therefore exclude the section polar moment on these strips. A shape and a polar can still give different zero-lift angles. For this check the lattice integrates the spline slope on each knot interval with Gauss-Legendre quadrature. It uses the thin-airfoil relation of Katz and Plotkin (2001),

```{math}
\alpha_{L0} = \frac{1}{\pi}\int_0^\pi z'_c((1-\cos\theta)/2)(1-\cos\theta)\,d\theta.
```

A difference greater than 0.5 deg gives one warning per defining section. The shape sets the inviscid boundary condition. The zero-lift angle depends much less on the section point count when the lattice keeps the section angle. Sampling still affects the surface ordinates. The vertical mean can also differ from the analytic NACA mean line because NACA applies the thickness normal to that line (Abbott and von Doenhoff, 1959, sections 6.4 and 6.5).

A surface with a missing section shape retains the zero-lift-line approximation over the whole surface. Its boundary-condition normal is the geometric normal of the strip turned nose up by $-\alpha_{L0}$ about the spanwise axis in the y-z plane. Its section pitching moment is still added. A mix of supplied and missing shapes adds a result note in free air and in ground effect. Lifting-line collocation and a vortex lattice with one chordwise panel retain this model, including their section-mode controls.

At a common end chord, blend the profiles and directions before taking
the mean of the end offsets. Use this offset for the vortex endpoints,
leg nodes and hinge line. An interior edge on a branch can also lie
within the geometric tolerance. Keep its local height and direction.
Including this sample in the mean would move the common end when the
sample enters or leaves the group. Node displacements change the chord
length and the local frame before the offset is applied. The control
point uses the chord at its span station.

**Different mean lines at a joint.** Consider a cambered wing and a
winglet with less camber. An average at the joint alone leaves a step from the shared
vortex to each surface. The strip widths decrease with refinement, but
the step remains. The chordwise legs can then pass on the same side of
a control point. A straight leg on the flat side can also depart from
the curved leg on the wing. This changes the normal influence and can
give oscillating strip loads even at zero sideslip.

Compare the two physical end profiles before the tip correction.
A missing mean line counts as flat. Let $z_1$ be the profile with the
larger absolute peak and $z_2$ the other profile, both in chord units.
Evaluate the difference on the union of the two sets of chord stations.
Use the end chord $c$ [m] on the first side.

$$
\Delta H = c\max_\xi |z_1(\xi)-z_2(\xi)|.
$$

For $\Delta H=0$ keep the original lattice. Otherwise measure $d$ [m]
from the joint along the quarter-chord line in the y-z plane. On the
first side replace the local height $z(d,\xi)$ in chord units by

$$
z_{\rm lat}(d,\xi) = b(t)z(d,\xi) + [1-b(t)]z_2(\xi),
\qquad t=\min\left(1,\frac{d}{K\Delta H}\right).
$$

The same cubic applies at zero dihedral. Its contribution to the height
gradient for a constant section is at most $1.5/K$. A flat second side
puts the shared row on the chord. The offset then needs no turn at the
fold. An interior edge within the join tolerance keeps its local excess
height. Apply the blend to vortex endpoints, leg nodes, hinge points and
control points. Keep the full section slope for tangency and the physical
mean line for clearance. The adjoint differentiates the span distances,
the end chord and the offsets of both profiles.

**Different chords at a joint.** The mean lines of two chords are different
curves on the line of the joint. The height of each branch thus goes to
zero there, with $\Delta H$ the largest height of its own profile, also on a
surface that passes through the joint. For a chord difference below
`CHORD_FADE` of the shorter chord, the rule of equal chords fades out (see
[Joints of surfaces with different chords](#joints-of-surfaces-with-different-chords)).

**Three or more branches.** Use the profile with the smallest absolute
peak as $z_2$. Apply the same difference and height blend to each
branch. At a junction of three or more surfaces, a surface can pass
through the joint. Interpolate its profile at the shared station.
Count the profile once and include both adjacent strips in the turn.
The common profile is flat if any branch has no mean line.
For a nonzero common height, use the span directions in lattice order
from left to right. Let $\alpha_i=\operatorname{atan2}(s_{iz},s_{iy})$
[rad] be the raw angle of branch $i$ in the y-z plane, and $N$ the
number of branches. Use the circular mean of the branch angles as the
reference angle,
$$
\phi_0=\operatorname{atan2}\!\Bigl(\sum_i\sin\alpha_i,\;\sum_i\cos\alpha_i\Bigr),
$$
the direction of the resultant of the branch unit vectors
([K. V. Mardia and P. E. Jupp, *Directional Statistics*, Wiley (2000),
chapter 2](https://doi.org/10.1002/9780470316979)). Lift every
branch angle into the interval $[\phi_0-\pi,\phi_0+\pi]$ around this
reference:
$$
\phi_i=\phi_0+\operatorname{atan2}\!\bigl(\sin(\alpha_i-\phi_0),
\cos(\alpha_i-\phi_0)\bigr).
$$
Each branch takes its representative within $\pi$ of the reference.
The sums do not depend on the order of the branches, so the common
direction does not depend on the order of the surfaces in the
aircraft. A reference at one of the branches does: for a wing with
branches at $+100$ and $-100$ deg, the reference at the upper branch
puts the lower branch at $260$ deg and the mean at $120$ deg, not at
$0$ deg. The code first lifts the angles around the first branch,
$d_i=\operatorname{atan2}\bigl(\sin(\alpha_i-\alpha_0),\cos(\alpha_i-\alpha_0)\bigr)$,
and finds the circular mean $r$ of the $d_i$. It then adds whole turns,
$\phi_i=\alpha_0+d_i+2\pi k_i$ with
$k_i=\operatorname{round}\bigl((r-d_i)/(2\pi)\bigr)$. These are the
angles above, up to a common whole turn that does not change the common
direction. The production lattice (float64) finds the $k_i$ once and
stores them with the joint. The gradient reference uses the same $k_i$,
also in float32. The $k_i$ are constants, so the adjoint differentiates
the lifted angles alone.
When the resultant length is not more than $10^{-9}N$
(`JOINT_MEAN_RESULTANT_FLOOR`, for example three branches $120$ deg
apart), the branches have no mean direction. The reference then is the
first branch, and the common direction depends on the order of the
surfaces. When the joint has a nonzero common height, a mesh note
names the surfaces of the joint. The trust score shows the note. A
branch with $|\alpha_i-\phi_0|=\pi$ (modulo $2\pi$) lies on the cut:
its lifted angle can be $\phi_0+\pi$ or $\phi_0-\pi$, which depends on
the round-off and so on the order of the surfaces. The common
direction can then change by $2\pi/N$ between two orders. The
unwrapping is continuous and
differentiable inside the interval. The angle that minimizes
$\sum_i(\phi_i-\phi)^2$ is the arithmetic mean $\bar\phi$.
This extends the two-sided bisector to several branches. On each
branch use $\theta_h=|\phi_i-\bar\phi|$ in the turn length and
interpolation above. On a through surface use the larger of its two
turn angles for the length. A branch along the mean needs no turn. The
adjoint differentiates the unwrapped angles, the common direction and
each turn length.
When a section moves, the interpolated peak on the lattice changes
the turn length. The largest difference between the physical profiles
changes the height blend length. The adjoint includes both effects for
a fixed set of branches and a fixed choice of common profile.

Refine the span and chord grids separately. Check the changes in
rolling and yawing moment against the scale of each coefficient.
A small absolute change can still be a large fraction of the moment.
A common geometric offset alone does not verify the load model at a
sharp junction.

[W. H. Mason, *Applied Computational Aerodynamics* (1998), section 6.7,
equations 6-91 to 6-97](https://archive.aoe.vt.edu/mason/Mason_f/CAtxtChap6.pdf#page=27)
gives the general normal condition and the chord-plane approximation
with the camber slope. The choice of joint and the local transition
are Ventorum approximations. Check the lateral loads on successive
meshes. Near the ground the height approximation also changes the
induced velocity from the image.

Mean-line camber offsets carry through the adjoint gradient chains (`nodes`, `planform`, `controls`) just like geometric flaps. A flat mean line also sets the boundary condition and replaces the polar pitching moment. The planform derivatives of lift and moment with respect to the polar zero-lift angle are then zero. Surfaces where all sections have a shape given refuse the `sections` input with `GradientScopeError` until section shapes admit shape derivatives. Node and planform gradients remain available for the turned-normal fallback and for one-panel lattices. Their checks compare with differences of production results.

The mean-surface and lumped-vortex models follow J. Katz and A. Plotkin (2001). C. Coulliette and A. Plotkin (1996) apply discrete vortices on a real camber line in ground effect. The mean-plane approximation has additional limits near the ground (S. E. Widnall and T. M. Barrows, 1970). The independent two-dimensional reference in `ventorum.reference.cambered_plate` solves both the image-reduced system and an explicit two-plate system.

### Deformed geometry

Node displacements give a deformed geometry, for example for aeroelastic analysis. `LiftingSurface.node_displacements` (a `NodeDisplacements`) holds the displacements [m] of the leading-edge and trailing-edge nodes at each strip edge of the defining half of the surface, from root to tip, in geometry axes. The lattice adds them to the undeformed nodes. The chord of an edge is then $|\mathbf x_{te} - \mathbf x_{le}|$ of the displaced nodes. All the other lattice data (strips, panels, control points, normals and control surfaces) come from the displaced nodes with the method above.

The number and the stations of the edges depend on the mesh settings and on the solver (the `auto` spacing of the lifting line is different from that of the vortex lattice). `ventorum.geometry.undeformed_nodes` gives the nodes of the mesh for one settings object and one solver. Use the same settings and solver for `undeformed_nodes` and for the analysis. When `NodeDisplacements.eta` holds the edge stations, the lattice compares them with the stations of the mesh and refuses a mismatch.

The left half of a symmetric surface and a mirror copy (`mirrored()`) get the mirror image (y to -y) of the displaced defining half. Thus a symmetric surface stays symmetric. An asymmetric deformation needs two surfaces with `is_symmetric=False`, each with its own displacements.

The reference values $S_{\text{ref}}$, $b_{\text{ref}}$ and $c_{\text{ref}}$ stay on the undeformed geometry. In ground effect the height is measured from `Aircraft.ref_point` (the default), or from `Aircraft.root_point` (`height_ref='qc'` or `'te'`), which is computed on the undeformed geometry; with `height_ref='min'` it is the height of the lowest deformed node. The strip twist array keeps the undeformed (jig) twist; the displaced nodes and the normals hold the deformed shape. The wake leaves the deformed trailing edge along the free stream or the body axis, as for an undeformed surface.

## Experimental steady wake

The [optional wake calculation](../user/solvers.md#inspect-an-experimental-relaxed-wake)
uses the horseshoes of J. Katz and A. Plotkin (2001). It also applies to
the numerical forms of Lanchester–Prandtl lifting-line theory. It keeps
the [section points and force points](numerical_lifting_line.md) of the
selected lifting line. W. F. Phillips and D. O. Snyder (2000) give the
local section equation. O. Sugar-Gabor (2018) describes wake relaxation
with a nonlinear lifting line.

### Attachment and induction

Sum the panel circulations along each strip to obtain $G$ [m²/s].
The right edge carries $+G$ downstream. The left edge carries $-G$.
Thus interior paths carry circulation differences. Add the two signed
fields separately if the source cores differ. At an edge with zero net
strength keep the streamline as a tracer.

Let $\mathbf e$ be the free-stream unit vector and $s=\mathbf e\cdot
\mathbf X$ [m]. Put a common exit plane a distance `length` times the
reference chord $c$ [m] past the last trailing edge in $s$. Use at least
two segments per path. Each surface has enough rows to keep every
$\Delta s$ at or below `step` times $c$. Use uniform stations along each
path. Continue the last surface leg tangentially for the first segment.
Pin both its ends. Start the remaining paths parallel to $\mathbf e$.
Continue from the exit with analytic rays parallel to $\mathbf e$.

For each path subtract the original ray once. Add all finite segments
and the new ray. Apply this velocity difference in the bound system,
at the load points and in wake convection. Use the same
[finite cores](vortex_kernels.md) as the straight calculation. For
cross-group induction at a wake node, the narrower adjacent strip
sets the target radius. A straight segment gives zero induction on
its own line. Keep the induction of the rest of that filament.
W. Van Hoydonck, M. Gerritsma and M. van Tooren (2012) discuss limits
of filament models for curved vortices. Splitting a straight ray can
itself change the regularized field. Check this effect near a tail.

In ground effect, reflect the evaluation point and then reflect the
induced velocity back. Add it to the real field. This gives the field
of the instantaneous mirror with opposite circulation. Each pair
cancels normal velocity on the slip plane. B. Maskew (1973, section
4.2) describes wake retracing with images.

### Coupled iteration

Rebuild the wake influence and solve for circulation. Use the total
velocity $\mathbf V$ [m/s] at the midpoint of each free segment of
the current state. For each path sum the following target steps from
the pinned release point.

$$
\Delta\mathbf X^* = \Delta s\,\frac{\mathbf V}{\mathbf V\cdot\mathbf e},
\qquad
\mathbf X_{\rm next}=\mathbf X+\lambda(\mathbf X^*-\mathbf X).
$$

Stop if the downstream speed is nonpositive. Update all paths together.
The default displacement fraction $\lambda$ is one half. S. C. Smith
(1996, section 6) used this fraction in a hybrid wake method. Ventorum
uses simultaneous midpoint updates and permits temporary residual
growth. If a trial fails the solve or geometry checks, halve the
fraction up to eight times. Check ground contact, local face orientation
and possible contact with a different surface or sheet. Check the initial
sheet and the region swept by each face during an update. For each strip
of another surface, bound the leading and deflected trailing edges,
bound and control points, both sets of leg nodes, flap hinges and any
stored physical mean-line points. The convex hull of these points can
include empty space, so the test can refuse a close pass. These tests
cannot certify separation from the parent or exclude all self-contact.

Use the largest undamped slope defect
$\lVert(\Delta\mathbf X^*-\Delta\mathbf X)/\Delta s\rVert$
and accumulated defect $\lVert\mathbf X^*-\mathbf X\rVert/c$.
Require both and the largest change in $G/(V_\infty c)$ below $10^{-5}$.
Require changes below $10^{-7}$ for total and component lift coefficients,
side force coefficient, both induced drag coefficients and all three
moment coefficients. Require three successive updates. The default
limit is 200 updates. These are numerical controls in Ventorum.

Only the real surfaces receive loads. For the VLM, keep the
[leg force rules](forces_and_moments.md#leg-forces-derivation) of the
rigid lattice. The leg type and scale come from the mesh before flap
deflection. On shared legs aft of the hinge, use only the velocity
tangent to the deflected flap. With the original rays and no finite
wake segments, the strip forces and moments must match the rigid solve.

Use the displaced exit trace for the [Trefftz sum](forces_and_moments.md).
The rays and the pinned segment have no alignment test.
At each free face centre, take the
absolute normal component of the total velocity and divide by flight
speed. `face_residual` is the maximum of these ratios. It measures local
leakage between paths. It does not enter the iteration test, which stops
the updates. After the last update, compare it with `FACE_LEAKAGE_LIMIT`
(0.25). If it is above this limit, `converged` is False and a warning
gives the leakage and the limit. The paths and loads are unchanged. The
limit is a numerical control in Ventorum. It comes from the study cases:
plain wings and a coarse raised-tail mesh stayed below it, and the swept
flap cases below were above it.

In a VLM case with a raised tail in ground effect, the peak leakage
increased with mesh refinement, while the paths met the iteration test
on each mesh. The peaks are local values for this case. Convergence of
the paths alone does not establish a force-free sheet, a converged exit
trace or better accuracy. Check sensitivity to spacing and free length
independently.

### Low ground clearance

Close to the ground the induced velocity at a wake segment can turn
against the free stream. The retrace then finds a nonpositive downstream
speed. It stops and returns the last iterate with a warning. The method
does not continue a path that turns upstream.

:::{include} ../_measured.inc
:start-after: <!-- relaxed-wake-clearance:start -->
:end-before: <!-- relaxed-wake-clearance:end -->
:::

A different spanwise spacing can let the same wing converge. Such a result is not verified. Treat it as a sensitivity
check only.

### Sensitivity to a deflected flap

Consider a rectangular wing with 4 m span, 1 m chord and 45 deg sweep.
The full-span flap has a hinge at 0.75 chord. Use an angle of attack of
10 deg and take moments about the point 1.25 m aft of the root leading
edge. In ground effect, the height of this point is 0.6 m. Use 8 uniform
strips per half-span, 4 chordwise panels and a free length of 2 chords.
The changes below are relaxed minus rigid. Peak leakage is a fraction
of flight speed. The script `validation/document_numbers.py` computes
these values.

:::{include} ../_measured.inc
:start-after: <!-- relaxed-wake-flap:start -->
:end-before: <!-- relaxed-wake-flap:end -->
:::

In a study of flap comparisons with more deflections, heights and free
lengths, many runs did not meet the iteration test of the paths and
loads. No case with a 30 deg flap in ground effect met it. A run with
the smaller flap deflection and a long free length also failed, and so
did a run in free air with a short free length.
The results do not establish a reliable load correction.

## Wake outflow in sideslip

The bound legs follow the wing to the trailing edge. The free legs
start there, as in the sideslip lattice of Miranda, Elliot and Baker
(1977, figure 7). On a rounded tip the trailing edge can turn far
enough for the projected wake to run back over the wing. To see this,
let $\mathbf t$ [m] go from the left end to the right end of a
trailing-edge segment. Let $\mathbf d$ be the unit wake direction.
The signed transverse width in plan view, up to a positive scale, is

$$
w = d_x t_y - d_y t_x .
$$

For example, at a right tip in positive sideslip, $d_y<0$. The
trailing edge moves forward towards the tip, so $t_x<0$. When
$d_y t_x>d_x t_y$, a ray from the right end passes ahead of the
trailing edge as it moves inboard. The transverse order of the rays
reverses. A tip strip can then lose much of its normal influence.
The circulation can be very sensitive to the mesh even with a small
linear solve residual. The ray can pass above the surface in three
dimensions. A test of core clearance alone cannot detect this fold.

### Strips with an inflow trailing edge

A strip can also stand at an angle to the horizontal plane, for example
on a fin or a winglet. Let $\mathbf n$ be the unit normal of the strip.
The width of its wake along its own surface is

$$
w = \mathbf d\cdot(\mathbf t\times\mathbf n).
$$

On a flat wing this is the plan-view width above. With $w>0$ the stream
leaves the surface through the trailing edge of the strip (an outflow
edge). With $w<0$ the stream enters the surface there (an inflow edge).

In the linear theory of a lifting surface, the trailing edge is the
part of the outline where the stream leaves the wing. K. Krienes (1940)
sets the outflow condition on this part for an elliptic wing in yaw. The
part turns with the stream. No wake leaves an inflow edge. There the
jump of the potential, and thus the circulation, is zero, as at a
leading edge. The lattice does not apply this condition. It sheds a wake
from each strip, also from an inflow strip. The wake then lies over the
wing.

With these wakes, the flow equations do not determine the circulation of
such a strip. To see this, let $\delta$ [m^2/s] be a function of the
position across the stream. Add $\delta$ to the jump of the potential on
the wing, along each streamline from the inflow edge to the outflow edge.
The wake of the inflow edge has the opposite orientation, because its
width is negative. It adds $-\delta$ from the inflow edge to infinity.
The wake of the outflow edge adds $+\delta$ from there to infinity. The
sum is zero at every point. So $\delta$ changes the circulation but not
the flow.

The lattice can represent $\delta$ only approximately. Thus its matrix
has a small eigenvalue in place of the zero. The value depends on the
mesh and on the two flow angles, and it can have either sign. Where it
passes through zero, the loads are not bounded. A finer mesh can have
more such angles, so the loads do not converge.

The effect starts at a small sideslip on each rounded tip, for every
aspect ratio. A straight trailing edge that is swept by the angle
$\Lambda$ becomes an inflow edge on one half of the wing where
$\tan\lvert\beta\rvert\tan\lvert\Lambda\rvert>\cos\alpha$: on the
windward half for a forward sweep, and on the lee half for a backward
sweep. An unswept straight trailing edge, as on a delta wing, has no
inflow edge. A winglet with a rounded tip has an inflow edge near its end
also without sideslip: below the wing at a positive angle of attack, and
above the wing at a negative one.

A flat circular wing shows the size of the errors. Sideslip only turns
its loads, so the exact lift is known at each angle. The table is for an
angle of attack of 4 deg, 4 chordwise panels and the strips per half
span in the header.

:::{include} ../_measured.inc
:start-after: <!-- inflow-wake:start -->
:end-before: <!-- inflow-wake:end -->
:::

The rating uses the solved circulation. In a sound solution, the
circulation falls from the inner end of the inflow strips to the tip.
For each sheet of joined surfaces with load, the rule takes

- the largest circulation of the inflow strips, as a fraction of the
  largest one of the outflow strips;
- the sum of $\lvert\Gamma w\rvert$ of the inflow strips, as a fraction
  of the sum of the outflow strips. This is the ratio of the lift in the
  two wakes.

The limit of the first value is `_INFLOW_CIRCULATION_LIMIT` (0.64). It
rises with the elliptic loading at the inner end of the inflow strips,
up to `_INFLOW_CIRCULATION_MAX` (1.1). The limit of the second value is
`_INFLOW_LIFT_LIMIT` (0.15). Past a limit the rating is UNRELIABLE. The
rating is at most LOW above two thirds of the first limit, and when the
inflow strips have more than a quarter of the span
(`ventorum.core.trust._inflow_wake_load`). The rule applies to the vortex
lattice, the lifting lines and their viscous coupling, on the CPU and
the GPU. The limits are code settings. They come from a comparison with
lattices whose inflow strips shed no wake. They do not separate all
cases. Some results with a large lift error stay within the limits, most
often for a wing with winglets. A few good results are past them.

The rule can miss an error. A comparison of two meshes does not find
each of these errors, because a wrong load can be the same on successive
meshes. In free air, also compare with `wake_alignment="body"`. This
wake leaves the wing at every trailing edge. It omits the lateral motion
of the wake, so the rolling moment of an unswept wing in sideslip is too
large. In free air the 3D panel method sheds the same wake, along the
body $x$ axis (see [3D panel method](panel3d.md)). Thus it is not a
second check there. Near the ground, the 3D panel method sheds along the
free stream. Krienes gives the solution of an elliptic wing for
comparison.

### Fold note

The CPU and GPU check the physical trailing edge once in each case
setup. A resolved change from positive to nonpositive width, or the
reverse, between two strips that share an end of the trailing edge gives
a trust note. A sharp apex, where the edge turns by 90 deg or more, does
not. The order of the surfaces has no effect. Where the ends of three or
more strips meet, only two strips of one surface count.
The case keeps the note in `details["notes"]`. The solve proceeds with
the selected wake. The rigid free-stream wake then crosses the planform.
This is a limit of the model, so the VLM rating is at most MODERATE,
also when the circulation is sound.
The check applies with and without sideslip. A winglet below the wing
with a rounded tip can fold without sideslip.
Use the body-axis wake or a relaxed wake for such a case. The
[condition and strip checks](trust_score.md) can set the rating to
UNRELIABLE independently of the fold.

Check the tip load and the totals on successive meshes. A highly tapered
cambered tip can give unstable loads even with a body wake or zero
sideslip.

### Camber at a strongly tapered tip

At a rounded tip the chord can change much faster than the span
coordinate. The two ends of a bound vortex then have very different
camber heights, even for identical section profiles. The control point
and a leg can be close in plan view but far apart in height. For a
long streamwise filament at transverse distance $d$ [m] and height
difference $h$ [m], the vertical velocity from the Biot-Savart law
has a factor $d/(d^2+h^2)$. Relative to the coplanar value the factor
is $d^2/(d^2+h^2)$. A height difference equal to the transverse
distance halves that contribution. Weak normal influence on the tip
can make a combination of chord rows nearly singular.

[W. H. Mason, *Applied Computational Aerodynamics*, equations 6-91
to 6-97 and section 6.8](https://archive.aoe.vt.edu/mason/Mason_f/CAtxtChap6.pdf#page=27)
gives the reference-plane approximation with camber slope in the
boundary condition. He also cautions against short span intervals
at highly swept edges. The following continuous blend between the
mean surface and the chord plane is a Ventorum approximation.
It has no calibrated error bound.

Use the input sections of the untwisted half wing. Write $w_i$ [m]
for each interval length in the y-z plane and $s_i$ [m] for the
distance from station $i$ to the tip along that line. Let $m_i$ be
the largest absolute mean-line ordinate in chord units at the spline
knots. Set $H=\max_i c_i m_i$ [m]. A flat profile needs no correction.

Let $a$ be the positive part of the mean leading-edge slope
$\Delta x_{LE}/\sum w_i$ from root to tip. Let $b$ be the positive
part of $-\Delta x_{TE}/\sum w_i$. Estimate the part of the camber
change due to both edges turning inwards, relative to the width, by

$$
q_i = 2\max(m_i,m_{i+1})\min\left(
  \frac{\Delta x_{LE,i}}{w_i}-a,\,
  -\frac{\Delta x_{TE,i}}{w_i}-b\right).
$$

The smaller of the two turns gives the common inward displacement.
The factor two counts both edges. A straight leading or trailing edge
needs no blend. Define $B(t)=u^2(3-2u)$ with $u$ clipped to $[0,1]$
from $t$, and $P(d)=B((d-H)/(3H))$. This uses the same length factor
as the camber blend at a fold. Use $q=\max_i q_i[1-P(s_{i+1})]$
to exclude turns far from the tip.

The long filament loses the fraction $L(q)=q^2/(1+q^2)$ of its
coplanar normal influence. Start to reduce the height at a quarter
width and reach the chord plane at one width. These limits correspond
to losses of $1/17$ and $1/2$. For $q>1/4$, set

$$
A=B\left(\frac{L(q)-1/17}{1/2-1/17}\right),\qquad
f_i=1-A\left[1-\max(P(s_i),P(w_{i-1}))\right].
$$

Keep $f=1$ at the root and use $f=1-A$ at the tip. Otherwise use
$f=1$ everywhere when $q\leq1/4$. The width term keeps the physical
height at a station that ends a wide inboard interval. The geometry
of the input sections sets the blend independently of the mesh.

Interpolate $f_i z_i(\xi)$ for the height at each edge, leg node and
control point. Two legs at a shared edge use the same ordinate.
Interpolate the original section slopes for the tangency equation.
The ring lattice uses these same points and normals. Ground clearance
uses samples of the physical profile as well. Compare results on
different meshes in ground effect. Reduced height changes induction
near the ground. It cannot prevent instability of a free wake that
turns back over a strongly swept tip.

The adjoint uses the reduced chordwise derivative of height and the
original derivative of the boundary slope. For planform derivatives it
also differentiates the section factors. It evaluates the same formula
in PyTorch from the section stations, chords, leading-edge positions,
span, sweep and dihedral. The section mean lines stay fixed data.

## Equations

The flow-tangency condition at the control point $\mathbf P_i$ of panel $i$ is

```{math}
:label: eq-vlm
\sum_j A_{ij}\,\Gamma_j = -V_\infty\, \hat{\mathbf u}\cdot\hat{\mathbf n}_{bc,i},
\qquad A_{ij} = \mathbf v_{ij}\cdot\hat{\mathbf n}_{bc,i},
```

where $\mathbf v_{ij}$ [1/m] is the velocity at $\mathbf P_i$ from the horseshoe $j$ with unit circulation, including its mirror and ground images when they apply (see [Symmetry](symmetry.md) and [Ground effect](ground_effect.md)). The system is solved with one dense LU factorisation (LAPACK through `numpy.linalg.solve`).

With `SolverSettings.report_condition = True` (default False), the CPU solve uses the LU factorisation of `scipy.linalg.lu_factor` and estimates the 1-norm condition number $\kappa_1(A) = \|A\|_1 \|A^{-1}\|_1$ with the LAPACK routine `xGECON` (`ventorum.solvers.core.lu_solve_with_condition`). The routine uses the estimate of W. W. Hager (1984) as refined by N. J. Higham (1988): a lower bound of $\kappa_1$, normally within a factor of 3 of it. It costs a few solves with the LU factors, $O(n^2)$ against $O(n^3)$ for the factorisation. The estimate is in `SolveInfo.condition_number` and `result.details["condition_number"]`. The GPU pipelines do not give it. Thus the automatic device keeps a solve that asks for the estimate on the CPU; with the device "gpu" the value is None and a note says so. With the default the solve is `numpy.linalg.solve` and the results do not change. With the estimate, a value above $10^{10}$ (`ventorum.core.trust.CONDITION_NUMBER_WARNING`), or a value that is not finite, sets the VLM trust rating to UNRELIABLE and gives a warning. The numeric score stays the same. The relative error of the solution of a backward-stable solve is bounded by about $\kappa u$, with $u = 1.1 \times 10^{-16}$ the unit round-off of float64 (N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002, chapter 7). At $\kappa = 10^{10}$ the bound is $10^{-6}$: about 10 of the 16 significant float64 digits of the circulation can be lost, and about 6 remain.

## Section moments with one chordwise panel

With one row the lattice cannot resolve the chordwise load distribution.
Use thin-airfoil theory for the pitch damping and the flap hinge moment.
The polar couple of the section takes the factors and the direction of the
[section couple](forces_and_moments.md#section-couple-of-a-strip); the
pitch damping takes no sweep factor.
The [Prandtl-Glauert rule](compressibility.md) of H. Glauert (1928)
multiplies each section pressure coefficient by $1/\beta$, where
$\beta=\sqrt{1-M^2}$. The same factor applies to its moment integral.

Let $k$ [1/s] be the chordwise gradient of the normal onset velocity
from the body rates. Let $U_{3/4}$ [m/s] be the onset speed at the
three-quarter chord and $c$ [m] the strip chord. The added quarter-chord
moment coefficient and, without sweep, the section hinge-moment coefficient are

```{math}
\Delta c_{m,c/4}=-\frac{\pi k c}{8\beta U_{3/4}},
\qquad
c_h=\frac{c_{h\alpha}\alpha_{\mathrm{fp}}+c_{h\delta}\delta}{\beta}.
```

Use the incompressible [hinge derivatives](control_surfaces.md#thin-airfoil-section-hinge-moment) of
H. Glauert (1927) and the flap deflection $\delta$ [rad]. On a swept strip, the
hinge moment takes the factors of the
[section mode](control_surfaces.md#section-mode), and its dynamic pressure is
that of the onset in the section plane. The flat-plate
angle ahead of the hinge is $\alpha_{\mathrm{fp}}=\beta c_l/a_0-\tau\delta$
[rad] for the linear section law with lift slope $a_0$ [1/rad] and flap
effectiveness $\tau$. This angle changes with the induced velocity.
For two or more rows, the forces from the stretched lattice of
B. H. Goethert (1946) already include the pressure correction.

## Leg forces near a joined tip

The lattice applies the [leg force rules](forces_and_moments.md) to
the segment loads of J. Katz and A. Plotkin (2001, chapter 12).
Two matching ends can form a kink. The first interior edge of a
straight branch is still part of a smooth sheet. At a separation of
one strip width, round-off could put its legs into the kink group.
This removed their force as the wing tip passed the winglet root.

Use a strip tolerance factor of $1-0.1f_c=0.999$
(`JOIN_TOL_STRIP_FRACTION`), where $f_c=0.01$ is the vortex core
radius as a fraction of strip width. This leaves a tenth of a
core radius for coordinate subtraction at one width. Keep the chord
limits of the join test. For legs, measure width in the y-z plane.
For the surface join, use the length of the quarter-chord segment.

For a straight interior edge next to a joined end, let $D$ [m] be the
larger of the distances from its leading and trailing chord points
to the corresponding points on the other end. Linear interpolation
of the two difference vectors bounds the distance at every common
chord fraction by $D$. Let $w$ [m] be the least width beside the two
edges and $c$ [m] the shorter chord. Use

$$
T=\max(10^{-6}c,\min((1-0.1f_c)w,0.1c)),\qquad
u=\operatorname{clip}\left(\frac{D/T-0.9}{0.1},0,1\right).
$$

While the ends stay joined, multiply the tangential force of every
leg on this straight interior edge by $b(u)=3u^2-2u^3$. The chord
distance does not bound the separation of the cambered legs. A test
of individual segment matches could switch inside the blend and
cause a load step. Select the whole edge from the joined ends for
both upward and downward branches. Keep the fold rule at a real
change of span direction. The cubic joins zero force to full force
with zero slope at both limits. The last tenth of the tolerance
confines the transition to the vicinity of the old switch. With
several joined ends use the smallest weight. Both strips at the edge
use the same rule, including the aft segments of curved legs. Use
the chords before camber and flap motion. A rigid transform keeps
the original strip widths. The adjoint differentiates the joint
weight through the gap, width and chord. This is a Ventorum
approximation for a fixed end connection. Opening a join or changing
the mesh can still change the topology.

## Yaw due to aileron

Use the near-field moment for yaw. The [Trefftz-plane diagnostic](forces_and_moments.md#far-field-lateral-diagnostics) `Cn_trefftz` gives the first moment of the wake drag distribution. Drela (2014, sections 6.4.4 and 6.5.5 to 6.5.6) uses the surface forces for moments and the wake for total forces. Katz and Plotkin (2001, section 12.1) give the two drag sums for a single lifting line. Two effects matter when the lattice has several chordwise rows.

### Side forces

At zero sideslip, take $x_s$ [m] downstream along the free stream and $y$ [m] to the right. Measure both from the moment reference point. Let $D$ and $Y$ [N] be the force components along these axes. Use the dynamic pressure $q_\infty$ [Pa], reference area $S$ [m$^2$] and reference span $b$ [m]. For the vortex forces alone, the stability-axis coefficient with positive yaw to the right is

```{math}
q_\infty S b\, C_{n,s} = \sum_i y_i D_i - \sum_i x_{s,i} Y_i .
```

The wake has no chordwise arm for the second sum. The side force includes the free tip loads and the loads on the tilted bound vortices at a sealed aileron join. The chordwise control moves the trailing edge, so the wake trace also turns at the join. For a comparison of drag moments, remove the side-force moment of every segment. Keep the drag of the free legs. See Lan (1981, sections 3.2 and 3.3) for the separate contributions of streamwise vorticity and edge suction to lateral loads.

### Chordwise positions of the vortices

Even the first sum can differ from the moment of the wake drag. Consider a flat rectangular lattice in free air. Keep the solved panel circulations $\Gamma_j$ [m$^2$/s]. Put the vortices in the plane of the undeformed wing and align the wake with its chord. Omit the core. This gives a small-angle estimate of the drag moment.

Let the bound segment of source $j$ run from $a_j$ to $b_j$ in span at $x_j$. At the bound force point $(x_i,y_i)$ put $X=x_i-x_j$, $A=y_i-a_j$, $B=y_i-b_j$ and $R(t)=\sqrt{X^2+t^2}$, all in m. The [Biot-Savart law](vortex_kernels.md#biot-savart-law) gives the vertical velocity [m/s] from the bound segment and its two semi-infinite legs. In units of $\Gamma_j/(4\pi)$ the bound term is $(B/R(B)-A/R(A))/X$. The right leg gives $(1+X/R(B))/B$. Subtract the same expression with $A$ for the left leg. Thus

```{math}
w_{ij} = \frac{\Gamma_j}{4\pi}
\left[\frac{1}{B}-\frac{1}{A}+K_{ij}\right],
\qquad K_{ij} = \frac{R(B)/B-R(A)/A}{X}.
```

For $X=0$ set $K_{ij}=0$. The bound segment induces no velocity on its own line. The first two terms give half the Trefftz wash. They depend only on the strip circulation after summation over the source rows. The last term changes sign when the row order reverses. The wake trace loses this information.

Munk's stagger theorem concerns total induced drag. To see why the moment differs, consider two elements separated in span. For a source of width $\mathrm{d}y'$ at $y'$, the last term is $X\,\mathrm{d}y'/[(y_i-y')^2 R(y_i-y')]$ to first order in the width. Exchanging source and target reverses the corresponding drag contribution. The pair cancels in total drag. In the moment it leaves the drag contribution times $y_i-y'$. Refining the mesh retains these interactions when the chordwise loading varies along the span.

The chordwise legs in this planar model are parallel to the stream. Only the bound segments give drag. For air density $\rho$ [kg/m$^3$] and strip width $\Delta y_i$ [m], segment $i$ gives $D_i=-\rho\Gamma_i\Delta y_i\sum_j w_{ij}$ [N]. Subtracting the moment of the wake drag gives the estimate for the deflected wing

```{math}
C_{n,\mathrm{drag}}-C_{n,T}
\simeq -\frac{\rho}{4\pi q_\infty S b}
\sum_i y_i\,\Delta y_i\,\Gamma_i\sum_j K_{ij}\Gamma_j .
```

`tests/test_leg_forces.py` checks this estimate against the difference on the deflected wing. It uses the same span station as the wash for the drag arm. On a cosine mesh this station can differ from the strip midpoint.

**Trust note.** A difference between the two yaw values can persist after mesh refinement. Check the near-field yaw derivative with finer spanwise and chordwise meshes. Check the side forces separately. Agreement of total drag alone cannot establish the accuracy of the yaw derivative or the tip suction.

## Assumptions

- Thin surfaces: thickness enters only through the section data. Inviscid, attached flow. The flow is incompressible unless `mach` is set (see the envelope below).
- Linear section data. A tabulated polar enters through its linear fit, with a warning; stall is not modelled.
- Small disturbances: the boundary condition is applied on the mean surface, and the wake is rigid and straight (along the free stream by default).

## Envelope

- No stall: for the start of stall on an unswept wing use the nonlinear lifting line.
- No leading-edge or side-edge vortex lift (E. C. Polhamus 1966; J. E. Lamar 1974). The trust score does not model this lift; its calibrated error model covers the measured sweep and aspect-ratio errors of attached flow (see [Trust score](trust_score.md)).
- Compressibility: with `FlightCondition.mach` set, the vortex lattice applies the Prandtl-Glauert rule in the form of Goethert in free air, on the CPU and on the GPU (see [Compressibility correction](compressibility.md)). Ground effect refuses `mach > 0`. Above the Mach number `ventorum.core.constants.MACH_LIMIT_INCOMPRESSIBLE` (0.3) the case is outside the envelope and the compressibility penalty applies. The solver refuses a Mach number of 0.7 or more.
- Two surfaces that overlap are refused (`check_overlaps`): two control points of different surfaces are closer than the smaller of 1e-3 times the smaller local chord and 0.25 times the smaller local strip width of the two strips.
- In ground effect, panels longer than the gap get a trust penalty.
- **Winglet junctions.** At a joined edge of two surfaces with a fold above `ventorum.core.trust.WINGLET_KINK_NOTE_DEG` (30 deg), for example a wing with 90 deg winglets, the near-field lift and lateral loads do not converge with more strips. The cause is the corner of the bound vortex at the fold: each halving of the strip width adds about the same step (see [Loads at a fold](forces_and_moments.md#loads-at-a-fold)). More chordwise panels make the step smaller. Narrower strips at the fold do not help. The Trefftz-plane induced drag and `CY_farfield` converge. The automatic spacing makes no narrow strips at a joint. The angle alone gives a trust note with no penalty. Above this angle the joint approximation for different mean lines is unverified. It limits the rating to MODERATE. A step of the strip width at the joint adds an error of its own (see [Strip widths at a joint](#strip-widths-at-a-joint)). Compare the side force with `CY_farfield`, and use more chordwise panels, before you use the lateral values of such a geometry.
- **Root dihedral.** On a flat wing with root dihedral, the near-field CL increases by about the same step at each doubling of the spanwise panel count: about $10^{-4}$ at 10 deg dihedral. The cause is the force on the bound vortex at the root apex, not the leg forces. The Trefftz-plane induced drag is converged. The numerical lifting line has the same behaviour. A root fold above `ventorum.core.trust.DIHEDRAL_BREAK_NOTE_DEG` (5 deg, that is 2.5 deg of dihedral) gives a trust note (no penalty).

## Implementation

- `ventorum.solvers.horseshoe.VortexLatticeSolver`, on `ventorum.solvers.lattice_base.LatticeSolver` (`resolve_n_chord`, `build`, `solve`, `solve_sweep`, `solve_batch`).
- `ventorum.geometry.lattice.build_lattice` (strips, panels, control points, normals, core groups); `ventorum.geometry.discretization` (spacing functions).
- `ventorum.solvers.core.assemble_vlm`, `solve_vlm`, `solve_vlm_batch`.
- In a sweep out of ground effect, the influence of the bound vortices and the chordwise legs does not change with the angle and is computed once (`VortexLattice.kernel_cache`); only the wake legs are computed for each angle.
- The GPU pipelines (`ventorum.gpu`) solve the same system in float32 or float64.

## Verification

- [V1](../verification_report.md), [V2](../verification_report.md): lifting-line limit of the method (high aspect ratio).
- [V3](../verification_report.md): lifting-surface checks (circular wing of W. Kinner 1937).
- [V4](../verification_report.md): grid convergence on swept wings.
- [V6](../verification_report.md): mesh convergence and conditioning.
- [V8](../verification_report.md): camber and section pitching moment.

## References

- B. Maskew, [*On the Influence of Camber and Non-Planar Vortex Wake on Wing Characteristics in Ground Effect*](https://reports.aerade.cranfield.ac.uk/bitstream/handle/1826.2/1277/arc-cp-1264.pdf?isAllowed=y&sequence=1), ARC CP 1264, 1973.
- S. C. Smith, [*A Computational and Experimental Study of Nonlinear Aspects of Induced Drag*](https://ntrs.nasa.gov/citations/19960015887), NASA TP 3598, 1996.
- W. Van Hoydonck, M. Gerritsma and M. van Tooren, [*On Core and Curvature Corrections used in Straight-Line Vortex Filament Methods*](https://arxiv.org/abs/1204.2699), 2012.
- W. F. Phillips and D. O. Snyder, [*Modern Adaptation of Prandtl's Classic Lifting-Line Theory*](https://doi.org/10.2514/2.2649), 2000.
- O. Sugar-Gabor, [*A general numerical unsteady non-linear lifting line model for engineering aerodynamics studies*](https://doi.org/10.1017/aer.2018.57), 2018.

- L. R. Miranda, R. D. Elliot and W. M. Baker, [*A Generalized Vortex Lattice Method for Subsonic and Supersonic Flow Applications*](https://ntrs.nasa.gov/citations/19780008059), NASA CR-2865, 1977, figure 7.
- V. M. Falkner, "The calculation of aerodynamic loading on surfaces of any shape", Aeronautical Research Council, R&M 1910, 1943.
- E. Pistolesi, "Betrachtungen über die gegenseitige Beeinflussung von Tragflügelsystemen", *Gesammelte Vorträge der Hauptversammlung 1937 der Lilienthal-Gesellschaft für Luftfahrtforschung*, 1937.
- J. Katz and A. Plotkin, [*Low-Speed Aerodynamics*](https://www.cambridge.org/core/books/lowspeed-aerodynamics/077FAF851C4582F1B7593809752C44AE), 2nd ed., Cambridge University Press, 2001, sections 5.5 and 12.1.
- M. Drela, [*Flight Vehicle Aerodynamics*](https://mitpress.mit.edu/9780262526449/flight-vehicle-aerodynamics/), MIT Press, 2014.
- M. M. Munk, [*The Minimum Induced Drag of Aerofoils*](https://ntrs.nasa.gov/citations/19930091456), NACA Report 121, 1923.
- C. E. Lan, [*Calculation of Lateral-Directional Stability Derivatives of Wings by a Nonplanar Quasi-Vortex-Lattice Method*](https://ntrs.nasa.gov/citations/19830022116), NASA CR-165659, 1981, sections 3.2 and 3.3.
- R. M. James, "On the remarkable accuracy of the vortex lattice method", *Computer Methods in Applied Mechanics and Engineering* 1, 1972, pp. 59-79.
- C. E. Lan, "A quasi-vortex-lattice method in thin wing theory", *Journal of Aircraft* 11(9), 1974, pp. 518-527.
- E. C. Polhamus, "A concept of the vortex lift of sharp-edge delta wings based on a leading-edge-suction analogy", NASA TN D-3767, 1966.
- J. E. Lamar, "Extension of leading-edge-suction analogy to wings with separated flow around the side edges at subsonic speeds", NASA TR R-428, 1974.
- W. Kinner, "Die kreisförmige Tragfläche auf potentialtheoretischer Grundlage", *Ingenieur-Archiv* 8, 1937, pp. 47-80.
- K. Krienes, [*The Elliptic Wing Based on the Potential Theory*](https://ntrs.nasa.gov/citations/19930094445), NACA TM 971, 1941 (translation of *Zeitschrift für angewandte Mathematik und Mechanik* 20(2), 1940), pages 38 to 41.
- C. Coulliette and A. Plotkin, ["Aerofoil ground effect revisited"](https://www.cambridge.org/core/journals/aeronautical-journal/article/abs/aerofoil-ground-effectrevisited/561E5C4DD13ED87435EF7B438859EE20), *The Aeronautical Journal* 100, 1996.
- S. E. Widnall and T. M. Barrows, ["An analytic solution for two- and three-dimensional wings in ground effect"](https://doi.org/10.1017/S0022112070000915), *Journal of Fluid Mechanics* 41, 1970, pp. 769-792.
- W. W. Hager, "Condition estimates", SIAM Journal on Scientific and Statistical Computing 5(2), 1984, pp. 311-316.
- N. J. Higham, "FORTRAN codes for estimating the one-norm of a real or complex matrix, with applications to condition estimation", ACM Transactions on Mathematical Software 14(4), 1988, pp. 381-396.
