# Control surfaces

This chapter describes the aerodynamic models of hinged control surfaces in Ventorum.

## Purpose

Control surfaces change the lift, pitching moment, rolling moment and yawing moment of lifting surfaces. A user can define control surfaces such as flaps, ailerons, elevators and rudders on any lifting surface. The vortex lattice method, the linear lifting line and the nonlinear lifting line calculate the effect of control deflection.

## Definition and signs

A control surface is a hinged aft portion of a lifting surface. The hinge position $E_h = \text{hinge\_x\_c}$ is the fraction of local chord from the leading edge.

A positive deflection is a right-hand rotation of the flap about its hinge axis. The axis points from the first to the second edge of each strip in the lattice order. On the defining half of a surface, this order runs from root to tip. On a horizontal surface, a positive deflection moves the trailing edge down on both halves. On a vertical fin with dihedral 90 deg, a positive deflection moves the trailing edge to $+y$. This sign matches a positive section twist.

On the left half of a symmetric surface and on a mirror copy, deflection depends on the `symmetric` flag:
- When `symmetric=True` (flaps, elevators), the flap deflection mirrors the right half. The rotation angle is $+\delta$ about the hinge axis on both halves.
- When `symmetric=False` (ailerons), the flap deflection is antisymmetric. The rotation angle is $+\delta$ on the right half and $-\delta$ on the left half.

When a symmetric surface has an antisymmetric control (`symmetric=False`) with non-zero deflection, Ventorum does not fold symmetry. The full aircraft lattice is solved.

## Vortex lattice: geometric deflection

The vortex lattice method uses the chordwise mode when `n_chord >= 2`.

The lattice puts a panel edge at the requested hinge, including at
zero deflection. The field `hinge_x_c_eff` equals `hinge_x_c`. The
[fixed chord stations](vortex_lattice.md#chordwise-panels) include
the stored hinge of a section made with `with_flap`. A control turns
the mean surface rigidly about its hinge. A section shape gives the
slope of a spline through the mean line of the outline. These two
slopes can differ near the hinge even on the same grid.

The hinge moment includes panels whose leading edge is at or aft of
`hinge_x_c_eff`. The motion of a point depends on its own chord
fraction. At a strip edge, the hinge point lies on the section mean
surface or on the chord line if the section has no mean line. The
bound endpoints and trailing edge aft of the hinge turn about the
local axis through this point. The central difference of neighbouring
hinge points gives the axis direction. A surface end uses a one-sided
difference. Both strips at a node use the same angle and axis, also at
the root of a wing with dihedral.

At the control point, interpolate the hinge point and axis between the
edges. Use the [strip mean angle](vortex_lattice.md#lattice). Turn the
point and its boundary-condition normal together if the point is aft
of its hinge. Points at or ahead of the hinge stay fixed. This is a
camber-surface vortex lattice (Katz and Plotkin 2001).

The chordwise legs of a panel ahead of the hinge run from its bound point to the hinge point of its strip edge, then to the deflected trailing edge (one extra straight segment per leg, `VortexLattice.a_kink` and `b_kink`), so they follow the deflected mean surface. The leg forces act on both segments. The node is there on every strip of a chordwise control, also at zero deflection, where it lies on the straight leg: the loads and their derivatives are continuous in the deflection. An undeflected control keeps its fitted grid. On a flat strip with an aligned hinge, only the leg-force integration over the two segments can change the result at zero deflection. On a strip with geometric camber the legs run through the bound points of the panels aft of them (the leg chains of [Vortex kernels](vortex_kernels.md)), and the hinge point is the node between the two bound points on both sides of the hinge, in place of the mean-surface node there: one node mechanism gives both. The two strips at an edge must have the same nodes there, so that their legs coincide. Where a flap strip meets a strip with a different hinge, the hinge point is therefore not a node of either strip at that edge: the legs of both use the mean-surface node (the flap field entry `hinge_off`). This applies at the outer edge of a join (the other strip has no hinge), at the edge between two controls with different hinge fractions, and at the end of a surface joined to another surface whose end strip has no hinge or another hinge. On a cambered section the hinge point and the mean-surface node are not on one line, and two legs with different nodes on one edge are apart (a few percent of the chord on a cambered section). The velocity of one leg at the other leg then grows as the vortex core of narrower strips gets smaller, and so does the leg force: CL did not converge with the spanwise panels, also at zero deflection. At the outer edge of a join the deflection is zero, so the hinge point is not a kink of the surface there. At the other two edges the deflection is not zero in general; see the limits below.

Sealed side edges (joins). At a side edge of a control the deflection changes linearly over a join of spanwise length `CONTROL_JOIN` (0.2) times the local chord, centred on the edge (`ventorum.geometry.controls.ControlJoinField`). This is the transition of the 3D panel method (`CONTROL_TRANSITION`), with the same rules: the join is not longer than the control, does not reach past the root or the tip, and shares the room to the next control edge with the join of that edge. A join also lies between two controls with different deflections, and at the root of a symmetric surface under an antisymmetric control. The deflection of a node is a function of its span position only, so the join is the same geometry on every mesh. The strips in a join outside the control take its hinge fraction and its chordwise nodes. Without the join, the separated edge points of a deflected strip and its undeflected neighbour act as an open slit: the circulation next to the side edge falls as the strips become narrower, and a part-span flap does not converge with the spanwise mesh (`test_part_span_flap_spanwise_refinement`).

### Transition between two controls

When two controls share a strip edge, the join field uses the mean of
their effective hinge fractions $h_L$ and $h_R$:

$$h_e = \frac{h_L + h_R}{2}.$$

The hinge fractions are dimensionless. They do not depend on deflection.
The rule applies when either or both controls are at zero deflection.
The deflection, in rad, still
changes linearly across the join.
The join uses the existing control transition width. The two strips use the
same hinge point and axis at their shared node. The lattice records a
sealed-edge note without a trust penalty. A gap that collapses to one mesh
edge uses this seal and retains its collapsed-gap note. A single gap strip
between two controls uses the fixed hinge of the neighbour on each side
at that endpoint. The hinge position blends linearly across that strip.
The hinge axes come from the fixed neighbouring hinge points.
Its endpoint angles keep the existing side-join
coefficients, multiplied by the actual neighbour deflections. These
coefficients do not change when a deflection passes through zero. Full
neighbour angles must not replace them when both controls are deflected.
A gap with at least two strips between the control
limits keeps its previous treatment, with a separate join for each control.

The strip hinge selection uses position only. It does not switch to the
active control when its neighbour is neutral. Thus the hinge points,
rotation axes and angle coefficients stay fixed as a deflection passes
through zero. The connected strips use one chord grid when the count
permits it. This keeps the row lengths continuous across the seal.
The rotation always uses the local edge hinge, also when the two
control stations already align with the grid and the mean station
falls inside a panel.

This transition is a Ventorum modelling choice for a sealed control gap.
It is not a published method, and it does not model gap flow through a
physical slot. Katz and Plotkin (2001) describe the underlying vortex
lattice method, not this seal. The seal alone does not establish mesh
convergence. Check chordwise and spanwise refinement for each application.
The adjoint and the differentiable reference use the same fixed edge
and neighbouring hinge fractions. Only the rotation angles depend on
control deflection, so there is no hinge-weight derivative.
The node, control point and normal changes go to zero with the
deflection step, and the one-sided and central difference quotients
agree to within the round-off of the coefficients
(`tests/test_open_slit_edge_model.py`).

### A control that ends at a joint of two surfaces

The join continues across a joint of two surfaces, as at an edge inside one surface. Each surface has its half of the join. The two edges at the joint have one deflection, the mean of the deflections on the two sides. A surface without a control at the joint has the deflection zero there. The two edges turn about one hinge axis. The strips of the other surface in the join take the hinge fraction and the chordwise nodes of the control. Two controls with different hinge fractions use the mean fraction in the join, as described above. One clean strip between a control and the joint follows the rule for a single gap strip: each edge of the strip takes the hinge fraction of the control on its side. These rules of the joint turn the edge nodes only. Each surface keeps the chordwise rows of its own controls. A row at the mean fraction would go through the whole control and move its rows at the other end, where the control meets a strip with other rows. The legs of the two strips would then not coincide, and the near-field lift would be wrong.

So a wing in two parts has the deflected surface of the same wing as one surface. With the same strips and one hinge fraction, the two models give the same loads to round-off when each control ends at the joint or at least 0.1 chord from it (`tests/test_join_across_joint.py`). When a join ends exactly on a strip edge, for example with strips of 25 mm on a chord of 1 m, round-off decides whether the next strip is in the join, and $C_L$ can differ by up to 0.05 %. With two hinge fractions the chordwise rows of the two models can differ, and the loads then differ by the mesh error. The strips of the other surface have the hinge node also at zero deflection, so the loads are continuous there.

A gap between two controls at a joint needs a strip of its own. The lattice does not narrow a strip below a quarter of its width, so a smaller gap closes on the mesh: a control then takes the strip at the joint, and the lattice does not have the gap. With two hinge fractions the deflected surfaces also stay open there, as a slit at the joint, and the trust score rates it (see [Open slit at a joint](#open-slit-at-a-joint)). Strips narrower than four times the gap give the gap a strip of its own, and the slit goes away. Until then, narrower strips make the error larger.

With a cambered section on one side of the joint and a flat section on the other, every strip of the two surfaces takes the [leg chain](forces_and_moments.md#near-field-forces). The two sides of each edge then divide their common leg line in the same way, and the forces between them cancel. The same holds inside one surface whose section changes from cambered to flat.

The join has the same limits as inside one surface, also on the other surface: it is not longer than a control, and it shares the room to the next control edge. A control that goes on across the joint, with one name, one hinge fraction and one deflection, needs no join.

The join continues where the lattice joins the ends of exactly two surfaces (see the [join rule](vortex_kernels.md#cross-surface-core)), also at a fold. The lattice first puts the two edges [on one line](vortex_lattice.md#edges-of-a-joint-on-one-line), with their node displacements. Then the control turns its edge. At all other joints the control holds its edge.

### Held edge at an inner edge or at a joint of three surfaces

A joint can also be at an inner edge of a surface. An example is a T-tail: the tip of the fin is at the root edge of the tailplane, with strips of the tailplane on both sides. The top edge of a deflected rudder slides along the lower side of the tailplane. So the two surfaces still touch, along another line in the plane of the tailplane. The mesh of the tailplane does not follow this line. An elevator above a fin, an elevator between two fins, a flap that ends at a fin on the wing and a joint of three or more surfaces are the same case.

The control holds its edge there:

- **Nodes.** The edge nodes of the control go back to the undeflected edge. The angle falls linearly to zero over half of a join length, 0.1 chord, on the side of the control. So the surfaces stay closed, and the trailing vortex of the edge does not come near the control points of the other surface. A control can also end beside such an edge, at less than 0.1 chord. Its join is then shorter, and it ends at this edge.
- **Flow condition.** The normals of the strips keep the full angle up to the edge, and so does the velocity of a moving control. The real control has its full deflection there. If the flow condition used the angle of the nodes too, the control would lose about half of the 0.1 chord of its span, also at a small deflection.
- **Control point.** The control point stays in the middle of its strip: it turns by the area mean of the node angles.

This moves the vortices of the control by a small distance off its surface. It is the usual step of small-disturbance theory: the flow condition of a surface holds on a surface near it (Katz and Plotkin 2001, chapter 4). To first order in the deflection the loads are those of the full control. The rest goes with the square of the deflection. The other surface does not change, and an undeflected control keeps its lattice, except a flap that ends at a fin on a wing in one piece: there $C_L$ changes by up to 0.006 % also at rest. Two controls that meet at a held edge keep their own hinges, because the edge needs no mean hinge.

An independent vortex-ring lattice checks the rule on the same strips. Its mesh lines follow the deflected edges in the plane of the other surface, so it has the exact closed geometry. For unswept tails the lift, the side force and the induced drag agree to about 1 % up to 15 deg and to 2.5 % at 20 deg, for a rudder below the tailplane and on both sides of it, for an elevator in sideslip, for both controls and for a tailplane with two fins (`tests/test_control_at_inner_joint.py`). With a swept fin and tail the error at 20 deg is 5.4 to 5.9 %, and the trust score rates it LOW.

The table shows a T-tail with a fin span of 1.5 m, a tail span of 3 m and a chord of 1 m. The rudder has a chord of 0.3 m, and the coefficients use an area of 3 m$^2$. The columns "open" show the loads without the held edge.

:::{include} ../_measured.inc
:start-after: <!-- held-edges:start -->
:end-before: <!-- held-edges:end -->
:::

### Open slit at a joint

The lattice closes the edge of a control at each joint that it finds. A slit stays only at a joint of two surfaces with two hinge fractions, when the gap between the two controls is too narrow for a strip of its own. This section gives the error of an open edge, and the trust score has a penalty for it. An open end strip of a control has the full deflection at the joint, and the strip of the other surface has its own. So the trailing edges of the two strips do not meet.

The legs of the two strips at the joint have different nodes, and they move apart. The forces of these legs on each other are internal, so they do not change the loads (see [Legs at a joint of two surfaces](forces_and_moments.md#legs-at-a-joint-of-two-surfaces)).

The slit changes the circulation. The trailing vortices of the two strips have about the same circulation $\Gamma$ [m$^2$/s] and opposite signs. At a closed edge they cancel. With a gap $g$ [m] normal to the surface they are a pair. At the distance $d$ [m] along the span the normal velocity of this pair is

$$
w = \frac{\Gamma}{2\pi}\left(\frac{1}{d} - \frac{d}{d^2 + g^2}\right) = \frac{\Gamma}{2\pi d}\,\frac{g^2}{d^2 + g^2}.
$$

The nearest control points are about half of a strip width away. So the velocity grows with the square of the gap over the strip width. For a wide gap it is the velocity of one trailing vortex with the full circulation, and the circulation falls next to the slit as at a wing tip. More strips make this error larger.

The table compares a rectangular wing of aspect ratio 8 in parts with the same wing as one surface. The flap is on the inner half, and it ends at the joint. The columns "slit" show the loads without the join across the joint, and the last two columns the loads with it. The script `validation/document_numbers.py` writes this table and the table above.

:::{include} ../_measured.inc
:start-after: <!-- joint-slits:start -->
:end-before: <!-- joint-slits:end -->
:::

The trust score has the penalty `joint_slit` for this error (see [Trust score](trust_score.md)). The predicted error is

$$
k E = k\,\frac{A q^2}{1 + B q^2}, \qquad q = g / w_\text{min},
$$

with the smaller strip width $w_\text{min}$ [m] at the joint. The constants $A$, $B$ and $k$ are a fit to lattices with a joint against the same wing as one surface (`ventorum.core.trust._joint_slit_error`).

The deflected edge can also move along the span of another surface at the joint. An example is a flap that goes down next to a winglet that points down. The trailing vortex of the deflected edge then lies on this surface. It passes the control points of the first strip when the gap is about half of the strip width. The velocity there is almost singular, and the induced drag can even be negative. So the predicted error is at least $C q^4$ in this case, and the result is unreliable from a gap of about a quarter of the strip width.

In a time history with a moving control, the largest gap of the history counts.

At an inner edge of a surface the error is larger. The tip vortex of a fin with an open rudder lies on the strips of the tailplane. The vortex pair with the gap $g$ gives the velocity

$$
\frac{\Gamma}{2\pi}\left(\frac{1}{w/2 - g} - \frac{1}{w/2}\right) \approx \frac{2\,\Gamma g}{\pi w^2}
$$

at the control point in the middle of the next strip with the width $w$ [m]. The strip on the other side gets a velocity with the same sign. So the error does not cancel, and it goes with the first power of the gap. The tailplane has a false lift, and the induced drag can be negative. When the vortex passes a control point, the loads are almost singular.

The predicted error is the false force of this strip over the load of the lattice:

$$
k E = C\,\frac{g}{w}\,\frac{\Gamma c}{\sum_s |\Gamma_s|\, w_s},
$$

with the trailing circulation $\Gamma$ of the edge, the chord $c$ [m] and the sum over all strips $s$. The constant $C$ has one value for an edge that moves over the other surface and a smaller one for any other edge. Both are a fit to tails with a rudder or an elevator against an independent vortex-ring lattice (`ventorum.core.trust._joint_slit_error`).

The wake starts at the deflected trailing edge and follows the selected wake direction. The same geometric model applies in free air and in ground effect. The ground images, clearance check and Trefftz plane use the deflected points. The strip reference chord, area, normal and airfoil data keep their reference values. Hinge moments of cambered sections use the mean-line hinge even at zero deflection; these replace the former chord-line hinge moments. Rigid lattice transforms carry the hinge endpoints and the leg-force rules with the other geometry.

The leg-force rules of a lattice with a chordwise control come from the lattice before the flap turn, which has the same topology, and are kept for every deflection (see [Forces and moments](forces_and_moments.md)). The legs of two strips that turn about slightly different lines separate a little with the deflection; a rule from the deflected points would change when the gap passes the join tolerance, and the loads would jump (`test_leg_rules_from_undeflected_lattice`).

Chordwise panel count. The flap effectiveness of the lattice (the ratio of the flap lift slope to the angle-of-attack lift slope) converges at first order with `n_chord`: on a rectangular wing of aspect ratio 40 with a full-span flap (hinge at 0.75 c), it is about 40/`n_chord` % below Glauert's $\tau$. When `n_chord` is automatic (`SolverSettings.n_chord = None`) and a surface has a control, the automatic count is at least `CONTROL_MIN_AUTO_N_CHORD` = 16 (`ventorum.solvers.lattice_base`), for an error of about 2.5 %. This applies at every deflection, zero included: control derivatives are differences about zero deflection, so the base case, the attitude steps and the deflection steps use one mesh. The ground rule (a chordwise panel not longer than the gap) and the maximum automatic count (`MAX_AUTO_N_CHORD`) stay. Without a control the automatic count does not change. A count that the user sets is used as given: from 2 to 15 chordwise panels with a deflected control, the trust score gets the note "flap effectiveness about 40/n_chord % low (first-order chordwise convergence)" with the number filled in; the note does not change the score. With at least two panels a single hinge always gets an edge. A fitted panel shorter than 0.25 times its base length gives a mesh warning. `tests/test_vlm_auto_n_chord_controls.py` checks the automatic count, the effectiveness against $\tau$ and the note.

The adjoint control derivative includes the motion of these points, the hinge nodes, the wake origins and the hinge axes through the node chain; the coefficient of a node angle per unit deflection holds the join factor. The kernels of the gradients carry the extra leg segment. Mean-line camber offsets carry through the adjoint control derivatives. All controls with the same name move together. The width of a join comes from the defined geometry (section chords and reference line); the gradients keep it fixed.

## Lifting line: thin-airfoil flap theory

The lifting line solvers and the single-panel vortex lattice (`n_chord = 1`) use the section mode.

The strip airfoil is replaced by a deflected airfoil derived from the thin-airfoil theory of a hinged flap (Glauert 1926, chapter VII; Glauert 1927). With chord coordinate $x/c = (1 - \cos\theta) / 2$, the hinge at $x/c = E_h$ corresponds to angle:

$$\theta_h = \arccos(1 - 2 E_h)$$

Flap deflection $\delta$ produces changes in lift and pitching moment:

$$C_l = 2 \pi (\alpha + \tau \delta)$$

$$C_{m,c/4} = C_{m0} + \frac{dC_m}{d\delta} \delta$$

The theoretical flap effectiveness factor $\tau$ and moment derivative are:

$$\tau = 1 - \frac{\theta_h - \sin\theta_h}{\pi}$$

$$\frac{dC_m}{d\delta} = -\frac{1}{2} \sin\theta_h (1 - \cos\theta_h)$$

The functions `ventorum.geometry.controls.flap_effectiveness(hinge_x_c)` and `flap_moment_derivative(hinge_x_c)` give the two values. `test_flap_effectiveness_matches_thin_airfoil_table` checks them at five hinge positions.

The deflected airfoil applies the same rule to the section polar of the strip. The flap shifts the polar by $\tau \delta$ in angle of attack and adds $\frac{dC_m}{d\delta} \delta$ to the pitching moment:

$$C_{l,\text{new}}(\alpha) = C_l(\alpha + \tau \delta)$$

$$C_{d,\text{new}}(\alpha) = C_d(\alpha + \tau \delta)$$

$$C_{m,\text{new}}(\alpha) = C_m(\alpha + \tau \delta) + \frac{dC_m}{d\delta} \delta$$

For a `TabulatedAirfoil`, the new table has the angles $\alpha_{\text{new}} = \alpha - \tau \delta$, the same lift and drag rows, and the pitching-moment rows plus $\frac{dC_m}{d\delta} \delta$. Thus the pitching moment follows the shifted lift curve, also in stall: at an angle of the base table, the deflected section has the same lift coefficient, and its pitching moment changes by $\frac{dC_m}{d\delta} \delta$ only. The fitted lift slope stays equal to that of the base table, also when its data have no zero-lift crossing. The fitted zero-lift angle shifts with the curve. Circulation-lift rows, when present, are copied with the same angle shift. The angle range of the table also moves by $-\tau \delta$. A table without pitching-moment data gets $C_{m,\text{new}} = \frac{dC_m}{d\delta} \delta$ at all angles.

For a `LinearAirfoil`, the pitching moment and the profile drag do not change with the angle of attack. The same rule then gives:
- $\alpha_{L0,\text{new}} = \alpha_{L0} - \tau \delta$
- $C_{m0,\text{new}} = C_{m0} + \frac{dC_m}{d\delta} \delta$
- the lift slope $a_0$ and $C_{d0}$ do not change.

## Hinge moments

The hinge moment $H$ of a copy of a control is the aerodynamic moment about its hinge line. It is positive when it tends to increase the local deflection of the copy: a right-hand moment about the hinge axis of the strips (trailing edge down on a horizontal surface, on both halves). The coefficient is

$$C_h = \frac{H}{q\, S_f\, \bar c_f}, \qquad S_f = \sum_i c_{f,i}\, w_i, \qquad \bar c_f = \frac{\sum_i c_{f,i}^2\, w_i}{S_f}$$

Here $q = \tfrac12\rho V_\infty^2$ is the free-stream dynamic pressure in Pa.
Both modes use this pressure to normalize $H$ (N m), even with body wash
or rotation. The flap chord aft of the hinge is $c_{f,i} = (1 - E_h)c_i$
in m. The strip width $w_i$ is in m. When each strip has the free-stream
dynamic pressure, $C_h$ is the $c_f^2 w$-weighted mean of the strip
coefficients. A two-dimensional section then gives the section coefficient
($H$ per unit span divided by $q c_f^2$, as in Glauert 1927).
The reference area and chord follow Etkin and Reid (1996).
`ventorum.hinge_moments(result)` gives a separate result for each copy
of a control. The right and left halves of a symmetric surface are separate
copies.

Both modes use the [exposed-tail rule](bodies.md#body-wash-on-the-tail).
The transverse body wash $\delta\mathbf u_T$ (m/s) has only lateral and
vertical components. It is zero on the main wing, its joined surfaces
and any tail that crosses a body. The tail can still change the wing
circulation through the induced flow. The [body rates](rotation_rates.md)
give the velocity $\mathbf v_\Omega$ (m/s) about the moment reference point.
With a ground plane, both modes use the ground plane of the result for the
body wash. They bind the body model to that plane, so an exposed tail
receives the direct and reflected body fields. Surfaces that cross the body
receive no wash. The reflected body field uses the one-reflection model
described in [Slender bodies above a plane](bodies.md#slender-bodies-above-a-plane),
including its narrow-gap limits.

### Thin-airfoil section hinge moment

Thin-airfoil theory (Glauert 1926, chapter VII; for the flap, Glauert 1927) gives the load of a flat plate at the angle $\alpha$ with a flap deflected by $\delta$. With $x/c = (1 - \cos\theta)/2$, the Fourier coefficients of the load are

$$A_0 = \alpha + \delta\left(1 - \frac{\theta_h}{\pi}\right), \qquad A_n = \frac{2\,\delta\,\sin n\theta_h}{n\,\pi}$$

The section hinge moment is the integral of the load times its arm aft of the hinge, $C_h = -\frac{2}{E^2}\int_{x_h}^{1} \frac{\gamma}{V}\,(x - x_h)\,dx$ with $E = 1 - E_h$. The series of the flap terms sums to a logarithmic load at the hinge, $\frac{\delta}{\pi}\ln\left|\sin\frac{\theta + \theta_h}{2} \big/ \sin\frac{\theta - \theta_h}{2}\right|$. The integrals give $C_h = C_{h\alpha}\,\alpha + C_{h\delta}\,\delta$ with

$$C_{h\alpha} = -\frac{(\pi - \theta_h)\left(\cos\theta_h - \frac{1}{2}\right) + \sin\theta_h\left(1 - \frac{\cos\theta_h}{2}\right)}{E^2}$$

$$C_{h\delta} = \left(1 - \frac{\theta_h}{\pi}\right) C_{h\alpha} - \frac{\sin\theta_h\left[(\pi - \theta_h)\cos\theta_h + \sin\theta_h\right]}{2\pi E^2}$$

The second integral uses an integration by parts, with the derivative $-\sin\theta_h / (\cos\theta_h - \cos\theta)$ of the logarithm. At $E_h \to 0$ both derivatives go to $-\pi/2$ (the moment of a flat plate about its leading edge). At $E_h \to 1$, $C_{h\alpha} \to 0$ and $C_{h\delta} \to -8/(3\pi)$. The expression of $C_{h\alpha}$ is the coefficient $b_1$ of Glauert (1927, equation 14), converted from his coefficients (based on $\rho V^2$) to coefficients based on $q = \tfrac12\rho V^2$. The function `hinge_moment_derivatives(hinge_x_c)` gives the two values. `test_thin_airfoil_hinge_derivatives_equal_quadrature` checks them against a quadrature of the load.

### Section mode

The lifting lines and the single-panel vortex lattice use the section hinge moment on each strip of the control. It is that of the section normal to the wing span, with the flap of the streamwise section:

$$C_{h,i} = \cos\Lambda_{h,i}\,C_{h\alpha}\,(\alpha_{fp,i} + \tau\,\delta_i) + \cos^2\Lambda_{h,i}\,(C_{h\delta} - \tau\,C_{h\alpha})\,\delta_i, \qquad \alpha_{fp,i} = \alpha_{\text{eff},i} - \alpha_{L0,i} - \tau\,\delta_i$$

Here $\Lambda_{h,i}$ is the sweep of the hinge line of the strip. The part that follows the lift has one cosine, as the lift of the section angle. The part of the flap at zero lift has two, as the couple of a camber line (see [Section couple of a strip](forces_and_moments.md#section-couple-of-a-strip)). Without sweep, the value is $C_{h\alpha}\,\alpha_{fp,i} + C_{h\delta}\,\delta_i$.

Here $\alpha_{L0,i}$ is the zero-lift angle of the deflected strip section
and $\delta_i$ is the local deflection. In the linear range,
$\alpha_{fp,i} = C_{l,i}/a_0 - \tau\,\delta_i$ is the flat-plate angle
that gives the strip lift together with the flap. $C_{l,i}$ of this relation is
on the onset speed in the section plane of the strip, on a lifting line and on
the one-panel lattice. The
dynamic pressure of the hinge moment is that of this onset, $q_{s,i} =
\tfrac12 \rho |\mathbf U_{s,i}|^2$: the flow along the span makes no pressure on
the flap. The camber of the base
section enters only through the strip lift, as the equivalent flat-plate
angle $-\alpha_{L0}$ of the base section. The model omits the hinge moment
of the camber line itself.

A section polar of a ground height holds the 2D ground effect in its slope, and a lifting line takes the image out of
it for the lift (see [Section polars of a ground height](numerical_lifting_line.md#section-polars-of-a-ground-height)).
Near the ground, the lift angle $\alpha_{fp} + \tau\delta$ of such a strip is then $C_{l,i}/a_0'$, with $a_0'$ the slope of
the polar without its image and $C_{l,i}$ the strip lift on the speed in the section plane. The table gives the change of
the hinge moment from free air to near the ground of a rectangular wing with a full-span flap (thin flat plate, 5 deg).

:::{include} ../_measured.inc
:start-after: <!-- section-ground-hinge:start -->
:end-before: <!-- section-ground-hinge:end -->
:::

The solved effective angle already includes the effect of body wash.
For the strip dynamic pressure, evaluate the onset at the quarter-chord
midpoint $P_i$ of each strip, even at zero body rates. In ground effect,
the body wash uses the result ground plane, as in the surface loads.

$$
\mathbf U_{\mathrm{qc},i} = \mathbf V_\infty + \mathbf v_\Omega(P_i)
                         + \delta\mathbf u_T(P_i), \qquad
q_{\mathrm{loc},i} = \tfrac12 \rho |\mathbf U_{\mathrm{qc},i}|^2 .
$$

In incompressible flow the strip contributes
$q_{s,i}\,c_{f,i}^2 w_i C_{h,i}$ to $H$, with $q_{s,i}$ the dynamic pressure of
the part of $\mathbf U_{\mathrm{qc},i}$ in the section plane.
The denominator of $C_h$ still uses $q$.

The script `validation/section_couple.py` compares the hinge moments of swept wings with those of the chordwise lattice (extrapolated in the chordwise panel count). The section mode reads a deflection as that of the streamwise section: its flap lift on a swept hinge is larger than that of the lattice, which turns the flap about the hinge line, by about one over the cosine of the hinge sweep. So the comparison gives the section mode the deflection times this cosine. The values are the median, the 90th percentile and the largest difference of the hinge moment of one flap.

:::{include} ../_measured.inc
:start-after: <!-- section-hinge:start -->
:end-before: <!-- section-hinge:end -->
:::

### Chordwise mode

The vortex lattice with `n_chord >= 2` uses the Kutta-Joukowski force
(Katz and Plotkin 2001) on the bound vortex of each flap panel.
The force point $P$ on the deflected bound vortex has the same span
fraction as the panel control point. The force in N is

$$
\mathbf F = \rho\,\Gamma\,\bigl(\mathbf V_\infty + \mathbf v_\Omega(P)
            + \delta\mathbf u_T(P) + \mathbf v(P)\bigr)\times\mathbf l .
$$

Here $\Gamma$ is the panel circulation in m$^2$/s and $\mathbf l$ is the
deflected bound segment vector in m. The induced velocity $\mathbf v(P)$
in m/s includes all horseshoes, the ground images and the wake of the case.
At Mach > 0 it uses the Goethert mapping, as in the near-field loads.
In ground effect the body wash $\delta\mathbf u_T(P)$ includes both the
direct and reflected body fields of the result ground plane. Surfaces that
cross the body receive no wash. The direct body field and its ground image
use the same one-reflection model as the surface loads.

Sum the moments of these forces about the hinge axis of each strip to
get $H$. The flap turns about this axis on the undeflected mean surface.
The lattice does not infer it from the deflected trailing edge.
The hinge calculation omits the forces on the chordwise legs.
This is an approximation. The two legs of a horseshoe carry opposite
vorticity, but the body wash and induced velocity can differ between
the legs. Their moments need not cancel.

When two touching controls share a boundary strip, the lattice keeps a node at each effective hinge. Each control integrates its own whole panels aft of its hinge about its own hinge line on the undeflected mean surface. The nodes and hinge moments do not depend on control list order. If two hinges are closest to the same row, the mesh assigns distinct rows. If the strip has too few interior edges, or two of its hinge rows are closer than 0.25 times the local base panel, the lattice raises `InputError`. The message gives the surface, the controls and the required count. The lattice keeps the requested panel count.

The thin-airfoil load is logarithmic at the hinge, so the lattice hinge moment converges slowly with the number of chordwise panels. On a rectangular wing of aspect ratio 40 (hinge 0.75, uniform chordwise panels, $\delta = 5$ deg, $\alpha = 3$ deg, 20 spanwise panels per half), the lattice value approaches the thin-airfoil value at the lift of each strip as the chordwise count increases. `test_vlm_hinge_moment_converges_to_thin_airfoil` in `tests/test_control_derivatives.py` computes this case and checks that the difference decreases.

## Control derivatives

`ventorum.control_derivatives(geometry, condition, settings)` gives, for each control name, the derivatives of $C_L$, $C_D$, $C_Y$, $C_l$, $C_m$ and $C_n$ per unit deflection [1/rad]. For each copy of each control, it gives the hinge moment with its derivatives $\partial C_h/\partial\delta$ (with respect to every differentiated control name; by default all names) and $\partial C_h/\partial\alpha$.

The derivatives are central finite differences of solves at $\delta \pm h$ (default $h = 1$ deg). All controls with one name move together, and the derivative is per unit change of the `deflection` field: the left half of an antisymmetric control moves by $-h$. When $|\delta| + h$ passes the 30 deg limit, the second-order one-sided difference $\left(3C(\delta) - 4C(\delta \mp h) + C(\delta \mp 2h)\right)/(\pm 2h)$ replaces the central difference. $\partial C_h/\partial\alpha$ uses $\alpha \pm 0.5$ deg; in ground effect the moment reference point stays at its height. The moment derivatives are in the body axes (default), or in the stability or wind axes of the base condition, held fixed. The solves with a changed deflection use the same mesh: the fitted chord grid and the control strips do not depend on the deflection.

The same differences give the derivatives of the far-field diagnostics `CY_farfield` (wind axes) and `Cn_trefftz` (stability axes of the base condition, for every choice of axes); see [Forces and moments](forces_and_moments.md). `to_dict` gives them as `CY_farfield_delta_per_rad` and `Cn_trefftz_delta_per_rad`. The near-field derivatives stay the reported values.

The solves run on the device and in the precision that `ventorum.gpu.set_device` and `ventorum.gpu.set_precision` select, and the result gives the device and the precision. With a 1 deg step, the relative round-off of the float32 GPU paths is about the float32 round-off of the coefficients divided by the step; no test checks this float32 error yet (`test_gpu_hinge_moments_equal_cpu` uses float64).

## Assumptions and limits

The control surface model uses these assumptions:
- Small deflection angles: the formulation assumes $|\delta| \le 30^\circ$.
- No gap between flap and main wing surface.
- No flap-edge vortex model other than the vortex lattice itself.
- No viscous separation effects: profile drag shifts with the effective angle of attack only.
- The ground clearance rule sets the count before the hinge fit. In ground effect the solver warns when the longest fitted panel exceeds 1.25 times the longest base panel.
- At the outer edge of a join, the adjacent strip can have different bound stations. A cambered strip needs the same leg path on both sides of that edge to obtain converged leg forces. The same requirement applies where two surfaces meet. The common path follows the union of the bound points on the mean surface. Each segment can take one intermediate node. It uses the other strip's bound point, the mean-surface node for a matching interval, or the segment end for a straight interval. If the interval needs more than one intermediate node, the lattice keeps the separate paths and gives a note, and the loads use the rule of the legs at a joint there (see [Legs at a joint of two surfaces](forces_and_moments.md#legs-at-a-joint-of-two-surfaces)). The adjoint reconstructs the common nodes from `geom_cache["leg_mid_frac"]`. See `tests/test_off_node_hinge.py`.
- Two controls with different hinge fractions use the fixed transition seal described above when they share a mesh edge or have one gap strip, also across a joint of two surfaces. This approximation does not represent slot flow. Controls that share a mesh strip keep their existing multiple-hinge treatment. The lattice still gives a trust note for an open slit outside the transition seal.
- A control at an inner edge of another surface or at a joint of three or more surfaces holds its edge (see [Held edge](#held-edge-at-an-inner-edge-or-at-a-joint-of-three-surfaces)). This keeps the loads to first order in the deflection. At 20 deg the error is up to 2.5 % for unswept tails, and 5.4 to 5.9 % with a swept fin and tail. The rule needs edges that the lattice joins: a strip edge of each surface at the joint. The same rule acts at a joint of [surfaces with different chords](vortex_lattice.md#joints-of-surfaces-with-different-chords), because the two hinge lines do not meet there.
- The join is a sealed transition: it models no side gap and no side-edge vortex of a real flap.
- The aileron side force follows the existing leg rules with the tangential velocity relative to the reference strip normal. This is not a resolved flap-edge flow model. On the rectangular flat-wing test at positive incidence, the near-field side force is positive for right flap down. It is finite and changes sign when the aileron deflection changes sign. The Trefftz plane uses the moved trailing edges. The join at the inboard end of the aileron makes the step of the trailing edge continuous, and the trace then gives a positive far-field side force too (`test_aileron_far_field_side_force_sign`, thin-wing theory). DATCOM (Finck 1978, section 6.2.3) neglects the plain-wing control side force.
- The classical Fourier solver does not support deflected control surfaces.
- The section hinge moment is the thin-airfoil value of a plain flap: no gap, no nose balance, no camber term, attached flow only. Past stall it has no physical meaning.
- The flap effectiveness converges at first order with the number of chordwise panels (see *Vortex lattice: geometric deflection*). The automatic count uses 16 or more chordwise panels when a surface has a control; a smaller count that the user sets with a deflected control gets a trust note.
- The chordwise hinge moment converges slowly with the number of chordwise panels (see *Chordwise mode* above). Use 16 or more chordwise panels for hinge moments.

## Verification

`tests/test_geometric_flap.py` checks the moved points and normals, the hinge nodes of the legs, the joins and the root join, wake origins, flap clearance, hinge axis, control gradients, the kernel parity with leg nodes of every backend (numpy reference, Numba, Cython, torch, GPU in float64 and float32), the small-deflection flap slope at incidence against the normal-turn model, the spanwise convergence of full-span and part-span flaps, the leg-force rules and the aileron side-force sign reversal. Its slow comparison with the thin-wing panel method keeps explicit lift and moment limits in free air and ground effect. The rigid full-chord rotation is checked at the geometry-operation level: the public control validator excludes a hinge at the leading edge, and the mesh assigns only interior edges to control hinges.

`tests/test_lattice_hinge_grid.py` compares the centred lift derivative
[1/rad] of a rectangular wing for a rigid control and a flapped
NACA 0012 section. It checks both chord spacings against a rigid
Richardson extrapolation and a fine shape grid. It also compares the
unsteady ring geometry with a fresh lattice and the adjoint derivatives
with finite differences.

The thin-wing panel comparison in ground effect still exceeds its lift bound.

`tests/test_hinge_zero_deflection.py` checks the continuity at zero deflection of a chordwise control: the lattice at zero deflection has the hinge nodes of the lattice at 1 deg; CL, Cm and the hinge moments at zero deflection are the mean of the values at +/-1e-6 deg (relative 1e-8, float64); and the finite-difference derivative of CL at zero agrees with the adjoint control derivative and with `control_derivatives`.

The implementation is verified in `tests/test_control_surfaces.py`:
- `test_flap_effectiveness_matches_thin_airfoil_table`
- `test_zero_deflection_full_span_gives_the_same_bits`
- `test_section_mode_equals_shifted_airfoil`
- `test_deflected_airfoil_follows_the_table_rule`
- `test_vlm_flap_ratio_approaches_tau`
- `test_flap_signs`
- `test_aileron_signs_and_no_symmetry_fold`
- `test_rudder_signs`
- `test_twin_rudders_with_mirror_copy`
- `test_symmetric_wing_equals_half_plus_mirror_copy`
- `test_span_limits_snap_to_strip_edges`
- `test_hinge_grid_on_control_strips_only`
- `test_cache_key_follows_every_control_field`
- `test_set_deflection_links_controls_by_name`
- `test_invalid_controls_are_refused`
- `test_fourier_refuses_deflection`
- `test_json_round_trip_keeps_controls`
- `test_control_in_ground_effect_runs`
- `test_gpu_control_surfaces_equal_cpu`

The hinge moments and the control derivatives are verified in `tests/test_control_derivatives.py`:
- `test_thin_airfoil_hinge_derivatives_equal_quadrature` (the closed forms against a quadrature of the load)
- `test_thin_airfoil_hinge_derivatives_limits`
- `test_vlm_hinge_moment_converges_to_thin_airfoil`
- `test_section_mode_hinge_moment_equals_thin_airfoil_formula`
- `test_hinge_moment_signs`
- `test_hinge_moments_symmetric_wing_equal_half_plus_mirror`
- `test_lifting_line_flap_derivative_is_tau_times_lift_slope`
- `test_vlm_full_span_flap_effectiveness_ratio`
- `test_aileron_derivatives`
- `test_one_sided_difference_near_the_limit`
- `test_moment_derivatives_in_stability_axes`
- `test_control_derivatives_in_ground_effect`
- `test_gpu_hinge_moments_equal_cpu`

## References

- H. Glauert, *The Elements of Aerofoil and Airscrew Theory*, Cambridge University Press, 1926. Chapter VII (thin aerofoil theory).
- H. Glauert, "Theoretical relationships for an aerofoil with hinged flap", Aeronautical Research Committee, R&M 1095, 1927.
- J. Katz and A. Plotkin, *Low-Speed Aerodynamics*, 2nd ed., Cambridge University Press, 2001.
- B. Etkin and L. D. Reid, *Dynamics of Flight: Stability and Control*, 3rd ed., Wiley, 1996.
- R. D. Finck, *USAF Stability and Control DATCOM*, McDonnell Douglas Corporation for the Air Force Flight Dynamics Laboratory, Wright-Patterson Air Force Base, revised 1978 (AFWAL-TR-83-3048), section 6.2.3.
