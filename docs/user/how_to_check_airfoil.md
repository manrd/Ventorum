# Check an airfoil before a polar sweep

Call `problems()` on the original points. Check each message before you
repanel the section. The following example moves two points on a NACA 0009.
It changes the mean line and keeps the thickness at every station.

```python
from ventorum.airfoil import AirfoilShape

section = AirfoilShape.naca("0009", n_points=161)
k = section.leading_edge_index
section.coords[[k - 2, k + 2], 1] += 0.0013  # chord units
for message in section.problems():
    print(message)
section.validate()
```

Messages that start with `note:` are warnings. The checks do not change
the points. `validate()` raises `AirfoilGeometryError` for too few points,
repeated consecutive points, clockwise order or self-intersection.
The agent tool `ventorum_airfoil_geometry` returns the messages in
`problems` for its output section. It normalizes the input first.
Check the original file separately if its orientation matters.

## Interpret the warnings

The following limits are Ventorum screening criteria. They are independent
of the unit of length. Point and panel indices start at zero. Panel `i`
joins points `i` and `i + 1`.

- **Point order.** The leading edge is the point farthest from the
  trailing-edge midpoint. It has minimum x in chord axes. Rotation
  can move the minimum x in the input file. A decrease of more than
  1e-12 chord units in input x from nose to tail gives one note per
  surface. If x also reverses near the nose in chord axes, the note
  identifies the panel. Check its neighbours for a point out of order.
- **Spacing.** Check for a missing or misplaced point if one panel is
  more than four times as long as its neighbour.
- **Curvature.** The signed angle between consecutive panels gives the
  turn even at a vertical tangent. A turn above 2 deg and another below
  -2 deg indicate a change in the sign of curvature.
- **Slope.** A coarse mesh can give a large turn on a smooth nose.
  Check for a kink if the turn exceeds 25 deg, the local curvature
  exceeds twice the magnitude on each side and the curvature dips
  next to the peak. The check uses the circle through each group of
  three successive points.

The spacing, reversal and turn checks use the first 5 percent of the
normalized chord. A nose reversal requires both ends of the panel in
this region. Rotation can also hide a reversal in the original file.

## Check the mean line

Check the original section before you call `with_flap()`. The mean-line
check skips a deflected flap with a stored reference trailing edge.
The slope change at the hinge is intentional. A coordinate file loses
the reference. The nose checks still apply.

Both surfaces must increase strictly in normalized x. The check uses
each surface grid in turn. It interpolates the opposite surface and
averages the two ordinates. It excludes the nose and the first station
from the search for a peak. At each interior station it compares the
camber with a straight line through its two neighbours.

An oscillation changes the sign of this difference at the adjacent
stations. The difference must exceed both 0.5 percent of the maximum
thickness and 0.75 percent of the local thickness. The check reports
the station with the largest relative excess. See
{doc}`/theory/airfoil_geometry` for the basis of the limits.

Inspect the original points near the reported station. Compare them with
the section definition. `repanel()` redistributes points on a spline.
It can retain a kink or change the peak. Check the new points and the
convergence of each angle before you use the polar. An empty list of
warnings does not guarantee convergence.

## Check the section used for a viscous solve

`solve_viscous` and `solve_viscous_batch` can smooth a local curvature
error before the first boundary-layer march. They leave the input
array intact. A warning gives the point indices and the largest shift
in chord units. Each affected result also gives the warning in
`reason`. The correction applies to the entire solution, including the
loads. The original section still sets the reference chord and the
moment and transition references.

Use the section from the example above. In free air, compare the
returned coordinates directly with the input.

```python
import numpy as np
from ventorum.panel2d.viscous import solve_viscous

result = solve_viscous(section, 0.0, 7.6e6)
print(result.converged, result.reason)
shift = np.linalg.norm(result.coordinates - section.coords, axis=1)
print(np.flatnonzero(shift), shift.max() / section.chord)
```

In ground effect, the returned coordinates also include rotation and
translation. Use the warning to check the change in shape. Check the
original file if a moved point defines a real corner or local camber.
A converged result describes the smoothed section. It cannot establish
whether the original point was an error.

The local check skips sections with a stored reference, including deflected
flaps. It also skips a contour with more than two candidate peaks on
one surface, because the error is then not isolated. A coarse mesh can
also escape the check. The check corrects only a narrow class of
errors near the nose; a clean result of the check does not prove that
the file is correct. To solve the section exactly as given, use
`solve_viscous(section, alpha, Re, check_input=False)` or
`ViscousCase(..., check_input=False)`. The separate inviscid solver
and `repanel()` keep their original input rules. See
{doc}`/theory/panel2d_viscous` for the fit and its limits.

## Check the panel spacing at transition

A converged viscous solve can still have too few stations near
transition. The viscous solvers then give one
`TransitionResolutionWarning` per call. For `solve_viscous_batch`, they
give one per sequence of angles. The warning lists the affected angles,
and the largest change on each side with its angle and $x/c$ interval.
The limits are the panel density guidance of the XFOIL user primer. The
fields `transition_H_drop` and `transition_ue_change` of each result give
the values of each angle on the upper and lower side (NaN for a side
that stays laminar or an angle that did not converge).

On the default mesh, many angles of a typical polar exceed this
guidance. The warning is a request to check Cd on a finer mesh. It is
not an error, and the solver does not change the result. Import the
category from the package to filter or collect it:

```python
import warnings
from ventorum.panel2d import TransitionResolutionWarning

with warnings.catch_warnings():
    warnings.simplefilter("ignore", TransitionResolutionWarning)
    result = solve_viscous(section, [0.0, 4.0], 1e6)
print(result.transition_H_drop, result.transition_ue_change)
```

To check the drag, increase the panel count, for example with
`section.repanel(n_panels=...)`, and compare Cd, Cl and both transition
positions on successive meshes. See {doc}`/theory/panel2d_viscous` for
the checks and their source.

## Two solutions at a closed sharp trailing edge

The coupled viscous solve can converge to two different solutions on the
same mesh at a closed sharp trailing edge. The start route decides which
one Newton finds: a cold start (from the initial marches at the angle) and
a warm start (from a converged neighbouring angle) can give different lift,
drag and moment. Both solutions pass the wake checks, so the checks do not
select one.

When a solve at a closed sharp edge converges, the solver also solves the
same case from the other start route that it has: a cold start after a
warm start, and for both entries warm seeds 1 to 4 deg below the angle
(with the 0 deg seed for small angles, and the previous converged angle
of a sweep). Both routes solve the same mesh; a sharp-edge bisection of
the other route is not a second solution. If both converge and Cl, Cd or
Cm differ by more than `TWO_SOLUTION_TOL` (1e-4; 2e-4 for a batch solve
with `dtype="float32"`, which is less accurate), the result is flagged:

- the reason of the angle holds a note that starts with
  `two converged solutions` and names both solutions (Cl, Cd and Cm of
  each) and their start routes;
- `details["two_solutions"]` holds both full results
  (`primary` and `other`), the selected route, the tolerance, the graded
  `limits` and `spread` of Cl, Cd and Cm, and the trust rating;
- the loads of the row stay those of the start route that the solver used,
  so a case with one solution does not change.

The check runs only when the Newton tolerance `tol` is well below this
limit (`100 * tol <= TWO_SOLUTION_TOL`, for example `tol <= 1e-6`). With
a larger tolerance the solver refuses the check, and the reason of each
converged angle of a closed sharp edge gets the note "not checked for a
second converged solution: the Newton tolerance is too large for the
comparison limit". The agent airfoil tool solves a closed sharp edge at
`tol = 1e-6` while its check is on, so the check runs there too. Its other
solves keep `tol = 1e-4`. When the check finds two solutions, the agent tool
gives the values of the solution with the higher lift and names both in its
warnings. `solve_viscous` keeps the solution of its start route. Neither
choice is a proof: the check cannot say which solution is right. Compare such
an angle with a second method.

The trust rating is graded. It is `UNRELIABLE` when Cl, Cd or Cm differs
by more than `max(1 % of |value|, absolute limit)`, with the absolute
limits 0.01 (Cl), 1e-4 (Cd) and 2e-3 (Cm). Below the limits the rating is
`MODERATE`, and the differences are an `uncertainty` of the loads. See
{doc}`/theory/panel2d_viscous` for the limits and their evidence.

The other start's solution counts only if the solver would accept it: no
near-wake sawtooth (of the wake momentum thickness or mass defect) and no
transition-rule note. Otherwise it is not a second solution: the angle is
not flagged, and `details["rejected_other"]` records its route, reason and
loads.

After a flag, the solver also solves the same section with a minimal
trailing-edge opening (one node moved, gap 1.01e-4 chord).
`details["two_solutions"]["opened_edge"]` gives that solution, its start
route, whether it converged, which closed-edge solution it is nearer and
the distance to each. It is information only: the loads, the trust rating,
the spread of the row and the V1 trust do not change. A study of the
opening found that a small gap gives one solution, but it is not a
reliable arbiter of which closed-edge solution is correct.

The check costs work. Set `check_two_solutions=False` (on `solve_viscous`,
on a `ViscousCase` of the batch, on `solve_viscous_flapped`, on
`Ventorum2DPolarSource.polar` or on the agent airfoil tool) to skip it.
The reason of each converged angle of a closed sharp edge then ends with
"not checked for a second converged solution". A Newton tolerance above
`TWO_SOLUTION_TOL / 100` gives the same note with the reason that the
tolerance is too large. An open or blunt edge is never checked and gets
no note. With `hysteresis=True` the descending pass still runs. An angle
where it finds a second solution keeps that record, and it gets no such
note. The option does not change the loads of `solve_viscous`. Only in the
agent airfoil tool it also sets the Newton tolerance (1e-6 with the check,
1e-4 without) and selects the solution with the higher lift of a flagged
pair. The loads of the two settings can thus differ.

A polar sweep keeps the solution of the continuation from the neighbouring
converged angle. The live 2D polar source keeps a flagged angle with that
solution and carries its rating in `two_solution_rating`. The V1 coupling
adds a trust note that names the surface, the section polar and the
flagged angles, and it lowers the trust of the strips that read an
interval whose PCHIP interpolation uses a flagged angle. The note lists
the flagged angles of every
section polar of the strips of a multi-section wing, also of a polar
that no flagged strip reads; the strip count, the UNRELIABLE level and
the trust penalty come from the flagged strips only. The moment-only 3D
panel coupling records no two-solution strips, note or trust factor.
`build_polar_table` stores the rating per (Re, flap, height, alpha) knot;
`at` gives the worst rating of the bracketing knots that the interpolation
reads, and `to_npz`/`from_npz` keep it (an older file reads None).

In float32 (`solve_viscous_batch(..., dtype="float32")`), a sweep at a
closed sharp trailing edge can follow the other branch of the two
solutions. The float32 row can then have no two-solution flag, while the
float64 row has one. Use float64 (the default; the live 2D polar source
and the V1 coupling use float64) for polars at closed sharp trailing
edges.

The check finds a second solution only when the tried route reaches it. It
cannot prove that a solution is unique. The branch that a solve takes near
a fold can also depend on the platform (the CPU and the math libraries),
and the flag with it. On closed NACA 2412 (160 panels, Re 1e6, 12 deg, one
angle) one platform gives Cl = 1.3557 with an `UNRELIABLE` flag against
1.2491, and another platform gives Cl = 1.2491 without a flag
(measured on 2026-12-22).

The work of the check is in `details["two_solutions"]["check_work"]`, not
in the public work counters, and it can be a large part of the cost of a
closed sharp-edge solve. The check and the opened-edge solve together have
one work limit per angle.
The work estimate of the agent airfoil tool reserves two such limits for
each angle that it checks: one for the first check and one for the
re-check of a restarted row. It reserves nothing where no check runs (an
open or blunt edge, or the option off). When the limit or a singular
linear system stops the check before its last route, the reason of the
angle gets the note "not fully checked for a second converged solution"
with the cause, and `details["two_solution_check"]` records the route. The
final row of `solve_viscous_flapped` from
the deflection continuation is checked too. See
{doc}`/theory/panel2d_viscous` for the tolerance and the evidence.

## Inspect a sparse section

With the default input check, `solve_viscous` also looks for uneven
spacing across the nose of a sparse section. If it redistributes the
panels, a warning and each `reason` give both node counts. The default
result still has one entry per input point in `coordinates`, `Cp`, `ue`,
`theta`, `delta_star`, `H` and `Cf`. These samples can miss a pressure
peak or a short region of negative skin friction.

Use the solve mesh to inspect the stations that gave the loads.

```python
fine = solve_viscous(section, 0.0, 7.6e6, return_solve_mesh=True)
print(fine.converged, fine.reason)
if fine.converged:
    print(len(fine.coordinates), fine.Cp.min())
```

The option changes only the returned surface arrays. Both views give
the same integrated loads, transition positions, separation flags and
wake. Use the reported loads directly. Integration of the sparse samples
can give a different value.

The internal mesh has a fixed resolution, and it is not mesh-converged
for every section. In a review study on a section with a cusped
trailing edge and high aft camber, lift and pitching moment changed
noticeably as the internal mesh became finer. Convergence of an angle
also changed with the panel count. The solver therefore solves a
second internal mesh with 1.6 times the panel count. The reason of
each converged angle and `details["internal_mesh"]` give the
differences of Cl, Cd and Cm between the two meshes, or state that the
second mesh did not converge.

```python
row = solve_viscous(section, 4.0, 2e6)
print(row.details["internal_mesh"])
```

Treat these differences as an estimate of the discretization error,
not a bound. To check sensitivity to the mesh, compare with an explicit
`section.repanel()` at several panel counts and check convergence at
each angle. Extra nodes cannot recover shape details absent from the
file.

The automatic redistribution and `return_solve_mesh` apply to
`solve_viscous`. The batch solver retains its local correction and
uses the supplied station count. Sections with a stored reference,
including deflected flaps, keep their mesh.

## Sources

- R. L. Campbell, [An Approach to Constrained Aerodynamic Design with
  Application to Airfoils](https://ntrs.nasa.gov/citations/19930003133),
  NASA TP-3260, 1992. The method modifies surface curvature and
  smooths the surface and the nose camber line.
- W. Li and S. Krist, [Spline-Based Smoothing of Airfoil Curvatures](https://ntrs.nasa.gov/citations/20080048204),
  NASA Tech Briefs, September 2008. The authors discuss curvature
  oscillations near the ends of a section.
