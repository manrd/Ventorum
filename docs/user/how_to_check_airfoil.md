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

## Sources

- R. L. Campbell, [An Approach to Constrained Aerodynamic Design with
  Application to Airfoils](https://ntrs.nasa.gov/citations/19930003133),
  NASA TP-3260, 1992. The method modifies surface curvature and
  smooths the surface and the nose camber line.
- W. Li and S. Krist, [Spline-Based Smoothing of Airfoil Curvatures](https://ntrs.nasa.gov/citations/20080048204),
  NASA Tech Briefs, September 2008. The authors discuss curvature
  oscillations near the ends of a section.
