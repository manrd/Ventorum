# Reference case template

Copy this file to `<case-id>.md` and fill every field. The file holds free
Markdown text for people (this part), and exactly one fenced code block
with the info string `toml` (below). Only that block is read, with
`tomllib` (Python standard library). No new dependency.

Rules:

- `identity.id` must equal the file name without `.md`.
- `entry_version` is an integer. Raise it when you correct the entry.
- `source.type` is `experiment`, `cfd` or `theory`. `source.grade` is `A`,
  `B` or `C`: A is an experiment with stated uncertainty and documented
  corrections; B is an experiment without stated uncertainty, or high-order
  CFD with a grid study; C is digitised plots or one unchecked source.
  A result of another low-order tool is never a reference.
- A `theory` case has no `grade`: the parser refuses a grade on it, and the
  runner shows it in its own section and never counts it in the statistics.
- `geometry` is the aircraft, in the structure that
  `build_aircraft_from_spec` reads: one surface object (as below), or an
  object with `surfaces`. Lengths are in metres, angles in degrees. An
  object with `surfaces` can also hold slender bodies (`bodies`), and
  `bodies` can stand alone: see "Slender bodies" below.
- A surface, or each entry of its `sections`, can have `shape` and `airfoil`.
  `shape` is the section geometry: a NACA designation (`"2412"`), the path of
  a coordinate file or the coordinates as text. `airfoil` is a table with the
  section data, for example `alpha_L0_deg` and `cd0`. The solver `panel3d`
  reads only `shape`. Without it, this solver uses NACA 0012, and the report
  names the surface. Give `shape` for each cambered surface.
- `conditions`: `mach`, `reynolds`, `beta_deg` (degrees), `h_m` (optional
  height in metres), `corrections` (write `none stated` when the source
  states none).
- `[[results]]`: `quantity` is `CL`, `CD`, `CDi`, `Cm`, `CY`, `Cl` or `Cn`.
  `alpha_deg` and `values` are lists of the same length. `uncertainty` is a
  number or a list; `uncertainty_kind` is `absolute` or `relative` and is
  required with `uncertainty`. `moment_point` (3 values in metres) is
  required for moments (`Cm`, `Cl`, `Cn`). `h_m` is an optional list of
  heights in metres, one for each point (each value must be above 0); a
  result with this list solves each point at its own height, and the report
  shows a `h [m]` column. Without the list every point uses the case height
  `[conditions] h_m`. `height_point` (3 values in metres) names the point of
  the model whose height `h_m` gives; without it the height is the height of
  the moment reference point of the solve. A `height_point` without a `h_m`
  list is refused. `extraction` is `table` or `digitised`;
  `digitising_error` is required when digitised.
- Derivative quantities: `quantity` can also be `<C>_<v>`, with `<C>` one
  of `CL`, `CD`, `CY`, `Cl`, `Cm`, `Cn` and `<v>` one of `alpha`, `beta`
  (for example `Cl_beta`). A derivative quantity needs `derivative_unit`:
  `1/deg` or `1/rad`, the unit of the stored values. A moment derivative
  (`Cl_*`, `Cm_*`, `Cn_*`) needs `moment_point`, and takes `axes`: `body`,
  `stability` or `wind` (default `stability`, as NACA stability-tunnel
  data). `derivative_unit` and `axes` are refused on other quantities.
  Rate and control derivatives are not in the format.
- Abscissa: a result has either `alpha_deg` (list of angles in degrees) or
  `CL` (list of lift coefficients), never both. With `CL`, the runner finds
  the angle of attack where Ventorum gives that lift coefficient (alpha
  sweep and linear interpolation, one mesh) and evaluates the quantity
  there. A lift coefficient beyond the Ventorum range of the sweep is
  reported as "not reached"; it is never extrapolated.
- Slope entries: `slope_of = "CL"` and `CL_range = [lo, hi]` (lo < hi) give
  exactly one value: the slope d(quantity)/dCL over that lift range. A slope
  entry has no `alpha_deg` or `CL` list. The runner evaluates the quantity
  at 5 equally spaced lift coefficients of the range, fits a straight line
  (least squares), and reports the fitted slope and the largest residual.
  For a derivative quantity, `derivative_unit` is the unit of the quantity:
  for example a slope in 1/deg means d(Cl_beta [1/deg])/dCL.
- `component` (optional) is `total` (default), `surfaces` or `bodies`: the
  values are the loads of the complete configuration, of all lifting
  surfaces or of all slender bodies, in the presence of the other parts. The
  coefficients use the reference values of the complete configuration. The
  abscissa `CL` is always the total lift coefficient. See "Loads of a
  component" below for what each solver gives.
- Signs follow Ventorum: Cl > 0 right wing down, beta > 0 for the wind from
  the right. For a source in yaw angle psi = -beta, store the converted
  value (for example Cl_beta = -Cl_psi) and say so in the case text and in
  `[quality] notes`.
- The parser refuses a file with a missing required field, a value that
  starts with `TODO`, lists of different lengths, an unknown quantity, a
  `h_m` list with a length different from `alpha_deg` or a value that is
  not above 0, a `height_point` without 3 values, or a `height_point`
  without a `h_m` list. It also refuses a derivative quantity without
  `derivative_unit`, an unknown derivative variable, both `alpha_deg` and
  `CL` in one result, a slope entry with more than one value or without
  `CL_range`, a `CL_range` with lo >= hi, and an unknown `component`.
- Take the values from a table when one exists. For a figure, record the
  digitizing tool and the estimated reading error.
- The example values below are illustrative only (`synthetic = true`).

## Slender bodies

A geometry can have slender bodies: a fuselage, a nacelle or a float. They
stand beside `[[geometry.surfaces]]`, or alone. Write one
`[[geometry.bodies]]` table for each body (at most 20). The body has elliptic
sections. The local x axis runs from the nose to the tail, y points right and
z points up.

| Field | Unit | Meaning | Default |
| --- | --- | --- | --- |
| `name` | - | Name of the body. | `Body` |
| `x_m` | m | Local stations from the nose to the tail, strictly increasing. | required |
| `width_m` | m | Full width at each station. | required |
| `height_m` | m | Full height at each station. | required |
| `z_center_m` | m | Vertical offset of the section centre at each station. | 0 |
| `position_m` | m | Origin of the local axes [x, y, z] in the geometry axes. | [0, 0, 0] |
| `roll_deg` | deg | Roll, positive right side down. | 0 |
| `pitch_deg` | deg | Pitch, positive nose up. | 0 |
| `yaw_deg` | deg | Yaw, positive nose right. | 0 |
| `mirror_y` | - | `true` reflects the body across the plane y = 0. | `false` |
| `separation_x_m` | m | Last local station of the load integral. | tail |
| `profile` | - | `linear` (the dimensions change linearly between the stations) or `spheroid`. | `linear` |

`x_m`, `width_m`, `height_m` and `z_center_m` have the same number of
values. A width and a height of 0 at the first and the last station close
the body. A `spheroid` has three stations: a tip, the circular section at
half the length, and a tip. The body turns about the origin of its local
axes: first yaw, then pitch, then roll, each about the direction of a
geometry axis.

The reference values of the coefficients are `S_ref_m2` [m^2], `b_ref_m` [m]
and `c_ref_m` [m] in `[geometry]`. Without them they come from the main
wing. For bodies without a surface they come from the body with the largest
volume: its largest section area (pi / 4 times the largest width times the
largest height), its largest width and its length. Give the values of the
source. `ref_point_m` [m] is the moment reference point of the results
without a `moment_point`.

Example of a wing with a fuselage (illustrative values, not real data). It
replaces the `[geometry]` table of the block below. This part has no `toml`
info string, because a case file holds exactly one such block.

```text
[geometry]
ref_point_m = [0.25, 0.0, 0.0]

[[geometry.surfaces]]
name = "wing"
span_m = 6.0
chord_m = 1.0

[[geometry.bodies]]
name = "fuselage"
x_m = [0.0, 1.0, 3.0, 4.5]
width_m = [0.0, 0.6, 0.6, 0.0]
height_m = [0.0, 0.7, 0.7, 0.0]
position_m = [-1.5, 0.0, 0.0]
pitch_deg = 1.0
```

## Loads of a component

| Solver | `surfaces` | `bodies` |
| --- | --- | --- |
| `vlm`, `linear`, `nonlinear` | The total loads without the loads of the bodies. They include the lift that the wing carries over a body, and the wash of the bodies on an exposed tail. `CD` and `CDi` are the drag of the result, because a body adds no drag. | The slender-body loads of all bodies in the free stream (Munk moment with Multhopp's section weighting), without the upwash of the wing. In ground effect they include the first image. They have no `CD` and no `CDi`. |
| `panel3d` | The surface pressure loads of all lifting surfaces in the presence of the bodies. No `CD` and no `CDi`: the near-field pressure drag of a part does not compare with the drag of the result. | The surface pressure loads of all bodies in the presence of the other parts. No `CD` and no `CDi`. A surface that touches a body is not supported. |
| `fourier` | Not with bodies. | Not with bodies. |

The drag of `panel3d` has no profile drag here, also when the case gives `cd0`:
`CD` is `CDi`, and the report marks the value.

Without bodies, `surfaces` is the total. The report shows a component that the
solver does not give as "refused", with the reason. The 3D panel solver has
limits for the gap between a surface and a body, for blunt ends and for the
number of panels (see `docs/user/how_to_panel3d.md`). The report shows the
error of the solver for a point outside these limits.

The measured load of a fuselage includes the lift that the wing induces on
it. The lattice solvers count this lift in `surfaces`, because their wing is
continuous through the body. Keep this in mind when you compare `bodies`
with such a measurement.

## Bodies without a surface

With `panel3d` the runner solves the surface pressure of the bodies, in free
air or above the ground. A body has no wake, and this solve has no profile
drag, so a result with `CD` or `CDi` is refused. The lattice solvers need a
surface. With them the runner uses the sum of the isolated slender-body loads
of the bodies (`ventorum.bodies.isolated_loads`). These loads are for free air
and have no drag, so a result with a height, `CD` or `CDi` is refused. The
`fourier` solver does not support bodies. The report names the method.

A closed body alone has no lift in free air. Then a lift coefficient gives no
angle of attack: use `alpha_deg` and not `CL`.

## The case

```toml
[identity]
id = "template_example"
title = "Example case (illustrative values, not real data)"
entry_version = 1

[source]
citation = "A. Author and B. Author, Title of the report, Report Series 1234, 1961"
doi_or_url = "https://example.org/report-1234"
location = "Table II, page 12"
type = "experiment"
grade = "A"
synthetic = true

[geometry]
span_m = 6.0
root_chord_m = 1.2
tip_chord_m = 1.2

[conditions]
mach = 0.1
reynolds = 1000000.0
beta_deg = 0.0
corrections = "none stated"

[[results]]
quantity = "CL"
alpha_deg = [0.0, 2.0, 4.0]
values = [0.0, 0.25, 0.5]
uncertainty = 0.01
uncertainty_kind = "absolute"
extraction = "table"

[[results]]
quantity = "Cm"
alpha_deg = [0.0, 4.0]
values = [0.0, 0.02]
uncertainty = 0.05
uncertainty_kind = "relative"
moment_point = [0.3, 0.0, 0.0]
extraction = "digitised"
digitising_error = 0.005

[[results]]
quantity = "Cl_beta"
CL = [0.2, 0.4]
values = [-0.0005, -0.001]
derivative_unit = "1/deg"
axes = "stability"
moment_point = [0.3, 0.0, 0.0]
extraction = "digitised"
digitising_error = 0.0002

[[results]]
quantity = "Cl_beta"
slope_of = "CL"
CL_range = [0.0, 0.4]
values = [-0.0025]
derivative_unit = "1/deg"
moment_point = [0.3, 0.0, 0.0]
extraction = "digitised"
digitising_error = 0.0003

[quality]
notes = "Example notes: tunnel, mounting, transition."
```
