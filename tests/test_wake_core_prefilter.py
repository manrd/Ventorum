"""Check the prefilter of the VLM wake-core trust note against the full scan.

The prefilter may only skip the full scan when no control point can lie
inside a wake core. The reference below is a copy of the full scan before
the prefilter, so every note must be the same string, or None in both.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.system import freestream_direction
from ventorum.core import trust
from ventorum.solvers import lattice_base
from ventorum.solvers.factory import make_solver

#: Size [pairs] below which the check uses the full scan (the value of the module).
DEFAULT_MIN_PAIRS = trust._WAKE_CORE_MIN_PAIRS


@pytest.fixture(autouse=True)
def _prefilter_on_small_lattices(monkeypatch):
    """Run the prefilter on every lattice of this file, however small."""
    monkeypatch.setattr(trust, "_WAKE_CORE_MIN_PAIRS", 0)


def _reference_rows(lattice, forward, groups):
    """Return the row selection of the full scan (copy of the code before the prefilter)."""
    from ventorum.geometry.lattice import CROSS_SURFACE_CORE_FRACTION

    source2 = lattice.rc.reshape(-1, lattice.n_chord).max(axis=1)**2
    target2 = (CROSS_SURFACE_CORE_FRACTION * lattice.width)**2
    batches = []
    if forward:
        gap = min(lattice.wake_left[:, 0].min(), lattice.wake_right[:, 0].min()) - lattice.cp[:, 0].max()
        limit2 = source2.max()
        if (groups != groups[0]).any():
            limit2 += target2.max()
        if gap > 0.0 and gap * gap >= limit2:
            return source2, target2, batches
    block = max(1, 65536 // lattice.n_strips)
    for start in range(0, lattice.n_panels, block):
        rows = np.arange(start, min(start + block, lattice.n_panels))
        if forward:
            strips = lattice.panel_strip[rows]
            radius2 = source2 + (groups[strips, None] != groups) * target2[strips, None]
            points = lattice.cp[rows]
        for side, origins in enumerate((lattice.wake_left, lattice.wake_right)):
            if forward:
                dx = np.minimum(points[:, None, 0] - origins[:, 0], 0.0)
                dy = points[:, None, 1] - origins[:, 1]
                keep = ((dx * dx < radius2) & (dy * dy < radius2)).any(axis=1)
                if keep.any():
                    batches.append((rows[keep], side))
            else:
                batches.append((rows, side))
    return source2, target2, batches


def _reference_warning(lattice, direction):
    """Return the note of the full scan (copy of the code before the prefilter)."""
    forward = direction[0] >= 0.0 and direction[1] == 0.0
    groups = lattice.strip_core_group
    if groups is None:
        groups = lattice.strip_surface
    source2, target2, batches = _reference_rows(lattice, forward, groups)
    edges = (lattice.wake_left, lattice.wake_right)
    for rows, side in batches:
        strips = lattice.panel_strip[rows]
        rc2 = source2 + (groups[strips, None] != groups) * target2[strips, None]
        delta = lattice.cp[rows, None] - edges[side]
        delta -= np.maximum(delta @ direction, 0.0)[..., None] * direction
        distance2 = np.einsum("ijk,ijk->ij", delta, delta)
        hit = distance2 < rc2
        if hit.any():
            i, j = np.unravel_index(hit.argmax(), hit.shape)
            return (
                f"VLM wake ray from strip {j} passes within one core radius of control point "
                f"{rows[i]}. The gap is {math.sqrt(distance2[i, j]):.4g} m and the core "
                f"radius is {math.sqrt(rc2[i, j]):.4g} m. Check the loads on a second mesh."
            )
    return None


def _surface(name, span, chord, position=(0.0, 0.0, 0.0), taper=1.0, **kwargs):
    return vt.LiftingSurface(name=name, semi_span=span, position=np.array(position, dtype=float),
                             sections=[vt.WingSection(0.0, chord), vt.WingSection(1.0, chord * taper)],
                             **kwargs)


def _wing():
    return _surface("wing", 4.0, 1.0)


def _configuration(name):
    """Return a small aircraft: lengths in m, angles in rad."""
    if name == "wing":
        return vt.Aircraft(surfaces=[_wing()])
    if name == "wing_tail_low":
        # The tail is 5 mm above the wing plane: the wing rays hit its control points.
        return vt.Aircraft(surfaces=[_wing(), _surface("tail", 1.5, 0.6, (3.0, 0.0, 0.005))])
    if name == "wing_tail":
        return vt.Aircraft(surfaces=[_wing(), _surface("tail", 1.5, 0.6, (3.0, 0.0, 0.3))])
    if name == "t_tail":
        fin = _surface("fin", 0.8, 0.7, (3.0, 0.0, 0.0), taper=0.8, is_symmetric=False, dihedral=np.pi / 2.0)
        tail = _surface("tail", 1.4, 0.5, (3.25, 0.0, 0.8))
        return vt.Aircraft(surfaces=[_wing(), fin, tail])
    if name == "swept_dihedral":
        wing = _surface("wing", 4.0, 1.4, taper=0.5, sweep_le=np.radians(25.0), dihedral=np.radians(6.0))
        tail = _surface("tail", 1.5, 0.6, (3.6, 0.0, 0.25), sweep_le=np.radians(15.0), dihedral=np.radians(-4.0))
        return vt.Aircraft(surfaces=[wing, tail])
    if name == "bodies":
        from ventorum.bodies import SlenderBody

        body = SlenderBody(name="F", x=[-2.0, 0.0, 2.5, 4.5], width=[0.0, 0.6, 0.6, 0.0],
                           height=[0.0, 0.7, 0.7, 0.0])
        tail = _surface("tail", 1.5, 0.6, (3.2, 0.0, 0.6))
        return vt.Aircraft(surfaces=[_wing(), tail], ref_point=[0.3, 0.0, 0.0], bodies=[body])
    raise ValueError(name)


CONFIGURATIONS = ("wing", "wing_tail_low", "wing_tail", "t_tail", "swept_dihedral", "bodies")


def _recorded_cases(aircraft, conditions, settings):
    """Return the (lattice, wake direction) pairs that the solver checks."""
    seen = []
    original = lattice_base._wake_core_warning

    def record(lattice, direction):
        seen.append((lattice, np.array(direction, dtype=float)))
        return original(lattice, direction)

    lattice_base._wake_core_warning = record
    try:
        for condition in conditions:
            vt.analyze(aircraft, condition, settings)
    finally:
        lattice_base._wake_core_warning = original
    assert len(seen) == len(conditions)
    return seen


def _directions(seed):
    """Return free-stream rays on an alpha and beta grid [rad], the body axis and random rays."""
    out = [np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])]
    for alpha in np.radians([-8.0, -2.0, 0.0, 3.0, 9.0, 16.0]):
        for beta in np.radians([0.0, 2.0, -5.0, 12.0, -30.0, 50.0]):
            out.append(freestream_direction(alpha, beta))
    rng = np.random.default_rng(seed)
    for vector in rng.normal(size=(8, 3)):
        out.append(vector / np.linalg.norm(vector))
    return out


def _core_radius2(lattice, row, strip):
    """Return the squared core radius [m^2] of one control point and one strip ray."""
    from ventorum.geometry.lattice import CROSS_SURFACE_CORE_FRACTION

    groups = lattice.strip_surface if lattice.strip_core_group is None else lattice.strip_core_group
    source2 = lattice.rc.reshape(-1, lattice.n_chord).max(axis=1)**2
    own = lattice.panel_strip[row]
    other = groups[own] != groups[strip]
    return source2[strip] + other * (CROSS_SURFACE_CORE_FRACTION * lattice.width[own])**2


def _grazing_directions(lattice, seed, count=6):
    """Return rays from trailing-edge points that pass a control point at the core radius.

    Some rays pass through the point, the others at the core radius times
    a factor very near 1, so the strict test of the scan decides the note.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        row = int(rng.integers(lattice.n_panels))
        strip = int(rng.integers(lattice.n_strips))
        origin = (lattice.te_left, lattice.te_right)[int(rng.integers(2))][strip]
        delta = lattice.cp[row] - origin
        length = float(np.linalg.norm(delta))
        if length == 0.0:
            continue
        axis = delta / length
        out.append(axis)
        normal = np.cross(axis, rng.normal(size=3))
        normal /= np.linalg.norm(normal)
        radius = math.sqrt(_core_radius2(lattice, row, strip))
        for factor in (1.0 - 1e-9, 1.0 - 1e-15, 1.0, 1.0 + 1e-15, 1.0 + 1e-9):
            ratio = min(1.0, radius * factor / length)
            angle = math.asin(ratio)
            direction = math.cos(angle) * axis + math.sin(angle) * normal
            out.append(direction / np.linalg.norm(direction))
    return out


def _check(lattice, directions):
    """Compare the note with the full scan; return the number of notes."""
    hits = 0
    for direction in directions:
        expected = _reference_warning(lattice, direction)
        assert trust._wake_core_warning(lattice, direction) == expected
        hits += expected is not None
    return hits


@pytest.mark.parametrize("name", CONFIGURATIONS)
def test_wake_note_equals_the_full_scan(name):
    """Check solver lattices on alpha and beta grids, random rays and grazing rays."""
    aircraft = _configuration(name)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=3)
    conditions = [vt.FlightCondition(alpha=np.radians(a), beta=np.radians(b))
                  for a, b in ((0.0, 0.0), (6.0, 0.0), (4.0, 5.0), (-3.0, -8.0))]
    hits = 0
    for k, (lattice, direction) in enumerate(_recorded_cases(aircraft, conditions, settings)):
        hits += _check(lattice, [direction] + _directions(k) + _grazing_directions(lattice, k))
    assert hits > 0


@pytest.mark.parametrize("h", [0.15, 0.6])
def test_wake_note_equals_the_full_scan_in_ground_effect(h):
    """Check the lattices of solves in ground effect (h in m), also in sideslip."""
    aircraft = _configuration("wing_tail")
    settings = vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=3)
    conditions = [vt.FlightCondition(alpha=np.radians(a), beta=np.radians(b), h=h)
                  for a, b in ((2.0, 0.0), (5.0, 4.0))]
    for k, (lattice, direction) in enumerate(_recorded_cases(aircraft, conditions, settings)):
        _check(lattice, [direction] + _directions(10 + k) + _grazing_directions(lattice, 10 + k))


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("lateral", [False, True])
def test_wake_note_at_the_core_boundary(side, lateral):
    """Put a control point at, below and above the core radius [m] of one ray."""
    lat = make_solver("vlm").build(_configuration("wing_tail"), vt.SolverSettings(n_panels=8, n_chord=4),
                                   vt.FlightCondition())
    hits = 0
    for angle in np.radians([0.0, 4.0]):
        for beta in ((0.0, np.radians(3.0)) if lateral else (0.0,)):
            direction = freestream_direction(angle, beta)
            for row, strip in ((lat.n_panels - 1, 0), (0, lat.n_strips - 1), (lat.n_panels // 2, 3)):
                radius = math.sqrt(_core_radius2(lat, row, strip))
                origin = (lat.te_left, lat.te_right)[side][strip]
                normal = np.cross(direction, [0.0, 1.0, 0.0] if lateral else [0.3, 0.2, 1.0])
                normal /= np.linalg.norm(normal)
                for gap in (np.nextafter(radius, 0.0), radius, np.nextafter(radius, np.inf),
                            radius * (1.0 - 1e-12), radius * (1.0 + 1e-12), 0.5 * radius):
                    points = lat.cp.copy()
                    points[row] = origin + 1.5 * direction + gap * normal
                    moved = replace(lat, cp=points, geom_cache={})
                    hits += _check(moved, [direction])
    assert hits > 0


def test_wake_note_with_unusual_inputs():
    """Check rays that are not unit vectors and points that are not finite."""
    lat = make_solver("vlm").build(_configuration("wing_tail_low"), vt.SolverSettings(n_panels=8, n_chord=3),
                                   vt.FlightCondition())
    directions = []
    for direction in _directions(3):
        directions += [direction, 2.0 * direction, 0.5 * direction, direction * (1.0 + 1e-7)]
    assert _check(lat, directions) > 0
    for value in (np.nan, np.inf):
        points = lat.cp.copy()
        points[5, 1] = value
        _check(replace(lat, cp=points, geom_cache={}), _directions(4))
        edge = lat.te_left.copy()
        edge[2, 2] = value
        _check(replace(lat, te_left=edge, geom_cache={}), _directions(5))


def test_wake_note_over_several_row_blocks():
    """Keep the block, side, row and strip order of the scan on a large lattice."""
    lat = make_solver("vlm").build(_configuration("wing_tail_low"), vt.SolverSettings(n_panels=48, n_chord=4),
                                   vt.FlightCondition())
    assert lat.n_panels * lat.n_strips > 2 * 65536
    directions = [freestream_direction(np.radians(a), np.radians(b))
                  for a in (-1.0, 0.0, 0.2, 5.0) for b in (0.0, 0.5, -4.0)]
    assert _check(lat, directions + _grazing_directions(lat, 7, count=3)) > 0


@pytest.mark.parametrize("edit", ["owner", "replace", "copy", "groups", "width", "fraction"])
@pytest.mark.parametrize("beta", [0.0, 0.05])
def test_stored_band_follows_the_inputs(monkeypatch, edit, beta):
    """An edit of an input after the first check must change the note [rad, m]."""
    from copy import copy

    from ventorum.geometry import lattice as lattice_module

    lat = make_solver("vlm").build(_configuration("wing_tail"), vt.SolverSettings(n_panels=8, n_chord=3),
                                   vt.FlightCondition())
    direction = freestream_direction(0.0, beta)
    # A tail point near the right ray of a wing strip.
    row, strip = lat.n_panels - 1, 2
    radius = math.sqrt(_core_radius2(lat, row, strip))
    ray = lat.te_right[strip] + 1.5 * direction
    points = lat.cp.copy()
    makes_hit = edit in ("owner", "replace", "copy")
    if not makes_hit:
        # 4 mm from the ray: inside the cross-sheet core, outside the source core.
        points[row] = ray + [0.0, 0.0, 0.004]
    view = points.view()
    view.flags.writeable = False
    first = replace(lat, cp=view, geom_cache=type(lat.geom_cache)())
    assert hasattr(first.geom_cache, "__dict__")
    before = _reference_warning(first, direction)
    assert (before is None) == makes_hit
    assert trust._wake_core_warning(first, direction) == before
    near = ray + [0.0, 0.0, 0.5 * radius]
    if edit == "owner":
        points[row] = near
        changed = first
    elif edit == "replace":
        moved = points.copy()
        moved[row] = near
        changed = replace(first, cp=moved)
    elif edit == "copy":
        changed = copy(first)
        changed.cp = points.copy()
        changed.cp[row] = near
    elif edit == "groups":
        # A shallow copy shares the geometry cache, as in the lattice cache.
        changed = copy(first)
        changed.strip_core_group = np.zeros_like(first.strip_surface)
    elif edit == "width":
        changed = copy(first)
        changed.width = np.full_like(first.width, 1e-4)
    else:
        monkeypatch.setattr(lattice_module, "CROSS_SURFACE_CORE_FRACTION", 1e-3)
        changed = first
    assert (changed.geom_cache is first.geom_cache) == (edit != "replace")
    expected = _reference_warning(changed, direction)
    assert (expected is not None) == makes_hit
    assert trust._wake_core_warning(changed, direction) == expected
    if changed is not first:
        assert trust._wake_core_warning(first, direction) == before


def _scan_counter(monkeypatch):
    """Count the calls of the full scan."""
    calls = []
    original = trust._wake_core_scan

    def scan(*args):
        calls.append(len(args[-1]))
        return original(*args)

    monkeypatch.setattr(trust, "_wake_core_scan", scan)
    return calls


def test_prefilter_skips_the_scan_in_a_forward_sweep(monkeypatch):
    """Only the cases with a hit run the full scan in an alpha sweep [rad]."""
    lat = make_solver("vlm").build(_configuration("wing_tail"), vt.SolverSettings(n_panels=12, n_chord=4),
                                   vt.FlightCondition())
    calls = _scan_counter(monkeypatch)
    hits = 0
    for alpha in np.radians(np.linspace(-4.0, 12.0, 33)):
        direction = freestream_direction(alpha, 0.0)
        expected = _reference_warning(lat, direction)
        assert trust._wake_core_warning(lat, direction) == expected
        hits += expected is not None
    assert 0 < hits < 33
    assert len(calls) == hits


@pytest.mark.parametrize("name", ["wing", "wing_tail_low", "t_tail"])
def test_prefilter_skips_the_scan_in_a_sideslip_sweep(monkeypatch, name):
    """Only the rays with a hit run the full scan in a beta sweep [rad]."""
    lat = make_solver("vlm").build(_configuration(name), vt.SolverSettings(n_panels=12, n_chord=4),
                                   vt.FlightCondition())
    calls = _scan_counter(monkeypatch)
    hits = 0
    for alpha in np.radians([0.0, 4.0]):
        for beta in np.radians(np.linspace(-10.0, 10.0, 21)):
            direction = freestream_direction(alpha, beta)
            expected = _reference_warning(lat, direction)
            assert trust._wake_core_warning(lat, direction) == expected
            hits += expected is not None
    assert (hits > 0) == (name != "wing")
    assert len(calls) == hits


def _result_record(results):
    """Return the totals in hex, the notes and the trust of each result."""
    out = []
    for result in results:
        totals = {k: (v.hex() if isinstance(v, float) else v) for k, v in result.totals.to_dict().items()}
        out.append((totals, list(result.details["notes"]), result.totals.trust))
    return out


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_sweep_results_equal_the_full_scan(monkeypatch, device):
    """Alpha and beta sweeps keep every total, note and trust value of the full scan."""
    if device == "gpu":
        if not gpu.available():
            pytest.skip("No GPU.")
        monkeypatch.setattr(gpu, "_device", "gpu")
    aircraft = _configuration("wing_tail_low")
    aircraft.compute_reference_values()
    settings = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=3)
    solver = make_solver("vlm")
    lat = solver.build(aircraft, settings, vt.FlightCondition())
    conditions = [vt.FlightCondition(alpha=np.radians(a), beta=np.radians(b))
                  for a in (-2.0, 0.0, 0.5, 4.0) for b in (0.0, 3.0)]

    def run():
        return solver.solve_batch(lat, conditions, settings, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref,
                                  ref_point=aircraft.moment_reference(), main_surface=0, continuation=False)

    def sweep():
        return _result_record(vt.analyze_sweep(_configuration("wing_tail"), np.linspace(-4.0, 12.0, 9),
                                               settings=settings))

    new, sweep_new = _result_record(run()), sweep()
    monkeypatch.setattr(lattice_base, "_wake_core_warning", _reference_warning)
    old, sweep_old = _result_record(run()), sweep()
    assert new == old
    assert sweep_new == sweep_old
    assert any(any("VLM wake ray" in note for note in notes) for _, notes, _ in old)


def _rescaled(lattice, scale, shift, dtype=np.float64):
    """Return the lattice with lengths multiplied by *scale* and moved by *shift* [m]."""
    return replace(lattice, cp=(lattice.cp * scale + shift).astype(dtype),
                   te_left=(lattice.te_left * scale + shift).astype(dtype),
                   te_right=(lattice.te_right * scale + shift).astype(dtype),
                   width=(lattice.width * scale).astype(dtype),
                   panel_length=(lattice.panel_length * scale).astype(dtype), geom_cache={})


def _unit(vector):
    """Return the vector divided by its length."""
    return vector / np.linalg.norm(vector)


def _threshold_trials(lattice, seed, count, dtype=np.float64):
    """Yield (lattice, ray) pairs with a control point near the core radius [m] of one ray.

    The gap of the point to the ray is the core radius times (1 + j s) for
    j from -8 to 8. The step s is the spacing of the floating-point numbers
    at the size of the coordinates, divided by the radius. So some points are
    inside the core and some are outside by about the round-off of the
    projection. The lattice lengths have different scales [-] and shifts [m],
    and the rays are forward, backward, in sideslip, and random. Half of the
    trials move the ray origin to the coordinate origin and put the point
    within a few core radii of it, so the coordinates are as small as the
    radius and the steps are as fine as the round-off of the projection.
    """
    rng = np.random.default_rng(seed)
    eps = np.finfo(dtype).eps
    for trial in range(count):
        scale = rng.choice([1.0, 1.0, 1e-3, 1e3])
        shift = rng.choice([0.0, 0.0, 1e2, 1e5]) * np.array([1.0, rng.choice([0.0, 1.0]), rng.choice([0.0, 1.0])])
        row, strip, side = int(rng.integers(lattice.n_panels)), int(rng.integers(lattice.n_strips)), int(rng.integers(2))
        if trial % 16 >= 8:
            shift = -scale * (lattice.te_left, lattice.te_right)[side][strip]
        moved = _rescaled(lattice, scale, shift, dtype)
        kind = trial % 4
        if kind == 0:
            angle = rng.uniform(-1.4, 1.4)
            ray = np.array([math.cos(angle), 0.0, math.sin(angle)])
        elif kind == 1:
            a, b = rng.uniform(-0.5, 0.5), rng.uniform(-0.7, 0.7)
            ray = np.array([math.cos(a) * math.cos(b), math.sin(b), math.sin(a) * math.cos(b)])
        elif kind == 2:
            ray = _unit(rng.normal(size=3))
        else:
            angle = rng.uniform(-1.4, 1.4)
            ray = np.array([-math.cos(angle), 0.0, math.sin(angle)])
        if trial % 8 < 4:
            normal = _unit(np.cross(ray, rng.normal(size=3)))
        else:
            # The gap runs along the y axis, the normal of the prefilter band.
            across = np.array([0.0, 1.0, 0.0]) - ray[1] * ray
            normal = _unit(across) if np.linalg.norm(across) > 0.1 else _unit(np.cross(ray, rng.normal(size=3)))
            normal = normal * rng.choice([-1.0, 1.0])
        radius = math.sqrt(_core_radius2(moved, row, strip))
        origin = (moved.te_left, moved.te_right)[side][strip].astype(float)
        reach = 3.0 * radius if trial % 16 >= 8 else 4.0 * scale
        point = origin + rng.uniform(0.0, reach) * ray
        step = eps * (np.abs(origin).max() + np.abs(point).max() + radius) / radius
        for j in range(-8, 9):
            points = moved.cp.copy()
            points[row] = point + radius * (1.0 + j * step) * normal
            yield replace(moved, cp=points, geom_cache={}), ray


def _unit_wing_tail_lattice():
    """Return a small wing and tail lattice (12 spanwise panels, 3 chordwise panels)."""
    return make_solver("vlm").build(_configuration("wing_tail"), vt.SolverSettings(n_panels=12, n_chord=3),
                                    vt.FlightCondition())


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_wake_note_at_the_core_radius_in_rounding_steps(dtype):
    """Points at the core radius, in steps of the round-off, give the note of the scan.

    The margins of the prefilter cover the round-off of the projection.
    The checks fail when the margin of the band or of the pair test is
    zero. For float32 arrays the prefilter must not run, because its
    margin is for float64.
    """
    lat = _unit_wing_tail_lattice()
    hits = misses = 0
    for moved, ray in _threshold_trials(lat, seed=3, count=240, dtype=dtype):
        expected = _reference_warning(moved, ray)
        assert trust._wake_core_warning(moved, ray) == expected
        hits += expected is not None
        misses += expected is None
    assert hits > 500 and misses > 500


def _band_axis(ray):
    """Return the axis of the prefilter band: the y axis minus its part along the ray, with length 1 [-]."""
    axis = ray * (-ray[1] / float(ray @ ray))
    axis[1] += 1.0
    return axis / math.sqrt(float(axis @ axis))


def test_wake_note_for_unit_rays_close_to_the_y_axis():
    """A unit ray that is almost along the y axis has no safe band: the full scan gives the note [m].

    The band axis of such a ray is the y axis minus its part along the ray. Its
    length is near zero, and it is not exactly normal to the ray: it leans by
    the angle ``tilt`` [rad]. The control point is 4 m along the ray, at a gap
    below the core radius by half the lean over that length (4 m times
    ``tilt``), on the side where the band axis leans. So the point is inside
    the core, and it is outside the band of the prefilter.
    """
    lat = _unit_wing_tail_lattice()
    rng = np.random.default_rng(11)
    hits = 0
    for small in (1e-9, 1e-7, 1e-6):
        for sign in (1.0, -1.0):
            ray = _unit(np.array([small, sign, -small]))
            axis = _band_axis(ray)
            tilt = float(axis @ ray)
            assert abs(tilt) > 1e-11
            across = _unit(axis - tilt * ray)
            for k in range(30):
                row, strip, side = int(rng.integers(lat.n_panels)), int(rng.integers(lat.n_strips)), int(rng.integers(2))
                normal = math.copysign(1.0, tilt) * across if k < 10 else _unit(np.cross(ray, rng.normal(size=3)))
                gap = math.sqrt(_core_radius2(lat, row, strip)) - 2.0 * abs(tilt)
                points = lat.cp.copy()
                points[row] = (lat.te_left, lat.te_right)[side][strip] + 4.0 * ray + gap * normal
                moved = replace(lat, cp=points, geom_cache={})
                expected = _reference_warning(moved, ray)
                assert trust._wake_core_warning(moved, ray) == expected
                hits += expected is not None
    assert hits > 100


@pytest.mark.parametrize("size", [0.3, 0.5, 0.69])
def test_wake_note_for_rays_along_the_y_axis_that_are_not_unit_vectors(size):
    """A ray along the y axis with a length below 1 has a y component below the lateral limit [-].

    The band axis of such a ray is zero, so the prefilter must use the scan.
    """
    lat = _unit_wing_tail_lattice()
    rng = np.random.default_rng(5)
    hits = 0
    for ray in (np.array([0.0, size, 0.0]), np.array([0.0, -size, 0.0]), np.array([1e-3, size, 0.0]),
                np.array([0.0, size, -1e-3])):
        for _ in range(60):
            row, strip, side = int(rng.integers(lat.n_panels)), int(rng.integers(lat.n_strips)), int(rng.integers(2))
            origin = (lat.te_left, lat.te_right)[side][strip]
            points = lat.cp.copy()
            points[row] = origin + 0.5 * math.sqrt(_core_radius2(lat, row, strip)) * _unit(rng.normal(size=3))
            moved = replace(lat, cp=points, geom_cache={})
            expected = _reference_warning(moved, ray)
            assert trust._wake_core_warning(moved, ray) == expected
            hits += expected is not None
    assert hits > 100


def _spy(monkeypatch, name):
    """Record the arguments and the result of each call of the function *name* of the module."""
    calls = []
    original = getattr(trust, name)

    def wrapper(*args):
        result = original(*args)
        calls.append((args, result))
        return result

    monkeypatch.setattr(trust, name, wrapper)
    return calls


def _scan_size(lattice, direction):
    """Return the number of pairs of the full scan of one ray."""
    forward = direction[0] >= 0.0 and direction[1] == 0.0
    groups = lattice.strip_surface if lattice.strip_core_group is None else lattice.strip_core_group
    batches = trust._wake_core_selection(lattice, forward, groups)[2]
    return lattice.n_strips * sum(len(rows) for rows, _ in batches)


def test_small_scans_skip_the_prefilter(monkeypatch):
    """A scan below the size limit [pairs] runs without the prefilter, and a larger one with it."""
    monkeypatch.setattr(trust, "_WAKE_CORE_MIN_PAIRS", DEFAULT_MIN_PAIRS)
    rays = [freestream_direction(np.radians(a), np.radians(b)) for a, b in ((0.0, 0.0), (4.0, 0.0), (4.0, 5.0))]
    small = make_solver("vlm").build(_configuration("wing_tail_low"), vt.SolverSettings(n_panels=10, n_chord=3),
                                     vt.FlightCondition())
    large = make_solver("vlm").build(_configuration("wing_tail_low"), vt.SolverSettings(n_panels=40, n_chord=4),
                                     vt.FlightCondition())
    possible = _spy(monkeypatch, "_wake_core_possible")
    scans = _scan_counter(monkeypatch)
    for ray in rays:
        assert 0 < _scan_size(small, ray) < DEFAULT_MIN_PAIRS <= _scan_size(large, ray)
        assert trust._wake_core_warning(small, ray) == _reference_warning(small, ray)
    assert not possible
    assert len(scans) == len(rays)
    for ray in rays:
        assert trust._wake_core_warning(large, ray) == _reference_warning(large, ray)
    assert possible


def test_the_size_limit_of_the_prefilter_is_inclusive(monkeypatch):
    """The prefilter runs when the scan has at least the limit [pairs], and not below it."""
    lat = _unit_wing_tail_lattice()
    ray = freestream_direction(np.radians(4.0), np.radians(5.0))
    size = _scan_size(lat, ray)
    possible = _spy(monkeypatch, "_wake_core_possible")
    for limit, runs in ((size, True), (size + 1, False), (0, True)):
        monkeypatch.setattr(trust, "_WAKE_CORE_MIN_PAIRS", limit)
        possible.clear()
        assert trust._wake_core_warning(replace(lat, geom_cache={}), ray) == _reference_warning(lat, ray)
        assert bool(possible) == runs


def _many_cores_lattice(monkeypatch, n_panels=24):
    """Return a lattice with large cross-surface cores, so that most pairs are candidates."""
    from ventorum.geometry import lattice as lattice_module

    lat = make_solver("vlm").build(_configuration("wing_tail_low"), vt.SolverSettings(n_panels=n_panels, n_chord=4),
                                   vt.FlightCondition())
    monkeypatch.setattr(lattice_module, "CROSS_SURFACE_CORE_FRACTION", 1e3)
    return lat


@pytest.mark.parametrize("share", [0.0, 0.01, 0.25, 1e9])
def test_candidates_of_one_batch_stay_below_the_share_of_its_pairs(monkeypatch, share):
    """No batch gives more candidates than the share [-] of its pairs. The note stays the same."""
    monkeypatch.setattr(trust, "_WAKE_CORE_DENSE_FRACTION", share)
    lat = _many_cores_lattice(monkeypatch)
    pairs = _spy(monkeypatch, "_wake_core_pairs")
    rays = [freestream_direction(np.radians(a), np.radians(b))
            for a in (-1.0, 0.0, 4.0) for b in (0.0, 3.0)] + [np.array([-1.0, 0.0, 0.0])]
    hits = 0
    for ray in rays:
        expected = _reference_warning(lat, ray)
        assert trust._wake_core_warning(lat, ray) == expected
        hits += expected is not None
    assert hits > 0 and pairs
    dense = 0
    for args, result in pairs:
        rows, _ = args[2][2][args[4]]
        if result is None:
            dense += 1
        else:
            assert len(result[1]) <= share * len(rows) * lat.n_strips
            assert result[0].shape == (len(result[1]), 3)
    assert (dense > 0) == (share < 1.0)


def test_prefilter_stops_at_the_first_batch_with_a_note(monkeypatch):
    """The batches after the first one with a note get no candidates."""
    lat = make_solver("vlm").build(_configuration("wing_tail_low"), vt.SolverSettings(n_panels=48, n_chord=4),
                                   vt.FlightCondition())
    assert lat.n_panels * lat.n_strips > 2 * 65536
    possible = _spy(monkeypatch, "_wake_core_possible")
    later = 0
    for angle, beta in ((0.0, 0.0), (4.0, 0.0), (0.2, 0.5), (2.0, -4.0)):
        ray = freestream_direction(np.radians(angle), np.radians(beta))
        forward = ray[0] >= 0.0 and ray[1] == 0.0
        groups = lat.strip_surface if lat.strip_core_group is None else lat.strip_core_group
        source2, target2, batches = trust._wake_core_selection(lat, forward, groups)
        first = next((k for k, batch in enumerate(batches)
                      if trust._wake_core_scan(lat, ray, groups, source2, target2, [batch]) is not None), None)
        possible.clear()
        assert trust._wake_core_warning(lat, ray) == _reference_warning(lat, ray)
        assert len(possible) == len(batches) if first is None else len(possible) <= first + 1
        later += first is not None and first > 0
    assert later > 0


def _prefilter_runs(monkeypatch, lattice, ray):
    """Return True when the check of the ray runs the prefilter, after it compares the note with the scan."""
    possible = _spy(monkeypatch, "_wake_core_possible")
    assert trust._wake_core_warning(replace(lattice, geom_cache={}), ray) == _reference_warning(lattice, ray)
    return bool(possible)


def test_prefilter_runs_only_for_finite_unit_rays_that_are_not_too_lateral(monkeypatch):
    """Rays with a length other than 1 [-] or a y component above 0.7 [-] use the full scan.

    The band axis of such rays is not safe: its length can be near zero.
    A length within 1e-6 of 1 is a unit ray.
    """
    lat = make_solver("vlm").build(_configuration("wing_tail_low"), vt.SolverSettings(n_panels=12, n_chord=3),
                                   vt.FlightCondition())
    def with_y(y):
        """Return a unit ray with the y component *y* [-]."""
        across = math.sqrt(1.0 - y * y)
        return np.array([0.8 * across, y, 0.6 * across])

    unit = freestream_direction(np.radians(4.0), np.radians(3.0))
    forward = freestream_direction(np.radians(4.0), 0.0)
    for ray in (unit, forward, unit * (1.0 + 4e-7), unit * (1.0 - 4e-7), -forward, with_y(0.69), with_y(-0.69)):
        assert _prefilter_runs(monkeypatch, lat, ray), ray
    odd = [with_y(0.71), with_y(-0.71), with_y(0.99), unit * 0.5, unit * 2.0, unit * (1.0 + 4e-6),
           unit * (1.0 - 4e-6), np.array([0.0, 0.5, 0.0]), np.array([0.0, 1.0, 0.0]), np.zeros(3),
           np.array([np.nan, 0.0, 1.0]), np.array([np.inf, 0.0, 0.0])]
    for ray in odd:
        assert not _prefilter_runs(monkeypatch, lat, ray), ray


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_prefilter_runs_only_for_float64_lattices(monkeypatch, dtype):
    """The margin of the prefilter is for float64 round-off, so other float types use the scan [m]."""
    lat = make_solver("vlm").build(_configuration("wing_tail_low"), vt.SolverSettings(n_panels=12, n_chord=3),
                                   vt.FlightCondition())
    ray = freestream_direction(np.radians(4.0), np.radians(3.0))
    assert _prefilter_runs(monkeypatch, _rescaled(lat, 1.0, 0.0), ray)
    assert not _prefilter_runs(monkeypatch, _rescaled(lat, 1.0, 0.0, dtype), ray)
    # The panel length enters the core radius through a float64 minimum, so it does not matter.
    for name in ("cp", "te_left", "te_right", "width"):
        mixed = replace(lat, **{name: getattr(lat, name).astype(dtype)}, geom_cache={})
        assert not _prefilter_runs(monkeypatch, mixed, ray), name


def _kept_pairs(lattice, name):
    """Return the number of candidate pairs that the geometry cache of the lattice keeps."""
    store = getattr(lattice.geom_cache, name)[3]
    return sum(len(kept[1]) for kept in store.values() if kept is not None)


@pytest.mark.parametrize("limit", [0, 40, 65536])
def test_rays_in_the_x_z_plane_keep_a_limited_number_of_candidate_pairs(monkeypatch, limit):
    """The candidate pairs of a batch do not depend on a ray with a zero y component, so a sweep finds them again.

    The lattice keeps at most the limit [pairs] of them, and a ray with a
    y component keeps none.
    """
    monkeypatch.setattr(trust, "_WAKE_CORE_CACHE_PAIRS", limit)
    lat = make_solver("vlm").build(_configuration("wing_tail_low"), vt.SolverSettings(n_panels=12, n_chord=3),
                                   vt.FlightCondition())
    lat = replace(lat, geom_cache={})
    pairs = _spy(monkeypatch, "_wake_core_pairs")
    rays = [freestream_direction(np.radians(a), 0.0) for a in (0.0, 2.0, 4.0, 6.0)]
    for ray in rays:
        assert trust._wake_core_warning(lat, ray) == _reference_warning(lat, ray)
    assert _kept_pairs(lat, "_wake_band_forward") <= limit
    store = lat.geom_cache._wake_band_forward[3]
    by_batch = {}
    for args, result in pairs:
        by_batch.setdefault(args[4], []).append(result)
    assert any(results[0] is not None and len(results[0][1]) > 0 for results in by_batch.values())
    for index, results in by_batch.items():
        if index in store:
            assert all(result is store[index] for result in results)
        else:
            # A batch that does not fit is computed again for each ray.
            assert len({id(result) for result in results}) == len(results)
    if limit == 0:
        assert any(index not in store for index in by_batch)
    if limit == 65536:
        assert all(index in store for index in by_batch)
    pairs.clear()
    for beta in (0.02, 0.05):
        ray = freestream_direction(np.radians(4.0), beta)
        assert trust._wake_core_warning(lat, ray) == _reference_warning(lat, ray)
    assert pairs
    assert _kept_pairs(lat, "_wake_band_general") == 0


def test_threads_share_one_lattice_without_errors():
    """Threads that check rays on one lattice get the notes of the scan and no error.

    A sweep runs the wake check of many cases in threads on one lattice. All the
    threads fill and read the same kept pairs (rays with a zero y component). A
    short switch interval of the threads makes a race between an insert and a loop
    over the kept pairs likely.
    """
    import sys
    import threading

    lat0 = make_solver("vlm").build(_configuration("wing_tail"), vt.SolverSettings(n_panels=60, n_chord=4),
                                    vt.FlightCondition())
    rays = [np.array([-math.cos(a), 0.0, math.sin(a)]) for a in np.radians(np.linspace(-5.0, 15.0, 8))]
    rays += [np.array([math.cos(a), 0.0, math.sin(a)]) for a in np.radians(np.linspace(-5.0, 15.0, 4))]
    expected = [_reference_warning(lat0, ray) for ray in rays]
    errors, wrong = [], []

    def work(lattice, shift):
        try:
            for k in range(len(rays)):
                i = (k + shift) % len(rays)
                if trust._wake_core_warning(lattice, rays[i]) != expected[i]:
                    wrong.append(i)
        except Exception as error:
            errors.append(repr(error))

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(12):
            lat = replace(lat0, geom_cache={})
            threads = [threading.Thread(target=work, args=(lat, shift)) for shift in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            if errors or wrong:
                break
    finally:
        sys.setswitchinterval(interval)
    assert not errors, errors[:3]
    assert not wrong


def test_wake_note_far_from_the_origin_with_large_cores(monkeypatch):
    """The projections of a far lattice round by more than the margin of the squared gap.

    The lattice is 1e8 m from the coordinate origin, so its coordinates step by
    1.5e-8 m. The cores are as large as the lattice (10 m). The squared-gap margin
    of the band is then about 7e-11 m, and a projection along the band axis rounds
    by more than that. The additive slack of the band (1e-12 times the size of the
    lattice) covers the round-off. Without it, a control point that is inside a core
    by a few coordinate steps is outside its band, and the prefilter skips the note.
    The second strip and the second control point are placed so that no other pair
    gives the note.
    """
    from ventorum.geometry import lattice as lattice_module

    monkeypatch.setattr(lattice_module, "CORE_RADIUS_FRACTION", 40.0)
    lat0 = make_solver("vlm").build(vt.Aircraft(surfaces=[_surface("wing", 0.5, 0.25)]),
                                    vt.SolverSettings(n_panels=1, n_chord=1), vt.FlightCondition())
    assert lat0.n_panels == 2 and lat0.n_strips == 2
    radius = math.sqrt(_core_radius2(lat0, 0, 0))
    assert radius > 1.0
    spacing = np.spacing(1e8)
    rng = np.random.default_rng(5)
    hits = 0
    for _ in range(30):
        a, b = rng.uniform(-0.5, 0.5), rng.uniform(-0.7, 0.7)
        ray = np.array([math.cos(a) * math.cos(b), math.sin(b), math.sin(a) * math.cos(b)])
        axis = _band_axis(ray)
        across = _unit(axis - float(axis @ ray) * ray)
        origin = 1e8 * rng.choice([-1.0, 1.0], 3) + rng.uniform(-1.0, 1.0, 3) * radius
        edge = np.stack([origin, origin - 4.0 * radius * across])
        for _ in range(50):
            gap = radius - rng.uniform(0.0, 4.0 * spacing)
            point = origin + rng.uniform(0.0, 2.0 * radius) * ray + gap * across
            points = np.stack([point, origin - 2.5 * radius * ray - 4.0 * radius * across])
            moved = replace(lat0, cp=points, te_left=edge, te_right=edge.copy(), geom_cache={})
            expected = _reference_warning(moved, ray)
            assert trust._wake_core_warning(moved, ray) == expected
            hits += expected is not None
    assert hits > 1000


@pytest.mark.parametrize("beta", [0.0, 0.05])
def test_stored_band_follows_the_margin(monkeypatch, beta):
    """The kept band and the kept candidate pairs follow a change of the margin [-] on a warm cache.

    With the default margin a batch has a few candidates. With a margin of 1e3 the
    band of each row covers all strips, so every batch has too many candidates. The
    note stays the one of the full scan.
    """
    lat = make_solver("vlm").build(_configuration("wing_tail_low"), vt.SolverSettings(n_panels=12, n_chord=3),
                                   vt.FlightCondition())
    lat = replace(lat, geom_cache={})
    ray = freestream_direction(np.radians(4.0), beta)
    expected = _reference_warning(lat, ray)
    pairs = _spy(monkeypatch, "_wake_core_pairs")
    assert trust._wake_core_warning(lat, ray) == expected
    assert pairs and all(result is not None for _, result in pairs)
    pairs.clear()
    monkeypatch.setattr(trust, "_WAKE_CORE_MARGIN", 1e3)
    assert trust._wake_core_warning(lat, ray) == expected
    assert pairs and all(result is None for _, result in pairs)
