# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity tests for the unsteady CPU speed changes.

Each case runs one unsteady solver path and compares its load history with
values pinned at the base commit of the change, stored in
``tests/data/unsteady_speed_parity.json``. The cases follow the workloads of
the unsteady profiling study, with fewer time steps where the full march is
long (16 to 30 steps), so that the test suite stays quick. The pinned marches
are therefore shorter than the 120-step study workloads; on the full 120-step
stationary and ground-stationary workloads the largest relative difference
against the base commit is 2.9e-15.

A change that keeps the order of the floating-point operations must match
the pinned values bit for bit on the platform that recorded them (the key
``_platform`` in the file, see ``parity_platform``). A change that reorders a
sum must stay inside a relative tolerance that the change documents.

On another platform (another CPU family, vector level, BLAS build or
compiler) the last bits differ, and a march of 16 to 30 steps amplifies the
difference. The Linux and Windows runners of the CI differ from the pinned
values by up to 1.1e-10 (ground march) in absolute terms. The smallest field
maximum of these marches is 0.036 (drag coefficient), so the difference is at
most 3e-9 of the largest value of a field. There each field must stay
within ``PORTABLE_RTOL`` of its largest pinned value, with the floor
``PORTABLE_ATOL`` of the largest value of the case for fields that are zero by
symmetry. A real change of the solver moves a field by 1e-3 or more.

To regenerate the pinned values after an approved result change, call
``_write_golden()`` from this module, for example with
``python -c "from tests.test_unsteady_speed_parity import _write_golden; _write_golden()"``.
That function runs every case and rewrites
``tests/data/unsteady_speed_parity.json``; review the diff of the file. The
module reads no environment variable.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from parity_platform import on_recording_platform, platform_key

import ventorum as vt

#: Relative tolerance of a field, in units of its largest pinned value [-], on another platform.
#: It is 33 times the largest difference measured on the CI runners (at most 3e-9).
PORTABLE_RTOL = 1e-7

#: Absolute floor on another platform, in units of the largest pinned value of the case [-].
#: A field that is zero by symmetry has noise of 1e-16 to 1e-15 beside values of 1e-1 to 1.
PORTABLE_ATOL = 1e-12

_GOLDEN_PATH = Path(__file__).resolve().parent / "data" / "unsteady_speed_parity.json"

#: Fixed numba and BLAS thread count of the harmonic parity process [-].
#: The harmonic result of the base solver changes in the last bits with the
#: thread count. The pinned values are the bits at 4 threads; a new process
#: sets the thread count before the first Numba or BLAS use.
HARMONIC_THREADS = "4"
_THREAD_ENV = ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def _harmonic_parts_in_fixed_threads() -> dict[str, np.ndarray]:
    """Run the harmonic case in a new process with the pinned thread count.

    The child process gets the thread environment before Python starts, the
    tree of this test on ``PYTHONPATH`` and the CPU device. It computes the
    parts of ``harmonic_dd`` and writes them to a JSON file; floats keep their
    exact value through the JSON round trip.
    """
    tests_dir = Path(__file__).resolve().parent
    root = tests_dir.parent
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        f"sys.path.insert(0, {str(tests_dir)!r})\n"
        "import test_unsteady_speed_parity as m\n"
        "from ventorum import gpu\n"
        "gpu.set_device('cpu')\n"
        "parts = m._case_parts('harmonic_dd')\n"
        "out = {k: [list(np.shape(v)), np.asarray(v, dtype=np.float64).tolist()] "
        "for k, v in parts.items()}\n"
        "Path(sys.argv[1]).write_text(json.dumps(out), encoding='utf-8')\n"
    )
    import tempfile

    env = os.environ.copy()
    for name in _THREAD_ENV:
        env[name] = HARMONIC_THREADS
    env["VENTORUM_DEVICE"] = "cpu"
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with tempfile.TemporaryDirectory() as folder:
        out_path = Path(folder) / "harmonic_dd.json"
        done = subprocess.run(
            [sys.executable, "-c", code, str(out_path)],
            env=env, capture_output=True, text=True, cwd=str(root),
        )
        assert done.returncode == 0, f"harmonic child failed:\n{done.stdout}\n{done.stderr}"
        data = json.loads(out_path.read_text(encoding="utf-8"))
    return {k: np.asarray(v[1], dtype=np.float64).reshape(v[0]) for k, v in data.items()}


# ---------------------------------------------------------------------------
# Geometry helpers (the same objects as the study workloads)
# ---------------------------------------------------------------------------


def _dynstall_case(alpha=8.0, span=10.0, panels=5, chordwise=2, height=None):
    """Return a rectangular wing, its flight condition and solver settings."""
    wing = vt.LiftingSurface(
        name="wing",
        semi_span=span / 2,
        n_panels=panels,
        spacing="uniform",
        sections=[vt.WingSection(y, 1.0) for y in (0.0, 1.0)],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
    ac.compute_reference_values()
    condition = vt.FlightCondition(V_inf=20.0, alpha=np.radians(alpha), h=height)
    settings = vt.SolverSettings(solver_type="vlm", n_chord=chordwise, chord_spacing="uniform")
    return ac, condition, settings


def _rect_wing(semi_span=3.0, chord=1.0, n_panels=8, ref_x=0.25):
    """Return a flat rectangular wing with a quarter-chord reference point."""
    wing = vt.LiftingSurface(
        name="wing",
        semi_span=semi_span,
        n_panels=n_panels,
        sections=[vt.WingSection(y_frac=0.0, chord=chord), vt.WingSection(y_frac=1.0, chord=chord)],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([ref_x * chord, 0.0, 0.0]))
    ac.compute_reference_values()
    return ac


def _flapped_rect_wing(deflection_deg=0.0, *, semi_span=3.0, chord=1.0, n_panels=6, hinge_x_c=0.75):
    """Return a rectangular wing with one full-span trailing-edge flap."""
    ctrl = vt.ControlSurface(
        name="flap",
        eta_start=0.0,
        eta_end=1.0,
        hinge_x_c=hinge_x_c,
        deflection=np.radians(deflection_deg),
        symmetric=True,
    )
    wing = vt.LiftingSurface(
        name="wing",
        semi_span=semi_span,
        n_panels=n_panels,
        controls=[ctrl],
        sections=[vt.WingSection(y_frac=0.0, chord=chord), vt.WingSection(y_frac=1.0, chord=chord)],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25 * chord, 0.0, 0.0]))
    ac.compute_reference_values()
    return ac


def _wing_tail():
    """Return a wing plus tail with an elevator for free-flight cases."""
    wing = vt.LiftingSurface(
        name="wing",
        semi_span=3.0,
        n_panels=4,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)],
    )
    tail = vt.LiftingSurface(
        name="tail",
        semi_span=1.0,
        n_panels=4,
        position=np.array([1.8, 0.0, 0.0]),
        controls=[vt.ControlSurface(name="elevator", eta_start=0.0, eta_end=1.0, hinge_x_c=0.5, deflection=0.0)],
        sections=[vt.WingSection(y_frac=0.0, chord=0.5), vt.WingSection(y_frac=1.0, chord=0.5)],
    )
    ac = vt.Aircraft(surfaces=[wing, tail], ref_point=np.array([-0.15, 0.0, 0.0]))
    ac.compute_reference_values()
    return ac


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


def _run_td(n_steps, motion=None, height=None, **kwargs):
    """Run one prescribed time march on the study wing."""
    ac, cond, _ = _dynstall_case(height=height)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=4)
    if motion is None:
        motion = {"pitch": lambda t: 0.05 * np.sin(8 * t)}
    return vt.time_response(ac, cond, settings, n_steps=n_steps, motion=motion, **kwargs)


def _run_td_vlm():
    return _run_td(20)


def _run_td_vlm_stationary():
    return _run_td(30, motion=None)


def _run_td_vlm_ground_stationary():
    return _run_td(20, motion=None, height=2.0)


def _run_td_vlm_gust():
    return _run_td(20, gust=vt.sharp_edged(1.0, "vertical", x_front=0.0))


def _run_td_vlm_flap():
    ac = _flapped_rect_wing(0.0)
    settings = vt.SolverSettings(
        solver_type="vlm", n_panels=6, n_chord=4, spacing="half-cosine", chord_spacing="uniform"
    )
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=np.radians(2.0))
    return vt.time_response(ac, cond, settings, n_steps=16, controls={"flap": lambda t: np.radians(5.0) * np.sin(20.0 * t)})


def _run_td_vlm_ground():
    return _run_td(8, motion={"pitch": lambda t: 0.02 * np.sin(8 * t), "z": lambda t: 0.05 * np.sin(8 * t)}, height=2.0)


def _run_harmonic_dd():
    ac = _rect_wing()
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(5.0))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4)
    return vt.dynamic_derivatives(ac, cond, settings, k=(0.0, 0.2))


def _run_free_flight():
    ac = _wing_tail()
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=0.0)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")
    return vt.free_flight(
        ac,
        cond,
        settings,
        mass=400.0,
        inertia=np.diag([80.0, 120.0, 180.0]),
        dofs=("z", "pitch"),
        n_steps=6,
        controls={"elevator": lambda t: 0.01 * math.sin(20.0 * t)},
    )


def _run_relaxed_wake():
    from ventorum.solvers.relaxed_wake import relax_wake

    wing = vt.LiftingSurface(
        name="Wing",
        semi_span=3.0,
        sections=[vt.WingSection(y, 1.0) for y in (0.0, 1.0)],
    )
    settings = vt.SolverSettings(solver_type="vlm", n_panels=5, spacing="uniform", tolerance=1e-12, n_chord=4)
    flow = vt.FlightCondition(V_inf=21.0, alpha=np.deg2rad(3.0))
    rigid = vt.analyze(vt.Aircraft(surfaces=[wing]), flow, settings)
    return relax_wake(rigid, length=1.0)


_CASES = {
    "td_vlm": _run_td_vlm,
    "td_vlm_stationary": _run_td_vlm_stationary,
    "td_vlm_ground_stationary": _run_td_vlm_ground_stationary,
    "td_vlm_gust": _run_td_vlm_gust,
    "td_vlm_flap": _run_td_vlm_flap,
    "td_vlm_ground": _run_td_vlm_ground,
    "harmonic_dd": _run_harmonic_dd,
    "free_flight": _run_free_flight,
    "relaxed_wake": _run_relaxed_wake,
}


def _td_parts(res):
    """Return the pinned parts of a time-domain response."""
    return {
        "CL": np.asarray(res.CL),
        "CD": np.asarray(res.CD),
        "Cm": np.asarray(res.Cm),
        "strip_cl": np.asarray(res.strip_cl),
        "gamma_bound": np.asarray(res.gamma_bound),
    }


def _harmonic_parts(res):
    """Return the pinned parts of a dynamic-derivatives result."""
    parts = {"k": np.asarray(res.k, dtype=np.float64)}
    for key in sorted(res.k0):
        parts[f"k0_{key}"] = np.asarray(res.k0[key], dtype=np.float64).reshape(-1)
    for key in sorted(res.derivatives):
        parts[f"d_{key}"] = np.asarray(res.derivatives[key], dtype=np.float64)
    for tag, table in (("Ht", res.H_theta), ("Hz", res.H_z), ("Hq", res.H_pureq)):
        for key in sorted(table):
            arr = np.asarray(table[key])
            parts[f"{tag}_{key}_re"] = arr.real
            parts[f"{tag}_{key}_im"] = arr.imag
    for key in sorted(res.mean_state):
        parts[f"ms_{key}"] = np.asarray(res.mean_state[key], dtype=np.float64).reshape(-1)
    return parts


def _free_flight_parts(res):
    """Return the pinned parts of a free-flight response."""
    return {
        "CL": np.asarray(res.CL),
        "CD": np.asarray(res.CD),
        "Cm": np.asarray(res.Cm),
        "strip_cl": np.asarray(res.strip_cl),
        "z": np.asarray(res.z),
        "pitch": np.asarray(res.pitch),
        "pitch_dot": np.asarray(res.pitch_dot),
    }


def _relaxed_wake_parts(res):
    """Return the pinned parts of a relaxed-wake solution."""
    return {
        "CL": np.array([res.totals.CL]),
        "CDi": np.array([res.totals.CDi]),
        "Cm": np.array([res.totals.Cm]),
        "gamma": np.asarray(res.gamma),
        "strip_force": np.asarray(res.strip_force).reshape(-1),
        "nodes": np.concatenate([np.asarray(node).reshape(-1) for node in res.nodes]),
        "iterations": np.array([float(res.iterations)]),
    }


_PARTS = {
    "td_vlm": _td_parts,
    "td_vlm_stationary": _td_parts,
    "td_vlm_ground_stationary": _td_parts,
    "td_vlm_gust": _td_parts,
    "td_vlm_flap": _td_parts,
    "td_vlm_ground": _td_parts,
    "harmonic_dd": _harmonic_parts,
    "free_flight": _free_flight_parts,
    "relaxed_wake": _relaxed_wake_parts,
}

_CACHE: dict[str, dict[str, np.ndarray]] = {}


def _case_parts(case: str) -> dict[str, np.ndarray]:
    """Run one case once and return its parts."""
    if case not in _CACHE:
        _CACHE[case] = _PARTS[case](_CASES[case]())
    return _CACHE[case]


def _all_parts() -> dict[str, dict[str, np.ndarray]]:
    """Run every case and return all parts."""
    return {case: _case_parts(case) for case in _CASES}


def _write_golden() -> None:
    """Run every case and write the pinned values (maintenance, not a test)."""
    data = {
        case: {key: np.asarray(value, dtype=np.float64).tolist() for key, value in parts.items()}
        for case, parts in _all_parts().items()
    }
    data["_platform"] = platform_key()
    _GOLDEN_PATH.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")


def _load_golden() -> dict[str, dict[str, list]]:
    """Return the pinned values of the base commit."""
    return json.loads(_GOLDEN_PATH.read_text(encoding="utf-8"))


def _largest(values) -> float:
    """Return the largest absolute value of the finite entries of *values* (0 when there is none)."""
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.max(np.abs(a))) if a.size else 0.0


def _assert_case(
    case: str,
    *,
    exact: bool = False,
    rtol: float = 0.0,
    atol: float | None = None,
) -> None:
    """Compare one case with its pinned values.

    ``exact`` requires bit equality. Otherwise the largest absolute
    difference must be below ``rtol`` times the largest value of the field
    plus ``atol``, which is a relative tolerance that stays meaningful near
    zero. With ``atol`` None the floor is ``rtol`` times the largest value of
    the field, as before.
    """
    pinned = _load_golden()
    golden = pinned[case]
    parts = _case_parts(case)
    assert set(parts) == set(golden), f"{case}: part names differ: {set(parts) ^ set(golden)}"
    if not on_recording_platform(pinned.get("_platform")):
        # Another platform: the bits differ. Compare each field to its largest value (see the module text).
        case_scale = max(_largest(golden[key]) for key in golden)
        for key in sorted(parts):
            want = np.asarray(golden[key], dtype=np.float64)
            got = np.asarray(parts[key], dtype=np.float64)
            assert got.shape == want.shape, f"{case}:{key}: shape {got.shape} != {want.shape}"
            assert np.array_equal(np.isnan(got), np.isnan(want)), f"{case}:{key}: NaN positions differ"
            keep = ~np.isnan(want)
            limit = PORTABLE_RTOL * _largest(want) + PORTABLE_ATOL * case_scale
            err = float(np.max(np.abs(got[keep] - want[keep]), initial=0.0))
            assert err <= limit, f"{case}:{key}: largest difference {err:.3g} above the limit {limit:.3g}"
        return
    for key in sorted(parts):
        want = np.asarray(golden[key], dtype=np.float64)
        got = np.asarray(parts[key], dtype=np.float64)
        msg = f"{case}:{key}"
        assert got.shape == want.shape, f"{msg}: shape {got.shape} != {want.shape}"
        if exact:
            np.testing.assert_array_equal(got, want, err_msg=msg)
        else:
            if atol is None:
                scale = max(float(np.max(np.abs(want))), 1e-300)
                floor = rtol * scale
            else:
                floor = atol
            np.testing.assert_allclose(got, want, rtol=rtol, atol=floor, err_msg=msg)


# ---------------------------------------------------------------------------
# Item tests
# ---------------------------------------------------------------------------


def test_wake_age_contraction_equals_einsum():
    """The three-index loop gives the same contraction as the four-index einsum."""
    from ventorum.unsteady.timedomain import _wake_age_contraction

    rng = np.random.default_rng(5)
    for shape in ((1, 1, 1, 3), (7, 5, 3, 3), (31, 9, 4, 3)):
        V = rng.normal(size=shape)
        gamma = rng.normal(size=(shape[0], shape[2]))
        want = np.einsum("rmsi,rs->mi", V, gamma)
        got = _wake_age_contraction(V, gamma)
        assert got.dtype == want.dtype
        np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-13 * float(np.max(np.abs(want))))


def test_wake_age_contraction_zero_rows():
    """No wake rows give a zero contraction with the right shape."""
    from ventorum.unsteady.timedomain import _wake_age_contraction

    V = np.empty((0, 4, 2, 3))
    gamma = np.empty((0, 2))
    got = _wake_age_contraction(V, gamma)
    np.testing.assert_array_equal(got, np.zeros((4, 3)))


def test_stationary_march_parity():
    """The stationary and ground-stationary marches keep their base results at round-off."""
    _assert_case("td_vlm_stationary", rtol=1e-12)
    _assert_case("td_vlm_ground_stationary", rtol=1e-12)


def test_cross3_equals_np_cross_bitwise():
    """The direct 3-vector cross product is bit-identical to numpy.cross."""
    from ventorum.utils.vec import cross3

    rng = np.random.default_rng(11)
    for shape in ((3,), (5, 3), (2, 4, 3)):
        u = rng.normal(size=shape)
        v = rng.normal(size=shape)
        np.testing.assert_array_equal(cross3(u, v), np.cross(u, v))


def test_deduplicate_fast_path_matches_loop():
    """The vectorized grouping returns the same index arrays as the tolerance loop."""
    from ventorum.unsteady.timedomain import (
        _deduplicate_load_points,
        _deduplicate_load_points_fast,
        _deduplicate_load_points_loop,
    )

    rng = np.random.default_rng(3)
    base = rng.normal(size=(40, 3))
    exact = np.vstack([base, base[:15], base[:5]])
    near = np.vstack([base, base[:15] + 1e-15, base[:5] + 3e-12])
    far = np.vstack([base, base[:15] + 1e-3])
    for pts in (exact, near, far):
        u_new, i_new = _deduplicate_load_points(pts, 0.01, 0.02)
        u_old, i_old = _deduplicate_load_points_loop(pts)
        np.testing.assert_array_equal(u_new, u_old)
        np.testing.assert_array_equal(i_new, i_old)
    # Exact duplicate sets take the fast path; the near duplicates do not.
    assert _deduplicate_load_points_fast(exact) is not None
    assert _deduplicate_load_points_fast(near) is None


def test_gust_cache_bit_equal_and_invalidated():
    """The cached flow basis gives the same gust field, and a changed condition renews it."""
    from ventorum.core.errors import InputError

    cond = vt.FlightCondition(V_inf=20.0, alpha=np.radians(8.0))
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, 0.2], [-2.0, 1.0, -0.3], [3.0, -1.0, 0.4]])
    builders = (
        lambda: vt.sharp_edged(1.0, "vertical", x_front=0.0, condition=cond),
        lambda: vt.one_minus_cosine(1.0, 4.0, "vertical", x_front=0.0, condition=cond),
    )
    for build in builders:
        gust = build()
        first = gust(pts, 0.3)
        # A cache hit gives the same field as the first call and as a fresh object.
        np.testing.assert_array_equal(gust(pts, 0.3), first)
        np.testing.assert_array_equal(build()(pts, 0.3), first)
        # A changed condition invalidates the cached basis.
        old_alpha = cond.alpha
        cond.alpha = np.radians(20.0)
        try:
            changed = gust(pts, 0.3)
            fresh_changed = build()(pts, 0.3)
        finally:
            cond.alpha = old_alpha
        np.testing.assert_array_equal(changed, fresh_changed)
        assert not np.array_equal(changed, first)
        # An invalid changed condition is still validated.
        cond.alpha = np.nan
        try:
            with pytest.raises(InputError):
                gust(pts, 0.3)
        finally:
            cond.alpha = old_alpha


@pytest.mark.parametrize("factory", [vt.sharp_edged, vt.one_minus_cosine])
@pytest.mark.parametrize("bad", ["bad", "5", 0.0, float("nan")])
def test_gust_cache_validates_a_changed_speed(factory, bad):
    """A bound gust whose condition gets an invalid V_inf after a call raises the validation error."""
    cond = vt.FlightCondition(V_inf=5.0, alpha=math.radians(2.0))
    extra = {"length": 10.0} if factory is vt.one_minus_cosine else {}
    gust = factory(1.0, direction="vertical", x_front=0.0, condition=cond, **extra)
    pts = np.zeros((2, 3))
    gust(pts, 0.1)
    cond.V_inf = bad
    with pytest.raises(ValueError, match="V_inf"):
        gust(pts, 0.1)


def test_gust_cache_invalidated_by_direction():
    """A reassigned gust direction gives the field of a fresh object, bit for bit."""
    cond = vt.FlightCondition(V_inf=20.0, alpha=np.radians(8.0))
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, 0.2], [-2.0, 1.0, -0.3], [3.0, -1.0, 0.4]])

    def sharp(direction):
        return vt.sharp_edged(1.0, direction, x_front=0.0, condition=cond)

    def cosine(direction):
        return vt.one_minus_cosine(1.0, 4.0, direction, x_front=0.0, condition=cond)

    for build in (sharp, cosine):
        gust = build("vertical")
        first = gust(pts, 0.3)
        # A reassigned direction name invalidates the cache.
        gust.direction = "head"
        np.testing.assert_array_equal(gust(pts, 0.3), build("head")(pts, 0.3))
        assert not np.array_equal(gust(pts, 0.3), first)
        # A rebound direction vector invalidates the cache.
        gust.direction = np.array([0.0, 0.0, 1.0])
        np.testing.assert_array_equal(gust(pts, 0.3), build(np.array([0.0, 0.0, 1.0]))(pts, 0.3))
        # An in-place edit of a direction vector invalidates the cache.
        edited = np.array([0.0, 0.0, 1.0])
        gust.direction = edited
        gust(pts, 0.3)
        edited[:] = [1.0, 0.0, 0.0]
        np.testing.assert_array_equal(gust(pts, 0.3), build(np.array([1.0, 0.0, 0.0]))(pts, 0.3))


def test_ring_velocity_sum_pair_matches_separate_calls():
    """The fused real-plus-image ring sum matches two separate kernel results at round-off."""
    from ventorum.aero.vortex_ring import _ring_velocity_sum
    from ventorum.unsteady.timedomain import _ring_velocity_sum_pair

    rng = np.random.default_rng(7)
    m, n = 12, 9
    P = 2.0 * rng.normal(size=(m, 3))
    corners = rng.normal(size=(n, 4, 3))
    img_corners = rng.normal(size=(n, 4, 3))
    gamma = rng.normal(size=n)
    for rc in (0.05, rng.uniform(0.01, 0.1, size=n), rng.uniform(0.01, 0.1, size=(m, n))):
        want = _ring_velocity_sum(P, corners, rc, gamma) - _ring_velocity_sum(P, img_corners, rc, gamma)
        got = _ring_velocity_sum_pair(P, corners, img_corners, rc, gamma)
        scale = max(float(np.max(np.abs(want))), 1e-300)
        np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-13 * scale)
    # Bent side polylines: the image side nodes are concatenated with the real ones.
    side_nodes = rng.normal(size=(n, 2, 2, 3))
    img_side_nodes = rng.normal(size=(n, 2, 2, 3))
    side_counts = np.full((n, 2), 2, dtype=np.int64)
    want = _ring_velocity_sum(
        P, corners, 0.05, gamma, side_nodes=side_nodes, side_counts=side_counts
    ) - _ring_velocity_sum(
        P, img_corners, 0.05, gamma, side_nodes=img_side_nodes, side_counts=side_counts
    )
    got = _ring_velocity_sum_pair(
        P, corners, img_corners, 0.05, gamma,
        side_nodes=side_nodes, img_side_nodes=img_side_nodes, side_counts=side_counts,
    )
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-13 * max(float(np.max(np.abs(want))), 1e-300))


@pytest.mark.slow
def test_flap_march_parity():
    """The flap march keeps its base results at round-off.

    The fused wake kernels reorder the accumulation. Measured largest
    relative difference against the base pins: 1.3e-15.
    """
    _assert_case("td_vlm_flap", rtol=1e-13)


@pytest.mark.slow
def test_harmonic_parity():
    """The harmonic derivatives keep their base results bit for bit.

    The solver result of this case changes in the last bits with the number
    of numba and BLAS threads; the base commit shows the same dependence.
    On the recording platform the test runs the case in a new process with
    the thread count fixed to ``HARMONIC_THREADS`` before the first Numba or
    BLAS use, the thread count of the pinned values, and compares every part
    bit for bit (the exact branch). On another platform the last bits also
    differ with the CPU family, vector level and BLAS build: the test keeps
    the portable limits of ``_assert_case`` (``PORTABLE_RTOL`` 1e-7 of the
    largest field value and ``PORTABLE_ATOL`` 1e-12 of the largest value of
    the case), as the other unsteady pins do. ``PORTABLE_RTOL`` is 33 times
    the largest spread (3e-9) measured on the CI runners; the measured spread
    of this case across 1, 2, 4 and 12 threads on the recording platform is
    2.8e-10 relative (of a field that is not numerically zero) and 3.6e-15
    absolute. The portable limits accept that thread spread (the largest
    difference over the 115 fields at 2 threads is 4.7e-5 of its limit) and
    they also accept a 1e-10 change of the contour weights, so off the
    recording platform they do not catch a reordered operation inside the
    contour or harmonic path.
    """
    pinned = _load_golden()
    if not on_recording_platform(pinned.get("_platform")):
        _assert_case("harmonic_dd", exact=True)
        return
    parts = _harmonic_parts_in_fixed_threads()
    saved = _CACHE.pop("harmonic_dd", None)
    _CACHE["harmonic_dd"] = parts
    try:
        _assert_case("harmonic_dd", exact=True)
    finally:
        _CACHE.pop("harmonic_dd", None)
        if saved is not None:
            _CACHE["harmonic_dd"] = saved


@pytest.mark.slow
def test_free_flight_parity():
    """The free-flight response keeps its base results at round-off.

    The fused wake kernels reorder the accumulation. Measured largest
    relative difference against the base pins: 1.4e-15.
    """
    _assert_case("free_flight", rtol=1e-13)


@pytest.mark.slow
def test_relaxed_wake_parity():
    """The relaxed-wake solution keeps its base results bit for bit."""
    _assert_case("relaxed_wake", exact=True)


@pytest.mark.slow
def test_pitch_march_parity():
    """The pitch march keeps its base results at round-off.

    The fused wake kernels reorder the accumulation. Measured largest
    relative difference against the base pins: 2.2e-15.
    """
    _assert_case("td_vlm", rtol=1e-13)


@pytest.mark.slow
def test_ground_march_parity():
    """The ground march keeps its base results at round-off."""
    _assert_case("td_vlm_ground", rtol=1e-13)


@pytest.mark.slow
def test_gust_march_parity():
    """The gust march keeps its base results at round-off.

    The fused wake kernels reorder the accumulation. Measured largest
    relative difference against the base pins: 1.7e-15.
    """
    _assert_case("td_vlm_gust", rtol=1e-13)


def _assert_case_limits(case: str, parts: dict, monkeypatch, platform: dict) -> None:
    """Run the comparison of ``_assert_case`` for *case* with the given *parts* and recording platform."""
    monkeypatch.setitem(_CACHE, case, parts)
    golden = dict(_load_golden())
    golden["_platform"] = platform
    monkeypatch.setitem(globals(), "_load_golden", lambda: golden)
    _assert_case(case, exact=True)


def test_portable_limits_accept_the_platform_spread_and_refuse_a_real_change(monkeypatch):
    """On another platform, the spread of the CI runners passes. A sign flip or a dropped term fails.

    The spread is a relative 3e-9 of the largest value of each field (the
    largest difference measured on the CI runners). On the recording
    platform the same spread fails the exact check.
    """
    golden = _load_golden()
    for case in ("td_vlm_gust", "free_flight", "relaxed_wake"):
        parts = {k: np.asarray(v, dtype=np.float64) for k, v in golden[case].items()}
        spread = {k: v + 3e-9 * _largest(v) * np.sign(np.nan_to_num(v, nan=1.0)) for k, v in parts.items()}
        _assert_case_limits(case, spread, monkeypatch, {"platform": "other"})
        with pytest.raises(AssertionError):
            _assert_case_limits(case, spread, monkeypatch, platform_key())
        flipped = {k: (-v if k in ("CL", "CDi") else v) for k, v in parts.items()}
        with pytest.raises(AssertionError):
            _assert_case_limits(case, flipped, monkeypatch, {"platform": "other"})
        dropped = {k: (v * 0.0 if k in ("CD", "Cm", "strip_force") else v) for k, v in parts.items()}
        if any(k in parts for k in ("CD", "Cm", "strip_force")):
            with pytest.raises(AssertionError):
                _assert_case_limits(case, dropped, monkeypatch, {"platform": "other"})
