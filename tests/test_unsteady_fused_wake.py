# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity tests for the fused wake kernels of the unsteady lattice march.

The fused paths call the Numba ring kernels once over all active wake rows and
contract the normal influence with the wake strengths inside the kernel. They
keep the same products as the chunked paths and change only the accumulation
order, so the results agree to round-off. These tests pin the results of the
study workloads, compare the fused kernels against the chunked kernels on
random and on real wake data, and check that the chunked path stays for the
other backends and for ground effect.

References
----------
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge
  University Press, 2001, chapters 10 and 13.
"""

from __future__ import annotations

import numpy as np
import pytest
from parity_platform import on_recording_platform

import ventorum as vt
from ventorum.aero import vortex_ring as VR
from ventorum.aero.system import GroundPlane
from ventorum.unsteady import timedomain as td

# Relative tolerances. The fused paths keep every product and change only the
# order of the accumulation, so the difference is a few units of round-off
# (the tests print the measured values). Measured largest relative differences
# of the pinned 120-step workloads against the base: moving wake CL 3.0e-16,
# CD 2.6e-16, Cm 2.2e-15, strip Cl 1.5e-15; steady wake CL 1.5e-16, CD 9.7e-16,
# Cm 6.0e-15, strip Cl 8.5e-16.
KERNEL_RTOL = 1e-13
MARCH_RTOL = 1e-13

#: Platform on which the pinned values below were recorded (see ``parity_platform``).
#: On another platform the march differs by up to about 3e-9 relative (the CI
#: runners); the pins then use ``PORTABLE_MARCH_RTOL``, as the unsteady parity
#: tests do.
PINNED_PLATFORM = {
    "blas": "scipy-openblas 0.3.34.0.0", "isa": "avx2", "machine": "amd64", "numba": "0.68",
    "numpy": "2.5", "platform": "win32", "python": "3.12", "scipy": "1.18",
}
PORTABLE_MARCH_RTOL = 1e-7


def _td_case(steady_wake: bool = False, n_steps: int = 120):
    """Return the response of one study workload of the unsteady VLM march."""
    wing = vt.LiftingSurface(
        name="wing",
        semi_span=5.0,
        n_panels=5,
        sections=[vt.WingSection(y_frac, 1.0) for y_frac in (0.0, 1.0)],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
    ac.compute_reference_values()
    cond = vt.FlightCondition(V_inf=20.0, alpha=np.radians(8.0))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=4)
    if steady_wake:
        return vt.time_response(
            ac,
            cond,
            settings,
            n_steps=n_steps,
            initial_wake="steady",
            initial_wake_length=10.0,
            motion={"pitch": lambda t: np.radians(10) * np.sin(4 * t)},
        )
    return vt.time_response(
        ac,
        cond,
        settings,
        n_steps=n_steps,
        motion={"pitch": lambda t: 0.05 * np.sin(8 * t)},
    )


# Steps of the pinned histories.
_PIN_STEPS = (1, 30, 60, 90, 120)
# Final-step histories and strip loads of the two study workloads, from the
# base commit before the fused kernels. The march feeds the wake back into the
# solve, so the pin uses a round-off tolerance, not bit equality.
_PINS = {
    "moving": {
        "CL": (0.5641466100932281, 0.6584186909313607, 0.6405116449653379, 0.7290148872059875, 0.5864425669753103),
        "CD": (0.04014522111818291, 0.006961084403808562, 0.021179106067199603, 0.009664091984495131, 0.016261451564117853),
        "Cm": (-0.02557003741530338, 0.01834827504683104, -0.011084622881854175, 0.01783748932404021, -0.009920685138435794),
        "CL_max": 0.8784301778152881,
        "strip_cl": (0.17572437617787084, 0.4485414674621333, 0.5863209400416368, 0.6432624968791163,
                     0.6637091918680196, 0.6637091918680192, 0.6432624968791163, 0.5863209400416355,
                     0.44854146746213214, 0.17572437617787087),
    },
    "steady_wake": {
        "CL": (0.7991965499389623, 1.4465349630367694, 0.7626629513642574, -0.10326573008104849, 0.4745046433361703),
        "CD": (0.032978981288001995, 0.08565377709071247, -0.00501094250032888, 0.0019392017732183648, 0.018482115286516956),
        "Cm": (-0.020424796962032678, 0.0047067290546764255, 0.029779570816806177, 0.003810223566774156, -0.02247269576200165),
        "CL_max": 1.447052415426086,
        "strip_cl": (0.15592369803637166, 0.3835498757823672, 0.4828689499971874, 0.5152169440423191,
                     0.5240549464126605, 0.52405494641266, 0.5152169440423182, 0.4828689499971874,
                     0.38354987578236677, 0.15592369803637124),
    },
}


def _pin_values(resp) -> dict:
    """Return the pinned scalars and strip loads of one response."""
    return {
        "CL": tuple(float(resp.CL[i]) for i in _PIN_STEPS),
        "CD": tuple(float(resp.CD[i]) for i in _PIN_STEPS),
        "Cm": tuple(float(resp.Cm[i]) for i in _PIN_STEPS),
        "CL_max": float(np.max(np.abs(resp.CL))),
        "strip_cl": tuple(float(v) for v in resp.strip_cl[-1]),
    }


def _assert_pinned(name: str, resp) -> None:
    """Compare one response with its pinned values to the march tolerance.

    On the recording platform the limit is ``MARCH_RTOL``; on another platform
    it is ``PORTABLE_MARCH_RTOL`` (the bits of the march differ there).
    """
    got = _pin_values(resp)
    want = _PINS[name]
    limit = MARCH_RTOL if on_recording_platform(PINNED_PLATFORM) else PORTABLE_MARCH_RTOL
    for key in ("CL", "CD", "Cm", "strip_cl"):
        a = np.asarray(got[key])
        b = np.asarray(want[key])
        scale = max(float(np.max(np.abs(b))), 1e-12)
        rel = float(np.max(np.abs(a - b))) / scale
        print(f"{name} {key}: max relative difference {rel:.3e}")
        assert rel <= limit, f"{name} {key} changed beyond round-off: {rel:.3e}"
    rel = abs(got["CL_max"] - want["CL_max"]) / max(abs(want["CL_max"]), 1e-12)
    print(f"{name} CL_max: max relative difference {rel:.3e}")
    assert rel <= limit, f"{name} CL_max changed beyond round-off: {rel:.3e}"


@pytest.mark.parametrize("name,steady", [("moving", False), ("steady_wake", True)])
def test_time_response_study_workload_pinned(name, steady):
    """The study workload keeps its totals and strip loads to round-off."""
    resp = _td_case(steady)
    assert resp.n_steps == 120
    assert not any("fail" in note.lower() or "not converged" in note.lower() for note in resp.notes)
    _assert_pinned(name, resp)


def _record_real_wake(n_steps: int = 40) -> dict:
    """Run a short march and return one real wake call of each wake path."""
    captured: dict = {}
    orig_v = td._wake_velocity_at
    orig_n = td._wake_normal_rhs

    def rec_v(P, wake_corners, wake_gamma, n_active, rc_wake, *, ground, backend, core_cache=None):
        if "v" not in captured and ground is None and n_active > td._WAKE_ROW_CHUNK:
            captured["v"] = {
                "P": P.copy(),
                "wake_corners": wake_corners[:n_active].copy(),
                "wake_gamma": wake_gamma[:n_active].copy(),
                "n_active": int(n_active),
                "rc_wake": np.array(rc_wake, copy=True) if np.ndim(rc_wake) else float(rc_wake),
            }
        return orig_v(P, wake_corners, wake_gamma, n_active, rc_wake,
                      ground=ground, backend=backend, core_cache=core_cache)

    def rec_n(cp, normal_bc, wake_corners, wake_gamma, n_active, rc_wake, *, ground, backend, core_cache=None):
        if "n" not in captured and ground is None and n_active > td._WAKE_ROW_CHUNK:
            captured["n"] = {
                "cp": cp.copy(),
                "normal_bc": normal_bc.copy(),
                "wake_corners": wake_corners[:n_active].copy(),
                "wake_gamma": wake_gamma[:n_active].copy(),
                "n_active": int(n_active),
                "rc_wake": np.array(rc_wake, copy=True) if np.ndim(rc_wake) else float(rc_wake),
            }
        return orig_n(cp, normal_bc, wake_corners, wake_gamma, n_active, rc_wake,
                      ground=ground, backend=backend, core_cache=core_cache)

    try:
        td._wake_velocity_at = rec_v
        td._wake_normal_rhs = rec_n
        _td_case(False, n_steps=n_steps)
    finally:
        td._wake_velocity_at = orig_v
        td._wake_normal_rhs = orig_n
    assert "v" in captured and "n" in captured
    return captured


@pytest.fixture(scope="module")
def real_wake():
    """One real wake call of each wake path, recorded from a short march."""
    return _record_real_wake()


def _ring_rc_chunk(rc, r0: int, r1: int):
    """Slice per-ring core radii [m] for ring columns *r0* to *r1*."""
    if np.ndim(rc) == 0:
        return rc
    if np.ndim(rc) == 1:
        return rc[r0:r1]
    return rc[:, r0:r1]


def _chunked_ring_sum(P, corners, gamma, rc):
    """Reference: the chunked ring-sum loop over 32 wake rows."""
    out = np.zeros((P.shape[0], 3), dtype=np.float64)
    for r0 in range(0, corners.shape[0], td._WAKE_ROW_CHUNK):
        r1 = min(corners.shape[0], r0 + td._WAKE_ROW_CHUNK)
        out += VR._ring_velocity_sum(
            P, corners[r0:r1], _ring_rc_chunk(rc, r0, r1), gamma[r0:r1], backend="numba",
        )
    return out


def _chunked_normal_sum(P, normals, corners, gamma, rc):
    """Reference: the chunked normal-influence matrix product over 32 wake rows."""
    out = np.zeros(P.shape[0], dtype=np.float64)
    for r0 in range(0, corners.shape[0], td._WAKE_ROW_CHUNK):
        r1 = min(corners.shape[0], r0 + td._WAKE_ROW_CHUNK)
        out += VR.ring_normal_influence(
            P, normals, corners[r0:r1], _ring_rc_chunk(rc, r0, r1), backend="numba",
        ) @ gamma[r0:r1]
    return out


def _real_wake_rc(data: dict, rc_mode: str, m: int) -> np.ndarray:
    """Expand the strip core of the recorded wake to one radius per ring."""
    n_rings = data["wake_corners"].shape[0] * data["wake_corners"].shape[1]
    rows = data["wake_corners"].shape[0]
    rc = np.asarray(data["rc_wake"], dtype=np.float64)
    if rc_mode == "scalar":
        return 0.01
    if rc_mode == "strip":
        if rc.ndim == 0:
            return float(rc)
        return np.tile(rc, rows) if rc.ndim == 1 else np.tile(rc, (1, rows))
    return np.random.default_rng(11).uniform(1e-3, 5e-2, (m, n_rings)) if rc_mode == "2d" else rc


@pytest.mark.parametrize("rc_mode", ["scalar", "strip", "2d"])
def test_chunked_wake_reference_rings(rc_mode, real_wake):
    """The chunked reference of the real wake equals the full ring kernels."""
    data = real_wake["v"]
    corners = data["wake_corners"].reshape(-1, 4, 3)
    gamma = data["wake_gamma"].ravel()
    rc = _real_wake_rc(data, rc_mode, data["P"].shape[0])
    got = VR._ring_velocity_sum(data["P"], corners, rc, gamma, backend="numba")
    ref = _chunked_ring_sum(data["P"], corners, gamma, rc)
    rel = float(np.max(np.abs(got - ref))) / max(float(np.max(np.abs(ref))), 1e-300)
    print(f"ring sum full against chunked ({rc_mode}): {rel:.3e}")
    assert rel <= KERNEL_RTOL


def _random_wake(m: int = 23, rows: int = 71, strips: int = 3, seed: int = 5):
    """Return random evaluation points, wake corners, strengths and normals."""
    rng = np.random.default_rng(seed)
    P = rng.normal(scale=1.5, size=(m, 3))
    base = rng.normal(scale=1.0, size=(rows, strips, 4, 3))
    corners = base + 0.1 * rng.normal(size=(rows, strips, 4, 3))
    gamma = rng.normal(size=(rows, strips))
    normals = rng.normal(size=(m, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return P, corners, gamma, normals


@pytest.mark.parametrize("rc_mode", ["scalar", "strip", "pair"])
def test_wake_velocity_at_fused_equals_chunked(rc_mode):
    """The fused all-rows wake sum equals the chunked loop on random data."""
    P, corners, gamma, _ = _random_wake()
    rows, strips = corners.shape[:2]
    m = P.shape[0]
    rng = np.random.default_rng(7)
    if rc_mode == "scalar":
        rc, rc_all = 0.013, 0.013
    elif rc_mode == "strip":
        rc = rng.uniform(1e-3, 5e-2, strips)
        rc_all = np.tile(rc, rows)
    else:
        rc = rng.uniform(1e-3, 5e-2, (m, strips))
        rc_all = np.tile(rc, (1, rows))
    got = td._wake_velocity_at(P, corners, gamma, rows, rc, ground=None, backend="numba")
    ref = _chunked_ring_sum(P, corners.reshape(-1, 4, 3), gamma.ravel(), rc_all)
    rel = float(np.max(np.abs(got - ref))) / max(float(np.max(np.abs(ref))), 1e-300)
    print(f"wake velocity fused against chunked ({rc_mode}): {rel:.3e}")
    assert rel <= KERNEL_RTOL


def test_wake_velocity_at_fused_equals_chunked_real(real_wake):
    """The fused all-rows wake sum equals the chunked loop on real wake data."""
    data = real_wake["v"]
    corners = data["wake_corners"].reshape(-1, 4, 3)
    gamma = data["wake_gamma"].ravel()
    got = td._wake_velocity_at(
        data["P"], data["wake_corners"], data["wake_gamma"], data["n_active"],
        data["rc_wake"], ground=None, backend="numba",
    )
    ref = _chunked_ring_sum(data["P"], corners, gamma, _real_wake_rc(data, "strip", data["P"].shape[0]))
    rel = float(np.max(np.abs(got - ref))) / max(float(np.max(np.abs(ref))), 1e-300)
    print(f"wake velocity fused against chunked (real): {rel:.3e}")
    assert rel <= KERNEL_RTOL


@pytest.mark.parametrize("rc_mode", ["scalar", "strip", "pair"])
def test_full_row_ring_velocity_sum_matches_numpy_reference(rc_mode):
    """The full-row Numba ring velocity sum agrees with the numpy reference to round-off."""
    P, corners, gamma, _ = _random_wake()
    rows, strips = corners.shape[:2]
    m = P.shape[0]
    flat = corners.reshape(-1, 4, 3)
    g = gamma.ravel()
    rng = np.random.default_rng(19)
    if rc_mode == "scalar":
        rc = rc_all = 0.014
    elif rc_mode == "strip":
        rc = rng.uniform(1e-3, 5e-2, strips)
        rc_all = np.tile(rc, rows)
    else:
        rc = rng.uniform(1e-3, 5e-2, (m, strips))
        rc_all = np.tile(rc, (1, rows))
    got = VR._ring_velocity_sum(P, flat, rc_all, g, backend="numba")
    ref = VR._ring_velocity_sum(P, flat, rc_all, g, backend="numpy")
    rel = float(np.max(np.abs(got - ref))) / max(float(np.max(np.abs(ref))), 1e-300)
    print(f"full-row ring velocity sum against numpy ({rc_mode}): {rel:.3e}")
    assert rel <= KERNEL_RTOL


def test_full_row_bent_ring_velocity_sum_matches_numpy_reference():
    """The full-row Numba bent-ring sum agrees with the numpy reference to round-off."""
    P, corners, gamma, _ = _random_wake()
    flat = corners.reshape(-1, 4, 3)
    g = gamma.ravel()
    n = flat.shape[0]
    rng = np.random.default_rng(23)
    side_nodes = rng.normal(size=(n, 2, 2, 3))
    side_counts = np.full((n, 2), 2, dtype=np.int64)
    rc = rng.uniform(1e-3, 5e-2, n)
    got = VR._ring_velocity_sum(
        P, flat, rc, g, side_nodes=side_nodes, side_counts=side_counts, backend="numba")
    ref = VR._ring_velocity_sum(
        P, flat, rc, g, side_nodes=side_nodes, side_counts=side_counts, backend="numpy")
    rel = float(np.max(np.abs(got - ref))) / max(float(np.max(np.abs(ref))), 1e-300)
    print(f"full-row bent ring velocity sum against numpy: {rel:.3e}")
    assert rel <= KERNEL_RTOL


def test_wake_velocity_calls_one_kernel_in_free_air(monkeypatch, real_wake):
    """Free air Numba makes one wake ring call; ground and numpy keep the chunks."""
    data = real_wake["v"]
    calls = {"ring": 0}
    orig = td._ring_velocity_sum

    def count(*args, **kwargs):
        calls["ring"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(td, "_ring_velocity_sum", count)
    ground = GroundPlane(normal=np.array([0.0, 0.0, 1.0]), offset=-1.0)
    m = data["P"].shape[0]
    n_points = len(range(0, m, td._LOAD_POINT_CHUNK))
    n_chunks = len(range(0, data["n_active"], td._WAKE_ROW_CHUNK))

    def run(ground_plane, backend):
        calls["ring"] = 0
        td._wake_velocity_at(
            data["P"], data["wake_corners"], data["wake_gamma"], data["n_active"],
            data["rc_wake"], ground=ground_plane, backend=backend,
        )
        return calls["ring"]

    assert run(None, "numba") == n_points
    assert run(ground, "numba") == n_points * n_chunks
    assert run(None, "numpy") == n_points * n_chunks


@pytest.mark.parametrize("rc_mode", ["scalar", "strip", "pair"])
def test_fused_normal_sum_matches_influence(rc_mode):
    """The fused normal sum equals the influence matrix product on random data."""
    P, corners, gamma, normals = _random_wake()
    rows, strips = corners.shape[:2]
    m = P.shape[0]
    flat = corners.reshape(-1, 4, 3)
    g = gamma.ravel()
    rng = np.random.default_rng(13)
    if rc_mode == "scalar":
        rc, rc_all = 0.012, 0.012
    elif rc_mode == "strip":
        rc = rng.uniform(1e-3, 5e-2, strips)
        rc_all = np.tile(rc, rows)
    else:
        rc = rng.uniform(1e-3, 5e-2, (m, strips))
        rc_all = np.tile(rc, (1, rows))
    prepared = td._WakeCoreCache(strips, "numba").get(rc, rows, 0, m)
    got = td._fused_normal_sum(P, normals, flat, g, prepared)
    ref = VR.ring_normal_influence(P, normals, flat, rc_all, backend="numba") @ g
    rel = float(np.max(np.abs(got - ref))) / max(float(np.max(np.abs(ref))), 1e-300)
    print(f"fused normal sum against influence ({rc_mode}): {rel:.3e}")
    assert rel <= KERNEL_RTOL


@pytest.mark.parametrize("rc_mode", ["scalar", "strip", "pair"])
def test_ring_normal_sum_kernel_matches_numpy_reference(rc_mode):
    """The fused normal-sum Numba kernel agrees with the numpy reference to round-off."""
    P, corners, gamma, normals = _random_wake()
    rows, strips = corners.shape[:2]
    m = P.shape[0]
    flat = corners.reshape(-1, 4, 3)
    g = gamma.ravel()
    rng = np.random.default_rng(13)
    if rc_mode == "scalar":
        rc, rc_all = 0.012, 0.012
    elif rc_mode == "strip":
        rc = rng.uniform(1e-3, 5e-2, strips)
        rc_all = np.tile(rc, rows)
    else:
        rc = rng.uniform(1e-3, 5e-2, (m, strips))
        rc_all = np.tile(rc, (1, rows))
    prepared = td._WakeCoreCache(strips, "numba").get(rc, rows, 0, m)
    got = td._fused_normal_sum(P, normals, flat, g, prepared)
    ref = VR.ring_normal_influence(P, normals, flat, rc_all, backend="numpy") @ g
    rel = float(np.max(np.abs(got - ref))) / max(float(np.max(np.abs(ref))), 1e-300)
    print(f"ring normal sum kernel against numpy ({rc_mode}): {rel:.3e}")
    assert rel <= KERNEL_RTOL


def test_fused_normal_sum_matches_numpy_reference_real(real_wake):
    """The fused normal sum agrees with the numpy reference on real wake data to round-off."""
    data = real_wake["n"]
    rows, strips = data["wake_corners"].shape[:2]
    flat = data["wake_corners"].reshape(-1, 4, 3)
    g = data["wake_gamma"].ravel()
    prepared = td._WakeCoreCache(strips, "numba").get(data["rc_wake"], rows, 0, data["cp"].shape[0])
    got = td._fused_normal_sum(data["cp"], data["normal_bc"], flat, g, prepared)
    rc = np.asarray(data["rc_wake"], dtype=np.float64)
    rc_all = 0.01 if rc.ndim == 0 else (np.tile(rc, rows) if rc.ndim == 1 else np.tile(rc, (1, rows)))
    ref = VR.ring_normal_influence(data["cp"], data["normal_bc"], flat, rc_all, backend="numpy") @ g
    rel = float(np.max(np.abs(got - ref))) / max(float(np.max(np.abs(ref))), 1e-300)
    print(f"ring normal sum kernel against numpy (real): {rel:.3e}")
    assert rel <= KERNEL_RTOL


def test_fused_normal_sum_matches_influence_real(real_wake):
    """The fused normal sum equals the influence matrix product on real wake data."""
    data = real_wake["n"]
    rows, strips = data["wake_corners"].shape[:2]
    flat = data["wake_corners"].reshape(-1, 4, 3)
    g = data["wake_gamma"].ravel()
    prepared = td._WakeCoreCache(strips, "numba").get(data["rc_wake"], rows, 0, data["cp"].shape[0])
    got = td._fused_normal_sum(data["cp"], data["normal_bc"], flat, g, prepared)
    rc = np.asarray(data["rc_wake"], dtype=np.float64)
    rc_all = 0.01 if rc.ndim == 0 else (np.tile(rc, rows) if rc.ndim == 1 else np.tile(rc, (1, rows)))
    ref = _chunked_normal_sum(data["cp"], data["normal_bc"], flat, g, rc_all)
    rel = float(np.max(np.abs(got - ref))) / max(float(np.max(np.abs(ref))), 1e-300)
    print(f"fused normal sum against chunked (real): {rel:.3e}")
    assert rel <= KERNEL_RTOL


def test_wake_normal_calls_one_kernel_in_free_air(monkeypatch, real_wake):
    """Free air Numba makes one fused normal call; ground and numpy keep the chunks."""
    data = real_wake["n"]
    calls = {"matrix": 0, "fused": 0}
    orig_matrix = td.ring_normal_influence
    orig_fused = td._fused_normal_sum

    def count_matrix(*args, **kwargs):
        calls["matrix"] += 1
        return orig_matrix(*args, **kwargs)

    def count_fused(*args, **kwargs):
        calls["fused"] += 1
        return orig_fused(*args, **kwargs)

    monkeypatch.setattr(td, "ring_normal_influence", count_matrix)
    monkeypatch.setattr(td, "_fused_normal_sum", count_fused)
    ground = GroundPlane(normal=np.array([0.0, 0.0, 1.0]), offset=-1.0)
    n_chunks = len(range(0, data["n_active"], td._WAKE_ROW_CHUNK))
    args = (data["cp"], data["normal_bc"], data["wake_corners"], data["wake_gamma"], data["n_active"], data["rc_wake"])

    def run(ground_plane, backend):
        calls.update(matrix=0, fused=0)
        td._wake_normal_rhs(*args, ground=ground_plane, backend=backend)
        return dict(calls)

    assert run(None, "numba") == {"matrix": 0, "fused": 1}
    assert run(ground, "numba") == {"matrix": n_chunks, "fused": 0}
    assert run(None, "numpy") == {"matrix": n_chunks, "fused": 0}

