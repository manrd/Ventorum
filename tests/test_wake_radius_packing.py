# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Keep all stored CPU histories unchanged when wake cores are reused."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import fields, is_dataclass

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero import vortex, vortex_ring_numba
from ventorum.aero import vortex_ring as vr
from ventorum.geometry import lattice_cache
from ventorum.unsteady import timedomain as td


@pytest.fixture(params=["numpy", "numba"])
def backend(request):
    old = vortex._kernel_backend
    vortex.set_kernel_backend(request.param)
    try:
        yield request.param
    finally:
        vortex.set_kernel_backend(old)


def _aircraft():
    wing = vt.LiftingSurface(
        name="wing", semi_span=2.0, n_panels=4,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0),
                  vt.WingSection(y_frac=1.0, chord=0.8)],
        controls=[vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0,
                                    hinge_x_c=0.5, deflection=0.0)],
    )
    tail = vt.LiftingSurface(
        name="tail", semi_span=0.7, n_panels=4,
        position=np.array([1.8, 0.0, 0.15]),
        sections=[vt.WingSection(y_frac=0.0, chord=0.5),
                  vt.WingSection(y_frac=1.0, chord=0.4)],
    )
    ac = vt.Aircraft(surfaces=[wing, tail], ref_point=np.array([0.2, 0.0, 0.0]))
    ac.compute_reference_values()
    return ac


def _case(kind, ground, initial_wake):
    # The steady base record retains lattice caches. Start each case with the
    # same empty cache so the stored arrays do not depend on test order.
    lattice_cache.clear()
    ac = _aircraft()
    settings = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=2,
                                 proportional_panels=False, panel_backend="numpy")
    cond = vt.FlightCondition(V_inf=20.0, alpha=0.04, h=0.8 if ground else None)
    kw = dict(n_steps=5, dt=0.015, store="strengths", initial_wake=initial_wake,
              gust=vt.one_minus_cosine(amplitude=0.3, length=2.0, direction="vertical"),
              controls={"flap": np.linspace(0.0, 0.01, 6)})
    if initial_wake == "steady":
        kw["initial_wake_length"] = 0.9
    if kind == "time":
        return vt.time_response(ac, cond, settings,
                                motion={"pitch": np.linspace(0.0, 0.004, 6)}, **kw)
    return vt.free_flight(ac, cond, settings, mass=400.0,
                          inertia=np.diag([80.0, 120.0, 180.0]), dofs=("z", "pitch"),
                          initial_state={"pitch_dot": 0.002, "z_dot": -0.01}, **kw)


def _stored_arrays(value, path=""):
    if isinstance(value, np.ndarray):
        yield path, value
    elif is_dataclass(value):
        for item in fields(value):
            yield from _stored_arrays(getattr(value, item.name), f"{path}.{item.name}")
    elif isinstance(value, dict):
        for key in sorted(value, key=repr):
            yield from _stored_arrays(value[key], f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _stored_arrays(item, f"{path}.{index}")


def _checksum(result):
    digest = hashlib.sha256()
    count = 0
    for path, arr in _stored_arrays(result):
        digest.update(f"{path}:{arr.dtype.str}:{arr.shape}:".encode())
        digest.update(arr.tobytes(order="C"))
        count += 1
    return count, digest.hexdigest()


# Generated from the solver before the wake-radius cache (numpy entries) and after the
# fused wake-velocity sum (numba entries: the fused kernel sums in another order, so its
# bits differ at round-off from the tensor path; tests/test_fused_wake_velocity.py checks
# that agreement). Each digest includes every stored array, its field path, dtype and
# shape, including nested records and control histories.
_REFERENCE = {
    ('numpy', 'time', False, 'impulsive'):
        (199, '44c69343c2f50a07a97b3d00788c41e3ce15c357b714515feb0b3a968b96bbb6'),
    ('numpy', 'time', False, 'steady'):
        (199, 'af25e2568c7eaceeb5f80263ea572a695ee055cb74dfdf2a771abd78e92e378b'),
    ('numpy', 'time', True, 'impulsive'):
        (200, 'f000ed772c52c23e5cdea53fb583a9cdd564aeadfbb98fa6eef41908ef4bcec9'),
    ('numpy', 'time', True, 'steady'):
        (200, '5e45b5735f14025f43c7ef54caa1eebd448b08dff85094416d885a435258b003'),
    ('numpy', 'free', False, 'impulsive'):
        (222, '21884ef4b3e0575047c4bbaf3c7d70407e14fcb41553950d63582b1a387cd8f9'),
    ('numpy', 'free', False, 'steady'):
        (222, '68276a86e36647661de4ed8d10f277660a37e33ceaa91efd078e46d352bb2c40'),
    ('numpy', 'free', True, 'impulsive'):
        (223, '1989b497cc85e3e712d9bba8e2954950318a409c3a30562ddbb28737e18595de'),
    ('numpy', 'free', True, 'steady'):
        (223, '48229989b270dd585c250a90326afd7748e85dad50979b527270c3ccd97f80b4'),
    ('numba', 'time', False, 'impulsive'):
        (199, '2238b5d453516bdf617e4e4da26ea5c7650951e89a71ee9f8e0bf813cbad979f'),
    ('numba', 'time', False, 'steady'):
        (199, 'aa14019b1643552216238f301b859ee89d4c0ff2d5043a49b9d1f2be77cfff61'),
    ('numba', 'time', True, 'impulsive'):
        (200, '086ed07c696534d2f44de50048dfc8f975e44bd48de853666b7793abe3fc5263'),
    ('numba', 'time', True, 'steady'):
        (200, '08d1afa7c08b229512e9eaea07f92715f1ae1bfbc37ba70f677f0cf1d759e925'),
    ('numba', 'free', False, 'impulsive'):
        (222, 'bcc87312b17bc1e5bd9d2cbd5e25228101a3cb21084430112f0a1bd232ef2eb2'),
    ('numba', 'free', False, 'steady'):
        (222, '600168f9a7556d4367de4f683c0cafc1600cd5bc3c652216218136f2d26b4dc2'),
    ('numba', 'free', True, 'impulsive'):
        (223, 'a49832bac7d9569c2d7b59e555dcf1259291d8336ca31191c38a929a9f4b647d'),
    ('numba', 'free', True, 'steady'):
        (223, 'affb7839ec29cdef81dff6d85372573df0d00c6293e22f0596bb3472276df4d7'),
}


@pytest.mark.parametrize("kind", ["time", "free"])
@pytest.mark.parametrize("ground", [False, True])
@pytest.mark.parametrize("initial_wake", ["impulsive", "steady"])
def test_stored_histories_match_original_bits(backend, kind, ground, initial_wake):
    result = _case(kind, ground, initial_wake)
    assert _checksum(result) == _REFERENCE[backend, kind, ground, initial_wake]


def test_wake_packing_once_per_block(backend, monkeypatch):
    """Repeated coupling calls reuse each wake block, including ground images."""
    monkeypatch.setattr(td, "_WAKE_ROW_CHUNK", 2)
    monkeypatch.setattr(td, "_LOAD_POINT_CHUNK", 64)
    active = []
    tiled = Counter()
    packed = Counter()
    original_tile = td._tile_wake_rc
    original_pack = vortex_ring_numba.pack_rc2

    def count_tile(rc, n_chunk):
        arr = np.asarray(rc)
        tiled[arr.shape, arr.ctypes.data, n_chunk] += 1
        return original_tile(rc, n_chunk)

    def count_pack(rc, m, n):
        if active:
            packed[id(rc), m, n] += 1
        return original_pack(rc, m, n)

    def track(fn):
        def wrapped(*args, **kwargs):
            active.append(True)
            try:
                return fn(*args, **kwargs)
            finally:
                active.pop()
        return wrapped

    monkeypatch.setattr(td, "_tile_wake_rc", count_tile)
    monkeypatch.setattr(vortex_ring_numba, "pack_rc2", count_pack)
    monkeypatch.setattr(td, "_wake_normal_rhs", track(td._wake_normal_rhs))
    monkeypatch.setattr(td, "_wake_velocity_at", track(td._wake_velocity_at))
    result = _case("free", True, "steady")
    print(f"{backend}: tile calls={sum(tiled.values())}, blocks={len(tiled)}, "
          f"max repeats={max(tiled.values())}; wake pack calls={sum(packed.values())}")
    assert np.any(result.subiterations[1:] > 1)
    assert tiled
    assert max(tiled.values()) == 1, (sum(tiled.values()), len(tiled), max(tiled.values()))
    if backend == "numba":
        assert packed
        assert max(packed.values()) == 1, (sum(packed.values()), len(packed), max(packed.values()))
    else:
        assert not packed


@pytest.mark.parametrize("mode", ["scalar", "strip", "pair"])
def test_prepared_core_matches_regular_ring_calls(backend, mode, monkeypatch):
    """Prepared cores preserve each backend's bits for both ring operations."""
    rng = np.random.default_rng(12)
    points = rng.normal(size=(9, 3))
    normals = rng.normal(size=(9, 3))
    corners = rng.normal(size=(6, 4, 3))
    rc = {"scalar": 0.015, "strip": np.linspace(0.01, 0.03, 6),
          "pair": rng.uniform(0.01, 0.03, (9, 6))}[mode]
    expected_v = vr.ring_velocity(points, corners, rc)
    expected_a = vr.ring_normal_influence(points, normals, corners, rc)
    prepared = vr._PreparedRingCore(rc, 9, 6, backend=backend)

    def no_pack(*args, **kwargs):
        pytest.fail("A prepared core must not be packed again.")

    monkeypatch.setattr(vortex_ring_numba, "pack_rc2", no_pack)
    np.testing.assert_array_equal(vr.ring_velocity(points, corners, prepared), expected_v)
    np.testing.assert_array_equal(vr.ring_normal_influence(points, normals, corners, prepared), expected_a)


@pytest.mark.parametrize("kind", ["time", "free"])
def test_march_releases_core_cache(backend, kind, monkeypatch):
    """Each march owns its cache and clears it through the existing cleanup."""
    released = []
    original = td._TimeDomainStepper.release_gpu

    def release(stepper):
        cache = stepper._wake_core_cache
        assert cache._blocks
        value = original(stepper)
        assert not cache._blocks
        released.append(cache)
        return value

    monkeypatch.setattr(td._TimeDomainStepper, "release_gpu", release)
    first = _checksum(_case(kind, True, "steady"))
    second = _checksum(_case(kind, True, "steady"))
    assert first == second
    assert len(released) == 2
    assert released[0] is not released[1]


def test_control_rebuild_reuses_or_invalidates_cores(backend):
    """Equal load rows reuse cores; changed rows discard the old blocks."""
    cache = td._WakeCoreCache(3, backend)
    rc = np.arange(12, dtype=float).reshape(4, 3) * 0.001
    first = cache.get(rc, 2, 0, 4)
    equal = cache.reuse(rc, rc.copy())
    assert equal is rc
    assert cache.get(equal, 2, 0, 4) is first
    changed = rc.copy()
    changed[0, 0] += 0.002
    assert cache.reuse(rc, changed) is changed
    assert not cache._blocks
    assert cache.get(changed, 2, 0, 4) is not first
    assert len(cache._blocks) == 1


