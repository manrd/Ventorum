# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity and inertness tests for the optional Tenuon CPU kernel backend."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero import vortex as V
from ventorum.aero import vortex_numba as vnb
from ventorum.aero.system import UnknownMap, build_sources, make_ground_plane, panel_targets
from ventorum.geometry.lattice import build_lattice
from ventorum.utils import tenuon as tp
from ventorum.utils import tenuon_parity as tup

_EPS = float(np.finfo(np.float64).eps)


def _roundoff(ref, factor: float = 512.0) -> float:
    """Return a round-off absolute bound derived from the largest reference value."""
    ref = np.asarray(ref, dtype=np.float64)
    scale = float(np.max(np.abs(ref))) if ref.size else 0.0
    return factor * _EPS * scale


def _assert_roundoff(new, ref, factor: float = 512.0) -> None:
    """Assert that two arrays agree to round-off."""
    new = np.asarray(new)
    ref = np.asarray(ref)
    assert new.shape == ref.shape
    scale = float(np.max(np.abs(ref))) if ref.size else 0.0
    bound = factor * _EPS * scale
    diff = float(np.max(np.abs(new - ref))) if ref.size else 0.0
    assert diff <= bound, f"max |new - ref| = {diff:.3e} > {bound:.3e}"


def _require_tenuon() -> None:
    """Skip the test with a reason when the optional Tenuon package is unavailable."""
    result = tp.probe()
    if not result.ok:
        detail = result.error or ", ".join(result.missing) or "unknown reason"
        pytest.skip(f"Tenuon is not available: {detail}")


@pytest.fixture
def fresh_probe():
    """Reset the cached probe result before and after a test."""
    tp.reset()
    yield
    tp.reset()


def test_tenuon_extra_is_bounded_and_documented():
    """The optional extra pins a bounded Tenuon version and the installation page explains it."""
    import tomllib

    root = Path(__file__).resolve().parents[1]
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["optional-dependencies"]["tenuon"] == ["tenuon>=0.7.0,<1.0"]
    text = (root / "docs" / "user" / "installation.md").read_text(encoding="utf-8").lower()
    assert "tenuon>=0.7.0,<1.0" in text and "experimental" in text


def test_unsteady_backend_docstrings_name_tenuon():
    """The panel and ring backend docstrings list the Tenuon backend."""
    from ventorum.core.datatypes import SolverSettings
    from ventorum.panel3d.unsteady import _PanelStepper
    from ventorum.unsteady import flight, freeflight, response, timedomain

    docs = (
        SolverSettings.__doc__,
        _PanelStepper.from_aircraft.__doc__,
        flight.free_flight.__doc__,
        flight.free_flight_batch.__doc__,
        response.time_response.__doc__,
        response.time_response_batch.__doc__,
        response.indicial_response.__doc__,
        timedomain._ring_velocity_sum_pair.__doc__,
        timedomain._solve_time_rings.__doc__,
        freeflight._solve_free_flight.__doc__,
    )
    for doc in docs:
        assert doc is not None and "tenuon" in doc.lower()


def test_capability_probe_reports_the_installed_build(fresh_probe):
    """Probe passes on the installed Tenuon, reports its version and backends and a key."""
    _require_tenuon()
    result = tp.probe(refresh=True)
    assert result.ok
    assert result.version
    assert result.missing == ()
    assert result.error is None
    assert "cpu" in result.backends
    assert result.capability_key
    assert "cpu_has_avx2" in result.capabilities
    assert tp.available()
    assert tp.load().__version__ == result.version


def test_capability_probe_fails_on_missing_function_or_keyword(fresh_probe, monkeypatch):
    """A build that lacks one operator or one keyword is refused and names the gap."""
    _require_tenuon()
    import tenuon

    # Copy the public attributes of the real module into a namespace.
    ops_attrs = {name: getattr(tenuon.ops, name) for name in dir(tenuon.ops) if not name.startswith("__")}
    fake_ops = SimpleNamespace(**ops_attrs)
    delattr(fake_ops, "linear_residual_check")
    fake = SimpleNamespace(
        __version__=tenuon.__version__,
        ops=fake_ops,
        _tenuon=tenuon._tenuon,
        available_backends=tenuon.available_backends,
        cpu_has_avx2=tenuon.cpu_has_avx2,
        cpu_has_avx512=tenuon.cpu_has_avx512,
        cuda_compiled=tenuon.cuda_compiled,
        cusolver_compiled=tenuon.cusolver_compiled,
    )
    monkeypatch.setitem(sys.modules, "tenuon", fake)
    result = tp.probe(refresh=True)
    assert not result.ok
    assert any("linear_residual_check" in item and "missing" in item for item in result.missing)

    # A function without one required keyword fails the signature check.
    def _eval_without_rays(
        targets, vertices, *, ray_dir=None, strength=None, rc2=0.0, src_group=None,
        target_group=None, target_rc2=None, use_cross_group=False, include_segments=True,
        regularization="finite_scully",
    ):
        return None

    fake_ops2 = SimpleNamespace(**ops_attrs)
    fake_ops2.biot_savart_open_polyline_eval = _eval_without_rays
    fake2 = SimpleNamespace(**{**vars(fake), "ops": fake_ops2})
    monkeypatch.setitem(sys.modules, "tenuon", fake2)
    result2 = tp.probe(refresh=True)
    assert not result2.ok
    assert any("biot_savart_open_polyline_eval" in item and "include_rays" in item for item in result2.missing)
    assert result2.capability_key != result.capability_key


def test_capability_probe_handles_hidden_and_broken_tenuon(fresh_probe, monkeypatch):
    """A hidden package or a broken binary reports unavailable and never raises."""
    monkeypatch.setitem(sys.modules, "tenuon", None)
    result = tp.probe(refresh=True)
    assert not result.ok
    assert result.error is not None and ("ImportError" in result.error or "ModuleNotFoundError" in result.error)
    assert result.missing == ()
    assert not tp.available()
    with pytest.raises(RuntimeError, match="not available"):
        tp.require()
    assert tp.ops() is None
    assert tp.core() is None

    monkeypatch.delitem(sys.modules, "tenuon")
    monkeypatch.setattr(tp, "_import_tenuon", lambda: (_ for _ in ()).throw(OSError("DLL load failed")))
    result = tp.probe(refresh=True)
    assert not result.ok
    assert result.error is not None and "OSError" in result.error


def test_import_does_not_load_tenuon():
    """Importing Ventorum and its kernel modules must not import Tenuon."""
    code = (
        "import sys, ventorum, ventorum.aero.vortex, ventorum.aero.vortex_ring, "
        "ventorum.bodies.aerodynamics, ventorum.panel2d.solver, ventorum.panel2d.vii, "
        "ventorum.panel2d.coupling, ventorum.panel3d.solver, ventorum.hardware.tuner, "
        "ventorum.utils.tenuon; print('tenuon' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


@pytest.mark.parametrize("target", ["panel2d", "bodies"])
def test_first_ordinary_call_does_not_load_tenuon(tmp_path, target):
    """With Tenuon installed and not selected, a first panel2d or bodies call does not import it."""
    _require_tenuon()
    env = os.environ.copy()
    env.pop("VENTORUM_KERNEL", None)
    env["VENTORUM_CONFIG_DIR"] = str(tmp_path)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    if target == "panel2d":
        code = (
            "import sys; from ventorum.airfoil import airfoil; "
            "from ventorum.panel2d.solver import solve_inviscid; "
            "solve_inviscid(airfoil('2412', n_points=41), [0.0]); "
            "print('LOADED', 'tenuon' in sys.modules)"
        )
    else:
        code = (
            "import sys, numpy as np; from ventorum.bodies import aerodynamics as ba; "
            "t = np.array([[0.0, 0.0, 2.0], [0.5, 0.1, 1.5]]); "
            "p = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]); "
            "ba.line_velocity(t, p, np.array([1.0, 1.0]), np.zeros((2, 3))); "
            "print('LOADED', 'tenuon' in sys.modules)"
        )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    lines = [line.strip() for line in out.stdout.splitlines() if line.startswith("LOADED")]
    assert lines == ["LOADED False"], out.stdout


@pytest.fixture
def restore_kernel_backend():
    """Restore the forced vortex kernel backend after a test."""
    old = V._kernel_backend
    yield
    V._kernel_backend = old


def _wing_and_tail(n_panels: int = 4) -> vt.Aircraft:
    wing = vt.LiftingSurface(
        name="wing",
        semi_span=4.0,
        n_panels=n_panels,
        dihedral=np.radians(5.0),
        sections=[
            vt.WingSection(y_frac=0.0, chord=1.2),
            vt.WingSection(y_frac=1.0, chord=0.6),
        ],
    )
    tail = vt.LiftingSurface(
        name="tail",
        semi_span=1.2,
        n_panels=n_panels,
        position=np.array([3.5, 0.0, 0.2]),
        sections=[
            vt.WingSection(y_frac=0.0, chord=0.5),
            vt.WingSection(y_frac=1.0, chord=0.4),
        ],
    )
    return vt.Aircraft(surfaces=[wing, tail])


def _synthetic_horsehoes(with_kink=True, with_chain=False, with_group=True):
    """Return random horseshoes with optional leg nodes, chains and core groups."""
    rng = np.random.default_rng(20261221)
    m, n = 10, 6
    P = rng.uniform(-1.0, 4.0, size=(m, 3))
    N = rng.normal(size=(m, 3))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    a = np.column_stack((np.zeros(n), np.linspace(-2.0, 2.0, n), np.zeros(n)))
    b = a + np.array([0.0, 0.4, 0.05])
    a_te = a + np.array([1.0, 0.0, -0.02])
    b_te = b + np.array([1.0, 0.0, -0.02])
    a_kink = 0.5 * (a + a_te) + np.array([0.0, 0.0, 0.08]) if with_kink else None
    b_kink = 0.5 * (b + b_te) + np.array([0.0, 0.0, -0.05]) if with_kink else None
    leg_next = None
    if with_chain:
        leg_next = np.zeros(n, dtype=bool)
        leg_next[0] = True
        leg_next[1] = True
        leg_next[4] = True
    d = np.tile(np.array([1.0, 0.0, 0.05]), (n, 1))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rc = rng.uniform(0.01, 0.05, size=n)
    col = np.arange(n, dtype=np.int64)
    sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    group = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64) if with_group else None
    hs = V.HorseshoeSet(
        a=a, b=b, a_te=a_te, b_te=b_te, wake_dir=d, rc=rc, sign=sign, column=col,
        group=group, a_kink=a_kink, b_kink=b_kink, leg_next=leg_next,
    )
    tg = (
        V.Targets(group=np.array([0, 1] * (m // 2), dtype=np.int64), rc=np.full(m, 0.03))
        if with_group else None
    )
    gamma = rng.normal(size=n)
    return P, N, hs, tg, gamma


def _numpy_kernel_parts(P, N, hs, tg, gamma):
    """Return numpy reference (fixed velocity, wake velocity, fixed normal, wake normal) weighted/folded."""
    rc = V._core(hs, tg)
    fixed = V._fixed_block(P, hs, tg)
    wake = (V.ray_velocity(P, hs.b_te, hs.wake_dir, rc)
            - V.ray_velocity(P, hs.a_te, hs.wake_dir, rc))
    g_src = gamma[hs.column] * hs.sign
    vel_fixed = np.einsum("mnk,n->mk", fixed, g_src)
    vel_wake = np.einsum("mnk,n->mk", wake, g_src)
    n_fixed = V._fold_columns(np.einsum("mnk,mk->mn", fixed, N) * hs.sign[None, :], hs.column, hs.n)
    n_wake = V._fold_columns(np.einsum("mnk,mk->mn", wake, N) * hs.sign[None, :], hs.column, hs.n)
    return fixed, wake, vel_fixed, vel_wake, n_fixed, n_wake


@pytest.mark.parametrize("with_ground", [False, True])
def test_tenuon_vortex_kernels_equal_numpy(fresh_probe, restore_kernel_backend, with_ground):
    """Velocity tensor, influence matrix and induced velocity at the public API equal numpy."""
    _require_tenuon()
    ac = _wing_and_tail()
    lat = build_lattice(ac, vt.SolverSettings(n_panels=4, n_chord=2), collocation="vlm")
    n = lat.n_panels
    ground = (
        make_ground_plane(lat, 0.8, np.radians(4.0), 0.0, np.radians(2.0), height_ref="min")
        if with_ground else None
    )
    src = build_sources(lat, np.array([1.0, 0.0, 0.05]), UnknownMap(np.arange(n), np.arange(n), False), ground)
    tg = panel_targets(lat, np.arange(n))
    gamma = np.linspace(0.5, 2.0, n)

    out = {}
    for backend in ("numpy", "tenuon"):
        V.set_kernel_backend(backend)
        out[backend] = (
            V.horseshoe_velocity_tensor(lat.cp, src, tg),
            V.influence_matrix(lat.cp, lat.normal_bc, src, n, tg),
            V.induced_velocity(lat.force_points, src, gamma, tg),
        )
    for ref, new in zip(out["numpy"], out["tenuon"]):
        _assert_roundoff(new, ref)


@pytest.mark.parametrize("with_kink,with_chain", [(False, False), (True, False), (False, True), (True, True)])
def test_tenuon_vortex_kernel_parts_kinks_and_chains(fresh_probe, restore_kernel_backend, with_kink, with_chain):
    """Direct kernel calls with leg nodes, chains and cross-group cores equal the numpy reference."""
    _require_tenuon()
    m = 10
    n = 6
    P, N, hs, tg, gamma = _synthetic_horsehoes(with_kink=with_kink, with_chain=with_chain)
    fixed, wake, vel_fixed, vel_wake, n_fixed, n_wake = _numpy_kernel_parts(P, N, hs, tg, gamma)
    a, b, a_te, b_te, d, rc2, grp, sign = vnb.pack_sources(hs)
    tg_group, tg_rc2, use_tg = vnb.pack_targets(m, hs, tg)
    kin = vnb.pack_kinks(hs)
    g_src = gamma[hs.column] * hs.sign
    col = np.ascontiguousarray(hs.column, dtype=np.int64)
    for parts, ref_v, ref_n in (
        (0, vel_fixed + vel_wake, n_fixed + n_wake),
        (1, vel_fixed, n_fixed),
        (2, vel_wake, n_wake),
    ):
        args_i = (P, a, b, a_te, b_te, d, rc2, grp, g_src, tg_group, tg_rc2, use_tg)
        new_i = V._kernel_call("induced_velocity_kernel", "tenuon", args_i, parts, kin)
        _assert_roundoff(new_i, ref_v, factor=1024.0)
        args_m = (P, N, a, b, a_te, b_te, d, rc2, grp, sign, col, n, tg_group, tg_rc2, use_tg)
        new_m = V._kernel_call("normal_influence_kernel", "tenuon", args_m, parts, kin)
        _assert_roundoff(new_m, ref_n, factor=1024.0)
    # Velocity tensor kernel, weighted by the source sign.
    for parts, ref in ((0, fixed + wake), (1, fixed), (2, wake)):
        args_t = (P, a, b, a_te, b_te, d, rc2, grp, sign, tg_group, tg_rc2, use_tg)
        new_t = V._kernel_call("velocity_tensor_kernel", "tenuon", args_t, parts, kin)
        _assert_roundoff(new_t, ref * hs.sign[None, :, None], factor=1024.0)


def test_tenuon_trefftz_equals_numpy(fresh_probe, restore_kernel_backend):
    """Trefftz-plane normal wash equals the numpy reference, with and without target cores."""
    _require_tenuon()
    rng = np.random.default_rng(7)
    m, n = 24, 20
    q = rng.normal(size=(m, 3))
    qn = rng.normal(size=(m, 3))
    p = rng.normal(size=(n, 3))
    g = rng.normal(size=n)
    d = np.array([1.0, 0.0, 0.0])
    rc = rng.uniform(0.0, 0.1, size=n)
    group = (np.arange(n) % 2).astype(np.int64)
    tg = V.Targets(group=(np.arange(m) % 2).astype(np.int64), rc=np.full(m, 0.02))
    V.set_kernel_backend("numpy")
    ref = V.trefftz_normalwash(q, qn, p, g, d, rc)
    ref_tg = V.trefftz_normalwash(q, qn, p, g, d, rc, group=group, targets=tg)
    V.set_kernel_backend("tenuon")
    _assert_roundoff(V.trefftz_normalwash(q, qn, p, g, d, rc), ref)
    _assert_roundoff(V.trefftz_normalwash(q, qn, p, g, d, rc, group=group, targets=tg), ref_tg)


@pytest.mark.parametrize("solver_type", ["vlm", "linear", "nonlinear"])
def test_tenuon_full_analyze_and_sweep_parity(fresh_probe, restore_kernel_backend, solver_type):
    """Full VLM, linear LLT and nonlinear LLT parities and dispatch records; sweeps use the same backend."""
    _require_tenuon()
    ac = _wing_and_tail()
    n_chord = 1 if solver_type == "nonlinear" else 2
    st = vt.SolverSettings(solver_type=solver_type, n_panels=4, n_chord=n_chord)
    alphas = np.array([-2.0, 4.0, 8.0])

    V.set_kernel_backend("numpy")
    ref = vt.analyze(ac, alpha_deg=4.0, settings=st)
    V.set_kernel_backend("tenuon")
    res = vt.analyze(ac, alpha_deg=4.0, settings=st)
    assert all(v == "tenuon" for v in res.details["dispatch"]["backends"].values())
    for name in ("CL", "CDi", "Cm"):
        assert getattr(res.totals, name) == pytest.approx(getattr(ref.totals, name), rel=2e-11, abs=1e-13)

    V.set_kernel_backend("numpy")
    ref_sweep = vt.analyze_sweep(ac, alphas, settings=st, n_jobs=1)
    V.set_kernel_backend("tenuon")
    sweep = vt.analyze_sweep(ac, alphas, settings=st, n_jobs=1)
    for r_ref, r_new in zip(ref_sweep, sweep):
        assert all(v == "tenuon" for v in r_new.details["dispatch"]["backends"].values())
        for name in ("CL", "CDi", "Cm"):
            assert getattr(r_new.totals, name) == pytest.approx(getattr(r_ref.totals, name), rel=2e-11, abs=1e-13)


def test_tenuon_not_selected_keeps_results_bit_identical(restore_kernel_backend):
    """With Tenuon installed and not selected, the numpy and numba paths keep their validated results."""
    ac = _wing_and_tail()
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=2)
    # Importing the probe must not change any default backend choice.
    tp.probe()
    out = {}
    for backend in ("numpy", "numba"):
        V.set_kernel_backend(backend)
        out[backend] = vt.analyze(ac, alpha_deg=4.0, settings=st)
    V.set_kernel_backend("numpy")
    assert V.get_kernel_backend() == "numpy"
    assert all(v == "numpy" for v in V._kernel_backends_for(8).values())
    V.set_kernel_backend("numba")
    assert all(v == "numba" for v in V._kernel_backends_for(8).values())
    expected = {"CL": 0.3639322025552291, "CDi": 0.004978221603335919, "Cm": -0.19015618280129779}
    for backend in ("numpy", "numba"):
        totals = out[backend].totals
        for name, value in expected.items():
            assert getattr(totals, name) == pytest.approx(value, rel=1.0e-12, abs=1.0e-14), (backend, name)
        gamma = np.asarray(out[backend].details["gamma"])
        assert gamma.shape == (32,)
        assert gamma.sum() == pytest.approx(63.81682435060739, rel=1.0e-12)
        assert gamma.min() == pytest.approx(0.09719155045736862, rel=1.0e-12)
        assert gamma.max() == pytest.approx(7.208474482613679, rel=1.0e-12)


def test_tenuon_cache_key_includes_backend_and_rejects_stale_results(fresh_probe):
    """A cached fixed matrix computed with one backend is not reused by another backend."""
    _require_tenuon()
    ac = _wing_and_tail()
    lat = build_lattice(ac, vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=2), collocation="vlm")
    n = lat.n_panels
    src = build_sources(lat, np.array([1.0, 0.0, 0.05]), UnknownMap(np.arange(n), np.arange(n), False), None)
    tg = panel_targets(lat, np.arange(n))
    old = V._kernel_backend
    try:
        with V.kernel_cache_scope(lat) as cache:
            V._kernel_backend = "numba"
            a_np = V.influence_matrix(lat.cp, lat.normal_bc, src, n, tg, cache=cache, cache_key=("test",))
            V._kernel_backend = "tenuon"
            a_tn = V.influence_matrix(lat.cp, lat.normal_bc, src, n, tg, cache=cache, cache_key=("test",))
            V._kernel_backend = "numba"
            a_np2 = V.influence_matrix(lat.cp, lat.normal_bc, src, n, tg, cache=cache, cache_key=("test",))
        assert len(cache) == 2
        assert np.array_equal(a_np, a_np2)
        _assert_roundoff(a_tn, a_np, factor=1024.0)
        assert not np.array_equal(a_tn, a_np)
    finally:
        V._kernel_backend = old


def test_tenuon_selection_absent_raises_value_error():
    """Hidden Tenuon: set_kernel_backend('tenuon') refuses with a clear ValueError."""
    code = (
        "import sys; sys.modules['tenuon'] = None; "
        "from ventorum.aero import vortex as V; "
        "from ventorum.utils import tenuon as tp; tp.reset(); "
        "V._kernel_backend = 'auto'; "
        "\ntry:\n V.set_kernel_backend('tenuon')\nexcept ValueError as e:\n print('ValueError', 'tenuon' in str(e))\nelse:\n print('no error')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "ValueError True"


def test_tenuon_manual_selection_runs_parity_and_records_it(fresh_probe, restore_kernel_backend, monkeypatch, tmp_path):
    """A manual Tenuon selection without a record runs the parity check once and records it."""
    _require_tenuon()
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    from ventorum.hardware import profile

    profile.reset_profile_cache()
    tup.reset_cache()
    calls = []
    real_run = tup.run_parity_check

    def counting_run():
        calls.append(1)
        return real_run()

    monkeypatch.setattr(tup, "run_parity_check", counting_run)
    V.set_kernel_backend("tenuon")
    assert V.get_kernel_backend() == "tenuon"
    assert len(calls) == 1
    record = tup.ensure_parity()
    assert record["parity_ok"]
    assert all(value <= record["tolerance"][name] for name, value in record["max_rel"].items())
    assert len(calls) == 1

    # A failed parity record refuses the manual selection with the measured errors.
    # Remove the saved ok record so that the next selection runs the check.
    (tmp_path / "tenuon_parity.json").unlink()
    profile.reset_profile_cache()
    tup.reset_cache()
    monkeypatch.setattr(tup, "run_parity_check", lambda: {
        "version": tp.probe().version, "capability_key": tp.probe().capability_key,
        "parity_ok": False, "checks": tup.check_names(), "max_rel": {"vortex.tensor": 1.0},
        "tolerance": {"vortex.tensor": 1e-13}, "failed": {"vortex.induced": "RuntimeError: boom"},
        "ventorum_version": vt.__version__, "check_suite": tup.CHECK_SUITE_VERSION, "seconds": 0.0,
    })
    with pytest.raises(ValueError, match="parity check failed"):
        V.set_kernel_backend("tenuon")


def test_tenuon_manual_selection_keeps_panel2d_enabled(fresh_probe, restore_kernel_backend, monkeypatch, tmp_path):
    """A manual selection without a record leaves the panel2d Tenuon path active in this process."""
    _require_tenuon()
    from ventorum.airfoil import airfoil
    from ventorum.hardware import profile
    from ventorum.panel2d import kernels_tenuon as ktn
    from ventorum.panel2d.solver import solve_inviscid

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    profile.reset_profile_cache()
    tup.reset_cache()
    old_enabled = ktn._ENABLED
    ktn.set_enabled(None)
    try:
        V.set_kernel_backend("tenuon")
        assert V.get_kernel_backend() == "tenuon"
        assert ktn.is_enabled()
        calls = []
        real = ktn.vortex_stream_matrix_parts

        def counting(*args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)

        monkeypatch.setattr(ktn, "vortex_stream_matrix_parts", counting)
        af = airfoil("2412", n_points=41)
        res = solve_inviscid(af, np.array([0.0]))
        assert np.all(np.isfinite(res.Cl))
        assert calls
    finally:
        ktn.set_enabled(old_enabled)
        profile.reset_profile_cache()
        tup.reset_cache()


@pytest.mark.slow
def test_tenuon_env_selection_without_record_does_not_recurse(tmp_path):
    """VENTORUM_KERNEL=tenuon with an empty config dir runs the parity check and returns."""
    _require_tenuon()
    env = os.environ.copy()
    env["VENTORUM_KERNEL"] = "tenuon"
    env["VENTORUM_CONFIG_DIR"] = str(tmp_path)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    code = (
        "from ventorum.aero import vortex as V; "
        "from ventorum.panel2d import kernels_tenuon as ktn; "
        "print('RESULT', V.get_kernel_backend(), ktn.is_enabled())"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    result_lines = [line.strip() for line in out.stdout.splitlines() if line.startswith("RESULT")]
    assert result_lines == ["RESULT tenuon True"], out.stdout


def test_tenuon_parity_check_reentry_is_refused(fresh_probe, monkeypatch, tmp_path):
    """A parity check that calls ensure_parity again is refused instead of recursing."""
    _require_tenuon()
    from ventorum.hardware import profile

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    profile.reset_profile_cache()
    tup.reset_cache()

    def reenter():
        tup.ensure_parity()

    monkeypatch.setattr(tup, "run_parity_check", reenter)
    try:
        with pytest.raises(RuntimeError, match="already in progress"):
            tup.ensure_parity()
    finally:
        profile.reset_profile_cache()
        tup.reset_cache()


def test_panel2d_results_have_empty_details_by_default():
    """The inviscid and viscous 2D panel results have an empty details dict without Tenuon."""
    from ventorum.airfoil import airfoil
    from ventorum.panel2d.solver import solve_inviscid
    from ventorum.panel2d.viscous import solve_viscous

    af = airfoil("2412", n_points=41)
    inv = solve_inviscid(af, np.array([0.0, 4.0]))
    assert inv.details == {}
    assert "dispatch" not in inv.details
    vis = solve_viscous(airfoil("0012", n_points=101), 0.0, 1.0e6,
                        check_two_solutions=False, check_input=False)
    assert isinstance(vis.details, dict)
    assert "dispatch" not in vis.details


def _suite_keys():
    """Return the Ventorum version and the check-suite version that key a CPU parity record."""
    return {"ventorum_version": vt.__version__, "check_suite": tup.CHECK_SUITE_VERSION}


def _ok_record_probe():
    """Return a small valid ok parity record for the installed Tenuon build."""
    result = tp.probe()
    names = tup.check_names()
    return {
        "version": result.version,
        "capability_key": result.capability_key,
        "parity_ok": True,
        "checks": names,
        "max_rel": {name: 0.0 for name in names},
        "tolerance": {name: 1.0e-12 for name in names},
        "failed": {},
        **_suite_keys(),
        "seconds": 0.0,
    }


def test_tenuon_parity_record_file_without_profile_reads_once(tmp_path, monkeypatch):
    """Without an active profile the CPU record goes to tenuon_parity.json and is reused."""
    _require_tenuon()
    from ventorum.hardware import profile
    from ventorum.hardware.detector import get_machine_fingerprint

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    profile.reset_profile_cache()
    tup.reset_cache()
    calls = []

    def counting_run():
        calls.append(1)
        return _ok_record_probe()

    monkeypatch.setattr(tup, "run_parity_check", counting_run)
    try:
        record = tup.ensure_parity()
        assert record["parity_ok"] is True
        assert len(calls) == 1
        profile_file = tmp_path / "machine_profile.json"
        parity_file = tmp_path / "tenuon_parity.json"
        assert not profile_file.exists()
        assert profile.active_profile() is None
        assert parity_file.exists()
        data = json.loads(parity_file.read_text(encoding="utf-8"))
        entry = data["cpu"]
        assert entry["version"] == tp.probe().version
        assert entry["capability_key"] == tp.probe().capability_key
        assert entry["fingerprint"] == get_machine_fingerprint()
        assert entry["record"]["parity_ok"] is True
        assert entry["record"]["version"] == tp.probe().version
        assert entry["record"]["capability_key"] == tp.probe().capability_key

        # A new process reads the stored record and does not run the check again.
        profile.reset_profile_cache()
        tup.reset_cache()
        again = tup.ensure_parity()
        assert again["parity_ok"] is True
        assert len(calls) == 1
        assert not profile_file.exists()

        # A stale entry is no record: the check runs again and replaces the file.
        data["cpu"]["capability_key"] = "0000000000000000"
        parity_file.write_text(json.dumps(data), encoding="utf-8")
        profile.reset_profile_cache()
        tup.reset_cache()
        tup.ensure_parity()
        assert len(calls) == 2
        data = json.loads(parity_file.read_text(encoding="utf-8"))
        assert data["cpu"]["capability_key"] == tp.probe().capability_key

        # An unreadable file is no record: the check runs again and replaces the file.
        parity_file.write_text("{not json", encoding="utf-8")
        profile.reset_profile_cache()
        tup.reset_cache()
        tup.ensure_parity()
        assert len(calls) == 3
        data = json.loads(parity_file.read_text(encoding="utf-8"))
        assert data["cpu"]["record"]["parity_ok"] is True
        assert not profile_file.exists()
    finally:
        profile.reset_profile_cache()
        tup.reset_cache()


def test_tenuon_parity_file_keeps_dispatch_profile_false(tmp_path, monkeypatch, restore_kernel_backend,
                                                         fresh_probe):
    """A manual Tenuon selection without a profile does not create one or set profile True."""
    _require_tenuon()
    from ventorum.hardware import profile

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    profile.reset_profile_cache()
    tup.reset_cache()
    monkeypatch.setattr(tup, "run_parity_check", lambda: _ok_record_probe())
    try:
        V.set_kernel_backend("tenuon")
        assert V.get_kernel_backend() == "tenuon"
        assert (tmp_path / "tenuon_parity.json").exists()
        assert not (tmp_path / "machine_profile.json").exists()
        ac = _wing_and_tail()
        res = vt.analyze(ac, alpha_deg=4.0, settings=vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=2))
        assert res.details["dispatch"]["profile"] is False
        assert not (tmp_path / "machine_profile.json").exists()
    finally:
        V.set_kernel_backend("numpy")
        profile.reset_profile_cache()
        tup.reset_cache()


def test_tenuon_parity_file_creates_a_missing_config_folder(tmp_path, monkeypatch, restore_kernel_backend,
                                                            fresh_probe):
    """A missing configuration folder is created for tenuon_parity.json only; no machine profile is written."""
    _require_tenuon()
    from ventorum.hardware import profile

    missing = tmp_path / "user_config" / "Ventorum"
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(missing))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    profile.reset_profile_cache()
    tup.reset_cache()
    calls = []

    def counting_run():
        calls.append(1)
        return _ok_record_probe()

    monkeypatch.setattr(tup, "run_parity_check", counting_run)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            V.set_kernel_backend("tenuon")
            res = vt.analyze(_wing_and_tail(), alpha_deg=4.0,
                             settings=vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=2))
        assert len(calls) == 1
        assert sorted(p.name for p in missing.iterdir()) == ["tenuon_parity.json"]
        assert profile.active_profile() is None
        assert res.details["dispatch"]["profile"] is False
        assert not [str(w.message) for w in caught
                    if issubclass(w.category, RuntimeWarning) and "parity record" in str(w.message)]
        # A new process reads the saved record and does not run the check again.
        profile.reset_profile_cache()
        tup.reset_cache()
        assert tup.ensure_parity()["parity_ok"] is True
        assert len(calls) == 1
        assert sorted(p.name for p in missing.iterdir()) == ["tenuon_parity.json"]
    finally:
        profile.reset_profile_cache()
        tup.reset_cache()


def test_tenuon_parity_file_write_failure_warns_once_and_keeps_memory(tmp_path, monkeypatch):
    """A configuration folder that cannot be created warns once and keeps the record in memory."""
    _require_tenuon()
    from ventorum.hardware import profile

    blocker = tmp_path / "not_a_folder"
    blocker.write_text("A file in the place of the configuration folder.", encoding="utf-8")
    missing = blocker / "Ventorum"
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(missing))
    profile.reset_profile_cache()
    tup.reset_cache()
    calls = []

    def counting_run():
        calls.append(1)
        return _ok_record_probe()

    monkeypatch.setattr(tup, "run_parity_check", counting_run)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            first = tup.ensure_parity()
            assert first["parity_ok"] is True
            assert len(calls) == 1
            # The record stays in memory for this process: no second check.
            second = tup.ensure_parity()
            assert second["parity_ok"] is True
            assert len(calls) == 1
            # A fresh selection in the same process tries the save again; it warns only once.
            tup.reset_cache()
            third = tup.ensure_parity()
            assert third["parity_ok"] is True
            assert len(calls) == 2
        text = [str(w.message).lower() for w in caught
                if issubclass(w.category, RuntimeWarning) and "tenuon" in str(w.message).lower()]
        assert len(text) == 1, [str(w.message) for w in caught]
        assert "tenuon_parity.json" in text[0]
        assert not missing.exists()
        assert blocker.read_text(encoding="utf-8") == "A file in the place of the configuration folder."
    finally:
        profile.reset_profile_cache()
        tup.reset_cache()


def test_tenuon_parity_file_write_is_atomic(tmp_path, monkeypatch):
    """The parity file is written through a temporary file and os.replace."""
    _require_tenuon()
    from ventorum.hardware import profile

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    profile.reset_profile_cache()
    tup.reset_cache()
    monkeypatch.setattr(tup, "run_parity_check", lambda: _ok_record_probe())
    replaced = []
    real_replace = os.replace

    def tracking_replace(src, dst):
        replaced.append((Path(src), Path(dst)))
        assert Path(src).parent == Path(dst).parent
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", tracking_replace)
    try:
        tup.ensure_parity()
        target = tmp_path / "tenuon_parity.json"
        assert any(dst == target for _, dst in replaced)
        assert target.exists()
        assert not list(tmp_path.glob("tenuon_parity.*.tmp"))
    finally:
        profile.reset_profile_cache()
        tup.reset_cache()


def _count_file_opens(monkeypatch, folder: Path) -> list[str]:
    """Count the os.open calls on files of *folder*; bound the retries of the tempfile module.

    On Windows, tempfile retries a refused file name up to ``TMP_MAX`` times
    (2**31 - 1) when ``os.access`` says the folder is writable, and
    ``os.access`` does not read the folder ACL. The bound makes a return to
    that retry loop fail the test at once instead of hanging the session.
    """
    import tempfile

    monkeypatch.setattr(tempfile, "TMP_MAX", 50)
    opened: list[str] = []
    real_open = os.open

    def counting_open(path, flags, *args, **kwargs):
        if Path(path).parent == folder:
            opened.append(Path(path).name)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", counting_open)
    return opened


def test_parity_file_in_a_write_denied_folder_warns_once_without_retries(tmp_path, monkeypatch,
                                                                         deny_file_creation):
    """A folder that refuses new files: one open per write, one warning, the entry stays in memory."""
    from ventorum.hardware import profile
    from ventorum.utils import tenuon_parity_store as store

    folder = tmp_path / "cfg"
    folder.mkdir()
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(folder))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    profile.reset_profile_cache()
    store.reset_cache()
    deny_file_creation(folder)
    opened = _count_file_opens(monkeypatch, folder)
    entry = {"version": "0.7.0", "capability_key": "k", "fingerprint": store.machine_fingerprint(),
             "ventorum_version": store.ventorum_version(), "check_suite": 1, "record": {"parity_ok": True}}
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert store.save_entry("cpu", entry) is False
            assert store.save_entry("cpu", entry) is False
        assert len(opened) == 2, opened
        text = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
        assert len(text) == 1, text
        assert "tenuon_parity.json" in text[0] and "PermissionError" in text[0]
        assert store.load_entry("cpu", "0.7.0", "k", check_suite=1) == {"parity_ok": True}
        assert sorted(p.name for p in folder.iterdir()) == []
    finally:
        store.reset_cache()
        profile.reset_profile_cache()


def test_parity_file_write_keeps_an_entry_that_another_process_wrote(tmp_path, monkeypatch):
    """A write reads the file again: an entry that another process wrote after the first read stays."""
    from ventorum.hardware import profile
    from ventorum.utils import tenuon_parity_store as store

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    profile.reset_profile_cache()
    store.reset_cache()
    path = tmp_path / "tenuon_parity.json"
    fingerprint = store.machine_fingerprint()
    keys = {"ventorum_version": store.ventorum_version(), "check_suite": 1}
    cpu = {"version": "0.7.0", "capability_key": "c", "fingerprint": fingerprint, **keys,
           "record": {"parity_ok": True}}
    gpu = {"version": "0.7.0", "capability_key": "g", "fingerprint": fingerprint, "gpu": "Test GPU", **keys,
           "record": {"parity": "ok"}}
    try:
        # This process reads the file once: there is no file yet.
        assert store.load_entry("cpu", "0.7.0", "c", check_suite=1) is None
        # Another process writes its GPU entry.
        path.write_text(json.dumps({"schema": 1, "gpu": gpu}), encoding="utf-8")
        # This process writes its CPU entry: the GPU entry of the other process stays.
        assert store.save_entry("cpu", cpu) is True
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["cpu"] == cpu
        assert data["gpu"] == gpu
        assert store.load_entry("gpu", "0.7.0", "g", check_suite=1, gpu="Test GPU") == {"parity": "ok"}
    finally:
        store.reset_cache()
        profile.reset_profile_cache()


@pytest.mark.parametrize("with_profile", [False, True])
def test_tenuon_selection_in_a_write_denied_folder_keeps_the_record_in_memory(
        tmp_path, monkeypatch, restore_kernel_backend, fresh_probe, deny_file_creation, with_profile):
    """A manual CPU selection in a folder that refuses new files ends: one warning, the solve runs."""
    _require_tenuon()
    from ventorum.hardware import profile
    from ventorum.hardware.detector import get_machine_fingerprint

    folder = tmp_path / "cfg"
    folder.mkdir()
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(folder))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    if with_profile:
        # A profile without a Tenuon record, as one that an administrator tuned and made read-only.
        profile.save_profile({"schema": profile.SCHEMA_VERSION, "fingerprint": get_machine_fingerprint(),
                              "settings": {}, "measurements": {}})
    profile.reset_profile_cache()
    tup.reset_cache()
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    deny_file_creation(folder)
    opened = _count_file_opens(monkeypatch, folder)
    calls = []

    def counting_run():
        calls.append(1)
        return _ok_record_probe()

    monkeypatch.setattr(tup, "run_parity_check", counting_run)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            V.set_kernel_backend("tenuon")
            V.set_kernel_backend("tenuon")
            res = vt.analyze(_wing_and_tail(), alpha_deg=4.0,
                             settings=vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=2))
        assert len(calls) == 1
        assert len(opened) == 1, opened
        assert V.get_kernel_backend() == "tenuon"
        assert res.details["dispatch"]["backends"]["influence"] == "tenuon"
        if not with_profile:
            assert res.details["dispatch"]["profile"] is False
        text = [str(w.message) for w in caught
                if issubclass(w.category, RuntimeWarning) and "parity record" in str(w.message)]
        assert len(text) == 1, text
        assert "PermissionError" in text[0]
        assert ("machine_profile.json" if with_profile else "tenuon_parity.json") in text[0]
        assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    finally:
        profile.reset_profile_cache()
        tup.reset_cache()


def _failed_record_probe():
    """Return a small failed parity record for the installed Tenuon build."""
    result = tp.probe()
    names = tup.check_names()
    return {
        "version": result.version,
        "capability_key": result.capability_key,
        "parity_ok": False,
        "checks": names,
        "max_rel": {name: 0.0 for name in names},
        "tolerance": {name: 1.0e-12 for name in names},
        "failed": {"vortex.tensor": "RuntimeError: boom"},
        **_suite_keys(),
        "seconds": 0.0,
    }


def test_tenuon_failed_parity_record_file_saved_and_reused(tmp_path, monkeypatch):
    """A failed check without a profile is saved in tenuon_parity.json and refused without a new check."""
    _require_tenuon()
    from ventorum.hardware import profile
    from ventorum.hardware.detector import get_machine_fingerprint

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    profile.reset_profile_cache()
    tup.reset_cache()
    calls = []

    def failing():
        calls.append(1)
        return _failed_record_probe()

    monkeypatch.setattr(tup, "run_parity_check", failing)
    try:
        with pytest.raises(ValueError, match="RuntimeError: boom"):
            tup.ensure_parity()
        assert len(calls) == 1
        profile_file = tmp_path / "machine_profile.json"
        parity_file = tmp_path / "tenuon_parity.json"
        assert not profile_file.exists()
        assert parity_file.exists()
        entry = json.loads(parity_file.read_text(encoding="utf-8"))["cpu"]
        assert entry["version"] == tp.probe().version
        assert entry["capability_key"] == tp.probe().capability_key
        assert entry["fingerprint"] == get_machine_fingerprint()
        record = entry["record"]
        assert record["parity_ok"] is False
        assert record["failed"] == {"vortex.tensor": "RuntimeError: boom"}
        assert "vortex.tensor" in record["reason"] and "RuntimeError: boom" in record["reason"]

        # The matching failed record is reused in this process and in a new process.
        with pytest.raises(ValueError, match="RuntimeError: boom"):
            tup.ensure_parity()
        assert len(calls) == 1
        profile.reset_profile_cache()
        tup.reset_cache()
        with pytest.raises(ValueError, match="RuntimeError: boom"):
            tup.ensure_parity()
        assert len(calls) == 1
        with pytest.raises(ValueError, match="RuntimeError: boom"):
            V.set_kernel_backend("tenuon")
        assert len(calls) == 1
        assert not profile_file.exists()
    finally:
        profile.reset_profile_cache()
        tup.reset_cache()


def test_tenuon_failed_parity_record_profile_saved_and_reused(tmp_path, monkeypatch):
    """With an active profile a failed check is saved in the profile and reused."""
    _require_tenuon()
    from ventorum.hardware import profile
    from ventorum.hardware.detector import get_machine_fingerprint

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    fingerprint = get_machine_fingerprint()
    profile.save_profile({"schema": profile.SCHEMA_VERSION, "fingerprint": fingerprint,
                          "settings": {}, "measurements": {}})
    profile.reset_profile_cache()
    tup.reset_cache()
    assert profile.active_profile() is not None
    calls = []

    def failing():
        calls.append(1)
        return _failed_record_probe()

    monkeypatch.setattr(tup, "run_parity_check", failing)
    try:
        with pytest.raises(ValueError, match="RuntimeError: boom"):
            tup.ensure_parity()
        assert len(calls) == 1
        raw = profile.read_profile()
        settings = raw["settings"]["tenuon"]
        measurements = raw["measurements"]["tenuon"]
        assert settings["parity_ok"] is False
        assert settings["failed"] == {"vortex.tensor": "RuntimeError: boom"}
        assert "RuntimeError: boom" in settings["reason"]
        assert measurements["parity_ok"] is False
        assert measurements["failed"] == {"vortex.tensor": "RuntimeError: boom"}
        assert "RuntimeError: boom" in measurements["reason"]
        assert not (tmp_path / "tenuon_parity.json").exists()

        # A new process reuses the matching failed profile record without a new check.
        profile.reset_profile_cache()
        tup.reset_cache()
        with pytest.raises(ValueError, match="RuntimeError: boom"):
            tup.ensure_parity()
        assert len(calls) == 1
    finally:
        profile.reset_profile_cache()
        tup.reset_cache()


def _session_parity_file() -> Path:
    """Return the parity file path of the session configuration folder (set in conftest.py)."""
    from ventorum.utils import tenuon_parity_store as store

    return store.parity_file_path()


def test_session_folder_parity_file_a_written_by_a_test():
    """A record write without a test folder goes to the session folder (the next test checks the cleanup)."""
    from ventorum.utils import tenuon_parity_store as store

    entry = {"version": "0.7.0", "capability_key": "session", "fingerprint": store.machine_fingerprint(),
             "ventorum_version": store.ventorum_version(), "check_suite": 1, "record": {"parity_ok": True}}
    assert store.save_entry("cpu", entry) is True
    assert _session_parity_file().is_file()
    assert store.load_entry("cpu", "0.7.0", "session", check_suite=1) == {"parity_ok": True}


def test_session_folder_parity_file_b_removed_after_each_test():
    """The session folder has no parity record of an earlier test, on disk or in the store memory."""
    from ventorum.utils import tenuon_parity_store as store

    assert not _session_parity_file().exists()
    assert store.load_entry("cpu", "0.7.0", "session", check_suite=1) is None


def test_tenuon_parity_file_entry_of_another_machine_is_not_used(tmp_path, monkeypatch):
    """An ok or failed entry of another machine fingerprint (a copied folder) is no record: the check runs."""
    _require_tenuon()
    from ventorum.hardware import profile
    from ventorum.hardware.detector import get_machine_fingerprint

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    path = tmp_path / "tenuon_parity.json"
    calls = []

    def counting_run():
        calls.append(1)
        return _ok_record_probe()

    def new_process():
        profile.reset_profile_cache()
        tup.reset_cache()

    def move_to_another_machine(record=None):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["cpu"]["fingerprint"] = "another-machine"
        if record is not None:
            data["cpu"]["record"] = record
        path.write_text(json.dumps(data), encoding="utf-8")

    monkeypatch.setattr(tup, "run_parity_check", counting_run)
    new_process()
    try:
        tup.ensure_parity()
        assert len(calls) == 1
        move_to_another_machine()
        new_process()
        tup.ensure_parity()
        assert len(calls) == 2
        assert json.loads(path.read_text(encoding="utf-8"))["cpu"]["fingerprint"] == get_machine_fingerprint()
        # A failed entry of another machine does not refuse the selection.
        move_to_another_machine({**_failed_record_probe(), "reason": "vortex.tensor: RuntimeError: boom"})
        new_process()
        assert tup.ensure_parity()["parity_ok"] is True
        assert len(calls) == 3
    finally:
        new_process()


@pytest.mark.parametrize("where", ["file", "profile", "memory"])
def test_tenuon_refusal_from_a_saved_failed_record_says_so(tmp_path, monkeypatch, where):
    """The refusal from a saved failed record gives its date, says that no check ran and how to check again."""
    _require_tenuon()
    import re

    from ventorum.hardware import profile
    from ventorum.hardware.detector import get_machine_fingerprint

    if where == "memory":
        blocker = tmp_path / "not_a_folder"
        blocker.write_text("A file in the place of the configuration folder.", encoding="utf-8")
        folder = blocker / "Ventorum"
    else:
        folder = tmp_path / "cfg"
        folder.mkdir()
    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(folder))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    if where == "profile":
        profile.save_profile({"schema": profile.SCHEMA_VERSION, "fingerprint": get_machine_fingerprint(),
                              "settings": {}, "measurements": {}})
    profile.reset_profile_cache()
    tup.reset_cache()

    def boom():
        raise RuntimeError("boom")

    # The real check function with fast fixed checks, one of which fails.
    monkeypatch.setattr(tup, "_CHECKS", {**{name: (lambda: 0.0) for name in tup._CHECKS}, "vortex.tensor": boom})
    calls = []
    real_run = tup.run_parity_check

    def counting_run():
        calls.append(1)
        return real_run()

    monkeypatch.setattr(tup, "run_parity_check", counting_run)
    iso = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with pytest.raises(ValueError, match="parity check failed") as fresh:
                tup.ensure_parity()
            assert len(calls) == 1
            assert "RuntimeError: boom" in str(fresh.value)
            assert "no new check ran" not in str(fresh.value)
            if where == "file":
                record = json.loads((folder / "tenuon_parity.json").read_text(encoding="utf-8"))["cpu"]["record"]
                assert re.fullmatch(iso, record["date"])
            if where == "profile":
                raw = profile.read_profile()
                assert re.fullmatch(iso, raw["settings"]["tenuon"]["date"])
                assert raw["measurements"]["tenuon"]["date"] == raw["settings"]["tenuon"]["date"]
            if where != "memory":
                # A new process reads the saved record.
                profile.reset_profile_cache()
                tup.reset_cache()
            with pytest.raises(ValueError, match="parity check failed") as saved:
                tup.ensure_parity()
        assert len(calls) == 1
        text = str(saved.value)
        assert "no new check ran" in text and "RuntimeError: boom" in text
        assert re.search("on " + iso, text), text
        assert "ventorum-tune" in text
        # This process keeps the failed record: a deleted file or a new tuner run helps a new process only.
        assert "start a new process" in text
        if where == "file":
            assert str(folder / "tenuon_parity.json") in text
        if where == "profile":
            assert "machine profile" in text
        if where == "memory":
            assert "memory of this process" in text
    finally:
        profile.reset_profile_cache()
        tup.reset_cache()


def test_parallel_first_tenuon_selections_run_one_parity_check(tmp_path, monkeypatch):
    """Threads that need the first CPU parity check at the same time run it once and keep the kernel backend."""
    _require_tenuon()
    import threading
    import time

    from ventorum.hardware import profile

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    monkeypatch.setattr(V, "_kernel_backend", "auto")
    profile.reset_profile_cache()
    tup.reset_cache()
    runs = []

    def slow_check():
        # As the vortex checks: numpy for the reference, then the old value again.
        old = V._kernel_backend
        V._kernel_backend = "numpy"
        time.sleep(0.05)
        V._kernel_backend = old
        return 0.0

    monkeypatch.setattr(tup, "_CHECKS", {name: slow_check for name in tup._CHECKS})
    real_run = tup.run_parity_check

    def counting_run():
        runs.append(1)
        return real_run()

    monkeypatch.setattr(tup, "run_parity_check", counting_run)
    start = threading.Barrier(3)
    results = []

    def select():
        start.wait(timeout=30.0)
        results.append(tup.ensure_parity()["parity_ok"])

    threads = [threading.Thread(target=select) for _ in range(3)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60.0)
        assert results == [True] * 3
        assert runs == [1]
        assert V._kernel_backend == "auto"
    finally:
        profile.reset_profile_cache()
        tup.reset_cache()


@pytest.fixture
def slow_torch(tmp_path, monkeypatch):
    """Replace PyTorch by a module that needs a moment to import and gets its ``Tensor`` at the end of the import."""
    folder = tmp_path / "slow_torch"
    folder.mkdir()
    (folder / "torch.py").write_text("import time\n\ntime.sleep(0.5)\n\n\nclass Tensor:\n    pass\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(folder))
    # At the end monkeypatch gives back the real module, or removes the name when it was not there.
    monkeypatch.setitem(sys.modules, "torch", None)
    del sys.modules["torch"]


def _operator():
    """Read ``torch.Tensor`` first when ``sys.modules`` has PyTorch, as each operator of ``tenuon.ops`` does."""
    torch = sys.modules.get("torch")
    if torch is not None:
        assert torch.Tensor is not None
    return 1


def _fake_tenuon(**ops):
    """Return a fake Tenuon module with the operators *ops*."""
    return SimpleNamespace(__version__="0.7.0", ops=SimpleNamespace(**ops), _tenuon=SimpleNamespace(),
                           available_backends=lambda: ["cpu"])


def test_cpu_tenuon_operators_wait_for_an_import_of_pytorch(slow_torch, monkeypatch):
    """An import of PyTorch in another thread does not break the Tenuon calls of a CPU solve, at any moment."""
    import importlib
    import threading
    import time

    module = _fake_tenuon(operator=_operator)
    monkeypatch.setattr(tp, "_result", tp.ProbeResult(ok=True, version="0.7.0"))
    monkeypatch.setattr(tp, "_module", module)
    importer = threading.Thread(target=importlib.import_module, args=("torch",))
    calls = 0
    end = time.monotonic() + 30.0
    while time.monotonic() < end:
        # The solve calls the operators before, during and after the import.
        assert tp.ops().operator() == 1
        calls += 1
        if calls == 50:
            importer.start()
        if calls > 50 and not importer.is_alive():
            break
    importer.join(timeout=30.0)
    assert not importer.is_alive() and calls > 50
    # With PyTorch complete, the operators are those of Tenuon, without a wrapper.
    assert tp.ops() is module.ops


def test_a_tenuon_call_runs_again_when_the_import_of_pytorch_starts_during_it(slow_torch, monkeypatch):
    """The import can start after the wrapper has taken the operator: the call then waits and runs again."""
    import importlib
    import threading
    import time

    importer = threading.Thread(target=importlib.import_module, args=("torch",))
    calls = []

    def late(value):
        calls.append(value)
        if len(calls) == 1:
            importer.start()
            while "torch" not in sys.modules:
                time.sleep(0.001)
        return _operator() + value

    def broken():
        calls.append("broken")
        return SimpleNamespace().missing

    monkeypatch.setattr(tp, "_result", tp.ProbeResult(ok=True, version="0.7.0"))
    monkeypatch.setattr(tp, "_module", _fake_tenuon(late=late, broken=broken, number=3))
    ops = tp.ops()
    assert ops.number == 3
    # An error of the operator itself goes to the caller at once.
    with pytest.raises(AttributeError, match="missing"):
        ops.broken()
    assert calls == ["broken"]
    calls.clear()
    assert ops.late(value=2) == 3
    assert calls == [2, 2]
    importer.join(timeout=30.0)


def test_parallel_first_probes_run_once_next_to_an_import_of_pytorch(slow_torch, fresh_probe, monkeypatch):
    """Threads that need the first capability probe share one probe, also while another thread imports PyTorch."""
    import importlib
    import threading
    import time

    imports = []

    def import_tenuon():
        imports.append(1)
        time.sleep(0.05)
        return _fake_tenuon(operator=_operator)

    def smoke(core, ops):
        try:
            ops.operator()
        except AttributeError as exc:
            return [f"operator: {exc}"]
        return []

    monkeypatch.setattr(tp, "_import_tenuon", import_tenuon)
    monkeypatch.setattr(tp, "_smoke_core", smoke)
    monkeypatch.setattr(tp, "REQUIRED_OPS", {})
    monkeypatch.setattr(tp, "REQUIRED_CORE", ())
    start = threading.Barrier(5)
    results = []

    def probe():
        start.wait(timeout=30.0)
        results.append(tp.probe())

    def import_torch():
        start.wait(timeout=30.0)
        importlib.import_module("torch")

    threads = [threading.Thread(target=probe) for _ in range(4)] + [threading.Thread(target=import_torch)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60.0)
    assert len(results) == 4 and all(result.ok for result in results), [result.missing for result in results]
    assert all(result is results[0] for result in results) and imports == [1]


def test_reference_backend_of_a_check_applies_in_its_thread_only(restore_kernel_backend, monkeypatch):
    """A parity check uses the numpy kernels in its own thread; the setting of the process and other threads stay."""
    import threading

    from ventorum.aero import vortex_ring as ring
    from ventorum.bodies import aerodynamics as bodies
    from ventorum.panel2d import kernels_tenuon as ktn

    monkeypatch.setattr(tp, "_result", tp.ProbeResult(ok=True, version="0.7.0"))
    monkeypatch.setattr(tup, "ensure_parity", lambda: {"parity_ok": True})
    monkeypatch.setattr(ktn, "_ENABLED", None)
    V._kernel_backend = "tenuon"

    def state():
        return (V.get_kernel_backend(), {V.kernel_backend_for(kernel) for kernel in V.KERNELS}, ring._ring_backend(),
                bodies._tenuon_selected(), ktn.is_enabled())

    def other():
        out = []
        thread = threading.Thread(target=lambda: out.append(state()))
        thread.start()
        thread.join(timeout=30.0)
        return out[0]

    selected = ("tenuon", {"tenuon"}, "tenuon", True, True)
    assert state() == other() == selected
    with V._backend_in_this_thread("numpy"):
        assert state() == ("numpy", {"numpy"}, "numpy", False, False)
        assert other() == selected and V._kernel_backend == "tenuon"
        with ktn._enabled_in_this_thread(True):
            assert ktn.is_enabled() is True
        assert ktn.is_enabled() is False
    with ktn._enabled_in_this_thread(False):
        assert ktn.is_enabled() is False and other() == selected
    with pytest.raises(RuntimeError, match="stop"):
        with V._backend_in_this_thread("numpy"):
            raise RuntimeError("stop")
    assert state() == selected


def test_cpu_parity_check_changes_no_kernel_of_other_threads(fresh_probe, restore_kernel_backend, monkeypatch):
    """While the CPU check computes, a solve of another thread finds the kernels that it finds without the check."""
    _require_tenuon()
    import threading

    from ventorum.panel2d import _elimination as elim
    from ventorum.panel2d import kernels_tenuon as ktn
    from ventorum.panel2d import solver as panel2d

    V._kernel_backend = "auto"
    monkeypatch.setattr(ktn, "_ENABLED", None)
    seen, own = [], []

    def look():
        seen.append((V._kernel_backend, V.get_kernel_backend(), V.kernel_backend_for("tensor"), ktn.is_enabled()))

    def watched(real):
        def call(*args, **kwargs):
            thread = threading.Thread(target=look)
            thread.start()
            thread.join(timeout=30.0)
            own.append((V.get_kernel_backend(), ktn.is_enabled()))
            return real(*args, **kwargs)

        return call

    look()
    for module, name in ((V, "horseshoe_velocity_tensor"), (V, "influence_matrix"), (V, "induced_velocity"),
                         (V, "trefftz_normalwash"), (panel2d, "vortex_stream_matrix"), (elim, "reduce_stations_steps")):
        monkeypatch.setattr(module, name, watched(getattr(module, name)))
    record = tup.run_parity_check()
    assert record["parity_ok"], record["failed"]
    assert len(own) >= 8 and {backend for backend, _ in own} >= {"numpy"} and {on for _, on in own} == {True, False}
    assert set(seen) == {seen[0]} and seen[0][0] == "auto"


_THREADS_SCRIPT = """
import importlib, json, math, sys, threading, warnings

warnings.simplefilter("ignore")
import ventorum as vt
from ventorum import gpu
from ventorum.aero import vortex as V

mode = sys.argv[1]
ac = vt.Aircraft(surfaces=[vt.LiftingSurface(name="w", semi_span=3.0)])
settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=2)
condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(4.0))
gpu.set_precision("float64")


def solve():
    dispatch = vt.analyze(ac.clone(), condition, settings).details["dispatch"]
    return [dispatch["device"], dispatch["backends"]["influence"]]


def solve_during_the_import():
    kernels = set()
    while importer.is_alive():
        kernels.add(tuple(solve()))
    return sorted(kernels)


errors, results = [], []


def run(job):
    try:
        gate.wait(timeout=60.0)
        results.append(job())
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")


importer = threading.Thread(target=importlib.import_module, args=("torch",))
if mode == "both":
    jobs = [solve, V.get_kernel_backend, lambda: gpu.kernel_backend("lattice"), solve, lambda: gpu.kernel_backend("vjp"), solve]
else:
    gpu.set_device("cpu")
    solve()  # The capability probe, before the import of PyTorch.
    assert "torch" not in sys.modules
    jobs = [solve_during_the_import] * 2
gate = threading.Barrier(len(jobs))
threads = [threading.Thread(target=run, args=(job,)) for job in jobs]
if mode != "both":
    importer.start()
for thread in threads:
    thread.start()
for thread in threads:
    thread.join(timeout=200.0)
print("RESULT", json.dumps({"errors": errors, "results": results, "setting": V._kernel_backend}))
"""


def _run_threads_script(mode, folder, env):
    out = subprocess.run([sys.executable, "-c", _THREADS_SCRIPT, mode], capture_output=True, text=True, timeout=300, env={
        **os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1]), "VENTORUM_CONFIG_DIR": str(folder), **env})
    lines = [line for line in out.stdout.splitlines() if line.startswith("RESULT ")]
    assert out.returncode == 0 and lines, out.stderr[-3000:]
    return json.loads(lines[0][len("RESULT "):])


@pytest.mark.slow
def test_tenuon_solves_run_while_another_thread_imports_pytorch(tmp_path):
    """A new process with a saved record: the CPU solves on Tenuon do not fail while PyTorch is imported elsewhere."""
    _require_tenuon()
    from ventorum.utils import tenuon_parity_store as store

    record = {**_ok_record_probe(), "date": store.utc_date()}
    entry = {**{key: record[key] for key in ("version", "capability_key", "ventorum_version", "check_suite")},
             "fingerprint": store.machine_fingerprint(), "record": record}
    (tmp_path / "tenuon_parity.json").write_text(json.dumps({"schema": 1, "cpu": entry}), encoding="utf-8")
    out = _run_threads_script("import", tmp_path, {"VENTORUM_KERNEL": "tenuon"})
    assert out == {"errors": [], "results": [[["cpu", "tenuon"]]] * 2, "setting": "tenuon"}


@pytest.mark.gpu
@pytest.mark.slow
def test_first_use_of_both_tenuon_selections_from_parallel_threads(tmp_path):
    """Both start values name Tenuon and several threads use them first: no refusal, and the CPU keeps its setting."""
    _require_tenuon()
    from ventorum import gpu

    if not gpu.available() or not gpu.tenuon_available()[0]:
        pytest.skip(f"The GPU Tenuon kernels cannot run: {gpu.unavailable_reason() or gpu.tenuon_available()[1]}")
    out = _run_threads_script("both", tmp_path, {"VENTORUM_KERNEL": "tenuon", "VENTORUM_GPU_KERNELS": "tenuon"})
    assert out["errors"] == [] and out["setting"] == "tenuon"
    assert sorted(map(str, out["results"])) == sorted(map(str, [["cpu", "tenuon"]] * 3 + ["tenuon"] * 3))
    data = json.loads((tmp_path / "tenuon_parity.json").read_text(encoding="utf-8"))
    assert data["cpu"]["record"]["parity_ok"] is True and data["gpu"]["record"]["parity"] == "ok"


def test_tenuon_parity_file_records_follow_the_ventorum_version_and_check_suite(tmp_path, monkeypatch):
    """A Ventorum update, a new check suite or an entry without these keys makes a saved record stale."""
    _require_tenuon()
    from ventorum.hardware import profile

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    path = tmp_path / "tenuon_parity.json"
    calls = []
    outcome = {"ok": True}

    def counting_run():
        calls.append(1)
        return _ok_record_probe() if outcome["ok"] else _failed_record_probe()

    def new_process():
        profile.reset_profile_cache()
        tup.reset_cache()

    monkeypatch.setattr(tup, "run_parity_check", counting_run)
    new_process()
    try:
        tup.ensure_parity()
        assert len(calls) == 1
        entry = json.loads(path.read_text(encoding="utf-8"))["cpu"]
        for node in (entry, entry["record"]):
            assert node["ventorum_version"] == vt.__version__
            assert node["check_suite"] == tup.CHECK_SUITE_VERSION
        new_process()
        tup.ensure_parity()
        assert len(calls) == 1

        # A Ventorum update: the saved ok record is stale and the check runs again.
        monkeypatch.setattr(vt, "__version__", vt.__version__ + ".post1")
        new_process()
        tup.ensure_parity()
        assert len(calls) == 2
        assert json.loads(path.read_text(encoding="utf-8"))["cpu"]["ventorum_version"] == vt.__version__

        # A saved failed record is reused for the same keys ...
        outcome["ok"] = False
        new_process()
        path.unlink()
        with pytest.raises(ValueError, match="RuntimeError: boom"):
            tup.ensure_parity()
        assert len(calls) == 3
        new_process()
        with pytest.raises(ValueError, match="RuntimeError: boom"):
            tup.ensure_parity()
        assert len(calls) == 3
        # ... but not by a new check suite: the check runs again and passes.
        outcome["ok"] = True
        monkeypatch.setattr(tup, "CHECK_SUITE_VERSION", tup.CHECK_SUITE_VERSION + 1)
        new_process()
        assert tup.ensure_parity()["parity_ok"] is True
        assert len(calls) == 4

        # An entry without the two keys (from an older Ventorum) is stale.
        data = json.loads(path.read_text(encoding="utf-8"))
        for node in (data["cpu"], data["cpu"]["record"]):
            del node["ventorum_version"], node["check_suite"]
        path.write_text(json.dumps(data), encoding="utf-8")
        new_process()
        tup.ensure_parity()
        assert len(calls) == 5
    finally:
        new_process()


def test_tenuon_profile_record_follows_the_ventorum_version_and_check_suite(tmp_path, monkeypatch):
    """A profile record of another Ventorum version or check suite, or without these keys, is not valid."""
    _require_tenuon()
    from ventorum.hardware import profile
    from ventorum.hardware.detector import get_machine_fingerprint

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    record = _ok_record_probe()
    summary = {key: record[key] for key in ("parity_ok", "capability_key", "version", "checks",
                                            "ventorum_version", "check_suite")}

    def valid_with(settings_tenuon):
        profile.save_profile({"schema": profile.SCHEMA_VERSION, "fingerprint": get_machine_fingerprint(),
                              "settings": {"tenuon": settings_tenuon}, "measurements": {}})
        profile.reset_profile_cache()
        return tup.profile_record_valid()

    try:
        assert valid_with(summary) is True
        assert valid_with({**summary, "ventorum_version": "0.0.1"}) is False
        assert valid_with({**summary, "check_suite": tup.CHECK_SUITE_VERSION + 1}) is False
        old = {key: value for key, value in summary.items() if key not in ("ventorum_version", "check_suite")}
        assert valid_with(old) is False
    finally:
        profile.reset_profile_cache()
        tup.reset_cache()


@pytest.fixture
def fake_build(tmp_path, monkeypatch, restore_kernel_backend):
    """Pretend that a capable Tenuon build is installed (no Tenuon kernel runs), with an own configuration folder."""
    from ventorum.hardware import detector, profile

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint")
    monkeypatch.setattr(tp, "_result", tp.ProbeResult(ok=True, version="0.7.0", backends=("cpu",), capability_key="build"))
    monkeypatch.setattr(V, "_kernel_backend", "auto")
    profile.reset_profile_cache()
    tup.reset_cache()
    yield tmp_path
    profile.reset_profile_cache()
    tup.reset_cache()


def _profile_with_cpu_record(record):
    """Save a profile with the CPU Tenuon *record* and a tuned Tenuon choice of the lattice kernels."""
    from ventorum.hardware import profile

    keys = ("parity_ok", "capability_key", "version", "checks", "ventorum_version", "check_suite", "failed")
    profile.save_profile({"schema": profile.SCHEMA_VERSION, "fingerprint": "test-fingerprint",
                          "settings": {"tenuon": {key: record[key] for key in keys},
                                       "kernels": {"small": {kernel: "tenuon" for kernel in V.KERNELS}}},
                          "measurements": {"tenuon": record}})
    profile.reset_profile_cache()
    tup.reset_cache()


@pytest.mark.parametrize("place", ["profile", "file"])
@pytest.mark.parametrize("ok", [True, False])
@pytest.mark.parametrize("key", ["ventorum_version", "check_suite", "tenuon_version", "capability_key", "checks", "gpu"])
def test_a_cpu_record_with_another_key_is_stale(fake_build, monkeypatch, key, ok, place):
    """Each key of a CPU record counts: a saved ok record selects nothing and a failed one refuses nothing.

    The GPU name is a part of the machine fingerprint, which keys the profile and the parity file.
    """
    from ventorum.hardware import detector, profile

    outcome = {"ok": ok}
    checks = []

    def check():
        checks.append(1)
        return {**(_ok_record_probe() if outcome["ok"] else _failed_record_probe()), "date": "2026-01-01T00:00:00Z"}

    def new_process():
        profile.reset_profile_cache()
        tup.reset_cache()

    monkeypatch.setattr(tup, "run_parity_check", check)
    if place == "profile":
        _profile_with_cpu_record(check())
        assert tup.tuned_tenuon_allowed() is ok
    else:
        try:
            tup.ensure_parity()
        except ValueError:
            assert not ok
        new_process()
    try:
        assert tup.ensure_parity()["parity_ok"] is ok
    except ValueError as exc:
        assert not ok and "no new check ran" in str(exc)
    assert checks == [1]
    # A new process with another value of the key.
    build = tp.probe()
    if key == "ventorum_version":
        monkeypatch.setattr(vt, "__version__", vt.__version__ + ".post1")
    elif key == "check_suite":
        monkeypatch.setattr(tup, "CHECK_SUITE_VERSION", tup.CHECK_SUITE_VERSION + 1)
    elif key == "tenuon_version":
        monkeypatch.setattr(tp, "_result", tp.ProbeResult(ok=True, version="0.7.1", capability_key=build.capability_key))
    elif key == "capability_key":
        monkeypatch.setattr(tp, "_result", tp.ProbeResult(ok=True, version=build.version, capability_key="another-build"))
    elif key == "checks":
        monkeypatch.setattr(tup, "_CHECKS", {**tup._CHECKS, "new.kernel": lambda: 0.0})
    else:
        monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test-fingerprint-with-another-gpu")
    outcome["ok"] = True
    new_process()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # A profile of another machine gives a warning.
        assert tup.tuned_tenuon_allowed() is False
        assert "tenuon" not in {V.kernel_backend_for(kernel) for kernel in V.KERNELS}
        V.set_kernel_backend("tenuon")
        V.set_kernel_backend("tenuon")
        assert checks == [1, 1] and V.get_kernel_backend() == "tenuon"
        # The new record is valid in the next process.
        new_process()
        assert tup.ensure_parity()["parity_ok"] is True
    assert checks == [1, 1]


@pytest.mark.parametrize("passes", [True, False])
def test_a_new_cpu_check_wins_over_the_record_of_the_profile(fake_build, monkeypatch, passes):
    """The last check decides, also when it is not saved: the machine tool of the agents runs one without a write."""
    from ventorum.hardware import tuner

    _profile_with_cpu_record(_failed_record_probe() if passes else _ok_record_probe())
    assert tup.tuned_tenuon_allowed() is not passes
    checks = []

    def check():
        checks.append(1)
        return _ok_record_probe() if passes else _failed_record_probe()

    monkeypatch.setattr(tup, "run_parity_check", check)
    tuner.reset_tenuon_gate()
    try:
        assert ("tenuon" in tuner._available_backends()) is passes
        if passes:
            V.set_kernel_backend("tenuon")
            assert V.get_kernel_backend() == "tenuon"
        else:
            with pytest.raises(ValueError, match="RuntimeError: boom.*no new check ran|no new check ran.*RuntimeError: boom"):
                V.set_kernel_backend("tenuon")
            # The tuned entries stop too.
            assert tup.tuned_tenuon_allowed() is False
            assert "tenuon" not in {V.kernel_backend_for(kernel) for kernel in V.KERNELS}
        assert checks == [1]
    finally:
        tuner.reset_tenuon_gate()


def test_a_failed_cpu_record_of_a_saved_tuner_run_is_in_the_profile(fake_build, monkeypatch):
    """After a tuner run saved its failed CPU record, the refusal of the same process names the machine profile."""
    from ventorum.hardware import profile, tuner

    monkeypatch.setattr(tup, "run_parity_check", _failed_record_probe)
    tuner.reset_tenuon_gate()
    try:
        gate = tuner._tenuon_gate()
        with pytest.raises(ValueError, match="in the memory of this process"):
            tup.ensure_parity()
        settings_entry, measurements_entry = tuner._tenuon_profile_keys(gate)
        saved = {"schema": profile.SCHEMA_VERSION, "fingerprint": "test-fingerprint",
                 "settings": {"tenuon": settings_entry}, "measurements": {"tenuon": measurements_entry}}
        profile.save_profile(saved)
        tuner._forget_replaced_parity_entries(saved)
        with pytest.raises(ValueError, match="in the machine profile"):
            tup.ensure_parity()
    finally:
        tuner.reset_tenuon_gate()


def test_tenuon_refusal_from_a_tuner_record_names_the_failure_once(tmp_path, monkeypatch):
    """The refusal from a failed record that the tuner saved in the profile does not repeat the failure prefix."""
    _require_tenuon()
    from ventorum.hardware import profile
    from ventorum.hardware import tuner
    from ventorum.hardware.detector import get_machine_fingerprint

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    monkeypatch.setattr(tup, "run_parity_check", lambda: _failed_record_probe())
    tuner.reset_tenuon_gate()
    try:
        gate = tuner._tenuon_gate(refresh=True)
        assert gate["reason"].startswith("Tenuon parity check failed: ")
        settings_entry, measurements_entry = tuner._tenuon_profile_keys(gate)
        profile.save_profile({"schema": profile.SCHEMA_VERSION, "fingerprint": get_machine_fingerprint(),
                              "settings": {"tenuon": settings_entry}, "measurements": {"tenuon": measurements_entry}})
        profile.reset_profile_cache()
        tup.reset_cache()
        with pytest.raises(ValueError, match="RuntimeError: boom") as info:
            tup.ensure_parity()
        text = str(info.value)
        assert text.lower().count("parity check failed") == 1, text
        assert "no new check ran" in text and "machine profile" in text
    finally:
        tuner.reset_tenuon_gate()
        profile.reset_profile_cache()
        tup.reset_cache()


def test_tenuon_tune_machine_removes_the_parity_file_entry_it_replaced(tmp_path, monkeypatch):
    """A saved tuner run removes the CPU entry of tenuon_parity.json, so the old record never applies again."""
    _require_tenuon()
    import itertools
    from types import SimpleNamespace

    import ventorum as vt
    from ventorum.hardware import detector
    from ventorum.hardware import profile as prof
    from ventorum.hardware import tuner
    from ventorum.utils import parallel as par

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    prof.reset_profile_cache()
    tup.reset_cache()
    monkeypatch.setattr(detector, "scan_hardware", lambda **kw: SimpleNamespace(
        fingerprint="test", public_dict=lambda: {}))
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test")
    monkeypatch.setattr(par, "cpu_cores", lambda: 1)
    monkeypatch.setattr(par, "estimate_panels", lambda *args: 160)
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 2**32)
    monkeypatch.setattr(tuner, "time", SimpleNamespace(perf_counter=itertools.count().__next__))

    def measure_kernels(*args, **kwargs):
        gate = tuner._tenuon_gate()
        return {"tensor": "numpy"}, {"tenuon": gate.get("reason")}

    monkeypatch.setattr(tuner, "_measure_kernels", measure_kernels)
    monkeypatch.setattr(tuner, "_measure_plans", lambda *a, **kw: None)
    monkeypatch.setattr(tuner, "_measure_batch_threads", lambda *a, **kw: (None, {}))
    monkeypatch.setattr(tuner, "_measure_kernel_backend", lambda *a, **kw: (None, {"skipped": "test"}))
    monkeypatch.setattr(tuner, "_measure_gpu", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(tuner, "_measure_panel3d", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(tuner, "_measure_chunks", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(tuner, "_gpu_info", lambda: {})
    monkeypatch.setattr(tuner, "_grad_available", lambda: False)
    monkeypatch.setattr(tuner, "_torch_device", lambda: None)
    monkeypatch.setattr(tuner, "_cython_threads", lambda: None)
    monkeypatch.setattr(vt, "analyze", lambda ac, alpha_deg, settings: alpha_deg)
    monkeypatch.setattr(vt, "analyze_sweep", lambda ac, alphas, settings, n_jobs: n_jobs)
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: 1.0)
    calls = []
    outcome = {"ok": False}

    def run():
        calls.append(1)
        return _ok_record_probe() if outcome["ok"] else _failed_record_probe()

    def new_process():
        prof.reset_profile_cache()
        tup.reset_cache()

    monkeypatch.setattr(tup, "run_parity_check", run)
    path = tmp_path / "tenuon_parity.json"
    tuner.reset_tenuon_gate()
    try:
        # A failed CPU record in the file, and a GPU entry that the tuner run does not measure.
        with pytest.raises(ValueError, match="RuntimeError: boom"):
            tup.ensure_parity()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["gpu"] = {"version": "0.7.0", "capability_key": "k", "fingerprint": "test", "gpu": "Test GPU",
                       **_suite_keys(), "record": {"parity": "ok"}}
        path.write_text(json.dumps(data), encoding="utf-8")
        new_process()
        # The check passes now. A run without save does not touch the file.
        outcome["ok"] = True
        tuner.tune_machine(quick=True, save=False, verbose=False)
        assert set(json.loads(path.read_text(encoding="utf-8"))) == {"schema", "cpu", "gpu"}
        new_process()
        tuner.reset_tenuon_gate()
        tuner.tune_machine(quick=True, save=True, verbose=False)
        assert len(calls) == 3
        assert set(json.loads(path.read_text(encoding="utf-8"))) == {"schema", "gpu"}
        assert prof.read_profile()["settings"]["tenuon"]["parity_ok"] is True
        # With the profile ignored, the old failed CPU record does not apply again: the check runs.
        monkeypatch.setenv("VENTORUM_DISABLE_AUTOTUNE", "1")
        new_process()
        assert tup.ensure_parity()["parity_ok"] is True
        assert len(calls) == 4
    finally:
        tuner.reset_tenuon_gate()
        new_process()


def test_tenuon_tune_machine_remeasures_and_replaces_failed_record(tmp_path, monkeypatch):
    """A tuner run runs the parity check again and replaces a saved failed record."""
    _require_tenuon()
    from types import SimpleNamespace

    import ventorum as vt
    from ventorum.hardware import detector
    from ventorum.hardware import profile as prof
    from ventorum.hardware import tuner
    from ventorum.utils import parallel as par

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    prof.reset_profile_cache()
    tup.reset_cache()
    monkeypatch.setattr(detector, "scan_hardware", lambda **kw: SimpleNamespace(
        fingerprint="test", public_dict=lambda: {}))
    monkeypatch.setattr(detector, "get_machine_fingerprint", lambda: "test")
    monkeypatch.setattr(par, "cpu_cores", lambda: 1)
    monkeypatch.setattr(par, "estimate_panels", lambda *args: 160)
    monkeypatch.setattr(detector, "_available_memory_bytes", lambda: 2**32)
    monkeypatch.setattr(tuner, "time", SimpleNamespace(perf_counter=iter(range(200)).__next__))

    def measure_kernels(*args, **kwargs):
        gate = tuner._tenuon_gate()
        return {"tensor": "numpy"}, {"tenuon": gate.get("reason")}

    monkeypatch.setattr(tuner, "_measure_kernels", measure_kernels)
    monkeypatch.setattr(tuner, "_measure_plans", lambda *a, **kw: None)
    monkeypatch.setattr(tuner, "_measure_batch_threads", lambda *a, **kw: (None, {}))
    monkeypatch.setattr(tuner, "_measure_kernel_backend", lambda *a, **kw: (None, {"skipped": "test"}))
    monkeypatch.setattr(tuner, "_measure_gpu", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(tuner, "_measure_panel3d", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(tuner, "_measure_chunks", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(tuner, "_gpu_info", lambda: {})
    monkeypatch.setattr(tuner, "_grad_available", lambda: False)
    monkeypatch.setattr(tuner, "_torch_device", lambda: None)
    monkeypatch.setattr(tuner, "_cython_threads", lambda: None)
    monkeypatch.setattr(vt, "analyze", lambda ac, alpha_deg, settings: alpha_deg)
    monkeypatch.setattr(vt, "analyze_sweep", lambda ac, alphas, settings, n_jobs: n_jobs)
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: 1.0)
    calls = []

    def failing():
        calls.append(1)
        return _failed_record_probe()

    monkeypatch.setattr(tup, "run_parity_check", failing)
    tuner.reset_tenuon_gate()
    try:
        # A failed record is saved first; the next tuner run must measure again.
        with pytest.raises(ValueError, match="RuntimeError: boom"):
            tup.ensure_parity()
        assert len(calls) == 1
        assert (tmp_path / "tenuon_parity.json").exists()
        prof.reset_profile_cache()
        tup.reset_cache()
        # Also seed an old ok gate cache to check that tune_machine forgets it.
        tuner._tenuon_gate_cache = {
            "available": True, "version": tp.probe().version, "capabilities": {},
            "capability_key": tp.probe().capability_key, "parity_ok": True, "checks": tup.check_names(),
            "max_rel": {}, "tolerance": {}, "failed": {}, "seconds": 0.0, "reason": None,
        }
        data = tuner.tune_machine(quick=True, save=True, verbose=False)
        assert len(calls) == 2
        assert data["settings"]["tenuon"]["parity_ok"] is False
        assert data["measurements"]["tenuon"]["parity_ok"] is False
        assert "RuntimeError: boom" in data["settings"]["tenuon"]["reason"]
        saved = prof.read_profile()
        assert saved["schema"] == prof.SCHEMA_VERSION
        assert saved["settings"]["tenuon"]["parity_ok"] is False
        assert saved["settings"]["tenuon"]["failed"] == {"vortex.tensor": "RuntimeError: boom"}
        assert "RuntimeError: boom" in saved["settings"]["tenuon"]["reason"]
        assert "RuntimeError: boom" in saved["measurements"]["tenuon"]["reason"]
    finally:
        tuner.reset_tenuon_gate()
        prof.reset_profile_cache()
        tup.reset_cache()


def test_tenuon_parity_gate_covers_ring_and_panel2d_kernels(fresh_probe, monkeypatch):
    """The parity gate exercises every ring wrapper and every 2D panel wrapper."""
    _require_tenuon()
    from ventorum.aero import vortex_ring_tenuon as vrt
    from ventorum.panel2d import kernels_tenuon as ktn

    ring_names = (
        "ring_velocity_tenuon", "ring_velocity_sum_tenuon", "ring_normal_influence_tenuon",
        "ring_normal_sum_tenuon", "steady_wake_velocity_tenuon", "steady_wake_normal_influence_tenuon",
    )
    panel_names = (
        "vortex_stream_matrix_parts", "body_source_stream_matrix", "wake_source_stream_matrix",
        "velocity_matrices_parts", "vortex_velocity", "reduce_stations_steps", "reduce_right_side",
        "recover", "check_residual", "newton_matrix_inplace",
    )
    assert "ring.kernels" in tup.check_names()
    calls = []

    def counted(module_name, name, real):
        def wrapper(*args, **kwargs):
            calls.append((module_name, name))
            return real(*args, **kwargs)

        return wrapper

    for name in ring_names:
        monkeypatch.setattr(vrt, name, counted("ring", name, getattr(vrt, name)))
    for name in panel_names:
        monkeypatch.setattr(ktn, name, counted("panel2d", name, getattr(ktn, name)))
    record = tup.run_parity_check()
    assert record["parity_ok"], record["failed"]
    assert all(value <= record["tolerance"][name] for name, value in record["max_rel"].items())
    for name in ring_names:
        assert ("ring", name) in calls
    for name in panel_names:
        assert ("panel2d", name) in calls


def _ring_case():
    """Return a small set of straight and bent rings and evaluation points."""
    rng = np.random.default_rng(404)
    m, n = 19, 12
    P = rng.uniform(-1.5, 4.0, size=(m, 3))
    normals = rng.normal(size=(m, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    y = np.linspace(-2.0, 2.0, n)
    c0 = np.column_stack((np.zeros(n), y, 0.05 * y))
    c1 = c0 + np.array([0.0, 0.35, 0.02])
    c2 = c1 + np.array([0.9, 0.0, -0.03])
    c3 = c0 + np.array([0.9, 0.0, -0.03])
    corners = np.stack((c0, c1, c2, c3), axis=1)
    gamma = rng.normal(size=n)
    k_max = 3
    side_nodes = np.zeros((n, 2, k_max, 3), dtype=np.float64)
    side_counts = np.zeros((n, 2), dtype=np.int64)
    for j in range(0, n, 2):
        cnt_r = (j % 3) + 1
        cnt_l = ((j + 1) % 3) + 1
        side_counts[j, 0] = cnt_r
        side_counts[j, 1] = cnt_l
        for s in range(cnt_r):
            frac = (s + 1) / (cnt_r + 1)
            side_nodes[j, 0, s] = (1.0 - frac) * c1[j] + frac * c2[j] + np.array([0.0, 0.02, 0.04 * (s + 1)])
        for s in range(cnt_l):
            frac = (s + 1) / (cnt_l + 1)
            side_nodes[j, 1, s] = (1.0 - frac) * c3[j] + frac * c0[j] + np.array([0.0, -0.02, -0.03 * (s + 1)])
    return rng, P, normals, corners, gamma, side_nodes, side_counts, n


def test_tenuon_ring_kernels_equal_numpy(fresh_probe, restore_kernel_backend):
    """Ring velocity, sum, normal influence and fused normal sum equal the numpy reference."""
    _require_tenuon()
    from ventorum.aero import vortex_ring as VR

    rng, P, normals, corners, gamma, side_nodes, side_counts, n = _ring_case()
    m = P.shape[0]
    rc_cases = [
        0.03,
        rng.uniform(0.01, 0.05, size=n),
        rng.uniform(0.01, 0.05, size=(m, n)),
        VR._PreparedRingCore(rng.uniform(0.01, 0.05, size=4), m, n, backend="tenuon"),
        VR._PreparedRingCore(rng.uniform(0.01, 0.05, size=(m, 4)), m, n, backend="tenuon"),
    ]
    for rc_tn in rc_cases:
        rc_ref = rc_tn.numpy_radii(n) if isinstance(rc_tn, VR._PreparedRingCore) else rc_tn
        for bent in (False, True):
            kw = {"side_nodes": side_nodes, "side_counts": side_counts} if bent else {}
            vs_ref = VR._ring_velocity_sum(P, corners, rc_ref, gamma, backend="numpy", **kw)
            vs_tn = VR._ring_velocity_sum(P, corners, rc_tn, gamma, backend="tenuon", **kw)
            _assert_roundoff(vs_tn, vs_ref, factor=2048.0)
            ni_ref = VR.ring_normal_influence(P, normals, corners, rc_ref, backend="numpy", **kw)
            ni_tn = VR.ring_normal_influence(P, normals, corners, rc_tn, backend="tenuon", **kw)
            _assert_roundoff(ni_tn, ni_ref, factor=2048.0)
            if not isinstance(rc_tn, VR._PreparedRingCore):
                vt_ref = VR.ring_velocity(P, corners, rc_ref, backend="numpy", **kw)
                vt_tn = VR.ring_velocity(P, corners, rc_tn, backend="tenuon", **kw)
                _assert_roundoff(vt_tn, vt_ref, factor=2048.0)

    # Fused normal-projection sum, straight rings, against the numpy tensor contract.
    rc = rng.uniform(0.01, 0.05, size=n)
    from ventorum.aero import vortex_ring_tenuon as vrt

    rc2, _ = vrt.pack_rc2(rc, m, n)
    ref_sum = np.einsum("mnk,n->mk", VR.ring_velocity(P, corners, rc, backend="numpy"), gamma)
    ref_dot = ref_sum[:, 0] * normals[:, 0] + ref_sum[:, 1] * normals[:, 1] + ref_sum[:, 2] * normals[:, 2]
    _assert_roundoff(vrt.ring_normal_sum_tenuon(P, normals, corners, gamma, rc2), ref_dot, factor=2048.0)


def test_tenuon_steady_wake_kernels_and_2d_fallback(fresh_probe, restore_kernel_backend, monkeypatch):
    """Steady-wake kernels equal numpy for scalar and 1-D rc; 2-D rc uses the Numba fallback."""
    _require_tenuon()
    from ventorum.aero import vortex_ring as VR
    from ventorum.aero import vortex_ring_tenuon as vrt

    rng, P, normals, corners, gamma, side_nodes, side_counts, n = _ring_case()
    m = P.shape[0]
    c2, c3 = corners[:, 2], corners[:, 3]
    wake_dir = np.array([1.0, 0.0, 0.05])
    wake_dir /= np.linalg.norm(wake_dir)
    for rc_w in (0.04, rng.uniform(0.01, 0.05, size=n)):
        sw_ref = VR.steady_wake_velocity(P, c3, c2, wake_dir, rc_w, backend="numpy")
        sw_tn = VR.steady_wake_velocity(P, c3, c2, wake_dir, rc_w, backend="tenuon")
        _assert_roundoff(sw_tn, sw_ref, factor=2048.0)
        sn_ref = VR.steady_wake_normal_influence(P, normals, c3, c2, wake_dir, rc_w, backend="numpy")
        sn_tn = VR.steady_wake_normal_influence(P, normals, c3, c2, wake_dir, rc_w, backend="tenuon")
        _assert_roundoff(sn_tn, sn_ref, factor=2048.0)

    # 2-D per-target core radii take the Numba fallback in the steady-wake kernels.
    rc_2d = rng.uniform(0.01, 0.05, size=(m, n))

    def _no_tenuon(*args, **kwargs):
        raise AssertionError("the steady-wake 2-D rc path must not call the 1-D Tenuon kernel")

    monkeypatch.setattr(vrt, "steady_wake_velocity_tenuon", _no_tenuon)
    monkeypatch.setattr(vrt, "steady_wake_normal_influence_tenuon", _no_tenuon)
    sw_ref = VR.steady_wake_velocity(P, c3, c2, wake_dir, rc_2d, backend="numpy")
    sw_tn = VR.steady_wake_velocity(P, c3, c2, wake_dir, rc_2d, backend="tenuon")
    _assert_roundoff(sw_tn, sw_ref, factor=2048.0)
    sn_ref = VR.steady_wake_normal_influence(P, normals, c3, c2, wake_dir, rc_2d, backend="numpy")
    sn_tn = VR.steady_wake_normal_influence(P, normals, c3, c2, wake_dir, rc_2d, backend="tenuon")
    _assert_roundoff(sn_tn, sn_ref, factor=2048.0)


def test_tenuon_ring_backend_default_unchanged(restore_kernel_backend):
    """Without a forced Tenuon selection the ring backend stays numpy or numba."""
    from ventorum.aero import vortex_ring as VR

    tp.probe()
    V._kernel_backend = "auto"
    expected = "numba" if vnb.HAVE_NUMBA else "numpy"
    assert VR._ring_backend() == expected
    V._kernel_backend = "numpy"
    assert VR._ring_backend() == "numpy"
    assert VR.ring_velocity(np.ones((2, 3)), np.zeros((1, 4, 3)) + np.array([0.0, 1.0, 0.0]), 0.1,
                            backend="numpy").shape == (2, 1, 3)


@pytest.mark.parametrize("with_ground", [False, True])
def test_tenuon_uvlm_time_and_harmonic_rings_equal_numpy(fresh_probe, restore_kernel_backend, with_ground):
    """Time-domain and harmonic ring solves with the Tenuon ring backend equal the numpy path."""
    _require_tenuon()
    from ventorum.solvers.relaxed_wake import relax_wake  # noqa: F401 - import check
    from ventorum.unsteady.harmonic import _solve_harmonic_rings
    from ventorum.unsteady.timedomain import _solve_time_rings

    ac = _wing_and_tail(n_panels=4)
    ac.compute_reference_values()
    st = vt.SolverSettings(n_panels=4, n_chord=2, solver_type="vlm")
    lat = build_lattice(ac, st, collocation="vlm")
    cond = vt.FlightCondition(V_inf=25.0, alpha=np.radians(3.5))
    ground = (
        make_ground_plane(lat, 1.2, cond.alpha, 0.0, np.radians(2.0), height_ref="min")
        if with_ground else None
    )
    dt = 0.02
    n_steps = 3
    def theta(t):
        return np.radians(2.0) * np.sin(2.0 * np.pi * t / (n_steps * dt))

    common = dict(S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref, ref_point=ac.ref_point,
                  theta=theta, n_steps=n_steps, dt=dt, ground=ground)
    t_ref = _solve_time_rings(lat, cond, backend="numpy", **common)
    t_tn = _solve_time_rings(lat, cond, backend="tenuon", **common)
    assert np.allclose(t_tn.CL, t_ref.CL, rtol=1e-11, atol=1e-12)
    assert np.allclose(t_tn.CD, t_ref.CD, rtol=1e-11, atol=1e-12)
    assert np.allclose(t_tn.Cm, t_ref.Cm, rtol=1e-11, atol=1e-12)

    h_common = dict(S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref, ground=ground, ref_point=ac.ref_point)
    V.set_kernel_backend("numpy")
    h_ref = _solve_harmonic_rings(lat, cond, [0.1, 0.4], **h_common)
    V.set_kernel_backend("tenuon")
    h_tn = _solve_harmonic_rings(lat, cond, [0.1, 0.4], **h_common)
    for key in ("CL", "CD", "Cm"):
        assert np.allclose(getattr(h_tn.pitch, key), getattr(h_ref.pitch, key), rtol=1e-11, atol=1e-12)
        assert np.allclose(getattr(h_tn.heave, key), getattr(h_ref.heave, key), rtol=1e-11, atol=1e-12)


def test_tenuon_tail_contour_fallback_and_wake_rhs(fresh_probe, restore_kernel_backend):
    """The displaced tail contour keeps Numba under the Tenuon ring backend and wake rhs matches."""
    _require_tenuon()
    from ventorum.unsteady import tail as tail_mod
    from ventorum.unsteady.timedomain import _wake_normal_rhs

    a = np.linspace(0.5, 2.0, 5)
    rho2 = np.full_like(a, 0.04)
    V.set_kernel_backend("numpy")
    ref = tail_mod._displaced_contour_integrals(a, rho2, 0.7)
    V.set_kernel_backend("tenuon")
    got = tail_mod._displaced_contour_integrals(a, rho2, 0.7)
    _assert_roundoff(got, ref, factor=2048.0)

    rng = np.random.default_rng(99)
    m, n_rows, n_strips = 8, 3, 4
    cp = rng.uniform(-1.0, 1.0, size=(m, 3))
    normals = rng.normal(size=(m, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    corners = rng.uniform(-1.0, 1.0, size=(n_rows, n_strips, 4, 3))
    corners[:, :, 1] += np.array([0.4, 0.0, 0.0])
    corners[:, :, 2] += np.array([0.4, 0.0, 0.0])
    corners[:, :, 3] += np.array([0.0, 0.4, 0.0])
    gamma = rng.normal(size=(n_rows, n_strips))
    rc = rng.uniform(0.02, 0.08, size=(n_strips,))
    ref_rhs = _wake_normal_rhs(cp, normals, corners, gamma, n_rows, rc, ground=None, backend="numpy")
    tn_rhs = _wake_normal_rhs(cp, normals, corners, gamma, n_rows, rc, ground=None, backend="tenuon")
    _assert_roundoff(tn_rhs, ref_rhs, factor=4096.0)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("tensor", [False, True])
def test_tenuon_polyline_diff_equals_numpy(fresh_probe, restore_kernel_backend, grouped, tensor):
    """Curved-wake path correction equals the numpy reference (grouped cores, eval and tensor)."""
    _require_tenuon()
    from ventorum.aero import vortex_tenuon as vtn
    from ventorum.aero._wake_paths import _difference

    rng = np.random.default_rng(1234)
    m, n_path, n_node, n_edge = 10, 4, 5, 6
    points = rng.uniform(-1.0, 2.0, size=(m, 3))
    group = np.zeros(m, dtype=np.int64) if not grouped else (np.arange(m) % 2).astype(np.int64)
    extra = np.zeros(m) if not grouped else rng.uniform(0.001, 0.004, size=m)
    paths = rng.uniform(-1.0, 2.0, size=(n_path, n_node, 3))
    edge = np.array([0, 1, 2, 3, 0, 1], dtype=np.int64)
    src = np.zeros(n_edge, dtype=np.int64) if not grouped else np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
    rc2 = rng.uniform(0.001, 0.004, size=n_edge)
    direction = np.array([1.0, 0.0, 0.1])
    direction /= np.linalg.norm(direction)
    weight = np.ones(n_edge) if tensor else rng.normal(size=n_edge)
    ref = _difference(points, group, extra, paths, edge, src, rc2, direction, weight, tensor)
    if tensor:
        new = vtn.polyline_diff_tensor_kernel(points, group, extra, paths, edge, src, rc2, direction)
    else:
        new = vtn.polyline_diff_eval_kernel(points, group, extra, paths, edge, src, rc2, direction, weight)
    _assert_roundoff(new, ref, factor=2048.0)


@pytest.mark.parametrize("ground_h", [None, 1.5])
def test_tenuon_relaxed_wake_end_to_end(fresh_probe, restore_kernel_backend, ground_h):
    """Relaxed wake end to end, free air and ground effect, with Tenuon equals the numpy path."""
    _require_tenuon()
    import warnings

    from ventorum.solvers.relaxed_wake import relax_wake

    wing = vt.LiftingSurface(
        name="wing", semi_span=3.0, n_panels=4,
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.7)],
    )
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    cond = vt.FlightCondition(V_inf=25.0, alpha=np.radians(3.5), h=ground_h)
    st = vt.SolverSettings(n_panels=4, n_chord=2, solver_type="vlm")
    V.set_kernel_backend("numpy")
    sol_ref = vt.analyze(ac, cond, st)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rw_ref = relax_wake(sol_ref, length=1.0, max_iterations=2)
    V.set_kernel_backend("tenuon")
    sol_tn = vt.analyze(ac, cond, st)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rw_tn = relax_wake(sol_tn, length=1.0, max_iterations=2)
    for name in ("CL", "CDi", "Cm"):
        assert getattr(rw_tn.totals, name) == pytest.approx(getattr(rw_ref.totals, name), rel=1e-10, abs=1e-13)
    assert np.allclose(rw_tn.nodes[0], rw_ref.nodes[0], rtol=0.0, atol=1e-12)


def test_tenuon_polyline_diff_default_path_bits_unchanged(restore_kernel_backend):
    """With Tenuon installed and not selected the relaxed-wake path keeps its bits."""
    from ventorum.solvers.relaxed_wake import relax_wake

    wing = vt.LiftingSurface(
        name="wing", semi_span=3.0, n_panels=4,
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.7)],
    )
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    cond = vt.FlightCondition(V_inf=25.0, alpha=np.radians(3.5))
    st = vt.SolverSettings(n_panels=4, n_chord=2, solver_type="vlm")
    import warnings

    V.set_kernel_backend("numba")
    sol1 = vt.analyze(ac, cond, st)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rw1 = relax_wake(sol1, length=1.0, max_iterations=2)
    # Importing Tenuon through the probe must not change the default path.
    tp.probe()
    V.set_kernel_backend("numba")
    sol2 = vt.analyze(ac, cond, st)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rw2 = relax_wake(sol2, length=1.0, max_iterations=2)
    assert np.array_equal(rw1.gamma, rw2.gamma)
    assert np.array_equal(rw1.nodes[0], rw2.nodes[0])
    assert rw1.totals.to_dict() == rw2.totals.to_dict()


def _vjp_inputs():
    rng = np.random.default_rng(555)
    m, n, nu = 31, 11, 5
    P = rng.uniform(-2.0, 2.0, size=(m, 3))
    X = rng.normal(size=(m, 3))
    a = rng.uniform(-2.0, 2.0, size=(n, 3))
    b = rng.uniform(-2.0, 2.0, size=(n, 3))
    at = rng.uniform(-2.0, 2.0, size=(n, 3))
    bt = rng.uniform(-2.0, 2.0, size=(n, 3))
    ak = rng.uniform(-2.0, 2.0, size=(n, 3))
    bk = rng.uniform(-2.0, 2.0, size=(n, 3))
    ae = rng.uniform(-2.0, 2.0, size=(n, 3))
    be = rng.uniform(-2.0, 2.0, size=(n, 3))
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rc2s = rng.uniform(5e-3, 5e-2, size=n)
    tgrc2 = rng.uniform(5e-3, 5e-2, size=m)
    sg = (np.arange(n) % 2).astype(np.int64)
    tg = (np.arange(m) % 2).astype(np.int64)
    own = (np.arange(m) % 5).astype(np.int64)
    sp = (np.arange(n) % 5).astype(np.int64)
    edge = (np.arange(m) % 7).astype(np.int64)
    sea = ((np.arange(n) * 2) % 7).astype(np.int64)
    seb = ((np.arange(n) * 2 + 1) % 7).astype(np.int64)
    seka = ((np.arange(n) * 3) % 7).astype(np.int64)
    sekb = ((np.arange(n) * 3 + 2) % 7).astype(np.int64)
    s = rng.normal(size=n)
    col = (np.arange(n) % nu).astype(np.int64)
    W = rng.normal(size=(m, nu))
    kfl = (np.arange(n) % 3 != 0).astype(np.int8)
    ak[kfl == 0] = at[kfl == 0]
    bk[kfl == 0] = bt[kfl == 0]
    nxt = np.zeros(n, dtype=np.int8)
    nxt[1:-1:4] = 1
    kink5 = (ak, bk, kfl, seka, sekb)
    kink8 = (ak, bk, kfl, seka, sekb, ae, be, nxt)
    bd = (P, X, a, b, at, bt, d, rc2s, tgrc2, sg, tg, own, sp, edge, sea, seb, s, col, nu)
    q = rng.normal(size=(m, 3))
    qn = rng.normal(size=(m, 3))
    p = rng.normal(size=(n, 3))
    gamma = rng.normal(size=n)
    gdir = np.array([1.0, 0.0, 0.0])
    gw = rng.normal(size=m)
    return bd, W, kink5, kink8, (q, qn, p, gamma, gdir, rc2s, tgrc2, sg, tg, gw)


@pytest.mark.parametrize("use_tg", [False, True])
def test_tenuon_vjp_direct_parity(fresh_probe, use_tg):
    """Masked-polyline forward/VJP and Trefftz forward/VJP equal the numpy implementation."""
    _require_tenuon()
    from ventorum.sensitivity import kernels as K

    bd, W, kink5, kink8, tz = _vjp_inputs()
    f_ref, v_ref, tf_ref, tv_ref = K._cpu_impl("numpy")
    f_tn, v_tn, tf_tn, tv_tn = K._cpu_impl("tenuon")
    for mode in (0, 1):
        for kin in (None, kink5, kink8):
            args = (mode, *bd, use_tg, kin)
            _assert_roundoff(f_tn(*args), f_ref(*args), factor=2048.0)
    bd_v = bd[:-1]
    for warp in (W, None):
        for kin in (None, kink5, kink8):
            args = (*bd_v, warp, use_tg, kin)
            for got, ref in zip(v_tn(*args), v_ref(*args)):
                _assert_roundoff(got, ref, factor=2048.0)
    q, qn, p, gamma, gdir, rc2s, tgrc2, sg, tg, gw = tz
    args_t = (q, qn, p, gamma, gdir, rc2s, tgrc2, sg, tg, use_tg)
    _assert_roundoff(tf_tn(*args_t), tf_ref(*args_t), factor=2048.0)
    for got, ref in zip(tv_tn(*args_t, gw), tv_ref(*args_t, gw)):
        _assert_roundoff(got, ref, factor=2048.0)


def test_tenuon_vjp_thread_determinism(fresh_probe):
    """Forward and VJP kernels give bitwise the same arrays at 1, 2 and 4 threads."""
    _require_tenuon()
    from ventorum.aero import vortex_vjp_tenuon as vtn

    bd, W, kink5, kink8, tz = _vjp_inputs()
    P, X, a, b, at, bt, d, rc2s, tgrc2, sg, tg, own, sp, edge, sea, seb, s, col, nu = bd
    q, qn, p, gamma, gdir, rc2s, tgrc2, sg, tg, gw = tz
    for mode in (0, 1):
        base = vtn.horseshoe_forward(
            mode, P, X, a, b, at, bt, d, rc2s, tgrc2, sg, tg, own, sp, edge, sea, seb, s, col, nu,
            True, kink8, num_threads=1,
        )
        for nt in (2, 4):
            got = vtn.horseshoe_forward(
                mode, P, X, a, b, at, bt, d, rc2s, tgrc2, sg, tg, own, sp, edge, sea, seb, s, col, nu,
                True, kink8, num_threads=nt,
            )
            assert np.array_equal(base, got), (mode, nt)
    base_v = vtn.horseshoe_vjp(
        P, X, a, b, at, bt, d, rc2s, tgrc2, sg, tg, own, sp, edge, sea, seb, s, col, W, True, kink8,
        num_threads=1,
    )
    base_tf = vtn.trefftz_forward(q, qn, p, gamma, gdir, rc2s, tgrc2, sg, tg, True, num_threads=1)
    base_tv = vtn.trefftz_vjp(q, qn, p, gamma, gdir, rc2s, tgrc2, sg, tg, True, gw, num_threads=1)
    for nt in (2, 4):
        got_v = vtn.horseshoe_vjp(
            P, X, a, b, at, bt, d, rc2s, tgrc2, sg, tg, own, sp, edge, sea, seb, s, col, W, True, kink8,
            num_threads=nt,
        )
        for x1, xn in zip(base_v, got_v):
            assert np.array_equal(x1, xn), nt
        assert np.array_equal(
            base_tf, vtn.trefftz_forward(q, qn, p, gamma, gdir, rc2s, tgrc2, sg, tg, True, num_threads=nt)
        )
        got_tv = vtn.trefftz_vjp(q, qn, p, gamma, gdir, rc2s, tgrc2, sg, tg, True, gw, num_threads=nt)
        for x1, xn in zip(base_tv, got_tv):
            assert np.array_equal(x1, xn), nt


def _panel_wing():
    from ventorum.airfoil import airfoil
    from ventorum.panel3d.mesh import mesh_lifting_surface

    wing = vt.LiftingSurface(
        name="wing", semi_span=3.0, is_symmetric=True,
        sections=[
            vt.WingSection(y_frac=0.0, chord=1.0, shape="2412"),
            vt.WingSection(y_frac=1.0, chord=0.6, shape="2412"),
        ],
    )
    mesh = mesh_lifting_surface(wing, airfoil("2412").coords, n_chord=4, n_span=3, half=True)
    return wing, mesh


def _assert_allclose_roundoff(new, ref, factor=4096.0):
    """Assert that arrays agree with an element-wise round-off tolerance."""
    new = np.asarray(new)
    ref = np.asarray(ref)
    assert new.shape == ref.shape
    scale = float(np.max(np.abs(ref))) if ref.size else 0.0
    bound = factor * _EPS * scale
    diff = float(np.max(np.abs(new - ref))) if ref.size else 0.0
    assert diff <= bound, f"max |new - ref| = {diff:.3e} > {bound:.3e}"


@pytest.mark.parametrize("far_ratio", [5.0, 6.0, np.inf])
def test_tenuon_panel3d_kernels_equal_numpy(fresh_probe, far_ratio):
    """3D panel kernels equal the numpy reference at far ratios 5, 6 and inf."""
    _require_tenuon()
    from ventorum.panel3d import kernels as pk
    from ventorum.panel3d import kernels_tenuon as pkt

    _, mesh = _panel_wing()
    panels = mesh.nodes[mesh.panels]
    rng = np.random.default_rng(17)
    pts = panels.mean(axis=1) + rng.normal(scale=0.05, size=(len(panels), 3))
    sigma = np.linspace(-0.5, 0.5, len(panels))
    sigma2 = np.column_stack((sigma, 0.5 * sigma))

    b_ref, c_ref = pk.influence_matrices_backend(pts, panels, backend="numpy", far_ratio=far_ratio)
    b_tn, c_tn = pkt.influence_matrices_tenuon(pts, panels, far_ratio=far_ratio)
    _assert_allclose_roundoff(b_tn, b_ref)
    _assert_allclose_roundoff(c_tn, c_ref)
    b_tn2, c_tn2 = pk.influence_matrices_backend(pts, panels, backend="tenuon", far_ratio=far_ratio)
    _assert_allclose_roundoff(b_tn2, b_ref)
    _assert_allclose_roundoff(c_tn2, c_ref)

    _assert_allclose_roundoff(
        pkt.doublet_pair_matrix_tenuon(pts, panels, None, far_ratio=far_ratio),
        pk.doublet_potential(pts, panels, far_ratio=far_ratio),
    )
    panels_b = panels[:, ::-1, :].copy()
    panels_b[:, :, 1] *= -1.0
    _assert_allclose_roundoff(
        pkt.doublet_pair_matrix_tenuon(pts, panels, panels_b, -1.0, far_ratio=far_ratio),
        pk.doublet_pair_matrix(pts, panels, panels_b, -1.0, far_ratio=far_ratio),
    )
    for sig in (sigma, sigma2):
        _assert_allclose_roundoff(
            pkt.source_rhs_tenuon(pts, panels, sig, far_ratio=far_ratio),
            pk.source_rhs(pts, panels, sig, far_ratio=far_ratio),
        )
        if sig.ndim == 1:
            _assert_allclose_roundoff(
                pkt.source_pair_rhs_tenuon(pts, panels, None, 1.0, sig, far_ratio=far_ratio),
                pk.source_pair_rhs(pts, panels, None, 1.0, sig, far_ratio=far_ratio),
            )
        _assert_allclose_roundoff(
            pkt.source_pair_rhs_tenuon(pts, panels, panels_b, -1.0, sig, far_ratio=far_ratio),
            pk.source_pair_rhs(pts, panels, panels_b, -1.0, sig, far_ratio=far_ratio),
        )
        c_pair, r_pair = pkt.pair_system_tenuon(pts, panels, panels_b, -1.0, sig, far_ratio=far_ratio)
        c_ref2, r_ref2 = pk.pair_system(pts, panels, panels_b, -1.0, sig, far_ratio=far_ratio)
        _assert_allclose_roundoff(c_pair, c_ref2)
        _assert_allclose_roundoff(r_pair, r_ref2)
        c_pair_none, r_pair_none = pkt.pair_system_tenuon(pts, panels, None, 1.0, sig, far_ratio=far_ratio)
        c_ref3, r_ref3 = pk.pair_system(pts, panels, None, 1.0, sig, far_ratio=far_ratio)
        _assert_allclose_roundoff(c_pair_none, c_ref3)
        _assert_allclose_roundoff(r_pair_none, r_ref3)

    image = panels.copy()
    image[:, :, 2] = -2.0 - image[:, :, 2]
    mirror = panels_b
    image_m = mirror.copy()
    image_m[:, :, 2] = -2.0 - image_m[:, :, 2]
    sets = [panels, mirror, image, image_m]
    ref_sets = sum(pk.doublet_potential(pts, p, far_ratio=far_ratio) for p in sets)
    _assert_allclose_roundoff(pkt.doublet_pair_sets_tenuon(pts, sets, far_ratio=far_ratio), ref_sets)

    _assert_allclose_roundoff(
        pkt.source_velocity_tenuon(pts, panels, far_ratio=far_ratio),
        pk.source_velocity(pts, panels, far_ratio=far_ratio),
    )
    _assert_allclose_roundoff(
        pkt.doublet_velocity_tenuon(pts, panels, far_ratio=far_ratio),
        pk.doublet_velocity(pts, panels, far_ratio=far_ratio),
    )
    a = rng.normal(size=(7, 9))
    b = rng.normal(size=(7, 9))
    assert np.array_equal(pkt.copy_to_fortran_tenuon(a), np.array(a, order="F", copy=True))
    assert np.array_equal(pkt.add_to_fortran_tenuon(a, b), np.add(a, b, order="F"))
    out = np.empty(a.shape, dtype=np.float64, order="F")
    res = pkt.copy_to_fortran_tenuon(a, out=out)
    assert res is out and np.array_equal(out, np.array(a, order="F", copy=True))
    out2 = np.empty(a.shape, dtype=np.float64, order="F")
    res2 = pkt.add_to_fortran_tenuon(a, b, out=out2)
    assert res2 is out2 and np.array_equal(out2, np.add(a, b, order="F"))


@pytest.mark.parametrize("case", ["free", "ground", "pressure"])
def test_tenuon_panel3d_solver_matches_reference(fresh_probe, case):
    """Steady 3D panel solve, free air, ground effect and pressure Kutta equal the reference."""
    _require_tenuon()
    from ventorum.panel3d.solver import PanelSolver

    _, mesh = _panel_wing()
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=1.5 if case == "ground" else None)
    kutta = "pressure" if case == "pressure" else "morino"
    ref_backend = "numba" if case == "ground" else "numpy"
    sol_ref = PanelSolver(mesh, backend=ref_backend, kutta=kutta).solve(cond)
    sol_tn = PanelSolver(mesh, backend="tenuon", kutta=kutta).solve(cond)
    for name in ("CL", "CDi_trefftz", "Cm"):
        assert getattr(sol_tn, name) == pytest.approx(getattr(sol_ref, name), rel=2e-11, abs=1e-13)


def test_tenuon_panel3d_unsteady_velocity_and_viscous_maps(fresh_probe):
    """Unsteady wake matrix (free and ground), relaxation and strip maps equal the reference."""
    _require_tenuon()
    from ventorum.aero.system import GroundPlane
    from ventorum.panel3d.images import ground_plane_parameters
    from ventorum.panel3d.relaxation import _velocity as relax_velocity
    from ventorum.panel3d.solver import PanelSolver
    from ventorum.panel3d.unsteady import _PanelStepper
    from ventorum.viscous.strip_panel import _axial_velocity, _split_maps, _wake_sources

    wing, mesh = _panel_wing()
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    cond_g = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=1.5)
    planes = [
        (None, cond),
        (GroundPlane(*ground_plane_parameters(cond_g, np.zeros(3))), cond_g),
    ]
    for ground, cond_i in planes:
        s_ref = PanelSolver(mesh, backend="numba")
        s_tn = PanelSolver(mesh, backend="tenuon")
        strip_area = np.ones(s_ref._full_wake.wake_up.shape, dtype=np.float64)
        dt = 0.01
        kw = {"ground": ground} if ground is not None else {}
        u_ref = _PanelStepper(s_ref, cond_i, dt=dt, strip_area=strip_area, **kw)
        u_tn = _PanelStepper(s_tn, cond_i, dt=dt, strip_area=strip_area, **kw)
        panels = mesh.nodes[mesh.panels]
        d_ref = u_ref._wake_matrix(panels)
        d_tn = u_tn._wake_matrix(panels)
        _assert_allclose_roundoff(d_tn, d_ref)
        l_ref = u_ref.advance(pitch=0.0)
        l_tn = u_tn.advance(pitch=0.0)
        _assert_allclose_roundoff(l_tn.mu, l_ref.mu)
        _assert_allclose_roundoff(l_tn.cp, l_ref.cp)

    s_solver_ref = PanelSolver(mesh, backend="numpy")
    s_solver_tn = PanelSolver(mesh, backend="tenuon")
    res_ref = s_solver_ref.solve(cond)
    res_tn = s_solver_tn.solve(cond)
    pts = s_solver_ref.centroids[:6] + np.array([0.05, 0.0, 0.12])
    v_ref = relax_velocity(s_solver_ref, pts, res_ref, s_solver_ref._full_wake, None)
    v_tn = relax_velocity(s_solver_tn, pts, res_tn, s_solver_tn._full_wake, None)
    _assert_allclose_roundoff(v_tn, v_ref)
    wake_s = np.linspace(0.0, 1.0, 3)[None, :].repeat(len(s_solver_ref.wake.p_left), axis=0)
    src_panels = _wake_sources(s_solver_ref.wake, wake_s)
    for direction in (None, np.array([1.0, 0.0, 0.0])):
        ax_s_ref, ax_d_ref = _axial_velocity(s_solver_ref, pts, src_panels, s_solver_ref.wake, direction=direction)
        ax_s_tn, ax_d_tn = _axial_velocity(s_solver_tn, pts, src_panels, s_solver_tn.wake, direction=direction)
        _assert_allclose_roundoff(ax_s_tn, ax_s_ref)
        _assert_allclose_roundoff(ax_d_tn, ax_d_ref)
        split_ref = _split_maps(s_solver_ref, pts, src_panels, s_solver_ref.wake, direction=direction)
        split_tn = _split_maps(s_solver_tn, pts, src_panels, s_solver_tn.wake, direction=direction)
        _assert_allclose_roundoff(split_tn[0], split_ref[0])
        _assert_allclose_roundoff(split_tn[1], split_ref[1])
        for va, vb in zip(split_tn[2], split_ref[2]):
            _assert_allclose_roundoff(va, vb)


def test_tenuon_panel3d_settings_schema_cache_and_helpers(fresh_probe, monkeypatch):
    """SolverSettings accepts tenuon in steady, unsteady and agent schemas; cache key has helpers."""
    _require_tenuon()
    from ventorum.agent.schemas import PANEL_SETTINGS_PROPS
    from ventorum.panel3d import kernels_tenuon as pkt
    from ventorum.solvers import panel3d as sp
    from ventorum.unsteady._panel import prepare_panel

    assert "tenuon" in PANEL_SETTINGS_PROPS["panel_backend"]["enum"]
    assert "tenuon" in sp._BACKEND_OPTIONS
    ac = vt.Aircraft(surfaces=[_panel_wing()[0]])
    ac.compute_reference_values()
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    st = vt.SolverSettings(solver_type="panel3d", n_panels=3, n_chord=4, panel_backend="tenuon")
    plan = prepare_panel(ac, cond, st)
    assert plan.dispatch(2)[0] == "tenuon"
    helpers = sp._solver_helpers("tenuon")
    assert pkt.influence_matrices_tenuon in helpers
    original = pkt.influence_matrices_tenuon

    def wrapped(*args, **kwargs):
        return original(*args, **kwargs)

    monkeypatch.setattr(pkt, "influence_matrices_tenuon", wrapped)
    helpers2 = sp._solver_helpers("tenuon")
    assert wrapped in helpers2 and original not in helpers2
    assert helpers != helpers2


def test_tenuon_panel3d_auto_backend_unchanged(monkeypatch):
    """The automatic CPU panel backend stays numpy or numba with Tenuon installed and not selected."""
    from ventorum import gpu
    from ventorum.solvers import panel3d as sp

    tp.probe()
    monkeypatch.setattr(gpu, "get_device", lambda: "cpu")
    backend, device, precision, reason = sp.PanelMethodSolver()._resolve_backend(vt.SolverSettings(), 500)
    assert (backend, device, precision) == ("numba", "cpu", "float64")
    assert reason.endswith("CPU kernels: numba")


@pytest.fixture
def panel2d_backend_state():
    """Restore the panel2d Tenuon override and the kernel backend after a test."""
    from ventorum.panel2d import kernels_tenuon as ktn

    old_kernel = V._kernel_backend
    old_enabled = ktn._ENABLED
    ktn.set_enabled(None)
    yield ktn
    ktn.set_enabled(old_enabled)
    V._kernel_backend = old_kernel


def test_tenuon_panel2d_inviscid_dispatch_record(panel2d_backend_state, monkeypatch):
    """The inviscid 2D panel result names the Tenuon backend only when its kernels ran."""
    _require_tenuon()
    from ventorum.airfoil import airfoil
    from ventorum.panel2d import solver as sv

    ktn = panel2d_backend_state
    monkeypatch.setattr(sv, "_MATRIX_CACHE", False)
    af = airfoil("2412", n_points=61)
    ktn.set_enabled(False)
    ref = sv.solve_inviscid(af, np.array([0.0, 4.0]))
    assert ref.details == {}
    ktn.set_enabled(True)
    out = sv.solve_inviscid(af, np.array([0.0, 4.0]))
    assert out.details == {"dispatch": {"backend": "tenuon"}}
    for name in ("Cl", "Cl_pressure", "Cm"):
        assert getattr(out, name) == pytest.approx(getattr(ref, name), rel=2e-11, abs=1e-12)


def _assert_same_numbers(new, ref, names) -> None:
    """Assert that the named result fields are equal bit for bit."""
    for name in names:
        np.testing.assert_array_equal(np.asarray(getattr(new, name)), np.asarray(getattr(ref, name)), err_msg=name)


def test_tenuon_panel2d_caches_keep_the_backend_of_each_entry(panel2d_backend_state, monkeypatch):
    """With the 2D matrix caches on, a cached Tenuon entry keeps its record and the default never reuses it."""
    _require_tenuon()
    from collections import OrderedDict

    from ventorum.airfoil import airfoil
    from ventorum.panel2d import coupling
    from ventorum.panel2d import solver as sv
    from ventorum.panel2d.viscous import solve_viscous

    ktn = panel2d_backend_state
    assert sv._MATRIX_CACHE and coupling._FAST
    monkeypatch.setattr(sv, "_matrices", OrderedDict())
    monkeypatch.setattr(sv, "_matrix_counts", {"hits": 0, "builds": 0})
    monkeypatch.setattr(coupling, "_free_air", OrderedDict())
    af = airfoil("4412", n_points=101)
    inviscid = ("Cl", "Cl_circulation", "Cm", "Cp", "gamma")
    viscous = ("Cl", "Cd", "Cm")
    kw = {"check_two_solutions": False, "check_input": False}

    # Default references, computed with empty caches.
    ktn.set_enabled(False)
    ref_inv = sv.solve_inviscid(af, 4.0)
    ref_vis = solve_viscous(af, 4.0, 1.0e6, **kw)
    sv._matrices.clear()
    coupling._free_air.clear()

    # Tenuon: the second solve hits the cached Tenuon matrix and keeps the Tenuon record.
    ktn.set_enabled(True)
    first = sv.solve_inviscid(af, 4.0)
    counts = dict(sv._matrix_counts)
    second = sv.solve_inviscid(af, 4.0)
    assert sv._matrix_counts == {"hits": counts["hits"] + 1, "builds": counts["builds"]}
    assert first.details == {"dispatch": {"backend": "tenuon"}}
    assert second.details == {"dispatch": {"backend": "tenuon"}}
    _assert_same_numbers(second, first, inviscid)
    tv = solve_viscous(af, 4.0, 1.0e6, **kw)
    assert tv.details.get("dispatch") == {"backend": "tenuon"}
    again = solve_viscous(af, 4.0, 1.0e6, **kw)
    assert again.details.get("dispatch") == {"backend": "tenuon"}
    _assert_same_numbers(again, tv, viscous)
    n_free_air = len(coupling._free_air)
    assert n_free_air >= 1

    # Back to the default kernels: new entries, the default numbers bit for bit, no record.
    ktn.set_enabled(False)
    counts = dict(sv._matrix_counts)
    d1 = sv.solve_inviscid(af, 4.0)
    assert sv._matrix_counts["builds"] == counts["builds"] + 1
    assert d1.details == {}
    _assert_same_numbers(d1, ref_inv, inviscid)
    dv = solve_viscous(af, 4.0, 1.0e6, **kw)
    assert "dispatch" not in dv.details
    _assert_same_numbers(dv, ref_vis, viscous)
    assert len(coupling._free_air) == 2 * n_free_air
    # A repeated default solve hits its own entry.
    counts = dict(sv._matrix_counts)
    d2 = sv.solve_inviscid(af, 4.0)
    assert sv._matrix_counts == {"hits": counts["hits"] + 1, "builds": counts["builds"]}
    assert d2.details == {}
    _assert_same_numbers(d2, ref_inv, inviscid)


def test_tenuon_panel2d_viscous_dispatch_record(panel2d_backend_state):
    """The viscous 2D panel result names the Tenuon backend only when its kernels ran."""
    _require_tenuon()
    from ventorum.airfoil import airfoil
    from ventorum.panel2d.viscous import solve_viscous

    ktn = panel2d_backend_state
    af = airfoil("0012", n_points=101)
    ktn.set_enabled(False)
    ref = solve_viscous(af, 0.0, 1.0e6, check_two_solutions=False, check_input=False)
    assert ref.converged
    assert isinstance(ref.details, dict) and "dispatch" not in ref.details
    ktn.set_enabled(True)
    out = solve_viscous(af, 0.0, 1.0e6, check_two_solutions=False, check_input=False)
    assert out.converged
    assert out.details.get("dispatch") == {"backend": "tenuon"}
    for name in ("Cl", "Cd", "Cm"):
        assert getattr(out, name) == pytest.approx(getattr(ref, name), rel=2e-11, abs=1e-12)

    ktn.set_enabled(False)
    ref_arr = solve_viscous(af, np.array([0.0]), 1.0e6, check_two_solutions=False, check_input=False)
    assert isinstance(ref_arr.details, list) and all("dispatch" not in d for d in ref_arr.details)
    ktn.set_enabled(True)
    out_arr = solve_viscous(af, np.array([0.0]), 1.0e6, check_two_solutions=False, check_input=False)
    assert isinstance(out_arr.details, list)
    assert all(d.get("dispatch") == {"backend": "tenuon"} for d in out_arr.details)


def _panel2d_sections():
    from ventorum.airfoil import airfoil

    return {
        "sharp": airfoil("2412", n_points=61, closed_te=True).coords,
        "blunt": airfoil("4412", n_points=61, closed_te=False).coords,
    }


def test_tenuon_panel2d_kernel_parity(panel2d_backend_state):
    """2D panel stream, source, velocity and Schur kernels equal the numpy formulas."""
    _require_tenuon()
    from ventorum.panel2d import _elimination as elim
    from ventorum.panel2d import coupling, solver as sv
    from ventorum.panel2d import viscous_numba as vnb
    from ventorum.panel2d import kernels_tenuon as ktn

    sections = _panel2d_sections()
    for nodes in sections.values():
        layout = sv.panel_layout([nodes])
        field = nodes[:16] + np.array([0.01, 0.02])
        wake = np.array([nodes[-1], nodes[-1] + [0.2, 0.01], nodes[-1] + [0.6, 0.02]])
        gamma = np.linspace(-0.4, 0.7, len(nodes))
        v_inf = np.array([1.0, 0.0])
        pts = field[:8]
        for ground in (False, True):
            ktn.set_enabled(False)
            ref = {
                "vortex": sv.vortex_stream_matrix(nodes, layout, field=field, ground=ground),
                "body": sv.body_source_stream_matrix(nodes, layout, field=field, ground=ground),
                "wake": sv.wake_source_stream_matrix(field, wake, ground=ground),
                "vel": coupling._velocity_matrices(field, nodes, layout, wake, ground),
                "vv": coupling._vortex_velocity(pts, nodes, layout, gamma, ground, v_inf),
            }
            ktn.set_enabled(True)
            new = {
                "vortex": sv.vortex_stream_matrix(nodes, layout, field=field, ground=ground),
                "body": sv.body_source_stream_matrix(nodes, layout, field=field, ground=ground),
                "wake": sv.wake_source_stream_matrix(field, wake, ground=ground),
                "vel": coupling._velocity_matrices(field, nodes, layout, wake, ground),
                "vv": coupling._vortex_velocity(pts, nodes, layout, gamma, ground, v_inf),
            }
            for key in ("vortex", "body", "wake", "vv"):
                _assert_allclose_roundoff(new[key], ref[key], factor=8192.0)
            for got, want in zip(new["vel"], ref["vel"]):
                _assert_allclose_roundoff(got, want, factor=8192.0)

    # Schur elimination, row replay, recovery, residual check and Newton update.
    rng = np.random.default_rng(77)
    nb, n = 2, 5
    jac = rng.normal(size=(nb, 3 * n, 3 * n))
    jac += 4.0 * np.eye(3 * n)[None, :, :]
    rhs = rng.normal(size=(nb, 3 * n))
    split = np.array([2, 1], dtype=np.int64)
    wall = 3
    mass = rng.normal(size=(nb, n))
    ktn.set_enabled(False)
    ref = elim.reduce_stations_steps(jac, rhs, split, wall)
    ref_b2 = elim.reduce_right_side(jac, rhs * 0.5, split, wall, ref[1], ref[2], ref[3], ref[4])
    ref_rec = elim.recover(rhs, ref[0], ref[1], mass, ref[2])
    step = rng.normal(size=(nb, 3 * n))
    ref_cs = elim.check_serial(jac, rhs, step)
    ref_cp = elim.check_parallel(jac, rhs, step)
    ju = rng.normal(size=(nb, 3 * n, n))
    dd_dx = rng.normal(size=(nb, n))
    dd_du = rng.normal(size=(nb, n))
    mat_m = rng.normal(size=(nb, n, n))
    jac_ref = jac.copy()
    vnb.newton_matrix(jac_ref, ju, dd_dx, dd_du, mat_m)
    ktn.set_enabled(True)
    got = elim.reduce_stations_steps(jac, rhs, split, wall)
    got_b2 = elim.reduce_right_side(jac, rhs * 0.5, split, wall, got[1], got[2], got[3], got[4])
    _assert_allclose_roundoff(got[0], ref[0], factor=8192.0)
    _assert_allclose_roundoff(got[1], ref[1], factor=8192.0)
    assert np.array_equal(got[2], ref[2])
    assert np.array_equal(got[3], ref[3])
    _assert_allclose_roundoff(got[4], ref[4], factor=8192.0)
    _assert_allclose_roundoff(got_b2, ref_b2, factor=8192.0)
    _assert_allclose_roundoff(elim.recover(rhs, got[0], got[1], mass, got[2]), ref_rec, factor=8192.0)
    assert np.array_equal(elim.check_serial(jac, rhs, step), ref_cs)
    assert np.array_equal(elim.check_parallel(jac, rhs, step), ref_cp)
    jac_tn = jac.copy()
    ktn.newton_matrix_inplace(jac_tn, ju, dd_dx, dd_du, mat_m)
    _assert_allclose_roundoff(jac_tn, jac_ref, factor=8192.0)


@pytest.mark.slow
def test_tenuon_panel2d_end_to_end_parity(panel2d_backend_state):
    """Inviscid and viscous 2D panel solves, with and without ground and with two bodies, match numpy."""
    _require_tenuon()
    from ventorum.airfoil import airfoil
    from ventorum.panel2d.solver import solve_inviscid
    from ventorum.panel2d.viscous import solve_viscous

    ktn = panel2d_backend_state
    af = airfoil("2412", n_points=81)
    alphas = np.array([0.0, 4.0])
    for height in (None, 0.5):
        ktn.set_enabled(False)
        inv_ref = solve_inviscid(af, alphas, height=height)
        vis_ref = solve_viscous(af, np.array([0.0]), 1.0e6, height=height)
        ktn.set_enabled(True)
        inv_tn = solve_inviscid(af, alphas, height=height)
        vis_tn = solve_viscous(af, np.array([0.0]), 1.0e6, height=height)
        for name in ("Cl", "Cm", "Cl_pressure"):
            assert getattr(inv_tn, name) == pytest.approx(getattr(inv_ref, name), rel=2e-11, abs=1e-12)
        for name in ("Cl", "Cd", "Cm"):
            assert getattr(vis_tn, name) == pytest.approx(getattr(vis_ref, name), rel=2e-11, abs=1e-12)

    # Multi-body inviscid solve: two offset sections.
    second = airfoil("0012", n_points=61).coords + np.array([1.2, 0.0])
    bodies = [airfoil("2412", n_points=61).coords, second]
    for height in (None, 0.5):
        ktn.set_enabled(False)
        ref_multi = solve_inviscid(bodies, np.array([0.0, 3.0]), height=height)
        ktn.set_enabled(True)
        tn_multi = solve_inviscid(bodies, np.array([0.0, 3.0]), height=height)
        for name in ("Cl", "Cm"):
            assert np.allclose(getattr(tn_multi, name), getattr(ref_multi, name), rtol=2e-11, atol=1e-12)


@pytest.mark.slow
def test_tenuon_panel2d_default_off_and_dag_cache(panel2d_backend_state, monkeypatch, restore_kernel_backend):
    """Without the tenuon selection panel2d stays on numpy and the DAG cache keys on its inputs."""
    from ventorum.airfoil import airfoil
    from ventorum.panel2d import kernels_tenuon as ktn
    from ventorum.panel2d import viscous_numba as vnb
    from ventorum.panel2d.solver import solve_inviscid
    from ventorum.panel2d.viscous import solve_viscous

    af = airfoil("2412", n_points=61)
    V.set_kernel_backend("numpy")
    assert not ktn.is_enabled()

    def _forbidden(*args, **kwargs):
        raise AssertionError("Tenuon panel2d kernel called with the backend not selected")

    for name in ("vortex_stream_matrix_parts", "body_source_stream_matrix", "wake_source_stream_matrix",
                 "velocity_matrices_parts", "vortex_velocity", "newton_matrix_inplace",
                 "reduce_stations_steps", "reduce_right_side", "recover", "check_residual"):
        monkeypatch.setattr(ktn, name, _forbidden)
    inv = solve_inviscid(af, np.array([0.0, 4.0]), height=None)
    vis = solve_viscous(af, np.array([0.0]), 1.0e6, height=None)
    assert np.all(np.isfinite(inv.Cl)) and np.all(np.isfinite(vis.Cl))
    V.set_kernel_backend("numba") if vnb.HAVE_NUMBA else None
    assert not ktn.is_enabled()

    ktn._DAG_CACHE.clear()
    split = np.array([2, 1], dtype=np.int64)
    o1, p1 = ktn.build_dag_order_and_parents(split, 5, 3)
    o2, p2 = ktn.build_dag_order_and_parents(split.copy(), 5, 3)
    assert o1 is o2 and p1 is p2
    o3, p3 = ktn.build_dag_order_and_parents(split, 6, 3)
    assert o3.shape == (2, 6) and p3.shape == (2, 6, 2)
    assert o3 is not o1
    _, p5 = ktn.build_dag_order_and_parents(split, 5, 2)
    assert not np.array_equal(p1, p5)
    split[0] = 0
    o4, _ = ktn.build_dag_order_and_parents(split, 5, 3)
    assert not np.array_equal(o1, o4)
    ktn._DAG_CACHE.clear()


@pytest.mark.slow
def test_tenuon_panel2d_polars_have_their_own_cache_entry(panel2d_backend_state, tmp_path):
    """After a switch of the 2D kernels, the polar cache gives back the polar of the selected kernels, bit for bit."""
    _require_tenuon()
    from ventorum.aero.polar_cache import PolarCache
    from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource

    ktn = panel2d_backend_state
    cache = PolarCache(tmp_path)
    fresh = {}
    for repeat in (False, True):
        for enabled in (False, True):
            ktn.set_enabled(enabled)
            assert ktn.is_enabled() is enabled
            polar = Ventorum2DPolarSource(cache=cache, n_panels=80).polar("naca 2412", 1e6, [0.0, 2.0, 4.0])
            assert len(polar.alpha) == 3
            if not repeat:
                fresh[enabled] = polar
            for name in ("Cl_data", "Cd_data", "Cm_data", "Cl_circulation_data"):
                np.testing.assert_array_equal(getattr(polar, name), getattr(fresh[enabled], name))
        assert len(list(tmp_path.glob("*.json"))) == 2


def test_tenuon_bodies_line_velocity_parity_and_edges(fresh_probe, restore_kernel_backend, monkeypatch):
    """Body line velocity equals the direct loop; layouts, coincident points and empties work."""
    _require_tenuon()
    from ventorum.bodies import aerodynamics as ba
    from ventorum.core.errors import InputError
    from ventorum.utils.validation import _check_array

    rng = np.random.default_rng(707)
    targets = rng.uniform(-2.0, 2.0, size=(37, 3))
    targets[:, 2] += 2.5
    points = rng.uniform(-1.5, 1.5, size=(23, 3))
    sources = rng.normal(size=23)
    doublets = rng.normal(size=(23, 3))

    def loop(targets_, points_, sources_, doublets_):
        targets_ = _check_array("targets [m]", targets_, (None, 3))
        points_ = _check_array("points [m]", points_, (None, 3))
        sources_ = _check_array("sources [m^3/s]", sources_, (len(points_),))
        doublets_ = _check_array("doublets [m^4/s]", doublets_, (len(points_), 3))
        velocity = np.empty_like(targets_)
        for i, target in enumerate(targets_):
            delta = target - points_
            r2 = np.einsum("ij,ij->i", delta, delta)
            radial = sources_ - 3 * np.einsum("ij,ij->i", doublets_, delta) / r2
            velocity[i] = np.sum((radial[:, None] * delta + doublets_) / (r2 * np.sqrt(r2))[:, None], axis=0)
        return velocity / (4 * np.pi)

    V.set_kernel_backend("numpy")
    ref = loop(targets, points, sources, doublets)
    assert np.array_equal(ba.line_velocity(targets, points, sources, doublets), ref)
    V.set_kernel_backend("tenuon")
    got = ba.line_velocity(targets, points, sources, doublets)
    _assert_allclose_roundoff(got, ref, factor=512.0)
    # F-order and strided view inputs keep the same values.
    assert np.array_equal(got, ba.line_velocity(np.asfortranarray(targets), points, sources, doublets))
    _assert_allclose_roundoff(got[:10], ba.line_velocity(targets[:10], points, sources, doublets), factor=512.0)

    bad_targets = targets.copy()
    bad_targets[5] = points[3]
    with pytest.raises(InputError, match="coincides"):
        ba.line_velocity(bad_targets, points, sources, doublets)
    empty = np.empty((0, 3), dtype=np.float64)
    assert ba.line_velocity(empty, points, sources, doublets).shape == (0, 3)
    assert np.all(ba.line_velocity(targets, empty, np.empty((0,)), np.empty((0, 3))) == 0.0)

    # With Tenuon installed and not selected, the direct loop runs with its bits.
    V.set_kernel_backend("numpy")
    monkeypatch.setattr(tp, "core", lambda: (_ for _ in ()).throw(AssertionError("Tenuon not selected")))
    assert np.array_equal(ba.line_velocity(targets, points, sources, doublets), ref)


def test_tenuon_bodies_dispatch_record_only_when_tenuon_runs(fresh_probe, restore_kernel_backend):
    """The bodies dispatch key appears only when the Tenuon line kernel runs."""
    _require_tenuon()
    from ventorum.bodies import SlenderBody

    sizes = [0, 0.4, 0.4, 0]
    body = SlenderBody(x=[-4, -1, 6, 9], width=sizes, height=sizes)
    wing = vt.LiftingSurface(
        name="Wing", semi_span=4.0, is_symmetric=True,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=0.6)],
    )
    tail = vt.LiftingSurface(
        name="Aft", semi_span=2.0, position=np.array([4.0, 0.0, 0.3]), is_symmetric=True,
        sections=[vt.WingSection(y_frac=y, chord=0.6) for y in (0, 1)],
    )
    ac = vt.Aircraft(surfaces=[wing, tail], bodies=[body])
    ac.compute_reference_values()
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=2, tolerance=1e-10, wake_alignment="body")
    V.set_kernel_backend("numpy")
    res_np = vt.analyze(ac, alpha_deg=4.0, settings=st)
    assert "bodies" not in res_np.details["dispatch"]["backends"]
    V.set_kernel_backend("tenuon")
    res_tn = vt.analyze(ac, alpha_deg=4.0, settings=st)
    assert res_tn.details["dispatch"]["backends"].get("bodies") == "tenuon"
    assert res_tn.totals.CL == pytest.approx(res_np.totals.CL, rel=2e-11, abs=1e-12)


def test_tenuon_vjp_backend_selection_and_default(fresh_probe, monkeypatch):
    """Manual Tenuon VJP selection resolves to tenuon; Tenuon is never the CPU default."""
    _require_tenuon()
    from ventorum.sensitivity import kernels as K

    old = K.get_forced_backend()
    try:
        K.set_vjp_backend("tenuon")
        assert K.resolve("kernels", "cpu")[1] == "tenuon"
        K.set_vjp_backend(None)
        # Even with only Tenuon and numpy available, the default is numpy.
        real_available = K.available

        def fake_available(backend, device="cpu"):
            if backend in ("tenuon", "numpy"):
                return real_available(backend, device)
            return False

        monkeypatch.setattr(K, "available", fake_available)
        assert real_available("tenuon", "cpu")
        assert K.default_backend("cpu") == "numpy"
        assert K.resolve("auto", "cpu")[1] == "numpy"
        assert K.resolve("kernels", "cpu")[1] == "numpy"
    finally:
        K.set_vjp_backend(old)


def test_tenuon_tuner_gate_and_pick_order(fresh_probe):
    """The tuner gate runs the parity check once and records it; ties go to Numba."""
    _require_tenuon()
    from ventorum.hardware import tuner

    tuner.reset_tenuon_gate()
    try:
        gate = tuner._tenuon_gate(refresh=True)
        assert gate["available"] and gate["parity_ok"]
        assert gate["version"] == tp.probe().version
        assert gate["capability_key"] == tp.probe().capability_key
        assert set(gate["max_rel"]) == set(tup.check_names())
        assert all(value <= gate["tolerance"][name] for name, value in gate["max_rel"].items())
        assert gate["reason"] is None
        assert tuner._tenuon_ok()
        assert tuner._tenuon_gate() is gate
        assert "tenuon" in tuner._available_backends()
        settings_entry, measurements_entry = tuner._tenuon_profile_keys(gate)
        assert settings_entry["parity_ok"] is True
        assert settings_entry["capability_key"] == gate["capability_key"]
        assert settings_entry["checks"] == gate["checks"]
        assert measurements_entry["max_rel"] == gate["max_rel"]
    finally:
        tuner.reset_tenuon_gate()

    # Equal times and wins within the 3 % tie window keep Numba first.
    assert tuner._pick_backend({"numba": 1.0, "tenuon": 1.0, "numpy": 10.0}) == "numba"
    assert tuner._pick_backend({"numba": 1.01, "tenuon": 1.0, "numpy": 10.0}) == "numba"
    assert tuner._pick_backend({"numba": 1.03, "tenuon": 1.0, "numpy": 10.0}) == "numba"
    # More than 3 % faster selects Tenuon; Cython stays before Tenuon too.
    assert tuner._pick_backend({"numba": 1.04, "tenuon": 1.0, "numpy": 10.0}) == "tenuon"
    assert tuner._pick_backend({"numba": 2.0, "cython": 1.8, "tenuon": 1.0, "numpy": 10.0}) == "tenuon"
    # Cython wins inside the 3 % tie window: Tenuon must beat Cython too.
    assert tuner._pick_backend({"numba": 4.0, "cython": 1.02, "tenuon": 1.0, "numpy": 10.0}) == "cython"
    assert tuner._pick_backend({"numba": 4.0, "cython": 1.0, "tenuon": 1.0, "numpy": 10.0}) == "cython"


def test_tuner_pick_backend_cython_wins_the_tie_with_tenuon():
    """Cython stays before Tenuon inside the 3 % tie window, also without Tenuon installed."""
    from ventorum.hardware import tuner

    assert tuner._pick_backend({"numba": 4.0, "cython": 1.02, "tenuon": 1.0, "numpy": 10.0}) == "cython"
    assert tuner._pick_backend({"numba": 4.0, "cython": 1.0, "tenuon": 1.0, "numpy": 10.0}) == "cython"
    assert tuner._pick_backend({"numba": 1.04, "tenuon": 1.0, "numpy": 10.0}) == "tenuon"


def test_tenuon_tuner_gate_failure_excludes_tenuon(fresh_probe, monkeypatch):
    """A failed parity check excludes Tenuon from the tuner and records the reason."""
    _require_tenuon()
    from ventorum.hardware import tuner

    def failing_run():
        result = tp.probe()
        names = tup.check_names()
        return {
            "version": result.version,
            "capability_key": result.capability_key,
            "parity_ok": False,
            "checks": names,
            "max_rel": {**{name: 0.0 for name in names}, "vortex.tensor": 1.0},
            "tolerance": {name: 1e-12 for name in names},
            "failed": {"panel3d.kernels": "RuntimeError: boom"},
            "ventorum_version": vt.__version__,
            "check_suite": tup.CHECK_SUITE_VERSION,
            "seconds": 0.0,
        }

    tuner.reset_tenuon_gate()
    monkeypatch.setattr(tup, "run_parity_check", failing_run)
    try:
        gate = tuner._tenuon_gate(refresh=True)
        assert gate["available"] and not gate["parity_ok"]
        assert "vortex.tensor" in gate["reason"]
        assert "panel3d.kernels" in gate["reason"]
        assert "bodies.line_velocity" not in gate["reason"]
        assert "tenuon" not in tuner._available_backends()
    finally:
        tuner.reset_tenuon_gate()
        tup.reset_cache()


def test_tenuon_tuner_gate_hidden_package(fresh_probe, monkeypatch):
    """With Tenuon hidden the tuner gate reports unavailable and never selects Tenuon."""
    from ventorum.hardware import tuner

    monkeypatch.setitem(sys.modules, "tenuon", None)
    monkeypatch.setitem(sys.modules, "tenuon.ops", None)
    monkeypatch.setitem(sys.modules, "tenuon._tenuon", None)
    tuner.reset_tenuon_gate()
    tp.reset()
    try:
        gate = tuner._tenuon_gate(refresh=True)
        assert not gate["available"] and not gate["parity_ok"]
        assert "not available" in gate["reason"]
        assert "tenuon" not in tuner._available_backends()
    finally:
        tuner.reset_tenuon_gate()
        tp.reset()


def test_tenuon_panel3d_cpu_choice_uses_tie_rule(monkeypatch):
    """The panel3d CPU tuner step chooses Tenuon only when more than 3 % faster on every mesh."""
    from ventorum.hardware import tuner

    monkeypatch.setattr(tuner, "_tenuon_ok", lambda: True)
    monkeypatch.setattr(tuner, "_PANEL3D_CASES", [(2, 2), (3, 2)])
    monkeypatch.setattr(tuner, "_PANEL3D_REPEATS", 1)

    def fake_workload(n_span, n_chord, backend, precision):
        mesh = SimpleNamespace(panels=list(range(n_span * n_chord)))

        def run():
            return backend

        run.backend = backend
        return mesh, run

    monkeypatch.setattr(tuner, "_panel3d_workload", fake_workload)
    times = {"numba": 1.0, "tenuon": 0.5}
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: times[fn.backend])
    lines = []
    choice, meas = tuner._measure_panel3d_cpu(False, lines.append)
    assert choice == "tenuon" and meas["choice"] == "tenuon"
    assert meas["n"] == [4, 6]
    assert meas["numba_s"] == [1.0, 1.0] and meas["tenuon_s"] == [0.5, 0.5]
    times["tenuon"] = 0.98  # 2 % faster: inside the tie window, Numba stays
    choice2, _ = tuner._measure_panel3d_cpu(False, lines.append)
    assert choice2 == "numba"
    assert tuner._measure_panel3d_cpu(True, lines.append) == (None, {"skipped": "quick mode"})


def test_tenuon_panel3d_cpu_choice_requires_every_mesh(monkeypatch):
    """The panel3d CPU tuner step chooses Tenuon only when it beats Numba on every mesh."""
    from types import SimpleNamespace

    from ventorum.hardware import tuner

    monkeypatch.setattr(tuner, "_tenuon_ok", lambda: True)
    monkeypatch.setattr(tuner, "_PANEL3D_CASES", [(2, 2), (3, 2)])
    monkeypatch.setattr(tuner, "_PANEL3D_REPEATS", 1)

    def fake_workload(n_span, n_chord, backend, precision):
        mesh = SimpleNamespace(panels=list(range(n_span * n_chord)))

        def run():
            return backend

        run.backend = backend
        run.span = n_span
        return mesh, run

    monkeypatch.setattr(tuner, "_panel3d_workload", fake_workload)
    # Tenuon is more than 3 % faster on the first mesh and slower on the second mesh.
    table = {(2, "numba"): 1.0, (2, "tenuon"): 0.5, (3, "numba"): 1.0, (3, "tenuon"): 1.2}
    monkeypatch.setattr(tuner, "_time", lambda fn, repeats: table[(fn.span, fn.backend)])
    choice, meas = tuner._measure_panel3d_cpu(False, [].append)
    assert choice == "numba" and meas["choice"] == "numba"
    assert meas["numba_s"] == [1.0, 1.0] and meas["tenuon_s"] == [0.5, 1.2]


def test_tenuon_stale_profile_entry_without_parity_record_falls_back(fresh_probe, monkeypatch, tmp_path):
    """A tuned tenuon entry without a valid parity record and capability set is ignored."""
    _require_tenuon()
    from ventorum.aero import vortex as V
    from ventorum.hardware import profile as prof
    from ventorum.hardware import tuner
    from ventorum.hardware.detector import get_machine_fingerprint
    from ventorum.sensitivity import kernels as K
    from ventorum.solvers import panel3d as sp

    monkeypatch.setenv("VENTORUM_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VENTORUM_DISABLE_AUTOTUNE", raising=False)
    fp = get_machine_fingerprint()
    tuned = {k: "tenuon" for k in V.KERNELS}
    base = {"schema": prof.SCHEMA_VERSION, "fingerprint": fp}
    prof.save_profile({**base, "settings": {
        "kernels": {"small": tuned}, "grad_vjp": {"small": {"cpu": "tenuon"}},
        "panel3d_cpu": {"backend": "tenuon"},
    }})
    prof.reset_profile_cache()
    try:
        assert V.kernel_backend_for("tensor") != "tenuon"
        assert "tenuon" not in {V.kernel_backend_for(k) for k in V.KERNELS}
        assert K.resolve("auto", "cpu", 160)[1] == K.default_backend("cpu")
        assert sp._auto_cpu_backend()[0] == "numba"

        tuner.reset_tenuon_gate()
        gate = tuner._tenuon_gate(refresh=True)
        assert gate["parity_ok"]
        settings_entry, measurements_entry = tuner._tenuon_profile_keys(gate)
        prof.save_profile({**base,
            "settings": {
                "kernels": {"small": tuned}, "grad_vjp": {"small": {"cpu": "tenuon"}},
                "panel3d_cpu": {"backend": "tenuon"}, "tenuon": settings_entry,
            },
            "measurements": {"tenuon": measurements_entry},
        })
        prof.reset_profile_cache()
        assert all(V.kernel_backend_for(k) == "tenuon" for k in V.KERNELS)
        assert K.resolve("auto", "cpu", 160)[1] == "tenuon"
        assert sp._auto_cpu_backend() == ("tenuon", "; CPU kernels: tenuon")

        # A record of another capability set (for example after a Tenuon update) is not valid.
        stale = dict(settings_entry)
        stale["capability_key"] = "0000000000000000"
        prof.save_profile({**base, "settings": {
            "kernels": {"small": tuned}, "panel3d_cpu": {"backend": "tenuon"}, "tenuon": stale,
        }})
        prof.reset_profile_cache()
        assert V.kernel_backend_for("tensor") != "tenuon"
        assert sp._auto_cpu_backend()[0] == "numba"
    finally:
        prof.reset_profile_cache()
        tuner.reset_tenuon_gate()
        tup.reset_cache()
